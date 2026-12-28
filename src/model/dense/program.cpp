// SPDX-License-Identifier: Apache-2.0

#include "model/dense/program.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <tracy/Tracy.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include "dense/embedding.hpp"
#include "dense/trace.hpp"
#include "model/dense/engram_add.hpp"
#include "model/dense/ffn_stages.hpp"
#include "model/dense/gdn.hpp"
#include "model/dense/gr.hpp"
#include "model/dense/head.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/recipe.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

Program::Program(dense::ShapeEnv& shape, Recipe& recipe) :
    shape_(shape),
    recipe_(recipe),
    last_(recipe.args().num_hidden_layers - 1),
    b_(shape.device, shape.R, shape.R == 32 && recipe.gr_fused()),
    tables_(shape.device, shape.R),
    env_{
        .device = shape.device,
        .args = recipe.args(),
        .weights = recipe.weights(),
        .options = recipe.options(),
        .buffers = b_,
        .tables = tables_,
        .R = shape.R,
        .precision = recipe.precision(),
        .shape = shape,
        .state = recipe.session_state(),
        .gr_fused = recipe.gr_fused(),
        .gr_deferred_norm = recipe.gr_deferred_norm(),
        .qsa_fused = recipe.qsa_fused(),
        .qsa_score_fp32 = recipe.qsa_score_fp32(),
        .qsa_topk_desc = recipe.qsa_topk_desc(),
        .gdn_fuse = recipe.gdn_fuse(),
        .engram_fused = recipe.engram_fused(),
        .host_head_bf16 = recipe.host_head_bf16(),
        .moe_fast_path = recipe.moe_fast_path(),
        .router_fused = recipe.router_fused(),
        .shared_expert_layout = recipe.shared_expert_layout()},
    head_row_(shape.R) {
    const auto r = static_cast<std::uint32_t>(shape.R);
    // Keep positions at slab start and token_ids at slab end (after stage tables), with dpos.counter unbatched,
    // so every (use_dpos, use_demb) steady-state decode configuration has 1 contiguous active slab run.
    tables_.add("positions", {r});
    tables_.add("head_row", {r});
    tables_.add("live_rows", {1});
    if (shape.R == dense::kDecodeRows) {
        tables_.add("head_rows", {r});
        tables_.add("dpos.counter", {r}, /*batched=*/false);
        tables_.set_skip("dpos.counter", true);
        const tt::tt_metal::TensorSpec inc_spec(
            ttnn::Shape({1, 1, 1, r}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        std::vector<std::uint32_t> inc_host(r, 0);
        inc_host[0] = 1U;
        dpos_inc_ = ttnn::tilize_with_zero_padding(ttnn::Tensor::from_vector(inc_host, inc_spec, &shape.device));
    }
    if (recipe.options().make_slots) {
        recipe.options().make_slots(env_, slots_);
    } else {
        // The slots, one line each under their owner: a sibling replaces its line with its factory call.
        // 007-QWEN4-35B/QWEN-STACK/GDN
        slots_.gdn = make_gdn(env_);
        // 007-QWEN4-35B/QWEN-STACK/QSA
        slots_.qsa = make_qsa(env_);
        // 007-QWEN4-35B/QWEN-STACK/ENGRAM
        slots_.engram = make_engram_add(env_);
        // 007-QWEN4-35B/QWEN-STACK/MOE: router
        slots_.router = make_router(env_);
        // 007-QWEN4-35B/QWEN-STACK/MOE: ffn_combine
        slots_.ffn_combine = make_ffn_combine(env_);
        // 007-QWEN4-35B/QWEN-STACK/MOE: shared_expert
        slots_.shared_expert = make_shared_expert(env_);
        // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_read_attn
        slots_.gr_read_attn = make_gr_read(env_, Sublayer::attn);
        // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_write_attn
        slots_.gr_write_attn = make_gr_write(env_, Sublayer::attn, slots_.gr_read_attn.get());
        // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_read_ffn
        slots_.gr_read_ffn = make_gr_read(env_, Sublayer::ffn, slots_.gr_read_attn.get());  // shares its scratch
        // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_write_ffn
        slots_.gr_write_ffn = make_gr_write(env_, Sublayer::ffn, slots_.gr_read_attn.get());
        // 007-QWEN4-35B/QWEN-STACK/GR/HEAD: head (before final_mix so final_mix writes into head-owned head_x at R 32)
        slots_.head = make_head(env_);
        // 007-QWEN4-35B/QWEN-STACK/GR/HEAD: final_mix
        slots_.final_mix = make_final_mix(env_, slots_.gr_read_attn.get(), slots_.head->input());  // shares its scratch
    }
    if (shape.R == dense::kDecodeRows) {
        tables_.add("token_ids", {1, 1, 1, r});
        tables_.set_skip("token_ids", true);
    }
}

void Program::tables(std::span<const dense::Step> chunks) {
    const int R = env_.R;
    tables_.chunks(static_cast<int>(chunks.size()));
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const dense::Step& step = chunks[c];
        const int chunk = static_cast<int>(c);
        const auto rows = static_cast<int>(step.tokens.size());
        if (rows > R || (!step.positions.empty() && step.positions.size() < step.tokens.size())) {
            throw std::invalid_argument(
                "qwen4: a step of " + std::to_string(rows) + " rows (" + std::to_string(step.positions.size()) +
                " positions) at R " + std::to_string(R));
        }
        std::vector<std::uint32_t>& positions = tables_.host("positions", chunk);
        std::vector<std::uint32_t>& head = tables_.host("head_row", chunk);
        std::vector<std::uint32_t>& live_rows = tables_.host("live_rows", chunk);
        std::fill(positions.begin(), positions.end(), 0);
        std::fill(head.begin(), head.end(), ops::skip_row);
        live_rows[0] = static_cast<std::uint32_t>(rows);
        for (int i = 0; i < rows; ++i) {
            const std::int64_t p = step.positions.empty() ? step.start_pos + i : step.positions[i];
            positions[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(p);
        }
        if (rows > 0) {
            head[static_cast<std::size_t>(rows - 1)] = 0;
        }
        if (R == dense::kDecodeRows) {
            std::vector<std::uint32_t>& head_rows = tables_.host("head_rows", chunk);
            std::fill(head_rows.begin(), head_rows.end(), ops::skip_row);
            for (int i = 0; i < rows; ++i) {
                head_rows[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
            }
        }
        head_row_ = rows > 0 ? rows - 1 : R;
        // The stages' own tables, in segment order.
        for (Stage* s : {slots_.ffn_combine.get(), slots_.gr_write_ffn.get()}) {
            s->tables(step, chunk, tables_);
        }
        slots_.engram->tables(step, chunk, tables_);
        for (Stage* s :
             {slots_.gr_read_attn.get(),
              slots_.gdn.get(),
              slots_.qsa.get(),
              slots_.gr_write_attn.get(),
              slots_.gr_read_ffn.get(),
              slots_.shared_expert.get(),
              slots_.final_mix.get()}) {
            s->tables(step, chunk, tables_);
        }
    }
}

void Program::prepare_step_inputs(const FastStepInputs& in) {
    if (env_.R != dense::kDecodeRows) {
        return;
    }
    if (in.use_demb) {
        tables_.set_skip("token_ids", false);
        std::vector<std::uint32_t>& ids = tables_.host("token_ids", 0);
        std::fill(ids.begin(), ids.end(), in.pad_token_id);
        for (std::size_t i = 0; i < in.tokens.size(); ++i) {
            ids[i] = static_cast<std::uint32_t>(in.tokens[i]);
        }
    } else {
        tables_.set_skip("token_ids", true);
    }

    if (in.use_dpos) {
        tables_.set_skip("positions", true);
        tables_.invalidate("positions");
        if (in.seed_dpos) {
            tables_.set_skip("dpos.counter", false);
            std::vector<std::uint32_t>& counter = tables_.host("dpos.counter", 0);
            std::fill(counter.begin(), counter.end(), 0U);
            counter[0] = in.dpos_seed;
            tables_.invalidate("dpos.counter");
        } else {
            tables_.set_skip("dpos.counter", true);
        }
    } else {
        tables_.set_skip("positions", false);
        tables_.set_skip("dpos.counter", true);
    }
}

void Program::invalidate_dpos_tables() {
    if (env_.R != dense::kDecodeRows) {
        return;
    }
    tables_.invalidate("positions");
    tables_.invalidate("dpos.counter");
}

void Program::run_dpos() {
    if (env_.R != dense::kDecodeRows || !dpos_inc_.has_value()) {
        return;
    }
    ttnn::Tensor& counter = tables_.mutable_tensor("dpos.counter");
    ttnn::Tensor& positions = tables_.mutable_tensor("positions");
    const auto r = static_cast<std::uint32_t>(env_.R);
    const ttnn::Shape row_shape({1, 1, 1, r});
    const ttnn::Tensor counter_4d = ttnn::reshape(counter, row_shape);
    ttnn::Tensor positions_4d = ttnn::reshape(positions, row_shape);
    ttnn::copy(counter_4d, positions_4d);
    const ttnn::Tensor counter_tile = ttnn::tilize_with_zero_padding(counter_4d);
    const ttnn::Tensor next_tile = ttnn::add(counter_tile, *dpos_inc_);
    const ttnn::Tensor next_4d = ttnn::untilize_with_unpadding(next_tile, ttnn::Shape({0, 0, 0, r - 1}));
    ttnn::Tensor counter_dst = ttnn::reshape(counter, row_shape);
    ttnn::copy(next_4d, counter_dst);
}

bool Program::engram_layer(int layer) const {
    const std::vector<int>& ids = recipe_.args().engram_layers;
    return std::find(ids.begin(), ids.end(), layer) != ids.end();
}

bool Program::qsa_layer(int layer) const {
    const std::vector<int>& ids = recipe_.args().qsa_layers;
    return std::find(ids.begin(), ids.end(), layer) != ids.end();
}

// The ttiom.stage.<slot> Tracy zones name the ops a stage issues (docs/PERF.md § Segment profiles); the segments run
// only eagerly and at capture, never on a replay.
void Program::ffn_tail_impl(int layer, dense::SegmentHooks& hooks, bool fast) {
    const bool routed_in_l1 = env_.gr_fused && env_.R == 32 && b_.routed_l1.has_value() &&
                              b_.handoff.routed_writes_l1 && !env_.gr_points_active();
    if (!routed_in_l1) {
        if (fast) {
            hooks.moe_copy_hot(layer, b_.routed);
        } else {
            hooks.moe_combine(layer, b_.routed);
        }
        env_.point("routed.out", layer, b_.routed);
    }
    if (!(env_.gr_fused && env_.R == 32 && !env_.gr_points_active())) {
        {
            ZoneScopedN("ttiom.stage.ffn_combine");
            slots_.ffn_combine->run(layer);  // ffn_y = bf16(routed + shared_y)
        }
        env_.point("ffn.y", layer, b_.ffn_y);
    }
    {
        ZoneScopedN("ttiom.stage.gr_write_ffn");
        slots_.gr_write_ffn->run(layer);  // streams = mid + ffn_post · ffn_y
    }
    env_.point("out", layer, b_.streams);
}

void Program::ffn_tail(int layer, dense::SegmentHooks& hooks) { ffn_tail_impl(layer, hooks, /*fast=*/false); }

void Program::ffn_tail_fast(int layer, dense::SegmentHooks& hooks) { ffn_tail_impl(layer, hooks, /*fast=*/true); }

dense::RouterFastResult Program::segment_prefix(int layer, bool fast, dense::SegmentHooks& hooks, bool run_dpos_at_0) {
    bool gr_read_attn_done = false;
    bool streams_in_l1 = false;
    if (layer == 0) {
        if (fast && env_.R == dense::kDecodeRows) {
            if (device_embedding_ != nullptr) {
                ZoneScopedN("ttiom.stage.demb");
                device_embedding_->lookup(tables_.tensor("token_ids"), b_.e0);
            }
            if (run_dpos_at_0) {
                ZoneScopedN("ttiom.stage.dpos");
                run_dpos();
            }
        }
        ZoneScopedN("ttiom.stage.embed");
        dense::expand_embedding(b_.e0, b_.streams);
    } else if (
        !engram_layer(layer) && env_.gr_fused && env_.R == 32 && !env_.gr_deferred_norm && !env_.gr_points_active()) {
        const int prev = layer - 1;
        const bool routed_in_l1 = b_.routed_l1.has_value() && b_.handoff.routed_writes_l1;
        if (!routed_in_l1) {
            if (fast) {
                hooks.moe_copy_hot(prev, b_.routed);
            } else {
                hooks.moe_combine(prev, b_.routed);
            }
            env_.point("routed.out", prev, b_.routed);
        }
        const bool use_streams_l1 = !env_.gr_points_active() && can_run_fused_gr_write_attn_read_ffn(
                                                                    *slots_.gr_write_attn, *slots_.gr_read_ffn, layer);
        const bool residual_in_l1 =
            static_cast<std::size_t>(prev) < mid_in_l1_.size() && mid_in_l1_[static_cast<std::size_t>(prev)];
        {
            ZoneScopedN("ttiom.stage.gr_read_attn");
            gr_read_attn_done = try_run_fused_gr_write_ffn_read_next(
                *slots_.gr_write_ffn,
                *slots_.gr_read_attn,
                prev,
                /*residual_in_l1=*/residual_in_l1,
                /*residual_out_l1=*/use_streams_l1);
        }
        if (gr_read_attn_done) {
            streams_in_l1 = use_streams_l1;
            env_.point("out", prev, b_.streams);
        } else {
            {
                ZoneScopedN("ttiom.stage.gr_write_ffn");
                slots_.gr_write_ffn->run(prev);
            }
            env_.point("out", prev, b_.streams);
        }
    } else if (fast) {
        ffn_tail_fast(layer - 1, hooks);
    } else {
        ffn_tail(layer - 1, hooks);
    }
    env_.point("in", layer, b_.streams);
    if (engram_layer(layer)) {
        if (const ttnn::Tensor* rows = hooks.engram_rows(layer)) {  // null: a stack without an Engram hook (tests)
            ZoneScopedN("ttiom.stage.engram");
            slots_.engram->run(layer, *rows);
        }
    }
    if (!gr_read_attn_done) {
        ZoneScopedN("ttiom.stage.gr_read_attn");
        slots_.gr_read_attn->run(layer);  // streams → attn_x, attn_x32, attn_post
    }
    if (qsa_layer(layer)) {
        ZoneScopedN("ttiom.stage.qsa");
        slots_.qsa->run(layer);  // attn_x → attn_y
    } else {
        ZoneScopedN("ttiom.stage.gdn");
        slots_.gdn->run(layer);  // attn_x → attn_y
    }
    bool gr_ffn_fused = false;
    const Stage& next_gr_read = (layer == last_) ? *slots_.final_mix : *slots_.gr_read_attn;
    const bool use_mid_l1 = !env_.gr_points_active() && !engram_layer(layer + 1) &&
                            can_run_fused_gr_write_ffn_read_next(*slots_.gr_write_ffn, next_gr_read, layer);
    {
        ZoneScopedN("ttiom.stage.gr_read_ffn");
        gr_ffn_fused = try_run_fused_gr_write_attn_read_ffn(
            *slots_.gr_write_attn,
            *slots_.gr_read_ffn,
            layer,
            /*residual_in_l1=*/streams_in_l1,
            /*residual_out_l1=*/use_mid_l1);
    }
    if (static_cast<std::size_t>(layer) >= mid_in_l1_.size()) {
        mid_in_l1_.resize(static_cast<std::size_t>(layer) + 1U, false);
    }
    mid_in_l1_[static_cast<std::size_t>(layer)] = gr_ffn_fused && use_mid_l1;
    if (gr_ffn_fused) {
        env_.point("mid", layer, b_.mid);
    } else {
        {
            ZoneScopedN("ttiom.stage.gr_write_attn");
            slots_.gr_write_attn->run(layer);  // mid = streams + attn_post · attn_y
        }
        env_.point("mid", layer, b_.mid);
        {
            ZoneScopedN("ttiom.stage.gr_read_ffn");
            slots_.gr_read_ffn->run(layer);  // mid → ffn_x, ffn_x32, ffn_post
        }
    }
    dense::RouterFastResult fast_res{};
    {
        ZoneScopedN("ttiom.stage.router");
        if (fast) {
            if (auto sh = slots_.shared_expert->concurrent_shared(layer);
                sh && hooks.moe_prefers_route_topk_shared(layer)) {
                fast_res = slots_.router->run_fast(layer, &*sh);
            } else {
                fast_res = slots_.router->run_fast(layer);  // probs and route_topk, no staging copies
            }
        } else {
            slots_.router->run(layer);  // staging = ffn_x ‖ probabilities
        }
    }
    return fast_res;
}

void Program::segment_a(int layer, dense::SegmentHooks& hooks) {
    // A_L is captured once with m_live = 32 (safe for Decode/Score/Verify/<=32-row Prefill); override live rows on
    // eager A_L calls too without mutating shape_.rows so hooks see real rows and replay == eager bitwise on all 32.
    const std::optional<int> saved = env_.live_rows_override;
    struct Restore {
        std::optional<int>& slot;
        std::optional<int> prev;
        ~Restore() { slot = prev; }
    } restore{env_.live_rows_override, saved};
    if (env_.R <= 32) {
        env_.live_rows_override = 32;
    }
    segment_prefix(layer, /*fast=*/false, hooks);
}

void Program::segment_ab(int layer, dense::SegmentHooks& hooks, int variant) {
    // AB_L(variant) replays for 1..16-row decode/Verify steps; bind m_live = cap(variant) during capture and eager
    // runs without mutating shape_.rows. Q4_DPOS only runs at variant == 1 (1-row decode).
    const int v = variant >= 1 ? variant : 1;
    const std::optional<int> saved = env_.live_rows_override;
    struct Restore {
        std::optional<int>& slot;
        std::optional<int> prev;
        ~Restore() { slot = prev; }
    } restore{env_.live_rows_override, saved};
    env_.live_rows_override = dense::fast_path_cap(v);
    shape_.variant = v;
    const dense::RouterFastResult fast_res = segment_prefix(layer, /*fast=*/true, hooks, /*run_dpos_at_0=*/v == 1);
    shape_.variant = v;
    if (fast_res.shared_done) {
        hooks.moe_hot(layer, nullptr, true, nullptr, fast_res.gate_up_done);
    } else {
        segment_b(layer, hooks, fast_res.gate_up_done);
    }
}

void Program::segment_b_shared(int layer) {
    ZoneScopedN("ttiom.stage.shared_expert");
    slots_.shared_expert->run(layer);
}

void Program::segment_b_hot(int layer, dense::SegmentHooks& hooks) { hooks.moe_hot(layer); }

void Program::segment_b(int layer, dense::SegmentHooks& hooks, bool skip_gate_up) {
    if (auto sh = slots_.shared_expert->concurrent_shared(layer); sh && hooks.moe_supports_concurrent_shared(layer)) {
        hooks.moe_hot(layer, nullptr, true, &*sh, skip_gate_up);
        return;
    }
    segment_b_shared(layer);
    hooks.moe_hot(layer, nullptr, true, nullptr, skip_gate_up);
}

void Program::ffn_tail_last(dense::SegmentHooks& hooks) { ffn_tail(last_, hooks); }

void Program::ffn_tail_fast_last(dense::SegmentHooks& hooks) { ffn_tail_fast(last_, hooks); }

void Program::head_only() {
    {
        ZoneScopedN("ttiom.stage.final_mix");
        slots_.final_mix->run(kTopLayer);  // streams → attn_x32 (final.x), attn_x
    }
    {
        ZoneScopedN("ttiom.stage.head");
        slots_.head->run(kTopLayer);
    }
}

void Program::segment_h_impl(dense::SegmentHooks& hooks, bool fast) {
    if (env_.gr_fused && env_.R == 32 && !env_.gr_deferred_norm && !env_.gr_points_active()) {
        const bool routed_in_l1 = b_.routed_l1.has_value() && b_.handoff.routed_writes_l1;
        if (!routed_in_l1) {
            if (fast) {
                hooks.moe_copy_hot(last_, b_.routed);
            } else {
                hooks.moe_combine(last_, b_.routed);
            }
            env_.point("routed.out", last_, b_.routed);
        }
        bool fused = false;
        const bool residual_in_l1 =
            !env_.gr_points_active() && static_cast<std::size_t>(last_) < mid_in_l1_.size() && mid_in_l1_[last_];
        {
            ZoneScopedN("ttiom.stage.gr_write_ffn");
            fused = try_run_fused_gr_write_ffn_read_next(
                *slots_.gr_write_ffn,
                *slots_.final_mix,
                last_,
                /*residual_in_l1=*/residual_in_l1,
                /*residual_out_l1=*/false);
        }
        if (fused) {
            env_.point("out", last_, b_.streams);
            {
                ZoneScopedN("ttiom.stage.head");
                slots_.head->run(kTopLayer);
            }
            return;
        }
        {
            ZoneScopedN("ttiom.stage.gr_write_ffn");
            slots_.gr_write_ffn->run(last_);
        }
        env_.point("out", last_, b_.streams);
        head_only();
        return;
    }
    if (fast) {
        ffn_tail_fast_last(hooks);
    } else {
        ffn_tail_last(hooks);
    }
    head_only();
}

void Program::segment_h(dense::SegmentHooks& hooks) { segment_h_impl(hooks, /*fast=*/false); }

void Program::segment_h_fast(dense::SegmentHooks& hooks) { segment_h_impl(hooks, /*fast=*/true); }

}  // namespace ttiom::models::qwen4
