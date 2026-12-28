// SPDX-License-Identifier: Apache-2.0

// Qwen's router (HF's Qwen4MoeTextTopKRouter; docs/architecture.md § 11.1 row 27): logits = ffn_x · mlp.gate.weight,
// an fp32 softmax over the 256 experts, and the staging copy x ‖ probabilities for the host pick. The router reads
// the bf16 ffn_x at both precisions (HF's router sees the bf16 stream); Precision::router changes only the logits'
// dtype and fidelity.
//
// At R 32 under Precision::router the Shared Expert's gate rides along. With qwen4.router.fused=true (the default) on
// Backbone layers, ttiom::ops::router_proj (OP-ROUTER-PROJ) computes the 256 logits and 1 shared-gate value in one
// device op on a load-time packed [1, 1, 288, 2048] weight (BF16 or BFP8_b: mlp.gate.weight's 256 columns then
// mlp.shared_expert_gate.weight's 1 padded to 288) with separate fp32 probs_ / shared_gate_ scratch (logits_out_ is
// computed only for a preserving sink that wants router.logits). It reads the Direct16c L1 ffn_x_l1 when present
// (GR-HANDOFF, opting into handoff.router_reads_l1) and the DRAM x_ mirror otherwise. A point-active EagerMode driver
// (gr_points_active()) or an unsupported weight spec falls back to separate unfused matmuls on mlp.gate.weight and
// mlp.shared_expert_gate.weight (bitwise equal to the merged matmul).
//
// qwen4.router.fused=false, Drafter layers, R != 32 and !precision.router keep the unfused merged path
// (NARROW-OPS): at R 32 under Precision::router, one matmul on a load-time [2,048, 288] bf16 weight,
// mlp.gate.weight's 256 columns then mlp.shared_expert_gate.weight's 1 (zeros to 288), both bf16 at HiFi4 with an
// fp32 out as the separate calls (opbench qwen_router: router 26.8 + SE gate 17.8 µs → 26.7). The output's 9 tile
// columns are its pages at R 32: the logits are pages 0–7 and g page 8, a view that starts in bank 0 when the DRAM
// banks divide 8. Each output tile is the same K-ordered dot product as the separate calls' (bit-exact,
// test_moe_stages). A 1-D config with K in blocks of 32 tiles (opbench `-bw32`) would take it to 9.5 µs, but it
// changed the top 8 of 15 of 7,040 rows of s1's and l1's golden ffn.x over the 40 layers (2026-12-12), so ttnn's own
// config stays.

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <optional>
#include <span>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>

#include "dense/compute_config.hpp"
#include "dense/routing.hpp"
#include "dense/tensor_helpers.hpp"
#include "model/dense/ffn_stages.hpp"
#include "model/dense/router_weight.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/route_topk.hpp"
#include "ttiom/ops/router_proj.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kTile = 32, kMerged = kExperts + kTile;  // the merged weight's columns: router ‖ SE gate

// Whether env's router computes the SE gate too: R 32, fp32 logits, and the gate's page (8) starts in bank 0.
bool merges_se_gate(const StageEnv& env) {
    const std::uint32_t banks = env.device.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    return env.R == static_cast<int>(kTile) && env.precision.router && (kExperts / kTile) % banks == 0;
}

class Router final : public dense::RouterStage {
public:
    explicit Router(StageEnv& env) :
        env_(env),
        // L1 handoff contract (MOE): when a device router op consumes Direct16c L1 *env.buffers.ffn_x_l1 at R == 32,
        // set env.buffers.handoff.router_reads_l1 = true so FusedGrRead elides the DRAM mirror once all FFN consumers
        // opt in.
        x_(env.buffers.ffn_x),
        staging_(env.buffers.staging),
        // staging's bytes as bf16 ROW_MAJOR rows twice as wide: x's 2,048 bf16 are its first 1,024 fp32 columns.
        staging_x_(dense::page_view(
            staging_,
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(2 * staging_width())}),
            0,
            ttnn::Layout::ROW_MAJOR,
            ttnn::DataType::BFLOAT16)),
        fp32_logits_(env.precision.router),
        merged_(merges_se_gate(env)),
        matmul_(
            dense::matmul_config(fp32_logits_ ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2)),
        softmax_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)),
        experts_(env.args.num_experts),
        k_(env.args.num_experts_per_tok),
        pool_(env.shape.config.pool) {
        std::vector<int> loaded_layers;
        if (env_.options.layers) {
            loaded_layers = *env_.options.layers;
        } else {
            loaded_layers.reserve(static_cast<std::size_t>(env_.args.num_hidden_layers));
            for (int layer = 0; layer < env_.args.num_hidden_layers; ++layer) {
                loaded_layers.push_back(layer);
            }
        }
        // Program-wide predicate: env_.buffers.shared_gate is published once (fused shared_gate_ scratch or the
        // unfused merged out_ page 8), so a Program mixing Backbone and Drafter layers cannot serve both paths.
        // Program loads Backbone layers only and DrafterProgram the Drafter layer only; a mixed Program falls back
        // unfused for every layer (plan.md § Implementation feedback (Round 4), R3-5).
        bool all_backbone = true;
        for (const int layer : loaded_layers) {
            if (layer >= env_.args.num_hidden_layers) {
                all_backbone = false;
            }
        }
        fused_mode_ = env_.router_fused && merged_ && all_backbone;
        if (fused_mode_) {
            probs_ = scratch(env_, kExperts, ttnn::DataType::FLOAT32);
            shared_gate_ = scratch(env_, 1, ttnn::DataType::FLOAT32);
            logits_out_ = scratch(env_, kExperts, ttnn::DataType::FLOAT32);
            env_.buffers.shared_gate = shared_gate_;
            const ttiom::ops::DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(env_.device);
            bool any_fused = false;
            for (const int layer : loaded_layers) {
                if (layer >= env_.args.num_hidden_layers) {
                    continue;
                }
                const ttnn::Tensor& router_w = env_.weight(layer, "mlp.gate.weight");
                const ttnn::Tensor& gate_w = env_.weight(layer, "mlp.shared_expert_gate.weight");
                try {
                    const ttiom::ops::RouterProjConfig cfg{.fidelity = tt::tt_metal::MathFidelity::HiFi4, .m_live = 1U};
                    const ttiom::ops::RouterProjPlan plan = ttiom::ops::plan_router_proj(
                        ttiom::ops::kRouterProjK,
                        ttiom::ops::kRouterProjN,
                        info,
                        cfg,
                        router_w.dtype(),
                        ttnn::DataType::FLOAT32);
                    packed_w_.emplace(layer, build_router_proj_weight(env_.device, router_w, gate_w, plan));
                    any_fused = true;
                } catch (const std::invalid_argument&) {
                    // Unsupported tensor spec: this layer stays on the unfused separate-matmul path.
                }
            }
            if (any_fused && env_.buffers.ffn_x_l1.has_value()) {
                env_.buffers.handoff.router_reads_l1 = true;
            }
            return;
        }
        if (!merged_) {
            probs_ = scratch(env_, kExperts, ttnn::DataType::FLOAT32);
            logits_ = fp32_logits_ ? probs_ : scratch(env_, kExperts, ttnn::DataType::BFLOAT16);
            return;
        }
        out_ = scratch(env_, static_cast<int>(kMerged), ttnn::DataType::FLOAT32);
        probs_ = view(0, kExperts);
        logits_ = fp32_logits_ ? probs_ : scratch(env_, kExperts, ttnn::DataType::BFLOAT16);
        env_.buffers.shared_gate = view(kExperts / kTile, 1);
        for (const int layer : loaded_layers) {
            merged_w_.emplace(layer, merged_weight(layer));
        }
    }

    void run(int layer) override {
        const auto R = static_cast<std::uint32_t>(env_.R);
        // When all three FFN L1 consumers opt in (GR-HANDOFF), FusedGrRead elides the DRAM ffn_x mirror.
        // Host-routed steps (Router::run, never Fast-path run_fast) still stage ffn_x to host for Cold Experts
        // and may fall back to scan mode (v == 0) reading DRAM ffn_x; materialize ffn_x_l1 -> x_ in place.
        const auto& h = env_.buffers.handoff;
        if (layer < env_.args.num_hidden_layers && !env_.gr_points_active() && env_.buffers.ffn_x_l1.has_value() &&
            h.router_reads_l1 && h.shared_expert_reads_l1 && h.moe_hot_reads_l1) {
            ttnn::to_memory_config(*env_.buffers.ffn_x_l1, tt::tt_metal::MemoryConfig{}, std::nullopt, x_);
        }
        project(layer);
        const auto half = static_cast<std::uint32_t>(kWidth / 2), width = static_cast<std::uint32_t>(staging_width());
        ttnn::experimental::slice_write(ttnn::untilize(x_), staging_x_, {0, 0, 0, 0}, {1, 1, R, kWidth}, {1, 1, 1, 1});
        ttnn::experimental::slice_write(
            ttnn::untilize(probs_), staging_, {0, 0, 0, half}, {1, 1, R, width}, {1, 1, 1, 1});
        route_topk(layer);
    }

    dense::RouterFastResult run_fast(int layer, const dense::ConcurrentSharedExpert* shared = nullptr) override {
        const auto R = static_cast<std::uint32_t>(env_.R);
        const ttiom::dense::PointSink* points = env_.shape.points;
        const bool want_router_points =
            points != nullptr && (points->wants("router.logits") || points->wants("router.probs"));
        const bool has_active_row = env_.tables.contains("active_row");
        if (R == kTile && env_.moe_fast_path && env_.moe != nullptr && fused_mode_ && !env_.gr_points_active() &&
            !has_active_row && !want_router_points && packed_w_.contains(layer) && env_.tables.contains("live_rows")) {
            const int variant = env_.shape.variant >= 1 ? env_.shape.variant : 1;
            const auto m_live_cap = static_cast<std::uint32_t>(dense::fast_path_cap(variant));
            std::optional<dense::FastPathBindings> b = env_.moe->fast_path_bindings(layer, variant);
            if (b.has_value()) {
                const ttnn::Tensor& input = env_.buffers.ffn_x_l1.has_value() ? *env_.buffers.ffn_x_l1 : x_;
                const ttnn::Tensor& live_rows = env_.tables.tensor("live_rows");
                const ttiom::ops::RouterProjConfig pcfg{.fidelity = tt::tt_metal::MathFidelity::HiFi4, .m_live = 1U};
                const ttiom::ops::RouteTopkConfig rcfg{
                    .layer = static_cast<std::uint32_t>(layer), .k = 8U, .m_live_cap = m_live_cap};

                if (b->bfp4_gate_up.has_value() && b->b_table.has_value()) {
                    const dense::Bfp4GateUpBindings& gu = *b->bfp4_gate_up;
                    const ttnn::Tensor& gu_x =
                        (env_.buffers.ffn_x_l1.has_value() && env_.buffers.handoff.moe_hot_reads_l1)
                            ? *env_.buffers.ffn_x_l1
                            : x_;
                    const ttiom::ops::Bfp4ExpertGateUpConfig gu_cfg{
                        .swiglu_limit = gu.swiglu_limit, .fidelity = tt::tt_metal::MathFidelity::LoFi, .m_live = 1U};
                    std::optional<ttiom::ops::RouterProjSharedInputs> sh_in;
                    if (shared != nullptr) {
                        ttiom::ops::ExpertSharedScales shared_scales;
                        if (shared->w_gate_scales != nullptr) {
                            shared_scales.w_gate_scales = *shared->w_gate_scales;
                        }
                        if (shared->w_up_scales != nullptr) {
                            shared_scales.w_up_scales = *shared->w_up_scales;
                        }
                        if (shared->w_down_scales != nullptr) {
                            shared_scales.w_down_scales = *shared->w_down_scales;
                        }
                        sh_in = ttiom::ops::RouterProjSharedInputs{
                            .x = shared->x,
                            .w_gate = shared->w_gate,
                            .w_up = shared->w_up,
                            .w_down = shared->w_down,
                            .out = shared->out,
                            .cfg =
                                {.fidelity = shared->fidelity,
                                 .m_live = shared->m_live,
                                 .weight_format = shared->weight_format},
                            .scales = std::move(shared_scales),
                        };
                    }
                    ttiom::ops::router_proj_topk_with_gate_up(
                        input,
                        packed_w_.at(layer),
                        shared_gate_,
                        live_rows,
                        *b->slot_map,
                        *b->eligibility,
                        *b->picks_out,
                        *b->b_table,
                        gu_x,
                        *gu.w_gate,
                        *gu.w_up,
                        *gu.h_out,
                        pcfg,
                        rcfg,
                        gu_cfg,
                        sh_in ? &*sh_in : nullptr);
                    return {.shared_done = sh_in.has_value(), .gate_up_done = true};
                }

                // Fused RouterProjTopkWithShared runs only with fused expert_gate_up / bfp4_expert_gate_up, which
                // strictly reads [0, m_live) rows of group_weights; standalone router_proj_topk clears unused rows.
                if (b->b_table.has_value() && shared == nullptr) {
                    b->b_table->clear_unused_rows = true;
                }
                if (shared != nullptr) {
                    ttiom::ops::ExpertSharedScales shared_scales;
                    if (shared->w_gate_scales != nullptr) {
                        shared_scales.w_gate_scales = *shared->w_gate_scales;
                    }
                    if (shared->w_up_scales != nullptr) {
                        shared_scales.w_up_scales = *shared->w_up_scales;
                    }
                    if (shared->w_down_scales != nullptr) {
                        shared_scales.w_down_scales = *shared->w_down_scales;
                    }
                    ttiom::ops::router_proj_topk_with_shared(
                        input,
                        packed_w_.at(layer),
                        shared_gate_,
                        live_rows,
                        *b->slot_map,
                        *b->eligibility,
                        *b->picks_out,
                        *shared->x,
                        *shared->w_gate,
                        *shared->w_up,
                        *shared->w_down,
                        *shared->out,
                        b->b_table,
                        pcfg,
                        rcfg,
                        {.fidelity = shared->fidelity,
                         .m_live = shared->m_live,
                         .weight_format = shared->weight_format},
                        shared_scales);
                    return {.shared_done = true, .gate_up_done = false};
                }
                ttiom::ops::router_proj_topk(
                    input,
                    packed_w_.at(layer),
                    shared_gate_,
                    live_rows,
                    *b->slot_map,
                    *b->eligibility,
                    *b->picks_out,
                    b->b_table,
                    pcfg,
                    rcfg);
                return {.shared_done = false, .gate_up_done = false};
            }
        }
        project(layer);
        return {.shared_done = route_topk(layer, shared), .gate_up_done = false};
    }

    void pick(
        int /*layer*/,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) override {
        pick_rows(experts_, k_, staging_rows, rows, picks, weights, alternates, alternate_weights, pool_);
    }

private:
    // The projection, Shared Expert gate and FP32 softmax, shared by run and run_fast.
    void project(int layer) {
        if (!fused_mode_) {
            project_unfused(layer);
        } else if (!env_.gr_points_active() && packed_w_.contains(layer)) {
            project_fused(layer);
        } else {
            project_separate_fallback(layer);
        }
    }

    // Fast-path Layer (015-QW4-PERF/MOE/FAST-PATH, MULTI-ROW): compute top-8 picks, slot translation and the compact
    // G-bucket tables on device inside A_L / AB_L. Eligibility gates every write, so a host-routed layer in the same
    // capture is a no-op; clear_unused_rows zeroes stale group_weights rows [M_live, 32) a prior host step may have
    // left.
    bool route_topk(int layer, const dense::ConcurrentSharedExpert* shared = nullptr) {
        const auto R = static_cast<std::uint32_t>(env_.R);
        if (R == kTile && env_.moe_fast_path && env_.moe != nullptr) {
            // The Drafter (015-QW4-PERF/MOE/DRAFTER-FAST) has sparse head rows: its "live_rows" stays max_row + 1 for
            // moe_hot/head, so its own tables select route_live_rows (1) and active_row (the head row) at variant 1.
            // Backbone uses "live_rows" and selects compact bucket variant (1..5) from env_.shape.variant.
            const bool has_active_row = env_.tables.contains("active_row");
            const int variant = (!has_active_row && env_.shape.variant >= 1) ? env_.shape.variant : 1;
            const auto m_live_cap = static_cast<std::uint32_t>(dense::fast_path_cap(variant));
            std::optional<dense::FastPathBindings> b = env_.moe->fast_path_bindings(layer, variant);
            if (b.has_value()) {
                if (b->b_table.has_value()) {
                    b->b_table->clear_unused_rows = true;
                }
                const ttnn::Tensor& route_live = env_.tables.tensor(has_active_row ? "route_live_rows" : "live_rows");
                if (shared != nullptr && !has_active_row) {
                    ttiom::ops::ExpertSharedScales shared_scales;
                    if (shared->w_gate_scales != nullptr) {
                        shared_scales.w_gate_scales = *shared->w_gate_scales;
                    }
                    if (shared->w_up_scales != nullptr) {
                        shared_scales.w_up_scales = *shared->w_up_scales;
                    }
                    if (shared->w_down_scales != nullptr) {
                        shared_scales.w_down_scales = *shared->w_down_scales;
                    }
                    ttiom::ops::route_topk_with_shared(
                        probs_,
                        route_live,
                        *b->slot_map,
                        *b->eligibility,
                        *b->picks_out,
                        *shared->x,
                        *shared->w_gate,
                        *shared->w_up,
                        *shared->w_down,
                        *shared->shared_gate,
                        *shared->out,
                        b->b_table,
                        {.layer = static_cast<std::uint32_t>(layer), .k = 8, .m_live_cap = m_live_cap},
                        {.fidelity = shared->fidelity,
                         .m_live = shared->m_live,
                         .weight_format = shared->weight_format},
                        std::nullopt,
                        route_live,
                        shared_scales);
                    return true;
                }
                std::optional<ttnn::Tensor> active_row;
                if (has_active_row) {
                    active_row = env_.tables.tensor("active_row");
                }
                ttiom::ops::route_topk(
                    probs_,
                    route_live,
                    *b->slot_map,
                    *b->eligibility,
                    *b->picks_out,
                    b->b_table,
                    {.layer = static_cast<std::uint32_t>(layer), .k = 8, .m_live_cap = m_live_cap},
                    active_row);
            }
        }
        return false;
    }

    static int staging_width() { return (kWidth / 2) + kExperts; }

    // At R 32: pages [first, first + width/32) of out_ as a [1,1,32,width] TILE.
    ttnn::Tensor view(std::uint32_t first, std::uint32_t width) const {
        return dense::page_view(out_, ttnn::Shape({1, 1, kTile, width}), first);
    }

    // The layer's [2,048, 288] router ‖ SE gate weight (the file comment), bf16 TILE.
    ttnn::Tensor merged_weight(int layer) const {
        const std::vector<bfloat16> router =
            bf16_values(env_, layer, "mlp.gate.weight", std::size_t{kWidth} * kExperts, "router");
        const std::vector<bfloat16> gate = bf16_values(env_, layer, "mlp.shared_expert_gate.weight", kWidth, "router");
        std::vector<bfloat16> w(std::size_t{kWidth} * kMerged, bfloat16(0.0f));
        for (std::size_t r = 0; r < kWidth; ++r) {
            std::copy_n(
                router.begin() + static_cast<std::ptrdiff_t>(r * kExperts), kExperts, w.begin() + (r * kMerged));
            w[(r * kMerged) + kExperts] = gate[r];
        }
        return ttnn::Tensor::from_vector(
            std::move(w), spec(ttnn::Shape({kWidth, kMerged}), ttnn::DataType::BFLOAT16), &env_.device);
    }

    // Today's unfused router path (qwen4.router.fused=false, R != 32, !precision.router, or Drafter).
    void project_unfused(int layer) {
        ttnn::matmul(
            x_,
            merged_ ? merged_w_.at(layer) : env_.weight(layer, "mlp.gate.weight"),
            false,
            false,
            std::nullopt,
            fp32_logits_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            matmul_,
            std::nullopt,
            std::nullopt,
            merged_ ? out_ : logits_);
        env_.point("router.logits", layer, logits_);
        if (!fp32_logits_) {
            ttnn::typecast(logits_, ttnn::DataType::FLOAT32, std::nullopt, probs_);  // bf16 widens exactly
        }
        // The maximum subtracted, exp and sum in fp32 (fp32_dest_acc_en).
        ttnn::softmax_in_place(probs_, -1, ttnn::SoftmaxDefaultProgramConfig{}, softmax_, true);
        env_.point("router.probs", layer, probs_);
    }

    // Fused OP-ROUTER-PROJ path at R == 32: Direct16c L1 ffn_x_l1 when present (DRAM x_ otherwise), packed
    // [2048, 288] weight, FP32 probs and shared gate. logits_out_ is computed only for a preserving sink that wants
    // router.logits.
    void project_fused(int layer) {
        const ttnn::Tensor& input = env_.buffers.ffn_x_l1.has_value() ? *env_.buffers.ffn_x_l1 : x_;
        std::optional<ttnn::Tensor> live_rows;
        if (env_.tables.contains("live_rows")) {
            live_rows = env_.tables.tensor("live_rows");
        }
        const ttiom::dense::PointSink* points = env_.shape.points;
        const bool want_logits = points != nullptr && points->wants("router.logits");
        std::optional<ttnn::Tensor> logits_arg;
        if (want_logits) {
            logits_arg = logits_out_;
        }
        ttiom::ops::router_proj(
            input,
            packed_w_.at(layer),
            probs_,
            shared_gate_,
            ttiom::ops::RouterProjConfig{.fidelity = tt::tt_metal::MathFidelity::HiFi4, .m_live = 1U},
            live_rows,
            logits_arg);
        if (want_logits) {
            env_.point("router.logits", layer, logits_out_);
        }
        env_.point("router.probs", layer, probs_);
    }

    // Point-active (EagerMode) or unsupported-weight fallback under qwen4.router.fused=true: separate matmuls on
    // mlp.gate.weight and mlp.shared_expert_gate.weight, bitwise equal to the merged matmul.
    void project_separate_fallback(int layer) {
        const auto matmul = [&](const ttnn::Tensor& w, ttnn::Tensor& out) {
            ttnn::matmul(
                x_,
                w,
                false,
                false,
                std::nullopt,
                ttnn::DataType::FLOAT32,
                std::nullopt,
                std::nullopt,
                matmul_,
                std::nullopt,
                std::nullopt,
                out);
        };
        matmul(env_.weight(layer, "mlp.gate.weight"), probs_);
        env_.point("router.logits", layer, probs_);
        matmul(env_.weight(layer, "mlp.shared_expert_gate.weight"), shared_gate_);
        ttnn::softmax_in_place(probs_, -1, ttnn::SoftmaxDefaultProgramConfig{}, softmax_, true);
        env_.point("router.probs", layer, probs_);
    }

    StageEnv& env_;
    // References to the program's buffers, so bind_chunk redirects ffn_x (staging is not carried).
    ttnn::Tensor& x_;        // [1,1,R,2,048] bf16 TILE
    ttnn::Tensor& staging_;  // [1,1,R,1,280] fp32 ROW_MAJOR
    ttnn::Tensor staging_x_;
    bool fp32_logits_;
    bool merged_;                           // the SE gate rides along (merges_se_gate)
    bool fused_mode_;                       // qwen4.router.fused at R == 32 with precision.router
    ttnn::Tensor out_;                      // merged unfused: [1,1,32,288] fp32 TILE, logits ‖ g; else empty
    std::map<int, ttnn::Tensor> merged_w_;  // unfused merged: by loaded layer, merged_weight
    std::map<int, ttnn::Tensor> packed_w_;  // fused: by loaded layer, router_proj-weight-packed [1,1,288,2048]
    ttnn::Tensor probs_;                    // [1,1,R,256] fp32 TILE (merged unfused: out_'s pages 0–7)
    ttnn::Tensor logits_;                   // unfused: [1,1,R,256]: probs_ with fp32 logits, else its own bf16
    ttnn::Tensor shared_gate_;              // fused: [1,1,32,1] fp32 TILE, published through buffers.shared_gate
    ttnn::Tensor logits_out_;               // fused: optional [1,1,32,256] fp32 TILE for router.logits
    ttnn::ComputeKernelConfig matmul_, softmax_;
    int experts_, k_;
    host::ThreadPool* pool_ = nullptr;
};

}  // namespace

std::unique_ptr<dense::RouterStage> make_router(StageEnv& env) { return std::make_unique<Router>(env); }

void pick_rows(
    int experts,
    int k,
    std::span<const float> staging_rows,
    int rows,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights,
    host::ThreadPool* pool) {
    // No bias, route_scale 1: route_rows' weights are then p / (Σ picks' p + 1e-20), HF's renormalization.
    static constexpr std::array<float, kExperts> kZeroBias{};
    if (experts < 0 || experts > kExperts) {
        throw std::invalid_argument("qwen4 pick_rows: " + std::to_string(experts) + " experts, at most 256");
    }
    dense::route_rows(
        staging_rows,
        rows,
        std::span(kZeroBias).first(static_cast<std::size_t>(experts)),
        {.k = k, .route_scale = 1.0f},
        picks,
        weights,
        alternates,
        alternate_weights,
        pool);
}

}  // namespace ttiom::models::qwen4
