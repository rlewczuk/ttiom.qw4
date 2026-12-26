// SPDX-License-Identifier: Apache-2.0

#include "model/dense/drafter_prefill.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <tracy/Tracy.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>

#include "dense/tensor_helpers.hpp"
#include "model/dense/gr.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/qsa_tables.hpp"
#include "model/dense/recipe.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_read.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr const char* kFromSessionPending = "drafter_prefill.from_session_pending";
constexpr const char* kShiftFromBackbone = "drafter_prefill.shift_from_backbone";
constexpr const char* kSavePending = "drafter_prefill.save_pending";

using Index = ttsl::SmallVector<std::uint32_t>;
const Index kStep{1, 1, 1, 1};

RecipeOptions drafter_prefill_options(const Recipe& recipe, int drafter_layer) {
    RecipeOptions opt = recipe.options();
    opt.layers = std::vector<int>{drafter_layer};
    opt.top = true;
    return opt;
}

QsaState& require_qsa(Recipe& recipe) {
    auto* qsa = dynamic_cast<QsaState*>(recipe.session_state().qsa.get());
    if (qsa == nullptr || qsa->layers() <= kDrafterQsa) {
        throw std::logic_error("qwen4::DrafterPrefill: QsaState has no Drafter layer");
    }
    return *qsa;
}

PendingRowState& require_pending(Recipe& recipe) {
    auto* pr = dynamic_cast<PendingRowState*>(recipe.session_state().drafter_pending.get());
    if (pr == nullptr) {
        throw std::logic_error("qwen4::DrafterPrefill: SessionState has no PendingRowState");
    }
    return *pr;
}

const dense::Weights& require_weights(const Recipe& recipe) {
    const dense::Weights* w = recipe.drafter_weights();
    if (w == nullptr) {
        throw std::logic_error("qwen4::DrafterPrefill: recipe has no Drafter weights");
    }
    return *w;
}

}  // namespace

DrafterPrefill::DrafterPrefill(dense::ShapeEnv& shape, Recipe& recipe, Program& backbone) :
    backbone_(backbone),
    drafter_layer_(recipe.args().num_hidden_layers),
    R_(shape.R),
    qsa_state_(require_qsa(recipe)),
    pending_row_(require_pending(recipe)),
    options_(drafter_prefill_options(recipe, drafter_layer_)),
    tables_(shape.device, shape.R),
    env_{
        .device = shape.device,
        .args = recipe.args(),
        .weights = require_weights(recipe),
        .options = options_,
        .buffers = backbone.buffers(),
        .tables = tables_,
        .R = shape.R,
        .precision = recipe.precision(),
        .shape = shape,
        .state = recipe.session_state(),
        .gr_fused = recipe.gr_fused(),
        .gr_deferred_norm = false,
        .qsa_score_fp32 = false,
        .qsa_topk_desc = false,
        .gdn_fuse = {}},
    eps_(static_cast<float>(recipe.args().rms_norm_eps)),
    hc32_(recipe.precision().hc),
    fc_emb_mm_(
        env_,
        "mtp.fc_embedding.weight",
        &env_.top("mtp.fc_embedding.weight"),
        hc32_ ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2,
        ttnn::DataType::FLOAT32,
        hc32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
    fc_hid_mm_(
        env_,
        "mtp.fc_hidden.weight",
        &env_.top("mtp.fc_hidden.weight"),
        hc32_ ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2,
        ttnn::DataType::FLOAT32,
        hc32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16) {
    if (shape.R <= 32) {
        throw std::invalid_argument("qwen4::DrafterPrefill: requires R > 32, got " + std::to_string(shape.R));
    }
    const auto r = static_cast<std::uint32_t>(shape.R);
    const auto sets = static_cast<std::uint32_t>(qsa_state_.sets());
    tables_.add(kFromSessionPending, {sets});
    tables_.add(kShiftFromBackbone, {r});
    tables_.add(kSavePending, {r});

    Buffers& b = backbone.buffers();
    gr_read_attn_ = make_gr_read(
        env_,
        GrReadSpec{
            .points = "attn",
            .weights = "attn_hyper_connection.",
            .top = false,
            .in = b.mid,
            .x = &b.attn_x,
            .x32 = b.attn_x32,
            .post = &b.attn_post,
            .share = backbone.slots().gr_read_attn.get(),
            .reuse_in_as_g = true});
    qsa_ = make_drafter_qsa(env_, drafter_layer_, /*kv_only=*/true);
}

void DrafterPrefill::warm() {
    ChunkFillPlan empty;
    execute(empty, /*force_run=*/true);
}

void DrafterPrefill::run(const ChunkFillPlan& plan) { execute(plan, /*force_run=*/false); }

void DrafterPrefill::execute(const ChunkFillPlan& plan, bool force_run) {
    ZoneScopedN("ttiom.drafter_prefill.run");
    auto& fsp = tables_.host(kFromSessionPending, 0);
    auto& sfb = tables_.host(kShiftFromBackbone, 0);
    auto& sp = tables_.host(kSavePending, 0);
    std::fill(fsp.begin(), fsp.end(), ops::skip_row);
    std::fill(sfb.begin(), sfb.end(), ops::skip_row);
    std::fill(sp.begin(), sp.end(), ops::skip_row);

    if (plan.save_pending_row >= 0) {
        sp[static_cast<std::size_t>(plan.save_pending_row)] = static_cast<std::uint32_t>(plan.session);
    }
    if (plan.has_boundary && plan.fill_rows > 0) {
        fsp[static_cast<std::size_t>(plan.session)] = 0U;
        for (int i = 0; i < plan.fill_rows - 1; ++i) {
            sfb[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i + 1);
        }
    }
    const QsaTables q = qsa_tables_rows(plan.qsa_rows, R_, qsa_state_.sets(), qsa_state_.S(), qsa_state_.tail_slots());
    fill_qsa_tables(*qsa_, q, 0, tables_);
    tables_.write(0);

    Buffers& b = backbone_.buffers();
    std::optional<ttnn::Tensor> h_shift_tile;
    if (plan.has_boundary && plan.fill_rows > 0) {
        ttnn::Tensor h_shift_rm = ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(R_), static_cast<std::uint32_t>(kStreams * kWidth)}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::ROW_MAJOR,
            std::ref(env_.device),
            tt::tt_metal::MemoryConfig{});
        // Read boundary row from PendingRowState before overwriting PendingRowState with this chunk's last row.
        ops::write_rows(pending_row_.tensor(), tables_.tensor(kFromSessionPending), h_shift_rm, 0);
        ops::read_tile_rows(b.streams, tables_.tensor(kShiftFromBackbone), h_shift_rm, 0);
        ops::read_tile_rows(b.streams, tables_.tensor(kSavePending), pending_row_.tensor(), 0);
        h_shift_tile = ttnn::tilize_with_zero_padding(h_shift_rm);
        h_shift_rm.deallocate();
    } else {
        ops::read_tile_rows(b.streams, tables_.tensor(kSavePending), pending_row_.tensor(), 0);
    }

    if (!force_run && plan.fill_rows == 0) {
        return;
    }

    ttnn::Tensor& h_in = h_shift_tile ? *h_shift_tile : b.streams;
    env_.point("mtp.h", drafter_layer_, h_in);

    // Fuse into b.mid (free after layer 39's ffn_tail_last), reusing b.attn_y, b.ffn_x32/ffn_x, b.routed, b.ffn_y,
    // b.shared_y.
    ttnn::Tensor& e0_f32 = b.attn_y;
    ttnn::Tensor& enorm_out = hc32_ ? b.ffn_x32 : b.ffn_x;
    ttnn::Tensor& emb_proj = b.routed;
    ttnn::Tensor& hid_proj = b.ffn_y;
    ttnn::Tensor& stream_f32 = b.shared_y;

    ttnn::typecast(ttnn::tilize_with_zero_padding(b.e0), ttnn::DataType::FLOAT32, std::nullopt, e0_f32);
    ops::block_norm(e0_f32, env_.top("mtp.pre_fc_norm_embedding.weight"), eps_, enorm_out, 0, true);
    env_.point("mtp.enorm", drafter_layer_, enorm_out);
    fc_emb_mm_.run(enorm_out, env_.top("mtp.fc_embedding.weight"), emb_proj);
    env_.point("mtp.emb", drafter_layer_, emb_proj);

    const ttnn::Tensor& fc_hid_w = env_.top("mtp.fc_hidden.weight");
    const auto tile_rows = static_cast<std::uint32_t>(R_ / 32);
    constexpr std::uint32_t kStreamTiles = kWidth / 32;            // 64
    constexpr std::uint32_t kFullTiles = kStreams * kStreamTiles;  // 256
    constexpr std::uint32_t kTileValues = 1024;
    const auto page_rows = [&](const ttnn::Tensor& t, std::uint32_t tiles) {
        return dense::page_view(t, ttnn::Shape({1, tile_rows, tiles, kTileValues}), 0, ttnn::Layout::ROW_MAJOR);
    };
    ttnn::Tensor mid_pages = page_rows(b.mid, kFullTiles);
    ttnn::Tensor stream_f32_pages = page_rows(stream_f32, kStreamTiles);
    if (hc32_) {
        ops::block_norm(h_in, env_.top("mtp.pre_fc_norm_hidden.weight"), eps_, b.mid, 0, true);
        if (h_shift_tile) {
            h_shift_tile->deallocate();
            h_shift_tile.reset();
        }
        env_.point("mtp.hnorm", drafter_layer_, b.mid);
        for (int s = 0; s < kStreams; ++s) {
            const auto t0 = static_cast<std::uint32_t>(s) * kStreamTiles;
            const auto t1 = t0 + kStreamTiles;
            ttnn::slice(
                mid_pages,
                Index{0, 0, t0, 0},
                Index{1, tile_rows, t1, kTileValues},
                kStep,
                std::nullopt,
                stream_f32_pages);
            fc_hid_mm_.run(stream_f32, fc_hid_w, hid_proj);
            add(emb_proj, hid_proj, stream_f32);
            ttnn::experimental::slice_write(
                stream_f32_pages, mid_pages, Index{0, 0, t0, 0}, Index{1, tile_rows, t1, kTileValues}, kStep);
        }
    } else {
        ttnn::Tensor hnorm_bf16 = scratch(env_, kStreams * kWidth, ttnn::DataType::BFLOAT16);
        ops::block_norm(h_in, env_.top("mtp.pre_fc_norm_hidden.weight"), eps_, hnorm_bf16, 0, true);
        if (h_shift_tile) {
            h_shift_tile->deallocate();
            h_shift_tile.reset();
        }
        env_.point("mtp.hnorm", drafter_layer_, hnorm_bf16);
        ttnn::Tensor& stream_bf16 = b.ffn_x;
        const ttnn::Tensor hnorm_pages = page_rows(hnorm_bf16, kFullTiles);
        ttnn::Tensor stream_bf16_pages = page_rows(stream_bf16, kStreamTiles);
        for (int s = 0; s < kStreams; ++s) {
            const auto t0 = static_cast<std::uint32_t>(s) * kStreamTiles;
            const auto t1 = t0 + kStreamTiles;
            ttnn::slice(
                hnorm_pages,
                Index{0, 0, t0, 0},
                Index{1, tile_rows, t1, kTileValues},
                kStep,
                std::nullopt,
                stream_bf16_pages);
            fc_hid_mm_.run(stream_bf16, fc_hid_w, hid_proj);
            add(emb_proj, hid_proj, stream_f32);
            ttnn::experimental::slice_write(
                stream_f32_pages, mid_pages, Index{0, 0, t0, 0}, Index{1, tile_rows, t1, kTileValues}, kStep);
        }
        hnorm_bf16.deallocate();
    }
    env_.point("in", drafter_layer_, b.mid);

    gr_read_attn_->run(drafter_layer_);
    qsa_run_kv_only(*qsa_, drafter_layer_);
}

}  // namespace ttiom::models::qwen4
