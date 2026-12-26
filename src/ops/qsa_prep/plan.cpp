// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_prep/plan.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/work_split.hpp>

namespace ttiom::ops::detail {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::Layout;
using tt::tt_metal::TensorMemoryLayout;
using ttnn::DataType;

[[noreturn]] void fail(const char* name, const std::string& msg) {
    throw std::invalid_argument(std::string("qsa_prep: ") + name + " " + msg);
}

void check_device(const QsaPrepTensorMeta& m, std::uintptr_t dev, const char* name) {
    if (m.device_id == 0) {
        fail(name, "must be on a device");
    }
    if (m.device_id != dev) {
        fail(name, "must be on the same device as q");
    }
}

void check_dram_interleaved(const QsaPrepTensorMeta& m, const char* name) {
    if (m.buffer_type != BufferType::DRAM || m.memory_layout != TensorMemoryLayout::INTERLEAVED) {
        fail(name, "must be DRAM INTERLEAVED");
    }
}

void check_interleaved(const QsaPrepTensorMeta& m, const char* name) {
    if ((m.buffer_type != BufferType::DRAM && m.buffer_type != BufferType::L1) ||
        m.memory_layout != TensorMemoryLayout::INTERLEAVED) {
        fail(name, "must be DRAM or L1 INTERLEAVED");
    }
}

void check_unit_leading(const std::vector<std::uint32_t>& s, std::size_t tail_dims, const char* name) {
    if (s.size() < tail_dims) {
        fail(name, "has insufficient rank");
    }
    for (std::size_t i = 0; i + tail_dims < s.size(); ++i) {
        if (s[i] != 1U) {
            fail(name, "leading batch dimensions must be 1");
        }
    }
}

void check_rope_table(const QsaPrepTensorMeta& m, std::uintptr_t dev, std::uint32_t expected_s, const char* name) {
    check_device(m, dev, name);
    if (m.dtype != DataType::BFLOAT16) {
        fail(name, "dtype must be BFLOAT16");
    }
    if (m.layout != Layout::ROW_MAJOR) {
        fail(name, "layout must be ROW_MAJOR");
    }
    check_dram_interleaved(m, name);
    check_unit_leading(m.shape, 2, name);
    const std::uint32_t rows = m.shape[m.shape.size() - 2];
    const std::uint32_t cols = m.shape[m.shape.size() - 1];
    if (rows == 0 || cols != kQsaPrepRopeDim) {
        fail(name, "shape must be [S, 64] with S >= 1");
    }
    if (expected_s != 0 && rows != expected_s) {
        fail(name, "S dimension must match cos_hi");
    }
}

std::uint32_t check_kv_state(const QsaPrepTensorMeta& m, std::uintptr_t dev, const char* name) {
    check_device(m, dev, name);
    if (m.dtype != DataType::BFLOAT8_B) {
        fail(name, "dtype must be BFLOAT8_B");
    }
    if (m.layout != Layout::TILE) {
        fail(name, "layout must be TILE");
    }
    check_dram_interleaved(m, name);
    if (m.shape.size() != 4 || m.shape[3] != kQsaPrepHeadDim) {
        fail(name, "shape must be [N, 2, S, 256] or [1, 1, T, 256]");
    }
    const std::uint32_t d0 = m.shape[0];
    const std::uint32_t d1 = m.shape[1];
    const std::uint32_t d2 = m.shape[2];
    if (d2 < kQsaPrepRows || (d2 % kQsaPrepRows) != 0) {
        fail(name, "row dimension must be a positive multiple of 32");
    }
    std::uint32_t total = 0;
    if (d0 >= 1U && d1 == kQsaPrepKvHeads) {
        const std::uint64_t per_session = std::uint64_t{kQsaPrepKvHeads} * d2;
        if (std::uint64_t{d0} > std::numeric_limits<std::uint32_t>::max() / per_session) {
            fail(name, "total row count overflows uint32_t");
        }
        total = static_cast<std::uint32_t>(std::uint64_t{d0} * per_session);
    } else if (d0 == 1U && d1 == 1U) {
        total = d2;
    } else {
        fail(name, "shape must be [N, 2, S, 256] (N >= 1) or [1, 1, T, 256]");
    }
    return total;
}

}  // namespace

QsaPrepPlan validate_qsa_prep(const QsaPrepInputMeta& meta, const QsaPrepConfig& cfg) {
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f) {
        fail("eps", "must be finite and > 0");
    }
    const std::uint32_t required_cores = meta.index.has_value() ? kQsaPrepMergedCores : kQsaPrepCores;
    if (static_cast<std::uint64_t>(meta.grid_x) * meta.grid_y < required_cores) {
        fail(
            "grid",
            meta.index.has_value() ? "compute grid must have at least 25 cores"
                                   : "compute grid must have at least 20 cores");
    }

    const std::uintptr_t dev = meta.q.device_id;
    if (dev == 0) {
        fail("q", "must be on a device");
    }

    // q: [1, 1, 32, 4096] FLOAT32 TILE DRAM interleaved.
    if (meta.q.dtype != DataType::FLOAT32) {
        fail("q", "dtype must be FLOAT32");
    }
    if (meta.q.layout != Layout::TILE) {
        fail("q", "layout must be TILE");
    }
    check_dram_interleaved(meta.q, "q");
    if (meta.q.shape != std::vector<std::uint32_t>{1, 1, kQsaPrepRows, kQsaPrepQWidth}) {
        fail("q", "shape must be [1, 1, 32, 4096]");
    }

    // k: [1, 1, 32, 512] FLOAT32 TILE DRAM interleaved.
    check_device(meta.k, dev, "k");
    if (meta.k.dtype != DataType::FLOAT32) {
        fail("k", "dtype must be FLOAT32");
    }
    if (meta.k.layout != Layout::TILE) {
        fail("k", "layout must be TILE");
    }
    check_dram_interleaved(meta.k, "k");
    if (meta.k.shape != std::vector<std::uint32_t>{1, 1, kQsaPrepRows, kQsaPrepKvWidth}) {
        fail("k", "shape must be [1, 1, 32, 512]");
    }

    // v: [1, 1, 32, 512] BFLOAT16 TILE DRAM interleaved.
    check_device(meta.v, dev, "v");
    if (meta.v.dtype != DataType::BFLOAT16) {
        fail("v", "dtype must be BFLOAT16");
    }
    if (meta.v.layout != Layout::TILE) {
        fail("v", "layout must be TILE");
    }
    check_dram_interleaved(meta.v, "v");
    if (meta.v.shape != std::vector<std::uint32_t>{1, 1, kQsaPrepRows, kQsaPrepKvWidth}) {
        fail("v", "shape must be [1, 1, 32, 512]");
    }

    // q_norm: [1, 256] or [1, 4096] BFLOAT16 TILE DRAM/L1 interleaved.
    check_device(meta.q_norm, dev, "q_norm");
    if (meta.q_norm.dtype != DataType::BFLOAT16) {
        fail("q_norm", "dtype must be BFLOAT16");
    }
    if (meta.q_norm.layout != Layout::TILE) {
        fail("q_norm", "layout must be TILE");
    }
    check_interleaved(meta.q_norm, "q_norm");
    check_unit_leading(meta.q_norm.shape, 2, "q_norm");
    const std::uint32_t qn_rows = meta.q_norm.shape[meta.q_norm.shape.size() - 2];
    const std::uint32_t qn_cols = meta.q_norm.shape[meta.q_norm.shape.size() - 1];
    if (qn_rows != 1U || (qn_cols != kQsaPrepHeadDim && qn_cols != kQsaPrepQWidth)) {
        fail("q_norm", "shape must be [1, 256] or [1, 4096]");
    }

    // k_norm: [1, 256] or [1, 512] BFLOAT16 TILE DRAM/L1 interleaved.
    check_device(meta.k_norm, dev, "k_norm");
    if (meta.k_norm.dtype != DataType::BFLOAT16) {
        fail("k_norm", "dtype must be BFLOAT16");
    }
    if (meta.k_norm.layout != Layout::TILE) {
        fail("k_norm", "layout must be TILE");
    }
    check_interleaved(meta.k_norm, "k_norm");
    check_unit_leading(meta.k_norm.shape, 2, "k_norm");
    const std::uint32_t kn_rows = meta.k_norm.shape[meta.k_norm.shape.size() - 2];
    const std::uint32_t kn_cols = meta.k_norm.shape[meta.k_norm.shape.size() - 1];
    if (kn_rows != 1U || (kn_cols != kQsaPrepHeadDim && kn_cols != kQsaPrepKvWidth)) {
        fail("k_norm", "shape must be [1, 256] or [1, 512]");
    }

    // RoPE tables: [S, 64] BFLOAT16 ROW_MAJOR DRAM interleaved, matching S.
    check_rope_table(meta.cos_hi, dev, 0, "cos_hi");
    const std::uint32_t seq_len = meta.cos_hi.shape[meta.cos_hi.shape.size() - 2];
    check_rope_table(meta.sin_hi, dev, seq_len, "sin_hi");
    check_rope_table(meta.cos_lo, dev, seq_len, "cos_lo");
    check_rope_table(meta.sin_lo, dev, seq_len, "sin_lo");

    // positions: [32] or [1, 32] UINT32 ROW_MAJOR DRAM/L1 interleaved.
    check_device(meta.positions, dev, "positions");
    if (meta.positions.dtype != DataType::UINT32) {
        fail("positions", "dtype must be UINT32");
    }
    if (meta.positions.layout != Layout::ROW_MAJOR) {
        fail("positions", "layout must be ROW_MAJOR");
    }
    check_interleaved(meta.positions, "positions");
    const bool pos_1d = (meta.positions.shape.size() == 1 && meta.positions.shape[0] == kQsaPrepRows);
    const bool pos_2d =
        (meta.positions.shape.size() == 2 && meta.positions.shape[0] == 1 && meta.positions.shape[1] == kQsaPrepRows);
    if (!pos_1d && !pos_2d) {
        fail("positions", "shape must be [32] or [1, 32]");
    }

    // kv_rows: [64] or [1, 64] UINT32 ROW_MAJOR DRAM/L1 interleaved.
    check_device(meta.kv_rows, dev, "kv_rows");
    if (meta.kv_rows.dtype != DataType::UINT32) {
        fail("kv_rows", "dtype must be UINT32");
    }
    if (meta.kv_rows.layout != Layout::ROW_MAJOR) {
        fail("kv_rows", "layout must be ROW_MAJOR");
    }
    check_interleaved(meta.kv_rows, "kv_rows");
    const bool kv_1d = (meta.kv_rows.shape.size() == 1 && meta.kv_rows.shape[0] == kQsaPrepKvRowsCount);
    const bool kv_2d =
        (meta.kv_rows.shape.size() == 2 && meta.kv_rows.shape[0] == 1 && meta.kv_rows.shape[1] == kQsaPrepKvRowsCount);
    if (!kv_1d && !kv_2d) {
        fail("kv_rows", "shape must be [64] or [1, 64]");
    }

    // q_out: [1, 16, 32, 256] FLOAT32 TILE DRAM interleaved.
    check_device(meta.q_out, dev, "q_out");
    if (meta.q_out.dtype != DataType::FLOAT32) {
        fail("q_out", "dtype must be FLOAT32");
    }
    if (meta.q_out.layout != Layout::TILE) {
        fail("q_out", "layout must be TILE");
    }
    check_dram_interleaved(meta.q_out, "q_out");
    if (meta.q_out.shape != std::vector<std::uint32_t>{1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}) {
        fail("q_out", "shape must be [1, 16, 32, 256]");
    }

    // k_state, v_state: [N, 2, S_kv, 256] or [1, 1, T_kv, 256] BFLOAT8_B TILE DRAM interleaved, matching total rows.
    const std::uint32_t k_total_rows = check_kv_state(meta.k_state, dev, "k_state");
    const std::uint32_t v_total_rows = check_kv_state(meta.v_state, dev, "v_state");
    if (k_total_rows != v_total_rows) {
        fail("v_state", "total row count must match k_state");
    }

    // Optional live_rows_table: volume-1 UINT32 ROW_MAJOR DRAM/L1 interleaved.
    if (meta.live_rows_table.has_value()) {
        const QsaPrepTensorMeta& lr = *meta.live_rows_table;
        check_device(lr, dev, "live_rows_table");
        if (lr.dtype != DataType::UINT32) {
            fail("live_rows_table", "dtype must be UINT32");
        }
        if (lr.layout != Layout::ROW_MAJOR) {
            fail("live_rows_table", "layout must be ROW_MAJOR");
        }
        check_interleaved(lr, "live_rows_table");
        bool all_one = !lr.shape.empty();
        for (const std::uint32_t d : lr.shape) {
            if (d != 1U) {
                all_one = false;
                break;
            }
        }
        if (!all_one) {
            fail("live_rows_table", "must have volume 1");
        }
    }

    // Output/state non-aliasing: outputs must be pairwise distinct and distinct from all read-only inputs.
    const std::uintptr_t out_q = meta.q_out.buffer_id;
    const std::uintptr_t out_k = meta.k_state.buffer_id;
    const std::uintptr_t out_v = meta.v_state.buffer_id;
    if (out_q != 0 && (out_q == out_k || out_q == out_v)) {
        fail("q_out", "must not alias k_state or v_state");
    }
    if (out_k != 0 && out_k == out_v) {
        fail("k_state", "must not alias v_state");
    }
    const std::array<std::uintptr_t, 11> ro_bufs = {
        meta.q.buffer_id,
        meta.k.buffer_id,
        meta.v.buffer_id,
        meta.q_norm.buffer_id,
        meta.k_norm.buffer_id,
        meta.cos_hi.buffer_id,
        meta.sin_hi.buffer_id,
        meta.cos_lo.buffer_id,
        meta.sin_lo.buffer_id,
        meta.positions.buffer_id,
        meta.kv_rows.buffer_id,
    };
    const std::uintptr_t lr_buf = meta.live_rows_table.has_value() ? meta.live_rows_table->buffer_id : 0U;
    auto check_no_alias_ro = [&](std::uintptr_t b, const char* name) {
        if (b == 0) {
            return;
        }
        for (const std::uintptr_t ro : ro_bufs) {
            if (b == ro) {
                fail(name, "must not alias any input tensor");
            }
        }
        if (lr_buf != 0 && b == lr_buf) {
            fail(name, "must not alias live_rows_table");
        }
    };
    check_no_alias_ro(out_q, "q_out");
    check_no_alias_ro(out_k, "k_state");
    check_no_alias_ro(out_v, "v_state");

    std::optional<QsaIndexPrepPlan> ix_plan;
    if (meta.index.has_value()) {
        const QsaPrepIndexInputMeta& ix = *meta.index;
        check_device(ix.ix_qk, dev, "ix_qk");
        auto to_ix = [](const QsaPrepTensorMeta& m) {
            return QsaTensorMeta{
                .shape = m.shape,
                .dtype = m.dtype,
                .layout = m.layout,
                .buffer_type = m.buffer_type,
                .memory_layout = m.memory_layout,
                .device_id = m.device_id,
                .buffer_id = m.buffer_id,
            };
        };
        QsaIndexPrepInputMeta ix_meta{
            .ix_qk = to_ix(ix.ix_qk),
            .ix_q_norm = to_ix(ix.ix_q_norm),
            .ix_k_norm = to_ix(ix.ix_k_norm),
            .cos_hi = to_ix(meta.cos_hi),
            .sin_hi = to_ix(meta.sin_hi),
            .cos_lo = to_ix(meta.cos_lo),
            .sin_lo = to_ix(meta.sin_lo),
            .positions = to_ix(meta.positions),
            .pool_positions = to_ix(ix.pool_positions),
            .pool_sources = to_ix(ix.pool_sources),
            .pooled_rows = to_ix(ix.pooled_rows),
            .tail_rows = to_ix(ix.tail_rows),
            .ix_q16_out = to_ix(ix.ix_q16_out),
            .tail_state = to_ix(ix.tail_state),
            .pooled_state = to_ix(ix.pooled_state),
            .live_rows_table =
                meta.live_rows_table ? std::optional<QsaTensorMeta>(to_ix(*meta.live_rows_table)) : std::nullopt,
            .grid_x = meta.grid_x,
            .grid_y = meta.grid_y,
        };
        ix_plan =
            validate_qsa_index_prep(ix_meta, QsaIndexPrepConfig{.eps = cfg.eps, .round_mean_bf16 = ix.round_mean_bf16});

        // Cross-aliasing: QSA outputs must not alias any indexer tensor, and indexer outputs must not alias any QSA
        // input tensor (pairwise non-aliasing within each group and against shared inputs is already checked).
        const std::array<std::uintptr_t, 10> ix_all_bufs = {
            ix.ix_qk.buffer_id,
            ix.ix_q_norm.buffer_id,
            ix.ix_k_norm.buffer_id,
            ix.pool_positions.buffer_id,
            ix.pool_sources.buffer_id,
            ix.pooled_rows.buffer_id,
            ix.tail_rows.buffer_id,
            ix.ix_q16_out.buffer_id,
            ix.tail_state.buffer_id,
            ix.pooled_state.buffer_id,
        };
        auto check_qsa_out_no_ix_alias = [&](std::uintptr_t b, const char* name) {
            if (b == 0) {
                return;
            }
            for (const std::uintptr_t ib : ix_all_bufs) {
                if (b == ib) {
                    fail(name, "must not alias any indexer tensor");
                }
            }
        };
        check_qsa_out_no_ix_alias(out_q, "q_out");
        check_qsa_out_no_ix_alias(out_k, "k_state");
        check_qsa_out_no_ix_alias(out_v, "v_state");

        const std::array<std::uintptr_t, 6> qsa_only_ro_bufs = {
            meta.q.buffer_id,
            meta.k.buffer_id,
            meta.v.buffer_id,
            meta.q_norm.buffer_id,
            meta.k_norm.buffer_id,
            meta.kv_rows.buffer_id,
        };
        auto check_ix_out_no_qsa_alias = [&](std::uintptr_t b, const char* name) {
            if (b == 0) {
                return;
            }
            for (const std::uintptr_t qb : qsa_only_ro_bufs) {
                if (b == qb) {
                    fail(name, "must not alias any qsa input tensor");
                }
            }
        };
        check_ix_out_no_qsa_alias(ix.ix_q16_out.buffer_id, "ix_q16_out");
        check_ix_out_no_qsa_alias(ix.tail_state.buffer_id, "tail_state");
        check_ix_out_no_qsa_alias(ix.pooled_state.buffer_id, "pooled_state");
    }

    QsaPrepPlan plan;
    plan.eps = cfg.eps;
    plan.q_norm_replicated = (qn_cols == kQsaPrepQWidth);
    plan.k_norm_replicated = (kn_cols == kQsaPrepKvWidth);
    plan.has_live_rows = meta.live_rows_table.has_value();
    plan.seq_len = seq_len;
    plan.total_kv_rows = k_total_rows;

    const CoreCoord grid{meta.grid_x, meta.grid_y};
    const auto crs = tt::tt_metal::num_cores_to_corerangeset(required_cores, grid, /*row_wise=*/true);
    const std::vector<CoreCoord> cores = corerange_to_cores(crs, required_cores, /*row_wise=*/true);
    for (std::uint32_t h = 0; h < kQsaPrepQHeads; ++h) {
        plan.q_cores[h] = cores[h];
    }
    for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
        plan.k_cores[g] = cores[kQsaPrepQHeads + g];
        plan.v_cores[g] = cores[kQsaPrepQHeads + kQsaPrepKvHeads + g];
    }
    if (ix_plan.has_value()) {
        for (std::uint32_t h = 0; h < kQsaIndexPrepHeads; ++h) {
            ix_plan->q_cores[h] = cores[kQsaPrepCores + h];
        }
        ix_plan->k_core = cores[kQsaPrepCores + kQsaIndexPrepHeads];
        plan.index = *ix_plan;
    }

    plan.q_cb_bytes = QsaPrepCbBytes::q_total(plan.has_live_rows);
    plan.k_cb_bytes = QsaPrepCbBytes::k_total();
    plan.v_cb_bytes = QsaPrepCbBytes::v_total(plan.has_live_rows);
    return plan;
}

}  // namespace ttiom::ops::detail
