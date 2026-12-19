// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_index_prep/plan.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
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
    throw std::invalid_argument(std::string("qsa_index_prep: ") + name + " " + msg);
}

void check_device(const QsaTensorMeta& m, std::uintptr_t dev, const char* name) {
    if (m.device_id == 0) {
        fail(name, "must be on a device");
    }
    if (m.device_id != dev) {
        fail(name, "must be on the same device as ix_qk");
    }
}

void check_dram_interleaved(const QsaTensorMeta& m, const char* name) {
    if (m.buffer_type != BufferType::DRAM || m.memory_layout != TensorMemoryLayout::INTERLEAVED) {
        fail(name, "must be DRAM INTERLEAVED");
    }
}

void check_interleaved(const QsaTensorMeta& m, const char* name) {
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

void check_row_id_table(const QsaTensorMeta& m, std::uintptr_t dev, const char* name) {
    check_device(m, dev, name);
    if (m.dtype != DataType::UINT32) {
        fail(name, "dtype must be UINT32");
    }
    if (m.layout != Layout::ROW_MAJOR) {
        fail(name, "layout must be ROW_MAJOR");
    }
    check_interleaved(m, name);
    const bool ok_1d = (m.shape.size() == 1 && m.shape[0] == kQsaIndexPrepRows);
    const bool ok_2d = (m.shape.size() == 2 && m.shape[0] == 1 && m.shape[1] == kQsaIndexPrepRows);
    if (!ok_1d && !ok_2d) {
        fail(name, "shape must be [32] or [1, 32]");
    }
}

void check_rope_table(const QsaTensorMeta& m, std::uintptr_t dev, std::uint32_t expected_s, const char* name) {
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
    if (rows == 0 || cols != kQsaIndexPrepRopeDim) {
        fail(name, "shape must be [S, 64] with S >= 1");
    }
    if (expected_s != 0 && rows != expected_s) {
        fail(name, "S dimension must match cos_hi");
    }
}

}  // namespace

QsaIndexPrepPlan validate_qsa_index_prep(const QsaIndexPrepInputMeta& meta, const QsaIndexPrepConfig& cfg) {
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f) {
        fail("eps", "must be finite and > 0");
    }
    if (static_cast<std::uint64_t>(meta.grid_x) * meta.grid_y < kQsaIndexPrepCores) {
        fail("grid", "compute grid must have at least 5 cores");
    }

    const std::uintptr_t dev = meta.ix_qk.device_id;
    if (dev == 0) {
        fail("ix_qk", "must be on a device");
    }

    // ix_qk: [1, 1, 32, 640] FLOAT32 TILE DRAM interleaved.
    if (meta.ix_qk.dtype != DataType::FLOAT32) {
        fail("ix_qk", "dtype must be FLOAT32");
    }
    if (meta.ix_qk.layout != Layout::TILE) {
        fail("ix_qk", "layout must be TILE");
    }
    check_dram_interleaved(meta.ix_qk, "ix_qk");
    if (meta.ix_qk.shape != std::vector<std::uint32_t>{1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}) {
        fail("ix_qk", "shape must be [1, 1, 32, 640]");
    }

    // ix_q_norm: [1, 128] or [1, 512] BFLOAT16 TILE DRAM/L1 interleaved.
    check_device(meta.ix_q_norm, dev, "ix_q_norm");
    if (meta.ix_q_norm.dtype != DataType::BFLOAT16) {
        fail("ix_q_norm", "dtype must be BFLOAT16");
    }
    if (meta.ix_q_norm.layout != Layout::TILE) {
        fail("ix_q_norm", "layout must be TILE");
    }
    check_interleaved(meta.ix_q_norm, "ix_q_norm");
    check_unit_leading(meta.ix_q_norm.shape, 2, "ix_q_norm");
    const std::uint32_t qn_rows = meta.ix_q_norm.shape[meta.ix_q_norm.shape.size() - 2];
    const std::uint32_t qn_cols = meta.ix_q_norm.shape[meta.ix_q_norm.shape.size() - 1];
    if (qn_rows != 1U || (qn_cols != kQsaIndexPrepHeadDim && qn_cols != kQsaIndexPrepQWidth)) {
        fail("ix_q_norm", "shape must be [1, 128] or [1, 512]");
    }

    // ix_k_norm: [1, 128] BFLOAT16 TILE DRAM/L1 interleaved.
    check_device(meta.ix_k_norm, dev, "ix_k_norm");
    if (meta.ix_k_norm.dtype != DataType::BFLOAT16) {
        fail("ix_k_norm", "dtype must be BFLOAT16");
    }
    if (meta.ix_k_norm.layout != Layout::TILE) {
        fail("ix_k_norm", "layout must be TILE");
    }
    check_interleaved(meta.ix_k_norm, "ix_k_norm");
    check_unit_leading(meta.ix_k_norm.shape, 2, "ix_k_norm");
    if (meta.ix_k_norm.shape[meta.ix_k_norm.shape.size() - 2] != 1U ||
        meta.ix_k_norm.shape[meta.ix_k_norm.shape.size() - 1] != kQsaIndexPrepHeadDim) {
        fail("ix_k_norm", "shape must be [1, 128]");
    }

    // RoPE tables: [S, 64] BFLOAT16 ROW_MAJOR DRAM interleaved, matching S.
    check_rope_table(meta.cos_hi, dev, 0, "cos_hi");
    const std::uint32_t seq_len = meta.cos_hi.shape[meta.cos_hi.shape.size() - 2];
    check_rope_table(meta.sin_hi, dev, seq_len, "sin_hi");
    check_rope_table(meta.cos_lo, dev, seq_len, "cos_lo");
    check_rope_table(meta.sin_lo, dev, seq_len, "sin_lo");

    // Step tables: [32] or [1, 32] UINT32 ROW_MAJOR DRAM/L1 interleaved.
    check_row_id_table(meta.positions, dev, "positions");
    check_row_id_table(meta.pool_positions, dev, "pool_positions");
    check_row_id_table(meta.pooled_rows, dev, "pooled_rows");
    check_row_id_table(meta.tail_rows, dev, "tail_rows");

    // pool_sources: [32, 4] or [128] UINT32 ROW_MAJOR DRAM/L1 interleaved.
    check_device(meta.pool_sources, dev, "pool_sources");
    if (meta.pool_sources.dtype != DataType::UINT32) {
        fail("pool_sources", "dtype must be UINT32");
    }
    if (meta.pool_sources.layout != Layout::ROW_MAJOR) {
        fail("pool_sources", "layout must be ROW_MAJOR");
    }
    check_interleaved(meta.pool_sources, "pool_sources");
    const bool ps_2d = (meta.pool_sources.shape == std::vector<std::uint32_t>{kQsaIndexPrepRows, kQsaIndexPrepRatio});
    const bool ps_1d = (meta.pool_sources.shape == std::vector<std::uint32_t>{kQsaIndexPrepRows * kQsaIndexPrepRatio});
    if (!ps_2d && !ps_1d) {
        fail("pool_sources", "shape must be [32, 4] or [128]");
    }

    // ix_q16_out: [1, 4, 32, 128] BFLOAT16 TILE DRAM interleaved.
    check_device(meta.ix_q16_out, dev, "ix_q16_out");
    if (meta.ix_q16_out.dtype != DataType::BFLOAT16) {
        fail("ix_q16_out", "dtype must be BFLOAT16");
    }
    if (meta.ix_q16_out.layout != Layout::TILE) {
        fail("ix_q16_out", "layout must be TILE");
    }
    check_dram_interleaved(meta.ix_q16_out, "ix_q16_out");
    if (meta.ix_q16_out.shape !=
        std::vector<std::uint32_t>{1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}) {
        fail("ix_q16_out", "shape must be [1, 4, 32, 128]");
    }

    // tail_state: [1, 1, T*N, 128] FLOAT32 ROW_MAJOR DRAM interleaved, T*N >= 4.
    check_device(meta.tail_state, dev, "tail_state");
    if (meta.tail_state.dtype != DataType::FLOAT32) {
        fail("tail_state", "dtype must be FLOAT32");
    }
    if (meta.tail_state.layout != Layout::ROW_MAJOR) {
        fail("tail_state", "layout must be ROW_MAJOR");
    }
    check_dram_interleaved(meta.tail_state, "tail_state");
    check_unit_leading(meta.tail_state.shape, 2, "tail_state");
    const std::uint32_t tail_num_rows = meta.tail_state.shape[meta.tail_state.shape.size() - 2];
    const std::uint32_t tail_cols = meta.tail_state.shape[meta.tail_state.shape.size() - 1];
    if (tail_num_rows < kQsaIndexPrepRatio || tail_cols != kQsaIndexPrepHeadDim) {
        fail("tail_state", "shape must be [1, 1, T*N, 128] with T*N >= 4");
    }

    // pooled_state: [1, 1, N*S/4 + 32, 128] BFLOAT8_B TILE DRAM interleaved, rows >= 32 and multiple of 32.
    check_device(meta.pooled_state, dev, "pooled_state");
    if (meta.pooled_state.dtype != DataType::BFLOAT8_B) {
        fail("pooled_state", "dtype must be BFLOAT8_B");
    }
    if (meta.pooled_state.layout != Layout::TILE) {
        fail("pooled_state", "layout must be TILE");
    }
    check_dram_interleaved(meta.pooled_state, "pooled_state");
    check_unit_leading(meta.pooled_state.shape, 2, "pooled_state");
    const std::uint32_t pooled_num_rows = meta.pooled_state.shape[meta.pooled_state.shape.size() - 2];
    const std::uint32_t pooled_cols = meta.pooled_state.shape[meta.pooled_state.shape.size() - 1];
    if (pooled_num_rows < kQsaIndexPrepRows || (pooled_num_rows % kQsaIndexPrepRows) != 0 ||
        pooled_cols != kQsaIndexPrepHeadDim) {
        fail("pooled_state", "shape must be [1, 1, M, 128] with M a positive multiple of 32");
    }

    // Optional live_rows_table: [1] UINT32 ROW_MAJOR DRAM/L1 interleaved.
    if (meta.live_rows_table.has_value()) {
        const QsaTensorMeta& lr = *meta.live_rows_table;
        check_device(lr, dev, "live_rows_table");
        if (lr.dtype != DataType::UINT32) {
            fail("live_rows_table", "dtype must be UINT32");
        }
        if (lr.layout != Layout::ROW_MAJOR) {
            fail("live_rows_table", "layout must be ROW_MAJOR");
        }
        check_interleaved(lr, "live_rows_table");
        std::uint64_t vol = lr.shape.empty() ? 0U : 1U;
        for (const std::uint32_t d : lr.shape) {
            vol *= d;
        }
        if (vol != 1U) {
            fail("live_rows_table", "must have volume 1");
        }
    }

    // Output/state non-aliasing: outputs must be pairwise distinct and distinct from all read-only inputs.
    const std::uintptr_t out_q = meta.ix_q16_out.buffer_id;
    const std::uintptr_t out_tail = meta.tail_state.buffer_id;
    const std::uintptr_t out_pooled = meta.pooled_state.buffer_id;
    if (out_q != 0 && (out_q == out_tail || out_q == out_pooled)) {
        fail("ix_q16_out", "must not alias tail_state or pooled_state");
    }
    if (out_tail != 0 && out_tail == out_pooled) {
        fail("tail_state", "must not alias pooled_state");
    }
    const std::array<std::uintptr_t, 12> ro_bufs = {
        meta.ix_qk.buffer_id,
        meta.ix_q_norm.buffer_id,
        meta.ix_k_norm.buffer_id,
        meta.cos_hi.buffer_id,
        meta.sin_hi.buffer_id,
        meta.cos_lo.buffer_id,
        meta.sin_lo.buffer_id,
        meta.positions.buffer_id,
        meta.pool_positions.buffer_id,
        meta.pool_sources.buffer_id,
        meta.pooled_rows.buffer_id,
        meta.tail_rows.buffer_id,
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
    check_no_alias_ro(out_q, "ix_q16_out");
    check_no_alias_ro(out_tail, "tail_state");
    check_no_alias_ro(out_pooled, "pooled_state");

    QsaIndexPrepPlan plan;
    plan.eps = cfg.eps;
    plan.round_mean_bf16 = cfg.round_mean_bf16;
    plan.q_norm_width = qn_cols;
    plan.pool_sources_2d = ps_2d;
    plan.has_live_rows = meta.live_rows_table.has_value();
    plan.seq_len = seq_len;
    plan.tail_num_rows = tail_num_rows;
    plan.pooled_num_rows = pooled_num_rows;

    const CoreCoord grid{meta.grid_x, meta.grid_y};
    const auto crs = tt::tt_metal::num_cores_to_corerangeset(kQsaIndexPrepCores, grid, /*row_wise=*/true);
    const std::vector<CoreCoord> cores = corerange_to_cores(crs, kQsaIndexPrepCores, /*row_wise=*/true);
    for (std::uint32_t h = 0; h < kQsaIndexPrepHeads; ++h) {
        plan.q_cores[h] = cores[h];
    }
    plan.k_core = cores[kQsaIndexPrepHeads];

    // Per-core CB budgets (shared with qsa_index_prep.cpp CB descriptors via QsaIndexPrepCbBytes).
    plan.q_cb_bytes = QsaIndexPrepCbBytes::q_total(plan.has_live_rows);
    plan.k_cb_bytes = QsaIndexPrepCbBytes::k_total();
    return plan;
}

}  // namespace ttiom::ops::detail
