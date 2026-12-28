// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_topk/plan.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <tt-metalium/core_coord.hpp>

namespace ttiom::ops::detail {

namespace {

constexpr std::uint32_t align_up(std::uint32_t x, std::uint32_t a) noexcept { return (x + a - 1U) / a * a; }

constexpr std::uint32_t largest_pow2_le(std::uint32_t n) noexcept {
    std::uint32_t p = 1U;
    while ((p << 1U) <= n) {
        p <<= 1U;
    }
    return p;
}

QsaTopkL1Layout compute_l1_layout(std::uint32_t grid_w, std::uint32_t grid_h, bool is_fp32, bool order_desc) noexcept {
    const std::uint32_t total_cores = grid_w * grid_h;
    QsaTopkL1Layout l;
    std::uint32_t off = 0U;
    auto alloc = [&](std::uint32_t raw_bytes, std::uint32_t& out_off, std::uint32_t& out_bytes) {
        out_off = off;
        out_bytes = (raw_bytes == 0U) ? 0U : align_up(raw_bytes, kQsaTopkAlignBytes);
        off += out_bytes;
    };

    const std::uint32_t scores_raw = is_fp32 ? ((kQsaTopkMaxL1Keys + kQsaTopkFp32PadElems) * sizeof(std::uint32_t))
                                             : ((kQsaTopkMaxL1Keys + kQsaTopkBf16PadElems) * sizeof(std::uint16_t));
    alloc(scores_raw, l.scores_off, l.scores_bytes);

    // FP32 uses active[] compaction split equally across master + helper RISCs; BF16 needs no active[] buffer.
    const std::uint32_t active_raw = is_fp32 ? (kQsaTopkMaxL1Keys * sizeof(std::uint32_t)) : 0U;
    alloc(active_raw, l.active_off, l.active_bytes);

    alloc(grid_w * kQsaTopkHistBytes, l.hist_row_off, l.hist_row_bytes);
    alloc(grid_h * kQsaTopkHistBytes, l.hist_col_off, l.hist_col_bytes);
    alloc(kQsaTopkHistBytes, l.nc_hist_off, l.nc_hist_bytes);
    alloc(kQsaTopkHistBytes, l.my_hist_off, l.my_hist_bytes);
    alloc(total_cores * 2U * sizeof(std::uint32_t), l.counts_all_off, l.counts_all_bytes);
    const std::uint32_t bcast_words = std::max(total_cores * 2U + 4U, grid_w * 4U + 4U);
    alloc(bcast_words * sizeof(std::uint32_t), l.bcast_off, l.bcast_bytes);
    // Descending order stores up to kQsaTopkK interleaved OutPair{id, key} (8 B each) in out_ids.
    alloc(
        order_desc ? (kQsaTopkK * 2U * sizeof(std::uint32_t)) : (kQsaTopkK * sizeof(std::uint32_t)),
        l.out_ids_off,
        l.out_ids_bytes);
    alloc(order_desc ? (kQsaTopkHistBins * sizeof(std::uint16_t)) : 0U, l.split_hist_off, l.split_hist_bytes);

    // meta: [m_live, reserved, start_0, len_0, ..., start_31, len_31] = 66 u32 = 264 B -> 320 B.
    alloc((2U + 2U * kQsaTopkRows) * sizeof(std::uint32_t), l.meta_off, l.meta_bytes);

    // win_stage: 32 x 64 B (windows rows) + 64 B (live_rows_table) + 64 B (stats_out) = 2176 B.
    alloc((kQsaTopkRows + 2U) * kQsaTopkAlignBytes, l.win_stage_off, l.win_stage_bytes);

    // sync: 64 B master<->helper control + 64 B multicast semaphore value scratch.
    alloc(2U * kQsaTopkAlignBytes, l.sync_off, l.sync_bytes);

    l.total_aligned_bytes = off;
    l.cb_alloc_bytes = off + kQsaTopkAlignBytes;
    return l;
}

}  // namespace

QsaTopkGroupPartition partition_qsa_topk_groups(
    std::uint32_t grid_w, std::uint32_t grid_h, std::uint32_t m_live) noexcept {
    if (grid_w == 0U || grid_h == 0U || m_live == 0U) {
        return {};
    }
    std::uint32_t desired = 8U;
    if (m_live == 1U) {
        desired = 1U;
    } else if (m_live == 2U) {
        desired = 2U;
    } else if (m_live <= 4U) {
        desired = 4U;
    }
    const std::uint32_t num_groups = std::min(desired, grid_h);
    const std::uint32_t rows_per_group = grid_h / num_groups;
    return QsaTopkGroupPartition{
        .num_groups = num_groups,
        .rows_per_group = rows_per_group,
        .group_cores = rows_per_group * grid_w,
    };
}

QsaTopkActiveGrid partition_qsa_topk_active(
    std::uint32_t grid_w, std::uint32_t rows_per_group, std::uint32_t len_r) noexcept {
    if (grid_w == 0U || rows_per_group == 0U) {
        return {};
    }
    std::uint32_t desired_w = grid_w;
    std::uint32_t desired_h = rows_per_group;
    if (len_r <= 8192U) {
        desired_w = 8U;
        desired_h = 1U;
    } else if (len_r <= 16384U) {
        desired_w = 8U;
        desired_h = 2U;
    } else if (len_r <= 32768U) {
        desired_w = 8U;
        desired_h = 4U;
    }
    const std::uint32_t active_w = std::min(desired_w, grid_w);
    const std::uint32_t active_h = std::min(desired_h, rows_per_group);
    return QsaTopkActiveGrid{
        .active_w = active_w,
        .active_h = active_h,
        .active_cores = active_w * active_h,
    };
}

bool qsa_topk_use_u16_hist(std::uint32_t chunk_elems, std::uint32_t active_w) noexcept {
    return chunk_elems <= kQsaTopkMaxL1Keys &&
           static_cast<std::uint64_t>(chunk_elems) * static_cast<std::uint64_t>(active_w) <= 65535ULL;
}

QsaTopkPlan plan_qsa_topk(
    std::uint32_t grid_x,
    std::uint32_t grid_y,
    std::uint64_t l1_available_bytes,
    ttnn::DataType scores_dtype,
    QsaTopkOrder order) {
    if (scores_dtype != ttnn::DataType::BFLOAT16 && scores_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("qsa_topk: scores dtype must be BFLOAT16 or FLOAT32");
    }
    if (order != QsaTopkOrder::AscendingId && order != QsaTopkOrder::DescendingScore &&
        !(order == QsaTopkOrder::FusedBf16 && scores_dtype == ttnn::DataType::BFLOAT16)) {
        throw std::invalid_argument("qsa_topk: invalid QsaTopkOrder");
    }
    if (grid_x == 0U || grid_y == 0U) {
        throw std::invalid_argument("qsa_topk: compute grid must be non-empty");
    }

    const std::uint32_t grid_w = largest_pow2_le(std::min(kQsaTopkMaxGridW, grid_x));
    const std::uint32_t grid_h = largest_pow2_le(std::min(kQsaTopkMaxGridH, grid_y));
    const bool is_fp32 = (scores_dtype == ttnn::DataType::FLOAT32);
    const bool order_desc = (order != QsaTopkOrder::AscendingId);
    const QsaTopkL1Layout l1 = compute_l1_layout(grid_w, grid_h, is_fp32, order_desc);
    if (std::uint64_t{l1.cb_alloc_bytes} > l1_available_bytes) {
        throw std::invalid_argument("qsa_topk: L1 scratch exceeds available L1");
    }

    QsaTopkPlan plan;
    plan.grid_w = grid_w;
    plan.grid_h = grid_h;
    plan.total_cores = grid_w * grid_h;
    plan.scores_dtype = scores_dtype;
    plan.order = order;
    plan.is_fp32 = is_fp32;
    plan.order_desc = order_desc;
    plan.worker_grid = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {grid_w - 1U, grid_h - 1U}));
    plan.l1 = l1;
    return plan;
}

}  // namespace ttiom::ops::detail
