// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/types.hpp>

#include "ttiom/ops/qsa_topk.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQsaTopkRows = 32;
constexpr std::uint32_t kQsaTopkK = 512;
constexpr std::uint32_t kQsaTopkAlignBytes = 64;
constexpr std::uint32_t kQsaTopkMaxGridW = 8;
constexpr std::uint32_t kQsaTopkMaxGridH = 8;
constexpr std::uint32_t kQsaTopkMaxL1Keys = 16384;
constexpr std::uint32_t kQsaTopkBf16PadElems = 32;
constexpr std::uint32_t kQsaTopkFp32PadElems = 16;
constexpr std::uint32_t kQsaTopkHistBins = 256;
constexpr std::uint32_t kQsaTopkHistBytes = kQsaTopkHistBins * sizeof(std::uint32_t);  // 1024 B

// Ordered-key images of -inf: any key <= k*NegInfOrdered is -inf or NaN and is excluded from selection.
constexpr std::uint16_t kQsaTopkBf16NegInfOrdered = 0x007FU;
constexpr std::uint32_t kQsaTopkFp32NegInfOrdered = 0x007FFFFFU;

// Monotonic unsigned sortable key transforms:
// - NaN maps to 0 (strictly below -inf)
// - -inf maps to k*NegInfOrdered
// - -0.0 canonicalizes to +0.0
// - Every finite value and +inf maps strictly monotonically above k*NegInfOrdered.
constexpr std::uint16_t bf16_to_ordered(std::uint16_t bits) noexcept {
    if ((bits & 0x7FFFU) > 0x7F80U) {
        return 0U;
    }
    if (bits == 0x8000U) {
        bits = 0U;
    }
    const std::uint16_t mask =
        (bits & 0x8000U) != 0U ? static_cast<std::uint16_t>(0xFFFFU) : static_cast<std::uint16_t>(0x8000U);
    return static_cast<std::uint16_t>(bits ^ mask);
}

constexpr std::uint32_t fp32_to_ordered(std::uint32_t bits) noexcept {
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return 0U;
    }
    if (bits == 0x80000000U) {
        bits = 0U;
    }
    const std::uint32_t mask = (bits & 0x80000000U) != 0U ? 0xFFFFFFFFU : 0x80000000U;
    return bits ^ mask;
}

struct QsaTopkL1Layout {
    std::uint32_t scores_off = 0;
    std::uint32_t scores_bytes = 0;
    std::uint32_t active_off = 0;
    std::uint32_t active_bytes = 0;
    std::uint32_t hist_row_off = 0;
    std::uint32_t hist_row_bytes = 0;
    std::uint32_t hist_col_off = 0;
    std::uint32_t hist_col_bytes = 0;
    std::uint32_t nc_hist_off = 0;
    std::uint32_t nc_hist_bytes = 0;
    std::uint32_t my_hist_off = 0;
    std::uint32_t my_hist_bytes = 0;
    std::uint32_t counts_all_off = 0;
    std::uint32_t counts_all_bytes = 0;
    std::uint32_t bcast_off = 0;
    std::uint32_t bcast_bytes = 0;
    std::uint32_t out_ids_off = 0;
    std::uint32_t out_ids_bytes = 0;
    std::uint32_t split_hist_off = 0;
    std::uint32_t split_hist_bytes = 0;
    std::uint32_t meta_off = 0;
    std::uint32_t meta_bytes = 0;
    std::uint32_t win_stage_off = 0;
    std::uint32_t win_stage_bytes = 0;
    std::uint32_t sync_off = 0;
    std::uint32_t sync_bytes = 0;
    std::uint32_t total_aligned_bytes = 0;
    std::uint32_t cb_alloc_bytes = 0;
};

struct QsaTopkGroupPartition {
    std::uint32_t num_groups = 0;
    std::uint32_t rows_per_group = 0;
    std::uint32_t group_cores = 0;
};

struct QsaTopkActiveGrid {
    std::uint32_t active_w = 0;
    std::uint32_t active_h = 0;
    std::uint32_t active_cores = 0;
};

struct QsaTopkPlan {
    std::uint32_t grid_w = 0;
    std::uint32_t grid_h = 0;
    std::uint32_t total_cores = 0;
    ttnn::DataType scores_dtype = ttnn::DataType::BFLOAT16;
    QsaTopkOrder order = QsaTopkOrder::AscendingId;
    bool is_fp32 = false;
    bool order_desc = false;
    tt::tt_metal::CoreRangeSet worker_grid;
    QsaTopkL1Layout l1;
};

QsaTopkGroupPartition partition_qsa_topk_groups(
    std::uint32_t grid_w, std::uint32_t grid_h, std::uint32_t m_live) noexcept;

QsaTopkActiveGrid partition_qsa_topk_active(
    std::uint32_t grid_w, std::uint32_t rows_per_group, std::uint32_t len_r) noexcept;

bool qsa_topk_use_u16_hist(std::uint32_t chunk_elems, std::uint32_t active_w) noexcept;

QsaTopkPlan plan_qsa_topk(
    std::uint32_t grid_x,
    std::uint32_t grid_y,
    std::uint64_t l1_available_bytes,
    ttnn::DataType scores_dtype,
    QsaTopkOrder order);

}  // namespace ttiom::ops::detail
