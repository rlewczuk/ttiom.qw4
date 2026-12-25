// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttiom/ops/bfp4_expert_down.hpp"

namespace ttiom::ops::detail {

inline constexpr std::uint32_t kBfp4ExpertDownTile = 32U;
inline constexpr std::uint32_t kBfp4ExpertDownMaxKb = 16U;
inline constexpr std::uint32_t kBfp4ExpertDownRingW = 4U;
inline constexpr std::uint32_t kBfp4ExpertDownRingH = 8U;
inline constexpr std::uint32_t kBfp4ExpertDownAlign = 64U;
inline constexpr std::uint32_t kBfp4ExpertDownBf16TileBytes = 2048U;
inline constexpr std::uint32_t kBfp4ExpertDownFp32TileBytes = 4096U;

struct Bfp4ExpertDownCbLayout {
    std::uint32_t w = 0;
    std::uint32_t w1 = 0;
    std::uint32_t h = 0;
    std::uint32_t out = 0;
    std::uint32_t idx_r = 0;
    std::uint32_t idx_w = 0;
    std::uint32_t meta = 0;

    [[nodiscard]] std::uint64_t total() const noexcept {
        return std::uint64_t{w} + w1 + h + out + idx_r + idx_w + meta;
    }
};

inline std::uint32_t align_up_64(std::uint32_t n) noexcept {
    return (n + (kBfp4ExpertDownAlign - 1U)) & ~(kBfp4ExpertDownAlign - 1U);
}

inline Bfp4ExpertDownCbLayout bfp4_expert_down_cb_layout(
    std::uint32_t kb,
    std::uint32_t g,
    std::uint32_t idx_page_bytes,
    std::uint32_t ring_w_slots,
    std::uint32_t ring_h_slots) noexcept {
    const std::uint32_t raw_idx = align_up_64(idx_page_bytes > (g * 2U) ? idx_page_bytes : (g * 2U));
    const std::uint32_t scratch = raw_idx + align_up_64(g * 2U) + kBfp4ExpertDownAlign;
    const std::uint32_t w_bytes = ring_w_slots * kb * kBfp4ExpertDownPageBytes;
    return Bfp4ExpertDownCbLayout{
        .w = w_bytes,
        .w1 = w_bytes,
        .h = ring_h_slots * kb * kBfp4ExpertDownBf16TileBytes,
        .out = 2U * kBfp4ExpertDownFp32TileBytes,
        .idx_r = scratch,
        .idx_w = scratch + kBfp4ExpertDownAlign,  // extra 64 B for live_rows_table read
        .meta = kBfp4ExpertDownAlign,
    };
}

// Validates all bfp4_expert_down tensor and config arguments, returning the validated Bfp4ExpertDownPlan.
// Throws std::invalid_argument on any contract violation.
Bfp4ExpertDownPlan validate_bfp4_expert_down_args(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg,
    const std::optional<ttnn::Tensor>& live_rows_table);

}  // namespace ttiom::ops::detail
