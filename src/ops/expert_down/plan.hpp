// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttiom/ops/expert_down.hpp"

namespace ttiom::ops::detail {

inline constexpr std::uint32_t kExpertDownTile = 32U;
inline constexpr std::uint32_t kExpertDownMaxKb = 16U;
inline constexpr std::uint32_t kExpertDownAlign = 64U;
inline constexpr std::uint32_t kExpertDownCodeTileBytes = 512U;
inline constexpr std::uint32_t kExpertDownBf16TileBytes = 2048U;
inline constexpr std::uint32_t kExpertDownFp32TileBytes = 4096U;

struct ExpertDownCbLayout {
    std::uint32_t w = 0;         // cb_w: ring_w * kb * 512 B (Bfp4_b without exponent section)
    std::uint32_t s = 0;         // cb_s: ring_w * 2048 B (BF16 S^T scale tiles)
    std::uint32_t a = 0;         // cb_a: ring_a * kb * 2048 B (BF16 PK=2 group-split activations)
    std::uint32_t dec = 0;       // cb_dec: kb * 2048 B (BF16 decoded E2M1 tiles V^T)
    std::uint32_t acc = 0;       // cb_acc: 1 * 4096 B (FP32 stripe accumulator, UnpackToDestFp32)
    std::uint32_t y = 0;         // cb_y: 1 * 4096 B (FP32 expert accumulator for NSO > 1, UnpackToDestFp32)
    std::uint32_t out = 0;       // cb_out: 2 * 4096 B (FP32 final output)
    std::uint32_t page_stg = 0;  // cb_page_stg: 2 * align_up_64((kb/2) * 1088 B) double-buffered staging
    std::uint32_t h_stg = 0;     // cb_h_stg: ring_h * kb * 2048 B (raw h broadcast staging)
    std::uint32_t idx_r = 0;     // cb_idx_r: NCRISC idx + active slot_of scratch
    std::uint32_t idx_w = 0;     // cb_idx_w: BRISC idx + active group_of + live_rows scratch
    std::uint32_t meta = 0;      // cb_meta: 64 B {active, m_live} BRISC -> TRISC

    [[nodiscard]] std::uint64_t total() const noexcept {
        return std::uint64_t{w} + s + a + dec + acc + y + out + page_stg + h_stg + idx_r + idx_w + meta;
    }
};

constexpr std::uint32_t align_up_64(std::uint32_t n) noexcept {
    return (n + (kExpertDownAlign - 1U)) & ~(kExpertDownAlign - 1U);
}

constexpr ExpertDownCbLayout expert_down_cb_layout(
    std::uint32_t kb,
    std::uint32_t g,
    std::uint32_t idx_page_bytes,
    std::uint32_t ring_w_slots,
    std::uint32_t ring_a_slots,
    std::uint32_t ring_h_slots) noexcept {
    const std::uint32_t raw_idx = align_up_64(idx_page_bytes > (g * 2U) ? idx_page_bytes : (g * 2U));
    const std::uint32_t scratch = raw_idx + align_up_64(g * 2U) + kExpertDownAlign;
    const std::uint32_t page_stg_bytes = 2U * align_up_64((kb / 2U) * kExpertDownCodedPageBytes);
    return ExpertDownCbLayout{
        .w = ring_w_slots * kb * kExpertDownCodeTileBytes,
        .s = ring_w_slots * kExpertDownBf16TileBytes,
        .a = ring_a_slots * kb * kExpertDownBf16TileBytes,
        .dec = kb * kExpertDownBf16TileBytes,
        .acc = kExpertDownFp32TileBytes,
        .y = kExpertDownFp32TileBytes,
        .out = 2U * kExpertDownFp32TileBytes,
        .page_stg = page_stg_bytes,
        .h_stg = ring_h_slots * kb * kExpertDownBf16TileBytes,
        .idx_r = scratch,
        .idx_w = scratch + kExpertDownAlign,
        .meta = kExpertDownAlign,
    };
}

// Validates all expert_down tensor and config arguments, returning the validated ExpertDownPlan.
// Throws std::invalid_argument on any contract violation.
ExpertDownPlan validate_expert_down_args(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const ExpertDownConfig& cfg,
    const std::optional<ttnn::Tensor>& live_rows_table);

}  // namespace ttiom::ops::detail
