// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kExpertDownCodedPageBytes = 1088U;
inline constexpr std::uint32_t kExpertDownCodedPageWords = 272U;
inline constexpr std::uint16_t kExpertDownPad = 0xFFFFU;

struct ExpertDownConfig {
    std::uint32_t m_live = 32U;  // active rows in [1, 32] when live_rows_table is absent (default all live)
};

struct ExpertDownPlan {
    std::uint32_t g = 0;
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t slot_pages = 0;  // P = (N / 32) * (K / 64)
    std::uint32_t kb = 0;          // min(kt, 16)
    std::uint32_t nso = 0;         // ceil(kt / 16)
    std::uint32_t ring_w_slots = 0;
    std::uint32_t ring_a_slots = 0;
    std::uint32_t ring_h_slots = 0;
    std::uint32_t banks = 0;
    std::uint32_t cores_per_bank = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t max_cols_per_core = 0;
    std::uint32_t m_live = 32U;
    bool out_l1_sharded = false;
    bool used_spread10 = false;
    std::uint64_t cb_bytes = 0;
    tt::tt_metal::CoreRangeSet worker_grid;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_col_start;
    std::vector<std::uint32_t> core_col_count;
    std::vector<std::uint32_t> core_bank_phase;
};

constexpr bool is_supported_expert_down_g(std::uint32_t g) noexcept {
    return g == 8U || g == 16U || g == 32U || g == 64U || g == 128U;
}

// Builds and validates an ExpertDownPlan on host without opening a device.
ExpertDownPlan plan_expert_down(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const ExpertDownConfig& cfg = {},
    bool out_l1_sharded = false);

// Builds a standalone ProgramDescriptor for expert_down (reusable for disjoint-core merges such as
// expert_down_with_shared). Validates inputs and throws std::invalid_argument on mismatch.
tt::tt_metal::ProgramDescriptor make_expert_down_descriptor(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const ExpertDownConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

// Column-owning MXFP4 Coded Form down projection with bsfp4 SFPU decode (SFPLUTFP32 via SFPLOADMACRO,
// forced-exponent unpack, 32-element E8M0 group-split post-matmul scaling, operand swap for exact HiFi2)
// and strict ascending-slot FP32 accumulation from +0.0f into [1, 1, 32, H] FLOAT32 output (Direct16c L1
// WIDTH_SHARDED or DRAM INTERLEAVED).
//
// Enqueued on CQ0; trace-safe; allocates nothing; program-cache key excludes buffer addresses and table contents.
// Invalid shapes, dtypes, layouts, devices, or output aliasing throw std::invalid_argument before enqueueing.
void expert_down(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const ExpertDownConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
