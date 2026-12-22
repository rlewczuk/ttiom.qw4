// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/gr_down.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kGrDownTile = 32;
constexpr std::uint32_t kGrDownK = 8192;
constexpr std::uint32_t kGrDownActN = 256;
constexpr std::uint32_t kGrDownInjectN = 288;
constexpr std::uint32_t kGrDownPostReplicas = 4;

struct GrDownPlan {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t m_tiles = 1;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t banks = 0;
    std::uint32_t cores_per_bank = 2;
    std::uint32_t total_cores = 0;
    std::uint32_t kt_per_bank = 0;
    std::uint32_t kt_per_worker = 0;
    std::uint32_t blk_k = 0;
    std::uint32_t ring_depth = 4;
    bool emit_inject = true;
    WeightFormat weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint64_t cb_bytes = 0;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_k_start;
    std::vector<std::uint32_t> core_bank_k_start;
    std::vector<tt::tt_metal::CoreCoord> reducer_cores;
    std::vector<std::int32_t> core_reduce_n;
    std::vector<tt::tt_metal::CoreCoord> post_cores;
};

void validate_gr_down_scales(
    const GrDownPlan& plan, const tt::tt_metal::TensorSpec* scales, tt::tt_metal::CoreCoord grid);

// Builds and validates a GrDownPlan on host without opening a device.
GrDownPlan plan_gr_down(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const GrDownConfig& cfg = {},
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16,
    std::uint32_t m_tiles = 1);

}  // namespace ttiom::ops::detail
