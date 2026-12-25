// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_shared.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kBfp4ExpertDownPageBytes = 576;
inline constexpr std::uint32_t kBfp4ExpertDownPageWords = 144;
inline constexpr std::uint16_t kBfp4ExpertDownPad = 0xFFFF;

struct Bfp4ExpertDownConfig {
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::LoFi;
    std::uint32_t m_live = 1;  // active decode rows in [1, 32] when live_rows_table is absent
};

struct Bfp4ExpertDownPlan {
    std::uint32_t g = 0;
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t slot_pages = 0;
    std::uint32_t kb = 0;
    std::uint32_t nb = 0;
    std::uint32_t ring_w_slots = 0;
    std::uint32_t ring_h_slots = 0;
    std::uint32_t banks = 0;
    std::uint32_t rect_w = 0;
    std::uint32_t rect_h = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t max_cols_per_core = 0;
    std::uint32_t m_live = 1;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::LoFi;
    bool out_l1_sharded = false;
    std::uint64_t cb_bytes = 0;
    tt::tt_metal::CoreRangeSet worker_grid;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_col_start;
    std::vector<std::uint32_t> core_col_count;
};

constexpr bool is_supported_bfp4_expert_down_g(std::uint32_t g) noexcept {
    return g == 8U || g == 16U || g == 32U || g == 64U || g == 128U;
}

// Builds and validates a Bfp4ExpertDownPlan on host without opening a device.
Bfp4ExpertDownPlan plan_bfp4_expert_down(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const Bfp4ExpertDownConfig& cfg = {},
    bool out_l1_sharded = false);

// Builds a standalone ProgramDescriptor for bfp4_expert_down (reusable for disjoint-core merges such as
// bfp4_expert_down_with_shared). Validates inputs and throws std::invalid_argument on mismatch.
tt::tt_metal::ProgramDescriptor make_bfp4_expert_down_descriptor(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

// Column-owning native Bfp4_b routed-expert down projection [M_live, K] x [K, N] with fused
// strict ascending-group FP32 RNE accumulation from +0.0f into [1, 1, 32, N] FLOAT32 output.
void bfp4_expert_down(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

// Disjoint-core concurrent op: runs native Bfp4_b bfp4_expert_down on its worker rectangle (64 cores for Qwen4
// N = 2048) and expert_shared on 16 disjoint cores inside a single trace-safe, program-cache-safe ProgramDescriptor.
void bfp4_expert_down_with_shared(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_routed_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& routed_out,
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_shared_gate,
    const ttnn::Tensor& w_shared_up,
    const ttnn::Tensor& w_shared_down,
    const ttnn::Tensor& shared_gate,
    const ttnn::Tensor& shared_out,
    const Bfp4ExpertDownConfig& down_cfg = {},
    const ExpertSharedConfig& shared_cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    const ExpertSharedScales& shared_scales = {});

}  // namespace ttiom::ops
