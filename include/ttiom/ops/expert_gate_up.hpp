// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kExpertGateUpTile = 32;
inline constexpr std::uint32_t kExpertGateUpPageBytes = 1088;
inline constexpr std::uint32_t kExpertGateUpPageWords = 272;
inline constexpr std::uint16_t kExpertGateUpPad = 0xFFFF;

struct ExpertGateUpConfig {
    float swiglu_limit = 0.0f;  // 0: silu(g)*u; >0: silu(min(g, L))*clamp(u, -L, L)
    std::uint32_t m_live = 32;  // active decode rows in [1, 32] when live_rows_table is absent
};

struct ExpertGateUpPlan {
    std::uint32_t g = 0;
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t kp = 0;
    std::uint32_t nt = 0;
    std::uint32_t pb = 0;
    std::uint32_t nb = 0;
    std::uint32_t nso = 0;
    std::uint32_t a_slots = 0;
    std::uint32_t banks = 0;
    std::uint32_t rect_w = 0;
    std::uint32_t rect_h = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t ring_w_slots = 3;
    std::uint32_t cb_out_tiles = 4;
    std::uint32_t cb_wgt_tile_slots = 2;
    std::uint32_t idx_page_bytes = 64;
    std::uint32_t wgt_raw_bytes = 0;
    std::uint32_t stg_block_bytes = 0;
    bool x_l1_sharded = false;
    std::uint64_t cb_bytes = 0;
    tt::tt_metal::CoreRangeSet worker_grid;
};

struct ExpertGateUpItemRange {
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};

// Pure host planner: selects rectangular worker grid, Coded Form page blocking, super-octet count,
// activation cache slots, CB sizes, and checks L1 budget.
ExpertGateUpPlan plan_expert_gate_up(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const ExpertGateUpConfig& cfg = {},
    bool x_l1_sharded = false);

// Contiguous balanced item partition of [0, total_items) across total_cores cores.
ExpertGateUpItemRange expert_gate_up_item_range(
    std::uint32_t total_items, std::uint32_t total_cores, std::uint32_t core_id);

// Fused Coded Form MXFP4 paired expert gate+up projection (exact HiFi2 operand-swapped math with
// bsfp4 SFPU decode and 32-element E8M0 group-split scaling) with local FP32 SwiGLU * routing weight
// into preallocated BF16 out_h.
void expert_gate_up(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& out_h,
    const ExpertGateUpConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
