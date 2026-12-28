// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kBfp4ExpertGateUpTile = 32;
inline constexpr std::uint32_t kBfp4ExpertGateUpPageBytes = 576;
inline constexpr std::uint32_t kBfp4ExpertGateUpPageWords = 144;
inline constexpr std::uint16_t kBfp4ExpertGateUpPad = 0xFFFF;
inline constexpr std::uint32_t kBfp4ExpertGateUpRouterSem = 3U;

struct Bfp4ExpertGateUpConfig {
    float swiglu_limit = 0.0f;  // 0: silu(g)*u; >0: silu(min(g, L))*clamp(u, -L, L)
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::LoFi;
    std::uint32_t m_live = 1;  // active decode rows in [1, 32] when live_rows_table is absent
};

struct Bfp4ExpertGateUpPlan {
    std::uint32_t g = 0;
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t kb = 0;
    std::uint32_t nb = 0;
    std::uint32_t banks = 0;
    std::uint32_t rect_w = 0;
    std::uint32_t rect_h = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t ring_w_slots = 4;
    std::uint32_t cb_out_tiles = 4;
    std::uint32_t cb_wgt_tile_slots = 2;
    std::uint32_t idx_page_bytes = 64;
    std::uint32_t wgt_raw_bytes = 0;
    bool x_l1_sharded = false;
    std::uint64_t cb_bytes = 0;
    tt::tt_metal::CoreRangeSet worker_grid;
};

struct Bfp4ExpertGateUpItemRange {
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};

// Pure host planner: selects rectangular worker grid, K-blocking, CB sizes, and checks L1 budget.
Bfp4ExpertGateUpPlan plan_bfp4_expert_gate_up(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const Bfp4ExpertGateUpConfig& cfg = {},
    bool x_l1_sharded = false);

// Contiguous balanced item partition of [0, total_items) across total_cores cores.
Bfp4ExpertGateUpItemRange bfp4_expert_gate_up_item_range(
    std::uint32_t total_items, std::uint32_t total_cores, std::uint32_t core_id);

// Builds a standalone ProgramDescriptor for bfp4_expert_gate_up (reusable for disjoint-core merges such as
// router_proj_topk_with_gate_up). When wait_router_sem is true, BRISC overlaps x load+mcast and live_rows read
// before waiting on kBfp4ExpertGateUpRouterSem, then wakes NCRISC and reads idx + group_weights.
tt::tt_metal::ProgramDescriptor make_bfp4_expert_gate_up_descriptor(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& h_out,
    const Bfp4ExpertGateUpConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    bool wait_router_sem = false,
    std::uint32_t router_r0_xy = 0U);

// Updates buffer addresses in common_runtime_args for a bfp4_expert_gate_up sub-program inside a merged Program.
void override_bfp4_expert_gate_up_runtime_args(
    tt::tt_metal::Program& program,
    tt::tt_metal::KernelHandle reader_kernel_idx,
    tt::tt_metal::KernelHandle writer_kernel_idx,
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& h_out,
    const std::optional<ttnn::Tensor>& live_rows_table = std::nullopt);

// Fused native Bfp4_b paired expert gate+up matmul with local FP32 SwiGLU * routing weight -> BF16 h_out.
void bfp4_expert_gate_up(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& h_out,
    const Bfp4ExpertGateUpConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
