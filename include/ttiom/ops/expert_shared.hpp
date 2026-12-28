// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_down.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kExpertSharedTile = 32U;
inline constexpr std::uint32_t kExpertSharedK = 2048U;
inline constexpr std::uint32_t kExpertSharedInter = 512U;
inline constexpr std::uint32_t kExpertSharedBanks = 8U;
inline constexpr std::uint32_t kExpertSharedCoresPerBank = 2U;
inline constexpr std::uint32_t kExpertSharedTotalCores = kExpertSharedBanks * kExpertSharedCoresPerBank;
inline constexpr std::uint32_t kExpertSharedGateSem = 2U;

struct ExpertSharedConfig {
    std::optional<tt::tt_metal::MathFidelity> fidelity = std::nullopt;  // default: HiFi4 (bf16/q8), HiFi2 (bfp8_b)
    std::uint32_t m_live = 1U;                                          // active decode rows in [1, 32]
    std::optional<WeightFormat> weight_format = std::nullopt;           // inferred from w_gate dtype when unset
    bool allow_half_live = true;  // compile-time gate for 5..16-row half-tile paths (false strips them for <=4-row)
};

struct ExpertSharedScales {
    std::optional<ttnn::Tensor> w_gate_scales = std::nullopt;
    std::optional<ttnn::Tensor> w_up_scales = std::nullopt;
    std::optional<ttnn::Tensor> w_down_scales = std::nullopt;
};

struct ExpertSharedPlan {
    std::uint32_t k = kExpertSharedK;
    std::uint32_t inter = kExpertSharedInter;
    std::uint32_t kt = kExpertSharedK / kExpertSharedTile;
    std::uint32_t nt_inter = kExpertSharedInter / kExpertSharedTile;
    std::uint32_t nt_out = kExpertSharedK / kExpertSharedTile;
    std::uint32_t banks = kExpertSharedBanks;
    std::uint32_t cores_per_bank = kExpertSharedCoresPerBank;
    std::uint32_t total_cores = kExpertSharedTotalCores;
    std::uint32_t blk_k = 16U;
    std::uint32_t ring_w_slots = 3U;
    std::uint32_t m_live = 1U;
    WeightFormat weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint64_t cb_bytes = 0U;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_sub;
};

// Selects 16 worker cores disjoint from `occupied` (2 cores/row east-first scan, then row-major fallback).
// Throws std::invalid_argument if fewer than 16 free cores remain on `dev`.
std::vector<tt::tt_metal::CoreCoord> select_disjoint_expert_shared_cores(
    const DenseStreamDeviceInfo& dev, const tt::tt_metal::CoreRangeSet& occupied);

// Pure host planner for the fused Shared Expert op (H = 2048, I_shared = 512 on Direct16c or override_cores).
ExpertSharedPlan plan_expert_shared(
    const DenseStreamDeviceInfo& dev,
    ttnn::DataType w_dtype,
    const ExpertSharedConfig& cfg = {},
    std::optional<std::vector<tt::tt_metal::CoreCoord>> override_cores = std::nullopt);

// Builds a standalone ProgramDescriptor (reusable for Layout 2b disjoint-core merge).
// Validates inputs and throws std::invalid_argument on mismatch.
tt::tt_metal::ProgramDescriptor make_expert_shared_descriptor(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& shared_gate,
    const ttnn::Tensor& out,
    const ExpertSharedConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    std::optional<std::vector<tt::tt_metal::CoreCoord>> override_cores = std::nullopt,
    const ExpertSharedScales& scales = {},
    bool wait_gate_sem = false);

// Fused Shared Expert: out = fp32(down(bf16(silu(gate(x)) * up(x))) * sigmoid_accurate(shared_gate)).
// Reads Direct16c L1 ffn_x_l1 or DRAM interleaved x; writes Direct16c L1 shared_y_l1 or DRAM interleaved out.
// Weights are BankLocalNMajor WIDTH_SHARDED DRAM (bf16, bfp8_b, or Q8Code with per-32-K binary16 scales).
void expert_shared(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& shared_gate,
    const ttnn::Tensor& out,
    const ExpertSharedConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    const ExpertSharedScales& scales = {});

// Layout 2b disjoint-core concurrent op: runs MXFP4 expert_down on its 64 Spread10 cores and
// expert_shared on 16 disjoint cores inside a single trace-safe, program-cache-safe ProgramDescriptor.
void expert_down_with_shared(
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
    const ExpertDownConfig& down_cfg = {},
    const ExpertSharedConfig& shared_cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    const ExpertSharedScales& shared_scales = {});

}  // namespace ttiom::ops
