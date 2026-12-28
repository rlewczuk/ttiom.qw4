// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/bfp4_expert_gate_up.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/route_topk.hpp"

namespace ttiom::ops {

constexpr std::uint32_t kRouterProjTile = 32;
constexpr std::uint32_t kRouterProjK = 2048;
constexpr std::uint32_t kRouterProjExperts = 256;
constexpr std::uint32_t kRouterProjN = 288;  // 256 routed experts (tiles 0..7) + 1 shared-gate col (tile 8 col 0)

struct RouterProjConfig {
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t m_live = 1;  // fallback when live_rows_table is nullopt; optimized fast path for 1..4
    std::optional<WeightFormat> weight_format = std::nullopt;  // inferred from w dtype (Bf16 or Bfp8B)
};

struct RouterProjPlan {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t banks = 0;
    std::uint32_t cores_per_bank = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t kt_per_bank = 0;
    std::uint32_t kt_per_worker = 0;
    std::uint32_t sbw = 3;         // N-tiles per weight subblock (3 for NT = 9)
    std::uint32_t ns = 3;          // number of weight subblocks (NT / sbw)
    std::uint32_t ring_depth = 3;  // weight subblock ring slots in CB_W
    std::uint32_t m_live = 1;
    WeightFormat weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint64_t cb_bytes = 0;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_bank_idx;
    std::vector<std::uint32_t> core_k_start;
    std::vector<std::uint32_t> core_bank_tile_base;
    std::vector<tt::tt_metal::CoreCoord> reducer_cores;
    std::vector<std::int32_t> core_reduce_n;
};

// Builds and validates a RouterProjPlan on host without opening a device.
RouterProjPlan plan_router_proj(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const RouterProjConfig& cfg = {},
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16,
    ttnn::DataType out_dtype = ttnn::DataType::FLOAT32);

// Bytes per 32x32 TILE of a router_proj weight: 2,048 for BF16, 1,088 for BFP8_b; other formats invalid_argument.
std::size_t router_proj_weight_tile_bytes(WeightFormat format);

// Worker-contiguous K-sharded WIDTH_SHARDED DRAM memory config for w_packed with logical shape [1, 1, N, K]
// and shard shape {N, K / banks} across all DRAM banks (zero padding).
tt::tt_metal::MemoryConfig router_proj_weight_memory_config(const RouterProjPlan& plan, ttnn::MeshDevice& dev);

// In-place cycle-following host tile packers (1-tile scratch + visited bitset).
// Permutes logical [kt, nt] row-major tile order <-> worker-contiguous K-sharded [nt, kt] WIDTH_SHARDED DRAM order.
void pack_router_proj_weight_inplace(std::span<std::byte> tiles, std::size_t tile_bytes, const RouterProjPlan& plan);
void unpack_router_proj_weight_inplace(std::span<std::byte> tiles, std::size_t tile_bytes, const RouterProjPlan& plan);

// Single-dispatch split-K router projection and FP32 softmax over merged [2048, 288] router + shared-gate weights.
void router_proj(
    const ttnn::Tensor& x,                // [1,1,32,2048] BF16 TILE (Direct16c L1 or DRAM)
    const ttnn::Tensor& w_packed,         // packed [1,1,288,2048] BF16 or BFP8_b TILE (DRAM)
    const ttnn::Tensor& probs_out,        // [1,1,32,256] FP32 TILE (DRAM interleaved)
    const ttnn::Tensor& shared_gate_out,  // [1,1,32,1] FP32 TILE (DRAM; col 0 of tile 8)
    const RouterProjConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,  // [1] UINT32 RM DRAM ("live_rows")
    std::optional<ttnn::Tensor> logits_out = std::nullopt);      // optional [1,1,32,256] FP32 TILE

// Single-dispatch split-K router projection + FP32 softmax + fused L1 exact top-8 routing (16 Direct16c cores).
// Eliminates DRAM probs round-trip and separate RouteTopk launch on Fast-path Layers (m_live_cap in [1, 16]).
void router_proj_topk(
    const ttnn::Tensor& x,                // [1,1,32,2048] BF16 TILE (Direct16c L1 or DRAM)
    const ttnn::Tensor& w_packed,         // packed [1,1,288,2048] BF16 or BFP8_b TILE (DRAM)
    const ttnn::Tensor& shared_gate_out,  // [1,1,32,1] FP32 TILE (DRAM or L1 INTERLEAVED)
    const ttnn::Tensor& live_rows,        // [1] UINT32 ROW_MAJOR DRAM ("live_rows")
    const ttnn::Tensor& slot_map,         // [41, 256] UINT16 ROW_MAJOR DRAM
    const ttnn::Tensor& eligibility,      // [41] UINT32 ROW_MAJOR DRAM
    const ttnn::Tensor& picks_out,        // [41, m_live_cap, 16] UINT32 ROW_MAJOR DRAM
    const std::optional<RouteTopkBTable>& b_tables = std::nullopt,
    const RouterProjConfig& proj_cfg = {},
    const RouteTopkConfig& route_cfg = {});

// Disjoint 32-core concurrent op: runs router_proj_topk on 16 Direct16c cores and expert_shared on
// 16 disjoint cores inside a single trace-safe, program-cache-safe ProgramDescriptor.
// Reducer 8 writes shared_gate_out and signals kExpertSharedGateSem on all 16 expert_shared cores.
void router_proj_topk_with_shared(
    const ttnn::Tensor& x,                // [1,1,32,2048] BF16 TILE (Direct16c L1 or DRAM)
    const ttnn::Tensor& w_packed,         // packed [1,1,288,2048] BF16 or BFP8_b TILE (DRAM)
    const ttnn::Tensor& shared_gate_out,  // [1,1,32,1] FP32 TILE (DRAM or L1 INTERLEAVED)
    const ttnn::Tensor& live_rows,        // [1] UINT32 ROW_MAJOR DRAM ("live_rows")
    const ttnn::Tensor& slot_map,         // [41, 256] UINT16 ROW_MAJOR DRAM
    const ttnn::Tensor& eligibility,      // [41] UINT32 ROW_MAJOR DRAM
    const ttnn::Tensor& picks_out,        // [41, m_live_cap, 16] UINT32 ROW_MAJOR DRAM
    const ttnn::Tensor& shared_x,         // [1,1,32,2048] BF16 TILE (may alias x)
    const ttnn::Tensor& w_shared_gate,
    const ttnn::Tensor& w_shared_up,
    const ttnn::Tensor& w_shared_down,
    const ttnn::Tensor& shared_out,  // [1,1,32,2048] FP32 TILE (Direct16c L1 or DRAM)
    const std::optional<RouteTopkBTable>& b_tables = std::nullopt,
    const RouterProjConfig& proj_cfg = {},
    const RouteTopkConfig& route_cfg = {},
    const ExpertSharedConfig& shared_cfg = {},
    const ExpertSharedScales& shared_scales = {});

struct RouterProjSharedInputs {
    const ttnn::Tensor* x = nullptr;
    const ttnn::Tensor* w_gate = nullptr;
    const ttnn::Tensor* w_up = nullptr;
    const ttnn::Tensor* w_down = nullptr;
    const ttnn::Tensor* out = nullptr;
    ExpertSharedConfig cfg{};
    ExpertSharedScales scales{};
};

// Disjoint concurrent op: runs router_proj_topk on an 8x2 rect (x=0..7, y=8..9) and bfp4_expert_gate_up on
// its 8x8 rect (x=0..7, y=0..7) inside a single trace-safe, program-cache-safe ProgramDescriptor (80 cores),
// or 96 cores when `shared` is provided (adding expert_shared on x=8..9, y=0..7).
// bfp4_expert_gate_up overlaps x load+mcast behind router_proj_topk, then waits on kBfp4ExpertGateUpRouterSem
// signaled unconditionally by router_proj_topk Reducer 0 once idx and group_weights are written.
void router_proj_topk_with_gate_up(
    const ttnn::Tensor& x,                // [1,1,32,2048] BF16 TILE (Direct16c L1 or DRAM)
    const ttnn::Tensor& w_packed,         // packed [1,1,288,2048] BF16 or BFP8_b TILE (DRAM)
    const ttnn::Tensor& shared_gate_out,  // [1,1,32,1] FP32 TILE (DRAM or L1 INTERLEAVED)
    const ttnn::Tensor& live_rows,        // [1] UINT32 ROW_MAJOR DRAM ("live_rows")
    const ttnn::Tensor& slot_map,         // [41, 256] UINT16 ROW_MAJOR DRAM
    const ttnn::Tensor& eligibility,      // [41] UINT32 ROW_MAJOR DRAM
    const ttnn::Tensor& picks_out,        // [41, m_live_cap, 16] UINT32 ROW_MAJOR DRAM
    const RouteTopkBTable& b_tables,      // idx + group_weights written by router and consumed by gate_up
    const ttnn::Tensor& gate_up_x,        // [1,1,32,2048] BF16 TILE (may alias x)
    const ttnn::Tensor& w_routed_gate,
    const ttnn::Tensor& w_routed_up,
    const ttnn::Tensor& h_out,  // [1, G, 32, N] BF16 TILE (DRAM or L1 BLOCK_SHARDED)
    const RouterProjConfig& proj_cfg = {},
    const RouteTopkConfig& route_cfg = {},
    const Bfp4ExpertGateUpConfig& gate_up_cfg = {},
    const RouterProjSharedInputs* shared = nullptr);

}  // namespace ttiom::ops
