// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/gr_chunk_read.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kGrChunkReadTile = 32;
constexpr std::uint32_t kGrChunkReadStreams = 4;
constexpr std::uint32_t kGrChunkReadHidden = 2048;
constexpr std::uint32_t kGrChunkReadWide = kGrChunkReadStreams * kGrChunkReadHidden;      // 8192
constexpr std::uint32_t kGrChunkReadWideTiles = kGrChunkReadWide / kGrChunkReadTile;      // 256
constexpr std::uint32_t kGrChunkReadHiddenTiles = kGrChunkReadHidden / kGrChunkReadTile;  // 64
constexpr std::uint32_t kGrChunkReadLowrank = 256;
constexpr std::uint32_t kGrChunkReadLowrankTiles = kGrChunkReadLowrank / kGrChunkReadTile;  // 8
constexpr std::uint32_t kGrChunkReadInjectN = 288;
constexpr std::uint32_t kGrChunkReadBanks = 8;
constexpr std::uint32_t kGrChunkReadCoresPerBank = 2;
constexpr std::uint32_t kGrChunkReadGroupCores = kGrChunkReadBanks * kGrChunkReadCoresPerBank;           // 16
constexpr std::uint32_t kGrChunkReadKtPerBank = kGrChunkReadWideTiles / kGrChunkReadBanks;               // 32
constexpr std::uint32_t kGrChunkReadTilesPerCore = kGrChunkReadWideTiles / kGrChunkReadGroupCores;       // 16
constexpr std::uint32_t kGrChunkReadOutTilesPerCore = kGrChunkReadHiddenTiles / kGrChunkReadGroupCores;  // 4
constexpr std::uint32_t kGrChunkReadMaxGroups = 6;
constexpr std::uint32_t kGrChunkReadQ8ScaleRingTiles = 32;

struct GrChunkReadPlan {
    std::uint32_t rows = 0;
    std::uint32_t m_tiles = 0;
    std::uint32_t n_down = 0;
    std::uint32_t nt_down = 0;
    std::uint32_t banks = kGrChunkReadBanks;
    std::uint32_t cores_per_bank = kGrChunkReadCoresPerBank;
    std::uint32_t group_cores = kGrChunkReadGroupCores;
    std::uint32_t num_groups = 1;
    std::uint32_t kt_per_bank = kGrChunkReadKtPerBank;
    std::uint32_t tiles_per_core = kGrChunkReadTilesPerCore;
    std::uint32_t out_tiles_per_core = kGrChunkReadOutTilesPerCore;
    float eps = 1e-6f;
    bool zero_centred = true;
    bool emit_inject = true;
    bool emit_bf16 = true;
    bool emit_fp32 = false;
    bool norm_weight_bf16 = true;
    WeightFormat down_weight_format = WeightFormat::Bf16;
    WeightFormat up_weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t streams_bufs = 2;
    std::uint64_t cb_bytes = 0;

    // Disjoint 16-core groups: groups[g][cid] for g in [0, num_groups), cid in [0, 16).
    std::vector<std::vector<tt::tt_metal::CoreCoord>> groups;
    // Per-cid (0..15) mappings shared across all groups.
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_stream;
    std::vector<std::uint32_t> core_k_start;
    std::vector<std::uint32_t> core_bank_k_start;
    std::vector<std::uint32_t> core_u_start;
    std::vector<std::uint32_t> core_out_u_start;
    // Per-cid GrDown reducer index (0..nt_down-1, or -1 if non-reducer).
    std::vector<std::int32_t> core_reduce_n;
    // Per-group row-tile assignment: group g owns m in [group_m_start[g], group_m_start[g] + group_m_count[g]).
    std::vector<std::uint32_t> group_m_start;
    std::vector<std::uint32_t> group_m_count;
};

// Builds and validates a GrChunkReadPlan on host without opening a device.
GrChunkReadPlan plan_gr_chunk_read(
    std::uint32_t rows,
    std::uint32_t n_down,
    const DenseStreamDeviceInfo& dev,
    const GrChunkReadConfig& cfg,
    ttnn::DataType norm_weight_dtype,
    ttnn::DataType w_down_dtype,
    ttnn::DataType w_up_dtype,
    std::optional<ttnn::Shape> down_scales_shape = std::nullopt,
    std::optional<ttnn::Shape> up_scales_shape = std::nullopt);

}  // namespace ttiom::ops::detail
