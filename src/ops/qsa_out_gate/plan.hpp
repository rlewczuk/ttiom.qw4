// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/qsa_out_gate.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQsaOutGateTile = 32;
constexpr std::uint32_t kQsaOutGateRows = 32;
constexpr std::uint32_t kQsaOutGateCols = 4096;
constexpr std::uint32_t kQsaOutGateColTiles = kQsaOutGateCols / kQsaOutGateTile;  // 128
constexpr std::uint32_t kQsaOutGateBanks = 8;
constexpr std::uint32_t kQsaOutGateCoresPerBank = 2;
constexpr std::uint32_t kQsaOutGateDirectCores = kQsaOutGateBanks * kQsaOutGateCoresPerBank;  // 16
constexpr std::uint32_t kQsaOutGateDramCores = 64;                                            // 8x8 single CoreRange
constexpr std::uint32_t kQsaOutGateL1ShardCols = kQsaOutGateCols / kQsaOutGateDirectCores;    // 256
constexpr std::uint32_t kQsaOutGateL1ShardTiles = kQsaOutGateL1ShardCols / kQsaOutGateTile;   // 8
constexpr std::uint32_t kQsaOutGateBatchTiles = 2;
constexpr std::uint32_t kQsaOutGateCbTiles = 4;  // double-buffered 2-tile batches when tiles_per_core > 2

struct QsaOutGatePlan {
    std::uint32_t total_cores = 0;
    std::uint32_t tiles_per_core = 0;
    std::uint32_t batch_tiles = kQsaOutGateBatchTiles;
    std::uint32_t cb_tiles = kQsaOutGateCbTiles;
    std::uint32_t rect_grid_w = 0;  // > 0 when worker_grid is a single rectangle [0, rect_grid_w) x [0, h)
    ttnn::DataType attn_dtype = ttnn::DataType::FLOAT32;
    bool out_sharded = false;
    std::uint64_t cb_bytes = 0;
    tt::tt_metal::CoreRangeSet worker_grid;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_tile_start;
    std::vector<std::uint32_t> core_tile_count;
};

QsaOutGatePlan plan_qsa_out_gate(const DenseStreamDeviceInfo& dev, ttnn::DataType attn_dtype, bool out_sharded);

}  // namespace ttiom::ops::detail
