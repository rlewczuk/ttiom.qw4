// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/qsa_scan.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQsaScanHeads = 4;
constexpr std::uint32_t kQsaScanRows = 32;
constexpr std::uint32_t kQsaScanDim = 128;
constexpr std::uint32_t kQsaScanTile = 32;
constexpr std::uint32_t kQsaScanDimTiles = kQsaScanDim / kQsaScanTile;      // 4
constexpr std::uint32_t kQsaScanQTiles = kQsaScanHeads * kQsaScanDimTiles;  // 16
constexpr std::uint32_t kQsaScanBatchTilesBf16 = 8;                         // B = 8 k-tiles (256 keys, BF16 Dest)
constexpr std::uint32_t kQsaScanBatchTilesFp32 = 4;                         // B = 4 k-tiles (128 keys, FP32 Dest)
constexpr std::uint32_t kQsaScanMetaMailboxBytes = 64;
constexpr std::uint32_t kQsaScanMetaMcastBytes = 192;

// Per-CB byte sizes (shared between plan_qsa_scan's L1 check and create_descriptor's CB setup).
struct QsaScanCbLayout {
    std::uint32_t bf16_tile_bytes = 0;
    std::uint32_t k_tile_bytes = 0;
    std::uint32_t out_tile_bytes = 0;
    std::uint32_t q_bytes = 0;
    std::uint32_t k_bytes = 0;
    std::uint32_t acc_bytes = 0;
    std::uint32_t qk_bytes = 0;
    std::uint32_t w_bytes = 0;
    std::uint32_t meta_trisc_bytes = 0;
    std::uint32_t meta_brisc_bytes = 0;
    std::uint32_t meta_scratch_bytes = 0;
    std::uint32_t meta_mcast_bytes = 0;
    std::uint32_t stage_bytes = 0;
    std::uint64_t total_bytes = 0;
};

struct QsaScanPlan {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t batch_tiles = kQsaScanBatchTilesBf16;
    ttnn::DataType keys_dtype = ttnn::DataType::BFLOAT8_B;
    bool fp32_scores = false;
    QsaScanCbLayout cb;
    tt::tt_metal::CoreRangeSet worker_grid;
};

QsaScanPlan plan_qsa_scan(const DenseStreamDeviceInfo& dev, ttnn::DataType keys_dtype, bool fp32_scores);

}  // namespace ttiom::ops::detail
