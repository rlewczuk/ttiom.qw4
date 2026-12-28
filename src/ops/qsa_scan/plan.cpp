// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_scan/plan.hpp"

#include <cstdint>
#include <stdexcept>

#include <tt-metalium/core_coord.hpp>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops::detail {

QsaScanPlan plan_qsa_scan(const DenseStreamDeviceInfo& dev, ttnn::DataType keys_dtype, bool fp32_scores) {
    if (keys_dtype != ttnn::DataType::BFLOAT8_B && keys_dtype != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument("qsa_scan: pooled_keys dtype must be BFLOAT8_B or BFLOAT16");
    }
    if (dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("qsa_scan: device compute grid must be non-empty");
    }

    const std::uint64_t total_cores_u64 = std::uint64_t{dev.grid_x} * dev.grid_y;
    if (total_cores_u64 > 0xFFFFFFFFULL) {
        throw std::invalid_argument("qsa_scan: device compute grid exceeds uint32 core count");
    }

    const std::uint32_t batch_tiles = fp32_scores ? kQsaScanBatchTilesFp32 : kQsaScanBatchTilesBf16;
    const std::uint32_t bf16_tile = dense_stream_tile_bytes(ttnn::DataType::BFLOAT16);
    const std::uint32_t k_tile = dense_stream_tile_bytes(keys_dtype);
    const std::uint32_t out_tile =
        dense_stream_tile_bytes(fp32_scores ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16);
    const std::uint32_t elem_bytes = fp32_scores ? 4U : 2U;

    QsaScanCbLayout cb;
    cb.bf16_tile_bytes = bf16_tile;
    cb.k_tile_bytes = k_tile;
    cb.out_tile_bytes = out_tile;
    cb.q_bytes = kQsaScanQTiles * bf16_tile;
    cb.k_bytes = 2U * batch_tiles * kQsaScanDimTiles * k_tile;
    cb.acc_bytes = 2U * batch_tiles * out_tile;
    cb.qk_bytes = fp32_scores ? 0U : (kQsaScanHeads * batch_tiles * bf16_tile);
    cb.w_bytes = fp32_scores ? 0U : bf16_tile;
    cb.meta_trisc_bytes = kQsaScanMetaMailboxBytes;
    cb.meta_brisc_bytes = kQsaScanMetaMailboxBytes;
    cb.meta_scratch_bytes = kQsaScanMetaMcastBytes;
    cb.meta_mcast_bytes = kQsaScanMetaMcastBytes;
    cb.stage_bytes = 2U * kQsaScanRows * batch_tiles * kQsaScanTile * elem_bytes;
    cb.total_bytes = std::uint64_t{cb.q_bytes} + cb.k_bytes + cb.acc_bytes + cb.qk_bytes + cb.w_bytes +
                     cb.meta_trisc_bytes + cb.meta_brisc_bytes + cb.meta_scratch_bytes + cb.meta_mcast_bytes +
                     cb.stage_bytes;

    if (cb.total_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("qsa_scan: circular buffers exceed available L1");
    }

    QsaScanPlan plan;
    plan.grid_x = dev.grid_x;
    plan.grid_y = dev.grid_y;
    plan.total_cores = static_cast<std::uint32_t>(total_cores_u64);
    plan.batch_tiles = batch_tiles;
    plan.keys_dtype = keys_dtype;
    plan.fp32_scores = fp32_scores;
    plan.cb = cb;
    plan.worker_grid = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {dev.grid_x - 1U, dev.grid_y - 1U}));
    return plan;
}

}  // namespace ttiom::ops::detail
