// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_write_norm/plan.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;

}  // namespace

namespace detail {

GrWriteNormPlan plan_gr_write_norm(const DenseStreamDeviceInfo& dev, const GrWriteNormConfig& cfg) {
    if (dev.grid_x < kGrWriteNormGridX || dev.grid_y < kGrWriteNormGridY) {
        throw std::invalid_argument("gr_write_norm: device compute grid must be at least 8x8");
    }
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f) {
        throw std::invalid_argument("gr_write_norm: eps must be finite and > 0");
    }

    // Worst-case transient CB footprint on a reducer core (WriteNormFfnCombine):
    //   cb_res (4 FP32 = 16 KiB) + cb_y (4 FP32 = 16 KiB) + cb_shared (4 FP32 = 16 KiB) +
    //   cb_post (1 FP32 = 4 KiB) + cb_post_raw (1 FP32 = 4 KiB) + cb_wraw (4 BF16 = 8 KiB) +
    //   cb_w (4 FP32 = 16 KiB) + cb_rprime (4 FP32 = 16 KiB) + cb_part (1 FP32 = 4 KiB) +
    //   cb_recv (16 FP32 = 64 KiB) + cb_s (1 FP32 = 4 KiB) + cb_scale (1 FP32 = 4 KiB) +
    //   cb_xn (4 FP32 = 16 KiB) + cb_live_scratch (64 B) + cb_live_brisc (64 B).
    constexpr std::uint64_t fp32_tile = 4096ULL;
    constexpr std::uint64_t bf16_tile = 2048ULL;
    const bool has_write = gr_write_norm_has_write(cfg.mode);
    const bool has_norm = gr_write_norm_has_norm(cfg.mode);
    const bool has_combine = gr_write_norm_has_ffn_combine(cfg.mode);

    std::uint64_t cb_bytes =
        kGrWriteNormTilesPerWorker * fp32_tile + 128ULL;  // cb_res + cb_live_scratch + cb_live_brisc
    if (has_write) {
        cb_bytes += kGrWriteNormTilesPerWorker * fp32_tile;  // cb_y
        cb_bytes += 2ULL * fp32_tile;                        // cb_post + cb_post_raw
        cb_bytes += kGrWriteNormTilesPerWorker * fp32_tile;  // cb_rprime
    }
    if (has_combine) {
        cb_bytes += kGrWriteNormTilesPerWorker * fp32_tile;  // cb_shared
    }
    if (has_norm) {
        cb_bytes += kGrWriteNormTilesPerWorker * bf16_tile;   // cb_wraw
        cb_bytes += kGrWriteNormTilesPerWorker * fp32_tile;   // cb_w
        cb_bytes += fp32_tile;                                // cb_part
        cb_bytes += kGrWriteNormChunksPerStream * fp32_tile;  // cb_recv
        cb_bytes += 2ULL * fp32_tile;                         // cb_s + cb_scale
        cb_bytes += kGrWriteNormTilesPerWorker * fp32_tile;   // cb_xn
    }
    if (cb_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("gr_write_norm: circular buffers exceed available L1");
    }

    GrWriteNormPlan p;
    p.mode = cfg.mode;
    p.eps = cfg.eps;
    p.zero_centred = cfg.zero_centred;
    p.num_workers = kGrWriteNormWorkers;
    p.cb_bytes = cb_bytes;

    const CoreRange grid({0, 0}, {kGrWriteNormGridX - 1, kGrWriteNormGridY - 1});
    p.worker_cores = corerange_to_cores(CoreRangeSet(grid), std::nullopt, true);

    for (std::uint32_t s = 0; s < kGrWriteNormStreams; ++s) {
        p.reducer_cores[s] = CoreCoord{0, 2 * s};
        p.stream_mcast_boxes[s] = CoreRange({0, 2 * s}, {kGrWriteNormGridX - 1, 2 * s + 1});
        p.post_l1_cores[s] = CoreCoord{0, s};
    }

    return p;
}

}  // namespace detail

MemoryConfig gr_write_norm_xn_l1_memory_config(const DenseStreamDeviceInfo& dev, GrWriteNormXnLayout layout) {
    if (layout == GrWriteNormXnLayout::Sharded64c) {
        if (dev.grid_x < detail::kGrWriteNormGridX || dev.grid_y < detail::kGrWriteNormGridY) {
            throw std::invalid_argument("gr_write_norm: device compute grid must be at least 8x8 for Sharded64c");
        }
        const CoreRangeSet grid(CoreRange({0, 0}, {detail::kGrWriteNormGridX - 1, detail::kGrWriteNormGridY - 1}));
        return MemoryConfig(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::L1,
            ShardSpec(
                grid,
                {detail::kGrWriteNormTile, detail::kGrWriteNormTilesPerWorker * detail::kGrWriteNormTile},
                ShardOrientation::ROW_MAJOR));
    }
    if (layout == GrWriteNormXnLayout::Sharded16c) {
        const auto cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
        if (cores.size() != detail::kGrWriteNormChunksPerStream) {
            throw std::invalid_argument("gr_write_norm: Direct16c requires 16 worker cores for Sharded16c");
        }
        return MemoryConfig(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::L1,
            ShardSpec(
                detail::cores_to_range_set(cores),
                {detail::kGrWriteNormTile, detail::kGrWriteNormTotalWidth / detail::kGrWriteNormChunksPerStream},
                ShardOrientation::ROW_MAJOR));
    }
    throw std::invalid_argument("gr_write_norm: unknown GrWriteNormXnLayout");
}

MemoryConfig gr_write_norm_post_l1_memory_config(const DenseStreamDeviceInfo& dev) {
    if (dev.grid_x == 0 || dev.grid_y < detail::kGrWriteNormPostReplicas) {
        throw std::invalid_argument("gr_write_norm: device compute grid must have grid_y >= 4 for post replication");
    }
    const CoreRangeSet post_grid(CoreRange({0, 0}, {0, detail::kGrWriteNormPostReplicas - 1}));
    return MemoryConfig(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(post_grid, {detail::kGrWriteNormTile, detail::kGrWriteNormTile}, ShardOrientation::ROW_MAJOR));
}

}  // namespace ttiom::ops
