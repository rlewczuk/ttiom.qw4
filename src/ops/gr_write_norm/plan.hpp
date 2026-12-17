// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/gr_write_norm.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kGrWriteNormTile = 32;
constexpr std::uint32_t kGrWriteNormStreams = 4;
constexpr std::uint32_t kGrWriteNormChunksPerStream = 16;
constexpr std::uint32_t kGrWriteNormTilesPerWorker = 4;
constexpr std::uint32_t kGrWriteNormWorkers = kGrWriteNormStreams * kGrWriteNormChunksPerStream;
constexpr std::uint32_t kGrWriteNormStreamWidth = 2048;
constexpr std::uint32_t kGrWriteNormTotalWidth = kGrWriteNormStreams * kGrWriteNormStreamWidth;
constexpr std::uint32_t kGrWriteNormStreamTiles = kGrWriteNormStreamWidth / kGrWriteNormTile;
constexpr std::uint32_t kGrWriteNormTotalTiles = kGrWriteNormTotalWidth / kGrWriteNormTile;
constexpr std::uint32_t kGrWriteNormPostReplicas = 4;
constexpr std::uint32_t kGrWriteNormGridX = 8;
constexpr std::uint32_t kGrWriteNormGridY = 8;

struct GrWriteNormPlan {
    GrWriteNormMode mode = GrWriteNormMode::WriteNorm;
    float eps = 1e-6f;
    bool zero_centred = true;
    std::uint32_t num_workers = kGrWriteNormWorkers;
    std::uint64_t cb_bytes = 0;
    // 64 worker cores in CoreRange({0, 0}, {7, 7}) ROW_MAJOR order:
    // index s * 16 + c -> CoreCoord{c % 8, 2 * s + c / 8}.
    std::vector<tt::tt_metal::CoreCoord> worker_cores;
    // Stream s reducer core = CoreCoord{0, 2 * s} (c = 0 of stream s).
    std::array<tt::tt_metal::CoreCoord, kGrWriteNormStreams> reducer_cores{};
    // Stream s multicast box = CoreRange({0, 2 * s}, {7, 2 * s + 1}) (16 cores).
    std::array<tt::tt_metal::CoreRange, kGrWriteNormStreams> stream_mcast_boxes{
        tt::tt_metal::CoreRange({0, 0}, {7, 1}),
        tt::tt_metal::CoreRange({0, 2}, {7, 3}),
        tt::tt_metal::CoreRange({0, 4}, {7, 5}),
        tt::tt_metal::CoreRange({0, 6}, {7, 7}),
    };
    // 4-core replicated post L1 cores = CoreCoord{0, s} for s = 0..3.
    std::array<tt::tt_metal::CoreCoord, kGrWriteNormPostReplicas> post_l1_cores{};
};

constexpr bool gr_write_norm_has_write(GrWriteNormMode mode) { return mode != GrWriteNormMode::NormOnly; }

constexpr bool gr_write_norm_has_norm(GrWriteNormMode mode) {
    return mode != GrWriteNormMode::WriteOnly && mode != GrWriteNormMode::WriteOnlyFfnCombine;
}

constexpr bool gr_write_norm_has_ffn_combine(GrWriteNormMode mode) {
    return mode == GrWriteNormMode::WriteNormFfnCombine || mode == GrWriteNormMode::WriteOnlyFfnCombine;
}

// Builds and validates a GrWriteNormPlan on host without opening a device.
GrWriteNormPlan plan_gr_write_norm(const DenseStreamDeviceInfo& dev, const GrWriteNormConfig& cfg = {});

}  // namespace ttiom::ops::detail
