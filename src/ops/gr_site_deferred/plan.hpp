// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/gr_site_deferred.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kGrSiteDeferredTile = 32;
constexpr std::uint32_t kGrSiteDeferredStreams = 4;
constexpr std::uint32_t kGrSiteDeferredStreamWidth = 2048;
constexpr std::uint32_t kGrSiteDeferredK = kGrSiteDeferredStreams * kGrSiteDeferredStreamWidth;
constexpr std::uint32_t kGrSiteDeferredActN = 256;
constexpr std::uint32_t kGrSiteDeferredInjectN = 288;
constexpr std::uint32_t kGrSiteDeferredPostReplicas = 4;
constexpr std::uint32_t kGrSiteDeferredChunkTiles = 4;

constexpr bool gr_site_deferred_has_write(GrSiteDeferredMode mode) { return mode != GrSiteDeferredMode::NormDownOnly; }

constexpr bool gr_site_deferred_has_ffn_combine(GrSiteDeferredMode mode) {
    return mode == GrSiteDeferredMode::WriteNormDownFfnCombine;
}

struct GrSiteDeferredPlan {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t stream_width = 0;
    std::uint32_t banks = 0;
    std::uint32_t cores_per_bank = 8;
    std::uint32_t total_cores = 0;
    std::uint32_t workers_per_stream = 0;
    std::uint32_t kt_per_bank = 0;
    std::uint32_t kt_per_worker = 0;
    std::uint32_t chunks_per_worker = 0;
    std::uint32_t blk_k = 0;
    std::uint32_t ring_depth = 4;
    GrSiteDeferredMode mode = GrSiteDeferredMode::WriteNormDown;
    bool emit_inject = true;
    float eps = 1e-6f;
    bool zero_centred = true;
    WeightFormat weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint64_t cb_bytes = 0;

    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_k_start;
    std::vector<std::uint32_t> core_bank_k_start;
    std::vector<std::uint32_t> core_stream;
    std::vector<std::uint32_t> core_stream_slot;
    std::array<std::uint32_t, kGrSiteDeferredStreams> stream_reducer_slots{};
    std::array<tt::tt_metal::CoreCoord, kGrSiteDeferredStreams> stream_reducer_cores{};
    bool compact_row_banks = false;
    std::array<std::uint32_t, 8> bank_rows{};
    std::vector<tt::tt_metal::CoreCoord> down_reducer_cores;
    std::array<std::vector<tt::tt_metal::CoreCoord>, kGrSiteDeferredStreams> stream_down_reducers{};
    std::vector<std::int32_t> core_reduce_n;
    std::vector<std::int32_t> core_reduce_s;
    std::vector<tt::tt_metal::CoreCoord> post_cores;
};

// Builds and validates a GrSiteDeferredPlan on host without opening a device.
GrSiteDeferredPlan plan_gr_site_deferred(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const GrSiteDeferredConfig& cfg = {},
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16);

}  // namespace ttiom::ops::detail
