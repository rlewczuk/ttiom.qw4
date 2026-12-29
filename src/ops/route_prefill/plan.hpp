// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "ttiom/ops/route_prefill.hpp"

namespace ttiom::ops::detail {

inline constexpr std::uint32_t kRoutePrefillNumLayers = 41U;
inline constexpr std::uint32_t kRoutePrefillNumExperts = 256U;
inline constexpr std::uint32_t kRoutePrefillTopK = 8U;
inline constexpr std::uint32_t kRoutePrefillTileSide = 32U;
inline constexpr std::uint32_t kRoutePrefillTileCols = 8U;
inline constexpr std::uint32_t kRoutePrefillFp32TileBytes = 4096U;
inline constexpr std::uint32_t kRoutePrefillPicksWords = 16U;
inline constexpr std::uint32_t kRoutePrefillPicksBytes = kRoutePrefillPicksWords * sizeof(std::uint32_t);
inline constexpr std::uint32_t kRoutePrefillSlotMapRowBytes = kRoutePrefillNumExperts * sizeof(std::uint16_t);
inline constexpr std::uint32_t kRoutePrefillEligibilityBytes = kRoutePrefillNumLayers * sizeof(std::uint32_t);
inline constexpr std::uint32_t kRoutePrefillRowRecordBytes = 48U;

enum class RoutePrefillDtype : std::uint8_t {
    Float32,
    Uint32,
    Uint16,
    Other,
};

enum class RoutePrefillLayout : std::uint8_t {
    Tile,
    RowMajor,
    Other,
};

struct RoutePrefillTensorMeta {
    bool is_device = true;
    bool same_device = true;
    bool is_dram = true;
    bool is_interleaved = true;
    RoutePrefillDtype dtype = RoutePrefillDtype::Other;
    RoutePrefillLayout layout = RoutePrefillLayout::Other;
    std::vector<std::uint32_t> logical_shape;
    std::vector<std::uint32_t> padded_shape;
    std::uint32_t page_size = 0U;
    std::uint32_t tile_h = kRoutePrefillTileSide;
    std::uint32_t tile_w = kRoutePrefillTileSide;
    std::uint32_t face_h = 16U;
    std::uint32_t face_w = 16U;
    std::uint64_t buf_addr = 0U;
    std::uint64_t buf_size = 0U;
};

struct RoutePrefillMeta {
    RoutePrefillTensorMeta probs;
    RoutePrefillTensorMeta live_rows;
    RoutePrefillTensorMeta slot_map;
    RoutePrefillTensorMeta eligibility;
    RoutePrefillTensorMeta slot_counts;
    RoutePrefillTensorMeta slot_offsets;
    RoutePrefillTensorMeta gather_rows;
    RoutePrefillTensorMeta gather_weights;
    RoutePrefillTensorMeta target_planes;
    RoutePrefillTensorMeta picks_out;
};

struct RoutePrefillPlan {
    std::uint32_t rows = 0U;
    std::uint32_t tile_rows = 0U;
    std::uint32_t k = kRoutePrefillTopK;
    std::uint32_t num_cores = 0U;
    std::uint32_t num_p2_cores = 1U;  // power-of-two in {1, 2, 4, 8} <= num_cores
    std::uint32_t align = 64U;
    std::uint32_t cb_worker_bytes = 0U;
    std::uint32_t cb_merge_bytes = 0U;
    std::uint64_t total_l1_bytes = 0U;
    // Contiguous [tr_begin, tr_end) tile-row partition per core cid in [0, num_cores).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> core_tile_ranges;
};

// Pure-host planner: validates R, k, grid_cores, align, and L1 budget, and computes
// core partitioning and CB sizes. Throws std::invalid_argument on invalid inputs.
RoutePrefillPlan plan_route_prefill(
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t grid_cores,
    std::uint64_t l1_budget_bytes,
    std::uint32_t align = 64U);

// Pure-host metadata validator: checks cfg, shapes, dtypes, layouts, memory configs,
// page sizes, and buffer aliasing. Returns R on success; throws std::invalid_argument
// naming the offending tensor/field otherwise.
std::uint32_t validate_route_prefill_meta(const RoutePrefillMeta& meta, const RoutePrefillConfig& cfg);

}  // namespace ttiom::ops::detail
