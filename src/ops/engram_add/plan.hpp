// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/engram_add.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kEngramAddTile = 32;
constexpr std::uint32_t kEngramAddStreams = 4;
constexpr std::uint32_t kEngramAddChunksPerStream = 16;
constexpr std::uint32_t kEngramAddTilesPerWorker = 4;
constexpr std::uint32_t kEngramAddWorkers = kEngramAddStreams * kEngramAddChunksPerStream;  // 64
constexpr std::uint32_t kEngramAddStreamWidth = 2048;
constexpr std::uint32_t kEngramAddTotalWidth = kEngramAddStreams * kEngramAddStreamWidth;  // 8192
constexpr std::uint32_t kEngramAddStreamTiles = kEngramAddStreamWidth / kEngramAddTile;    // 64
constexpr std::uint32_t kEngramAddTotalTiles = kEngramAddTotalWidth / kEngramAddTile;      // 256
constexpr std::uint32_t kEngramAddTaps = 4;
constexpr std::uint32_t kEngramAddMinHistorySlots = 9;
constexpr std::uint32_t kEngramAddGridX = 8;
constexpr std::uint32_t kEngramAddGridY = 8;
constexpr std::uint32_t kEngramAddWorkerCols = kEngramAddTilesPerWorker * kEngramAddTile;  // 128
constexpr std::uint32_t kEngramAddWorkerRowBytes = kEngramAddWorkerCols * sizeof(float);   // 512

struct EngramAddPlan {
    float eps = 1e-6f;
    bool zero_centred = true;
    std::uint32_t R = 32;
    std::uint32_t num_tile_rows = 1;
    std::uint32_t H_total = 9;
    std::uint32_t max_hist_writes = 9;
    std::uint32_t num_workers = kEngramAddWorkers;
    std::uint32_t cb_n_slots = 1;       // 2 when R > 32 (ping-pong replaces n_prev copy)
    std::uint32_t stream_cb_slots = 1;  // 2 when R > 32 and L1 allows (double-buffers key/streams/val/out)
    bool dedicated_reducers = false;    // true when R > 32, pipelined, and grid_x >= 9 (4 dedicated reducer cores)

    // Byte offsets within cb_ncrisc_scratch (all 64-byte aligned).
    std::uint32_t zero_slab_off = 0;        // 16 * 64 B = 1 KiB pre-zeroed face for NoC loopback zeroing
    std::uint32_t hist_tmp_off = 0;         // 96 * 512 B = 48 KiB (3 taps x 32 rows of 1 tile-row)
    std::uint32_t tap_src_off = 0;          // 3 * R * 4 B (inverted per-row tap sources)
    std::uint32_t write_tbl_off = 0;        // R * 4 B (write table)
    std::uint32_t raw_tbl_off = 0;          // max(R, H_total) * 4 B (temporary table read buffer)
    std::uint32_t hist_write_data_off = 0;  // max_hist_writes * 512 B (buffered history writes)
    std::uint32_t hist_write_slot_off = 0;  // max_hist_writes * 4 B (destination slot per buffered write)
    std::uint32_t ncrisc_scratch_bytes = 0;

    std::uint64_t cb_bytes = 0;

    // 64 worker cores in CoreRange({0, 0}, {7, 7}) ROW_MAJOR order:
    // index s * 16 + c -> CoreCoord{c % 8, 2 * s + c / 8}.
    std::vector<tt::tt_metal::CoreCoord> worker_cores;
    // Stream s reducer core = CoreCoord{0, 2 * s} (c = 0 of stream s).
    std::array<tt::tt_metal::CoreCoord, kEngramAddStreams> reducer_cores{};
    // Stream s multicast box = CoreRange({0, 2 * s}, {7, 2 * s + 1}) (16 cores).
    std::array<tt::tt_metal::CoreRange, kEngramAddStreams> stream_mcast_boxes{
        tt::tt_metal::CoreRange({0, 0}, {7, 1}),
        tt::tt_metal::CoreRange({0, 2}, {7, 3}),
        tt::tt_metal::CoreRange({0, 4}, {7, 5}),
        tt::tt_metal::CoreRange({0, 6}, {7, 7}),
    };
};

// Builds and validates an EngramAddPlan on host without opening a device.
EngramAddPlan plan_engram_add(
    const DenseStreamDeviceInfo& dev, std::uint32_t R, std::uint32_t H_total, const EngramAddConfig& cfg = {});

}  // namespace ttiom::ops::detail
