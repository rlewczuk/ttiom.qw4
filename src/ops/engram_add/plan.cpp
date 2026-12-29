// SPDX-License-Identifier: Apache-2.0

#include "ops/engram_add/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <tt-metalium/core_coord.hpp>

namespace ttiom::ops::detail {

namespace {

std::uint64_t align64(std::uint64_t n) { return (n + 63ULL) & ~63ULL; }

}  // namespace

EngramAddPlan plan_engram_add(
    const DenseStreamDeviceInfo& dev, std::uint32_t R, std::uint32_t H_total, const EngramAddConfig& cfg) {
    if (dev.grid_x < kEngramAddGridX || dev.grid_y < kEngramAddGridY) {
        throw std::invalid_argument("engram_add: device compute grid must be at least 8x8");
    }
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f) {
        throw std::invalid_argument("engram_add: eps must be finite and > 0");
    }
    if (R == 0 || (R % kEngramAddTile) != 0) {
        throw std::invalid_argument(
            "engram_add: R (" + std::to_string(R) + ") must be a positive multiple of " +
            std::to_string(kEngramAddTile));
    }
    if (H_total < kEngramAddMinHistorySlots) {
        throw std::invalid_argument(
            "engram_add: history height H_total (" + std::to_string(H_total) + ") must be at least " +
            std::to_string(kEngramAddMinHistorySlots));
    }

    constexpr std::uint64_t fp32_tile = 4096ULL;
    const std::uint32_t num_tile_rows = R / kEngramAddTile;
    // At most min(R, H_total) rows can write distinct history slots in a single step;
    // cap by R when R > 32 (if R == 32 we flush immediately after tile-row 0, needing <= min(32, H_total)).
    const std::uint32_t max_hist_writes = std::min(R, H_total);

    // NCRISC scratch layout (all offsets 64-byte aligned, computed in uint64_t to prevent overflow):
    const std::uint32_t cb_n_slots = (num_tile_rows > 1U) ? 2U : 1U;
    const std::uint64_t R64 = R;
    const std::uint64_t H64 = H_total;
    const std::uint64_t max_hw64 = max_hist_writes;
    std::uint64_t off = 0;
    const std::uint64_t zero_slab_off = off;
    off += 1024ULL;  // 16 * 64 B = 1 full FP32 face of zeros
    const std::uint64_t hist_tmp_off = off;
    off += align64(3ULL * kEngramAddTile * kEngramAddWorkerRowBytes);  // 48 KiB
    const std::uint64_t tap_src_off = off;
    off += align64(3ULL * R64 * sizeof(std::uint32_t));
    const std::uint64_t write_tbl_off = off;
    off += align64(R64 * sizeof(std::uint32_t));
    const std::uint64_t raw_tbl_off = off;
    // Pad by 64 B so DRAM-aligned 64 B reads at the tail never overrun.
    off += align64(std::max(R64, H64) * sizeof(std::uint32_t) + 64ULL);
    const std::uint64_t hist_write_data_off = off;
    off += align64(max_hw64 * kEngramAddWorkerRowBytes);
    const std::uint64_t hist_write_slot_off = off;
    off += align64(max_hw64 * sizeof(std::uint32_t));
    // +64 B headroom so runtime 64-byte alignment of CB base pointer never overruns.
    const std::uint64_t ncrisc_scratch_bytes = off + 64ULL;

    // Worst-case transient CB footprint on a reducer core:
    //   cb_key (4*s) + cb_streams (4*s) + cb_val (4*s) + cb_wk (4) + cb_wq (4) + cb_wc (4) +
    //   cb_wraw (4) + cb_conv_w (16) + cb_part (1) + cb_recv (16) + cb_s (1) + cb_scale (1) +
    //   cb_gate (1) + cb_scale_n (1) + cb_gated (4) + cb_n (4 * cb_n_slots) + cb_c_init (4) +
    //   cb_tap (12) + cb_out (4*s) = 73 + 16 * stream_cb_slots + 4 * cb_n_slots FP32 tiles
    //   + cb_live_scratch (64 B) + cb_live_brisc (64 B) + cb_ncrisc_scratch.
    std::uint32_t stream_cb_slots = (num_tile_rows > 1U) ? 2U : 1U;
    auto total_cb_bytes = [&](std::uint32_t s_slots) -> std::uint64_t {
        const std::uint64_t tiles = 73ULL + (16ULL * s_slots) + (std::uint64_t{cb_n_slots} * kEngramAddTilesPerWorker);
        return tiles * fp32_tile + 128ULL + ncrisc_scratch_bytes;
    };
    if (stream_cb_slots > 1U && total_cb_bytes(stream_cb_slots) > dev.l1_available_bytes) {
        stream_cb_slots = 1U;
    }
    const std::uint64_t cb_bytes = total_cb_bytes(stream_cb_slots);
    if (cb_bytes > dev.l1_available_bytes || ncrisc_scratch_bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "engram_add: circular buffers (" + std::to_string(cb_bytes) + " B) exceed available L1 (" +
            std::to_string(dev.l1_available_bytes) + " B) for R=" + std::to_string(R) +
            ", H_total=" + std::to_string(H_total));
    }

    EngramAddPlan p;
    p.eps = cfg.eps;
    p.zero_centred = cfg.zero_centred;
    p.R = R;
    p.num_tile_rows = num_tile_rows;
    p.H_total = H_total;
    p.max_hist_writes = max_hist_writes;
    p.num_workers = kEngramAddWorkers;
    p.cb_n_slots = cb_n_slots;
    p.stream_cb_slots = stream_cb_slots;
    p.dedicated_reducers = (num_tile_rows > 1U && stream_cb_slots == 2U && dev.grid_x >= kEngramAddGridX + 1U);
    p.zero_slab_off = static_cast<std::uint32_t>(zero_slab_off);
    p.hist_tmp_off = static_cast<std::uint32_t>(hist_tmp_off);
    p.tap_src_off = static_cast<std::uint32_t>(tap_src_off);
    p.write_tbl_off = static_cast<std::uint32_t>(write_tbl_off);
    p.raw_tbl_off = static_cast<std::uint32_t>(raw_tbl_off);
    p.hist_write_data_off = static_cast<std::uint32_t>(hist_write_data_off);
    p.hist_write_slot_off = static_cast<std::uint32_t>(hist_write_slot_off);
    p.ncrisc_scratch_bytes = static_cast<std::uint32_t>(ncrisc_scratch_bytes);
    p.cb_bytes = cb_bytes;

    const tt::tt_metal::CoreRange grid({0, 0}, {kEngramAddGridX - 1, kEngramAddGridY - 1});
    p.worker_cores = corerange_to_cores(tt::tt_metal::CoreRangeSet(grid), std::nullopt, true);
    for (std::uint32_t s = 0; s < kEngramAddStreams; ++s) {
        p.reducer_cores[s] =
            p.dedicated_reducers ? tt::tt_metal::CoreCoord{kEngramAddGridX, 2 * s} : tt::tt_metal::CoreCoord{0, 2 * s};
        p.stream_mcast_boxes[s] = tt::tt_metal::CoreRange({0, 2 * s}, {kEngramAddGridX - 1, 2 * s + 1});
    }
    return p;
}

}  // namespace ttiom::ops::detail
