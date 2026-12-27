// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_read/plan.hpp"

#include <stdexcept>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops::detail {

GrReadPlan plan_gr_read(
    std::uint32_t k,
    std::uint32_t n_down,
    const DenseStreamDeviceInfo& dev,
    const GrReadConfig& cfg,
    ttnn::DataType w_down_dtype,
    ttnn::DataType w_up_dtype,
    std::optional<ttnn::DataType> mirror_dtype,
    std::optional<ttnn::Shape> up_scales) {
    if (k != kGrDownK) {
        throw std::invalid_argument("gr_read: K must be 8192");
    }

    GrDownConfig down_cfg;
    down_cfg.emit_inject = cfg.emit_inject;
    down_cfg.fidelity = cfg.fidelity;
    down_cfg.weight_format = cfg.down_weight_format;

    GrUpMixConfig up_cfg;
    up_cfg.emit_bf16 = cfg.emit_bf16;
    up_cfg.emit_fp32 = cfg.emit_fp32;
    up_cfg.mirror_dram = cfg.mirror_dram;
    up_cfg.fidelity = cfg.fidelity;
    up_cfg.weight_format = cfg.up_weight_format;

    GrReadPlan p;
    p.down = plan_gr_down(k, n_down, dev, down_cfg, w_down_dtype, 1U);
    p.up = plan_gr_up_mix(dev, up_cfg, w_up_dtype, mirror_dtype, 1U, up_scales);

    if (p.down.total_cores != p.up.total_cores || p.down.cores != p.up.cores) {
        throw std::invalid_argument("gr_read: GrDown and GrUpMix worker grids must match");
    }

    const bool down_q8 = (p.down.weight_format == WeightFormat::Q8Code);
    const bool up_q8 = (p.up.weight_format == WeightFormat::Q8Code);
    const std::uint64_t w_down_tile = dense_stream_tile_bytes(w_down_dtype);
    const std::uint64_t w_up_tile = dense_stream_tile_bytes(w_up_dtype);
    constexpr std::uint64_t kFp32Tile = 4096ULL;

    const std::uint32_t base_w_down_tiles = p.down.ring_depth * p.down.blk_k;
    const std::uint32_t base_w_up_tiles = 4U * p.up.blk_n * p.up.kt;
    const std::uint32_t base_up_part_tiles = 8U;

    p.down_blk_k = down_q8 ? p.down.blk_k : p.down.kt_per_worker;
    p.cb_w_down_tiles = base_w_down_tiles;
    p.up_blk_n = up_q8 ? p.up.blk_n : 4U;
    p.cb_w_up_tiles = base_w_up_tiles;
    p.cb_up_part_tiles = base_up_part_tiles;

    std::uint64_t cb_bytes = p.down.cb_bytes + p.up.cb_bytes;
    if (cb_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("gr_read: circular buffers exceed available L1");
    }

    // Expand CB_UP_PART to 16 tiles (all 4 scatter groups) when L1 allows.
    const std::uint64_t extra_up_part = (16ULL - base_up_part_tiles) * kFp32Tile;
    if (cb_bytes + extra_up_part <= dev.l1_available_bytes) {
        p.cb_up_part_tiles = 16U;
        cb_bytes += extra_up_part;
    }

    // Expand CB_W_UP to full 128 tiles (all of w_up per core) so NCRISC never stalls on GrDown.
    const std::uint32_t full_w_up_tiles = p.up.nt_per_core * p.up.kt;
    if (full_w_up_tiles > base_w_up_tiles) {
        const std::uint64_t extra_w_up = static_cast<std::uint64_t>(full_w_up_tiles - base_w_up_tiles) * w_up_tile;
        if (cb_bytes + extra_w_up <= dev.l1_available_bytes) {
            p.cb_w_up_tiles = full_w_up_tiles;
            cb_bytes += extra_w_up;
        }
    }

    // For non-Q8 w_down, expand CB_W_DOWN to all DOWN_NT * kt_per_worker tiles (or 4 * kt_per_worker) so NCRISC
    // pipelines multi-N DRAM bursts without backpressure or CB wraparound.
    if (!down_q8) {
        const std::uint32_t full_w_down_tiles = p.down.nt * p.down.kt_per_worker;
        const std::uint32_t mid_w_down_tiles = 4U * p.down.kt_per_worker;
        if (full_w_down_tiles > base_w_down_tiles &&
            cb_bytes + static_cast<std::uint64_t>(full_w_down_tiles - base_w_down_tiles) * w_down_tile <=
                dev.l1_available_bytes) {
            p.cb_w_down_tiles = full_w_down_tiles;
            cb_bytes += static_cast<std::uint64_t>(full_w_down_tiles - base_w_down_tiles) * w_down_tile;
        } else if (
            mid_w_down_tiles > base_w_down_tiles &&
            cb_bytes + static_cast<std::uint64_t>(mid_w_down_tiles - base_w_down_tiles) * w_down_tile <=
                dev.l1_available_bytes) {
            p.cb_w_down_tiles = mid_w_down_tiles;
            cb_bytes += static_cast<std::uint64_t>(mid_w_down_tiles - base_w_down_tiles) * w_down_tile;
        }
    }

    p.cb_bytes = cb_bytes;
    return p;
}

}  // namespace ttiom::ops::detail
