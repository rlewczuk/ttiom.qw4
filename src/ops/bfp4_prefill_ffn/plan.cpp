// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/bfp4_prefill_ffn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <tt-metalium/core_coord.hpp>

namespace ttiom::ops {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MathFidelity;

constexpr std::uint32_t kBf16TileBytes = 2048U;
constexpr std::uint32_t kFp32TileBytes = 4096U;
constexpr std::uint32_t kAlignBytes = 64U;
constexpr std::uint32_t kMaxKb = 16U;
constexpr std::uint32_t kWorkItemBytes = 12U;
constexpr std::uint32_t kXStageBytes = 4096U;

std::uint32_t align_up_64(std::uint32_t bytes) { return (bytes + (kAlignBytes - 1U)) & ~(kAlignBytes - 1U); }

bool is_valid_fidelity(MathFidelity f) {
    return f == MathFidelity::LoFi || f == MathFidelity::HiFi2 || f == MathFidelity::HiFi3 || f == MathFidelity::HiFi4;
}

std::uint32_t largest_divisor_le(std::uint32_t n, std::uint32_t cap) {
    for (std::uint32_t d = std::min(n, cap); d >= 1U; --d) {
        if ((n % d) == 0U) {
            return d;
        }
    }
    return 1U;
}

struct GridChoice {
    std::uint32_t w = 1U;
    std::uint32_t h = 1U;
    std::uint32_t group_h = 1U;
};

GridChoice select_grid_and_groups(std::uint32_t dt, std::uint32_t it, std::uint32_t grid_x, std::uint32_t grid_y) {
    auto rect_key = [&](std::uint32_t w, std::uint32_t h) {
        const std::uint32_t area = w * h;
        const std::uint32_t max_cols = (dt + area - 1U) / area;
        const std::uint32_t non_divisor = (dt % area == 0U) ? 0U : 1U;
        const std::uint32_t diff = (w >= h) ? (w - h) : (h - w);
        const std::uint32_t tall = (w >= h) ? 0U : 1U;
        return std::make_tuple(max_cols, non_divisor, std::numeric_limits<std::uint32_t>::max() - area, diff, tall);
    };

    std::uint32_t best_w = 1U;
    std::uint32_t best_h = 1U;
    auto best_key = rect_key(1U, 1U);
    const std::uint32_t max_h = std::min(grid_y, dt);
    for (std::uint32_t h = 1U; h <= max_h; ++h) {
        const std::uint32_t max_w = std::min(grid_x, dt / h);
        for (std::uint32_t w = 1U; w <= max_w; ++w) {
            const auto k = rect_key(w, h);
            if (k < best_key) {
                best_key = k;
                best_w = w;
                best_h = h;
            }
        }
    }

    // Use single-row horizontal strips (group_h = 1) when it is divisible by best_w (or <= 2 * best_w)
    // so Stage A maximizes num_groups (fewer waves) and reuses tilized x across max_it_per_core columns.
    std::uint32_t best_gh = 1U;
    if ((it % best_w) != 0U && it > 2U * best_w) {
        auto gh_key = [&](std::uint32_t gh) {
            const std::uint32_t gs = best_w * gh;
            const std::uint32_t max_it = (it + gs - 1U) / gs;
            const std::uint32_t non_div = (it % gs == 0U) ? 0U : 1U;
            return std::make_tuple(max_it, non_div, gh);
        };
        auto best_gh_key = gh_key(1U);
        for (std::uint32_t gh = 1U; gh <= best_h; ++gh) {
            if ((best_h % gh) != 0U) {
                continue;
            }
            const auto k = gh_key(gh);
            if (k < best_gh_key) {
                best_gh_key = k;
                best_gh = gh;
            }
        }
    }
    return GridChoice{.w = best_w, .h = best_h, .group_h = best_gh};
}

}  // namespace

Bfp4PrefillFfnPlan plan_bfp4_prefill_ffn(
    std::uint32_t slots,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t inter,
    const DenseStreamDeviceInfo& dev,
    const Bfp4PrefillFfnConfig& cfg) {
    if (slots == 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: slots must be >= 1");
    }
    if (rows < kBfp4PrefillFfnTile || (rows % kBfp4PrefillFfnTile) != 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: rows must be a positive multiple of 32");
    }
    if (dim < 2U * kBfp4PrefillFfnTile || (dim % (2U * kBfp4PrefillFfnTile)) != 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: dim must be a positive multiple of 64");
    }
    if (inter < kBfp4PrefillFfnTile || (inter % kBfp4PrefillFfnTile) != 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: inter must be a positive multiple of 32");
    }
    if (cfg.k == 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: k must be >= 1");
    }
    if (!std::isfinite(cfg.swiglu_limit) || cfg.swiglu_limit < 0.0f) {
        throw std::invalid_argument("bfp4_prefill_ffn: swiglu_limit must be finite and >= 0");
    }
    if (!is_valid_fidelity(cfg.fidelity)) {
        throw std::invalid_argument("bfp4_prefill_ffn: unsupported MathFidelity");
    }
    if (dev.banks == 0U || dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: device must have positive banks and compute grid");
    }

    const std::uint32_t rt = rows / kBfp4PrefillFfnTile;
    const std::uint32_t dt = dim / kBfp4PrefillFfnTile;
    const std::uint32_t it = inter / kBfp4PrefillFfnTile;

    const std::uint64_t slot_pages_64 = std::uint64_t{dt} * it;
    const std::uint64_t total_w_pages_64 = std::uint64_t{slots} * slot_pages_64;
    const std::uint64_t total_picks_64 = std::uint64_t{cfg.k} * rows;
    const std::uint64_t max_u32 = std::numeric_limits<std::uint32_t>::max();
    if (slot_pages_64 > max_u32 || total_w_pages_64 > max_u32 || total_picks_64 > max_u32 ||
        (total_picks_64 * 4ULL) > max_u32 || ((std::uint64_t{slots} + 1ULL) * 4ULL) > max_u32) {
        throw std::invalid_argument("bfp4_prefill_ffn: tensor size overflows uint32_t");
    }

    const GridChoice grid = select_grid_and_groups(dt, it, dev.grid_x, dev.grid_y);
    const std::uint32_t total_cores = grid.w * grid.h;
    const std::uint32_t group_size = grid.w * grid.group_h;
    const std::uint32_t num_groups = grid.h / grid.group_h;
    const std::uint32_t max_cols_per_core = (dt + total_cores - 1U) / total_cores;
    const std::uint32_t max_it_per_core = (it + group_size - 1U) / group_size;

    const std::uint32_t kb_gu = largest_divisor_le(dt, kMaxKb);
    const std::uint32_t nb_gu = dt / kb_gu;
    const std::uint32_t kb_down = largest_divisor_le(it, kMaxKb);
    const std::uint32_t nb_down = it / kb_down;

    const std::uint64_t cb_out_acc = std::uint64_t{max_cols_per_core} * rt * kFp32TileBytes;
    const std::uint64_t cb_w_gu = 2ULL * max_it_per_core * dt * kBfp4PrefillFfnPageBytes;
    const std::uint64_t cb_wgt_tile = 2ULL * kFp32TileBytes;
    const std::uint64_t cb_h_recv = 2ULL * it * kBf16TileBytes;  // double-buffered across m in Stage B
    const std::uint64_t cb_w_down = 2ULL * it * kBfp4PrefillFfnPageBytes;
    const std::uint64_t cb_acc_io = 16ULL * kFp32TileBytes;  // 8 tiles cb_acc_in + 8 tiles cb_acc_out (2x4 double-buf)
    const std::uint32_t cb_meta_bytes = align_up_64(std::max(5U, 1U + num_groups) * 4U);
    const std::uint64_t cb_meta = cb_meta_bytes;

    const std::uint64_t slot_counts_bytes = align_up_64(slots * 4U);
    const std::uint64_t slot_offsets_bytes = align_up_64((slots + 1U) * 4U);

    std::uint32_t chosen_mb = 0U;
    std::uint32_t chosen_ring_x = 0U;
    std::uint32_t chosen_max_wi = 0U;
    std::uint32_t chosen_scratch_r = 0U;
    std::uint32_t chosen_scratch_w = 0U;
    std::uint64_t chosen_cb_bytes = 0U;

    for (const std::uint32_t mb_wave : {8U, 4U, 2U, 1U}) {
        const std::uint64_t max_wi_64 = std::uint64_t{slots} + (total_picks_64 / (std::uint64_t{mb_wave} * 32ULL));
        if (max_wi_64 * kWorkItemBytes > max_u32) {
            continue;
        }
        const std::uint32_t max_wi = static_cast<std::uint32_t>(max_wi_64);
        const std::uint32_t wi_bytes = align_up_64(max_wi * kWorkItemBytes);
        const std::uint32_t slice_bytes = align_up_64((mb_wave * 32U * 4U) + kAlignBytes);
        const std::uint64_t sr_64 =
            slot_counts_bytes + slot_offsets_bytes + wi_bytes + (std::uint64_t{num_groups} * slice_bytes);
        const std::uint64_t sw_64 =
            slot_counts_bytes + slot_offsets_bytes + wi_bytes + (2ULL * slice_bytes) + kXStageBytes;
        if (sr_64 > max_u32 || sw_64 > max_u32) {
            continue;
        }
        const std::uint64_t cb_h_store = std::uint64_t{mb_wave} * max_it_per_core * kBf16TileBytes;

        for (const std::uint32_t ring_x : {2U, 1U}) {
            const std::uint64_t cb_x = std::uint64_t{ring_x} * dt * kBf16TileBytes;
            const std::uint64_t total = cb_out_acc + cb_x + cb_w_gu + cb_wgt_tile + cb_h_store + cb_h_recv + cb_w_down +
                                        cb_acc_io + cb_meta + sr_64 + sw_64;
            if (total <= dev.l1_available_bytes) {
                chosen_mb = mb_wave;
                chosen_ring_x = ring_x;
                chosen_max_wi = max_wi;
                chosen_scratch_r = static_cast<std::uint32_t>(sr_64);
                chosen_scratch_w = static_cast<std::uint32_t>(sw_64);
                chosen_cb_bytes = total;
                break;
            }
        }
        if (chosen_mb != 0U) {
            break;
        }
    }

    if (chosen_mb == 0U) {
        throw std::invalid_argument("bfp4_prefill_ffn: circular buffers exceed available L1");
    }

    Bfp4PrefillFfnPlan p;
    p.slots = slots;
    p.rows = rows;
    p.dim = dim;
    p.inter = inter;
    p.rt = rt;
    p.dt = dt;
    p.it = it;
    p.k = cfg.k;
    p.kb_gu = kb_gu;
    p.nb_gu = nb_gu;
    p.kb_down = kb_down;
    p.nb_down = nb_down;
    p.mb_wave = chosen_mb;
    p.ring_x = chosen_ring_x;
    p.rect_w = grid.w;
    p.rect_h = grid.h;
    p.total_cores = total_cores;
    p.group_h = grid.group_h;
    p.group_size = group_size;
    p.num_groups = num_groups;
    p.max_cols_per_core = max_cols_per_core;
    p.max_it_per_core = max_it_per_core;
    p.max_work_items = chosen_max_wi;
    p.banks = dev.banks;
    p.cb_meta_bytes = cb_meta_bytes;
    p.scratch_r_bytes = chosen_scratch_r;
    p.scratch_w_bytes = chosen_scratch_w;
    p.fidelity = cfg.fidelity;
    p.cb_bytes = chosen_cb_bytes;
    p.worker_grid = CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{grid.w - 1U, grid.h - 1U}));
    return p;
}

}  // namespace ttiom::ops
