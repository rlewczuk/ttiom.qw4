// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/bfp4_expert_gate_up.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include <tt-metalium/core_coord.hpp>

namespace ttiom::ops {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

constexpr std::uint32_t kMaxWorkerCores = 64;
constexpr std::uint32_t kMaxKb = 16;
constexpr std::uint32_t kBf16TileBytes = 2048;
constexpr std::uint32_t kFp32TileBytes = 4096;
constexpr std::uint32_t kAlignBytes = 64;
constexpr std::uint32_t kPreferredRingWSlots = 8;
constexpr std::uint32_t kMinRingWSlots = 4;
constexpr std::uint32_t kCbOutTiles = 4;
constexpr std::uint32_t kCbWgtTileSlots = 2;

bool is_supported_bucket(std::uint32_t g) { return g == 8U || g == 16U || g == 32U || g == 64U || g == 128U; }

std::uint32_t align_up_64(std::uint32_t bytes) { return (bytes + (kAlignBytes - 1U)) & ~(kAlignBytes - 1U); }

std::uint32_t abs_diff(std::uint32_t a, std::uint32_t b) { return a >= b ? (a - b) : (b - a); }

bool better_rect(std::uint32_t w, std::uint32_t h, std::uint32_t best_w, std::uint32_t best_h) {
    if (best_w == 0U) {
        return true;
    }
    const std::uint32_t area = w * h;
    const std::uint32_t best_area = best_w * best_h;
    if (area != best_area) {
        return area > best_area;
    }
    const std::uint32_t diff = abs_diff(w, h);
    const std::uint32_t best_diff = abs_diff(best_w, best_h);
    if (diff != best_diff) {
        return diff < best_diff;
    }
    return w > best_w;
}

}  // namespace

Bfp4ExpertGateUpPlan plan_bfp4_expert_gate_up(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const Bfp4ExpertGateUpConfig& cfg,
    bool x_l1_sharded) {
    if (!is_supported_bucket(g)) {
        throw std::invalid_argument("bfp4_expert_gate_up: G must be one of {8, 16, 32, 64, 128}");
    }
    if (k == 0U || k % kBfp4ExpertGateUpTile != 0U) {
        throw std::invalid_argument("bfp4_expert_gate_up: K must be a positive multiple of 32");
    }
    if (n == 0U || n % kBfp4ExpertGateUpTile != 0U) {
        throw std::invalid_argument("bfp4_expert_gate_up: N must be a positive multiple of 32");
    }
    if (dev.banks == 0U || dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("bfp4_expert_gate_up: device must have positive banks and compute grid");
    }
    if (!std::isfinite(cfg.swiglu_limit) || cfg.swiglu_limit < 0.0f) {
        throw std::invalid_argument("bfp4_expert_gate_up: swiglu_limit must be finite and >= 0");
    }
    if (cfg.m_live == 0U || cfg.m_live > kBfp4ExpertGateUpTile) {
        throw std::invalid_argument("bfp4_expert_gate_up: m_live must be in [1, 32]");
    }

    const std::uint32_t kt = k / kBfp4ExpertGateUpTile;
    const std::uint32_t nt = n / kBfp4ExpertGateUpTile;

    std::uint32_t kb = 1U;
    for (std::uint32_t cand = std::min(kt, kMaxKb); cand >= 1U; --cand) {
        if (kt % cand == 0U) {
            kb = cand;
            break;
        }
    }
    const std::uint32_t nb = kt / kb;

    const std::uint64_t max_items_64 = std::uint64_t{g} * nt;
    const auto cap = static_cast<std::uint32_t>(std::min<std::uint64_t>(kMaxWorkerCores, max_items_64));

    std::uint32_t div_w = 0U;
    std::uint32_t div_h = 0U;
    std::uint32_t gen_w = 0U;
    std::uint32_t gen_h = 0U;
    for (std::uint32_t w = 1U; w <= std::min(dev.grid_x, cap); ++w) {
        for (std::uint32_t h = 1U; h <= std::min(dev.grid_y, cap / w); ++h) {
            const std::uint32_t cores = w * h;
            if (better_rect(w, h, gen_w, gen_h)) {
                gen_w = w;
                gen_h = h;
            }
            if (max_items_64 % cores == 0ULL && better_rect(w, h, div_w, div_h)) {
                div_w = w;
                div_h = h;
            }
        }
    }

    const bool use_div = (div_w > 0U) && ((div_w * div_h) * 2U >= (gen_w * gen_h));
    const std::uint32_t rect_w = use_div ? div_w : gen_w;
    const std::uint32_t rect_h = use_div ? div_h : gen_h;
    if (rect_w == 0U || rect_h == 0U) {
        throw std::invalid_argument("bfp4_expert_gate_up: cannot form rectangular worker grid");
    }

    const std::uint32_t idx_page_bytes = align_up_64(std::max<std::uint32_t>(kAlignBytes, g * 2U));
    const std::uint32_t wgt_raw_bytes = g * kBfp4ExpertGateUpTile * static_cast<std::uint32_t>(sizeof(float));

    const std::uint64_t cb_x = std::uint64_t{kt} * kBf16TileBytes;
    const std::uint64_t cb_wgt_tile = std::uint64_t{kCbWgtTileSlots} * kFp32TileBytes;
    constexpr std::uint64_t cb_meta = kAlignBytes;
    const std::uint64_t cb_idx_r = 2ULL * idx_page_bytes;
    const std::uint64_t cb_idx_w = (3ULL * idx_page_bytes) + kAlignBytes;
    const std::uint64_t cb_wgt_raw = wgt_raw_bytes;
    constexpr std::uint64_t cb_zero = kBf16TileBytes;
    const std::uint64_t cb_out = std::uint64_t{kCbOutTiles} * kBf16TileBytes;
    const std::uint64_t cb_fixed = cb_x + cb_wgt_tile + cb_meta + cb_idx_r + cb_idx_w + cb_wgt_raw + cb_zero + cb_out;
    const std::uint64_t w_slot_bytes = std::uint64_t{kb} * kBfp4ExpertGateUpPageBytes;

    std::uint32_t ring_w_slots = 0U;
    std::uint64_t cb_bytes = 0U;
    for (const std::uint32_t cand_slots : {kPreferredRingWSlots, kMinRingWSlots}) {
        const std::uint64_t cand_bytes = cb_fixed + (2ULL * cand_slots * w_slot_bytes);
        if (cand_bytes <= dev.l1_available_bytes) {
            ring_w_slots = cand_slots;
            cb_bytes = cand_bytes;
            break;
        }
    }
    if (ring_w_slots == 0U) {
        throw std::invalid_argument("bfp4_expert_gate_up: circular buffers exceed available L1");
    }

    Bfp4ExpertGateUpPlan p;
    p.g = g;
    p.k = k;
    p.n = n;
    p.kt = kt;
    p.nt = nt;
    p.kb = kb;
    p.nb = nb;
    p.banks = dev.banks;
    p.rect_w = rect_w;
    p.rect_h = rect_h;
    p.total_cores = rect_w * rect_h;
    p.ring_w_slots = ring_w_slots;
    p.cb_out_tiles = kCbOutTiles;
    p.cb_wgt_tile_slots = kCbWgtTileSlots;
    p.idx_page_bytes = idx_page_bytes;
    p.wgt_raw_bytes = wgt_raw_bytes;
    p.x_l1_sharded = x_l1_sharded;
    p.cb_bytes = cb_bytes;
    p.worker_grid = CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{rect_w - 1U, rect_h - 1U}));
    return p;
}

Bfp4ExpertGateUpItemRange bfp4_expert_gate_up_item_range(
    std::uint32_t total_items, std::uint32_t total_cores, std::uint32_t core_id) {
    if (total_cores == 0U || core_id >= total_cores) {
        return {};
    }
    const std::uint32_t base = total_items / total_cores;
    const std::uint32_t rem = total_items % total_cores;
    const std::uint32_t start = (core_id * base) + (core_id < rem ? core_id : rem);
    const std::uint32_t count = base + (core_id < rem ? 1U : 0U);
    return {.start = start, .count = count};
}

}  // namespace ttiom::ops
