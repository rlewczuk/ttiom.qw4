// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/expert_gate_up.hpp"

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

constexpr std::uint32_t kMaxPb = 8U;
constexpr std::uint32_t kMaxASlots = 4U;
constexpr std::uint32_t kCodeTileBytes = 512U;
constexpr std::uint32_t kBf16TileBytes = 2048U;
constexpr std::uint32_t kFp32TileBytes = 4096U;
constexpr std::uint32_t kAlignBytes = 64U;
constexpr std::uint32_t kRingWSlots = 3U;
constexpr std::uint32_t kCbOutTiles = 4U;
constexpr std::uint32_t kCbWgtTileSlots = 2U;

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
        return area < best_area;
    }
    const std::uint32_t diff = abs_diff(w, h);
    const std::uint32_t best_diff = abs_diff(best_w, best_h);
    if (diff != best_diff) {
        return diff < best_diff;
    }
    return w > best_w;
}

}  // namespace

ExpertGateUpPlan plan_expert_gate_up(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const ExpertGateUpConfig& cfg,
    bool x_l1_sharded) {
    if (!is_supported_bucket(g)) {
        throw std::invalid_argument("expert_gate_up: G must be one of {8, 16, 32, 64, 128}");
    }
    if (k == 0U || k % (2U * kExpertGateUpTile) != 0U) {
        throw std::invalid_argument("expert_gate_up: K must be a positive multiple of 64");
    }
    if (n == 0U || n % kExpertGateUpTile != 0U) {
        throw std::invalid_argument("expert_gate_up: N must be a positive multiple of 32");
    }
    if (dev.banks == 0U || dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("expert_gate_up: device must have positive banks and compute grid");
    }
    if (!std::isfinite(cfg.swiglu_limit) || cfg.swiglu_limit < 0.0f) {
        throw std::invalid_argument("expert_gate_up: swiglu_limit must be finite and >= 0");
    }
    if (cfg.m_live == 0U || cfg.m_live > kExpertGateUpTile) {
        throw std::invalid_argument("expert_gate_up: m_live must be in [1, 32]");
    }

    const std::uint32_t kt = k / kExpertGateUpTile;
    const std::uint32_t kp = kt / 2U;
    const std::uint32_t nt = n / kExpertGateUpTile;
    const std::uint32_t nso = (kt + 31U) / 32U;

    std::uint32_t pb = 1U;
    for (std::uint32_t cand = std::min(kp, kMaxPb); cand >= 1U; --cand) {
        if (kp % cand == 0U) {
            pb = cand;
            break;
        }
    }
    const std::uint32_t nb = kp / pb;

    const std::uint64_t total_items = std::uint64_t{g} * nt;
    const std::uint64_t max_cores = std::uint64_t{dev.grid_x} * dev.grid_y;
    const std::uint64_t min_per_core = (total_items + max_cores - 1ULL) / max_cores;

    std::uint32_t rect_w = 0U;
    std::uint32_t rect_h = 0U;
    for (std::uint32_t w = 1U; w <= dev.grid_x; ++w) {
        for (std::uint32_t h = 1U; h <= dev.grid_y; ++h) {
            const std::uint64_t cores = std::uint64_t{w} * h;
            const std::uint64_t per_core = (total_items + cores - 1ULL) / cores;
            if (per_core == min_per_core && better_rect(w, h, rect_w, rect_h)) {
                rect_w = w;
                rect_h = h;
            }
        }
    }
    if (rect_w == 0U || rect_h == 0U) {
        throw std::invalid_argument("expert_gate_up: cannot form rectangular worker grid");
    }

    const std::uint32_t idx_page_bytes = align_up_64(std::max<std::uint32_t>(kAlignBytes, g * 2U));
    const std::uint32_t wgt_raw_bytes = g * kExpertGateUpTile * static_cast<std::uint32_t>(sizeof(float));
    const std::uint32_t stg_block_bytes = align_up_64(pb * kExpertGateUpPageBytes);

    const std::uint64_t cb_w_gate = std::uint64_t{kRingWSlots} * (2ULL * pb) * kCodeTileBytes;
    const std::uint64_t cb_w_up = std::uint64_t{kRingWSlots} * (2ULL * pb) * kCodeTileBytes;
    const std::uint64_t cb_s_gate = 2ULL * nso * kBf16TileBytes;
    const std::uint64_t cb_s_up = 2ULL * nso * kBf16TileBytes;
    const std::uint64_t cb_wgt_tile = std::uint64_t{kCbWgtTileSlots} * kFp32TileBytes;
    constexpr std::uint64_t cb_meta = kAlignBytes;
    const std::uint64_t cb_x = std::uint64_t{kt} * kBf16TileBytes;
    const std::uint64_t cb_idx_r = 2ULL * idx_page_bytes;
    const std::uint64_t cb_idx_w = (3ULL * idx_page_bytes) + kAlignBytes;
    const std::uint64_t cb_wgt_raw = wgt_raw_bytes;
    constexpr std::uint64_t cb_zero = kBf16TileBytes;
    const std::uint64_t cb_stg_gate = 2ULL * stg_block_bytes;
    const std::uint64_t cb_stg_up = 2ULL * stg_block_bytes;
    const std::uint64_t cb_out = std::uint64_t{kCbOutTiles} * kBf16TileBytes;
    const std::uint64_t cb_dec = std::uint64_t{kt} * kBf16TileBytes;
    constexpr std::uint64_t cb_gate_fp32 = kFp32TileBytes;

    const std::uint64_t fixed_bytes = cb_w_gate + cb_w_up + cb_s_gate + cb_s_up + cb_wgt_tile + cb_meta + cb_x +
                                      cb_idx_r + cb_idx_w + cb_wgt_raw + cb_zero + cb_stg_gate + cb_stg_up + cb_out +
                                      cb_dec + cb_gate_fp32;

    std::uint32_t a_slots = 0U;
    std::uint64_t cb_bytes = 0U;
    for (std::uint32_t cand = kMaxASlots; cand >= 1U; --cand) {
        const std::uint64_t total = fixed_bytes + (std::uint64_t{cand} * kt * kBf16TileBytes);
        if (total <= dev.l1_available_bytes) {
            a_slots = cand;
            cb_bytes = total;
            break;
        }
    }
    if (a_slots == 0U) {
        throw std::invalid_argument("expert_gate_up: circular buffers exceed available L1");
    }

    ExpertGateUpPlan p;
    p.g = g;
    p.k = k;
    p.n = n;
    p.kt = kt;
    p.kp = kp;
    p.nt = nt;
    p.pb = pb;
    p.nb = nb;
    p.nso = nso;
    p.a_slots = a_slots;
    p.banks = dev.banks;
    p.rect_w = rect_w;
    p.rect_h = rect_h;
    p.total_cores = rect_w * rect_h;
    p.ring_w_slots = kRingWSlots;
    p.cb_out_tiles = kCbOutTiles;
    p.cb_wgt_tile_slots = kCbWgtTileSlots;
    p.idx_page_bytes = idx_page_bytes;
    p.wgt_raw_bytes = wgt_raw_bytes;
    p.stg_block_bytes = stg_block_bytes;
    p.x_l1_sharded = x_l1_sharded;
    p.cb_bytes = cb_bytes;
    p.worker_grid = CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{rect_w - 1U, rect_h - 1U}));
    return p;
}

ExpertGateUpItemRange expert_gate_up_item_range(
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
