// SPDX-License-Identifier: Apache-2.0

#include "ops/expert_down/plan.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;

// Fallback spread-row core picker when optimal_dram_workers is absent or nt < banks.
// Spreads workers across all grid_y rows first, preferring West/East edges (x = 0, grid_x - 1, ...).
std::vector<CoreCoord> select_fallback_spread_cores(std::uint32_t count, std::uint32_t grid_x, std::uint32_t grid_y) {
    std::vector<CoreCoord> cores;
    cores.reserve(count);
    for (std::uint32_t lo = 0U, hi = grid_x; lo < hi && cores.size() < count;) {
        const std::uint32_t x_left = lo++;
        for (std::uint32_t y = 0U; y < grid_y && cores.size() < count; ++y) {
            cores.emplace_back(x_left, y);
        }
        if (lo < hi && cores.size() < count) {
            const std::uint32_t x_right = --hi;
            for (std::uint32_t y = 0U; y < grid_y && cores.size() < count; ++y) {
                cores.emplace_back(x_right, y);
            }
        }
    }
    return cores;
}

}  // namespace

ExpertDownPlan plan_expert_down(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const ExpertDownConfig& cfg,
    bool out_l1_sharded) {
    if (!is_supported_expert_down_g(g)) {
        throw std::invalid_argument("expert_down: G must be one of {8, 16, 32, 64, 128}");
    }
    if (k < 64U || (k % 64U) != 0U) {
        throw std::invalid_argument("expert_down: I (K) must be a positive multiple of 64");
    }
    if (n < detail::kExpertDownTile || (n % detail::kExpertDownTile) != 0U) {
        throw std::invalid_argument("expert_down: H (N) must be a positive multiple of 32");
    }
    if (cfg.m_live < 1U || cfg.m_live > detail::kExpertDownTile) {
        throw std::invalid_argument("expert_down: m_live must be in [1, 32]");
    }
    if (dev.banks == 0U || dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("expert_down: invalid device geometry");
    }

    const std::uint32_t kt = k / detail::kExpertDownTile;
    const std::uint32_t nt = n / detail::kExpertDownTile;
    const std::uint64_t slot_pages64 = std::uint64_t{nt} * (kt / 2U);
    if (slot_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("expert_down: slot page count overflows uint32_t");
    }

    const std::uint32_t kb = std::min(kt, detail::kExpertDownMaxKb);
    const std::uint32_t nso = (kt + detail::kExpertDownMaxKb - 1U) / detail::kExpertDownMaxKb;

    // Choose ring depths that fit available L1 (preferring 4-deep w/s ring and double-buffered a/h_stg).
    // Double-buffered cb_h_stg (ring_h_slots == 2) is required so root core 0 can overlap step+1 DRAM reads
    // with current-step fanout and CB_A assembly without racing on slot 0.
    constexpr std::uint32_t kRingHSlots = 2U;
    const std::uint32_t idx_bytes = detail::align_up_64(g * 2U);
    std::uint32_t chosen_ring_w = 0U;
    std::uint32_t chosen_ring_a = 0U;
    std::uint64_t chosen_cb_bytes = 0U;
    for (const std::uint32_t rw : {4U, 2U, 1U}) {
        for (const std::uint32_t ra : {2U, 1U}) {
            const auto layout = detail::expert_down_cb_layout(kb, g, idx_bytes, rw, ra, kRingHSlots);
            if (layout.total() <= dev.l1_available_bytes) {
                chosen_ring_w = rw;
                chosen_ring_a = ra;
                chosen_cb_bytes = layout.total();
                break;
            }
        }
        if (chosen_ring_w != 0U) {
            break;
        }
    }
    if (chosen_ring_w == 0U) {
        throw std::invalid_argument("expert_down: circular buffers exceed available L1");
    }

    const std::uint64_t grid_cores64 = std::uint64_t{dev.grid_x} * dev.grid_y;
    const std::uint32_t max_grid_cores = static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_cores64, nt));
    std::vector<CoreCoord> cores;
    std::uint32_t cores_per_bank = 0U;
    bool used_spread10 = false;
    if (dev.optimal_dram_workers.size() == dev.banks && nt >= dev.banks && max_grid_cores >= dev.banks) {
        cores_per_bank = max_grid_cores / dev.banks;
        cores = select_cores(dev, DenseStreamPlacement::Spread10, cores_per_bank);
        used_spread10 = true;
    } else {
        cores = select_fallback_spread_cores(max_grid_cores, dev.grid_x, dev.grid_y);
    }

    const std::uint32_t total_cores = static_cast<std::uint32_t>(cores.size());
    const std::uint32_t base_cols = nt / total_cores;
    const std::uint32_t rem_cols = nt % total_cores;

    ExpertDownPlan p;
    p.g = g;
    p.k = k;
    p.n = n;
    p.kt = kt;
    p.nt = nt;
    p.slot_pages = static_cast<std::uint32_t>(slot_pages64);
    p.kb = kb;
    p.nso = nso;
    p.ring_w_slots = chosen_ring_w;
    p.ring_a_slots = chosen_ring_a;
    p.ring_h_slots = kRingHSlots;
    p.banks = dev.banks;
    p.cores_per_bank = cores_per_bank;
    p.total_cores = total_cores;
    p.max_cols_per_core = base_cols + (rem_cols > 0U ? 1U : 0U);
    p.m_live = cfg.m_live;
    p.out_l1_sharded = out_l1_sharded;
    p.used_spread10 = used_spread10;
    p.cb_bytes = chosen_cb_bytes;
    p.worker_grid = detail::cores_to_range_set(cores).merge_ranges();
    p.cores = std::move(cores);

    p.core_col_start.reserve(total_cores);
    p.core_col_count.reserve(total_cores);
    p.core_bank_phase.reserve(total_cores);
    for (std::uint32_t cid = 0U; cid < total_cores; ++cid) {
        p.core_col_start.push_back((cid * base_cols) + std::min(cid, rem_cols));
        p.core_col_count.push_back(base_cols + (cid < rem_cols ? 1U : 0U));
        if (used_spread10 && cores_per_bank > 0U) {
            p.core_bank_phase.push_back((cid / cores_per_bank) + (cid % cores_per_bank));
        } else {
            p.core_bank_phase.push_back(static_cast<std::uint32_t>(p.cores[cid].x + p.cores[cid].y));
        }
    }
    return p;
}

}  // namespace ttiom::ops
