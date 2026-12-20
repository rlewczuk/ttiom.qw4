// SPDX-License-Identifier: Apache-2.0

#include "ops/bfp4_expert_down/plan.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <tt-metalium/core_coord.hpp>

namespace ttiom::ops {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

struct RectChoice {
    std::uint32_t w = 1;
    std::uint32_t h = 1;
};

RectChoice select_worker_rect(std::uint32_t nt, std::uint32_t grid_x, std::uint32_t grid_y) {
    auto key = [&](std::uint32_t w, std::uint32_t h) {
        const std::uint32_t area = w * h;
        const std::uint32_t max_cols = (nt + area - 1U) / area;
        const std::uint32_t non_divisor = (nt % area == 0U) ? 0U : 1U;
        const std::uint32_t diff = (w >= h) ? (w - h) : (h - w);
        const std::uint32_t tall = (w >= h) ? 0U : 1U;
        // Smaller tuple is better: minimize max_cols, prefer exact divisor, maximize area, minimize |w-h|, prefer w>=h.
        return std::make_tuple(max_cols, non_divisor, std::numeric_limits<std::uint32_t>::max() - area, diff, tall);
    };

    RectChoice best{1U, 1U};
    auto best_key = key(1U, 1U);
    const std::uint32_t max_h = std::min(grid_y, nt);
    for (std::uint32_t h = 1U; h <= max_h; ++h) {
        const std::uint32_t max_w = std::min(grid_x, nt / h);
        for (std::uint32_t w = 1U; w <= max_w; ++w) {
            const auto k = key(w, h);
            if (k < best_key) {
                best_key = k;
                best = RectChoice{w, h};
            }
        }
    }
    return best;
}

}  // namespace

Bfp4ExpertDownPlan plan_bfp4_expert_down(
    std::uint32_t g,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const Bfp4ExpertDownConfig& cfg,
    bool out_l1_sharded) {
    if (!is_supported_bfp4_expert_down_g(g)) {
        throw std::invalid_argument("bfp4_expert_down: G must be one of {8, 16, 32, 64, 128}");
    }
    if (k < detail::kBfp4ExpertDownTile || (k % detail::kBfp4ExpertDownTile) != 0U) {
        throw std::invalid_argument("bfp4_expert_down: K must be a positive multiple of 32");
    }
    if (n < detail::kBfp4ExpertDownTile || (n % detail::kBfp4ExpertDownTile) != 0U) {
        throw std::invalid_argument("bfp4_expert_down: N must be a positive multiple of 32");
    }
    if (cfg.m_live < 1U || cfg.m_live > detail::kBfp4ExpertDownTile) {
        throw std::invalid_argument("bfp4_expert_down: m_live must be in [1, 32]");
    }
    if (dev.banks == 0U || dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("bfp4_expert_down: invalid device geometry");
    }

    const std::uint32_t kt = k / detail::kBfp4ExpertDownTile;
    const std::uint32_t nt = n / detail::kBfp4ExpertDownTile;
    if (std::uint64_t{kt} * nt > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("bfp4_expert_down: slot page count overflows uint32_t");
    }

    // Select largest divisor kb <= kBfp4ExpertDownMaxKb that fits L1 with preferred ring depths.
    std::uint32_t chosen_kb = 0U;
    std::uint32_t chosen_ring_w = 0U;
    std::uint32_t chosen_ring_h = 0U;
    std::uint64_t chosen_cb_bytes = 0U;
    const std::uint32_t max_kb = std::min(kt, detail::kBfp4ExpertDownMaxKb);
    const std::uint32_t idx_bytes = detail::align_up_64(g * 2U);

    for (const std::uint32_t ring_w : {detail::kBfp4ExpertDownRingW, 2U}) {
        for (const std::uint32_t ring_h : {detail::kBfp4ExpertDownRingH, 4U, 2U}) {
            for (std::uint32_t kb = max_kb; kb >= 1U; --kb) {
                if ((kt % kb) != 0U) {
                    continue;
                }
                const auto layout = detail::bfp4_expert_down_cb_layout(kb, g, idx_bytes, ring_w, ring_h);
                if (layout.total() <= dev.l1_available_bytes) {
                    chosen_kb = kb;
                    chosen_ring_w = ring_w;
                    chosen_ring_h = ring_h;
                    chosen_cb_bytes = layout.total();
                    break;
                }
            }
            if (chosen_kb != 0U) {
                break;
            }
        }
        if (chosen_kb != 0U) {
            break;
        }
    }
    if (chosen_kb == 0U) {
        throw std::invalid_argument("bfp4_expert_down: circular buffers exceed available L1");
    }

    const RectChoice rect = select_worker_rect(nt, dev.grid_x, dev.grid_y);
    const std::uint32_t total_cores = rect.w * rect.h;
    const std::uint32_t base_cols = nt / total_cores;
    const std::uint32_t rem_cols = nt % total_cores;

    Bfp4ExpertDownPlan p;
    p.g = g;
    p.k = k;
    p.n = n;
    p.kt = kt;
    p.nt = nt;
    p.slot_pages = kt * nt;
    p.kb = chosen_kb;
    p.nb = kt / chosen_kb;
    p.ring_w_slots = chosen_ring_w;
    p.ring_h_slots = chosen_ring_h;
    p.banks = dev.banks;
    p.rect_w = rect.w;
    p.rect_h = rect.h;
    p.total_cores = total_cores;
    p.max_cols_per_core = base_cols + (rem_cols > 0U ? 1U : 0U);
    p.m_live = cfg.m_live;
    p.fidelity = cfg.fidelity;
    p.out_l1_sharded = out_l1_sharded;
    p.cb_bytes = chosen_cb_bytes;
    p.worker_grid = CoreRangeSet(CoreRange({0, 0}, {rect.w - 1U, rect.h - 1U}));

    p.cores.reserve(total_cores);
    p.core_col_start.reserve(total_cores);
    p.core_col_count.reserve(total_cores);
    for (std::uint32_t cid = 0U; cid < total_cores; ++cid) {
        p.cores.push_back(CoreCoord{cid % rect.w, cid / rect.w});
        p.core_col_start.push_back((cid * base_cols) + std::min(cid, rem_cols));
        p.core_col_count.push_back(base_cols + (cid < rem_cols ? 1U : 0U));
    }
    return p;
}

}  // namespace ttiom::ops
