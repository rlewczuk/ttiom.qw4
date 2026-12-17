// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_site_deferred/plan.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops::detail {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

std::vector<CoreCoord> act_l1_cores_ordered(const DenseStreamDeviceInfo& dev) {
    const auto all_cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
    if (all_cores.size() < kGrSiteDeferredActN / kGrSiteDeferredTile) {
        throw std::invalid_argument("gr_site_deferred: device needs at least 8 Direct16c worker cores");
    }
    const std::vector<CoreCoord> first8(all_cores.begin(), all_cores.begin() + 8);
    const CoreRangeSet crs = cores_to_range_set(first8);
    return corerange_to_cores(crs, std::nullopt, true);
}

std::vector<CoreCoord> post_l1_cores_ordered(const DenseStreamDeviceInfo& dev) {
    if (dev.grid_x == 0 || dev.grid_y < kGrSiteDeferredPostReplicas) {
        throw std::invalid_argument("gr_site_deferred: device compute grid must have grid_y >= 4 for post replication");
    }
    const CoreRangeSet crs(CoreRange({0, 0}, {0, kGrSiteDeferredPostReplicas - 1}));
    return corerange_to_cores(crs, std::nullopt, true);
}

}  // namespace

GrSiteDeferredPlan plan_gr_site_deferred(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const GrSiteDeferredConfig& cfg,
    ttnn::DataType w_dtype) {
    if (k == 0 || k % (kGrSiteDeferredStreams * kGrSiteDeferredTile) != 0) {
        throw std::invalid_argument("gr_site_deferred: K must be a positive multiple of 128 (4 streams * 32)");
    }
    const std::uint32_t expected_n = cfg.emit_inject ? kGrSiteDeferredInjectN : kGrSiteDeferredActN;
    if (n != expected_n) {
        throw std::invalid_argument(
            "gr_site_deferred: N must be 288 when emit_inject=true or 256 when emit_inject=false");
    }
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0f) {
        throw std::invalid_argument("gr_site_deferred: eps must be finite and > 0");
    }
    if (dev.banks == 0) {
        throw std::invalid_argument("gr_site_deferred: device must have at least 1 DRAM bank");
    }

    const WeightFormat wfmt = cfg.weight_format.has_value() ? *cfg.weight_format : weight_format_from_dtype(w_dtype);
    if (wfmt == WeightFormat::Q8Code && w_dtype != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument("gr_site_deferred: Q8Code weights must use BFLOAT8_B storage tiles");
    }

    const std::uint32_t kt = k / kGrSiteDeferredTile;
    const std::uint32_t nt = n / kGrSiteDeferredTile;
    constexpr std::uint32_t cpb = 8;
    const std::uint32_t total_cores = dev.banks * cpb;
    if (total_cores % kGrSiteDeferredStreams != 0) {
        throw std::invalid_argument("gr_site_deferred: total_cores (8 * banks) must be divisible by 4 streams");
    }
    if (kt % total_cores != 0) {
        throw std::invalid_argument("gr_site_deferred: K / 32 must be divisible by total_cores (8 * banks)");
    }
    if (total_cores < kGrSiteDeferredStreams * nt) {
        throw std::invalid_argument(
            "gr_site_deferred: total_cores must be >= 4 * nt for 4-way stream split-K reduction");
    }
    const std::uint32_t kt_per_worker = kt / total_cores;
    if (kt_per_worker % kGrSiteDeferredChunkTiles != 0) {
        throw std::invalid_argument("gr_site_deferred: kt_per_worker must be divisible by 4-tile chunk size");
    }

    GrSiteDeferredPlan p;
    p.k = k;
    p.n = n;
    p.kt = kt;
    p.nt = nt;
    p.stream_width = k / kGrSiteDeferredStreams;
    p.banks = dev.banks;
    p.cores_per_bank = cpb;
    p.total_cores = total_cores;
    p.workers_per_stream = total_cores / kGrSiteDeferredStreams;
    p.kt_per_bank = kt / dev.banks;
    p.kt_per_worker = kt_per_worker;
    p.chunks_per_worker = kt_per_worker / kGrSiteDeferredChunkTiles;
    p.mode = cfg.mode;
    p.emit_inject = cfg.emit_inject;
    p.eps = cfg.eps;
    p.zero_centred = cfg.zero_centred;
    p.weight_format = wfmt;
    p.fidelity = cfg.fidelity;
    p.cores = select_cores(dev, DenseStreamPlacement::Direct16c, cpb);
    // When the device grid is at least 8x8, place each of the 8 banks on its own distinct row
    // in columns [0, 8) (preferring optimal_dram_workers[b].y, falling back to nearest unused row).
    // This preserves 1:1 bank-row affinity, guarantees act_l1_cores_ordered lies inside the grid,
    // collapses worker_crs from ~10 ranges to 1-3 ranges, and enables 8-core row hardware multicast.
    if (dev.banks == 8U && cpb == 8U && dev.grid_x >= 8U && dev.grid_y >= 8U && dev.optimal_dram_workers.size() == 8U) {
        std::vector<bool> row_used(dev.grid_y, false);
        std::array<std::uint32_t, 8> bank_rows{};
        bool compact_ok = true;
        // First pass: assign banks whose optimal_dram_workers row is free (banks 0..3 first so act_l1 matches).
        std::array<bool, 8> bank_done{};
        for (std::uint32_t b = 0; b < 8U; ++b) {
            const std::uint32_t y = static_cast<std::uint32_t>(dev.optimal_dram_workers[b].y);
            if (y < dev.grid_y && !row_used[y]) {
                row_used[y] = true;
                bank_rows[b] = y;
                bank_done[b] = true;
            }
        }
        // Second pass: for any bank sharing a row with an earlier bank, pick the nearest unused row.
        for (std::uint32_t b = 0; b < 8U; ++b) {
            if (bank_done[b]) {
                continue;
            }
            const int target_y = static_cast<int>(dev.optimal_dram_workers[b].y);
            int best_y = -1;
            int best_dist = static_cast<int>(dev.grid_y) + 1;
            for (std::uint32_t y = 0; y < dev.grid_y; ++y) {
                if (row_used[y]) {
                    continue;
                }
                const int d = std::abs(static_cast<int>(y) - target_y);
                if (d < best_dist) {
                    best_dist = d;
                    best_y = static_cast<int>(y);
                }
            }
            if (best_y < 0) {
                compact_ok = false;
                break;
            }
            row_used[static_cast<std::size_t>(best_y)] = true;
            bank_rows[b] = static_cast<std::uint32_t>(best_y);
        }
        // Verify all act_l1_cores_ordered cores lie in x in [0..7] on the chosen 8 rows.
        const auto act_check = act_l1_cores_ordered(dev);
        for (const CoreCoord& ac : act_check) {
            if (ac.x >= 8U || ac.y >= dev.grid_y || !row_used[ac.y]) {
                compact_ok = false;
                break;
            }
        }
        if (compact_ok) {
            p.compact_row_banks = true;
            p.bank_rows = bank_rows;
            p.cores.clear();
            p.cores.reserve(total_cores);
            for (std::uint32_t b = 0; b < 8U; ++b) {
                const CoreCoord c0 = dev.optimal_dram_workers[b];
                if (c0.x < dev.grid_x / 2U) {
                    for (std::uint32_t x = 0; x < 8U; ++x) {
                        p.cores.push_back(CoreCoord{x, bank_rows[b]});
                    }
                } else {
                    const std::uint32_t x_hi = dev.grid_x - 1U;
                    for (std::uint32_t i = 0; i < 8U; ++i) {
                        p.cores.push_back(CoreCoord{x_hi - i, bank_rows[b]});
                    }
                }
            }
        }
    }
    p.post_cores = post_l1_cores_ordered(dev);

    // Worst-case transient CB footprint per core (excluding CB_W ring):
    //   CB_HM (kt_per_worker * 4 KiB)
    //   + CB_RES (4 * 4 KiB)
    //   + [if has_write: CB_Y (4 * 4 KiB) + CB_POST (4 KiB) + CB_POST_RAW (4 KiB) + CB_RPRIME (kt_per_worker * 4 KiB)]
    //   + [if has_combine: CB_SHARED (4 * 4 KiB)]
    //   + CB_WRAW (4 * 2 KiB) + CB_NORM_W (4 * 4 KiB)
    //   + CB_SS_PART (4 KiB) + CB_SS_RECV (workers_per_stream * 4 KiB) + CB_RS_OUT (4 KiB)
    //   + CB_RS_SELF (4 KiB) + CB_RS_ALL (4 * 4 KiB)
    //   + CB_PART (2 * 4 KiB) + CB_RECV (total_cores * 4 KiB)
    //   + CB_OUT (4 KiB) + CB_XN (4 * 4 KiB) + CB_LIVE_SCRATCH (64 B).
    constexpr std::uint64_t fp32_tile = 4096ULL;
    constexpr std::uint64_t bf16_tile = 2048ULL;
    const bool has_write = gr_site_deferred_has_write(cfg.mode);
    const bool has_combine = gr_site_deferred_has_ffn_combine(cfg.mode);

    std::uint64_t fixed_bytes = 0;
    fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;  // CB_HM (Default unpack for matmul)
    fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;  // CB_HM_FP32 (UnpackToDestFp32 for xn)
    fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;  // CB_RES (all 16 tiles, single read burst)
    if (has_write) {
        fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;  // CB_Y
        fixed_bytes += 2ULL * fp32_tile;                            // CB_POST + CB_POST_RAW
        fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;  // CB_RPRIME
    }
    if (has_combine) {
        fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;  // CB_SHARED
    }
    fixed_bytes += std::uint64_t{p.kt_per_worker} * bf16_tile;       // CB_WRAW
    fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;       // CB_NORM_W
    fixed_bytes += fp32_tile;                                        // CB_SS_PART
    fixed_bytes += fp32_tile;                                        // CB_SS_ACC
    fixed_bytes += std::uint64_t{p.workers_per_stream} * fp32_tile;  // CB_SS_RECV
    fixed_bytes += fp32_tile;                                        // CB_RS_OUT
    fixed_bytes += fp32_tile;                                        // CB_RS_SELF
    fixed_bytes += fp32_tile;                                        // CB_RS_ALL (1 stream scale per reducer)
    fixed_bytes += std::uint64_t{p.nt} * fp32_tile;                  // CB_PART (all NT partials, zero BRISC stall)
    fixed_bytes += std::uint64_t{p.workers_per_stream} * fp32_tile;  // CB_RECV (1 stream of partials)
    fixed_bytes += 4ULL * fp32_tile;                                 // CB_STREAM_OUT (1) + CB_STREAM_IN (3)
    fixed_bytes += fp32_tile;                                        // CB_OUT
    fixed_bytes += std::uint64_t{p.kt_per_worker} * fp32_tile;       // CB_XN (transient worst-case)
    fixed_bytes += 64ULL;                                            // CB_LIVE_SCRATCH

    const std::uint64_t w_tile = dense_stream_weight_tile_bytes(wfmt);
    bool found = false;
    for (const std::uint32_t bk : {16U, 8U, 4U, 2U, 1U}) {
        if (bk > p.kt_per_worker || p.kt_per_worker % bk != 0) {
            continue;
        }
        for (const std::uint32_t rd : {9U, 6U, 4U, 3U, 2U}) {
            const std::uint64_t cb_w = std::uint64_t{rd} * bk * w_tile;
            if (fixed_bytes + cb_w <= dev.l1_available_bytes) {
                p.blk_k = bk;
                p.ring_depth = rd;
                p.cb_bytes = fixed_bytes + cb_w;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    if (!found) {
        throw std::invalid_argument("gr_site_deferred: circular buffers exceed available L1");
    }

    p.core_bank.resize(total_cores);
    p.core_k_start.resize(total_cores);
    p.core_bank_k_start.resize(total_cores);
    p.core_stream.resize(total_cores);
    p.core_stream_slot.resize(total_cores);
    for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
        const std::uint32_t b = cid / cpb;
        const std::uint32_t idx = cid % cpb;
        p.core_bank[cid] = b;
        p.core_k_start[cid] = cid * p.kt_per_worker;
        p.core_bank_k_start[cid] = idx * p.kt_per_worker;
        p.core_stream[cid] = cid / p.workers_per_stream;
        p.core_stream_slot[cid] = cid % p.workers_per_stream;
    }

    // Down reducers 0..7 match act_out's WIDTH_SHARDED L1 shard order (ROW_MAJOR on Direct16c cores[0..7])
    // so act_out is zero-copy. Down reducer 8 (when emit_inject=true) is bank 4's primary worker core.
    const auto act_ordered = act_l1_cores_ordered(dev);
    p.down_reducer_cores.reserve(nt);
    for (std::uint32_t i = 0; i < 8; ++i) {
        p.down_reducer_cores.push_back(act_ordered[i]);
    }
    if (cfg.emit_inject) {
        // Place down reducer 8 (post_out) on the first free worker in stream 0 (row 0, earliest launch,
        // same stream so use_rs_self=true without extra sem_rs_all wait).
        CoreCoord inj_core = p.cores[4U * cpb];
        for (std::uint32_t cid = 0; cid < p.workers_per_stream; ++cid) {
            bool taken = false;
            for (const CoreCoord& ac : p.down_reducer_cores) {
                if (p.cores[cid] == ac) {
                    taken = true;
                    break;
                }
            }
            if (!taken) {
                inj_core = p.cores[cid];
                break;
            }
        }
        p.down_reducer_cores.push_back(inj_core);
    }

    p.core_reduce_n.assign(total_cores, -1);
    p.core_reduce_s.assign(total_cores, -1);
    p.stream_down_reducers[0] = p.down_reducer_cores;
    for (std::uint32_t ni = 0; ni < nt; ++ni) {
        const CoreCoord rc = p.down_reducer_cores[ni];
        bool matched = false;
        for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
            if (p.cores[cid] == rc) {
                p.core_reduce_n[cid] = static_cast<std::int32_t>(ni);
                p.core_reduce_s[cid] = 0;
                matched = true;
                break;
            }
        }
        if (!matched) {
            throw std::invalid_argument("gr_site_deferred: down reducer core not found in worker grid");
        }
    }

    // Assign disjoint stream-down reducers for streams s = 1, 2, 3 (preferring cores in stream s).
    for (std::uint32_t s = 1; s < kGrSiteDeferredStreams; ++s) {
        p.stream_down_reducers[s].reserve(nt);
        const std::uint32_t s_begin = s * p.workers_per_stream;
        const std::uint32_t s_end = s_begin + p.workers_per_stream;
        for (std::uint32_t cid = s_begin; cid < s_end && p.stream_down_reducers[s].size() < nt; ++cid) {
            if (p.core_reduce_n[cid] < 0) {
                const auto ni = static_cast<std::int32_t>(p.stream_down_reducers[s].size());
                p.core_reduce_n[cid] = ni;
                p.core_reduce_s[cid] = static_cast<std::int32_t>(s);
                p.stream_down_reducers[s].push_back(p.cores[cid]);
            }
        }
        for (std::uint32_t cid = 0; cid < total_cores && p.stream_down_reducers[s].size() < nt; ++cid) {
            if (p.core_reduce_n[cid] < 0) {
                const auto ni = static_cast<std::int32_t>(p.stream_down_reducers[s].size());
                p.core_reduce_n[cid] = ni;
                p.core_reduce_s[cid] = static_cast<std::int32_t>(s);
                p.stream_down_reducers[s].push_back(p.cores[cid]);
            }
        }
        if (p.stream_down_reducers[s].size() != nt) {
            throw std::invalid_argument("gr_site_deferred: insufficient worker cores for 4-way stream reducers");
        }
    }

    // Place each stream's r_s reducer on a worker core in that stream that is NOT a down reducer,
    // avoiding serializing r_s reduction + broadcast ahead of down-reduction on the same core.
    for (std::uint32_t s = 0; s < kGrSiteDeferredStreams; ++s) {
        const std::uint32_t s_begin = s * p.workers_per_stream;
        const std::uint32_t s_end = s_begin + p.workers_per_stream;
        std::uint32_t chosen = s_begin;
        for (std::uint32_t cid = s_begin; cid < s_end; ++cid) {
            if (p.core_reduce_n[cid] < 0) {
                chosen = cid;
                break;
            }
        }
        p.stream_reducer_slots[s] = chosen - s_begin;
        p.stream_reducer_cores[s] = p.cores[chosen];
    }

    return p;
}

}  // namespace ttiom::ops::detail
