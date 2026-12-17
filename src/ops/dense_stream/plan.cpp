// SPDX-License-Identifier: Apache-2.0

#include "ops/dense_stream/plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/mesh_device.hpp>

namespace ttiom::ops {

namespace detail {

std::uint32_t dense_stream_tile_bytes(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return 2048;
        case ttnn::DataType::FLOAT32: return 4096;
        case ttnn::DataType::BFLOAT8_B: return 1088;
        case ttnn::DataType::BFLOAT4_B: return 576;
        default: throw std::invalid_argument("dense_stream: unsupported DataType");
    }
}

std::uint32_t dense_stream_weight_tile_bytes(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Bf16: return 2048;
        case WeightFormat::Bfp8B:
        case WeightFormat::Q8Code: return 1088;
        case WeightFormat::Bfp4B: return 576;
    }
    throw std::invalid_argument("dense_stream: unknown WeightFormat");
}

WeightFormat weight_format_from_dtype(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return WeightFormat::Bf16;
        case ttnn::DataType::BFLOAT8_B: return WeightFormat::Bfp8B;
        case ttnn::DataType::BFLOAT4_B: return WeightFormat::Bfp4B;
        default: throw std::invalid_argument("dense_stream: weight dtype must be bf16, bfp8_b, or bfp4_b");
    }
}

std::pair<std::uint32_t, std::uint32_t> bank_n_range(std::uint32_t nt, std::uint32_t banks, std::uint32_t b) {
    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t count = base + (b < rem ? 1U : 0U);
    const std::uint32_t offset = b * base + std::min(b, rem);
    return {count, offset};
}

tt::tt_metal::CoreRangeSet cores_to_range_set(const std::vector<tt::tt_metal::CoreCoord>& cores) {
    std::vector<tt::tt_metal::CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const tt::tt_metal::CoreCoord& c : cores) {
        ranges.emplace_back(c, c);
    }
    return tt::tt_metal::CoreRangeSet(ranges);
}

}  // namespace detail

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;

}  // namespace

DenseStreamDeviceInfo dense_stream_device_info(ttnn::MeshDevice& dev) {
    DenseStreamDeviceInfo info;
    const CoreCoord dg = dev.dram_grid_size();
    const CoreCoord g = dev.compute_with_storage_grid_size();
    info.banks = static_cast<std::uint32_t>(dg.x * dg.y);
    info.grid_x = static_cast<std::uint32_t>(g.x);
    info.grid_y = static_cast<std::uint32_t>(g.y);
    const std::uint64_t l1_total = dev.l1_size_per_core();
    const std::uint64_t l1_base = dev.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    info.l1_available_bytes = l1_total > l1_base ? (l1_total - l1_base) : 0;
    const auto workers = dev.get_optimal_dram_bank_to_logical_worker_assignment(
        tt::tt_metal::NOC::NOC_0, tt::tt_metal::distributed::MeshCoordinate(0, 0));
    info.optimal_dram_workers.reserve(info.banks);
    for (std::uint32_t bank = 0; bank < info.banks; ++bank) {
        info.optimal_dram_workers.push_back(workers.at(bank));
    }
    return info;
}

std::vector<CoreCoord> select_cores(
    const DenseStreamDeviceInfo& dev, DenseStreamPlacement placement, std::uint32_t cores_per_bank) {
    if (dev.banks == 0 || dev.grid_x == 0 || dev.grid_y == 0) {
        throw std::invalid_argument("dense_stream: invalid device geometry");
    }
    if (cores_per_bank == 0) {
        throw std::invalid_argument("dense_stream: cores_per_bank must be >= 1");
    }
    if (dev.optimal_dram_workers.size() != dev.banks) {
        throw std::invalid_argument("dense_stream: optimal_dram_workers size must equal banks");
    }
    const std::uint64_t total_needed = std::uint64_t{dev.banks} * cores_per_bank;
    if (total_needed > std::uint64_t{dev.grid_x} * dev.grid_y) {
        throw std::invalid_argument("dense_stream: requested cores exceed compute grid");
    }

    std::set<std::pair<std::size_t, std::size_t>> used;
    std::vector<std::uint32_t> row_count(dev.grid_y, 0);
    std::vector<std::vector<CoreCoord>> groups(dev.banks);

    for (std::uint32_t b = 0; b < dev.banks; ++b) {
        const CoreCoord c0 = dev.optimal_dram_workers[b];
        if (c0.x >= dev.grid_x || c0.y >= dev.grid_y) {
            throw std::invalid_argument("dense_stream: optimal_dram_workers coordinate out of grid bounds");
        }
        if (!used.emplace(c0.x, c0.y).second) {
            throw std::invalid_argument("dense_stream: duplicate optimal_dram_workers coordinate");
        }
        groups[b].push_back(c0);
        row_count[c0.y]++;
    }

    if (placement == DenseStreamPlacement::Direct16c) {
        for (std::uint32_t b = 0; b < dev.banks; ++b) {
            const CoreCoord c0 = dev.optimal_dram_workers[b];
            for (std::uint32_t step = 1; step < dev.grid_x && groups[b].size() < cores_per_bank; ++step) {
                for (const int dir : {1, -1}) {
                    const int nx = static_cast<int>(c0.x) + dir * static_cast<int>(step);
                    if (nx >= 0 && nx < static_cast<int>(dev.grid_x)) {
                        const auto ux = static_cast<std::size_t>(nx);
                        if (used.emplace(ux, c0.y).second) {
                            groups[b].push_back(CoreCoord{ux, c0.y});
                            row_count[c0.y]++;
                            if (groups[b].size() >= cores_per_bank) {
                                break;
                            }
                        }
                    }
                }
            }
            // Fallback if row is full: pick nearest unused core.
            while (groups[b].size() < cores_per_bank) {
                CoreCoord best{0, 0};
                std::uint32_t best_dist = std::numeric_limits<std::uint32_t>::max();
                bool found = false;
                for (std::uint32_t y = 0; y < dev.grid_y; ++y) {
                    for (std::uint32_t x = 0; x < dev.grid_x; ++x) {
                        if (used.count({x, y}) != 0) {
                            continue;
                        }
                        const std::uint32_t dist = static_cast<std::uint32_t>(
                            std::abs(static_cast<int>(x) - static_cast<int>(c0.x)) +
                            std::abs(static_cast<int>(y) - static_cast<int>(c0.y)));
                        if (dist < best_dist) {
                            best_dist = dist;
                            best = CoreCoord{x, y};
                            found = true;
                        }
                    }
                }
                if (!found) {
                    throw std::invalid_argument("dense_stream: unable to place Direct16c cores");
                }
                used.emplace(best.x, best.y);
                groups[b].push_back(best);
                row_count[best.y]++;
            }
        }
    } else {
        // Spread10: cover all grid_y rows first, then prefer West/East edges (x=0, x=grid_x-1, ...),
        // breaking ties by Manhattan distance to the bank's optimal worker.
        for (std::uint32_t r = 1; r < cores_per_bank; ++r) {
            for (std::uint32_t b = 0; b < dev.banks; ++b) {
                const CoreCoord c0 = dev.optimal_dram_workers[b];
                CoreCoord best{0, 0};
                std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t> best_key{
                    std::numeric_limits<std::uint32_t>::max(),
                    std::numeric_limits<std::uint32_t>::max(),
                    std::numeric_limits<std::uint32_t>::max(),
                    std::numeric_limits<std::uint32_t>::max()};
                bool found = false;
                for (std::uint32_t y = 0; y < dev.grid_y; ++y) {
                    for (std::uint32_t x = 0; x < dev.grid_x; ++x) {
                        if (used.count({x, y}) != 0) {
                            continue;
                        }
                        const std::uint32_t uncovered = row_count[y] == 0 ? 0U : 1U;
                        const std::uint32_t edge_dist = std::min(x, dev.grid_x - 1 - x);
                        const std::uint32_t mdist = static_cast<std::uint32_t>(
                            std::abs(static_cast<int>(x) - static_cast<int>(c0.x)) +
                            std::abs(static_cast<int>(y) - static_cast<int>(c0.y)));
                        const auto key = std::make_tuple(uncovered, edge_dist, row_count[y], mdist);
                        if (key < best_key) {
                            best_key = key;
                            best = CoreCoord{x, y};
                            found = true;
                        }
                    }
                }
                if (!found) {
                    throw std::invalid_argument("dense_stream: unable to place Spread10 cores");
                }
                used.emplace(best.x, best.y);
                groups[b].push_back(best);
                row_count[best.y]++;
            }
        }
    }

    std::vector<CoreCoord> flat;
    flat.reserve(static_cast<std::size_t>(total_needed));
    for (std::uint32_t b = 0; b < dev.banks; ++b) {
        for (const CoreCoord& c : groups[b]) {
            flat.push_back(c);
        }
    }
    return flat;
}

DenseStreamPlan plan_dense_stream(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const DenseStreamConfig& cfg,
    ttnn::DataType x_dtype,
    ttnn::DataType w_dtype,
    ttnn::DataType out_dtype) {
    if (k == 0 || k % detail::kDenseStreamTile != 0) {
        throw std::invalid_argument("dense_stream: K must be a positive multiple of 32");
    }
    if (n == 0 || n % detail::kDenseStreamTile != 0) {
        throw std::invalid_argument("dense_stream: N must be a positive multiple of 32");
    }
    if (cfg.m_live == 0 || cfg.m_live > detail::kDenseStreamTile) {
        throw std::invalid_argument("dense_stream: m_live must be in [1, 32]");
    }
    if (x_dtype != ttnn::DataType::BFLOAT16 && x_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("dense_stream: x dtype must be bf16 or fp32");
    }
    if (out_dtype != ttnn::DataType::BFLOAT16 && out_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("dense_stream: out dtype must be bf16 or fp32");
    }

    const WeightFormat wfmt =
        cfg.weight_format.has_value() ? *cfg.weight_format : detail::weight_format_from_dtype(w_dtype);
    if (wfmt == WeightFormat::Q8Code && w_dtype != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument("dense_stream: Q8Code weights must use BFLOAT8_B storage tiles");
    }

    const std::uint32_t cpb =
        cfg.cores_per_bank > 0 ? cfg.cores_per_bank : (cfg.placement == DenseStreamPlacement::Direct16c ? 2U : 3U);

    DenseStreamPlan p;
    p.k = k;
    p.n = n;
    p.kt = k / detail::kDenseStreamTile;
    p.nt = n / detail::kDenseStreamTile;
    p.banks = dev.banks;
    p.cores_per_bank = cpb;
    p.total_cores = dev.banks * cpb;
    p.m_live = cfg.m_live;
    p.layout = cfg.layout;
    p.placement = cfg.placement;
    p.weight_format = wfmt;
    p.x_dtype = x_dtype;
    p.out_dtype = out_dtype;
    p.fidelity = cfg.fidelity;
    p.cores = select_cores(dev, cfg.placement, cpb);

    const std::uint64_t x_tile = detail::dense_stream_tile_bytes(x_dtype);
    const std::uint64_t w_tile = detail::dense_stream_weight_tile_bytes(wfmt);
    const std::uint64_t out_tile = detail::dense_stream_tile_bytes(out_dtype);
    const std::uint64_t cb_in0 = std::uint64_t{p.kt} * x_tile;
    const std::uint64_t cb_out = 4ULL * out_tile;

    p.core_bank.resize(p.total_cores);
    p.core_n_start.resize(p.total_cores);
    p.core_n_end.resize(p.total_cores);
    p.core_out_tile_base.resize(p.total_cores);

    if (cfg.layout == DenseStreamLayout::BankLocalNMajor) {
        p.nt_per_bank = (p.nt + p.banks - 1) / p.banks;
        p.n_padded = p.nt_per_bank * p.banks * detail::kDenseStreamTile;

        std::vector<std::uint32_t> blk_candidates;
        if (cfg.blk_k > 0) {
            if (p.kt % cfg.blk_k != 0) {
                throw std::invalid_argument("dense_stream: blk_k must divide kt");
            }
            blk_candidates.push_back(cfg.blk_k);
        } else {
            for (const std::uint32_t cand : {32U, 16U, 8U, 4U, 2U, 1U}) {
                if (p.kt % cand == 0) {
                    blk_candidates.push_back(cand);
                }
            }
        }
        std::vector<std::uint32_t> ring_candidates;
        if (cfg.ring_depth > 0) {
            if (cfg.ring_depth < 2 || cfg.ring_depth > 8) {
                throw std::invalid_argument("dense_stream: ring_depth must be in [2, 8]");
            }
            ring_candidates.push_back(cfg.ring_depth);
        } else {
            ring_candidates = {4U, 3U};
        }

        bool found = false;
        for (const std::uint32_t bk : blk_candidates) {
            for (const std::uint32_t rd : ring_candidates) {
                const std::uint64_t cb_w = std::uint64_t{rd} * bk * w_tile;
                const std::uint64_t total = cb_in0 + cb_w + cb_out;
                if (total <= dev.l1_available_bytes) {
                    p.blk_k = bk;
                    p.ring_depth = rd;
                    p.cb_bytes = total;
                    found = true;
                    break;
                }
            }
            if (found) {
                break;
            }
        }
        if (!found) {
            throw std::invalid_argument("dense_stream: circular buffers exceed available L1 on BankLocalNMajor");
        }
        p.chunks_per_n = p.kt / p.blk_k;
        p.use_trid_ring = cfg.use_trid_ring && (p.chunks_per_n >= p.ring_depth);

        for (std::uint32_t b = 0; b < p.banks; ++b) {
            const auto [valid_n, out_base] = detail::bank_n_range(p.nt, p.banks, b);
            const std::uint32_t q = valid_n / p.cores_per_bank;
            const std::uint32_t r = valid_n % p.cores_per_bank;
            for (std::uint32_t idx = 0; idx < p.cores_per_bank; ++idx) {
                const std::uint32_t cid = b * p.cores_per_bank + idx;
                const std::uint32_t ns = idx * q + std::min(idx, r);
                const std::uint32_t ne = ns + q + (idx < r ? 1U : 0U);
                p.core_bank[cid] = b;
                p.core_n_start[cid] = ns;
                p.core_n_end[cid] = ne;
                p.core_out_tile_base[cid] = out_base;
            }
        }
    } else {
        // RotatingBank
        if (cfg.group_k_tiles == 0) {
            throw std::invalid_argument("dense_stream: group_k_tiles must be >= 1");
        }
        if (std::uint64_t{p.kt} % (std::uint64_t{p.banks} * cfg.group_k_tiles) != 0) {
            throw std::invalid_argument("dense_stream: RotatingBank requires kt % (banks * group_k_tiles) == 0");
        }
        p.group_k_tiles = cfg.group_k_tiles;
        p.nt_per_bank = p.nt;
        p.n_padded = p.n;
        p.cols_per_worker = (p.nt + p.total_cores - 1) / p.total_cores;

        const std::uint32_t rd = cfg.ring_depth > 0 ? cfg.ring_depth : 4U;
        if (rd < 2 || rd > 8) {
            throw std::invalid_argument("dense_stream: ring_depth must be in [2, 8]");
        }
        const std::uint32_t bk = cfg.blk_k > 0 ? cfg.blk_k : std::min<std::uint32_t>(p.cols_per_worker, 16U);
        const std::uint64_t cb_part = p.cols_per_worker > 4 ? (std::uint64_t{p.cols_per_worker} * 4096ULL) : 0ULL;
        const std::uint64_t cb_w = std::uint64_t{rd} * bk * w_tile;
        const std::uint64_t total = cb_in0 + cb_w + cb_part + cb_out;
        if (total > dev.l1_available_bytes) {
            throw std::invalid_argument("dense_stream: circular buffers exceed available L1 on RotatingBank");
        }
        p.blk_k = bk;
        p.ring_depth = rd;
        p.chunks_per_n = p.kt / p.group_k_tiles;
        p.cb_bytes = total;
        p.use_trid_ring = cfg.use_trid_ring && (p.chunks_per_n >= p.ring_depth);

        for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
            const std::uint32_t ns = std::min(cid * p.cols_per_worker, p.nt);
            const std::uint32_t ne = std::min((cid + 1) * p.cols_per_worker, p.nt);
            p.core_bank[cid] = cid % p.banks;
            p.core_n_start[cid] = ns;
            p.core_n_end[cid] = ne;
            p.core_out_tile_base[cid] = 0;
        }
    }

    return p;
}

MemoryConfig weight_memory_config(const DenseStreamPlan& plan, ttnn::MeshDevice& dev) {
    if (plan.layout == DenseStreamLayout::RotatingBank) {
        return MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    }
    const CoreCoord dg = dev.dram_grid_size();
    const CoreRangeSet dram_grid(CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid, {plan.nt_per_bank * detail::kDenseStreamTile, plan.k}, ShardOrientation::ROW_MAJOR));
}

MemoryConfig input_l1_memory_config(const DenseStreamPlan& plan) {
    return MemoryConfig(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(
            detail::cores_to_range_set(plan.cores), {detail::kDenseStreamTile, plan.k}, ShardOrientation::ROW_MAJOR));
}

MemoryConfig output_l1_memory_config(const DenseStreamPlan& plan) {
    if (plan.nt % plan.total_cores != 0) {
        throw std::invalid_argument("dense_stream: output_l1_memory_config requires nt to be divisible by total_cores");
    }
    const std::uint32_t n_per_core = (plan.nt / plan.total_cores) * detail::kDenseStreamTile;
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            detail::cores_to_range_set(plan.cores),
            {detail::kDenseStreamTile, n_per_core},
            ShardOrientation::ROW_MAJOR));
}

}  // namespace ttiom::ops
