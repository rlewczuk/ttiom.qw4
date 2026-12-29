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

void validate_weight_shape(const DenseStreamPlan& plan, std::uint32_t w_rows, std::uint32_t w_cols) {
    if (plan.layout == DenseStreamLayout::BankLocalNMajor) {
        if (w_rows != plan.nt_per_bank * kDenseStreamTile || w_cols != plan.banks * plan.k) {
            throw std::invalid_argument(
                "dense_stream: BankLocalNMajor w shape must be [..., nt_per_bank * 32, banks * K]");
        }
    } else if (w_rows != plan.k || w_cols != plan.n) {
        throw std::invalid_argument("dense_stream: RotatingBank w shape must be [..., K, N]");
    }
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

void validate_weight_format_dtype(WeightFormat wfmt, ttnn::DataType w_dtype) {
    switch (wfmt) {
        case WeightFormat::Bf16:
            if (w_dtype != ttnn::DataType::BFLOAT16) {
                throw std::invalid_argument("dense_stream: WeightFormat::Bf16 requires BFLOAT16 weight storage");
            }
            break;
        case WeightFormat::Bfp8B:
            if (w_dtype != ttnn::DataType::BFLOAT8_B) {
                throw std::invalid_argument("dense_stream: WeightFormat::Bfp8B requires BFLOAT8_B weight storage");
            }
            break;
        case WeightFormat::Bfp4B:
            if (w_dtype != ttnn::DataType::BFLOAT4_B) {
                throw std::invalid_argument("dense_stream: WeightFormat::Bfp4B requires BFLOAT4_B weight storage");
            }
            break;
        case WeightFormat::Q8Code:
            if (w_dtype != ttnn::DataType::BFLOAT8_B) {
                throw std::invalid_argument("dense_stream: Q8Code weights must use BFLOAT8_B storage tiles");
            }
            break;
    }
}

void validate_noc_pair(std::uint32_t reader_noc, std::uint32_t writer_noc) {
    if (reader_noc > 1U || writer_noc > 1U) {
        throw std::invalid_argument("dense_stream: reader_noc and writer_noc must be in {0, 1}");
    }
    if (reader_noc == writer_noc) {
        throw std::invalid_argument("dense_stream: reader_noc and writer_noc must be distinct");
    }
}

}  // namespace

namespace detail {

void validate_dense_stream_config(
    const DenseStreamConfig& cfg, DenseStreamRowMode row_mode, std::optional<WeightFormat> wfmt) {
    if (cfg.placement != DenseStreamPlacement::Direct16c && cfg.placement != DenseStreamPlacement::Spread10) {
        throw std::invalid_argument("dense_stream: placement must be Direct16c or Spread10");
    }
    if (cfg.layout != DenseStreamLayout::BankLocalNMajor && cfg.layout != DenseStreamLayout::RotatingBank) {
        throw std::invalid_argument("dense_stream: layout must be BankLocalNMajor or RotatingBank");
    }
    if (cfg.split_k == 0U) {
        throw std::invalid_argument("dense_stream: split_k must be >= 1");
    }
    if (cfg.ring_depth != 0U && (cfg.ring_depth < 2U || cfg.ring_depth > 8U)) {
        throw std::invalid_argument("dense_stream: ring_depth must be in [2, 8]");
    }
    validate_noc_pair(cfg.reader_noc, cfg.writer_noc);
    if (cfg.schedule != DenseStreamSchedule::Default) {
        if ((cfg.schedule != DenseStreamSchedule::Ascending && cfg.schedule != DenseStreamSchedule::TwoReaders) ||
            cfg.accum_k_block == 0 || wfmt != WeightFormat::Bf16 || cfg.fidelity != tt::tt_metal::MathFidelity::HiFi4) {
            throw std::invalid_argument("dense_stream: matched schedules require BF16 HiFi4 and a K block");
        }
    }
    if (row_mode == DenseStreamRowMode::Chunk) {
        if (cfg.layout != DenseStreamLayout::BankLocalNMajor) {
            throw std::invalid_argument("dense_stream: Chunk rows require BankLocalNMajor packed weights");
        }
        if (cfg.split_k != 1U) {
            throw std::invalid_argument("dense_stream: Chunk rows require split_k == 1");
        }
        if (cfg.accum_k_block != 0U) {
            throw std::invalid_argument("dense_stream: Chunk rows do not support accum_k_block");
        }
        if (wfmt.has_value() && *wfmt != WeightFormat::Bf16 && *wfmt != WeightFormat::Bfp8B) {
            throw std::invalid_argument("dense_stream: Chunk rows support only BF16 and BFP8_b packed weights");
        }
        return;
    }
    if (cfg.layout == DenseStreamLayout::RotatingBank) {
        if (cfg.split_k != 1U) {
            throw std::invalid_argument("dense_stream: split_k > 1 requires BankLocalNMajor");
        }
        if (cfg.accum_k_block != 0U) {
            throw std::invalid_argument("dense_stream: accum_k_block is not supported on RotatingBank");
        }
        if (cfg.group_k_tiles == 0U) {
            throw std::invalid_argument("dense_stream: group_k_tiles must be >= 1");
        }
        return;
    }
    if (cfg.accum_k_block > 0U && cfg.split_k > 1U) {
        throw std::invalid_argument("dense_stream: accum_k_block is not supported with split_k > 1");
    }
    if (cfg.split_k > 1U && (cfg.blk_k != 0U || cfg.ring_depth != 0U || cfg.use_trid_ring)) {
        throw std::invalid_argument("dense_stream: split_k > 1 does not support blk_k, ring_depth or use_trid_ring");
    }
}

}  // namespace detail

DenseStreamRowMode dense_stream_row_mode(std::uint32_t rows) {
    return (rows == 0U || rows <= detail::kDenseStreamTile) ? DenseStreamRowMode::Decode : DenseStreamRowMode::Chunk;
}

bool dense_stream_supported(
    const DenseStreamConfig& cfg,
    ttnn::DataType x_dtype,
    ttnn::DataType w_dtype,
    ttnn::DataType out_dtype,
    std::uint32_t rows) {
    try {
        if (x_dtype != ttnn::DataType::BFLOAT16 && x_dtype != ttnn::DataType::FLOAT32) {
            return false;
        }
        if (out_dtype != ttnn::DataType::BFLOAT16 && out_dtype != ttnn::DataType::FLOAT32) {
            return false;
        }
        if (w_dtype != ttnn::DataType::BFLOAT16 && w_dtype != ttnn::DataType::BFLOAT8_B &&
            w_dtype != ttnn::DataType::BFLOAT4_B) {
            return false;
        }
        if (cfg.m_live == 0U || cfg.m_live > detail::kDenseStreamTile) {
            return false;
        }
        const WeightFormat wfmt =
            cfg.weight_format.has_value() ? *cfg.weight_format : detail::weight_format_from_dtype(w_dtype);
        if (wfmt == WeightFormat::Q8Code) {
            return false;  // deferred to OP-Q8-CODE-MATMUL
        }
        validate_weight_format_dtype(wfmt, w_dtype);
        detail::validate_dense_stream_config(cfg, dense_stream_row_mode(rows), wfmt);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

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
    ttnn::DataType out_dtype,
    std::uint32_t rows) {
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
    validate_weight_format_dtype(wfmt, w_dtype);
    detail::validate_dense_stream_config(cfg, dense_stream_row_mode(rows), wfmt);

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
    p.rows = rows;
    p.row_mode = dense_stream_row_mode(rows);
    p.tile_rows =
        p.row_mode == DenseStreamRowMode::Chunk ? (rows + detail::kDenseStreamTile - 1) / detail::kDenseStreamTile : 1U;
    p.split_k = cfg.split_k;
    // Two-reader matmul rotates by the legacy K block but keeps the whole sum in DEST.
    p.accum_k_block = cfg.schedule == DenseStreamSchedule::TwoReaders ? 0U : cfg.accum_k_block;
    p.reader_noc = cfg.reader_noc;
    p.writer_noc = cfg.writer_noc;
    p.layout = cfg.layout;
    p.placement = cfg.placement;
    p.weight_format = wfmt;
    p.x_dtype = x_dtype;
    p.out_dtype = out_dtype;
    p.fidelity = cfg.fidelity;
    p.cores = select_cores(dev, cfg.placement, cpb);

    if (cfg.split_k > p.kt) {
        throw std::invalid_argument("dense_stream: split_k must be <= kt");
    }
    if (cfg.accum_k_block > 0 && p.kt % cfg.accum_k_block != 0) {
        throw std::invalid_argument("dense_stream: accum_k_block must divide kt");
    }

    const std::uint64_t x_tile = detail::dense_stream_tile_bytes(x_dtype);
    const std::uint64_t w_tile = detail::dense_stream_weight_tile_bytes(wfmt);
    const std::uint64_t out_tile = detail::dense_stream_tile_bytes(out_dtype);
    const std::uint64_t cb_in0 = std::uint64_t{p.kt} * x_tile;
    const std::uint64_t cb_out = 4ULL * out_tile;

    p.core_bank.resize(p.total_cores);
    p.core_k_start.resize(p.total_cores);
    p.core_n_start.resize(p.total_cores);
    p.core_n_end.resize(p.total_cores);
    p.core_out_tile_base.resize(p.total_cores);
    p.core_task_begin.assign(p.total_cores, 0U);
    p.core_task_end.assign(p.total_cores, 0U);
    p.core_reduce_n.assign(p.total_cores, {});
    p.core_recv_slots.assign(p.total_cores, 0U);
    p.reducer_core_index.assign(p.nt, 0U);
    p.reducer_cores.resize(p.nt);

    if (cfg.layout == DenseStreamLayout::BankLocalNMajor) {
        p.nt_per_bank = (p.nt + p.banks - 1) / p.banks;
        p.stream_x = cfg.schedule == DenseStreamSchedule::TwoReaders && p.kt == 128 && p.nt == 64 &&
                     p.nt_per_bank == cpb && cpb == 8 && p.m_live <= 4;
        p.n_padded = p.nt_per_bank * p.banks * detail::kDenseStreamTile;

        for (std::uint32_t b = 0; b < p.banks; ++b) {
            const auto [valid_n, out_base] = detail::bank_n_range(p.nt, p.banks, b);
            const std::uint32_t q = valid_n / p.cores_per_bank;
            const std::uint32_t r = valid_n % p.cores_per_bank;
            for (std::uint32_t idx = 0; idx < p.cores_per_bank; ++idx) {
                const std::uint32_t cid = b * p.cores_per_bank + idx;
                const std::uint32_t ns = idx * q + std::min(idx, r);
                const std::uint32_t ne = ns + q + (idx < r ? 1U : 0U);
                p.core_bank[cid] = b;
                if (cfg.schedule == DenseStreamSchedule::TwoReaders) {
                    const auto groups = 2U * p.banks;
                    if (p.nt % groups != 0 || cpb % 2 != 0 || p.nt_per_bank % cpb != 0) {
                        throw std::invalid_argument("dense_stream: each reader group needs equal worker subdivisions");
                    }
                    const auto group = (out_base + ns) / (p.nt / groups);
                    p.core_k_start[cid] = group * (p.kt / cfg.accum_k_block) / groups * cfg.accum_k_block;
                }
                p.core_n_start[cid] = ns;
                p.core_n_end[cid] = ne;
                p.core_out_tile_base[cid] = out_base;
                p.core_reduce_n[cid].reserve(ne - ns);
            }
        }

        // Every output tile has exactly one reducer/final writer: its unsplit owner core. This keeps
        // zero-copy L1-sharded output ownership intact when split-K moves producer tasks between bank peers.
        // The construction below makes padded columns unreachable, partitions disjoint and covering [0, kt) once,
        // and assigns exactly one reducer per logical tile, so no post-construction coverage matrix is needed.
        std::vector<std::uint32_t> task_count;
        if (p.split_k > 1U) {
            task_count.assign(p.total_cores, 0U);
        }
        for (std::uint32_t b = 0; b < p.banks; ++b) {
            const auto [valid_n, out_base] = detail::bank_n_range(p.nt, p.banks, b);
            const std::uint32_t bank_core0 = b * p.cores_per_bank;
            for (std::uint32_t nl = 0; nl < valid_n; ++nl) {
                const std::uint32_t global_n = out_base + nl;
                std::uint32_t reducer = std::numeric_limits<std::uint32_t>::max();
                for (std::uint32_t idx = 0; idx < p.cores_per_bank; ++idx) {
                    const std::uint32_t cid = bank_core0 + idx;
                    if (nl >= p.core_n_start[cid] && nl < p.core_n_end[cid]) {
                        reducer = cid;
                        break;
                    }
                }
                p.reducer_core_index[global_n] = reducer;
                p.reducer_cores[global_n] = p.cores[reducer];
                p.core_reduce_n[reducer].push_back(global_n);
                if (p.split_k > 1U) {
                    for (std::uint32_t part = 0; part < p.split_k; ++part) {
                        const std::uint32_t local = (reducer - bank_core0 + part) % p.cores_per_bank;
                        ++task_count[bank_core0 + local];
                    }
                }
            }
        }
        for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
            p.core_recv_slots[cid] = static_cast<std::uint32_t>(p.core_reduce_n[cid].size()) * p.split_k;
        }

        if (p.split_k > 1U) {
            // Build the disjoint K-partition task list directly into per-core [begin, end) ranges.
            std::uint32_t total_tasks = 0;
            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                p.core_task_begin[cid] = total_tasks;
                total_tasks += task_count[cid];
                p.core_task_end[cid] = total_tasks;
            }
            p.split_tasks.resize(total_tasks);
            std::vector<std::uint32_t> cursor(p.core_task_begin.begin(), p.core_task_begin.end());
            std::vector<std::uint32_t> slot_cursor(p.total_cores, 0U);
            const std::uint32_t base_part = p.kt / p.split_k;
            const std::uint32_t rem_part = p.kt % p.split_k;
            for (std::uint32_t b = 0; b < p.banks; ++b) {
                const auto [valid_n, out_base] = detail::bank_n_range(p.nt, p.banks, b);
                const std::uint32_t bank_core0 = b * p.cores_per_bank;
                for (std::uint32_t nl = 0; nl < valid_n; ++nl) {
                    const std::uint32_t global_n = out_base + nl;
                    const std::uint32_t reducer = p.reducer_core_index[global_n];
                    const std::uint32_t slot_base = slot_cursor[reducer];
                    for (std::uint32_t part = 0; part < p.split_k; ++part) {
                        const std::uint32_t len = base_part + (part < rem_part ? 1U : 0U);
                        const std::uint32_t ks = part * base_part + std::min(part, rem_part);
                        const std::uint32_t local = (reducer - bank_core0 + part) % p.cores_per_bank;
                        DenseStreamSplitTask t;
                        t.bank = b;
                        t.n_local = nl;
                        t.global_n = global_n;
                        t.partition = part;
                        t.k_start = ks;
                        t.k_end = ks + len;
                        t.reducer_core = reducer;
                        t.reducer_slot = slot_base + part;
                        t.core = bank_core0 + local;
                        p.split_tasks[cursor[t.core]++] = t;
                    }
                    slot_cursor[reducer] += p.split_k;
                }
            }
        }

        if (p.split_k == 1U) {
            if (p.row_mode == DenseStreamRowMode::Chunk) {
                // Direct 2D-multicast chunk matmul over BankLocalNMajor weights (zero DRAM scratch).
                const std::uint32_t mt = p.tile_rows;
                const std::uint32_t per_core_m = (mt + dev.grid_y - 1U) / dev.grid_y;
                const std::uint32_t per_core_n = (p.nt + dev.grid_x - 1U) / dev.grid_x;
                const std::uint32_t active_y = (mt + per_core_m - 1U) / per_core_m;
                const std::uint32_t active_x = (p.nt + per_core_n - 1U) / per_core_n;

                // Match ttnn::linear's all_dram_interleaved in0_block_w rule so FP32 accumulation is bitwise exact.
                const std::uint32_t m_padded = mt * detail::kDenseStreamTile;
                const std::uint32_t ratio = (m_padded > p.n) ? (m_padded / p.n) : (p.n / m_padded);
                const bool is_narrow =
                    (ratio > 8U) || (m_padded <= detail::kDenseStreamTile) || (p.n <= detail::kDenseStreamTile);
                const std::uint32_t init_ibw =
                    is_narrow ? (p.kt % 2U == 0U ? 2U : 1U) : (p.kt % dev.grid_x == 0U ? p.kt / dev.grid_x : 1U);

                std::vector<std::uint32_t> m_divs;
                for (std::uint32_t h = per_core_m; h >= 1U; --h) {
                    if (per_core_m % h == 0U) {
                        m_divs.push_back(h);
                    }
                }
                std::vector<std::uint32_t> n_divs;
                for (std::uint32_t w = per_core_n; w >= 1U; --w) {
                    if (per_core_n % w == 0U) {
                        n_divs.push_back(w);
                    }
                }
                std::vector<std::uint32_t> k_divs;
                if (is_narrow) {
                    k_divs.push_back(init_ibw);
                } else {
                    for (std::uint32_t kb = init_ibw; kb >= 1U; --kb) {
                        if (p.kt % kb == 0U) {
                            k_divs.push_back(kb);
                        }
                    }
                }

                // Cap chunk CBs so persistent L1 buffers at the top of L1 (e.g. decode handoff/scratch) never collide.
                const std::uint64_t chunk_l1_limit = std::min<std::uint64_t>(dev.l1_available_bytes, 896ULL << 10);
                // CB_OUT is double-buffered at subblock granularity (sub_h * sub_w <= 4 tiles).
                const std::uint64_t max_cb_out = 8ULL * out_tile;

                std::uint32_t best_h = 0, best_w = 0, best_ibw = 0;
                std::uint64_t best_in0 = 0, best_cbw = 0, best_part = 0;
                for (const std::uint32_t obh : m_divs) {
                    for (const std::uint32_t obw : n_divs) {
                        const std::uint64_t area = std::uint64_t{obh} * obw;
                        const std::uint64_t best_area = std::uint64_t{best_h} * best_w;
                        if (area < best_area) {
                            continue;
                        }
                        if (area == best_area && best_area > 0) {
                            const std::uint64_t lhs = std::uint64_t{std::max(obh, obw)} * std::min(best_h, best_w);
                            const std::uint64_t rhs = std::uint64_t{std::max(best_h, best_w)} * std::min(obh, obw);
                            if (lhs >= rhs) {
                                continue;
                            }
                        }
                        for (const std::uint32_t ibw : k_divs) {
                            const std::uint64_t c_in0 = 2ULL * obh * ibw * x_tile;
                            const std::uint64_t c_w = 2ULL * ibw * obw * w_tile;
                            const std::uint64_t c_part =
                                (p.kt / ibw > 1U) ? (std::uint64_t{obh} * obw * 4096ULL) : 0ULL;
                            const std::uint64_t total = c_in0 + c_w + c_part + max_cb_out;
                            if (total <= chunk_l1_limit) {
                                best_h = obh;
                                best_w = obw;
                                best_ibw = ibw;
                                best_in0 = c_in0;
                                best_cbw = c_w;
                                best_part = c_part;
                                break;
                            }
                        }
                    }
                }
                if (best_h == 0U) {
                    throw std::invalid_argument(
                        "dense_stream: Chunk circular buffers exceed available L1 on BankLocalNMajor");
                }

                // FP32 DEST holds 4 tiles: pick the largest (sub_h, sub_w) with sub_h * sub_w <= 4 dividing (obh, obw).
                constexpr std::pair<std::uint32_t, std::uint32_t> kSubblockChoices[] = {
                    {2U, 2U}, {4U, 1U}, {1U, 4U}, {3U, 1U}, {1U, 3U}, {2U, 1U}, {1U, 2U}, {1U, 1U}};
                std::uint32_t sub_h = 1U, sub_w = 1U;
                for (const auto [sh, sw] : kSubblockChoices) {
                    if (best_h % sh == 0U && best_w % sw == 0U) {
                        sub_h = sh;
                        sub_w = sw;
                        break;
                    }
                }

                const std::uint64_t best_out = 2ULL * sub_h * sub_w * out_tile;
                p.chunk_grid_x = active_x;
                p.chunk_grid_y = active_y;
                p.chunk_per_core_m = per_core_m;
                p.chunk_per_core_n = per_core_n;
                p.chunk_out_block_h = best_h;
                p.chunk_out_block_w = best_w;
                p.chunk_subblock_h = sub_h;
                p.chunk_subblock_w = sub_w;
                p.chunk_in0_block_w = best_ibw;
                p.cb_in0 = best_in0;
                p.cb_w = best_cbw;
                p.cb_part = best_part;
                p.cb_recv = 0;
                p.cb_out = best_out;
                p.cb_bytes = best_in0 + best_cbw + best_part + best_out;
                p.scratch_bytes = 0;
                return p;
            }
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
                ring_candidates.push_back(cfg.ring_depth);
            } else {
                ring_candidates = {4U, 3U};
            }
            const std::uint64_t cb_part = (p.accum_k_block > 0 && p.kt / p.accum_k_block > 1U) ? 4096ULL : 0ULL;
            bool found = false;
            for (const std::uint32_t bk : blk_candidates) {
                for (const std::uint32_t rd : ring_candidates) {
                    const std::uint64_t cb_w = std::uint64_t{rd} * bk * w_tile;
                    const std::uint64_t total = cb_in0 + cb_w + cb_part + cb_out;
                    if (total <= dev.l1_available_bytes) {
                        p.blk_k = bk;
                        p.ring_depth = rd;
                        p.cb_in0 = cb_in0;
                        p.cb_w = cb_w;
                        p.cb_part = cb_part;
                        p.cb_recv = 0;
                        p.cb_out = cb_out;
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
        } else {
            std::uint32_t max_task_len = 0;
            for (const DenseStreamSplitTask& t : p.split_tasks) {
                max_task_len = std::max(max_task_len, t.k_end - t.k_start);
            }
            std::uint64_t max_recv_slots = 0;
            for (const std::uint32_t slots : p.core_recv_slots) {
                max_recv_slots = std::max<std::uint64_t>(max_recv_slots, slots);
            }
            const std::uint64_t cb_part = 4096ULL;
            const std::uint64_t cb_recv = max_recv_slots * 4096ULL;
            const std::uint64_t cb_w = std::uint64_t{max_task_len} * w_tile;
            const std::uint64_t total = cb_in0 + cb_w + cb_part + cb_recv + cb_out;
            if (total > dev.l1_available_bytes) {
                throw std::invalid_argument(
                    "dense_stream: circular buffers exceed available L1 on BankLocalNMajor split-K");
            }
            p.blk_k = max_task_len;
            p.ring_depth = 1;
            p.chunks_per_n = 1;
            p.use_trid_ring = false;
            p.cb_in0 = cb_in0;
            p.cb_w = cb_w;
            p.cb_part = cb_part;
            p.cb_recv = cb_recv;
            p.cb_out = cb_out;
            p.cb_bytes = total;
        }
    } else {
        // RotatingBank
        if (std::uint64_t{p.kt} % (std::uint64_t{p.banks} * cfg.group_k_tiles) != 0) {
            throw std::invalid_argument("dense_stream: RotatingBank requires kt % (banks * group_k_tiles) == 0");
        }
        p.group_k_tiles = cfg.group_k_tiles;
        p.nt_per_bank = p.nt;
        p.n_padded = p.n;
        p.cols_per_worker = (p.nt + p.total_cores - 1) / p.total_cores;

        const std::uint32_t rd = cfg.ring_depth > 0 ? cfg.ring_depth : 4U;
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
        p.cb_in0 = cb_in0;
        p.cb_w = cb_w;
        p.cb_part = cb_part;
        p.cb_recv = 0;
        p.cb_out = cb_out;
        p.cb_bytes = total;
        p.use_trid_ring = cfg.use_trid_ring && (p.chunks_per_n >= p.ring_depth);

        for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
            const std::uint32_t ns = std::min(cid * p.cols_per_worker, p.nt);
            const std::uint32_t ne = std::min((cid + 1) * p.cols_per_worker, p.nt);
            p.core_bank[cid] = cid % p.banks;
            p.core_n_start[cid] = ns;
            p.core_n_end[cid] = ne;
            p.core_out_tile_base[cid] = 0;
            p.core_reduce_n[cid].reserve(ne - ns);
            for (std::uint32_t gn = ns; gn < ne; ++gn) {
                p.reducer_core_index[gn] = cid;
                p.reducer_cores[gn] = p.cores[cid];
                p.core_reduce_n[cid].push_back(gn);
            }
            p.core_recv_slots[cid] = ne - ns;
        }
    }

    return p;
}

void validate_dense_stream_weight_shape(
    const DenseStreamConfig& cfg,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    ttnn::DataType w_dtype,
    std::uint32_t w_rows,
    std::uint32_t w_cols,
    std::uint32_t rows) {
    const DenseStreamPlan plan =
        plan_dense_stream(k, n, dev, cfg, ttnn::DataType::BFLOAT16, w_dtype, ttnn::DataType::BFLOAT16, rows);
    detail::validate_weight_shape(plan, w_rows, w_cols);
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

MemoryConfig input_width_sharded_l1_memory_config(const DenseStreamPlan& plan) {
    if (plan.total_cores == 0 || plan.kt % plan.total_cores != 0) {
        throw std::invalid_argument(
            "dense_stream: input_width_sharded_l1_memory_config requires kt to be divisible by total_cores");
    }
    const std::uint32_t k_per_core = (plan.kt / plan.total_cores) * detail::kDenseStreamTile;
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            detail::cores_to_range_set(plan.cores).merge_ranges(),
            {detail::kDenseStreamTile, k_per_core},
            ShardOrientation::ROW_MAJOR));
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
