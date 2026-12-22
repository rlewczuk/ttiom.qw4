// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_down/plan.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;

std::vector<CoreCoord> act_l1_cores_ordered(const DenseStreamDeviceInfo& dev) {
    const auto all_cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
    if (all_cores.size() < detail::kGrDownActN / detail::kGrDownTile) {
        throw std::invalid_argument("gr_down: device needs at least 8 Direct16c worker cores");
    }
    const std::vector<CoreCoord> first8(all_cores.begin(), all_cores.begin() + 8);
    const CoreRangeSet crs = detail::cores_to_range_set(first8);
    return corerange_to_cores(crs, std::nullopt, true);
}

std::vector<CoreCoord> post_l1_cores_ordered(const DenseStreamDeviceInfo& dev) {
    if (dev.grid_x == 0 || dev.grid_y < detail::kGrDownPostReplicas) {
        throw std::invalid_argument("gr_down: device compute grid must have grid_y >= 4 for post_out replication");
    }
    const CoreRangeSet crs(CoreRange({0, 0}, {0, detail::kGrDownPostReplicas - 1}));
    return corerange_to_cores(crs, std::nullopt, true);
}

}  // namespace

namespace detail {
static MemoryConfig scale_config(uint32_t k, uint32_t n, CoreCoord grid) {
    const auto banks = static_cast<uint32_t>(grid.x * grid.y);
    if (!k || !n || !banks || n % 32 || k % 32 || (k / 32) % banks) {
        throw std::invalid_argument("gr_down: invalid scale dimensions or DRAM grid");
    }
    const CoreRangeSet crs(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(crs, {n / 32, k / banks}, ShardOrientation::ROW_MAJOR));
}

void validate_gr_down_scales(
    const GrDownPlan& plan, const tt::tt_metal::TensorSpec* scales, tt::tt_metal::CoreCoord grid) {
    using namespace tt::tt_metal;
    if ((plan.weight_format == WeightFormat::Q8Code) != (scales != nullptr)) {
        throw std::invalid_argument("gr_down: scales required exclusively for Q8Code");
    }
    if (scales) {
        const TensorSpec expected(
            ttnn::Shape({1, 1, plan.nt, plan.k}),
            TensorLayout(ttnn::DataType::UINT16, PageConfig(Layout::ROW_MAJOR), scale_config(plan.k, plan.n, grid)));
        if (*scales != expected) {
            throw std::invalid_argument("gr_down: invalid Q8 scale specification");
        }
    }
}

GrDownPlan plan_gr_down(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const GrDownConfig& cfg,
    ttnn::DataType w_dtype,
    std::uint32_t m_tiles) {
    if (m_tiles == 0) {
        throw std::invalid_argument("gr_down: m_tiles must be >= 1");
    }
    if (k == 0 || k % kGrDownTile != 0) {
        throw std::invalid_argument("gr_down: K must be a positive multiple of 32");
    }
    const std::uint32_t expected_n = cfg.emit_inject ? kGrDownInjectN : kGrDownActN;
    if (n != expected_n) {
        throw std::invalid_argument("gr_down: N must be 288 when emit_inject=true or 256 when emit_inject=false");
    }
    if (dev.banks == 0) {
        throw std::invalid_argument("gr_down: device must have at least 1 DRAM bank");
    }

    const WeightFormat wfmt =
        cfg.weight_format.has_value() ? *cfg.weight_format : detail::weight_format_from_dtype(w_dtype);
    if (wfmt == WeightFormat::Q8Code && w_dtype != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument("gr_down: Q8Code weights must use BFLOAT8_B storage tiles");
    }

    const bool q8 = wfmt == WeightFormat::Q8Code;
    if (q8 && cfg.fidelity != tt::tt_metal::MathFidelity::HiFi4) {
        throw std::invalid_argument("gr_down: Q8Code requires HiFi4");
    }
    if (!q8 && wfmt != detail::weight_format_from_dtype(w_dtype)) {
        throw std::invalid_argument("gr_down: weight format does not match dtype");
    }

    const std::uint32_t kt = k / kGrDownTile;
    const std::uint32_t nt = n / kGrDownTile;
    constexpr std::uint32_t cpb = 2;
    const std::uint32_t total_cores = dev.banks * cpb;
    if (kt % total_cores != 0) {
        throw std::invalid_argument("gr_down: K / 32 must be divisible by total_cores (2 * banks)");
    }
    if (total_cores < nt) {
        throw std::invalid_argument("gr_down: total_cores must be >= nt for parallel split-K reduction");
    }

    GrDownPlan p;
    p.k = k;
    p.n = n;
    p.m_tiles = m_tiles;
    p.kt = kt;
    p.nt = nt;
    p.banks = dev.banks;
    p.cores_per_bank = cpb;
    p.total_cores = total_cores;
    p.kt_per_bank = kt / dev.banks;
    p.kt_per_worker = kt / total_cores;
    p.emit_inject = cfg.emit_inject;
    p.weight_format = wfmt;
    p.fidelity = cfg.fidelity;
    p.cores = select_cores(dev, DenseStreamPlacement::Direct16c, cpb);
    p.post_cores = post_l1_cores_ordered(dev);

    const std::uint64_t w_tile = detail::dense_stream_weight_tile_bytes(wfmt) + (q8 ? 4096U : 0U);
    const std::uint64_t scratch_per_k = q8 ? 64U : 0U;
    if (m_tiles > 1) {
        // Multi-row pins each worker's full K-sharded weight slice in L1 across all M_tiles row tiles,
        // with double-buffered xn/recv/out CBs and an 8-tile partial CB for 4-tile N batching.
        const std::uint64_t cb_in0 = 2ULL * p.kt_per_worker * 4096ULL;
        const std::uint64_t cb_w = std::uint64_t{p.nt} * p.kt_per_worker * w_tile;
        const std::uint64_t cb_part = std::uint64_t{p.nt} * 4096ULL;
        const std::uint64_t cb_recv = 2ULL * p.total_cores * 4096ULL;
        const std::uint64_t cb_out = 2ULL * 4096ULL;
        p.blk_k = p.kt_per_worker;
        p.ring_depth = p.nt;
        p.cb_bytes = cb_in0 + cb_w + cb_part + cb_recv + cb_out + p.kt_per_worker * scratch_per_k;
        if (p.cb_bytes > dev.l1_available_bytes) {
            throw std::invalid_argument("gr_down: circular buffers exceed available L1");
        }
    } else {
        // Choose blk_k <= kt_per_worker dividing kt_per_worker (prefer 16) and ring_depth (prefer 4).
        const std::uint64_t cb_in0 = std::uint64_t{p.kt_per_worker} * 4096ULL;
        const std::uint64_t cb_part = 2ULL * 4096ULL;
        const std::uint64_t cb_recv = std::uint64_t{p.total_cores} * 4096ULL;
        const std::uint64_t cb_out = 4096ULL;
        const std::uint64_t fixed_bytes = cb_in0 + cb_part + cb_recv + cb_out;

        bool found = false;
        for (const std::uint32_t bk : {16U, 8U, 4U, 2U, 1U}) {
            if (bk > p.kt_per_worker || p.kt_per_worker % bk != 0) {
                continue;
            }
            for (const std::uint32_t rd : {4U, 3U, 2U}) {
                const std::uint64_t cb_w = bk * (rd * w_tile + scratch_per_k);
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
            throw std::invalid_argument("gr_down: circular buffers exceed available L1");
        }
    }

    p.core_bank.resize(total_cores);
    p.core_k_start.resize(total_cores);
    p.core_bank_k_start.resize(total_cores);
    for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
        const std::uint32_t b = cid / cpb;
        const std::uint32_t idx = cid % cpb;
        p.core_bank[cid] = b;
        p.core_k_start[cid] = cid * p.kt_per_worker;
        p.core_bank_k_start[cid] = idx * p.kt_per_worker;
    }

    // Reducers 0..7 match act_out's WIDTH_SHARDED L1 shard order (corerange_to_cores on cores[0..7], row-major)
    // so act_out is zero-copy. Reducer 8 (when emit_inject=true) is cores[8].
    const auto act_ordered = act_l1_cores_ordered(dev);
    p.reducer_cores.reserve(nt);
    for (std::uint32_t i = 0; i < 8; ++i) {
        p.reducer_cores.push_back(act_ordered[i]);
    }
    if (cfg.emit_inject) {
        p.reducer_cores.push_back(p.cores[8]);
    }

    p.core_reduce_n.assign(total_cores, -1);
    for (std::uint32_t ni = 0; ni < nt; ++ni) {
        const CoreCoord rc = p.reducer_cores[ni];
        bool matched = false;
        for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
            if (p.cores[cid] == rc) {
                p.core_reduce_n[cid] = static_cast<std::int32_t>(ni);
                matched = true;
                break;
            }
        }
        if (!matched) {
            throw std::invalid_argument("gr_down: reducer core not found in worker grid");
        }
    }

    return p;
}

}  // namespace detail

MemoryConfig gr_down_weight_memory_config(
    std::uint32_t k, std::uint32_t n, ttnn::DataType w_dtype, ttnn::MeshDevice& dev) {
    if (k == 0 || k % detail::kGrDownTile != 0) {
        throw std::invalid_argument("gr_down: K must be a positive multiple of 32");
    }
    if (n == 0 || n % detail::kGrDownTile != 0) {
        throw std::invalid_argument("gr_down: N must be a positive multiple of 32");
    }
    (void)detail::weight_format_from_dtype(w_dtype);

    const CoreCoord dg = dev.dram_grid_size();
    const std::uint32_t banks = static_cast<std::uint32_t>(dg.x * dg.y);
    const std::uint32_t kt = k / detail::kGrDownTile;
    if (banks == 0 || kt % banks != 0) {
        throw std::invalid_argument("gr_down: K / 32 must be divisible by DRAM bank count");
    }
    const CoreRangeSet dram_grid(CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid, {n, k / banks}, ShardOrientation::ROW_MAJOR));
}

MemoryConfig gr_down_scale_memory_config(std::uint32_t k, std::uint32_t n, ttnn::MeshDevice& dev) {
    return detail::scale_config(k, n, dev.dram_grid_size());
}

MemoryConfig gr_down_act_l1_memory_config(const DenseStreamDeviceInfo& dev) {
    const auto all_cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
    if (all_cores.size() < 8) {
        throw std::invalid_argument("gr_down: device needs at least 8 Direct16c worker cores");
    }
    const std::vector<CoreCoord> first8(all_cores.begin(), all_cores.begin() + 8);
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            detail::cores_to_range_set(first8),
            {detail::kGrDownTile, detail::kGrDownTile},
            ShardOrientation::ROW_MAJOR));
}

MemoryConfig gr_down_post_l1_memory_config(const DenseStreamDeviceInfo& dev) {
    if (dev.grid_x == 0 || dev.grid_y < detail::kGrDownPostReplicas) {
        throw std::invalid_argument("gr_down: device compute grid must have grid_y >= 4 for post_out replication");
    }
    const CoreRangeSet post_grid(CoreRange({0, 0}, {0, detail::kGrDownPostReplicas - 1}));
    return MemoryConfig(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(post_grid, {detail::kGrDownTile, detail::kGrDownTile}, ShardOrientation::ROW_MAJOR));
}

}  // namespace ttiom::ops
