// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_out_gate/plan.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>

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

}  // namespace

MemoryConfig qsa_out_gate_l1_memory_config(const DenseStreamDeviceInfo& dev) {
    if (dev.banks != detail::kQsaOutGateBanks) {
        throw std::invalid_argument("qsa_out_gate: requires an 8-bank DRAM device");
    }
    const auto cores = select_cores(dev, DenseStreamPlacement::Direct16c, detail::kQsaOutGateCoresPerBank);
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            detail::cores_to_range_set(cores).merge_ranges(),
            {detail::kQsaOutGateRows, detail::kQsaOutGateL1ShardCols},
            ShardOrientation::ROW_MAJOR));
}

namespace detail {

QsaOutGatePlan plan_qsa_out_gate(const DenseStreamDeviceInfo& dev, ttnn::DataType attn_dtype, bool out_sharded) {
    static_assert(kQsaOutGateColTiles % kQsaOutGateDirectCores == 0U);
    static_assert(kQsaOutGateColTiles % kQsaOutGateDramCores == 0U);
    static_assert((kQsaOutGateColTiles / kQsaOutGateDirectCores) % kQsaOutGateBatchTiles == 0U);
    static_assert((kQsaOutGateColTiles / kQsaOutGateDramCores) % kQsaOutGateBatchTiles == 0U);

    if (attn_dtype != ttnn::DataType::FLOAT32 && attn_dtype != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument("qsa_out_gate: attn dtype must be FLOAT32 or BFLOAT16");
    }
    if (dev.banks != kQsaOutGateBanks) {
        throw std::invalid_argument("qsa_out_gate: requires an 8-bank DRAM device");
    }
    const std::uint32_t num_cores = out_sharded ? kQsaOutGateDirectCores : kQsaOutGateDramCores;
    const std::uint32_t tiles_per_core = kQsaOutGateColTiles / num_cores;
    if (std::uint64_t{num_cores} > std::uint64_t{dev.grid_x} * dev.grid_y) {
        throw std::invalid_argument("qsa_out_gate: requested cores exceed compute grid");
    }

    QsaOutGatePlan p;
    p.total_cores = num_cores;
    p.tiles_per_core = tiles_per_core;
    p.cb_tiles = (tiles_per_core > kQsaOutGateBatchTiles) ? kQsaOutGateCbTiles : kQsaOutGateBatchTiles;
    p.attn_dtype = attn_dtype;
    p.out_sharded = out_sharded;

    if (out_sharded) {
        const MemoryConfig l1_mc = qsa_out_gate_l1_memory_config(dev);
        p.worker_grid = l1_mc.shard_spec()->grid;
        p.rect_grid_w = 0U;
        p.cores = tt::tt_metal::corerange_to_cores(p.worker_grid, std::nullopt, true);
    } else {
        // Choose a single rectangular CoreRange starting at (0, 0) for 1-range multicast dispatch.
        std::uint32_t rect_w = 0U;
        std::uint32_t rect_h = 0U;
        const auto root = static_cast<std::uint32_t>(std::sqrt(static_cast<double>(num_cores)));
        for (std::uint32_t h = root; h >= 1U; --h) {
            if (num_cores % h != 0U) {
                continue;
            }
            const std::uint32_t w = num_cores / h;
            if (w <= dev.grid_x && h <= dev.grid_y) {
                rect_w = w;
                rect_h = h;
                break;
            }
            if (h <= dev.grid_x && w <= dev.grid_y) {
                rect_w = h;
                rect_h = w;
                break;
            }
        }
        if (rect_w == 0U) {
            throw std::invalid_argument("qsa_out_gate: cannot form rectangular worker grid on device");
        }
        p.rect_grid_w = rect_w;
        p.worker_grid = CoreRangeSet(CoreRange({0, 0}, {rect_w - 1U, rect_h - 1U}));
        p.cores = tt::tt_metal::corerange_to_cores(p.worker_grid, std::nullopt, true);
    }

    const std::uint64_t attn_tile = dense_stream_tile_bytes(attn_dtype);
    const std::uint64_t gate_tile = dense_stream_tile_bytes(ttnn::DataType::FLOAT32);
    const std::uint64_t cb_attn = std::uint64_t{p.cb_tiles} * attn_tile;
    const std::uint64_t cb_gate = std::uint64_t{p.cb_tiles} * gate_tile;
    const std::uint64_t cb_out =
        out_sharded ? (std::uint64_t{p.tiles_per_core} * attn_tile) : (std::uint64_t{p.cb_tiles} * attn_tile);
    constexpr std::uint64_t cb_live = 2ULL * 64ULL;
    p.cb_bytes = cb_attn + cb_gate + cb_out + cb_live;
    if (p.cb_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("qsa_out_gate: circular buffers exceed available L1");
    }

    p.core_tile_start.resize(num_cores);
    p.core_tile_count.resize(num_cores);
    for (std::uint32_t cid = 0; cid < num_cores; ++cid) {
        p.core_tile_start[cid] = cid * tiles_per_core;
        p.core_tile_count[cid] = tiles_per_core;
    }

    return p;
}

}  // namespace detail

}  // namespace ttiom::ops
