// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/router_proj.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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

WeightFormat resolve_weight_format(const RouterProjConfig& cfg, ttnn::DataType w_dtype) {
    if (w_dtype != ttnn::DataType::BFLOAT16 && w_dtype != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument("router_proj: weight dtype must be BFLOAT16 or BFLOAT8_B");
    }
    const WeightFormat inferred = (w_dtype == ttnn::DataType::BFLOAT16) ? WeightFormat::Bf16 : WeightFormat::Bfp8B;
    if (cfg.weight_format.has_value()) {
        if (*cfg.weight_format != WeightFormat::Bf16 && *cfg.weight_format != WeightFormat::Bfp8B) {
            throw std::invalid_argument("router_proj: weight_format must be Bf16 or Bfp8B");
        }
        if (*cfg.weight_format != inferred) {
            throw std::invalid_argument("router_proj: cfg.weight_format does not match weight dtype");
        }
    }
    return inferred;
}

std::uint32_t choose_cores_per_bank(const DenseStreamDeviceInfo& dev, std::uint32_t kt, std::uint32_t nt) {
    const std::uint64_t grid_cores = std::uint64_t{dev.grid_x} * dev.grid_y;
    const std::uint32_t max_cpb = kt / dev.banks;

    auto is_valid = [&](std::uint32_t cpb) -> bool {
        if (cpb == 0U || cpb > max_cpb) {
            return false;
        }
        const std::uint64_t total = std::uint64_t{dev.banks} * cpb;
        return total >= nt && total <= grid_cores && (kt % total == 0U);
    };

    // Prefer 16 total workers (matches Direct16c ffn_x_l1 on 8-bank P150a).
    if (16U % dev.banks == 0U && is_valid(16U / dev.banks)) {
        return 16U / dev.banks;
    }

    std::uint32_t best_cpb = 0U;
    std::uint32_t best_dist = ~0U;
    for (std::uint32_t cpb = 1U; cpb <= max_cpb; ++cpb) {
        if (!is_valid(cpb)) {
            continue;
        }
        const std::uint32_t total = dev.banks * cpb;
        const std::uint32_t dist = static_cast<std::uint32_t>(std::abs(static_cast<int>(total) - 16));
        if (dist < best_dist) {
            best_dist = dist;
            best_cpb = cpb;
        }
    }
    if (best_cpb == 0U) {
        throw std::invalid_argument("router_proj: no valid cores_per_bank divides K/32 with total_cores >= 9");
    }
    return best_cpb;
}

}  // namespace

RouterProjPlan plan_router_proj(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const RouterProjConfig& cfg,
    ttnn::DataType w_dtype,
    ttnn::DataType out_dtype) {
    if (k == 0U || k % kRouterProjTile != 0U) {
        throw std::invalid_argument("router_proj: K must be a positive multiple of 32");
    }
    if (n != kRouterProjN) {
        throw std::invalid_argument("router_proj: N must be 288 (256 routed experts + 1 shared-gate tile)");
    }
    if (cfg.m_live == 0U || cfg.m_live > kRouterProjTile) {
        throw std::invalid_argument("router_proj: m_live must be in [1, 32]");
    }
    if (out_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("router_proj: output dtype must be FLOAT32");
    }
    if (dev.banks == 0U || dev.grid_x == 0U || dev.grid_y == 0U) {
        throw std::invalid_argument("router_proj: invalid device geometry");
    }
    if (dev.optimal_dram_workers.size() != dev.banks) {
        throw std::invalid_argument("router_proj: optimal_dram_workers size must equal DRAM bank count");
    }

    const WeightFormat wfmt = resolve_weight_format(cfg, w_dtype);
    const std::uint32_t kt = k / kRouterProjTile;
    const std::uint32_t nt = n / kRouterProjTile;  // 9
    if (kt % dev.banks != 0U) {
        throw std::invalid_argument("router_proj: K / 32 must be divisible by DRAM bank count");
    }

    const std::uint32_t cpb = choose_cores_per_bank(dev, kt, nt);
    const std::uint32_t total_cores = dev.banks * cpb;

    RouterProjPlan p;
    p.k = k;
    p.n = n;
    p.kt = kt;
    p.nt = nt;
    p.banks = dev.banks;
    p.cores_per_bank = cpb;
    p.total_cores = total_cores;
    p.kt_per_bank = kt / dev.banks;
    p.kt_per_worker = kt / total_cores;
    p.sbw = 3U;
    p.ns = nt / p.sbw;
    p.m_live = cfg.m_live;
    p.weight_format = wfmt;
    p.fidelity = cfg.fidelity;
    p.cores = select_cores(dev, DenseStreamPlacement::Direct16c, cpb);

    constexpr std::uint64_t fp32_tile = 4096ULL;
    constexpr std::uint64_t bf16_tile = 2048ULL;
    const std::uint64_t w_tile = detail::dense_stream_weight_tile_bytes(wfmt);

    // Remote-targeted CBs (identical across all workers) + local working CBs (including worst-case logits_out + live).
    const std::uint64_t cb_recv = std::uint64_t{total_cores} * fp32_tile;
    const std::uint64_t cb_softmax_comm = (7ULL + 1ULL + 7ULL + 1ULL) * fp32_tile;
    const std::uint64_t cb_part = std::uint64_t{p.nt} * fp32_tile;
    const std::uint64_t cb_local_fp32 = 7ULL * fp32_tile;  // logits, exp, local_max, local_sum, bcast, logits_out, out
    const std::uint64_t cb_x = std::uint64_t{p.kt_per_worker} * bf16_tile;
    constexpr std::uint64_t cb_live = 64ULL;
    const std::uint64_t fixed_bytes = cb_recv + cb_softmax_comm + cb_part + cb_local_fp32 + cb_x + cb_live;

    bool found = false;
    for (const std::uint32_t rd : {p.ns, 2U, 1U}) {
        const std::uint64_t cb_w = std::uint64_t{rd} * p.sbw * p.kt_per_worker * w_tile;
        if (fixed_bytes + cb_w <= dev.l1_available_bytes) {
            p.ring_depth = rd;
            p.cb_bytes = fixed_bytes + cb_w;
            found = true;
            break;
        }
    }
    if (!found) {
        throw std::invalid_argument("router_proj: circular buffers exceed available L1");
    }

    p.core_bank.resize(total_cores);
    p.core_bank_idx.resize(total_cores);
    p.core_k_start.resize(total_cores);
    p.core_bank_tile_base.resize(total_cores);
    p.core_reduce_n.assign(total_cores, -1);
    p.reducer_cores.reserve(nt);

    for (std::uint32_t cid = 0U; cid < total_cores; ++cid) {
        const std::uint32_t b = cid / cpb;
        const std::uint32_t idx = cid % cpb;
        p.core_bank[cid] = b;
        p.core_bank_idx[cid] = idx;
        p.core_k_start[cid] = cid * p.kt_per_worker;
        p.core_bank_tile_base[cid] = idx * p.nt * p.kt_per_worker;
        if (cid < nt) {
            p.reducer_cores.push_back(p.cores[cid]);
            p.core_reduce_n[cid] = static_cast<std::int32_t>(cid);
        }
    }

    return p;
}

std::size_t router_proj_weight_tile_bytes(WeightFormat format) {
    if (format != WeightFormat::Bf16 && format != WeightFormat::Bfp8B) {
        throw std::invalid_argument("router_proj: weight format must be Bf16 or Bfp8B");
    }
    return detail::dense_stream_weight_tile_bytes(format);
}

MemoryConfig router_proj_weight_memory_config(const RouterProjPlan& plan, ttnn::MeshDevice& dev) {
    if (plan.k == 0U || plan.n != kRouterProjN || plan.banks == 0U || plan.kt % plan.banks != 0U) {
        throw std::invalid_argument("router_proj: invalid RouterProjPlan for weight memory config");
    }
    const CoreCoord dg = dev.dram_grid_size();
    const std::uint32_t banks = static_cast<std::uint32_t>(dg.x * dg.y);
    if (banks != plan.banks) {
        throw std::invalid_argument("router_proj: device DRAM bank count does not match RouterProjPlan");
    }
    const CoreRangeSet dram_grid(CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid, {plan.n, plan.k / plan.banks}, ShardOrientation::ROW_MAJOR));
}

}  // namespace ttiom::ops
