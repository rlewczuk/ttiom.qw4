// SPDX-License-Identifier: Apache-2.0

#include "ops/q8_code_matmul/plan.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/mesh_device.hpp>

namespace ttiom::ops {

namespace {

void require_multiple_of_32(std::uint32_t v, const char* name) {
    if (v == 0 || v % kQ8CodeTile != 0) {
        throw std::invalid_argument(std::string("q8_code_matmul: ") + name + " must be a positive multiple of 32");
    }
}

}  // namespace

Q8CodeGeometry q8_code_geometry(std::uint32_t k, std::uint32_t n, std::uint32_t banks) {
    require_multiple_of_32(k, "K");
    require_multiple_of_32(n, "N");
    if (banks == 0) {
        throw std::invalid_argument("q8_code_matmul: banks must be >= 1");
    }
    Q8CodeGeometry g;
    g.k = k;
    g.n = n;
    g.kt = k / kQ8CodeTile;
    g.nt = n / kQ8CodeTile;
    g.banks = banks;
    g.nt_per_bank = (g.nt + banks - 1) / banks;
    g.n_padded = g.nt_per_bank * banks * kQ8CodeTile;
    g.useful_tiles = std::uint64_t{g.kt} * g.nt;
    g.padded_tiles = std::uint64_t{g.kt} * banks * g.nt_per_bank;
    g.useful_code_bytes = g.useful_tiles * kQ8CodeTileBytes;
    g.padded_code_bytes = g.padded_tiles * kQ8CodeTileBytes;
    g.useful_scale_bytes = g.useful_tiles * kQ8ScaleStripBytes;
    g.padded_scale_bytes = g.padded_tiles * kQ8ScaleStripBytes;
    g.useful_bytes = g.useful_code_bytes + g.useful_scale_bytes;
    g.padded_bytes = g.padded_code_bytes + g.padded_scale_bytes;
    return g;
}

Q8CodeGeometry q8_code_checked_bytes(
    std::uint32_t k, std::uint32_t n, std::uint32_t banks, std::uint64_t code_bytes, std::uint64_t scale_bytes) {
    const Q8CodeGeometry g = q8_code_geometry(k, n, banks);
    if (code_bytes != g.padded_code_bytes) {
        throw std::invalid_argument("q8_code_matmul: code payload size mismatch");
    }
    if (scale_bytes != g.padded_scale_bytes) {
        throw std::invalid_argument("q8_code_matmul: scale payload size mismatch");
    }
    return g;
}

std::uint64_t q8_code_packed_tile_index(std::uint32_t k_tile, std::uint32_t n_tile, const Q8CodeGeometry& geom) {
    if (k_tile >= geom.kt || n_tile >= geom.nt) {
        throw std::invalid_argument("q8_code_matmul: tile index out of range");
    }
    const std::uint32_t base = geom.nt / geom.banks;
    const std::uint32_t rem = geom.nt % geom.banks;
    const std::uint32_t threshold = rem * (base + 1);
    std::uint32_t bank = 0;
    std::uint32_t local_n = 0;
    if (n_tile < threshold) {
        bank = n_tile / (base + 1);
        local_n = n_tile % (base + 1);
    } else {
        const std::uint32_t off = n_tile - threshold;
        bank = rem + off / base;
        local_n = off % base;
    }
    return std::uint64_t{local_n} * geom.banks * geom.kt + std::uint64_t{bank} * geom.kt + k_tile;
}

float q8_widen_binary16(std::uint16_t bits) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000U) << 16U;
    const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 10U) & 0x1FU;
    const std::uint32_t frac = static_cast<std::uint32_t>(bits) & 0x3FFU;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;  // +/-0
        } else {
            // Normalize the 10-bit subnormal mantissa; value = frac * 2^-24.
            const int msb = 31 - std::countl_zero(frac);
            const std::uint32_t biased = static_cast<std::uint32_t>(msb + 103);  // (msb - 24) + 127
            const std::uint32_t mant = ((frac << (10 - msb)) & 0x3FFU) << 13U;
            out = sign | (biased << 23U) | mant;
        }
    } else if (exp == 31) {
        out = sign | (0xFFU << 23U) | (frac << 13U);
    } else {
        out = sign | ((exp + 112U) << 23U) | (frac << 13U);
    }
    return std::bit_cast<float>(out);
}

std::uint16_t q8_narrow_binary16_rne(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exp = (bits >> 23U) & 0xFFU;
    const std::uint32_t frac = bits & 0x7FFFFFU;
    if (exp == 0xFFU) {
        if (frac == 0) {
            return static_cast<std::uint16_t>(sign | 0x7C00U);
        }
        std::uint16_t nan = static_cast<std::uint16_t>(sign | 0x7E00U | (frac >> 13U));
        return nan;
    }
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (e >= -14) {
        const std::uint32_t sig = 0x800000U | frac;
        std::uint32_t q = sig >> 13U;
        const std::uint32_t rem = sig & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (q & 1U) != 0U)) {
            ++q;
        }
        int he = e;
        if (q == 0x800U) {
            q = 0x400U;
            ++he;
            if (he > 15) {
                return static_cast<std::uint16_t>(sign | 0x7C00U);
            }
        }
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(he + 15) << 10U) | (q & 0x3FFU));
    }
    if (e < -25) {
        return static_cast<std::uint16_t>(sign);
    }
    // Subnormal: value / 2^-24 = sig * 2^(e + 1), rounded to the nearest integer, ties to even.
    const std::uint32_t sig = 0x800000U | frac;
    const int shift = -(e + 1);  // >= 14
    if (shift > 24) {
        return static_cast<std::uint16_t>(sign);
    }
    std::uint32_t q = sig >> shift;
    const std::uint32_t mask = (1U << shift) - 1U;
    const std::uint32_t rem = sig & mask;
    const std::uint32_t half = 1U << (shift - 1);
    if (rem > half || (rem == half && (q & 1U) != 0U)) {
        ++q;
    }
    // q in [0, 1024]; 1024 becomes the smallest normal (exp 1, mantissa 0) whose bit pattern is 1024.
    return static_cast<std::uint16_t>(sign | q);
}

Q8CodeMatmulPlan plan_q8_code_matmul(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const Q8CodeMatmulConfig& cfg,
    ttnn::DataType x_dtype,
    ttnn::DataType out_dtype) {
    if (cfg.layout != DenseStreamLayout::BankLocalNMajor) {
        throw std::invalid_argument("q8_code_matmul: layout must be BankLocalNMajor");
    }
    if (cfg.fidelity != tt::tt_metal::MathFidelity::HiFi4) {
        throw std::invalid_argument("q8_code_matmul: fidelity must be HiFi4");
    }
    if (x_dtype != ttnn::DataType::BFLOAT16 && x_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("q8_code_matmul: x dtype must be bf16 or fp32");
    }
    if (out_dtype != ttnn::DataType::BFLOAT16 && out_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("q8_code_matmul: out dtype must be bf16 or fp32");
    }
    const Q8CodeGeometry geom = q8_code_geometry(k, n, dev.banks);

    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = cfg.placement;
    ds_cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
    ds_cfg.m_live = cfg.m_live;
    ds_cfg.cores_per_bank = cfg.cores_per_bank;
    ds_cfg.group_k_tiles = 1;  // unused on BankLocalNMajor
    ds_cfg.use_trid_ring = false;
    ds_cfg.weight_format = WeightFormat::Q8Code;

    std::vector<std::uint32_t> blk_candidates;
    if (cfg.blk_k > 0) {
        if (geom.kt % cfg.blk_k != 0) {
            throw std::invalid_argument("q8_code_matmul: blk_k must divide kt");
        }
        blk_candidates.push_back(cfg.blk_k);
    } else {
        for (const std::uint32_t cand : {32U, 16U, 8U, 4U, 2U, 1U}) {
            if (geom.kt % cand == 0) {
                blk_candidates.push_back(cand);
            }
        }
    }
    std::vector<std::uint32_t> ring_candidates;
    if (cfg.ring_depth > 0) {
        if (cfg.ring_depth < 2 || cfg.ring_depth > 8) {
            throw std::invalid_argument("q8_code_matmul: ring_depth must be in [2, 8]");
        }
        ring_candidates.push_back(cfg.ring_depth);
    } else {
        ring_candidates = {4U, 3U};
    }

    Q8CodeMatmulPlan plan;
    bool found = false;
    for (const std::uint32_t bk : blk_candidates) {
        for (const std::uint32_t rd : ring_candidates) {
            DenseStreamConfig trial = ds_cfg;
            trial.blk_k = bk;
            trial.ring_depth = rd;
            DenseStreamPlan ds = plan_dense_stream(k, n, dev, trial, x_dtype, ttnn::DataType::BFLOAT8_B, out_dtype);
            const std::uint64_t code_ring = std::uint64_t{rd} * bk * kQ8CodeTileBytes;
            const std::uint64_t scale_ring = std::uint64_t{rd} * bk * detail::kQ8ScaleCbTileBytes;
            const std::uint64_t scratch = std::uint64_t{bk} * kQ8ScaleStripBytes;
            const std::uint64_t total = ds.cb_bytes + scale_ring + scratch;
            if (total <= dev.l1_available_bytes) {
                plan.dense = std::move(ds);
                plan.code_ring_bytes = code_ring;
                plan.scale_ring_bytes = scale_ring;
                plan.l1_bytes = total;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    if (!found) {
        throw std::invalid_argument("q8_code_matmul: circular buffers exceed available L1 on BankLocalNMajor");
    }
    plan.geometry = geom;
    return plan;
}

tt::tt_metal::MemoryConfig q8_code_weight_memory_config(const Q8CodeMatmulPlan& plan, ttnn::MeshDevice& dev) {
    return weight_memory_config(plan.dense, dev);
}

tt::tt_metal::MemoryConfig q8_code_scale_memory_config(const Q8CodeMatmulPlan& plan, ttnn::MeshDevice& dev) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::CoreCoord;
    using tt::tt_metal::CoreRange;
    using tt::tt_metal::CoreRangeSet;
    using tt::tt_metal::MemoryConfig;
    using tt::tt_metal::ShardOrientation;
    using tt::tt_metal::ShardSpec;
    using tt::tt_metal::TensorMemoryLayout;
    const CoreCoord dg = dev.dram_grid_size();
    const CoreRangeSet dram_grid(CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid, {plan.geometry.nt_per_bank, plan.geometry.kt * kQ8CodeTile}, ShardOrientation::ROW_MAJOR));
}

}  // namespace ttiom::ops
