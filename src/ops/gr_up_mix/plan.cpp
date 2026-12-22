// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_up_mix/plan.hpp"

#include <cstdint>
#include <stdexcept>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;

}  // namespace

MemoryConfig gr_up_mix_output_l1_memory_config(const DenseStreamDeviceInfo& dev, ttnn::DataType dtype) {
    if (dtype != ttnn::DataType::BFLOAT16 && dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("gr_up_mix: output dtype must be BFLOAT16 or FLOAT32");
    }
    if (dev.banks != detail::kGrUpMixBanks) {
        throw std::invalid_argument("gr_up_mix: requires an 8-bank DRAM device");
    }
    const auto cores = select_cores(dev, DenseStreamPlacement::Direct16c, detail::kGrUpMixCoresPerBank);
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            detail::cores_to_range_set(cores),
            {detail::kGrUpMixTile, detail::kGrUpMixOutTilesPerCore * detail::kGrUpMixTile},
            ShardOrientation::ROW_MAJOR));
}

namespace detail {

GrUpMixPlan plan_gr_up_mix(
    const DenseStreamDeviceInfo& dev,
    const GrUpMixConfig& cfg,
    ttnn::DataType w_dtype,
    std::optional<ttnn::DataType> mirror_dtype,
    std::uint32_t m_tiles,
    std::optional<ttnn::Shape> scales) {
    if (m_tiles == 0) {
        throw std::invalid_argument("gr_up_mix: m_tiles must be >= 1");
    }
    if (dev.banks != kGrUpMixBanks) {
        throw std::invalid_argument("gr_up_mix: requires an 8-bank DRAM device");
    }
    if (!cfg.emit_bf16 && !cfg.emit_fp32) {
        throw std::invalid_argument("gr_up_mix: at least one of emit_bf16 or emit_fp32 must be true");
    }
    if (cfg.mirror_dram) {
        if (!mirror_dtype.has_value() ||
            (*mirror_dtype != ttnn::DataType::BFLOAT16 && *mirror_dtype != ttnn::DataType::FLOAT32)) {
            throw std::invalid_argument("gr_up_mix: mirror_dram requires BFLOAT16 or FLOAT32 mirror tensor");
        }
    }

    WeightFormat wfmt = WeightFormat::Bf16;
    if (cfg.weight_format.has_value()) {
        wfmt = *cfg.weight_format;
        if (wfmt == WeightFormat::Q8Code) {
            if (w_dtype != ttnn::DataType::BFLOAT8_B) {
                throw std::invalid_argument("gr_up_mix: WeightFormat::Q8Code requires BFLOAT8_B storage tiles");
            }
        } else if (weight_format_from_dtype(w_dtype) != wfmt) {
            throw std::invalid_argument("gr_up_mix: cfg.weight_format does not match w_up dtype");
        }
    } else {
        wfmt = weight_format_from_dtype(w_dtype);
    }

    if (wfmt == WeightFormat::Q8Code) {
        if (cfg.fidelity != tt::tt_metal::MathFidelity::HiFi4 || !scales ||
            *scales != ttnn::Shape({1, 1, kGrUpMixNtPerBank, kGrUpMixBanks * kGrUpMixK})) {
            throw std::invalid_argument("gr_up_mix: Q8Code requires HiFi4 and scales [1,1,32,2048]");
        }
    } else if (scales) {
        throw std::invalid_argument("gr_up_mix: scales require explicit Q8Code");
    }

    GrUpMixPlan p;
    p.m_tiles = m_tiles;
    p.weight_format = wfmt;
    p.fidelity = cfg.fidelity;
    p.emit_bf16 = cfg.emit_bf16;
    p.emit_fp32 = cfg.emit_fp32;
    p.mirror_dram = cfg.mirror_dram;
    p.pack_bf16 = cfg.emit_bf16 || (cfg.mirror_dram && *mirror_dtype == ttnn::DataType::BFLOAT16);
    p.pack_fp32 = cfg.emit_fp32 || (cfg.mirror_dram && *mirror_dtype == ttnn::DataType::FLOAT32);
    p.cores = select_cores(dev, DenseStreamPlacement::Direct16c, kGrUpMixCoresPerBank);

    const std::uint64_t fp32_tile = dense_stream_tile_bytes(ttnn::DataType::FLOAT32);
    const std::uint64_t bf16_tile = dense_stream_tile_bytes(ttnn::DataType::BFLOAT16);
    const std::uint64_t w_tile = dense_stream_weight_tile_bytes(wfmt);

    if (m_tiles > 1U) {
        const std::uint64_t cb_act = 2ULL * kGrUpMixKt * fp32_tile;
        const std::uint64_t cb_w = std::uint64_t{kGrUpMixNtPerCore} * kGrUpMixKt * w_tile;
        const std::uint64_t cb_xn = 2ULL * 16ULL * fp32_tile;
        const std::uint64_t cb_part = 8ULL * fp32_tile;
        const std::uint64_t cb_recv = 2ULL * kGrUpMixStreams * kGrUpMixOutTilesPerCore * fp32_tile;
        const std::uint64_t cb_out_bf16 = p.pack_bf16 ? (2ULL * kGrUpMixOutTilesPerCore * bf16_tile) : 0ULL;
        const std::uint64_t cb_out_fp32 = p.pack_fp32 ? (2ULL * kGrUpMixOutTilesPerCore * fp32_tile) : 0ULL;
        p.cb_bytes = cb_act + cb_w + cb_xn + cb_part + cb_recv + cb_out_bf16 + cb_out_fp32;
    } else {
        const std::uint64_t cb_act = std::uint64_t{kGrUpMixKt} * fp32_tile;
        const std::uint64_t cb_w = 4ULL * kGrUpMixBlkN * kGrUpMixKt * w_tile;
        const std::uint64_t cb_xn = 16ULL * fp32_tile;
        const std::uint64_t cb_part = 8ULL * fp32_tile;
        const std::uint64_t cb_recv = std::uint64_t{kGrUpMixStreams} * kGrUpMixOutTilesPerCore * fp32_tile;
        const std::uint64_t cb_live = 64ULL;
        const std::uint64_t cb_out_bf16 = p.pack_bf16 ? (std::uint64_t{kGrUpMixOutTilesPerCore} * bf16_tile) : 0ULL;
        const std::uint64_t cb_out_fp32 = p.pack_fp32 ? (std::uint64_t{kGrUpMixOutTilesPerCore} * fp32_tile) : 0ULL;

        p.cb_bytes = cb_act + cb_w + cb_xn + cb_part + cb_recv + cb_live + cb_out_bf16 + cb_out_fp32;
    }
    if (wfmt == WeightFormat::Q8Code) {
        p.cb_bytes += kGrRawBytes + kGrScaleTiles * fp32_tile;
    }
    if (p.cb_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("gr_up_mix: circular buffers exceed available L1");
    }

    p.core_bank.resize(kGrUpMixTotalCores);
    p.core_stream.resize(kGrUpMixTotalCores);
    p.core_n_start.resize(kGrUpMixTotalCores);
    p.core_n_end.resize(kGrUpMixTotalCores);
    p.core_u_start.resize(kGrUpMixTotalCores);
    p.core_out_u_start.resize(kGrUpMixTotalCores);

    for (std::uint32_t cid = 0; cid < kGrUpMixTotalCores; ++cid) {
        const std::uint32_t b = cid / kGrUpMixCoresPerBank;
        const std::uint32_t idx = cid % kGrUpMixCoresPerBank;
        const std::uint32_t ns = idx * kGrUpMixNtPerCore;
        p.core_bank[cid] = b;
        p.core_stream[cid] = b / 2;
        p.core_n_start[cid] = ns;
        p.core_n_end[cid] = ns + kGrUpMixNtPerCore;
        p.core_u_start[cid] = (b % 2) * kGrUpMixNtPerBank + ns;
        p.core_out_u_start[cid] = cid * kGrUpMixOutTilesPerCore;
    }

    return p;
}

}  // namespace detail

}  // namespace ttiom::ops
