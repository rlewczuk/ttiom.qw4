// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttiom/ops/gr_up_mix.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kGrUpMixTile = 32;
constexpr std::uint32_t kGrUpMixK = 256;
constexpr std::uint32_t kGrUpMixKt = kGrUpMixK / kGrUpMixTile;  // 8
constexpr std::uint32_t kGrUpMixStreams = 4;
constexpr std::uint32_t kGrUpMixOutCols = 2048;
constexpr std::uint32_t kGrUpMixOutTiles = kGrUpMixOutCols / kGrUpMixTile;  // 64
constexpr std::uint32_t kGrUpMixN = kGrUpMixStreams * kGrUpMixOutCols;      // 8192
constexpr std::uint32_t kGrUpMixNt = kGrUpMixN / kGrUpMixTile;              // 256
constexpr std::uint32_t kGrUpMixBanks = 8;
constexpr std::uint32_t kGrUpMixCoresPerBank = 2;
constexpr std::uint32_t kGrUpMixTotalCores = kGrUpMixBanks * kGrUpMixCoresPerBank;        // 16
constexpr std::uint32_t kGrUpMixNtPerBank = kGrUpMixNt / kGrUpMixBanks;                   // 32
constexpr std::uint32_t kGrUpMixNtPerCore = kGrUpMixNtPerBank / kGrUpMixCoresPerBank;     // 16
constexpr std::uint32_t kGrUpMixOutTilesPerCore = kGrUpMixOutTiles / kGrUpMixTotalCores;  // 4
constexpr std::uint32_t kGrUpMixBlkN = 2;
constexpr std::uint32_t kGrScaleTiles = 2 * kGrUpMixBlkN * kGrUpMixKt;
constexpr std::uint32_t kGrRawBytes = kGrUpMixNtPerCore * kGrUpMixKt * 64;

struct GrUpMixPlan {
    std::uint32_t banks = kGrUpMixBanks;
    std::uint32_t cores_per_bank = kGrUpMixCoresPerBank;
    std::uint32_t total_cores = kGrUpMixTotalCores;
    std::uint32_t kt = kGrUpMixKt;
    std::uint32_t nt = kGrUpMixNt;
    std::uint32_t nt_per_bank = kGrUpMixNtPerBank;
    std::uint32_t nt_per_core = kGrUpMixNtPerCore;
    std::uint32_t out_tiles_per_core = kGrUpMixOutTilesPerCore;
    std::uint32_t blk_n = kGrUpMixBlkN;
    std::uint32_t m_tiles = 1;
    WeightFormat weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool emit_bf16 = true;
    bool emit_fp32 = false;
    bool mirror_dram = false;
    bool pack_bf16 = true;
    bool pack_fp32 = false;
    std::uint64_t cb_bytes = 0;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_stream;
    std::vector<std::uint32_t> core_n_start;
    std::vector<std::uint32_t> core_n_end;
    std::vector<std::uint32_t> core_u_start;
    std::vector<std::uint32_t> core_out_u_start;
};

GrUpMixPlan plan_gr_up_mix(
    const DenseStreamDeviceInfo& dev,
    const GrUpMixConfig& cfg,
    ttnn::DataType w_dtype,
    std::optional<ttnn::DataType> mirror_dtype = std::nullopt,
    std::uint32_t m_tiles = 1,
    std::optional<ttnn::Shape> scales = std::nullopt);

}  // namespace ttiom::ops::detail
