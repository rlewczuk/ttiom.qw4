// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <ttnn/types.hpp>

#include "ttiom/ops/qsa_index_prep.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQsaIndexPrepRows = 32;
constexpr std::uint32_t kQsaIndexPrepHeads = 4;
constexpr std::uint32_t kQsaIndexPrepHeadDim = 128;
constexpr std::uint32_t kQsaIndexPrepHeadTiles = kQsaIndexPrepHeadDim / 32;                 // 4
constexpr std::uint32_t kQsaIndexPrepQWidth = kQsaIndexPrepHeads * kQsaIndexPrepHeadDim;    // 512
constexpr std::uint32_t kQsaIndexPrepQKWidth = kQsaIndexPrepQWidth + kQsaIndexPrepHeadDim;  // 640
constexpr std::uint32_t kQsaIndexPrepRopeDim = 64;
constexpr std::uint32_t kQsaIndexPrepRatio = 4;
constexpr std::uint32_t kQsaIndexPrepCores = 5;  // 4 Q cores + 1 K core

// Per-CB sizes in bytes (shared between plan budget computation and ProgramDescriptor CB setup).
struct QsaIndexPrepCbBytes {
    static constexpr std::uint32_t kFp32Tile = 4096U;
    static constexpr std::uint32_t kBf16Tile = 2048U;

    // Common CBs on all 5 cores.
    static constexpr std::uint32_t kW = 4U * kFp32Tile;
    static constexpr std::uint32_t kCosHi = 2U * kFp32Tile;
    static constexpr std::uint32_t kCosLo = 2U * kFp32Tile;
    static constexpr std::uint32_t kSinHi = 2U * kFp32Tile;
    static constexpr std::uint32_t kSinLo = 2U * kFp32Tile;
    static constexpr std::uint32_t kScale = kFp32Tile;
    static constexpr std::uint32_t kCtrl = 64U;
    static constexpr std::uint32_t kOut = 4U * kBf16Tile;

    // Q-only CBs.
    static constexpr std::uint32_t kQX = 4U * kFp32Tile;
    static constexpr std::uint32_t kQWRaw = 4U * kBf16Tile;
    static constexpr std::uint32_t kQPosScratch = 256U;
    static constexpr std::uint32_t kQRopeRaw = 16384U;
    static constexpr std::uint32_t kQLiveBrisc = 64U;

    // K-only CBs.
    static constexpr std::uint32_t kKX = 16U * kFp32Tile;
    static constexpr std::uint32_t kKMean = 4U * kFp32Tile;
    static constexpr std::uint32_t kKRawTiles = 4U * kFp32Tile;
    static constexpr std::uint32_t kKWRaw = 4U * kBf16Tile;
    static constexpr std::uint32_t kKRopeRaw = 16384U;
    static constexpr std::uint32_t kKMeta = 4096U;
    static constexpr std::uint32_t kKTailStaging = 65536U;
    static constexpr std::uint32_t kKTailHandoff = 16768U;
    static constexpr std::uint32_t kKPooledScratch = 4416U;

    static constexpr std::uint64_t common_total() {
        return std::uint64_t{kW} + kCosHi + kCosLo + kSinHi + kSinLo + kScale + kCtrl + kOut;
    }
    static constexpr std::uint64_t q_total(bool has_live_rows) {
        return common_total() + kQX + kQWRaw + kQPosScratch + kQRopeRaw + (has_live_rows ? kQLiveBrisc : 0U);
    }
    static constexpr std::uint64_t k_total() {
        return common_total() + kKX + kKMean + kKRawTiles + kKWRaw + kKRopeRaw + kKMeta + kKTailStaging +
               kKTailHandoff + kKPooledScratch;
    }
};

struct QsaTensorMeta {
    std::vector<std::uint32_t> shape;
    ttnn::DataType dtype = ttnn::DataType::INVALID;
    tt::tt_metal::Layout layout = tt::tt_metal::Layout::ROW_MAJOR;
    tt::tt_metal::BufferType buffer_type = tt::tt_metal::BufferType::DRAM;
    tt::tt_metal::TensorMemoryLayout memory_layout = tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
    std::uintptr_t device_id = 0;
    std::uintptr_t buffer_id = 0;
};

struct QsaIndexPrepInputMeta {
    QsaTensorMeta ix_qk;
    QsaTensorMeta ix_q_norm;
    QsaTensorMeta ix_k_norm;
    QsaTensorMeta cos_hi;
    QsaTensorMeta sin_hi;
    QsaTensorMeta cos_lo;
    QsaTensorMeta sin_lo;
    QsaTensorMeta positions;
    QsaTensorMeta pool_positions;
    QsaTensorMeta pool_sources;
    QsaTensorMeta pooled_rows;
    QsaTensorMeta tail_rows;
    QsaTensorMeta ix_q16_out;
    QsaTensorMeta tail_state;
    QsaTensorMeta pooled_state;
    std::optional<QsaTensorMeta> live_rows_table;
    std::uint32_t grid_x = 11;
    std::uint32_t grid_y = 10;
};

struct QsaIndexPrepPlan {
    float eps = 1e-6f;
    bool round_mean_bf16 = false;
    std::uint32_t q_norm_width = kQsaIndexPrepHeadDim;  // 128 or 512
    bool pool_sources_2d = false;                       // true for [32, 4], false for [128]
    bool has_live_rows = false;
    std::uint32_t seq_len = 0;          // S
    std::uint32_t tail_num_rows = 0;    // T * N
    std::uint32_t pooled_num_rows = 0;  // N * S / 4 + 32
    std::array<tt::tt_metal::CoreCoord, kQsaIndexPrepHeads> q_cores{};
    tt::tt_metal::CoreCoord k_core{};
    std::uint64_t q_cb_bytes = 0;
    std::uint64_t k_cb_bytes = 0;
};

// Validates all tensor contracts, aliasing, config, and compute grid, and produces the 5-core plan.
// Throws std::invalid_argument naming the offending parameter on any contract violation.
QsaIndexPrepPlan validate_qsa_index_prep(const QsaIndexPrepInputMeta& meta, const QsaIndexPrepConfig& cfg = {});

}  // namespace ttiom::ops::detail
