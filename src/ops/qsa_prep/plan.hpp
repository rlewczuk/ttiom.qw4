// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <ttnn/types.hpp>

#include "ops/qsa_index_prep/plan.hpp"
#include "ttiom/ops/qsa_prep.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQsaPrepRows = 32;
constexpr std::uint32_t kQsaPrepQHeads = 16;
constexpr std::uint32_t kQsaPrepKvHeads = 2;
constexpr std::uint32_t kQsaPrepHeadDim = 256;
constexpr std::uint32_t kQsaPrepHeadTiles = kQsaPrepHeadDim / 32;             // 8
constexpr std::uint32_t kQsaPrepQWidth = kQsaPrepQHeads * kQsaPrepHeadDim;    // 4096
constexpr std::uint32_t kQsaPrepKvWidth = kQsaPrepKvHeads * kQsaPrepHeadDim;  // 512
constexpr std::uint32_t kQsaPrepRopeDim = 64;
constexpr std::uint32_t kQsaPrepRopeStartTile = 6;                                 // cols 192..255
constexpr std::uint32_t kQsaPrepKvRowsCount = kQsaPrepKvHeads * kQsaPrepRows;      // 64
constexpr std::uint32_t kQsaPrepCores = kQsaPrepQHeads + 2U * kQsaPrepKvHeads;     // 20 (16 Q + 2 K + 2 V)
constexpr std::uint32_t kQsaPrepMergedCores = kQsaPrepCores + kQsaIndexPrepCores;  // 25 (+ 4 IxQ + 1 IxK)

// Per-CB sizes in bytes (shared between plan budget computation and ProgramDescriptor CB setup).
struct QsaPrepCbBytes {
    static constexpr std::uint32_t kFp32Tile = 4096U;
    static constexpr std::uint32_t kBf16Tile = 2048U;
    static constexpr std::uint32_t kBfp8Tile = 1088U;
    static constexpr std::uint32_t kWRow0 = 576U;  // BF16 face 0 row 0 .. face 1 row 0, 64-B aligned

    // Q and K shared CBs (18 cores: 16 Q + 2 K).
    static constexpr std::uint32_t kX = kQsaPrepHeadTiles * kFp32Tile;  // 32,768
    static constexpr std::uint32_t kWRaw = kQsaPrepHeadTiles * kWRow0;  // 4,608
    static constexpr std::uint32_t kW = kQsaPrepHeadTiles * kFp32Tile;  // 32,768
    static constexpr std::uint32_t kCosHi = 2U * kFp32Tile;             // 8,192
    static constexpr std::uint32_t kCosLo = 2U * kFp32Tile;             // 8,192
    static constexpr std::uint32_t kSinHi = 2U * kFp32Tile;             // 8,192
    static constexpr std::uint32_t kSinLo = 2U * kFp32Tile;             // 8,192
    static constexpr std::uint32_t kScale = kFp32Tile;                  // 4,096
    static constexpr std::uint32_t kCtrl = 64U;
    static constexpr std::uint32_t kPosScratch = 256U;  // 64 B live + 128 B pos (+ pad)
    static constexpr std::uint32_t kRopeRaw = 16384U;   // 4 * 32 * 128 B

    // Q-only CBs.
    static constexpr std::uint32_t kQOut = kQsaPrepHeadTiles * kFp32Tile;  // 32,768
    static constexpr std::uint32_t kQLiveBrisc = 64U;

    // K-only and V-only CBs.
    static constexpr std::uint32_t kKvIn = kQsaPrepHeadTiles * kBf16Tile;                    // 16,384
    static constexpr std::uint32_t kKvScratch = 64U + 256U + kQsaPrepHeadTiles * kBfp8Tile;  // 9,024
    static constexpr std::uint32_t kVLive = 64U;

    static constexpr std::uint64_t qk_common_total() {
        return std::uint64_t{kX} + kWRaw + kW + kCosHi + kCosLo + kSinHi + kSinLo + kScale + kCtrl + kPosScratch +
               kRopeRaw;
    }
    static constexpr std::uint64_t q_total(bool has_live_rows) {
        return qk_common_total() + kQOut + (has_live_rows ? kQLiveBrisc : 0U);
    }
    static constexpr std::uint64_t k_total() { return qk_common_total() + kKvIn + kKvScratch; }
    static constexpr std::uint64_t v_total(bool has_live_rows) {
        return std::uint64_t{kKvIn} + kKvScratch + (has_live_rows ? kVLive : 0U);
    }
};

struct QsaPrepTensorMeta {
    std::vector<std::uint32_t> shape;
    ttnn::DataType dtype = ttnn::DataType::INVALID;
    tt::tt_metal::Layout layout = tt::tt_metal::Layout::ROW_MAJOR;
    tt::tt_metal::BufferType buffer_type = tt::tt_metal::BufferType::DRAM;
    tt::tt_metal::TensorMemoryLayout memory_layout = tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
    std::uintptr_t device_id = 0;
    std::uintptr_t buffer_id = 0;
};

struct QsaPrepIndexInputMeta {
    QsaPrepTensorMeta ix_qk;
    QsaPrepTensorMeta ix_q_norm;
    QsaPrepTensorMeta ix_k_norm;
    QsaPrepTensorMeta pool_positions;
    QsaPrepTensorMeta pool_sources;
    QsaPrepTensorMeta pooled_rows;
    QsaPrepTensorMeta tail_rows;
    QsaPrepTensorMeta ix_q16_out;
    QsaPrepTensorMeta tail_state;
    QsaPrepTensorMeta pooled_state;
    bool round_mean_bf16 = false;
};

struct QsaPrepInputMeta {
    QsaPrepTensorMeta q;
    QsaPrepTensorMeta k;
    QsaPrepTensorMeta v;
    QsaPrepTensorMeta q_norm;
    QsaPrepTensorMeta k_norm;
    QsaPrepTensorMeta cos_hi;
    QsaPrepTensorMeta sin_hi;
    QsaPrepTensorMeta cos_lo;
    QsaPrepTensorMeta sin_lo;
    QsaPrepTensorMeta positions;
    QsaPrepTensorMeta kv_rows;
    QsaPrepTensorMeta q_out;
    QsaPrepTensorMeta k_state;
    QsaPrepTensorMeta v_state;
    std::optional<QsaPrepTensorMeta> live_rows_table;
    std::optional<QsaPrepIndexInputMeta> index;
    std::uint32_t grid_x = 11;
    std::uint32_t grid_y = 10;
};

struct QsaPrepPlan {
    float eps = 1e-6f;
    bool q_norm_replicated = false;
    bool k_norm_replicated = false;
    bool has_live_rows = false;
    std::uint32_t seq_len = 0;
    std::uint32_t total_kv_rows = 0;
    std::array<tt::tt_metal::CoreCoord, kQsaPrepQHeads> q_cores{};
    std::array<tt::tt_metal::CoreCoord, kQsaPrepKvHeads> k_cores{};
    std::array<tt::tt_metal::CoreCoord, kQsaPrepKvHeads> v_cores{};
    std::uint64_t q_cb_bytes = 0;
    std::uint64_t k_cb_bytes = 0;
    std::uint64_t v_cb_bytes = 0;
    std::optional<QsaIndexPrepPlan> index;
};

// Validates all tensor contracts, aliasing, config, and compute grid, and produces the 20-core plan.
// Throws std::invalid_argument naming the offending parameter on any contract violation.
QsaPrepPlan validate_qsa_prep(const QsaPrepInputMeta& meta, const QsaPrepConfig& cfg = {});

}  // namespace ttiom::ops::detail
