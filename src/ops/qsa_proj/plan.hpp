// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "ttiom/ops/qsa_proj.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQsaProjTile = 32;
constexpr std::uint32_t kQsaProjK = 2048;
constexpr std::uint32_t kQsaProjKt = kQsaProjK / kQsaProjTile;  // 64
constexpr std::uint32_t kQsaProjQGateN = 8192;
constexpr std::uint32_t kQsaProjQGateNt = kQsaProjQGateN / kQsaProjTile;  // 256
constexpr std::uint32_t kQsaProjHalfQGateN = 4096;
constexpr std::uint32_t kQsaProjHalfQGateNt = kQsaProjHalfQGateN / kQsaProjTile;  // 128
constexpr std::uint32_t kQsaProjKN = 512;
constexpr std::uint32_t kQsaProjKNt = kQsaProjKN / kQsaProjTile;  // 16
constexpr std::uint32_t kQsaProjVN = 512;
constexpr std::uint32_t kQsaProjVNt = kQsaProjVN / kQsaProjTile;  // 16
constexpr std::uint32_t kQsaProjIndexQKN = 640;
constexpr std::uint32_t kQsaProjIndexQKNt = kQsaProjIndexQKN / kQsaProjTile;  // 20
constexpr std::uint32_t kQsaProjNumBlocks = 4;
constexpr std::uint32_t kQsaProjBanks = 8;
constexpr std::uint32_t kQsaProjDecodeCoresPerBank = 2;
constexpr std::uint32_t kQsaProjDecodeCores = kQsaProjBanks * kQsaProjDecodeCoresPerBank;  // 16

constexpr std::uint32_t kQsaProjPrefillMaxGridC = 11;
constexpr std::uint32_t kQsaProjPrefillDefaultBlkK = 16;
constexpr std::uint32_t kQsaProjPrefillMaxCw = 2;

std::uint32_t qsa_proj_kind_index(QsaProjKind kind);
const char* qsa_proj_kind_name(QsaProjKind kind);
std::uint32_t qsa_proj_expected_n(QsaProjKind kind);
std::uint32_t qsa_proj_expected_nt(QsaProjKind kind);

// Direct QGate writeback split: given QGate tile column t in [0, 256), returns (is_gate, dst_col_tile in [0, 128)).
constexpr std::pair<bool, std::uint32_t> qsa_proj_qgate_split(std::uint32_t t) {
    const std::uint32_t head = t >> 4U;
    const std::uint32_t local = t & 15U;
    return {local >= 8U, (head << 3U) | (local & 7U)};
}

// Bank-local N-major address mapping: given global column n in [0, nt) and banks, returns (bank_id, n_local).
std::pair<std::uint32_t, std::uint32_t> qsa_proj_nmajor_bank_col(
    std::uint32_t n, std::uint32_t nt, std::uint32_t banks);

// Host-only memory config helper matching qsa_proj_weight_memory_config without requiring a live MeshDevice.
tt::tt_metal::MemoryConfig qsa_proj_weight_memory_config_from_info(
    QsaProjKind kind,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const QsaProjConfig& cfg = {});

struct QsaProjBlockInput {
    QsaProjKind kind = QsaProjKind::QGate;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> weight_format = std::nullopt;
    const tt::tt_metal::TensorSpec* scales = nullptr;
    tt::tt_metal::CoreCoord dram_grid{8, 1};
};

struct QsaProjBlockSpec {
    QsaProjKind kind = QsaProjKind::QGate;
    WeightFormat weight_format = WeightFormat::Bf16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t n = 0;
    std::uint32_t nt = 0;
    std::uint32_t nt_per_bank = 0;
};

struct QsaProjDecodePlan {
    std::uint32_t banks = kQsaProjBanks;
    std::uint32_t cores_per_bank = kQsaProjDecodeCoresPerBank;
    std::uint32_t total_cores = kQsaProjDecodeCores;
    std::uint32_t kt = kQsaProjKt;
    std::uint32_t blk_k = 0;
    std::uint32_t ring_depth = 0;
    std::uint32_t chunks_per_n = 0;
    ttnn::DataType x_dtype = ttnn::DataType::FLOAT32;
    bool has_live_rows = false;
    bool has_bf16 = false;
    bool has_bfp8 = false;
    bool has_q8 = false;
    bool has_bfp4 = false;
    std::uint64_t cb_bytes = 0;
    std::array<QsaProjBlockSpec, kQsaProjNumBlocks> blocks;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::array<std::vector<std::uint32_t>, kQsaProjNumBlocks> core_n_start;
    std::array<std::vector<std::uint32_t>, kQsaProjNumBlocks> core_n_end;
    std::array<std::vector<std::uint32_t>, kQsaProjNumBlocks> core_out_tile_base;
};

struct QsaProjPrefillPlan {
    std::uint32_t m_tiles = 0;
    std::uint32_t grid_r = 0;
    std::uint32_t grid_c = 0;
    std::uint32_t max_rh = 0;
    std::uint32_t num_m_passes = 0;
    std::uint32_t blk_k = 0;
    std::uint32_t max_cw = kQsaProjPrefillMaxCw;
    std::uint32_t kt = kQsaProjKt;
    ttnn::DataType x_dtype = ttnn::DataType::FLOAT32;
    bool has_bf16 = false;
    bool has_bfp8 = false;
    bool has_q8 = false;
    bool has_bfp4 = false;
    std::uint64_t cb_bytes = 0;
    std::array<QsaProjBlockSpec, kQsaProjNumBlocks> blocks;
    std::array<std::vector<std::uint32_t>, kQsaProjNumBlocks> col_n_start;
    std::array<std::vector<std::uint32_t>, kQsaProjNumBlocks> col_n_end;
};

QsaProjDecodePlan plan_qsa_proj_decode(
    const DenseStreamDeviceInfo& dev,
    const QsaProjConfig& cfg,
    ttnn::DataType x_dtype,
    std::span<const QsaProjBlockInput> blocks,
    bool has_live_rows = false);

QsaProjPrefillPlan plan_qsa_proj_prefill(
    std::uint32_t m_tiles,
    const DenseStreamDeviceInfo& dev,
    const QsaProjConfig& cfg,
    ttnn::DataType x_dtype,
    std::span<const QsaProjBlockInput> blocks);

}  // namespace ttiom::ops::detail
