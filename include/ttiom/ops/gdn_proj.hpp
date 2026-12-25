// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kMaxGdnProjBlocks = 8;

enum class GdnProjWeightLayout : std::uint8_t {
    DsKMajor,
    BankLocalNMajor,
    Interleaved,
};

struct GdnProjBlock {
    const ttnn::Tensor& weight;  // [K, N_w] TILE (ds WIDTH_SHARDED or INTERLEAVED) or BankLocalNMajor WIDTH_SHARDED
    std::uint32_t first_col;     // the weight's tile columns read: [first_col, first_col + cols)
    std::uint32_t cols;
    const ttnn::Tensor& out;    // preallocated [1, 1, 32, cols·32] TILE, bf16 or fp32, DRAM or L1 interleaved
    std::uint32_t in0_block_w;  // K tiles per accumulation block; 0: the op's choice
    std::optional<WeightFormat> weight_format = std::nullopt;  // inferred from weight dtype when unset
    const ttnn::Tensor* scales = nullptr;                      // required only for explicit Q8Code
    // Inferred from weight shape/memory_config when unambiguous; required when a WIDTH_SHARDED weight has
    // nt_per_bank == kt (matches both DsKMajor and BankLocalNMajor shapes).
    std::optional<GdnProjWeightLayout> weight_layout = std::nullopt;
    // Per-block MathFidelity override; defaults to the call's fidelity when unset.
    // All stream blocks must share one effective fidelity and all control blocks must share one.
    std::optional<tt::tt_metal::MathFidelity> fidelity = std::nullopt;
};

// Q8Code requires explicit BankLocalNMajor and HiFi4. Both tensors use WIDTH_SHARDED DRAM.
// Codes [..., nt_per_bank*32, banks*K] BFLOAT8_B TILE, scales [1,1,nt_per_bank,banks*K]
// UINT16 ROW_MAJOR binary16 words in (local n tile, bank, K tile, output lane) order.
// Pair matching contents at upload. This signature uses the full physical width (banks * nt_per_bank)
// for every BankLocalNMajor weight (plain or Q8Code), including prefix slices. Use the overload below
// for any padded BankLocalNMajor weight.
// Reads x ([1, 1, 32, K] bf16 TILE, DRAM or L1 interleaved) once and computes up to 8 projection blocks
// directly into their preallocated outputs in a single program-cached launch (zero device allocation).
// `m_live` in [1, 32] controls active decode rows (<= 4 uses compact live-face reads; default 32 reads full tiles).
void gdn_proj(
    const ttnn::Tensor& x,
    std::span<const GdnProjBlock> blocks,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t m_live = 32);

// For padded BankLocalNMajor weights (plain or Q8Code, even when projecting all logical columns) pass one logical
// tile width per block. Use zero for non-BankLocalNMajor blocks or to select the physical width (banks * nt_per_bank).
void gdn_proj(
    const ttnn::Tensor& x,
    std::span<const GdnProjBlock> blocks,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t m_live,
    std::span<const std::uint32_t> logical_tiles);

}  // namespace ttiom::ops
