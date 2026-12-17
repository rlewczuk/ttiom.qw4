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
    std::optional<WeightFormat> weight_format = std::nullopt;  // inferred from weight dtype when unset; Q8Code hook
    const ttnn::Tensor* scales = nullptr;                      // reserved for WeightFormat::Q8Code
    // Inferred from weight shape/memory_config when unambiguous; required when a WIDTH_SHARDED weight has
    // nt_per_bank == kt (matches both DsKMajor and BankLocalNMajor shapes).
    std::optional<GdnProjWeightLayout> weight_layout = std::nullopt;
};

// Reads x ([1, 1, 32, K] bf16 TILE, DRAM or L1 interleaved) once and computes up to 8 projection blocks
// directly into their preallocated outputs in a single program-cached launch (zero device allocation).
// `m_live` in [1, 32] controls active decode rows (<= 4 uses compact live-face reads; default 32 reads full tiles).
void gdn_proj(
    const ttnn::Tensor& x,
    std::span<const GdnProjBlock> blocks,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t m_live = 32);

}  // namespace ttiom::ops
