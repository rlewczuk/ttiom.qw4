// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kMaxHeadTopkK = 64;
inline constexpr std::uint32_t kMaxHeadTopkChunks = 16;

enum class HeadTopkWeightLayout : std::uint8_t {
    DsKMajor,         // ds::Linear WIDTH_SHARDED DRAM: [K, banks * shard_n]
    BankLocalNMajor,  // OP-DENSE-STREAM WIDTH_SHARDED DRAM: [nt_per_bank * 32, banks * K]
};

struct HeadTopkConfig {
    std::optional<HeadTopkWeightLayout> weight_layout = std::nullopt;  // inferred from chunk shape when unset
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t m_live = 32;  // active decode rows in [1, 32]; <= 4 uses compact live-face fanout
    std::optional<WeightFormat> weight_format = std::nullopt;  // inferred from chunk dtype when unset
    std::uint32_t in0_block_w = 0;                             // 0 = auto (matches ds::plan for Exact DsKMajor)
    std::span<const ttnn::Tensor> scales{};                    // one per Q8Code chunk, empty otherwise
};

// x [1,1,32,K] bf16 TILE. chunks: lm_head's chunk tensors (one dtype: bf16, bfp8_b, or bfp4_b; WIDTH_SHARDED DRAM).
// Explicit Q8Code uses HiFi4 and BankLocalNMajor for all m_live modes. For B banks and L local N tiles,
// pair each BFLOAT8_B code chunk [32L,B*K] with a UINT16 ROW_MAJOR scale [1,1,L,B*K] at the same index.
// Both are ROW_MAJOR WIDTH_SHARDED in DRAM. Code tiles are standard untransposed 32x32 tiles.
// Each bank stores local N then K tiles, with 32 binary16 scales in output order per tile
// (pack_q8_0_bank_local). Pad chunks uniformly and trim with vocab.
// rows [32] u32 ROW_MAJOR: row r is reduced iff rows[r] != skip_row (ttiom/ops/row_write.hpp) and r < cfg.m_live.
// vocab: columns [0, vocab) count (<= the chunks' columns; less for a vocabulary prefix). k in [1, 64] and <= vocab.
// records [1,1,32,2+2k] u32 ROW_MAJOR: record r of each reduced row = {top-1 id, non-finite count,
// k x (fp32 bits, id)}; other records untouched. logits (optional): fp32 TILE [1,1,32,chunks*chunk], head.cpp's
// logits_ layout (chunk c at tile column c*chunk), so read_tile_rows and HeadReadback work on it unchanged.
void head_topk(
    const ttnn::Tensor& x,
    std::span<const ttnn::Tensor> chunks,
    const ttnn::Tensor& rows,
    std::uint32_t vocab,
    std::uint32_t k,
    const ttnn::Tensor& records,
    const std::optional<ttnn::Tensor>& logits = std::nullopt,
    const HeadTopkConfig& cfg = {});

}  // namespace ttiom::ops
