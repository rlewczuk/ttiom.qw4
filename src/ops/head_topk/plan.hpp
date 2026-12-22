// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/types.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/head_topk.hpp"

namespace ttiom::ops::detail {

struct HeadTopkPlanSpec {
    std::uint32_t k_dim = 0;
    std::uint32_t num_chunks = 0;
    std::uint32_t chunk_tiles = 0;
    std::uint32_t shard_n_tiles = 0;
    std::uint32_t vocab = 0;
    std::uint32_t topk = 1;
    std::uint32_t m_live = 32;
    std::uint32_t in0_block_w = 0;  // 0 = auto
    HeadTopkWeightLayout layout = HeadTopkWeightLayout::DsKMajor;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    std::optional<WeightFormat> weight_format = std::nullopt;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool has_logits = false;
    std::size_t scale_count = 0;
};

struct HeadTopkCoreChunk {
    std::uint32_t chunk_idx = 0;
    std::uint32_t bank_id = 0;
    std::uint32_t local_col_start = 0;
    std::uint32_t col_count = 0;
    std::uint32_t global_tile_base = 0;
};

struct HeadTopkPlan {
    std::uint32_t k_dim = 0;
    std::uint32_t kt = 0;
    std::uint32_t banks = 0;
    std::uint32_t num_chunks = 0;
    std::uint32_t chunk_tiles = 0;
    std::uint32_t shard_n_tiles = 0;
    std::uint32_t vocab = 0;
    std::uint32_t vocab_tiles = 0;
    std::uint32_t topk = 1;
    std::uint32_t m_live = 32;
    std::uint32_t in0_block_w = 0;
    HeadTopkWeightLayout layout = HeadTopkWeightLayout::DsKMajor;
    WeightFormat weight_format = WeightFormat::Bf16;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool has_logits = false;

    std::uint32_t ds_pass_w = 8;
    std::uint32_t ds_blk_k = 4;
    std::uint32_t nm_blk_k = 32;
    std::uint32_t ring_depth = 3;

    // 64-byte-aligned L1 buffer geometry for BRISC local state, merge scratch, and output staging.
    std::uint32_t local_rec_bytes = 0;
    std::uint32_t local_rec_stride = 0;
    std::uint32_t out_rec_bytes = 0;
    std::uint32_t out_rec_stride = 0;
    std::uint32_t cb_local_bytes = 0;
    std::uint32_t cb_merge_bytes = 0;
    std::uint64_t total_cb_bytes = 0;

    std::vector<tt::tt_metal::CoreCoord> cores;         // Direct16c workers (banks * 2)
    std::vector<tt::tt_metal::CoreCoord> helper_cores;  // 1 adjacent scan helper per worker (for > 8 active rows)
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_k_start;
    std::vector<std::vector<HeadTopkCoreChunk>> core_chunks;
};

HeadTopkPlan plan_head_topk(const HeadTopkPlanSpec& spec, const DenseStreamDeviceInfo& dev);

// ---- Host-testable ordering, argmax, scan, and merge helpers (mirroring BRISC kernel) ------------------------------

constexpr std::uint32_t kHeadTopkInvalidId = 0xFFFF'FFFFu;

// Raw IEEE-754 float32 bits -> ordered uint32 key.
// All finite floats map to [0x00800000, 0xFF7FFFFF]; non-finites map outside that range so
// `(ordered_f32_key(u) - 0x00800000u) >= 0xFF000000u` iff `u` is NaN or +/-inf.
constexpr std::uint32_t ordered_f32_key(std::uint32_t u) noexcept {
    const std::uint32_t mask = static_cast<std::uint32_t>(static_cast<std::int32_t>(u) >> 31) | 0x8000'0000u;
    return u ^ mask;
}

// Canonicalizes -0.0f (0x80000000) to +0.0f's key (0x80000000) so -0.0 and +0.0 tie by column id.
constexpr std::uint32_t canonical_f32_key(std::uint32_t u) noexcept {
    return (u == 0x8000'0000u) ? 0x8000'0000u : ordered_f32_key(u);
}

constexpr bool is_nonfinite_f32(std::uint32_t u) noexcept { return (u & 0x7F80'0000u) == 0x7F80'0000u; }

// Matches tt-metal's argmax_float32_greater (argmax_common.hpp:120-128):
//   - a NaN outranks every number;
//   - a NaN already held is never displaced (so the first NaN's index wins);
//   - +0.0 compares equal to -0.0 (so the lower index wins).
bool argmax_f32_greater(std::uint32_t a, std::uint32_t b) noexcept;

struct HeadTopkCandidate {
    std::uint32_t bits = 0;
    std::uint32_t id = 0;
    bool operator==(const HeadTopkCandidate&) const = default;
};

struct HeadTopkLocalRecord {
    std::uint32_t top1_bits = 0;
    std::uint32_t top1_id = kHeadTopkInvalidId;
    std::uint32_t nonfinite_count = 0;
    std::vector<HeadTopkCandidate> cands;
};

struct HeadTopkMergedRecord {
    std::uint32_t top1_id = kHeadTopkInvalidId;
    std::uint32_t nonfinite_count = 0;
    std::vector<HeadTopkCandidate> cands;
};

// Scans strictly ascending `(fp32_bits[i], col_ids[i])` using the kernel's fast-reject + slow-path logic.
HeadTopkLocalRecord scan_head_topk_local(
    std::span<const std::uint32_t> fp32_bits, std::span<const std::uint32_t> col_ids, std::uint32_t k);

// Merges worker local records into one final record matching spec.md § Semantics.
HeadTopkMergedRecord merge_head_topk_records(std::span<const HeadTopkLocalRecord> locals, std::uint32_t k);

}  // namespace ttiom::ops::detail
