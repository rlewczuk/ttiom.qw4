// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "ops/qsa_attention/partition.hpp"

// Host-side model of qsa_attention_groups's on-device group/tail expansion, within-chunk BFP8_b source-tile
// deduplication, and live_rows_table active-row gating (src/ops/qsa_attention/kernels/dataflow_groups.cpp).
namespace ttiom::ops::detail {

inline constexpr std::uint32_t kQsaGroupsSkip = 0xFFFF'FFFFU;
inline constexpr std::uint32_t kQsaBfp8LowSliceBytes = 576U;
inline constexpr std::uint32_t kQsaBfp8FullTileBytes = 1088U;

// One 32-token chunk within a piece: up to 8 full 4-token groups plus an optional 1..3-token tail.
struct QsaGroupChunk {
    std::array<std::uint32_t, 8> groups{};
    std::uint32_t n_full = 0;
    bool has_tail = false;
    std::uint32_t tail_blk = 0;
    std::uint32_t tail_cnt = 0;  // 0 when !has_tail, else 1..3

    std::uint32_t slots() const { return n_full + (has_tail ? 1U : 0U); }
    std::uint32_t entries() const { return (4U * n_full) + (has_tail ? tail_cnt : 0U); }
    bool operator==(const QsaGroupChunk&) const = default;
};

// One piece of up to piece_entries tokens sliced from picks[r, ·] and list_tails[r, 0..1].
struct QsaGroupPiece {
    std::uint32_t piece_index = 0;
    std::uint32_t group_offset = 0;  // first group index in picks[r, ·]
    std::uint32_t n_groups = 0;      // full 4-token groups in this piece
    std::uint32_t tail_blk = 0;
    std::uint32_t tail_cnt = 0;  // 1..3 if the row's tail lands in this piece, else 0
    std::vector<QsaGroupChunk> chunks{};

    std::uint32_t entries() const { return (4U * n_groups) + tail_cnt; }
};

// Full group/tail-to-piece plan for one row r.
struct QsaGroupRowPlan {
    std::uint32_t n_groups = 0;  // valid groups before the first kQsaGroupsSkip
    std::uint32_t tail_blk = 0;
    std::uint32_t tail_cnt = 0;  // clamped to <= 3
    std::uint32_t n_entries = 0;
    std::vector<QsaGroupPiece> pieces{};
};

// Slice one row's picks and tail into pieces and 32-token chunks in qsa_index_list's exact order.
// Throws std::invalid_argument if piece_entries is 0 or not a multiple of 32.
QsaGroupRowPlan qsa_groups_row_plan(
    std::span<const std::uint32_t> picks_row,
    std::uint32_t tail_blk,
    std::uint32_t tail_cnt,
    std::uint32_t piece_entries = kQsaPieceEntries);

// One active slot inside a 32-token chunk mapped to its multi-Session KV source tile and 4-row sub-block.
struct QsaGroupSlot {
    std::uint32_t unit = 0;          // Session index u = b4 / (S / 4)
    std::uint32_t tile_row = 0;      // rt = ((2 * u + kv_head) * (S / 32)) + ((b4 mod (S / 4)) >> 3)
    std::uint32_t sub = 0;           // 4-row sub-block in 0..7 within the 32-row tile
    std::uint32_t n_rows = 0;        // 4 for full group, 1..3 for tail
    std::uint32_t unique_index = 0;  // index into QsaChunkDedupe::unique_tiles
    bool operator==(const QsaGroupSlot&) const = default;
};

// One deduplicated 32-row BFP8_b source tile read for a chunk.
struct QsaUniqueTile {
    std::uint32_t unit = 0;
    std::uint32_t tile_row = 0;
    std::uint32_t ref_count = 0;
    bool needs_hi = false;  // true if any slot uses sub >= 4 (1,088 B), false if all sub < 4 (576 B)

    std::uint32_t read_bytes() const { return needs_hi ? kQsaBfp8FullTileBytes : kQsaBfp8LowSliceBytes; }
    bool operator==(const QsaUniqueTile&) const = default;
};

// Deduplication and fast-path classification of one 32-token chunk.
struct QsaChunkDedupe {
    std::vector<QsaGroupSlot> slots{};
    std::vector<QsaUniqueTile> unique_tiles{};
    bool identity_tile = false;  // 8 full groups with sub = 0..7 from one source tile (zero-copy direct read)
    std::uint32_t total_entries = 0;
};

// Map and deduplicate the active slots of a chunk for KV head kv_head in {0, 1} and sequence length seq (a positive
// multiple of 32). Throws std::invalid_argument on invalid kv_head, seq, or chunk counts.
QsaChunkDedupe qsa_groups_chunk_dedupe(const QsaGroupChunk& chunk, std::uint32_t kv_head, std::uint32_t seq);

// Active row count gated by optional live_rows_table value: min(*live_rows, rows) when present, else rows.
std::uint32_t qsa_groups_active_rows(std::uint32_t rows, std::optional<std::uint32_t> live_rows);

// Host model of core `core`'s row-gated task list when live_rows_table is optionally supplied.
// Rows r >= qsa_groups_active_rows(partition.rows, live_rows) emit no tasks (their n_per_row[r] entries are ignored);
// rows r < active_rows emit the exact same tasks and static publication order as qsa_core_tasks.
// Throws std::invalid_argument when n_per_row.size() != partition.rows, core >= partition.cores, or any active row's
// n > partition.list_len.
std::vector<QsaTask> qsa_groups_core_tasks(
    const QsaPartition& partition,
    std::uint32_t core,
    std::span<const std::uint32_t> n_per_row,
    std::optional<std::uint32_t> live_rows = std::nullopt);

}  // namespace ttiom::ops::detail
