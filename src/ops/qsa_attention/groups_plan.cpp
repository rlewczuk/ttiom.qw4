// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_attention/groups_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

namespace {

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) { return (a / b) + ((a % b) != 0U ? 1U : 0U); }

}  // namespace

QsaGroupRowPlan qsa_groups_row_plan(
    std::span<const std::uint32_t> picks_row,
    std::uint32_t tail_blk,
    std::uint32_t tail_cnt,
    std::uint32_t piece_entries) {
    if (piece_entries == 0U || (piece_entries % 32U) != 0U) {
        throw std::invalid_argument(
            "qsa_attention_groups: piece_entries = " + std::to_string(piece_entries) +
            " is not a positive multiple of 32");
    }
    std::uint32_t n_groups = 0;
    while (n_groups < picks_row.size() && picks_row[n_groups] != kQsaGroupsSkip) {
        ++n_groups;
    }
    const std::uint32_t tc = std::min(tail_cnt, 3U);
    const std::uint64_t total_entries = (std::uint64_t{4U} * n_groups) + tc;
    if (total_entries > 0xFFFF'FFFFULL) {
        throw std::invalid_argument("qsa_attention_groups: row entry count overflows uint32_t");
    }
    const auto n_entries = static_cast<std::uint32_t>(total_entries);
    const std::uint32_t piece_groups = piece_entries / 4U;
    const std::uint32_t m_pieces = ceil_div(n_entries, piece_entries);

    QsaGroupRowPlan plan{
        .n_groups = n_groups,
        .tail_blk = tail_blk,
        .tail_cnt = tc,
        .n_entries = n_entries,
        .pieces = {},
    };
    plan.pieces.reserve(m_pieces);

    for (std::uint32_t j = 0; j < m_pieces; ++j) {
        const std::uint32_t g0 = j * piece_groups;
        const std::uint32_t g1 = g0 + piece_groups;
        const std::uint32_t n_pg = n_groups > g0 ? std::min(n_groups - g0, piece_groups) : 0U;
        const std::uint32_t tc_p = (tc > 0U && n_groups >= g0 && n_groups < g1) ? tc : 0U;
        const std::uint32_t cnt = (4U * n_pg) + tc_p;
        const std::uint32_t n_chunks = ceil_div(cnt, 32U);

        QsaGroupPiece piece{
            .piece_index = j,
            .group_offset = g0,
            .n_groups = n_pg,
            .tail_blk = tail_blk,
            .tail_cnt = tc_p,
            .chunks = {},
        };
        piece.chunks.reserve(n_chunks);

        for (std::uint32_t c = 0; c < n_chunks; ++c) {
            const std::uint32_t g_off = c * 8U;
            const std::uint32_t n_full = n_pg > g_off ? std::min(n_pg - g_off, 8U) : 0U;
            const bool has_tail = (tc_p > 0U) && (n_full < 8U) && (g_off + n_full == n_pg);
            QsaGroupChunk chunk{
                .groups = {},
                .n_full = n_full,
                .has_tail = has_tail,
                .tail_blk = has_tail ? tail_blk : 0U,
                .tail_cnt = has_tail ? tc_p : 0U,
            };
            for (std::uint32_t s = 0; s < n_full; ++s) {
                chunk.groups[s] = picks_row[g0 + g_off + s];
            }
            piece.chunks.push_back(chunk);
        }
        plan.pieces.push_back(std::move(piece));
    }
    return plan;
}

QsaChunkDedupe qsa_groups_chunk_dedupe(const QsaGroupChunk& chunk, std::uint32_t kv_head, std::uint32_t seq) {
    if (kv_head >= 2U) {
        throw std::invalid_argument("qsa_attention_groups: kv_head = " + std::to_string(kv_head) + " is not in {0, 1}");
    }
    if (seq == 0U || (seq % 32U) != 0U) {
        throw std::invalid_argument(
            "qsa_attention_groups: seq = " + std::to_string(seq) + " is not a positive multiple of 32");
    }
    if (chunk.n_full > 8U) {
        throw std::invalid_argument("qsa_attention_groups: chunk n_full = " + std::to_string(chunk.n_full) + " > 8");
    }
    if (chunk.has_tail && (chunk.n_full >= 8U || chunk.tail_cnt == 0U || chunk.tail_cnt > 3U)) {
        throw std::invalid_argument("qsa_attention_groups: invalid chunk tail parameters");
    }

    const std::uint32_t seq_groups = seq / 4U;
    const std::uint32_t row_tiles = seq / 32U;
    const std::uint32_t n_slots = chunk.slots();

    QsaChunkDedupe out;
    out.total_entries = chunk.entries();
    out.slots.reserve(n_slots);

    for (std::uint32_t s = 0; s < n_slots; ++s) {
        const bool is_tail = (s == chunk.n_full);
        const std::uint32_t b4 = is_tail ? chunk.tail_blk : chunk.groups[s];
        const std::uint32_t u = b4 / seq_groups;
        const std::uint32_t sq_g = b4 - (u * seq_groups);
        const std::uint32_t tile_row = (((u * 2U) + kv_head) * row_tiles) + (sq_g >> 3U);
        const std::uint32_t sub = sq_g & 7U;
        const std::uint32_t n_rows = is_tail ? chunk.tail_cnt : 4U;

        std::uint32_t found = static_cast<std::uint32_t>(out.unique_tiles.size());
        for (std::uint32_t ui = 0; ui < out.unique_tiles.size(); ++ui) {
            if (out.unique_tiles[ui].tile_row == tile_row) {
                found = ui;
                break;
            }
        }
        if (found == out.unique_tiles.size()) {
            out.unique_tiles.push_back({.unit = u, .tile_row = tile_row, .ref_count = 1U, .needs_hi = sub >= 4U});
        } else {
            ++out.unique_tiles[found].ref_count;
            if (sub >= 4U) {
                out.unique_tiles[found].needs_hi = true;
            }
        }
        out.slots.push_back({.unit = u, .tile_row = tile_row, .sub = sub, .n_rows = n_rows, .unique_index = found});
    }

    if (chunk.n_full == 8U && !chunk.has_tail) {
        const std::uint32_t tr0 = out.slots[0].tile_row;
        bool identity = (out.slots[0].sub == 0U);
        for (std::uint32_t s = 1; s < 8U && identity; ++s) {
            if (out.slots[s].tile_row != tr0 || out.slots[s].sub != s) {
                identity = false;
            }
        }
        out.identity_tile = identity;
    }
    return out;
}

std::uint32_t qsa_groups_active_rows(std::uint32_t rows, std::optional<std::uint32_t> live_rows) {
    return live_rows.has_value() ? std::min(*live_rows, rows) : rows;
}

std::vector<QsaTask> qsa_groups_core_tasks(
    const QsaPartition& partition,
    std::uint32_t core,
    std::span<const std::uint32_t> n_per_row,
    std::optional<std::uint32_t> live_rows) {
    if (n_per_row.size() != partition.rows) {
        throw std::invalid_argument(
            "qsa_attention_groups: " + std::to_string(n_per_row.size()) +
            " n values for R = " + std::to_string(partition.rows));
    }
    const std::uint32_t active = qsa_groups_active_rows(partition.rows, live_rows);
    std::vector<std::uint32_t> gated(partition.rows, 0U);
    for (std::uint32_t r = 0; r < active; ++r) {
        gated[r] = n_per_row[r];
    }
    std::vector<QsaTask> tasks = qsa_core_tasks(partition, core, gated);
    std::erase_if(tasks, [active](const QsaTask& t) { return t.row >= active; });
    return tasks;
}

}  // namespace ttiom::ops::detail
