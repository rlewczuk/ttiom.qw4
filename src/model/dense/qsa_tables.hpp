// SPDX-License-Identifier: Apache-2.0

// QSA's host tables: the Backbone layer → QSA index mapping, S, and one step's tables, as
// QSA's ops read them (ops::write_tile_rows, ops::write_rows, indexer_score_dsa, topk_large_indices,
// ops::qsa_index_list). They hold all of QSA's indexing into QsaState's layout. Host only.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/dense/step.hpp"

namespace ttiom::models::qwen4 {

struct Qwen4Args;

inline constexpr int kQsaLayers = 10;

// Backbone layer → QSA index 0 … 9 (its rank in Qwen4Args::qsa_layers); std::invalid_argument for a GDN layer or a
// layer outside [0, layer_types.size()). Index → layer is args.qsa_layers[i].
int qsa_index(const Qwen4Args&, int layer);

// S = ⌈C / 128⌉ · 128, a set's K/V rows; std::invalid_argument for C < 1.
std::int64_t qsa_rows(std::int64_t context_length);

// Ring size T = next_pow2(max(4, verify_rows + 3)): 4 at verify_rows = 0, 8 at 4, 32 at 16.
// std::invalid_argument for verify_rows not 0 or in [2, 32].
int qsa_tail_slots(int verify_rows);

// One step's QSA tables at R rows, UINT32 as the ops read them. Valid rows: step.tokens.size() (≤ R), per-row
// fields as dense::Step defines them (empty: Session 0 at start_pos + i); rows from there to R are padding. Set u is
// the row's Session, P_u the position of its first row in the step, P_end its last row's position + 1. Padded rows:
// skip_row targets and sources, 0 positions and lengths, (0, 0) pairs.
struct QsaTables {
    std::vector<std::uint32_t> positions;       // [R]     p
    std::vector<std::uint32_t> kv_rows;         // [2R]    g·R + r → (2u + g)·S + p, K's [1,1,2NS,256] view
    std::vector<std::uint32_t> pool_sources;    // [R, 4]  p mod 4 = 3: ids of positions 4b … 4b + 3 in
                                                //         [the step's raw keys (R rows) ‖ the tails (T·N rows)]:
                                                //         q < P_u → R + T·u + q mod T, else the row of q
    std::vector<std::uint32_t> pool_positions;  // [R]     p mod 4 = 3: 4b, else 0
    std::vector<std::uint32_t> pooled_rows;     // [R]     p mod 4 = 3: u·S/4 + b, else skip_row
    std::vector<std::uint32_t> tail_rows;       // [R]     T·u + p mod T for p ≥ P_end − T, else skip_row
    std::vector<std::uint32_t> row_kv_len;      // [R]     u·S/4 + ⌊(p + 1)/4⌋
    std::uint32_t kv_len = 1;                   //         max(row_kv_len of valid rows, 1)
    std::uint32_t kv_start = 0;                 //         lowest valid set's u·S/4 (none: 0)
    bool all_visible = true;                    //         true iff every valid row has ⌊(p + 1)/4⌋ ≤ 512
    bool has_valid_rows = false;                //         true iff the step has at least one active row
    bool single_session_contiguous = false;     //         true iff 1 session run at device rows 0 .. n-1
    std::uint32_t single_session = 0;           //         session id when single_session_contiguous
    std::uint32_t single_start_pos = 0;         //         first position P when single_session_contiguous
    std::uint32_t single_valid_rows = 0;        //         valid row count n when single_session_contiguous
    std::vector<std::uint32_t> windows;         // [R, 2]  (u·S/4, ⌊(p + 1)/4⌋)
    std::vector<std::uint32_t> list_tails;      // [R, 2]  (u·S/4 + ⌊(p + 1)/4⌋, (p + 1) mod 4)
};

// One active row placed at device row `row` in [0, R), for sparse Drafter steps (catch_up / draft).
struct QsaRow {
    int row;
    int session;
    std::int64_t pos;
};

// std::invalid_argument: more rows than R; a set outside [0, sets); a set's rows not one run of consecutive rows at
// consecutive positions; p < 0 or p ≥ S; S not a positive multiple of 128; tail_slots < 4.
QsaTables qsa_tables(const dense::Step&, int R, int sets, std::int64_t S, int tail_slots = 4);

// Same as qsa_tables, with each active row placed at QsaRow::row in [0, R) (unused rows are padding).
// Also refuses a row outside [0, R) or a duplicate row.
QsaTables qsa_tables_rows(std::span<const QsaRow> rows, int R, int sets, std::int64_t S, int tail_slots = 4);

}  // namespace ttiom::models::qwen4
