// SPDX-License-Identifier: Apache-2.0

// GDN's host tables: the Backbone layer → GDN index mapping, the 32-row step's parts and the
// chunk shape's valid mask and history rows tables, as ops::gdn_step_table and ops::write_rows read them. Host only.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/dense/step.hpp"
#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::models::qwen4 {

struct Qwen4Args;

inline constexpr int kGdnLayers = 30;

// Backbone layer → GDN index 0 … 29 (its rank among layer_types' "linear_attention"); std::invalid_argument for a
// QSA layer or a layer outside [0, layer_types.size()).
int gdn_index(const Qwen4Args&, int layer);

// The 32-row step's parts: each run of consecutive rows of one Session s is one part reading live_sets[s]; Verify
// parts write row r to slot = s * stride + r with commit = 0, other parts commit = rows with kGdnNoSlot.
// std::invalid_argument if stride < 1, a Session's rows are not one run, a Session is outside [0, sessions),
// live_sets[s] is outside [s * stride, (s + 1) * stride), or a Verify part exceeds stride (or stride < 2).
std::vector<ops::GdnPart> gdn_parts(const dense::Step&, std::span<const int> live_sets, int stride);
// Identity live_sets [0 .. sets - 1] with stride = 1 (no State Slots).
std::vector<ops::GdnPart> gdn_parts(const dense::Step&, int sets);

// The chunk shape, one Session's chunk at set s with n valid rows of R. [history ‖ qkv] is [1,1,R + 3,8192] fp32
// ROW_MAJOR: rows 0 … 2 the set's history (positions start − 3 … start − 1, oldest first), row 3 + r the chunk's
// row r. Each fills a span (StepTables::host's vector) and throws std::invalid_argument for n outside [0, R], a set
// outside [0, N), or a span of the wrong size. n = 0 is the Runtime's 0-row warm-up chunk.
inline constexpr std::uint32_t kMaskOne = 0x3F80'0000;  // fp32 1.0f
// [R · 32]: the fp32 TILE [R, 32] (g's and β's layout) in TILE page order, kMaskOne on rows < n, 0 after.
void chunk_mask(int n, std::span<std::uint32_t> mask);
// [3N], src conv(L), dst [history ‖ qkv], row_offset 0: rows[3s + j] = j, else skip_row.
void history_read_rows(int set, std::span<std::uint32_t> rows);
// [R + 3], src [history ‖ qkv], dst conv(L), row_offset 3s: rows[n + j] = j, else skip_row (all of it for n = 0).
void history_handover_rows(int n, std::span<std::uint32_t> rows);

// Variant A handover window: fixed 2-tile (64-row) slice of qkv covering [max(0, n - 3), n) across any tile boundary.
inline constexpr int kHistoryWindow = 64;
// Starting tile row of the 64-row window in [0, R/32 - 2] (R >= 64, R % 32 == 0, n in [0, R]).
int history_window_tile_start(int n, int R);
// [kHistoryWindow + 3], src [history ‖ qkv_win], dst conv(L), row_offset 3s: rows[n + j - 32 * tile_start] = j.
void history_handover_window_rows(int n, int R, std::span<std::uint32_t> rows);

}  // namespace ttiom::models::qwen4
