// SPDX-License-Identifier: Apache-2.0

// Qwen's QSA stage (HF's Qwen4MoeTextAttention and Qwen4MoeTextQSAIndexer; docs/architecture.md § 11.1 rows 15–25)
// in the `qsa` slot: attn_x → attn_y for each full_attention layer, on the K, V, pooled index keys and index-key
// tails of the Sessions' sets in QsaState (qsa_state.hpp). Projections, q/k norms, partial RoPE, the K/V writes, the
// indexer (pooling, tails, scores, top blocks), the index list, qsa_attention, the sigmoid output gate and o_proj.
// Every per-row value comes from a `qsa.*` step table (qsa_tables.hpp); run only enqueues. Precision: arch § 11.3.

#pragma once

#include <cstdint>
#include <memory>

#include "model/dense/stage.hpp"

namespace ttiom::models::qwen4 {

struct Qwen4Args;
struct QsaTables;

// The stage's own points between top-k and ops::qsa_index_list (golden holds neither): its picks, absolute block ids
// u·S/4 + b, [R, 512] u32 (0xFFFF'FFFF past a row's blocks; an override there is what the list reads); and, eager
// only, its scores [R, W] of the columns [floor32(kv_start), ceil32(kv_len)) of the step (block id kv_start's
// floor32 + column), −inf past each row's visible blocks. Scores are bf16, or fp32 on fused decode when
// qwen4.qsa.score_fp32 is enabled. W changes between steps.
inline constexpr const char* kQsaOwnPicks = "indexer.own_picks";
inline constexpr const char* kQsaOwnScores = "indexer.own_scores";

// std::invalid_argument naming the field and its value unless num_attention_heads 16, num_key_value_heads 2,
// head_dim 256, indexer_n_heads 4, indexer_kv_heads 1, indexer_head_dim 128, indexer_compress_ratio 4,
// indexer_budget 2,048 (512 blocks), head_dim · partial_rotary_factor 64 and output_gate_type sigmoid, checked in
// that order. Host.
void check_qsa_args(const Qwen4Args&);

// The rows B of one indexer_score_dsa call at R rows over T pooled-key rows (QsaState's N·S/4 + 32): the largest
// multiple of 32 dividing R whose [B, T] bf16 score transient fits 64 MiB, 32 at least; the stage scores in R / B
// blocks. At S 131,072 and R 512: 512 at N 1, 256 at N 2. std::invalid_argument unless R is a positive multiple of 32
// and T positive. Host.
std::uint32_t qsa_score_rows(std::uint32_t R, std::uint64_t T);

// True when fused 4D decode gather (`ops::qsa_attention_groups`) and output gate (`ops::qsa_out_gate`) activate in
// Qsa::run: Backbone decode (R == 32, !is_drafter, !kv_only), qsa_fused enabled, fp32 qsa & indexer precision, and
// BFP8_b KV cache. Host.
bool qsa_fused_gather_enabled(
    std::uint32_t R, bool is_drafter, bool kv_only, bool qsa_fused, bool qsa32, bool ix32, ttnn::DataType kv_dtype);

// True when fused 4C decode selection (`ops::qsa_scan` + `ops::qsa_topk`) activates in Qsa::score: same guards as
// qsa_fused_gather_enabled. Host.
bool qsa_fused_select_enabled(
    std::uint32_t R, bool is_drafter, bool kv_only, bool qsa_fused, bool qsa32, bool ix32, ttnn::DataType kv_dtype);

// True when tiled causal FlashAttention activates in Qsa::run for a Chunk Step: R > 32, Backbone non-kv_only,
// single-session contiguous rows [0, n), all_visible, tile-aligned start position P % 32 == 0, P + n <= 2048,
// and no score/pick probe requested. Host.
bool qsa_prefill_flash_enabled(std::uint32_t R, bool is_drafter, bool kv_only, const QsaTables& q, bool probing);

// Device-visible kv_len written to `qsa.kv_len`: 0 when fused 4C decode runs with all valid rows ≤ 512 visible groups
// (`all_visible`) and no probe sink is attached (so `ops::qsa_scan` early-exits without reading pooled keys);
// otherwise the real `q.kv_len`. Host.
std::uint32_t qsa_effective_kv_len(const QsaTables& q, bool fused_select, bool probing);

// Lightweight dispatch telemetry for Qsa::score (zero overhead unless explicitly enabled).
enum class QsaScorerPath : std::uint8_t { None, Skipped, QsaScan, IndexerScoreDsa };
enum class QsaTopkPath : std::uint8_t { None, FusedRadix, LegacyTopkLarge };

struct QsaSelectDispatchStats {
    QsaScorerPath last_scorer = QsaScorerPath::None;
    QsaTopkPath topk_path = QsaTopkPath::None;
    std::uint64_t scorer_skipped_steps = 0;
    std::uint64_t qsa_scan_steps = 0;
    std::uint64_t legacy_scorer_steps = 0;
    std::uint64_t flash_prefill_steps = 0;
    std::uint32_t last_kv_len = 0;
    bool topk_telemetry_enabled = false;
    std::uint64_t topk_shortcut_rows = 0;
    std::uint64_t topk_radix_rows = 0;
};

// Enables or disables `ops::qsa_topk`'s optional device `stats_out` buffer on a QSA stage (off by default on the
// production hot path). Call before Metal trace capture when inspecting traced steps.
void enable_qsa_select_telemetry(Stage& qsa, bool enable);

// Resets host step counters and zeroes any allocated device `stats_out` buffer in place (trace-address safe).
void reset_qsa_select_dispatch_stats(Stage& qsa);

// Returns current dispatch counters, reading back `stats_out` if telemetry is enabled on fused 4C.
QsaSelectDispatchStats qsa_select_dispatch_stats(const Stage& qsa);

// check_qsa_args first. Without a QsaState in env.state (a recipe of no QSA layer): a stage that allocates nothing,
// adds no table, and whose run throws std::logic_error. Otherwise the stage at env.R (a multiple of 32): its scratch,
// the loaded QSA layers' norm weights and its `qsa.*` step tables (unless env's tables hold them) are made here, and
// Qwen's cos/sin tables are shared by every stage of the device, S and θ (one copy serves both Programs). run(layer)
// of a GDN layer: std::logic_error naming it; tables throws qsa_tables' std::invalid_argument.
std::unique_ptr<Stage> make_qsa(StageEnv&);

// QSA stage for the Drafter layer (`drafter_layer`, e.g. 40 → QsaState index kDrafterQsa).
// When `kv_only` is true, skips allocating Q/attention/scorer buffers and supports only `qsa_run_kv_only`.
std::unique_ptr<Stage> make_drafter_qsa(StageEnv&, int drafter_layer, bool kv_only = false);

// KV-only QSA forward (k_proj, k_norm, v_proj, k RoPE, K/V write, index_qk_proj -> raw key, pool, tail write);
// works on both full and kv_only QSA stages.
void qsa_run_kv_only(Stage& qsa, int layer);

// Packs precomputed QsaTables into a QSA stage's StepTables and updates its probe span.
void fill_qsa_tables(Stage& qsa, const QsaTables&, int chunk, StepTables&);

}  // namespace ttiom::models::qwen4
