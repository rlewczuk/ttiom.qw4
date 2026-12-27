// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "ttiom/perf/breakdown.hpp"

namespace ttiom::host {
class ThreadPool;
}

namespace ttiom::dense {

// NOLINTNEXTLINE(performance-enum-size): the declaration of the Epic's Spec
enum class Mode { Decode, Prefill, Score, Verify };
enum class Logits { None, Last, All };  // NOLINT(performance-enum-size): the declaration of the Epic's Spec

// Empty per-row fields: every row is Session 0 at start_pos + i with the step's mode (v1's step). sessions,
// positions and modes are set together or not at all (docs/architecture.md § 8.1.2).
struct Step {
    Mode mode;                                   // v1; with per-row fields: row 0's mode
    std::span<const int32_t> tokens;             // the step's rows
    int64_t start_pos;                           // v1: 0 starts a sequence, else LayerStack::position(); else row 0's
    Logits logits;                               // what run() reads back; sampling needs none
    std::span<const int32_t> sessions{};         // per row: the row's Session, 0 .. sessions-1
    std::span<const int64_t> positions{};        // per row: the row's position in its Session
    std::span<const Mode> modes{};               // per row: Decode, Score, Prefill or Verify
    std::span<const std::uint8_t> logit_rows{};  // per row, with Logits::All: 1 = logits() returns the row
    bool head_logits = false;                    // hint: a row needs full logits for sampling (runs H_logits at R 32)
};

inline constexpr int kMaxSessions = 32;  // Config::sessions' upper bound (docs/architecture.md § 8.1)

// The lossy dense family vocabulary in canonical order (015-QW4-PERF/WEIGHTS plan Q1) and fidelity tokens.
inline constexpr std::string_view kDenseLossyFamilies[] = {
    "qsa_k", "lm_head", "gdn_z", "gdn_qkv", "gdn_out", "qsa_q", "gr_hc", "qsa_o", "shared"};
inline constexpr std::string_view kDenseFidelities[] = {"hifi4", "hifi2", "lofi"};

struct Config {
    int64_t context_length = 131072;
    int chunk_tokens = 2048;  // a multiple of 32 of at least 32, and of 256 when over 256 (the indexer's score blocks)
    perf::Breakdown* breakdown = nullptr;  // run(), logits() and sample() time and count into it; outlives the stack
    int sessions = 1;  // the Sessions that share the stack's KV, 1 .. kMaxSessions (docs/architecture.md § 8.1)
    // The router's alternates per row for MOE's skip-rule stand-ins (MoeInput::alternates), 0 .. 384 − k; 0: none.
    int alternates = 0;
    // A prefill Step of one Session may have up to this many rows, run as a Prefill Sweep of chunks of chunk_tokens
    // (docs/architecture.md § 3.2): a multiple of chunk_tokens, at least chunk_tokens. 0 or chunk_tokens: no sweep.
    int sweep_tokens = 0;
    // Qwen4 stage precision (qwen4.fp32), QSA KV format (qwen4.kv_format), fused GR toggle (qwen4.gr.fused),
    // deferred-norm GR toggle (qwen4.gr.deferred_norm), fused QSA toggle (qwen4.qsa.fused), FP32 QSA scores on the
    // fused decode path (qwen4.qsa.score_fp32), fused router toggle (qwen4.router.fused), fused GDN 32-row parts
    // (qwen4.gdn_fuse), and Drafter head
    // vocabulary prefix (qwen4.drafter.head_vocab; 0: full vocabulary), populated from engine::Config.
    std::string fp32 = "hc,qsa,indexer,router";
    std::string kv_format = "bfp8_b";
    bool gr_fused = true;
    bool gr_deferred_norm = false;
    bool qsa_fused = true;
    bool qsa_score_fp32 = false;
    bool qsa_topk_desc = true;
    bool router_fused = true;
    std::string shared_expert_layout = "concurrent";  // qwen4.shared_expert.layout: "off", "fused", or "concurrent"
    std::string gdn_fuse = "proj,gates,norm";
    bool engram_fused = true;  // qwen4.engram_fused: paired [2048, 10240] kv_proj + ops::engram_add (Reordered)
    bool moe_fused_experts = true;
    int drafter_head_vocab = 0;
    std::string head_shortlist_rescore = "off";  // qwen4.head.shortlist_rescore: "off", "bfp8", or "bfp4"
    bool moe_fast_path = false;                  // moe.fast_path: Fast-path Layer device routing toggle
    // Test-only (not an engine config key): keep host read_staging + route_rows on Fast-path Layers and compare
    // picks_out/slot_map against the host picks before replaying B_L v1; std::runtime_error on any mismatch.
    bool moe_fast_path_verify = false;
    // Optional worker pool for host routing on chunk shapes (>= 128 rows); must outlive the stack and be idle during
    // route_rows (between A_L's readback and moe.route).
    host::ThreadPool* pool = nullptr;
    // Most rows of a Verify part (k + 1), 2 .. 32; 0: no Verify Windows.
    int verify_rows = 0;
    // Fill the Drafter's KV during every prompt call (chunk step, Prefill Sweep, <= 32-row prompt part) and keep each
    // Session's pending layer-39 row. True without a Drafter is a config error at open.
    bool drafter_fill = false;
    // Maximum Sessions active simultaneously in a step (used to gate traced B_L / D_B variants); 0 = sessions,
    // otherwise in [1, sessions].
    int active_sessions = 0;
    // Dense plan policy (qwen4.dense_*; 015-QW4-PERF/WEIGHTS/DENSE-PLAN): raw canonical config strings; Recipe parses
    // them into dense::DensePolicy.
    bool dense_stream = true;
    bool dense_reordered = false;
    bool dense_auto_bfp8 = true;
    bool dense_q8_codes = false;
    std::string dense_lossy;
    std::string dense_lossy_fidelity;
};

// Config::sweep_tokens resolved: chunk_tokens when 0.
inline int sweep_rows(const Config& c) { return c.sweep_tokens == 0 ? c.chunk_tokens : c.sweep_tokens; }

// Config::active_sessions resolved: sessions when 0.
inline int max_active_sessions(const Config& c) { return c.active_sessions == 0 ? c.sessions : c.active_sessions; }

}  // namespace ttiom::dense
