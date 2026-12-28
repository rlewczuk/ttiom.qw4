// SPDX-License-Identifier: Apache-2.0

// Qwen's Gated Residual (HF's Qwen4MoeTextGatedResidual; GR's spec § GR stages, docs/architecture.md § 11.1 rows 6–8,
// 26): the read of the 4 streams into one sublayer input and its post, and the write of a sublayer output back into
// the streams. Composites on ops::block_norm, ttnn::matmul and eltwise, ops::hc_pre and ops::hc_post, each into
// preallocated tensors.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "model/dense/stage.hpp"

namespace ttiom::models::qwen4 {

enum class Sublayer : std::uint8_t { attn, ffn };

// Fused decode (R == 32, gr_fused) NormOnly policy when !gr_points_active():
//   Always: always run NormOnly (default; safe for standalone callers like Drafter).
//   Skip: skip NormOnly (preceding gr_write_attn or gr_write_ffn already wrote L1 xn).
//   SkipAfterFfnWrite: run NormOnly only at layer 0 and Engram layers; skip on layers 2..39.
enum class FusedNorm : std::uint8_t { Always, Skip, SkipAfterFfnWrite };

// Fused decode (R == 32, gr_fused) L1 post buffer slot (ping-ponged so gr_site_deferred never aliases
// post_in/post_out).
enum class PostSlot : std::uint8_t { attn, ffn };

// A GR read: xn = block_norm(in, hc_norm, eps) per stream (group hidden_size, zero-centred); [down ‖ inject] =
// xn · down_inject (the Pack's input_mix_weight_down ‖ block_inject_weight at pitch 32; input_mix_weight_down
// without an inject); g = sigmoid(silu(down / 4) · input_mix_weight_up); x32 = Σ_s 0.25 · (g ⊙ xn)_s
// (ops::hc_pre), x = bf16(x32); with an inject, post = 2 · sigmoid(inject / 4) at dense::kColumnPitch.
// Points, p the prefix: p.gr.norm, p.gr.down (before / 4), p.gr.up (before sigmoid), p.gr.inject (before / 4) and
// p.post at pitch 32, p.x on x32 before the cast. Precision::hc: xn and silu's output fp32 and HiFi4, else bf16 and
// HiFi2; the matmul outputs are fp32 at both.
struct GrReadSpec {
    std::string points;   // "attn", "ffn"; the final mix's for GR/HEAD
    std::string weights;  // the weight names' prefix, e.g. "attn_hyper_connection." or "hyper_connection_mixer."
    bool top = false;     // the weights are top ones (StageEnv::top), not the layer's
    ttnn::Tensor& in;     // [1,1,R,4·hidden] fp32
    ttnn::Tensor* x;      // [1,1,R,hidden] bf16, or null: x32 only
    ttnn::Tensor& x32;    // [1,1,R,hidden] fp32
    ttnn::Tensor* post;   // [1,1,R,128], or null: no inject
    // Another GR read of the same program whose scratch this one shares (the reads never overlap on CQ0); null: own.
    const Stage* share = nullptr;
    // Unfused GrRead: reuse `in` as the `g` scratch buffer after block_norm (saves [1,1,R,4*hidden] fp32 DRAM).
    // Caller must not read `in` after run().
    bool reuse_in_as_g = false;
    // Fused decode (R == 32, gr_fused): fused_norm controls NormOnly / NormDownOnly when !gr_points_active();
    // post_to_l1 writes post directly into L1 (slot selected by post_slot) when !gr_points_active().
    FusedNorm fused_norm = FusedNorm::Always;
    bool post_to_l1 = false;
    PostSlot post_slot = PostSlot::attn;
};
std::unique_ptr<Stage> make_gr_read(StageEnv&, GrReadSpec);
// The sublayer's read: attn from streams into attn_x, attn_x32, attn_post; ffn from mid into ffn_x, ffn_x32,
// ffn_post. `share`: as GrReadSpec's.
std::unique_ptr<Stage> make_gr_read(StageEnv&, Sublayer, const Stage* share = nullptr);

// A GR write: ops::hc_post(y, residual, post, comb = the identity, out), out_s = residual_s + post_s · y; attn:
// streams, attn_y, attn_post into mid; ffn: mid, ffn_y, ffn_post into streams. Under gr_fused at R == 32, both
// sublayers use ops::gr_write_norm sharing scratch with `share` (gr_read_attn): attn uses WriteNorm; ffn absorbs
// ffn_combine via WriteNormFfnCombine / WriteOnlyFfnCombine when !gr_points_active() (WriteOnly when
// gr_points_active()).
// No point (mid and out are the program's).
std::unique_ptr<Stage> make_gr_write(StageEnv&, Sublayer, const Stage* share = nullptr);

// The PointMap of the posts and injects at dense::kColumnPitch: [R, 128] on the device ↔ [T, 4] golden.
const dense::PointMap* post_map();

// Fused 64-core decode (R == 32, gr_fused, !gr_deferred_norm, !gr_points_active(), non-Q8) transitions:
//   can_run_fused_gr_write_*: side-effect-free eligibility predicates for gating L1-only residual handoffs.
//   try_run_fused_gr_write_attn_read_ffn: gr_write_attn(layer) + gr_read_ffn(layer) in 1 op.
//   try_run_fused_gr_write_ffn_read_next: gr_write_ffn(prev_layer) + gr_read_attn(prev_layer + 1) or final_mix in 1 op.
// Return true if eligible / executed fused; try_run_* return false without side effects if any precondition fails.
bool can_run_fused_gr_write_attn_read_ffn(const Stage& gr_write_attn, const Stage& gr_read_ffn, int layer);
bool can_run_fused_gr_write_ffn_read_next(const Stage& gr_write_ffn, const Stage& gr_read_next, int prev_layer);
bool try_run_fused_gr_write_attn_read_ffn(
    Stage& gr_write_attn, Stage& gr_read_ffn, int layer, bool residual_in_l1 = false, bool residual_out_l1 = false);
bool try_run_fused_gr_write_ffn_read_next(
    Stage& gr_write_ffn,
    Stage& gr_read_next,
    int prev_layer,
    bool residual_in_l1 = false,
    bool residual_out_l1 = false);

}  // namespace ttiom::models::qwen4
