// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// gdn_step: one Gated DeltaNet layer's causal conv, q/k L2 norm and gated delta rule for the rows of a 32-row step,
// part by part. A part is the consecutive rows of one Session, read and written in that Session's state set.
inline constexpr int kGdnHeadDim = 128, kGdnTaps = 4, kGdnHistory = 3, kGdnRows = 32, kGdnMaxParts = 32;
inline constexpr int kGdnTableWords = 5 * kGdnMaxParts;  // 160: the parts tensor is [1, 1, 1, 160] u32
inline constexpr std::uint32_t kGdnNoSlot = 0xFFFF'FFFFU;

struct GdnPart {
    std::uint32_t set;        // state set: read at the part's start (state + conv history); written after row `commit`
    std::uint32_t first_row;  // first step row of the part
    std::uint32_t rows;       // 1 .. 32, consecutive positions of one Session
    std::uint32_t
        commit;  // 0 .. rows: state and history are written to `set` as they stand after this many rows (0: none)
    std::uint32_t slot = kGdnNoSlot;  // State Slots: after row r (0 .. rows - 1) state and history go to set `slot + r`
};

// The state layouts, shared by gdn_step, the prefill path and the state's tiers (N state sets, H_k key heads, H_v
// value heads, C = (2·H_k + H_v)·128 conv channels in qkv's q ‖ k ‖ v order):
//
// clang-format off
// | Tensor     | Shape                 | Dtype   | Layout    | Meaning                                                    |
// |------------|-----------------------|---------|-----------|------------------------------------------------------------|
// | state      | [N, H_v, 128, 128]    | FLOAT32 | TILE      | block (n, h) is set n's S for value head h, K rows × V     |
// |            |                       |         |           | columns (HF's [B, HV, K, V]); DRAM interleaved, in place   |
// | conv_state | [1, 1, 3N, C]         | FLOAT32 | ROW_MAJOR | rows 3n … 3n + 2 are set n's last 3 conv inputs, oldest    |
// |            |                       |         |           | first; DRAM interleaved, in place                          |
// clang-format on
//
// A set named in no part (as `set` or in any part's slot range) keeps its state and history bit for bit.

// The part table tensor's 160 u32: entry i = u32 [4i, 4i + 4) = set, first_row, rows, commit of parts[i]; word
// 128 + i = slot + 1 of parts[i] (0 when slot == kGdnNoSlot); unused entries all 0. A table without slots is the
// 128 part words followed by 32 zeros. An empty span is valid (no row computed, no set touched). Throws
// std::invalid_argument, naming the part, for > 32 parts, rows 0 or > 32, a row range past row 32, overlapping parts,
// a repeated set, set >= sets (or sets <= 0), commit > rows, a slot with commit > 0, a slot range [slot, slot + rows)
// past sets, a slot range holding another part's set, or overlapping slot ranges. A part's own `set` inside its own
// slot range is allowed (in place). The device reads the table as written: its values are not checked there, so only
// tables from this function are in contract.
std::array<std::uint32_t, kGdnTableWords> gdn_step_table(std::span<const GdnPart> parts, int sets);

// One gdn_step call: for each part of the table, row by row in order (x_t: row t's qkv; positions t − 3 … t − 1 come
// from the set's conv_state rows, or from the part's earlier rows):
//   1. conv: c_t = SiLU(Σ_j conv_w[j] · x_{t−3+j}) per channel (HF causal_conv1d_update, activation silu);
//   2. per key head i: q̂ = q · rsqrt(Σq² + 1e-6) · 128^(−1/2), k̂ = k · rsqrt(Σk² + 1e-6) (HF l2norm);
//   3. per value head h (key head h / (H_v / H_k)): S ← exp(g)·S; u = β·(v − Sᵀk̂); S ← S + k̂ uᵀ; o = Sᵀq̂;
//   4. out's row t, value head h ← o. When slot == kGdnNoSlot: after row `commit` of the part, its set's S blocks go
//      to state[set] and its last 3 conv inputs (the fp32 values of the inputs, unchanged) to conv_state[3·set .. +2];
//      commit 0 writes neither. When slot != kGdnNoSlot (State Slots; commit must be 0): after every row r
//      (0 .. rows − 1), S goes to state[slot + r] and the last 3 conv inputs to conv_state[3·(slot + r) .. +2], bit
//      for bit what r + 1 one-row commit-1 calls from `set` leave in their set; `out` is bit for bit the no-slot
//      call's.
// Rows in no part get out = +0 and their inputs are never read; a set in no part (and no slot range) keeps its state
// and history.
//
// clang-format off
// | Tensor     | Shape                        | Dtype              | Layout    | Memory                        |
// |------------|------------------------------|--------------------|-----------|-------------------------------|
// | qkv        | [1, 1, 32, C]                | BFLOAT16 / FLOAT32 | TILE      | DRAM or L1                    |
// | g, beta    | [1, 1, 32, H_v]              | FLOAT32            | TILE      | DRAM or L1                    |
// | conv_w     | [1, 1, 4, C]                 | BFLOAT16 / FLOAT32 | ROW_MAJOR | DRAM or L1                    |
// | parts      | [1, 1, 1, 160]               | UINT32             | ROW_MAJOR | DRAM or L1                    |
// | state      | [N, H_v, 128, 128]           | FLOAT32            | TILE      | DRAM, in place                |
// | conv_state | [1, 1, 3N, C]                | FLOAT32            | ROW_MAJOR | DRAM, in place                |
// | out        | [1, 1, 32, H_v · 128]        | BFLOAT16 / FLOAT32 | TILE      | DRAM or L1, preallocated      |
// clang-format on
//
// - qkv's columns are q ‖ k ‖ v in HF's split order, head i at columns 128i of its block; conv_w's row j is tap j,
//   multiplying position t − 3 + j (HF conv1d.weight[c, 0, j]), no bias; g is the log-space decay (the op applies
//   exp), beta is β (already sigmoid'd); parts is gdn_step_table's, written by the host before the call.
// - H_v is out's width / 128; key_heads = H_k >= 1 with H_v % H_k == 0; C = (2·H_k + H_v)·128 for qkv, conv_w and
//   conv_state. Every tensor is interleaved, on one device; out, state and conv_state are each distinct from every
//   other tensor's buffer.
// - Every step is fp32 on the SFPU (fp32 Dest, every CB the compute reads unpacked to Dest in fp32): the state carried
//   from row to row and written back is never rounded below fp32. A part's out rows, state and history depend only
//   on its own inputs, set and rows: not on its first row, its set index, the other parts or the number of parts, and
//   n rows (commit n) give the bits of n one-row calls in order. A bf16 out is the fp32 o rounded to nearest even.
// - The table's values are not checked on the device: only tables from gdn_step_table are in contract.
// - Enqueued on CQ0; allocates no device memory. The program-cache key is key_heads and the tensors' specs, never
//   the table or the buffer addresses: one program serves every table, the layers' tensors and a trace's replays.
// - std::invalid_argument, naming the tensor, for any other shape, dtype, layout, memory, device or aliasing, thrown
//   before anything is enqueued.
void gdn_step(
    const ttnn::Tensor& qkv,
    const ttnn::Tensor& g,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& conv_w,
    const ttnn::Tensor& parts,
    const ttnn::Tensor& state,
    const ttnn::Tensor& conv_state,
    const ttnn::Tensor& out,
    int key_heads);

// Fold parts for the extended gdn_step overload:
// - GdnDecay: precomputed log-space decay g and gate beta (same as the overload above).
// - GdnGates (Exact): raw projections a, b ([1, 1, 32, H_v] FLOAT32 TILE, DRAM or L1; page views allowed) and
//   load-time constants neg_a = -exp(A_log), dt_bias ([1, 1, 1, H_v] FLOAT32 TILE, DRAM or L1). Computes
//   g = softplus(a + dt_bias; beta = 1, threshold = 20) * neg_a and beta = sigmoid(b) in fp32 using the exact LLK
//   arithmetic of ttnn::add, ttnn::softplus, ttnn::multiply and ttnn::sigmoid(ACCURATE), bitwise equal to that chain.
// - GdnNorm (Reordered): per-row, per-value-head sigmoid-gated RMS norm on o:
//     out = (o * rsqrt(mean(o^2) + eps) * weight) * sigmoid(z), rounded to bf16 (RNE).
//   Change class: Reordered (higher-precision FP32 SFPU fusion + split-column FP32 sum-of-squares reduction).
//   Arithmetic: o, weight, z, eps and all intermediates stay in FP32 on the SFPU (avoiding sigmoid_gated_rms_norm's
//   UnpackToSrc TF32 truncation and BF16 epsilon); the default split-column layout (gdnq5-style, S = 2 when S > 1)
//   reduces each 64-column half's sum(o^2) in FP32, exchanges the 16-B partial scalar with its peer core, computes
//   rsqrt((s0 + s1) / 128 + eps) and accurate FP32 sigmoid(z), and rounds the final output to bf16 once. Rel L2
//   against fp64 gdn_reference is <= 4e-3 (measured ~1.66e-3, at the bf16 quantization floor).
//   z: [1, 1, 32, H_v * 128] BFLOAT16 TILE (DRAM or L1); weight: [128] BFLOAT16 TILE (DRAM or L1);
//   out: [1, 1, 32, H_v * 128] BFLOAT16 TILE, DRAM interleaved or L1 WIDTH_SHARDED (matching ds::Linear's x shards).
//   Rows in no part get out = +0; State Slots, commit, and "n rows = n one-row calls" hold bit-for-bit for every fold
//   combination. For GdnGates without GdnNorm, row independence is bit-exact across all tables; for GdnNorm
//   (SplitCol, Reordered), state, conv_state, and same-strip-count tables are bit-exact, while out may differ in FP32
//   sum(o^2) reduction order when a table's part count changes S in {1, 2}. Program-cache key includes the active fold
//   parts and their tensor specs, never addresses.
struct GdnDecay {
    const ttnn::Tensor& g;
    const ttnn::Tensor& beta;
};

struct GdnGates {
    const ttnn::Tensor& a;
    const ttnn::Tensor& b;
    const ttnn::Tensor& neg_a;
    const ttnn::Tensor& dt_bias;
};

struct GdnNorm {
    const ttnn::Tensor& z;
    const ttnn::Tensor& weight;
    float eps = 1e-6f;
};

void gdn_step(
    const ttnn::Tensor& qkv,
    const std::variant<GdnDecay, GdnGates>& gates,
    const ttnn::Tensor& conv_w,
    const ttnn::Tensor& parts,
    const ttnn::Tensor& state,
    const ttnn::Tensor& conv_state,
    const ttnn::Tensor& out,
    int key_heads,
    const std::optional<GdnNorm>& norm = std::nullopt);

}  // namespace ttiom::ops
