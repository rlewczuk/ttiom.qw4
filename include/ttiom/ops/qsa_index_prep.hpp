// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

struct QsaIndexPrepConfig {
    float eps = 1e-6f;
    bool round_mean_bf16 = false;
};

// Fused fixed-graph, device-predicated QSA indexer decode op (R = 32, M_live = 1..4 fast path + 32-row path).
//
// Reads ix_qk [1, 1, 32, 640] FLOAT32 TILE directly (cols 0..511 = 4 index Q heads, cols 512..639 = raw K):
//   - Index Q heads (r < M_live): zero-centred RMSNorm (ix_q_norm, G = 128, FP32), partial RoPE on last 64 dims
//     (adjacent pairs, FP32 hi + lo at positions[r]), rounded once to nearest-even BF16 into ix_q16_out [1, 4, 32,
//     128].
//   - Predicated pooling (pooled_rows[r] != skip_row): gathers 4 pre-step tail_state and/or current-step raw_k rows
//     via pool_sources[4*r + 0..3], computes (((k0 + k1) + k2) + k3) * 0.25f in FP32 (rounded to BF16 and widened back
//     only when cfg.round_mean_bf16 = true), applies zero-centred RMSNorm (ix_k_norm, G = 128, FP32), partial RoPE at
//     pool_positions[r], casts once to BF16, and patches pooled_state[pooled_rows[r]] BFP8_b in place.
//   - Raw-key ring write: strictly after all tail_state reads complete, copies FP32 raw_k bitwise to
//     tail_state[tail_rows[r]] for active rows with tail_rows[r] != skip_row.
//
// Enqueued on CQ0; allocates no device memory; trace-safe across all 4 group phases and M_live values.
void qsa_index_prep(
    const ttnn::Tensor& ix_qk,
    const ttnn::Tensor& ix_q_norm,
    const ttnn::Tensor& ix_k_norm,
    const ttnn::Tensor& cos_hi,
    const ttnn::Tensor& sin_hi,
    const ttnn::Tensor& cos_lo,
    const ttnn::Tensor& sin_lo,
    const ttnn::Tensor& positions,
    const ttnn::Tensor& pool_positions,
    const ttnn::Tensor& pool_sources,
    const ttnn::Tensor& pooled_rows,
    const ttnn::Tensor& tail_rows,
    const ttnn::Tensor& ix_q16_out,
    const ttnn::Tensor& tail_state,
    const ttnn::Tensor& pooled_state,
    const QsaIndexPrepConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
