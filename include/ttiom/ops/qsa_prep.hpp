// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

struct QsaPrepConfig {
    float eps = 1e-6f;
};

// Optional indexer arguments merged onto 5 additional disjoint cores (25 cores total: 16 Q + 2 K + 2 V + 4 IxQ + 1 IxK)
// inside QsaPrepDeviceOperation, sharing cos_hi/sin_hi/cos_lo/sin_lo/positions/live_rows_table and cfg.eps.
struct QsaPrepIndexArgs {
    ttnn::Tensor ix_qk;
    ttnn::Tensor ix_q_norm;
    ttnn::Tensor ix_k_norm;
    ttnn::Tensor pool_positions;
    ttnn::Tensor pool_sources;
    ttnn::Tensor pooled_rows;
    ttnn::Tensor tail_rows;
    ttnn::Tensor ix_q16_out;
    ttnn::Tensor tail_state;
    ttnn::Tensor pooled_state;
    bool round_mean_bf16 = false;
};

// Fused 20-core QSA decode prep op (R = 32, M_live = 1..4 live-face fast path + 32-row general path).
//
// Fuses per-head zero-centred RMSNorm (q: 16 heads, k: 2 heads, head_dim = 256), partial RoPE on cols 192..255 in
// adjacent pairs using FP32 hi+lo tables, head-major q_out [1, 16, 32, 256] FP32 TILE emission, and in-place BFP8_b
// row-patching of rotated K (rounded once to nearest-even BF16) and unrotated BF16 V directly into k_state and
// v_state ([N, 2, S, 256] or [1, 1, 2*N*S, 256] BFLOAT8_B TILE).
//
// Change Class:
//   - RMSNorm: Exact vs ops::block_norm(..., 256, /*zero_centred=*/true) (chunks = 4, Kc = 2 reduction order).
//   - Partial RoPE: Reordered (exact FP32 hi+lo adjacent-pair rotation in SFPU, closer to FP64/Teacher than TF32
//     rope32).
//   - BFP8_b K/V state bytes: Exact bitwise parity vs ops::write_tile_rows given identical BF16 K/V inputs.
//
// Preconditions:
//   - Under the kv_rows contract kv_rows[g * 32 + r] = (2 * u + g) * S + p with 32 | S, KV heads g = 0 and g = 1 map
//     to disjoint 32-row tile rows of k_state and v_state; K/V cores patch without cross-core locks.
//   - Enqueued on CQ0; allocates no device memory; trace-safe across M_live = 1..4 and > 4 / omitted.
void qsa_prep(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& q_norm,
    const ttnn::Tensor& k_norm,
    const ttnn::Tensor& cos_hi,
    const ttnn::Tensor& sin_hi,
    const ttnn::Tensor& cos_lo,
    const ttnn::Tensor& sin_lo,
    const ttnn::Tensor& positions,
    const ttnn::Tensor& kv_rows,
    const ttnn::Tensor& q_out,
    const ttnn::Tensor& k_state,
    const ttnn::Tensor& v_state,
    const QsaPrepConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    const std::optional<QsaPrepIndexArgs>& index = std::nullopt);

}  // namespace ttiom::ops
