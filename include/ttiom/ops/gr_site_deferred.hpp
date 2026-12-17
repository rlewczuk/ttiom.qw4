// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

enum class GrSiteDeferredMode : std::uint8_t {
    WriteNormDown,
    WriteNormDownFfnCombine,
    NormDownOnly,
};

struct GrSiteDeferredConfig {
    GrSiteDeferredMode mode = GrSiteDeferredMode::WriteNormDown;
    bool emit_inject = true;
    float eps = 1e-6f;
    bool zero_centred = true;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> weight_format = std::nullopt;
};

// One-pass deferred-norm gated residual (GR) site op on 64 workers (8 cores/bank, 16 workers/stream):
//   - Phase 0 (unless NormDownOnly): r'_s = r_s + post_in_s * y (with optional FFN combine
//     y = fp32(bf16(routed + shared_y)) in DST), overlapped DRAM write to residual_out.
//   - Phase 1: computes hm = r' * (zero_centred ? 1 + norm_w : norm_w) and per-stream sum of squares
//     ss_local, reduces per-stream inv_rms r_s = rsqrt(ss_s / 2048 + eps), and accumulates K-sharded
//     split-K partial P = hm @ w_down_inject (with 1/4 pre-folded into w_down_inject).
//   - Reduction & epilogue: applies r_s after per-stream partial reduction (z = sum_s r_s * S_s),
//     emits act_out = SiLU(z[:, :256]), optional post_out = 2*sigmoid(z[:, 256:260]), and normalized
//     xn_out = r_s * hm directly into L1 or DRAM.
// Consumes OP-GR-DOWN weight/act/post memory configs and OP-GR-WRITE-NORM xn/post memory configs.
// `scales` is reserved for WeightFormat::Q8Code (OP-Q8-CODE-MATMUL).
void gr_site_deferred(
    const ttnn::Tensor& residual,
    std::optional<ttnn::Tensor> y,
    std::optional<ttnn::Tensor> shared_y,
    std::optional<ttnn::Tensor> post_in,
    const ttnn::Tensor& norm_w,
    const ttnn::Tensor& w_down_inject,
    std::optional<ttnn::Tensor> residual_out,
    const ttnn::Tensor& xn_out,
    const ttnn::Tensor& act_out,
    std::optional<ttnn::Tensor> post_out = std::nullopt,
    const GrSiteDeferredConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    std::optional<ttnn::Tensor> scales = std::nullopt);

}  // namespace ttiom::ops
