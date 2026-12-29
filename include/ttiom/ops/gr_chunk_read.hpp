// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

struct GrChunkReadConfig {
    float eps = 1e-6f;
    bool zero_centred = true;
    bool emit_inject = true;
    bool emit_bf16 = true;
    bool emit_fp32 = false;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> down_weight_format = std::nullopt;
    std::optional<WeightFormat> up_weight_format = std::nullopt;
};

// Fused chunk-shape (R > 32, R % 32 == 0) GR read: executes BlockNorm (group = 2048, FP32) +
// GrDown ([R, 8192] x [8192, 256|288], SiLU for act and optional 2*sigmoid for post_out) +
// GrUpMix ([R, 256] x [256, 8192], sigmoid, and 0.25 * sum_{s=0..3} g_s * xn_s in stream order 0..3)
// in one multi-group device operation, reading streams from DRAM once without materializing xn, act, or g in DRAM.
// Supports independent weight formats (BF16 / BFP8_b / BFP4_b / Q8Code) for w_down and w_up.
// Q8Code on either weight requires explicit WeightFormat::Q8Code, HiFi4 fidelity, and matching scales.
void gr_chunk_read(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& norm_weight,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& w_up,
    std::optional<ttnn::Tensor> post_out,
    std::optional<ttnn::Tensor> x_bf16_out,
    std::optional<ttnn::Tensor> x_fp32_out,
    const GrChunkReadConfig& cfg = {},
    std::optional<ttnn::Tensor> down_scales = std::nullopt,
    std::optional<ttnn::Tensor> up_scales = std::nullopt);

}  // namespace ttiom::ops
