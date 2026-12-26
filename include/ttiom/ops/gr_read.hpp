// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

struct GrReadConfig {
    bool emit_inject = true;
    bool emit_bf16 = true;
    bool emit_fp32 = false;
    bool mirror_dram = false;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> down_weight_format = std::nullopt;
    std::optional<WeightFormat> up_weight_format = std::nullopt;
};

// Fused single-tile (R == 32) Direct16c GR read: executes GrDown (split-K [32, 8192] x [8192, 256|288],
// SiLU for act and optional 2*sigmoid for post_out) followed by GrUpMix ([32, 256] x [256, 8192], sigmoid,
// and 0.25 * sum_{s=0..3} g_s * xn_s in stream order 0..3) in one 16-core device operation, keeping the
// [32, 256] act intermediate purely in local L1.
// Supports independent weight formats (BF16 / BFP8_b / BFP4_b / Q8Code) for w_down_inject and w_up.
// Q8Code on either weight requires explicit WeightFormat::Q8Code, HiFi4 fidelity, and matching scales.
void gr_read(
    const ttnn::Tensor& xn,
    const ttnn::Tensor& w_down_inject,
    const ttnn::Tensor& w_up,
    std::optional<ttnn::Tensor> post_out,
    std::optional<ttnn::Tensor> x_bf16_out,
    std::optional<ttnn::Tensor> x_fp32_out,
    std::optional<ttnn::Tensor> x_dram_mirror = std::nullopt,
    const GrReadConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    std::optional<ttnn::Tensor> down_scales = std::nullopt,
    std::optional<ttnn::Tensor> up_scales = std::nullopt);

}  // namespace ttiom::ops
