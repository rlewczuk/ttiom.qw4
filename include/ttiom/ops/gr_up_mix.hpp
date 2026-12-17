// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

struct GrUpMixConfig {
    bool emit_bf16 = true;
    bool emit_fp32 = false;
    bool mirror_dram = false;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> weight_format = std::nullopt;
};

// Direct16c L1 WIDTH_SHARDED memory config for gr_up_mix outputs ([1, 1, 32, 2048], 16 cores, [32, 128]).
tt::tt_metal::MemoryConfig gr_up_mix_output_l1_memory_config(const DenseStreamDeviceInfo& dev, ttnn::DataType dtype);

// Fused bank-order GR up projection [32, 256] x [256, 8192] (BankLocalNMajor), sigmoid(g), and
// 0.25 * sum_{s=0..3} g_s * xn_s in stream order 0..3.
// Emits Direct16c L1-sharded or DRAM-interleaved BF16 x_bf16_out and/or FP32 x_fp32_out, with optional
// overlapped DRAM mirror x_dram_mirror. `scales` is reserved for WeightFormat::Q8Code.
void gr_up_mix(
    const ttnn::Tensor& act,
    const ttnn::Tensor& xn,
    const ttnn::Tensor& w_up,
    std::optional<ttnn::Tensor> x_bf16_out,
    std::optional<ttnn::Tensor> x_fp32_out,
    std::optional<ttnn::Tensor> x_dram_mirror = std::nullopt,
    const GrUpMixConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    std::optional<ttnn::Tensor> scales = std::nullopt);

}  // namespace ttiom::ops
