// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

struct QsaOutGateConfig {};

// WIDTH_SHARDED L1 memory config on the 16 Direct16c cores (shard [32, 256] = 8 tiles/core = 1 QSA head/core).
tt::tt_metal::MemoryConfig qsa_out_gate_l1_memory_config(const DenseStreamDeviceInfo& dev);

// Fused decode QSA output gate: gated = attn * sigmoid(gate) using SigmoidMode::ACCURATE and FP32 Dest accumulation.
// Writes directly into DRAM interleaved or Direct16c WIDTH_SHARDED L1 `gated`.
void qsa_out_gate(
    const ttnn::Tensor& attn,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& gated,
    const QsaOutGateConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
