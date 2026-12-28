// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

enum class GrReadWriteMode : std::uint8_t {
    None = 0,
    WriteNorm = 1,
    WriteNormFfnCombine = 2,
};

enum class GrReadGrid : std::uint8_t {
    Direct16c = 0,  // 16 cores (2/bank), bitwise Exact vs gr_down + gr_up_mix
    Grid64c = 1,    // 64 cores ({0,0}..{7,7}, 8/bank), 16-worker Exact GrDown reduction
};

struct GrReadConfig {
    bool emit_inject = true;
    bool emit_bf16 = true;
    bool emit_fp32 = false;
    bool mirror_dram = false;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> down_weight_format = std::nullopt;
    std::optional<WeightFormat> up_weight_format = std::nullopt;
    GrReadWriteMode write_mode = GrReadWriteMode::None;
    float eps = 1e-6f;
    bool zero_centred = true;
    GrReadGrid grid = GrReadGrid::Direct16c;
};

// Optional write+norm prologue inputs/output when GrReadConfig::write_mode != GrReadWriteMode::None (Grid64c only).
// Computes r'_s = r_s + post_in_s * y (with optional FFN combine y = fp32(bf16(y + shared_y))), writes r' to
// residual_out (DRAM interleaved or Grid64c L1 Sharded64c), and computes per-stream RMSNorm directly into xn
// (which must be Grid64c L1 Sharded64c) before running GrDown + GrUpMix.
struct GrReadWriteArgs {
    ttnn::Tensor residual;                 // [1, 1, 32, 8192] FP32 TILE (DRAM interleaved or Grid64c L1 Sharded64c)
    ttnn::Tensor y;                        // [1, 1, 32, 2048] FP32 or BF16 TILE (DRAM interleaved or Direct16c L1)
    std::optional<ttnn::Tensor> shared_y;  // [1, 1, 32, 2048] FP32 or BF16 TILE (WriteNormFfnCombine only)
    ttnn::Tensor post_in;                  // [1, 1, 32, 32] DRAM or [1, 1, 128, 32] L1 4-core replicated FP32 TILE
    ttnn::Tensor norm_w;                   // [1, 1, 32, 8192] BF16 TILE DRAM interleaved
    ttnn::Tensor residual_out;             // [1, 1, 32, 8192] FP32 TILE (DRAM interleaved or Grid64c L1 Sharded64c)
};

// Fused single-tile (R == 32) GR read on Direct16c (standalone) or Grid64c (standalone or with optional GrWriteNorm
// prologue when cfg.write_mode != None). Executes GrDown (16 workers x 16 K-tiles/worker, [32, 8192] x [8192,
// 256|288], SiLU for act and optional 2*sigmoid for post_out) followed by GrUpMix ([32, 256] x [256, 8192], sigmoid,
// and 0.25 * sum_{s=0..3} g_s * xn_s in stream order 0..3) in one device operation, keeping the [32, 256] act
// intermediate purely in local L1. Bitwise Exact vs gr_write_norm + gr_down + gr_up_mix on both grids.
// Supports independent weight formats (BF16 / BFP8_b / BFP4_b / Q8Code on Direct16c; BF16 / BFP8_b / BFP4_b on
// Grid64c) for w_down_inject and w_up. Q8Code requires explicit WeightFormat::Q8Code, HiFi4 fidelity, and scales.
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
    std::optional<ttnn::Tensor> up_scales = std::nullopt,
    std::optional<GrReadWriteArgs> write_args = std::nullopt);

}  // namespace ttiom::ops
