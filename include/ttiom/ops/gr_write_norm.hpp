// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

enum class GrWriteNormMode : std::uint8_t {
    WriteNorm,
    WriteNormFfnCombine,
    NormOnly,
    WriteOnly,
    WriteOnlyFfnCombine,
};

enum class GrWriteNormXnLayout : std::uint8_t {
    Sharded64c,  // WIDTH_SHARDED L1 on CoreRange({0, 0}, {7, 7}), shard {32, 128} (4 tiles/core)
    Sharded16c,  // WIDTH_SHARDED L1 on Direct16c 16 cores, shard {32, 512} (16 tiles/core)
};

struct GrWriteNormConfig {
    GrWriteNormMode mode = GrWriteNormMode::WriteNorm;
    float eps = 1e-6f;
    bool zero_centred = true;
    bool allow_half_live = true;  // compile-time gate for 5..16-row half-tile paths (false strips them for <=4-row)
};

// WIDTH_SHARDED L1 memory config for xn_out [1, 1, 32, 8192]:
//   Sharded64c: 64 cores ({0, 0}..{7, 7} ROW_MAJOR), shard {32, 128} (4 tiles/core, zero-copy output).
//   Sharded16c: 16 Direct16c cores (ROW_MAJOR), shard {32, 512} (16 tiles/core, zero-copy input to gr_down).
tt::tt_metal::MemoryConfig gr_write_norm_xn_l1_memory_config(
    const DenseStreamDeviceInfo& dev, GrWriteNormXnLayout layout = GrWriteNormXnLayout::Sharded64c);

// 4-core replicated HEIGHT_SHARDED L1 memory config for post (CoreRange({0, 0}, {0, 3}), shard {32, 32},
// logical shape [1, 1, 128, 32]). Identical to gr_down_post_l1_memory_config(dev).
tt::tt_metal::MemoryConfig gr_write_norm_post_l1_memory_config(const DenseStreamDeviceInfo& dev);

// 64-core fused GR residual write (r'_s = r_s + post_s * y), optional FFN combine
// (y = fp32(bf16(routed + shared_y))), and per-stream RMSNorm (eps, optional zero_centred 1 + norm_w).
// Enqueued on CQ0; zero dynamic allocations; runtime-arg buffer addresses for Metal trace replay.
void gr_write_norm(
    const ttnn::Tensor& residual,
    std::optional<ttnn::Tensor> y,
    std::optional<ttnn::Tensor> shared_y,
    std::optional<ttnn::Tensor> post,
    std::optional<ttnn::Tensor> norm_w,
    std::optional<ttnn::Tensor> residual_out,
    std::optional<ttnn::Tensor> xn_out,
    const GrWriteNormConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
