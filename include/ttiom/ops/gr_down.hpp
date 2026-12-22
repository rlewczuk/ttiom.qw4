// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

struct GrDownConfig {
    bool emit_inject = true;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> weight_format = std::nullopt;
};

// In-place cycle-following host tile packers (1-tile scratch + visited bitset).
// Permutes logical [kt, nt] row-major tile order (k * nt + n) <-> K-sharded [nt, kt] tile order (n * kt + k)
// with zero DRAM padding past nt. Requires kt % banks == 0.
void pack_gr_down_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks);
void unpack_gr_down_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks);

// K-sharded WIDTH_SHARDED DRAM memory config for w_down_inject with logical shape [1, 1, N, K]
// and shard shape {N, K / banks} across all DRAM banks (zero padding).
tt::tt_metal::MemoryConfig gr_down_weight_memory_config(
    std::uint32_t k, std::uint32_t n, ttnn::DataType w_dtype, ttnn::MeshDevice& dev);

// Q8Code partner [1,1,N/32,K] UINT16 ROW_MAJOR, WIDTH_SHARDED DRAM, shard {N/32,K/banks}.
tt::tt_metal::MemoryConfig gr_down_scale_memory_config(std::uint32_t k, std::uint32_t n, ttnn::MeshDevice& dev);

// WIDTH_SHARDED L1 memory config for act_out [1, 1, 32, 256] on cores[0..7] of Direct16c (1 tile/core).
tt::tt_metal::MemoryConfig gr_down_act_l1_memory_config(const DenseStreamDeviceInfo& dev);

// 4-core replicated HEIGHT_SHARDED L1 memory config for post_out (CoreRange({0, 0}, {0, 3}), shard {32, 32},
// TTNN tensor shape [1, 1, 128, 32]).
tt::tt_metal::MemoryConfig gr_down_post_l1_memory_config(const DenseStreamDeviceInfo& dev);

// Fused K-sharded split-K GR down projection with SiLU (act_out) and optional 2*sigmoid (post_out).
// Ordinary weights include 1/4 at load and omit scales. Explicit Q8Code requires HiFi4, BFLOAT8_B TILE
// [1,1,N,8192] code in untransposed 32x32 tiles with 16x16 faces and its original binary16 d strips
// (gr_down_scale_memory_config). Within each bank, strip n_tile * kt_per_bank + local_k holds 32
// little-endian words in output lane order. Use the same pack_gr_down_inplace permutation for
// 1088-byte codes and 64-byte strips. The reader folds 1/4 in FP32.
// N is 256 or 288 (zero-fill columns 260..287). FP32 I/O supports 32 rows (DRAM or L1, optional
// live_rows_table) or larger multiples of 32 (interleaved DRAM only, all rows live, one post per row).
void gr_down(
    const ttnn::Tensor& xn,
    const ttnn::Tensor& w_down_inject,
    const ttnn::Tensor& act_out,
    std::optional<ttnn::Tensor> post_out = std::nullopt,
    const GrDownConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    std::optional<ttnn::Tensor> scales = std::nullopt);

}  // namespace ttiom::ops
