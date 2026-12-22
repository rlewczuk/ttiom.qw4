// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include <tt-metalium/base_types.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

enum class QsaProjKind : std::uint8_t {
    QGate,
    K,
    V,
    IndexQK,
};

// In both row modes, only QGate, K and V accept explicit Q8Code with HiFi4.
// Pack the same RoPE-permuted columns (QGate: 256 q then 256 gate per head) in both streams.
// For B=8 banks, T=N/(32*B), K=2048, use WIDTH_SHARDED DRAM BankLocalNMajor
// BFLOAT8_B TILE [..., T*32, B*K] codes and UINT16 ROW_MAJOR [1,1,T,B*K] scales
// (q8_code_scale_memory_config). Each local (N tile, K tile) has 32 binary16
// words in output order. All ordinary formats, including IndexQK, omit scales.
struct QsaProjBlock {
    QsaProjKind kind;
    const ttnn::Tensor* weight = nullptr;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::optional<WeightFormat> weight_format = std::nullopt;
    std::optional<ttnn::Tensor> scales = std::nullopt;
};

struct QsaProjOutputs {
    ttnn::Tensor q;
    ttnn::Tensor gate;
    ttnn::Tensor k;
    ttnn::Tensor v;
    ttnn::Tensor ix_qk;
};

struct QsaProjConfig {
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    std::uint32_t blk_k = 0;
    std::uint32_t ring_depth = 0;
};

// In-place host packer wrapping OP-DENSE-STREAM BankLocalNMajor for a QSA projection weight.
// Preserves per-head RoPE column ordering and zeroes unused padded bank slots (e.g. IndexQK nt=20).
void pack_qsa_proj_weights_inplace(
    QsaProjKind kind,
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t k,
    std::uint32_t n,
    std::uint32_t banks);

// DRAM WIDTH_SHARDED BankLocalNMajor memory config for a QSA projection weight.
tt::tt_metal::MemoryConfig qsa_proj_weight_memory_config(
    QsaProjKind kind,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    ttnn::MeshDevice& mesh_dev,
    const QsaProjConfig& cfg = {});

// Single-pass coordinated QSA input projections over BankLocalNMajor weights:
// reads x once and produces q, gate (split inline from QGate), k, v (BF16), and ix_qk (640 cols).
// Supports R = 32 decode (Direct16c L1 or DRAM x, optional live_rows_table) and R = 32 * M_tiles prefill (DRAM x).
void qsa_proj(
    const ttnn::Tensor& x,
    std::span<const QsaProjBlock> blocks,
    const QsaProjOutputs& out,
    const QsaProjConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
