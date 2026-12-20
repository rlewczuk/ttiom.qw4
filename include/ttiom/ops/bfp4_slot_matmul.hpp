// SPDX-License-Identifier: Apache-2.0

// Native Bfp4_b slot-indexed expert matmul: each slot holds W [K, N] in kn orientation (16-element
// shared exponents along N, matching Tensix-layout GPTQ) as P = (K/32) * (N/32) pages of 576 B
// (144 uint32 words), stored N-major: page c * kt + k is tile (k, c) for c in [0, nt), k in [0, kt).
// Supports scan and grouped modes (with kBfp4Pad = 0xFFFF padding, shared-x multicast, and
// group-parallel distribution) and configurable MathFidelity.

#pragma once

#include <cstdint>

#include <tt-metalium/base_types.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/slot_mode.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kBfp4PageBytes = 576;
inline constexpr std::uint32_t kBfp4PageWords = 144;
inline constexpr std::uint16_t kBfp4Pad = 0xFFFF;

// 5-arg overload (LoFi) matches ttiom::moe::HotKernel without wrapper glue.
void bfp4_slot_matmul(
    SlotMode mode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select, const ttnn::Tensor& out);

void bfp4_slot_matmul(
    SlotMode mode,
    const ttnn::Tensor& x,
    const ttnn::Tensor& w,
    const ttnn::Tensor& select,
    const ttnn::Tensor& out,
    tt::tt_metal::MathFidelity fidelity);

}  // namespace ttiom::ops
