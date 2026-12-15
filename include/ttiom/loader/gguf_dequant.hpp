// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <span>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::gguf {

// Dequantizes `n` contiguous elements of `type` from `src` into `dst[0..n)`.
// Supports F32, F16, BF16, F8_E4M3, and all 20 GGML quant types matching ggml's reference formulas.
// Throws std::invalid_argument if `type` is unsupported (e.g. I8/I32/I64), `n % block_elems != 0`,
// `src` is smaller than `(n / block_elems) * block_bytes`, or `dst.size() < n`.
void dequantize_row(Type type, std::span<const std::byte> src, std::span<float> dst, std::size_t n);

}  // namespace ttiom::gguf
