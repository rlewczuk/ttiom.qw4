// SPDX-License-Identifier: Apache-2.0

// Converts raw 32-row GGUF expert strips (any is_bfp8_convertible GGML quant type) into native
// kn-oriented Bfp4_b tiles (576 B/tile, N-major order, 16-element shared exponents along N) for
// bfp4_slot_matmul.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::cache::detail {

inline constexpr std::size_t kBfp4PageBytes = 576;

inline constexpr std::size_t bfp4_strip_bytes(std::size_t cols) noexcept { return (cols / 32) * kBfp4PageBytes; }

struct Bfp4ConvertError {
    std::size_t row = 0;
    std::size_t col = 0;
    std::uint8_t exp = 0;
};

// Converts strips of 32 output rows (N) x cols (K) from GGUF type into kt = cols/32 kn-oriented
// 576 B Bfp4_b tiles per strip (shared exponents along the 16-element N face rows).
std::optional<Bfp4ConvertError> bfp4_kn_strips_from_gguf(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

}  // namespace ttiom::cache::detail
