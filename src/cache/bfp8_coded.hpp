// SPDX-License-Identifier: Apache-2.0

#pragma once

// On-the-fly conversion of raw GGML quant / BF16 / F16 / F32 tile-row strips to uniform bfp8_b
// 1,088 B pages (docs/formats.md § Uniform bfp8_b 1,088 B tile layout).
//
// Each 32-row strip of W [N, K] (K > 0, K % 32 == 0, K % block_elems == 0) converts to K / 32
// bfp8_b pages of 1,088 B (34 * K bytes). Rounding matches tt-metal's pack_as_bfp_tiles<Bfp8_b>
// (tt_metal/impl/data_format/bfp_simd.hpp, bits = 7) bitwise.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::cache::detail {

constexpr std::size_t kBfp8PageBytes = 1088;
constexpr std::uint8_t kMinValidBfp8Exp = 7;
constexpr std::uint8_t kMaxValidBfp8Exp = 254;

struct Bfp8ConvertError {
    std::size_t row = 0;       // 0-based row within the converted strip span
    std::size_t face_col = 0;  // 0-based starting column (multiple of 16) of the offending face row
    std::uint8_t exp = 0;      // 255 = non-finite (NaN/Inf), else out-of-range (< 7)
};

// Bytes of one 32-row output bfp8_b strip of W [N, K] ((K / 32) * 1,088 = 34 * K).
constexpr std::size_t bfp8_strip_bytes(std::size_t cols) noexcept { return (cols / 32) * kBfp8PageBytes; }

// Returns true when `type` is supported for on-the-fly conversion to bfp8_b (all 20 GGML quant types,
// BF16, F16, F32, F8_E4M3; excludes integer types I8/I32/I64).
bool is_bfp8_convertible(gguf::Type type) noexcept;

// Bytes of one 32-row input GGUF strip of type `type` and width `cols`.
// Throws std::invalid_argument if `type` is not convertible or `cols == 0` or `cols % block_elems != 0`.
std::size_t gguf_strip_bytes(gguf::Type type, std::size_t cols);

// Scalar reference converter. Preconditions: is_bfp8_convertible(type), cols > 0, cols % 32 == 0,
// cols % block_elems == 0, src.size() == strips * gguf_strip_bytes(type, cols),
// dst.size() == strips * bfp8_strip_bytes(cols). Returns the first non-finite or out-of-range
// face-row exponent (nonzero e < 7 or e > 254), or std::nullopt on success.
std::optional<Bfp8ConvertError> bfp8_strips_from_gguf_scalar(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

// AVX-512 (F + BW + VL + F16C) converter with identical semantics and preconditions. Caller must
// check host::detail::cpu_features() before calling directly.
std::optional<Bfp8ConvertError> bfp8_strips_from_gguf_avx512(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

// Runtime-dispatching entry point: validates preconditions (throws std::invalid_argument on mismatch)
// and dispatches to AVX-512 when host::detail::cpu_features() supports AVX512F + AVX512BW + AVX512VL + F16C,
// falling back to scalar otherwise.
std::optional<Bfp8ConvertError> bfp8_strips_from_gguf(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

}  // namespace ttiom::cache::detail
