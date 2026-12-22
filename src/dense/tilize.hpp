// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::dense {

inline constexpr std::uint32_t kTileDim = 32;
inline constexpr std::uint32_t kFaceDim = 16;
inline constexpr std::size_t kBf16TileBytes = std::size_t{kTileDim} * kTileDim * sizeof(std::uint16_t);
inline constexpr std::size_t kFp32TileBytes = std::size_t{kTileDim} * kTileDim * sizeof(float);
inline constexpr std::size_t kBfp8TileBytes = std::size_t{1088};  // 64 exponent bytes + 1,024 sign|magnitude bytes

// Converts finite float32 to bf16 bits (RNE, -0 canonicalized to +0). Throws std::invalid_argument on NaN/Inf/overflow.
std::uint16_t float_to_bf16_finite(float v);

// Canonicalizes -0.0f to +0.0f. Throws std::invalid_argument on NaN/Inf.
float canonicalize_f32_finite(float v);

// Dequantizes `rows` contiguous rows of `cols` elements from `src` (in any supported GGML quant type or F32/F16/BF16)
// into row-major float32 [rows, cols], canonicalizing -0 -> +0 and rejecting non-finite values.
void dequantize_rows_to_f32(
    gguf::Type type, std::span<const std::byte> src, std::uint32_t rows, std::uint32_t cols, std::vector<float>& out);

// Dequantizes `rows` contiguous rows of `cols` elements from `src` into row-major bf16 bytes [rows, cols],
// canonicalizing -0 -> +0 and rejecting non-finite values.
void dequantize_rows_to_bf16(
    gguf::Type type,
    std::span<const std::byte> src,
    std::uint32_t rows,
    std::uint32_t cols,
    std::vector<std::byte>& out);

// Host-only row-major -> TILED_NFACES transforms (docs/formats.md § Dense TILED_NFACES tile layout).
// All functions validate input sizes and non-zero dimensions (throwing std::invalid_argument on mismatch),
// zero-pad to whole 32x32 tiles, and parallelize across tile rows for large outputs (>= 4 MiB).

// Row-major BF16 [R, C] (1-D [C] as R = 1) -> BF16 TILED_NFACES.
void tilize_nk_bf16(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out);

// Row-major F32 [R, C] -> F32 TILED_NFACES.
void tilize_nk_f32(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out);

// Row-major float32 [R, C] narrowed via float_to_bf16_finite -> BF16 TILED_NFACES.
void tilize_nk_f32_to_bf16(std::span<const float> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out);

// Row-major BF16 [valid_n, K] transposed to [K, padded_n] -> BF16 TILED_NFACES.
// Columns [valid_n, padded_n) and any tail to whole 32x32 tiles are zero-padded.
void tilize_kn_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out);

// Row-major float32 [valid_n, K] transposed to [K, padded_n] and narrowed via float_to_bf16_finite -> BF16
// TILED_NFACES.
void tilize_kn_f32_to_bf16(
    std::span<const float> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out);

// Row-major float32 [valid_n, K] transposed to [K, padded_n] -> bfp8_b TILED_NFACES (1,088 B/tile:
// 64 shared-exponent bytes then 1,024 sign|magnitude bytes). Columns [valid_n, padded_n) and any tail to whole
// 32x32 tiles are zero-padded. Throws std::invalid_argument on invalid dimensions, a mismatched source span or
// non-finite values.
void tilize_kn_f32_to_bfp8(
    std::span<const float> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out);

// Row-major F32 [valid_n, K] transposed to [K, padded_n] -> F32 TILED_NFACES.
void tilize_kn_f32(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out);

}  // namespace ttiom::dense
