// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared scalar face-row encode for uniform bfp8_b 1,088 B pages (docs/formats.md § Uniform bfp8_b tile
// layout). CACHE's GGUF converter and DENSE's FP32 tilizer both use it so their bytes match tt-metal's
// pack_as_bf_tiles<Bfp8_b> from one implementation. Callers keep their own input transport and
// exponent-range policy.

#include <algorithm>
#include <cstdint>

namespace ttiom::host::detail {

inline constexpr std::uint32_t kBfp8FaceDim = 16U;
inline constexpr std::uint32_t kBfp8MaxCode = 127U;

// Maximum biased FP32 exponent over the 16 face-row words (0 when all are zero/subnormal).
inline std::uint32_t bfp8_face_shared_exponent(const std::uint32_t (&words)[kBfp8FaceDim]) noexcept {
    std::uint32_t shared = 0;
    for (std::uint32_t w : words) {
        shared = std::max(shared, (w >> 23U) & 0xFFU);
    }
    return shared;
}

// One FP32 word to a bfp8_b sign|magnitude code for a face row with biased shared exponent `shared`,
// matching tt::tt_metal::bfp_simd::row_scalar<7, float>: align to `shared`, round to nearest even at the
// 7-bit boundary, saturate at 127, flush exponent-zero lanes, and suppress sign on zero.
inline std::uint8_t bfp8_face_code(std::uint32_t word, std::uint32_t shared) noexcept {
    constexpr std::uint32_t kShift = 24U - 7U;
    constexpr std::uint32_t kRound = (1U << (kShift - 1U)) - 1U;
    const std::uint32_t exponent = (word >> 23U) & 0xFFU;
    const std::uint32_t diff = shared - exponent;
    std::uint32_t mantissa = (word & 0x7FFFFFU) | 0x800000U;
    mantissa = diff >= 32U ? 0U : (mantissa >> diff);
    mantissa = (mantissa + kRound + ((mantissa >> kShift) & 1U)) >> kShift;
    mantissa = exponent != 0U ? std::min(mantissa, kBfp8MaxCode) : 0U;
    return static_cast<std::uint8_t>(mantissa != 0U ? (mantissa | ((word >> 31U) << 7U)) : 0U);
}

// Writes the 16 sign|magnitude codes for a face row whose shared exponent is `shared`.
inline void bfp8_face_codes(
    const std::uint32_t (&words)[kBfp8FaceDim], std::uint32_t shared, std::uint8_t* codes_out) noexcept {
    for (std::uint32_t j = 0; j < kBfp8FaceDim; ++j) {
        codes_out[j] = bfp8_face_code(words[j], shared);
    }
}

}  // namespace ttiom::host::detail
