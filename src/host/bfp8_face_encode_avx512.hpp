// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared AVX-512 face-row encode for uniform bfp8_b 1,088 B pages. Include only from TUs compiled with
// AVX-512F/BW/VL local flags; callers keep their input transport/masking and exponent-range policy.

#include <immintrin.h>

#include <cstdint>

namespace ttiom::host::detail {

struct Bfp8FaceRowAvx512 {
    std::uint32_t shared;  // maximum biased exponent over the 16 lanes (0 when all zero/subnormal)
    __m128i codes;         // 16 sign|magnitude code bytes
};

// 16 FP32 words to the shared exponent and sign|magnitude codes, matching
// tt::tt_metal::bfp_simd::row_avx512<7, float> bitwise.
inline Bfp8FaceRowAvx512 encode_bfp8_face_row_avx512(__m512i words) noexcept {
    const __m512i exps = _mm512_and_si512(_mm512_srli_epi32(words, 23), _mm512_set1_epi32(255));
    const __m256i max8 = _mm256_max_epu32(_mm512_castsi512_si256(exps), _mm512_extracti64x4_epi64(exps, 1));
    __m128i max4 = _mm_max_epu32(_mm256_castsi256_si128(max8), _mm256_extracti128_si256(max8, 1));
    max4 = _mm_max_epu32(max4, _mm_shuffle_epi32(max4, 0x4E));
    max4 = _mm_max_epu32(max4, _mm_shuffle_epi32(max4, 0xB1));
    const auto shared = static_cast<std::uint32_t>(_mm_cvtsi128_si32(max4));

    __m512i mantissa = _mm512_ternarylogic_epi32(words, _mm512_set1_epi32(0x7FFFFF), _mm512_set1_epi32(0x800000), 0xEA);
    mantissa = _mm512_srlv_epi32(mantissa, _mm512_sub_epi32(_mm512_broadcastd_epi32(max4), exps));
    const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(mantissa, 17), _mm512_set1_epi32(1));
    mantissa =
        _mm512_srli_epi32(_mm512_add_epi32(mantissa, _mm512_add_epi32(odd, _mm512_set1_epi32((1U << 16) - 1))), 17);
    mantissa = _mm512_min_epu32(mantissa, _mm512_set1_epi32(127));
    const __mmask16 valid = _mm512_cmpneq_epi32_mask(exps, _mm512_setzero_si512()) &
                            _mm512_cmpneq_epi32_mask(mantissa, _mm512_setzero_si512());
    const __m512i sign = _mm512_slli_epi32(_mm512_srli_epi32(words, 31), 7);
    const __m512i codes = _mm512_maskz_mov_epi32(valid, _mm512_or_si512(mantissa, sign));
    return Bfp8FaceRowAvx512{.shared = shared, .codes = _mm512_cvtepi32_epi8(codes)};
}

// Stores the 16 codes to `codes_out`.
inline void store_bfp8_face_codes(std::uint8_t* codes_out, __m128i codes) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(codes_out), codes);
}

}  // namespace ttiom::host::detail
