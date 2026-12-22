// SPDX-License-Identifier: Apache-2.0

// AVX-512 encoder for dense bfp8_b TILED_NFACES tiles (docs/formats.md § Uniform bfp8_b `1,088 B` tile layout).
// Compiled with AVX-512F/BW/VL (CMakeLists.txt); call it only after host::detail::cpu_features() checks them.
// Constant data only, so host_isa_static_init sees no dynamic initializer.

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "dense/tilize.hpp"
#include "host/bfp8_face_encode_avx512.hpp"

namespace ttiom::dense::detail {

namespace {

constexpr std::uint32_t ceil_tiles(std::uint32_t n) { return n == 0U ? 0U : ((n - 1U) / kTileDim) + 1U; }

// Packs 16 fp32 words into 1 shared exponent byte + 16 sign|magnitude bytes, matching
// tt::tt_metal::bfp_simd::row_avx512<7, float> bitwise. Lanes past `cmax` are zero.
inline void pack_bfp8_face_row_avx512(
    const float* src,
    std::uint32_t K,
    const __m512i stride_idx,
    std::uint32_t r,
    std::uint32_t c0,
    std::uint32_t cmax,
    std::uint8_t* exp_out,
    std::uint8_t* codes_out) {
    const __mmask16 mask = static_cast<__mmask16>((1U << cmax) - 1U);
    const float* base = src + (std::size_t{c0} * K) + r;
    const __m512 values = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask, stride_idx, base, 4);
    const host::detail::Bfp8FaceRowAvx512 row = host::detail::encode_bfp8_face_row_avx512(_mm512_castps_si512(values));
    if (__builtin_expect(row.shared == 255U, 0)) {
        throw std::invalid_argument("dense: non-finite value in weight tensor");
    }
    *exp_out = static_cast<std::uint8_t>(row.shared);
    host::detail::store_bfp8_face_codes(codes_out, row.codes);
}

}  // namespace

void tilize_kn_f32_to_bfp8_avx512(
    const float* src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::uint32_t tr_begin,
    std::uint32_t tr_end,
    std::byte* out) {
    const std::uint32_t ct = ceil_tiles(padded_n);
    const int k = static_cast<int>(K);
    const __m512i stride_idx = _mm512_setr_epi32(
        0, k, 2 * k, 3 * k, 4 * k, 5 * k, 6 * k, 7 * k, 8 * k, 9 * k, 10 * k, 11 * k, 12 * k, 13 * k, 14 * k, 15 * k);
    for (std::uint32_t tr = tr_begin; tr < tr_end; ++tr) {
        for (std::uint32_t tc = 0U; tc < ct; ++tc) {
            auto* page = reinterpret_cast<std::uint8_t*>(out + ((std::size_t{tr} * ct + tc) * kBfp8TileBytes));
            for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                const std::uint32_t r0 = (tr * kTileDim) + (fy * kFaceDim);
                for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                    const std::uint32_t c0 = (tc * kTileDim) + (fx * kFaceDim);
                    const std::uint32_t f = (2U * fy) + fx;
                    std::uint8_t* exp_dst = page + (std::size_t{16} * f);
                    std::uint8_t* codes_dst = page + 64U + (std::size_t{256} * f);
                    if (r0 >= K || c0 >= valid_n) {
                        std::memset(exp_dst, 0, 16);
                        std::memset(codes_dst, 0, 256);
                        continue;
                    }
                    const std::uint32_t rmax = std::min(kFaceDim, K - r0);
                    const std::uint32_t cmax = std::min(kFaceDim, valid_n - c0);
                    for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                        pack_bfp8_face_row_avx512(
                            src, K, stride_idx, r0 + fr, c0, cmax, exp_dst + fr, codes_dst + (16U * fr));
                    }
                    if (rmax < kFaceDim) {
                        std::memset(exp_dst + rmax, 0, kFaceDim - rmax);
                        std::memset(codes_dst + (16U * rmax), 0, 256U - (16U * rmax));
                    }
                }
            }
        }
    }
}

}  // namespace ttiom::dense::detail
