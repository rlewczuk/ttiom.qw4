// SPDX-License-Identifier: Apache-2.0

#include "host/card_host_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ttiom::host::detail::card {

namespace {

constexpr int kPrefetchTiles = 8;
constexpr int kBfp4MaxNR = 8;
constexpr int kBfp8MaxNR = 6;

// Constant byte table, not an __m128i/__m512i global: dynamic initializers in ISA TUs would execute AVX-512
// instructions before main (guarded by CTest host_isa_static_init).
alignas(16) constexpr std::int8_t kBfp4NibLut[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7};

inline float float_of(std::uint32_t bits) {
    float f = 0.0F;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Exact IEEE-754 float for 2^(e - 129), e in [1, 255].
inline float bfp4_scale(int e) {
    const std::uint32_t bits =
        (e >= 3) ? (static_cast<std::uint32_t>(e - 2) << 23U) : (0x00800000U >> static_cast<unsigned>(3 - e));
    return float_of(bits);
}

// Exact IEEE-754 float for 2^(e - 133), e in [1, 255].
inline float bfp8_scale(int e) {
    const std::uint32_t bits =
        (e >= 7) ? (static_cast<std::uint32_t>(e - 6) << 23U) : (0x00800000U >> static_cast<unsigned>(7 - e));
    return float_of(bits);
}

inline __m512 unpack_bfp4_row(const std::byte* row_nib, __m128i lut16) {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_nib));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw8, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), m4);
    const __m128i idx = _mm_unpacklo_epi8(lo, hi);
    const __m128i s8 = _mm_shuffle_epi8(lut16, idx);
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(s8));
}

inline __m512 unpack_bfp8_row(const std::byte* row_mag, float scale) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_mag));
    const __m512i u32 = _mm512_cvtepu8_epi32(raw);
    const __m512 mag = _mm512_cvtepi32_ps(_mm512_and_si512(u32, _mm512_set1_epi32(0x7F)));
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(u32, _mm512_set1_epi32(0x80)), 24);
    const __m512 signed_val = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(mag), sign));
    return _mm512_mul_ps(signed_val, _mm512_set1_ps(scale));
}

template <int NR>
void dot_bfp4_kn(const std::byte* slice, int nt_idx, int kt, const float* const* xs, float* const* out) {
    __m512 acc_lo[NR];
    __m512 acc_hi[NR];
#pragma GCC unroll 8
    for (int r = 0; r < NR; ++r) {
        acc_lo[r] = _mm512_setzero_ps();
        acc_hi[r] = _mm512_setzero_ps();
    }

    const __m128i lut16 = _mm_load_si128(reinterpret_cast<const __m128i*>(kBfp4NibLut));
    const std::byte* nt_base = slice + static_cast<std::size_t>(nt_idx) * static_cast<std::size_t>(kt) * 576U;

    for (int kt_idx = 0; kt_idx < kt; ++kt_idx) {
        if (kt_idx + kPrefetchTiles < kt) {
            const char* p =
                reinterpret_cast<const char*>(nt_base) + static_cast<std::size_t>(kt_idx + kPrefetchTiles) * 576U;
            for (int l = 0; l < 576; l += 64) {
                _mm_prefetch(p + l, _MM_HINT_T1);
            }
        }
        const std::byte* tile = nt_base + static_cast<std::size_t>(kt_idx) * 576U;
        const std::size_t k_base = static_cast<std::size_t>(kt_idx) * 32U;

        for (int f = 0; f < 4; ++f) {
            const std::size_t k_face = k_base + static_cast<std::size_t>((f / 2) * 16);
            const bool hi_n = (f & 1) != 0;
            const std::byte* f_exp = tile + static_cast<std::size_t>(f) * 16U;
            const std::byte* f_nib = tile + 64U + static_cast<std::size_t>(f) * 128U;
            for (int fr = 0; fr < 16; ++fr) {
                const int e = std::to_integer<int>(f_exp[fr]);
                if (e == 0) {
                    continue;
                }
                const float scale = bfp4_scale(e);
                const __m512 w = unpack_bfp4_row(f_nib + static_cast<std::size_t>(fr) * 8U, lut16);
                const std::size_t k_idx = k_face + static_cast<std::size_t>(fr);
                if (!hi_n) {
#pragma GCC unroll 8
                    for (int r = 0; r < NR; ++r) {
                        const __m512 xk = _mm512_set1_ps(xs[r][k_idx] * scale);
                        acc_lo[r] = _mm512_fmadd_ps(xk, w, acc_lo[r]);
                    }
                } else {
#pragma GCC unroll 8
                    for (int r = 0; r < NR; ++r) {
                        const __m512 xk = _mm512_set1_ps(xs[r][k_idx] * scale);
                        acc_hi[r] = _mm512_fmadd_ps(xk, w, acc_hi[r]);
                    }
                }
            }
        }
    }

#pragma GCC unroll 8
    for (int r = 0; r < NR; ++r) {
        _mm512_storeu_ps(out[r], acc_lo[r]);
        _mm512_storeu_ps(out[r] + 16, acc_hi[r]);
    }
}

using Bfp4DotFn = void (*)(const std::byte*, int, int, const float* const*, float* const*);

constexpr Bfp4DotFn kBfp4Table[kBfp4MaxNR + 1] = {
    nullptr,
    &dot_bfp4_kn<1>,
    &dot_bfp4_kn<2>,
    &dot_bfp4_kn<3>,
    &dot_bfp4_kn<4>,
    &dot_bfp4_kn<5>,
    &dot_bfp4_kn<6>,
    &dot_bfp4_kn<7>,
    &dot_bfp4_kn<8>,
};

template <int NR>
void dot_bfp8_nk(const std::byte* slice, int tr, int ct, const float* const* xs, float* const* out) {
    const std::byte* row_base = slice + static_cast<std::size_t>(tr) * static_cast<std::size_t>(ct) * 1088U;

    for (int g = 0; g < 8; ++g) {
        const int half = g / 4;
        const int i_face = half * 16;
        const int fr0 = (g % 4) * 4;
        const int f0 = half * 2;
        const int f1 = f0 + 1;

        __m512 acc[4][NR];
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
#pragma GCC unroll 6
            for (int r = 0; r < NR; ++r) {
                acc[k][r] = _mm512_setzero_ps();
            }
        }

        for (int tc = 0; tc < ct; ++tc) {
            if (g == 0 && tc + kPrefetchTiles < ct) {
                const char* p =
                    reinterpret_cast<const char*>(row_base) + static_cast<std::size_t>(tc + kPrefetchTiles) * 1088U;
                for (int l = 0; l < 1088; l += 64) {
                    _mm_prefetch(p + l, _MM_HINT_T1);
                }
            }
            const std::byte* tile = row_base + static_cast<std::size_t>(tc) * 1088U;
            const std::size_t k_base = static_cast<std::size_t>(tc) * 32U;

            __m512 x_lo[NR];
            __m512 x_hi[NR];
#pragma GCC unroll 6
            for (int r = 0; r < NR; ++r) {
                x_lo[r] = _mm512_loadu_ps(xs[r] + k_base);
                x_hi[r] = _mm512_loadu_ps(xs[r] + k_base + 16U);
            }

            const std::byte* exp0 = tile + static_cast<std::size_t>(f0) * 16U;
            const std::byte* mag0 = tile + 64U + static_cast<std::size_t>(f0) * 256U;
            const std::byte* exp1 = tile + static_cast<std::size_t>(f1) * 16U;
            const std::byte* mag1 = tile + 64U + static_cast<std::size_t>(f1) * 256U;

#pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const int fr = fr0 + k;
                const int e0 = std::to_integer<int>(exp0[fr]);
                if (e0 != 0) {
                    const __m512 w0 = unpack_bfp8_row(mag0 + static_cast<std::size_t>(fr) * 16U, bfp8_scale(e0));
#pragma GCC unroll 6
                    for (int r = 0; r < NR; ++r) {
                        acc[k][r] = _mm512_fmadd_ps(w0, x_lo[r], acc[k][r]);
                    }
                }
                const int e1 = std::to_integer<int>(exp1[fr]);
                if (e1 != 0) {
                    const __m512 w1 = unpack_bfp8_row(mag1 + static_cast<std::size_t>(fr) * 16U, bfp8_scale(e1));
#pragma GCC unroll 6
                    for (int r = 0; r < NR; ++r) {
                        acc[k][r] = _mm512_fmadd_ps(w1, x_hi[r], acc[k][r]);
                    }
                }
            }
        }

#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            const int out_idx = i_face + fr0 + k;
#pragma GCC unroll 6
            for (int r = 0; r < NR; ++r) {
                out[r][out_idx] = _mm512_reduce_add_ps(acc[k][r]);
            }
        }
    }
}

using Bfp8DotFn = void (*)(const std::byte*, int, int, const float* const*, float* const*);

constexpr Bfp8DotFn kBfp8Table[kBfp8MaxNR + 1] = {
    nullptr,
    &dot_bfp8_nk<1>,
    &dot_bfp8_nk<2>,
    &dot_bfp8_nk<3>,
    &dot_bfp8_nk<4>,
    &dot_bfp8_nk<5>,
    &dot_bfp8_nk<6>,
};

// Cody-Waite AVX-512 exp (~1 ulp over silu range), matching mxfp4_kernels.cpp.
inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0F)), _mm512_set1_ps(-87.0F));
    const __m512 n = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341F)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375F), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4F), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4F);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1F));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, _mm512_add_ps(r, _mm512_set1_ps(1.0F)));
    return _mm512_scalef_ps(p, n);
}

}  // namespace

void bfp4_kn_rows_dot(
    const std::byte* slice, int nt_idx, int kt, int n_rows, const float* const* xs, float* const* out) {
    for (int r0 = 0; r0 < n_rows; r0 += kBfp4MaxNR) {
        const int n = std::min(kBfp4MaxNR, n_rows - r0);
        kBfp4Table[n](slice, nt_idx, kt, xs + r0, out + r0);
    }
}

void bfp8_nk_rows_dot(const std::byte* slice, int tr, int ct, int n_rows, const float* const* xs, float* const* out) {
    for (int r0 = 0; r0 < n_rows; r0 += kBfp8MaxNR) {
        const int n = std::min(kBfp8MaxNR, n_rows - r0);
        kBfp8Table[n](slice, tr, ct, xs + r0, out + r0);
    }
}

void swiglu_block_fp32(const float* g, const float* u, float weight, float limit, float* h) {
    const __m512 wv = _mm512_set1_ps(weight);
    const __m512 one = _mm512_set1_ps(1.0F);
    const __m512 zero = _mm512_setzero_ps();
    if (limit == 0.0F) {
        for (int i = 0; i < 32; i += 16) {
            const __m512 gv = _mm512_loadu_ps(g + i);
            const __m512 uv = _mm512_loadu_ps(u + i);
            const __m512 silu = _mm512_div_ps(gv, _mm512_add_ps(one, exp512(_mm512_sub_ps(zero, gv))));
            _mm512_storeu_ps(h + i, _mm512_mul_ps(wv, _mm512_mul_ps(silu, uv)));
        }
        return;
    }
    const __m512 lim = _mm512_set1_ps(limit);
    const __m512 neg = _mm512_set1_ps(-limit);
    for (int i = 0; i < 32; i += 16) {
        const __m512 gv = _mm512_min_ps(_mm512_loadu_ps(g + i), lim);
        const __m512 uv = _mm512_max_ps(_mm512_min_ps(_mm512_loadu_ps(u + i), lim), neg);
        const __m512 silu = _mm512_div_ps(gv, _mm512_add_ps(one, exp512(_mm512_sub_ps(zero, gv))));
        _mm512_storeu_ps(h + i, _mm512_mul_ps(wv, _mm512_mul_ps(silu, uv)));
    }
}

}  // namespace ttiom::host::detail::card
