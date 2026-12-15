// SPDX-License-Identifier: Apache-2.0

#include "host/float_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "ttiom/host/quant_registry.hpp"

namespace ttiom::host::detail {

namespace {

constexpr int kGroupRows = 8;

inline __m512i load_4x128(
    const std::uint16_t* p0, const std::uint16_t* p1, const std::uint16_t* p2, const std::uint16_t* p3) {
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1));
    const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2));
    const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3));
    return _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(q0), q1, 1), q2, 2), q3, 3);
}

// Computes 4 BF16 weight rows (p0..p3, nc active in [1, 4]) against NR BF16 activation rows.
// Every (row, weight_row) executes the exact same vdpbf16ps and reduction sequence regardless of NR.
template <int NR>
void bf16_dot4(
    const std::uint16_t* p0,
    const std::uint16_t* p1,
    const std::uint16_t* p2,
    const std::uint16_t* p3,
    int n_k,
    int nc,
    int col_off,
    const void* const* x,
    float* const* y,
    bool accumulate) {
    constexpr int kPrefetchElems = 256;
    __m512 acc[NR];
    const std::uint16_t* a[NR];
#pragma GCC unroll 8
    for (int r = 0; r < NR; ++r) {
        acc[r] = _mm512_setzero_ps();
        a[r] = static_cast<const std::uint16_t*>(x[r]);
    }

    for (int k = 0; k < n_k; k += 32) {
        if (k + kPrefetchElems < n_k) {
            const int pk = k + kPrefetchElems;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + pk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + pk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + pk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + pk), _MM_HINT_T0);
        }
        const __m512i w0 = load_4x128(p0 + k, p1 + k, p2 + k, p3 + k);
        const __m512i w1 = load_4x128(p0 + k + 8, p1 + k + 8, p2 + k + 8, p3 + k + 8);
        const __m512i w2 = load_4x128(p0 + k + 16, p1 + k + 16, p2 + k + 16, p3 + k + 16);
        const __m512i w3 = load_4x128(p0 + k + 24, p1 + k + 24, p2 + k + 24, p3 + k + 24);
#pragma GCC unroll 8
        for (int r = 0; r < NR; ++r) {
            const std::uint16_t* ar = a[r] + k;
            const __m512i x0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar)));
            const __m512i x1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar + 8)));
            const __m512i x2 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar + 16)));
            const __m512i x3 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar + 24)));
            __m512& A = acc[r];
            A = _mm512_dpbf16_ps(A, (__m512bh)w0, (__m512bh)x0);
            A = _mm512_dpbf16_ps(A, (__m512bh)w1, (__m512bh)x1);
            A = _mm512_dpbf16_ps(A, (__m512bh)w2, (__m512bh)x2);
            A = _mm512_dpbf16_ps(A, (__m512bh)w3, (__m512bh)x3);
        }
    }

    for (int r = 0; r < NR; ++r) {
        alignas(64) float va[16];
        _mm512_store_ps(va, acc[r]);
        float* o = y[r] + col_off;
        for (int l = 0; l < nc; ++l) {
            const float sum = (va[4 * l] + va[4 * l + 1]) + (va[4 * l + 2] + va[4 * l + 3]);
            if (accumulate) {
                o[l] += sum;
            } else {
                o[l] = sum;
            }
        }
    }
}

using Bf16Dot4Fn = void (*)(
    const std::uint16_t*,
    const std::uint16_t*,
    const std::uint16_t*,
    const std::uint16_t*,
    int,
    int,
    int,
    const void* const*,
    float* const*,
    bool);

constexpr Bf16Dot4Fn bf16_dot4_table[] = {
    nullptr,
    &bf16_dot4<1>,
    &bf16_dot4<2>,
    &bf16_dot4<3>,
    &bf16_dot4<4>,
    &bf16_dot4<5>,
    &bf16_dot4<6>,
    &bf16_dot4<7>,
    &bf16_dot4<8>,
};

}  // namespace

void bf16_matmul_rows(const QuantMatmulArgs& args) {
    if (args.n_rows <= 0 || args.c1 <= args.c0) {
        return;
    }
    const auto* base = static_cast<const std::uint8_t*>(args.weights);
    for (int c = args.c0; c < args.c1; c += 4) {
        const int nc = std::min(4, args.c1 - c);
        const auto* p0 = reinterpret_cast<const std::uint16_t*>(base + static_cast<std::size_t>(c) * args.row_bytes);
        const auto* p1 =
            nc > 1 ? reinterpret_cast<const std::uint16_t*>(base + static_cast<std::size_t>(c + 1) * args.row_bytes)
                   : p0;
        const auto* p2 =
            nc > 2 ? reinterpret_cast<const std::uint16_t*>(base + static_cast<std::size_t>(c + 2) * args.row_bytes)
                   : p0;
        const auto* p3 =
            nc > 3 ? reinterpret_cast<const std::uint16_t*>(base + static_cast<std::size_t>(c + 3) * args.row_bytes)
                   : p0;
        for (int r0 = 0; r0 < args.n_rows; r0 += kGroupRows) {
            const int nr = std::min(kGroupRows, args.n_rows - r0);
            bf16_dot4_table[nr](p0, p1, p2, p3, args.n_k, nc, c - args.c0, args.x + r0, args.y + r0, args.accumulate);
        }
    }
}

}  // namespace ttiom::host::detail
