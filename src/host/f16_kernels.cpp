// SPDX-License-Identifier: Apache-2.0

#include "host/float_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "ttiom/host/quant_registry.hpp"

namespace ttiom::host::detail {

namespace {

constexpr int kGroupRows = 4;

inline float reduce_sum16(__m512 v) {
    alignas(64) float a[16];
    _mm512_store_ps(a, v);
    const float s0 = (a[0] + a[1]) + (a[2] + a[3]);
    const float s1 = (a[4] + a[5]) + (a[6] + a[7]);
    const float s2 = (a[8] + a[9]) + (a[10] + a[11]);
    const float s3 = (a[12] + a[13]) + (a[14] + a[15]);
    return (s0 + s1) + (s2 + s3);
}

// Computes 4 F16 weight rows (p0..p3, nc active in [1, 4]) against NR FP32 activation rows.
// Every (row, weight_row) executes the exact same cvtph + fmadd + pairwise reduction sequence regardless of NR.
template <int NR>
void f16_dot4(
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
    __m512 acc[4][NR];
    const float* a[NR];
#pragma GCC unroll 4
    for (int r = 0; r < NR; ++r) {
        acc[0][r] = _mm512_setzero_ps();
        acc[1][r] = _mm512_setzero_ps();
        acc[2][r] = _mm512_setzero_ps();
        acc[3][r] = _mm512_setzero_ps();
        a[r] = static_cast<const float*>(x[r]);
    }

    for (int k = 0; k < n_k; k += 16) {
        if (k + kPrefetchElems < n_k) {
            const int pk = k + kPrefetchElems;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + pk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + pk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + pk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + pk), _MM_HINT_T0);
        }
        const __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + k)));
        const __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + k)));
        const __m512 w2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + k)));
        const __m512 w3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + k)));
#pragma GCC unroll 4
        for (int r = 0; r < NR; ++r) {
            const __m512 xv = _mm512_loadu_ps(a[r] + k);
            acc[0][r] = _mm512_fmadd_ps(w0, xv, acc[0][r]);
            acc[1][r] = _mm512_fmadd_ps(w1, xv, acc[1][r]);
            acc[2][r] = _mm512_fmadd_ps(w2, xv, acc[2][r]);
            acc[3][r] = _mm512_fmadd_ps(w3, xv, acc[3][r]);
        }
    }

    for (int r = 0; r < NR; ++r) {
        float* o = y[r] + col_off;
        for (int l = 0; l < nc; ++l) {
            const float sum = reduce_sum16(acc[l][r]);
            if (accumulate) {
                o[l] += sum;
            } else {
                o[l] = sum;
            }
        }
    }
}

using F16Dot4Fn = void (*)(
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

constexpr F16Dot4Fn f16_dot4_table[] = {
    nullptr,
    &f16_dot4<1>,
    &f16_dot4<2>,
    &f16_dot4<3>,
    &f16_dot4<4>,
};

}  // namespace

void f16_matmul_rows(const QuantMatmulArgs& args) {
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
            f16_dot4_table[nr](p0, p1, p2, p3, args.n_k, nc, c - args.c0, args.x + r0, args.y + r0, args.accumulate);
        }
    }
}

}  // namespace ttiom::host::detail
