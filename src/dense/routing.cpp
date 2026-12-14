// SPDX-License-Identifier: Apache-2.0

#include "dense/routing.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include "ttiom/host/thread_pool.hpp"

namespace ttiom::dense {

namespace {

constexpr std::size_t kParallelRows = 128;
constexpr std::size_t kChunkRows = 64;

bool is_all_zero(const float* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] != 0.0f) {
            return false;
        }
    }
    return true;
}

inline void insert_tail(
    float* __restrict__ top_b, std::int32_t* __restrict__ top_id, std::size_t m, float b, std::size_t id) {
    if (!(b > top_b[m - 1])) {
        return;
    }
    std::size_t at = m - 1;
    for (; at > 0 && b > top_b[at - 1]; --at) {
        top_b[at] = top_b[at - 1];
        top_id[at] = top_id[at - 1];
    }
    top_b[at] = b;
    top_id[at] = static_cast<std::int32_t>(id);
}

template <bool kZeroBias>
std::size_t scan_sse2(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    std::size_t m,
    std::size_t n,
    float* __restrict__ top_b,
    std::int32_t* __restrict__ top_id) {
    std::size_t i = m;
#if defined(__SSE2__)
    __m128 vthresh = _mm_set1_ps(top_b[m - 1]);
    if constexpr (kZeroBias) {
        for (; i + 8 <= n; i += 8) {
            const unsigned m0 = static_cast<unsigned>(_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(scores + i), vthresh)));
            const unsigned m1 =
                static_cast<unsigned>(_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(scores + i + 4), vthresh)));
            unsigned mask = m0 | (m1 << 4);
            if (mask != 0U) {
                while (mask != 0U) {
                    const unsigned lane = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= mask - 1U;
                    const std::size_t idx = i + lane;
                    insert_tail(top_b, top_id, m, scores[idx], idx);
                }
                vthresh = _mm_set1_ps(top_b[m - 1]);
            }
        }
    }
    for (; i + 4 <= n; i += 4) {
        const __m128 vb =
            kZeroBias ? _mm_loadu_ps(scores + i) : _mm_add_ps(_mm_loadu_ps(scores + i), _mm_loadu_ps(bias + i));
        unsigned mask = static_cast<unsigned>(_mm_movemask_ps(_mm_cmpgt_ps(vb, vthresh)));
        if (mask != 0U) {
            while (mask != 0U) {
                const unsigned lane = static_cast<unsigned>(std::countr_zero(mask));
                mask &= mask - 1U;
                const std::size_t idx = i + lane;
                insert_tail(top_b, top_id, m, kZeroBias ? scores[idx] : scores[idx] + bias[idx], idx);
            }
            vthresh = _mm_set1_ps(top_b[m - 1]);
        }
    }
#else
    (void)scores;
    (void)bias;
    (void)n;
    (void)top_b;
    (void)top_id;
#endif
    return i;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <bool kZeroBias>
__attribute__((target("avx2"))) std::size_t scan_avx2(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    std::size_t m,
    std::size_t n,
    float* __restrict__ top_b,
    std::int32_t* __restrict__ top_id) {
    std::size_t i = m;
    __m256 vthresh = _mm256_set1_ps(top_b[m - 1]);
    if constexpr (kZeroBias) {
        for (; i + 16 <= n; i += 16) {
            const unsigned m0 = static_cast<unsigned>(
                _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(scores + i), vthresh, _CMP_GT_OQ)));
            const unsigned m1 = static_cast<unsigned>(
                _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(scores + i + 8), vthresh, _CMP_GT_OQ)));
            unsigned mask = m0 | (m1 << 8);
            if (mask != 0U) {
                while (mask != 0U) {
                    const unsigned lane = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= mask - 1U;
                    const std::size_t idx = i + lane;
                    insert_tail(top_b, top_id, m, scores[idx], idx);
                }
                vthresh = _mm256_set1_ps(top_b[m - 1]);
            }
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 vb = kZeroBias ? _mm256_loadu_ps(scores + i)
                                    : _mm256_add_ps(_mm256_loadu_ps(scores + i), _mm256_loadu_ps(bias + i));
        unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(vb, vthresh, _CMP_GT_OQ)));
        if (mask != 0U) {
            while (mask != 0U) {
                const unsigned lane = static_cast<unsigned>(std::countr_zero(mask));
                mask &= mask - 1U;
                const std::size_t idx = i + lane;
                insert_tail(top_b, top_id, m, kZeroBias ? scores[idx] : scores[idx] + bias[idx], idx);
            }
            vthresh = _mm256_set1_ps(top_b[m - 1]);
        }
    }
    return i;
}
#endif

template <bool kZeroBias, bool kInlineBuf, bool kUseAvx2>
void route_range(
    const float* __restrict__ staging,
    std::size_t width,
    std::size_t row_begin,
    std::size_t row_end,
    const float* __restrict__ bias,
    std::size_t n,
    std::size_t k,
    std::size_t a,
    float route_scale,
    std::int32_t* __restrict__ picks,
    float* __restrict__ weights,
    std::int32_t* __restrict__ alternates,
    float* __restrict__ alternate_weights) {
    const std::size_t m = k + a;
    // Per row one pass over the scores in ascending id, keeping the best m in order: an id enters only when its biased
    // score is strictly above the m-th's, before the first kept entry it strictly exceeds. The order (biased score
    // descending, ties to the lower id) is a strict total order on distinct ids, so the m ids are a partial sort's.
    // No allocation for m <= kInline (both Models' k + alternates).
    constexpr std::size_t kInline = 32;
    std::array<float, kInline> top_b_inline{};
    std::array<std::int32_t, kInline> top_id_inline{};
    std::vector<float> top_b_heap;
    std::vector<std::int32_t> top_id_heap;
    if constexpr (!kInlineBuf) {
        top_b_heap.resize(m);
        top_id_heap.resize(m);
    }
    float* __restrict__ const top_b = kInlineBuf ? top_b_inline.data() : top_b_heap.data();
    std::int32_t* __restrict__ const top_id = kInlineBuf ? top_id_inline.data() : top_id_heap.data();
    for (std::size_t r = row_begin; r < row_end; ++r) {
        const float* __restrict__ const scores = staging + (r * width) + width - n;
        for (std::size_t i = 0; i < m; ++i) {
            const float b = kZeroBias ? scores[i] : scores[i] + bias[i];
            std::size_t at = i;
            for (; at > 0 && b > top_b[at - 1]; --at) {
                top_b[at] = top_b[at - 1];
                top_id[at] = top_id[at - 1];
            }
            top_b[at] = b;
            top_id[at] = static_cast<std::int32_t>(i);
        }
        std::size_t i = m;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if constexpr (kUseAvx2) {
            i = scan_avx2<kZeroBias>(scores, bias, m, n, top_b, top_id);
        } else {
            i = scan_sse2<kZeroBias>(scores, bias, m, n, top_b, top_id);
        }
#else
        i = scan_sse2<kZeroBias>(scores, bias, m, n, top_b, top_id);
#endif
        for (; i < n; ++i) {
            insert_tail(top_b, top_id, m, kZeroBias ? scores[i] : scores[i] + bias[i], i);
        }
        float sum = 0.0f;
        for (std::size_t j = 0; j < k; ++j) {
            sum += scores[top_id[j]];
        }
        for (std::size_t j = 0; j < k; ++j) {
            picks[(r * k) + j] = top_id[j];
            weights[(r * k) + j] = scores[top_id[j]] / (sum + 1e-20f) * route_scale;
        }
        for (std::size_t j = 0; j < a; ++j) {
            const std::int32_t id = top_id[k + j];
            alternates[(r * a) + j] = id;
            alternate_weights[(r * a) + j] = scores[id] / (sum + 1e-20f) * route_scale;
        }
    }
}

void route_rows_impl(
    testing::RouteIsa isa,
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights,
    host::ThreadPool* pool) {
    const std::size_t n = bias.size();
    const auto k = static_cast<std::size_t>(params.k);
    if (rows < 1 || staging.size() % static_cast<std::size_t>(rows) != 0) {
        throw std::invalid_argument(
            "route_rows: " + std::to_string(staging.size()) + " staging values for " + std::to_string(rows) + " rows");
    }
    const auto total_rows = static_cast<std::size_t>(rows);
    const std::size_t width = staging.size() / total_rows;
    const std::size_t out = total_rows * k;
    if (params.k < 1 || n < k || width < n || picks.size() != out || weights.size() != out) {
        throw std::invalid_argument(
            "route_rows: width " + std::to_string(width) + ", " + std::to_string(n) + " scores, k " +
            std::to_string(params.k) + ", " + std::to_string(picks.size()) + " picks and " +
            std::to_string(weights.size()) + " weights for " + std::to_string(rows) + " rows");
    }
    const std::size_t a = alternates.size() / total_rows;
    const std::size_t m = k + a;
    if (alternates.size() != total_rows * a || alternate_weights.size() != alternates.size() || m > n) {
        throw std::invalid_argument(
            "route_rows: " + std::to_string(alternates.size()) + " alternates and " +
            std::to_string(alternate_weights.size()) + " weights for " + std::to_string(rows) + " rows of " +
            std::to_string(n) + " scores, k " + std::to_string(params.k));
    }
    const bool zero_bias = is_all_zero(bias.data(), n);
    const bool inline_buf = m <= 32;
    bool use_avx2 = false;
    switch (isa) {
        case testing::RouteIsa::Auto: use_avx2 = testing::route_avx2_supported(); break;
        case testing::RouteIsa::Sse2: use_avx2 = false; break;
        case testing::RouteIsa::Avx2:
            if (!testing::route_avx2_supported()) {
                throw std::runtime_error("route_rows: AVX2 requested on a host without AVX2");
            }
            use_avx2 = true;
            break;
    }
    const auto run_range = [&](std::size_t r0, std::size_t r1) {
        auto dispatch = [&](auto zb, auto ib, auto avx2) {
            route_range<decltype(zb)::value, decltype(ib)::value, decltype(avx2)::value>(
                staging.data(),
                width,
                r0,
                r1,
                bias.data(),
                n,
                k,
                a,
                params.route_scale,
                picks.data(),
                weights.data(),
                alternates.data(),
                alternate_weights.data());
        };
        auto dispatch_isa = [&](auto zb, auto ib) {
            if (use_avx2) {
                dispatch(zb, ib, std::true_type{});
            } else {
                dispatch(zb, ib, std::false_type{});
            }
        };
        if (zero_bias && inline_buf) {
            dispatch_isa(std::true_type{}, std::true_type{});
        } else if (zero_bias) {
            dispatch_isa(std::true_type{}, std::false_type{});
        } else if (inline_buf) {
            dispatch_isa(std::false_type{}, std::true_type{});
        } else {
            dispatch_isa(std::false_type{}, std::false_type{});
        }
    };
    const std::size_t n_chunks = (total_rows + kChunkRows - 1) / kChunkRows;
    if (pool != nullptr && total_rows >= kParallelRows && pool->size() > 0 && n_chunks > 1) {
        const std::size_t workers = std::min<std::size_t>(static_cast<std::size_t>(pool->size()), n_chunks - 1);
        std::atomic<std::size_t> next_chunk{0};
        auto work = [&](std::size_t /*task*/, int /*worker*/) {
            for (;;) {
                const std::size_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= n_chunks) {
                    return;
                }
                const std::size_t r0 = c * kChunkRows;
                const std::size_t r1 = std::min(r0 + kChunkRows, total_rows);
                run_range(r0, r1);
            }
        };
        const host::ThreadPool::Phase phase = host::ThreadPool::Phase::of(workers, work);
        // spin_us = 0: workers sleep right after route_rows so they do not contend with split / write_prefill.
        pool->start(std::span(&phase, 1), 0);
        work(0, -1);
        pool->wait();
        return;
    }
    run_range(0, total_rows);
}

}  // namespace

void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    host::ThreadPool* pool) {
    route_rows(staging, rows, bias, params, picks, weights, {}, {}, pool);
}

void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights,
    host::ThreadPool* pool) {
    route_rows_impl(
        testing::RouteIsa::Auto, staging, rows, bias, params, picks, weights, alternates, alternate_weights, pool);
}

namespace testing {

bool route_avx2_supported() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
#else
    return false;
#endif
}

void route_rows_isa(
    RouteIsa isa,
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights,
    host::ThreadPool* pool) {
    route_rows_impl(isa, staging, rows, bias, params, picks, weights, alternates, alternate_weights, pool);
}

}  // namespace testing

}  // namespace ttiom::dense
