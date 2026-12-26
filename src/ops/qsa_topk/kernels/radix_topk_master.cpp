// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Lottolabs Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model
// (commit c493aefb6a9ebdacf03690d87be5b30199663787):
//   - code/models/demos/blackhole/qwen4/qsa_radix_topk512_32c_2r_brisc.cpp
//   - code/models/demos/blackhole/qwen4/qsa_radix_topk512_32c.cpp
// Changes for ttiom: unified power-of-2 rectangular grid (up to 8x8 = 64 cores / 128 RISCs) with dynamic
// live_rows_table group partitioning and per-row adaptive active worker rectangle, 1/2-level 16-bit SWAR and 32-bit
// histogram tree reduction, shrunk NOC_0 rectangular multicast, BFLOAT16 (2-pass) and FLOAT32 (4-pass) monotonic key
// conversion over all 256 bins with -inf/NaN exclusion, 64 B-aligned DRAM reads with arbitrary window start_r clamping,
// streaming fallback for local_n > 16,384, per-row all-visible shortcut with optional stats_out counters, parallel
// inactive-row sentinel fill, Blackhole L1 D-cache invalidation + release/acquire barriers, and clean trace-replay
// semaphore reset.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kRows = 32U;
constexpr uint32_t kTopK = 512U;
constexpr uint32_t kSentinel = 0xFFFFFFFFU;
constexpr uint32_t kMaxL1Keys = 16384U;
constexpr uint32_t kHistBins = 256U;
constexpr uint32_t kHistBytes = kHistBins * sizeof(uint32_t);
constexpr uint32_t kHistU16Bytes = kHistBins * sizeof(uint16_t);
constexpr uint32_t kHistU16Words = kHistBins / 2U;
constexpr uint32_t kHelperMinElems = 256U;
constexpr uint32_t kCmdShutdown = 0xFFFFFFFFU;
constexpr uint32_t kOpConvertPass1 = 1U;
constexpr uint32_t kOpRefineHist = 2U;
constexpr uint32_t kOpReduceHistHi = 3U;
constexpr uint32_t kOpCount = 4U;
constexpr uint32_t kOpEmit = 5U;
constexpr uint32_t kOpConvertOnly = 6U;

constexpr uint32_t kReduceU32 = 0U;
constexpr uint32_t kReduceU16Swar = 1U;
constexpr uint32_t kReduceU16ToU32 = 2U;

// Strict-aliasing-safe 32-bit word view for buffers also accessed as uint16_t (BF16 pairs, u16 SWAR histograms,
// and rank_bf16 scratch reusing scores_l1).
using u32_alias = uint32_t __attribute__((__may_alias__));

FORCE_INLINE void l1_release_fence() { asm volatile("fence" ::: "memory"); }

FORCE_INLINE void compiler_barrier() { asm volatile("" ::: "memory"); }

FORCE_INLINE void l1_acquire_barrier() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

FORCE_INLINE uint16_t bf16_to_ordered(uint16_t bits) {
    const uint32_t b = bits;
    uint32_t k = (b ^ (static_cast<uint32_t>(static_cast<int32_t>(b << 16U) >> 31U) | 0x8000U)) & 0xFFFFU;
    if (__builtin_expect(k == 0x7FFFU, 0)) {
        k = 0x8000U;
    } else if (__builtin_expect(k > 0xFF80U, 0)) {
        k = 0U;
    }
    return static_cast<uint16_t>(k);
}

FORCE_INLINE uint32_t fp32_to_ordered(uint32_t bits) {
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return 0U;
    }
    if (bits == 0x80000000U) {
        bits = 0U;
    }
    const uint32_t mask = (bits & 0x80000000U) != 0U ? 0xFFFFFFFFU : 0x80000000U;
    return bits ^ mask;
}

template <bool IsFp32>
struct KeyTraits;

template <>
struct KeyTraits<false> {
    using key_t = uint16_t;
    static constexpr uint32_t kTopShift = 8U;
    static constexpr key_t kNegInfOrdered = 0x007FU;
    static FORCE_INLINE key_t to_ordered(key_t bits) { return bf16_to_ordered(bits); }
};

template <>
struct KeyTraits<true> {
    using key_t = uint32_t;
    static constexpr uint32_t kTopShift = 24U;
    static constexpr key_t kNegInfOrdered = 0x007FFFFFU;
    static FORCE_INLINE key_t to_ordered(key_t bits) { return fp32_to_ordered(bits); }
};

template <bool IsFp32, bool StoreInPlace, typename HistT>
FORCE_INLINE void hist_pass1_slice(uint32_t scores_l1, uint32_t lead_skip, uint32_t begin, uint32_t end, HistT* hist) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    key_t* keys = reinterpret_cast<key_t*>(scores_l1) + lead_skip;
    if constexpr (!IsFp32) {
        uint32_t i = begin;
        if (i < end && ((lead_skip + i) & 1U) != 0U) {
            const uint16_t k = bf16_to_ordered(keys[i]);
            if constexpr (StoreInPlace) {
                keys[i] = k;
            }
            if (k > Traits::kNegInfOrdered) {
                ++hist[k >> 8U];
            }
            ++i;
        }
        u32_alias* p32 = reinterpret_cast<u32_alias*>(keys + i);
        for (; i + 1U < end; i += 2U, ++p32) {
            const uint32_t pair = *p32;
            const uint16_t k0 = bf16_to_ordered(static_cast<uint16_t>(pair & 0xFFFFU));
            const uint16_t k1 = bf16_to_ordered(static_cast<uint16_t>(pair >> 16U));
            if constexpr (StoreInPlace) {
                *p32 = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16U);
            }
            if (k0 > Traits::kNegInfOrdered) {
                ++hist[k0 >> 8U];
            }
            if (k1 > Traits::kNegInfOrdered) {
                ++hist[k1 >> 8U];
            }
        }
        if (i < end) {
            const uint16_t k = bf16_to_ordered(keys[i]);
            if constexpr (StoreInPlace) {
                keys[i] = k;
            }
            if (k > Traits::kNegInfOrdered) {
                ++hist[k >> 8U];
            }
        }
    } else {
        for (uint32_t i = begin; i < end; ++i) {
            const key_t k = Traits::to_ordered(keys[i]);
            if constexpr (StoreInPlace) {
                keys[i] = k;
            }
            if (k > Traits::kNegInfOrdered) {
                ++hist[(static_cast<uint32_t>(k) >> Traits::kTopShift) & 0xFFU];
            }
        }
    }
}

template <bool IsFp32, bool Convert, typename HistT>
FORCE_INLINE void hist_refine_slice(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t shift,
    uint32_t prefix,
    HistT* hist) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    const key_t* keys = reinterpret_cast<const key_t*>(scores_l1) + lead_skip;
    if constexpr (!IsFp32) {
        const uint16_t pref16 = static_cast<uint16_t>(prefix);
        if constexpr (!Convert) {
            if (pref16 != 0U) {
                uint32_t i = begin;
                if (i < end && ((lead_skip + i) & 1U) != 0U) {
                    const uint16_t k = keys[i];
                    if ((k & 0xFF00U) == pref16) {
                        ++hist[k & 0xFFU];
                    }
                    ++i;
                }
                const u32_alias* p32 = reinterpret_cast<const u32_alias*>(keys + i);
                for (; i + 1U < end; i += 2U, ++p32) {
                    const uint32_t pair = *p32;
                    const uint32_t k0 = pair & 0xFFFFU;
                    const uint32_t k1 = pair >> 16U;
                    if ((k0 & 0xFF00U) == pref16) {
                        ++hist[k0 & 0xFFU];
                    }
                    if ((k1 & 0xFF00U) == pref16) {
                        ++hist[k1 & 0xFFU];
                    }
                }
                if (i < end) {
                    const uint16_t k = keys[i];
                    if ((k & 0xFF00U) == pref16) {
                        ++hist[k & 0xFFU];
                    }
                }
                return;
            }
        }
        if (pref16 != 0U) {
            for (uint32_t i = begin; i < end; ++i) {
                const uint16_t k = Convert ? Traits::to_ordered(keys[i]) : keys[i];
                if ((k & 0xFF00U) == pref16) {
                    ++hist[k & 0xFFU];
                }
            }
        } else {
            for (uint32_t i = begin; i < end; ++i) {
                const uint16_t k = Convert ? Traits::to_ordered(keys[i]) : keys[i];
                if (k > Traits::kNegInfOrdered && (k & 0xFF00U) == 0U) {
                    ++hist[k & 0xFFU];
                }
            }
        }
    } else {
        const uint32_t pmask = ~0U << (shift + 8U);
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t k = Convert ? Traits::to_ordered(keys[i]) : keys[i];
            if (k > Traits::kNegInfOrdered && (k & pmask) == prefix) {
                ++hist[(k >> shift) & 0xFFU];
            }
        }
    }
}

template <typename HistT>
FORCE_INLINE uint32_t fp32_refine_active_from_scores(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t prefix,
    uint32_t* active,
    HistT* hist) {
    using Traits = KeyTraits<true>;
    const uint32_t* keys = reinterpret_cast<const uint32_t*>(scores_l1) + lead_skip;
    uint32_t n_act = 0U;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t k = keys[i];
        if (k > Traits::kNegInfOrdered && (k & 0xFF000000U) == prefix) {
            active[n_act++] = k;
            ++hist[(k >> 16U) & 0xFFU];
        }
    }
    return n_act;
}

template <typename HistT>
FORCE_INLINE uint32_t
fp32_refine_active_compact(uint32_t* active, uint32_t active_n, uint32_t shift, uint32_t prefix, HistT* hist) {
    const uint32_t pmask = ~0U << (shift + 8U);
    uint32_t n_act = 0U;
    for (uint32_t i = 0U; i < active_n; ++i) {
        const uint32_t k = active[i];
        if ((k & pmask) == prefix) {
            active[n_act++] = k;
            ++hist[(k >> shift) & 0xFFU];
        }
    }
    return n_act;
}

template <bool IsFp32, bool Convert>
FORCE_INLINE void count_slice(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t thresh,
    uint32_t& out_gt,
    uint32_t& out_eq) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    const key_t* keys = reinterpret_cast<const key_t*>(scores_l1) + lead_skip;
    const key_t th = static_cast<key_t>(thresh);
    uint32_t gt = out_gt;
    uint32_t eq = out_eq;
    if constexpr (!IsFp32 && !Convert) {
        if (th > Traits::kNegInfOrdered) {
            uint32_t i = begin;
            if (i < end && ((lead_skip + i) & 1U) != 0U) {
                const uint16_t k = keys[i];
                if (k >= th) {
                    if (k > th) {
                        ++gt;
                    } else {
                        ++eq;
                    }
                }
                ++i;
            }
            const u32_alias* p32 = reinterpret_cast<const u32_alias*>(keys + i);
            for (; i + 1U < end; i += 2U, ++p32) {
                const uint32_t pair = *p32;
                const uint32_t k0 = pair & 0xFFFFU;
                const uint32_t k1 = pair >> 16U;
                if (k0 >= th) {
                    if (k0 > th) {
                        ++gt;
                    } else {
                        ++eq;
                    }
                }
                if (k1 >= th) {
                    if (k1 > th) {
                        ++gt;
                    } else {
                        ++eq;
                    }
                }
            }
            if (i < end) {
                const uint16_t k = keys[i];
                if (k >= th) {
                    if (k > th) {
                        ++gt;
                    } else {
                        ++eq;
                    }
                }
            }
            out_gt = gt;
            out_eq = eq;
            return;
        }
    }
    for (uint32_t i = begin; i < end; ++i) {
        const key_t k = Convert ? Traits::to_ordered(keys[i]) : keys[i];
        if (k > Traits::kNegInfOrdered) {
            if (k > th) {
                ++gt;
            } else if (k == th) {
                ++eq;
            }
        }
    }
    out_gt = gt;
    out_eq = eq;
}

template <bool IsFp32, bool OrderDesc>
FORCE_INLINE uint32_t emit_slice(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t thresh,
    uint32_t g_base,
    uint32_t out_off,
    uint32_t& rem_t,
    uint32_t* out_ids,
    uint32_t* out_keys) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    const key_t* keys = reinterpret_cast<const key_t*>(scores_l1) + lead_skip;
    const key_t th = static_cast<key_t>(thresh);
    uint32_t emitted = 0U;
    uint32_t rt = rem_t;
    if constexpr (!IsFp32) {
        if (th > Traits::kNegInfOrdered) {
            uint32_t i = begin;
            if (i < end && ((lead_skip + i) & 1U) != 0U) {
                const uint16_t k = keys[i];
                if (k >= th && (k > th || rt > 0U)) {
                    if (k == th) {
                        --rt;
                    }
                    out_ids[out_off + emitted] = g_base + i;
                    if constexpr (OrderDesc) {
                        out_keys[out_off + emitted] = static_cast<uint32_t>(k);
                    }
                    ++emitted;
                }
                ++i;
            }
            const u32_alias* p32 = reinterpret_cast<const u32_alias*>(keys + i);
            for (; i + 1U < end; i += 2U, ++p32) {
                const uint32_t pair = *p32;
                const uint32_t k0 = pair & 0xFFFFU;
                const uint32_t k1 = pair >> 16U;
                if (k0 >= th && (k0 > th || rt > 0U)) {
                    if (k0 == th) {
                        --rt;
                    }
                    out_ids[out_off + emitted] = g_base + i;
                    if constexpr (OrderDesc) {
                        out_keys[out_off + emitted] = k0;
                    }
                    ++emitted;
                }
                if (k1 >= th && (k1 > th || rt > 0U)) {
                    if (k1 == th) {
                        --rt;
                    }
                    out_ids[out_off + emitted] = g_base + i + 1U;
                    if constexpr (OrderDesc) {
                        out_keys[out_off + emitted] = k1;
                    }
                    ++emitted;
                }
            }
            if (i < end) {
                const uint16_t k = keys[i];
                if (k >= th && (k > th || rt > 0U)) {
                    if (k == th) {
                        --rt;
                    }
                    out_ids[out_off + emitted] = g_base + i;
                    if constexpr (OrderDesc) {
                        out_keys[out_off + emitted] = static_cast<uint32_t>(k);
                    }
                    ++emitted;
                }
            }
            rem_t = rt;
            return emitted;
        }
    }
    for (uint32_t i = begin; i < end; ++i) {
        const key_t k = keys[i];
        if (k > Traits::kNegInfOrdered) {
            if (k > th || (k == th && rt > 0U)) {
                if (k == th) {
                    --rt;
                }
                out_ids[out_off + emitted] = g_base + i;
                if constexpr (OrderDesc) {
                    out_keys[out_off + emitted] = static_cast<uint32_t>(k);
                }
                ++emitted;
            }
        }
    }
    rem_t = rt;
    return emitted;
}

template <bool IsFp32>
FORCE_INLINE void convert_slice(uint32_t scores_l1, uint32_t lead_skip, uint32_t begin, uint32_t end) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    key_t* keys = reinterpret_cast<key_t*>(scores_l1) + lead_skip;
    for (uint32_t i = begin; i < end; ++i) {
        keys[i] = Traits::to_ordered(keys[i]);
    }
}

FORCE_INLINE void accumulate_hist_u32(uint32_t* dst, const uint32_t* src) {
    for (uint32_t b = 0U; b < kHistBins; ++b) {
        dst[b] += src[b];
    }
}

FORCE_INLINE void accumulate_hist_u16_swar(u32_alias* dst, const u32_alias* src) {
    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
        dst[i] += src[i];
    }
}

FORCE_INLINE void reduce_hist_u32_range(
    uint32_t* h0, uint32_t peer_base, uint32_t num_peers, uint32_t begin, uint32_t end) {
    if (num_peers == 4U) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(peer_base + 1U * kHistBytes);
        const uint32_t* p2 = reinterpret_cast<const uint32_t*>(peer_base + 2U * kHistBytes);
        const uint32_t* p3 = reinterpret_cast<const uint32_t*>(peer_base + 3U * kHistBytes);
        for (uint32_t b = begin; b < end; ++b) {
            h0[b] = (h0[b] + p1[b]) + (p2[b] + p3[b]);
        }
    } else if (num_peers == 8U) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(peer_base + 1U * kHistBytes);
        const uint32_t* p2 = reinterpret_cast<const uint32_t*>(peer_base + 2U * kHistBytes);
        const uint32_t* p3 = reinterpret_cast<const uint32_t*>(peer_base + 3U * kHistBytes);
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(peer_base + 4U * kHistBytes);
        const uint32_t* p5 = reinterpret_cast<const uint32_t*>(peer_base + 5U * kHistBytes);
        const uint32_t* p6 = reinterpret_cast<const uint32_t*>(peer_base + 6U * kHistBytes);
        const uint32_t* p7 = reinterpret_cast<const uint32_t*>(peer_base + 7U * kHistBytes);
        for (uint32_t b = begin; b < end; ++b) {
            h0[b] = (h0[b] + p1[b]) + (p2[b] + p3[b]) + (p4[b] + p5[b]) + (p6[b] + p7[b]);
        }
    } else if (num_peers == 2U) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(peer_base + 1U * kHistBytes);
        for (uint32_t b = begin; b < end; ++b) {
            h0[b] += p1[b];
        }
    } else {
        for (uint32_t b = begin; b < end; ++b) {
            uint32_t acc = h0[b];
            for (uint32_t s = 1U; s < num_peers; ++s) {
                acc += reinterpret_cast<const uint32_t*>(peer_base + s * kHistBytes)[b];
            }
            h0[b] = acc;
        }
    }
}

FORCE_INLINE void reduce_hist_u16_swar_range(u32_alias* p0, uint32_t num_peers, uint32_t begin, uint32_t end) {
    if (num_peers == 4U) {
        const u32_alias* p1 = p0 + 1U * kHistU16Words;
        const u32_alias* p2 = p0 + 2U * kHistU16Words;
        const u32_alias* p3 = p0 + 3U * kHistU16Words;
        for (uint32_t i = begin; i < end; ++i) {
            p0[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
        }
    } else if (num_peers == 8U) {
        const u32_alias* p1 = p0 + 1U * kHistU16Words;
        const u32_alias* p2 = p0 + 2U * kHistU16Words;
        const u32_alias* p3 = p0 + 3U * kHistU16Words;
        const u32_alias* p4 = p0 + 4U * kHistU16Words;
        const u32_alias* p5 = p0 + 5U * kHistU16Words;
        const u32_alias* p6 = p0 + 6U * kHistU16Words;
        const u32_alias* p7 = p0 + 7U * kHistU16Words;
        for (uint32_t i = begin; i < end; ++i) {
            p0[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]) + (p4[i] + p5[i]) + (p6[i] + p7[i]);
        }
    } else if (num_peers == 2U) {
        const u32_alias* p1 = p0 + 1U * kHistU16Words;
        for (uint32_t i = begin; i < end; ++i) {
            p0[i] += p1[i];
        }
    } else {
        for (uint32_t i = begin; i < end; ++i) {
            uint32_t acc = p0[i];
            for (uint32_t s = 1U; s < num_peers; ++s) {
                acc += p0[s * kHistU16Words + i];
            }
            p0[i] = acc;
        }
    }
}

FORCE_INLINE void reduce_hist_u16_to_u32_range(
    uint32_t* dst, const uint16_t* p0, uint32_t col_base, uint32_t num_peers, uint32_t begin, uint32_t end) {
    if (num_peers == 2U) {
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(col_base + 1U * kHistBytes);
        for (uint32_t b = begin; b < end; ++b) {
            dst[b] = static_cast<uint32_t>(p0[b]) + p1[b];
        }
    } else if (num_peers == 4U) {
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(col_base + 1U * kHistBytes);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(col_base + 2U * kHistBytes);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(col_base + 3U * kHistBytes);
        for (uint32_t b = begin; b < end; ++b) {
            dst[b] = (static_cast<uint32_t>(p0[b]) + p1[b]) + (static_cast<uint32_t>(p2[b]) + p3[b]);
        }
    } else if (num_peers == 8U) {
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(col_base + 1U * kHistBytes);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(col_base + 2U * kHistBytes);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(col_base + 3U * kHistBytes);
        const uint16_t* p4 = reinterpret_cast<const uint16_t*>(col_base + 4U * kHistBytes);
        const uint16_t* p5 = reinterpret_cast<const uint16_t*>(col_base + 5U * kHistBytes);
        const uint16_t* p6 = reinterpret_cast<const uint16_t*>(col_base + 6U * kHistBytes);
        const uint16_t* p7 = reinterpret_cast<const uint16_t*>(col_base + 7U * kHistBytes);
        for (uint32_t b = begin; b < end; ++b) {
            dst[b] = (static_cast<uint32_t>(p0[b]) + p1[b]) + (static_cast<uint32_t>(p2[b]) + p3[b]) +
                     (static_cast<uint32_t>(p4[b]) + p5[b]) + (static_cast<uint32_t>(p6[b]) + p7[b]);
        }
    } else {
        for (uint32_t b = begin; b < end; ++b) {
            uint32_t acc = p0[b];
            for (uint32_t s = 1U; s < num_peers; ++s) {
                acc += reinterpret_cast<const uint16_t*>(col_base + s * kHistBytes)[b];
            }
            dst[b] = acc;
        }
    }
}

// The gathered IDs are already ascending. Stable low-byte then high-byte scatters preserve
// that tie break. After both RISCs finish emitting, reuse 6 KiB of the private score buffer.
FORCE_INLINE void rank_bf16(const uint32_t* keys, uint32_t* ids, uint32_t n, u32_alias* scratch) {
    u32_alias* low = scratch;
    u32_alias* high = low + 256;
    u32_alias* tmp_ids = high + 256;
    u32_alias* tmp_high = tmp_ids + kTopK;
    for (uint32_t i = 0; i < 512; ++i) {
        scratch[i] = 0;
    }
    for (uint32_t i = 0; i < n; ++i) {
        ++low[keys[i] & 255U];
        ++high[keys[i] >> 8];
    }
    uint32_t lo = 0, hi = 0;
    for (int i = 255; i >= 0; --i) {
        const uint32_t l = low[i], h = high[i];
        low[i] = lo;
        high[i] = hi;
        lo += l;
        hi += h;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t key = keys[i];
        const uint32_t slot = low[key & 255U]++;
        tmp_ids[slot] = ids[i];
        tmp_high[slot] = key >> 8;
    }
    for (uint32_t i = 0; i < n; ++i) {
        ids[high[tmp_high[i]]++] = tmp_ids[i];
    }
}

FORCE_INLINE void sort_desc_by_key_asc_id(uint32_t* keys, uint32_t* ids, uint32_t n) {
    if (n <= 1U) {
        return;
    }
    // Max-heap ordered by "worse" (smaller key, or equal key with larger id) so extracting root puts worst at end.
    auto is_worse = [&](uint32_t a, uint32_t b) -> bool {
        if (keys[a] != keys[b]) {
            return keys[a] < keys[b];
        }
        return ids[a] > ids[b];
    };
    auto sift_down = [&](uint32_t start, uint32_t end) {
        uint32_t root = start;
        while (true) {
            const uint32_t left = (root << 1U) + 1U;
            if (left >= end) {
                break;
            }
            uint32_t worst = root;
            if (is_worse(left, worst)) {
                worst = left;
            }
            const uint32_t right = left + 1U;
            if (right < end && is_worse(right, worst)) {
                worst = right;
            }
            if (worst == root) {
                break;
            }
            const uint32_t tk = keys[root];
            const uint32_t ti = ids[root];
            keys[root] = keys[worst];
            ids[root] = ids[worst];
            keys[worst] = tk;
            ids[worst] = ti;
            root = worst;
        }
    };
    for (uint32_t i = n >> 1U; i > 0U; --i) {
        sift_down(i - 1U, n);
    }
    for (uint32_t end = n - 1U; end > 0U; --end) {
        const uint32_t tk = keys[0];
        const uint32_t ti = ids[0];
        keys[0] = keys[end];
        ids[0] = ids[end];
        keys[end] = tk;
        ids[end] = ti;
        sift_down(0U, end);
    }
}

template <uint32_t Base, uint32_t Idx, uint32_t Count>
FORCE_INLINE void load_ct_array(uint32_t* dst) {
    if constexpr (Idx < Count) {
        dst[Idx] = get_compile_time_arg_val(Base + Idx);
        load_ct_array<Base, Idx + 1U, Count>(dst);
    }
}

}  // namespace

void kernel_main() {
    DeviceZoneScopedN("qsa_topk_master");

    constexpr uint32_t CB_SCRATCH = get_compile_time_arg_val(0);
    constexpr uint32_t IS_FP32 = get_compile_time_arg_val(1);
    constexpr uint32_t ORDER_DESC = get_compile_time_arg_val(2);
    constexpr uint32_t GRID_W = get_compile_time_arg_val(3);
    constexpr uint32_t GRID_H = get_compile_time_arg_val(4);
    static_assert(GRID_W <= 8U && GRID_H <= 8U, "qsa_topk grid capped at 8x8");
    constexpr uint32_t SEM_INIT = get_compile_time_arg_val(5);
    constexpr uint32_t SEM_ROW_GATHER = get_compile_time_arg_val(6);
    constexpr uint32_t SEM_COL_GATHER = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_BCAST = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_M2H = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_H2M = get_compile_time_arg_val(10);

    constexpr uint32_t SCORES_OFF = get_compile_time_arg_val(11);
    constexpr uint32_t ACTIVE_OFF = get_compile_time_arg_val(12);
    constexpr uint32_t HIST_ROW_OFF = get_compile_time_arg_val(13);
    constexpr uint32_t HIST_COL_OFF = get_compile_time_arg_val(14);
    constexpr uint32_t NC_HIST_OFF = get_compile_time_arg_val(15);
    constexpr uint32_t COUNTS_ALL_OFF = get_compile_time_arg_val(16);
    constexpr uint32_t BCAST_OFF = get_compile_time_arg_val(17);
    constexpr uint32_t OUT_IDS_OFF = get_compile_time_arg_val(18);
    constexpr uint32_t OUT_KEYS_OFF = get_compile_time_arg_val(19);
    constexpr uint32_t META_OFF = get_compile_time_arg_val(20);
    constexpr uint32_t WIN_STAGE_OFF = get_compile_time_arg_val(21);
    constexpr uint32_t SYNC_OFF = get_compile_time_arg_val(22);

    constexpr auto scores_args = TensorAccessorArgs<23, 14>();
    constexpr auto windows_args = TensorAccessorArgs<
        scores_args.next_compile_time_args_offset(),
        scores_args.next_common_runtime_args_offset()>();
    constexpr auto picks_args = TensorAccessorArgs<
        windows_args.next_compile_time_args_offset(),
        windows_args.next_common_runtime_args_offset()>();
    constexpr auto live_args =
        TensorAccessorArgs<picks_args.next_compile_time_args_offset(), picks_args.next_common_runtime_args_offset()>();
    constexpr auto stats_args =
        TensorAccessorArgs<live_args.next_compile_time_args_offset(), live_args.next_common_runtime_args_offset()>();
    constexpr uint32_t PHYS_X_OFF = stats_args.next_compile_time_args_offset();
    constexpr uint32_t PHYS_Y_OFF = PHYS_X_OFF + GRID_W;

    constexpr bool kIsFp32 = (IS_FP32 != 0U);
    constexpr bool kOrderDesc = (ORDER_DESC != 0U);
    constexpr bool kFusedBf16 = ORDER_DESC == 2U;
    constexpr uint32_t TOTAL_CORES = GRID_W * GRID_H;
    constexpr uint32_t ELEM_BYTES = kIsFp32 ? 4U : 2U;
    constexpr uint32_t ALIGN_ELEMS = 64U / ELEM_BYTES;
    constexpr uint32_t TOP_SHIFT = KeyTraits<kIsFp32>::kTopShift;
    constexpr uint32_t NEG_INF_ORD = static_cast<uint32_t>(KeyTraits<kIsFp32>::kNegInfOrdered);

    const uint32_t scores_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t windows_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t picks_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t stats_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t scores_width = get_common_arg_val<uint32_t>(5);
    const uint32_t scores_page_bytes = get_common_arg_val<uint32_t>(6);
    const uint32_t windows_page_bytes = get_common_arg_val<uint32_t>(7);
    const uint32_t picks_page_bytes = get_common_arg_val<uint32_t>(8);
    const uint32_t live_page_bytes = get_common_arg_val<uint32_t>(9);
    const uint32_t stats_page_bytes = get_common_arg_val<uint32_t>(10);
    const uint32_t allow_shortcut = get_common_arg_val<uint32_t>(11);
    const uint32_t has_live_rows = get_common_arg_val<uint32_t>(12);
    const uint32_t has_stats_out = get_common_arg_val<uint32_t>(13);

    uint32_t phys_x[GRID_W];
    uint32_t phys_y[GRID_H];
    load_ct_array<PHYS_X_OFF, 0U, GRID_W>(phys_x);
    load_ct_array<PHYS_Y_OFF, 0U, GRID_H>(phys_y);

    const uint32_t lx = static_cast<uint32_t>(get_absolute_logical_x());
    const uint32_t ly = static_cast<uint32_t>(get_absolute_logical_y());
    const uint32_t global_cid = ly * GRID_W + lx;

    cb_reserve_back(CB_SCRATCH, 1);
    const uint32_t base_l1 = (get_write_ptr(CB_SCRATCH) + 63U) & ~63U;

    const uint32_t scores_l1 = base_l1 + SCORES_OFF;
    const uint32_t active_l1 = base_l1 + ACTIVE_OFF;
    const uint32_t hist_row_l1 = base_l1 + HIST_ROW_OFF;
    const uint32_t hist_col_l1 = base_l1 + HIST_COL_OFF;
    const uint32_t nc_hist_l1 = base_l1 + NC_HIST_OFF;
    const uint32_t counts_all_l1 = base_l1 + COUNTS_ALL_OFF;
    const uint32_t bcast_l1 = base_l1 + BCAST_OFF;
    const uint32_t out_ids_l1 = base_l1 + OUT_IDS_OFF;
    const uint32_t out_keys_l1 = base_l1 + OUT_KEYS_OFF;
    const uint32_t meta_l1 = base_l1 + META_OFF;
    const uint32_t win_stage_l1 = base_l1 + WIN_STAGE_OFF;
    const uint32_t sync_l1 = base_l1 + SYNC_OFF;
    const uint32_t sem_val_l1 = sync_l1 + 64U;

    const uint32_t sem_init_l1 = get_semaphore(SEM_INIT);
    const uint32_t sem_row_gather_l1 = get_semaphore(SEM_ROW_GATHER);
    const uint32_t sem_col_gather_l1 = get_semaphore(SEM_COL_GATHER);
    const uint32_t sem_bcast_l1 = get_semaphore(SEM_BCAST);
    const uint32_t sem_m2h_l1 = get_semaphore(SEM_M2H);
    const uint32_t sem_h2m_l1 = get_semaphore(SEM_H2M);

    volatile tt_l1_ptr uint32_t* sem_init = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_init_l1);
    volatile tt_l1_ptr uint32_t* sem_row_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_row_gather_l1);
    volatile tt_l1_ptr uint32_t* sem_col_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_col_gather_l1);
    volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_l1);
    volatile tt_l1_ptr uint32_t* sem_m2h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_m2h_l1);
    volatile tt_l1_ptr uint32_t* sem_h2m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h2m_l1);
    volatile tt_l1_ptr uint32_t* sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_l1);
    volatile tt_l1_ptr uint32_t* sem_val = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_val_l1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);

    const auto scores_acc = TensorAccessor(scores_args, scores_addr, scores_page_bytes);
    const auto picks_acc = TensorAccessor(picks_args, picks_addr, picks_page_bytes);

    uint32_t sync_step = 0U;
    auto signal_helper = [&](uint32_t val) {
        l1_release_fence();
        *sem_m2h = val;
    };
    auto wait_helper = [&](uint32_t step) {
        do {
            invalidate_l1_cache();
        } while (*sem_h2m != step);
        compiler_barrier();
    };
    auto shutdown_helper = [&]() {
        signal_helper(kCmdShutdown);
        wait_helper(kCmdShutdown);
        l1_release_fence();
        *sem_m2h = 0U;
        *sem_h2m = 0U;
    };

    // 1. Core (0, 0) reads live_rows_table, windows[0..m_live-1], updates stats_out, and multicasts metadata.
    uint32_t m_live = kRows;
    {
        DeviceZoneScopedN("qsa_topk_meta");
        if (global_cid == 0U) {
            const uint32_t live_stage_l1 = win_stage_l1 + kRows * 64U;
            const uint32_t stats_stage_l1 = win_stage_l1 + (kRows + 1U) * 64U;

            if (has_live_rows != 0U) {
                const auto live_acc = TensorAccessor(live_args, live_addr, live_page_bytes);
                noc_async_read(live_acc.get_noc_addr(0), live_stage_l1, 4U);
                noc_async_read_barrier();
                l1_acquire_barrier();
                m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_stage_l1);
                if (m_live > kRows) {
                    m_live = kRows;
                }
            }

            const auto windows_acc = TensorAccessor(windows_args, windows_addr, windows_page_bytes);
            for (uint32_t r = 0U; r < m_live; ++r) {
                noc_async_read(windows_acc.get_noc_addr(r), win_stage_l1 + r * 64U, 8U);
            }
            if (has_stats_out != 0U) {
                const auto stats_acc = TensorAccessor(stats_args, stats_addr, stats_page_bytes);
                noc_async_read(stats_acc.get_noc_addr(0), stats_stage_l1, 8U);
            }
            if (m_live > 0U || has_stats_out != 0U) {
                noc_async_read_barrier();
                l1_acquire_barrier();
            }

            meta[0] = m_live;
            meta[1] = 0U;
            uint32_t inc_shortcut = 0U;
            uint32_t inc_radix = 0U;
            for (uint32_t r = 0U; r < m_live; ++r) {
                const volatile tt_l1_ptr uint32_t* wr =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(win_stage_l1 + r * 64U);
                uint32_t st = wr[0];
                uint32_t ln = wr[1];
                if (st >= scores_width) {
                    st = 0U;
                    ln = 0U;
                } else {
                    const uint32_t avail = scores_width - st;
                    if (ln > avail) {
                        ln = avail;
                    }
                }
                meta[2U + 2U * r] = st;
                meta[2U + 2U * r + 1U] = ln;
                const bool take_shortcut = (allow_shortcut != 0U) && (!kOrderDesc || kFusedBf16) && (ln <= kTopK);
                if (take_shortcut) {
                    ++inc_shortcut;
                } else {
                    ++inc_radix;
                }
            }

            if constexpr (TOTAL_CORES > 1U) {
                const uint32_t meta_bytes = (((2U + 2U * m_live) * sizeof(uint32_t)) + 15U) & ~15U;
                *sem_val = 1U;
                const uint64_t mc_meta =
                    get_noc_multicast_addr(phys_x[0], phys_y[0], phys_x[GRID_W - 1U], phys_y[GRID_H - 1U], meta_l1);
                const uint64_t mc_sem =
                    get_noc_multicast_addr(phys_x[0], phys_y[0], phys_x[GRID_W - 1U], phys_y[GRID_H - 1U], sem_init_l1);
                noc_async_write_multicast(meta_l1, mc_meta, meta_bytes, TOTAL_CORES - 1U, /*linked=*/true);
                noc_semaphore_set_multicast(sem_val_l1, mc_sem, TOTAL_CORES - 1U, /*linked=*/false);
            }

            if (has_stats_out != 0U) {
                volatile tt_l1_ptr uint32_t* st_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_stage_l1);
                st_ptr[0] = st_ptr[0] + inc_shortcut;
                st_ptr[1] = st_ptr[1] + inc_radix;
                const auto stats_acc = TensorAccessor(stats_args, stats_addr, stats_page_bytes);
                noc_async_write(stats_stage_l1, stats_acc.get_noc_addr(0), 8U);
            }
            if (TOTAL_CORES > 1U || has_stats_out != 0U) {
                noc_async_write_barrier();
            }
        } else {
            noc_semaphore_wait(sem_init, 1U);
            noc_semaphore_set(sem_init, 0U);
            l1_acquire_barrier();
            m_live = meta[0];
        }
    }

    // 2. Dynamic group partitioning from m_live.
    if (m_live > 0U) {
        uint32_t desired_groups = 8U;
        if (m_live == 1U) {
            desired_groups = 1U;
        } else if (m_live == 2U) {
            desired_groups = 2U;
        } else if (m_live <= 4U) {
            desired_groups = 4U;
        }
        const uint32_t num_groups = (desired_groups < GRID_H) ? desired_groups : GRID_H;
        const uint32_t rows_per_group = GRID_H / num_groups;
        const uint32_t group_id = ly / rows_per_group;
        const uint32_t y0 = group_id * rows_per_group;
        const uint32_t local_y = ly - y0;
        const uint32_t local_x = lx;
        const uint32_t wid = local_y * GRID_W + local_x;

        const uint32_t row_leader_x = phys_x[0];
        const uint32_t row_leader_y = phys_y[ly];
        const uint32_t coord_x = phys_x[0];
        const uint32_t coord_y = phys_y[y0];
        const uint64_t row_leader_sem_noc = get_noc_addr(row_leader_x, row_leader_y, sem_row_gather_l1);
        const uint64_t coord_col_sem_noc = get_noc_addr(coord_x, coord_y, sem_col_gather_l1);

        uint32_t* h0 = reinterpret_cast<uint32_t*>(hist_row_l1);
        uint16_t* h0_u16 = reinterpret_cast<uint16_t*>(hist_row_l1);
        u32_alias* h0_u16_words = reinterpret_cast<u32_alias*>(hist_row_l1);
        uint32_t* h_col0 = reinterpret_cast<uint32_t*>(hist_col_l1);
        const uint32_t* hnc = reinterpret_cast<const uint32_t*>(nc_hist_l1);
        const u32_alias* hnc_u16_words = reinterpret_cast<const u32_alias*>(nc_hist_l1);
        volatile tt_l1_ptr uint32_t* bcast_v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bcast_l1);
        uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_ids_l1);
        uint32_t* out_keys = reinterpret_cast<uint32_t*>(out_keys_l1);
        uint32_t* active_m = reinterpret_cast<uint32_t*>(active_l1);

        uint32_t row_gather_target = 0U;
        uint32_t col_gather_target = 0U;

        auto read_tile_from_dram = [&](uint32_t r, uint32_t g_lo, uint32_t tile_n) -> uint32_t {
            const uint32_t g_lo_aligned = g_lo & ~(ALIGN_ELEMS - 1U);
            const uint32_t lead_skip = g_lo - g_lo_aligned;
            const uint32_t read_bytes = (lead_skip + tile_n) * ELEM_BYTES;
            noc_async_read(scores_acc.get_noc_addr(r, g_lo_aligned * ELEM_BYTES), scores_l1, read_bytes);
            noc_async_read_barrier();
            l1_acquire_barrier();
            return lead_skip;
        };

        auto compute_half = [&](uint32_t tile_n) -> uint32_t {
            uint32_t h = ((tile_n >> 1U) + ALIGN_ELEMS - 1U) & ~(ALIGN_ELEMS - 1U);
            return (h < tile_n) ? h : tile_n;
        };

        for (uint32_t r = group_id; r < m_live; r += num_groups) {
            const uint32_t start_r = meta[2U + 2U * r];
            const uint32_t len_r = meta[2U + 2U * r + 1U];

            // Per-row all-visible shortcut (or empty row): zero score reads.
            const bool take_shortcut = (allow_shortcut != 0U) && (!kOrderDesc || kFusedBf16) && (len_r <= kTopK);
            if (take_shortcut || len_r == 0U) {
                if (wid == 0U) {
                    for (uint32_t i = 0U; i < kTopK; ++i) {
                        out_ids[i] = (i < len_r) ? (start_r + i) : kSentinel;
                    }
                    l1_release_fence();
                    noc_async_write(out_ids_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
                    noc_async_write_barrier();
                }
                continue;
            }

            // Adaptive active worker rectangle matching partition_qsa_topk_active(GRID_W, rows_per_group, len_r).
            // Invariant on <= 8x8 grids: active_w == GRID_W always, so active_cores < group_cores only occurs when
            // rows_per_group >= 2, which implies m_live <= num_groups (at most one row per group, no inter-row
            // active-subset transition is possible).
            uint32_t desired_w = GRID_W;
            uint32_t desired_h = rows_per_group;
            if (len_r <= 8192U) {
                desired_w = 8U;
                desired_h = 1U;
            } else if (len_r <= 16384U) {
                desired_w = 8U;
                desired_h = 2U;
            } else if (len_r <= 32768U) {
                desired_w = 8U;
                desired_h = 4U;
            }
            const uint32_t active_w = (desired_w < GRID_W) ? desired_w : GRID_W;
            const uint32_t active_h = (desired_h < rows_per_group) ? desired_h : rows_per_group;
            const uint32_t active_cores = active_w * active_h;

            if (local_x >= active_w || local_y >= active_h) {
                continue;
            }

            const uint32_t active_wid = local_y * active_w + local_x;
            const uint64_t row_mc_bcast = get_noc_multicast_addr(
                phys_x[0], phys_y[y0], phys_x[active_w - 1U], phys_y[y0 + active_h - 1U], bcast_l1);
            const uint64_t row_mc_sem = get_noc_multicast_addr(
                phys_x[0], phys_y[y0], phys_x[active_w - 1U], phys_y[y0 + active_h - 1U], sem_bcast_l1);

            auto mcast_bcast = [&](uint32_t bytes) {
                if (active_cores > 1U) {
                    *sem_val = 1U;
                    noc_async_write_multicast(bcast_l1, row_mc_bcast, bytes, active_cores - 1U, /*linked=*/true);
                    noc_semaphore_set_multicast(sem_val_l1, row_mc_sem, active_cores - 1U, /*linked=*/false);
                    noc_async_write_barrier();
                }
            };

            // Deterministic local-offset sharding (invariant to start_r).
            uint32_t chunk = (len_r + active_cores - 1U) / active_cores;
            chunk = (chunk + ALIGN_ELEMS - 1U) & ~(ALIGN_ELEMS - 1U);
            const uint64_t s64 = static_cast<uint64_t>(active_wid) * chunk;
            const uint32_t local_off_start = (s64 < len_r) ? static_cast<uint32_t>(s64) : len_r;
            const uint64_t e64 = s64 + chunk;
            const uint32_t local_off_end = (e64 < len_r) ? static_cast<uint32_t>(e64) : len_r;
            const uint32_t local_n = local_off_end - local_off_start;
            const bool cached = (local_n <= kMaxL1Keys);
            const bool use_u16 =
                (chunk <= kMaxL1Keys) && (static_cast<uint64_t>(chunk) * static_cast<uint64_t>(active_w) <= 65535ULL);
            const uint32_t hist_send_bytes = use_u16 ? kHistU16Bytes : kHistBytes;

            uint32_t cached_lead_skip = 0U;
            uint32_t cached_half = 0U;
            if (cached && local_n > 0U) {
                DeviceZoneScopedN("qsa_topk_read");
                cached_lead_skip = read_tile_from_dram(r, start_r + local_off_start, local_n);
                cached_half = compute_half(local_n);
            }

            uint32_t prefix = 0U;
            uint32_t rem = kTopK;
            uint32_t active_n = 0U;
            uint32_t total_valid = 0U;
            uint32_t pass_status = 0U;  // 0=continue, 1=done_early, 2=all_empty

            {
                DeviceZoneScopedN("qsa_topk_radix");
                for (int shift = static_cast<int>(TOP_SHIFT); shift >= 0; shift -= 8) {
                    if (use_u16) {
                        for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                            h0_u16_words[i] = 0U;
                        }
                    } else {
                        for (uint32_t b = 0U; b < kHistBins; ++b) {
                            h0[b] = 0U;
                        }
                    }

                    if (local_n > 0U) {
                        if (cached) {
                            const uint32_t lead_skip = cached_lead_skip;
                            const bool use_helper = (local_n >= kHelperMinElems) && (cached_half < local_n);
                            const uint32_t m_end = use_helper ? cached_half : local_n;

                            if (shift == static_cast<int>(TOP_SHIFT)) {
                                if (use_helper) {
                                    ++sync_step;
                                    sync[0] = kOpConvertPass1;
                                    sync[1] = lead_skip;
                                    sync[2] = cached_half;
                                    sync[3] = local_n;
                                    sync[4] = 1U;
                                    sync[5] = use_u16 ? 1U : 0U;
                                    signal_helper(sync_step);
                                }
                                if (use_u16) {
                                    hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, 0U, m_end, h0_u16);
                                } else {
                                    hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, 0U, m_end, h0);
                                }
                            } else {
                                const uint32_t mode = (!kIsFp32 || shift == 16) ? 0U : 1U;
                                if (use_helper) {
                                    ++sync_step;
                                    sync[0] = kOpRefineHist;
                                    sync[1] = lead_skip;
                                    sync[2] = cached_half;
                                    sync[3] = local_n;
                                    sync[4] = static_cast<uint32_t>(shift);
                                    sync[5] = prefix;
                                    sync[6] = mode;
                                    sync[7] = 1U;
                                    sync[8] = use_u16 ? 1U : 0U;
                                    signal_helper(sync_step);
                                }
                                if (use_u16) {
                                    if constexpr (!kIsFp32) {
                                        hist_refine_slice<false, false>(
                                            scores_l1, lead_skip, 0U, m_end, 0U, prefix, h0_u16);
                                    } else if (shift == 16) {
                                        active_n = fp32_refine_active_from_scores(
                                            scores_l1, lead_skip, 0U, m_end, prefix, active_m, h0_u16);
                                    } else {
                                        active_n = fp32_refine_active_compact(
                                            active_m, active_n, static_cast<uint32_t>(shift), prefix, h0_u16);
                                    }
                                } else {
                                    if constexpr (!kIsFp32) {
                                        hist_refine_slice<false, false>(
                                            scores_l1, lead_skip, 0U, m_end, 0U, prefix, h0);
                                    } else if (shift == 16) {
                                        active_n = fp32_refine_active_from_scores(
                                            scores_l1, lead_skip, 0U, m_end, prefix, active_m, h0);
                                    } else {
                                        active_n = fp32_refine_active_compact(
                                            active_m, active_n, static_cast<uint32_t>(shift), prefix, h0);
                                    }
                                }
                            }
                            if (use_helper) {
                                wait_helper(sync_step);
                                if (use_u16) {
                                    accumulate_hist_u16_swar(h0_u16_words, hnc_u16_words);
                                } else {
                                    accumulate_hist_u32(h0, hnc);
                                }
                            }
                        } else {
                            // Streaming mode (local_n > kMaxL1Keys): tile from DRAM per pass (always u32).
                            bool first_tile = true;
                            for (uint32_t t_off = 0U; t_off < local_n; t_off += kMaxL1Keys) {
                                const uint32_t rem_t = local_n - t_off;
                                const uint32_t tile_n = (rem_t < kMaxL1Keys) ? rem_t : kMaxL1Keys;
                                const uint32_t lead_skip =
                                    read_tile_from_dram(r, start_r + local_off_start + t_off, tile_n);
                                const uint32_t half = compute_half(tile_n);
                                const bool use_helper = (half < tile_n);
                                const uint32_t zero_flag = first_tile ? 1U : 0U;

                                if (shift == static_cast<int>(TOP_SHIFT)) {
                                    if (use_helper) {
                                        ++sync_step;
                                        sync[0] = kOpConvertPass1;
                                        sync[1] = lead_skip;
                                        sync[2] = half;
                                        sync[3] = tile_n;
                                        sync[4] = zero_flag;
                                        sync[5] = 0U;
                                        signal_helper(sync_step);
                                    }
                                    hist_pass1_slice<kIsFp32, false>(scores_l1, lead_skip, 0U, half, h0);
                                } else {
                                    if (use_helper) {
                                        ++sync_step;
                                        sync[0] = kOpRefineHist;
                                        sync[1] = lead_skip;
                                        sync[2] = half;
                                        sync[3] = tile_n;
                                        sync[4] = static_cast<uint32_t>(shift);
                                        sync[5] = prefix;
                                        sync[6] = 2U;  // streaming
                                        sync[7] = zero_flag;
                                        sync[8] = 0U;
                                        signal_helper(sync_step);
                                    }
                                    hist_refine_slice<kIsFp32, true>(
                                        scores_l1, lead_skip, 0U, half, static_cast<uint32_t>(shift), prefix, h0);
                                }
                                if (use_helper) {
                                    wait_helper(sync_step);
                                }
                                first_tile = false;
                            }
                            // Tile 0 always has tile_n == kMaxL1Keys (16,384), so helper always ran.
                            accumulate_hist_u32(h0, hnc);
                        }
                    }

                    // 1/2-level tree histogram reduction: Level 1 across active_w, Level 2 across active_h.
                    if (local_x != 0U) {
                        const uint64_t dst =
                            get_noc_addr(row_leader_x, row_leader_y, hist_row_l1 + local_x * hist_send_bytes);
                        l1_release_fence();
                        noc_async_write(hist_row_l1, dst, hist_send_bytes);
                        noc_async_write_barrier();
                        noc_semaphore_inc(row_leader_sem_noc, 1U);
                        noc_semaphore_wait(sem_bcast, 1U);
                        noc_semaphore_set(sem_bcast, 0U);
                        l1_acquire_barrier();
                        prefix = bcast_v[0];
                        pass_status = bcast_v[1];
                        total_valid = bcast_v[2];
                    } else {
                        // Row leader: gather Level 1 peers in this core-row.
                        if (active_w > 1U) {
                            row_gather_target += (active_w - 1U);
                            noc_semaphore_wait_min(sem_row_gather, row_gather_target);
                            l1_acquire_barrier();
                            if (active_w > 4U) {
                                ++sync_step;
                                sync[0] = kOpReduceHistHi;
                                sync[1] = HIST_ROW_OFF;
                                sync[2] = active_w;
                                sync[3] = use_u16 ? kReduceU16Swar : kReduceU32;
                                signal_helper(sync_step);
                                if (use_u16) {
                                    reduce_hist_u16_swar_range(h0_u16_words, active_w, 0U, 64U);
                                } else {
                                    reduce_hist_u32_range(h0, hist_row_l1, active_w, 0U, 128U);
                                }
                                wait_helper(sync_step);
                            } else {
                                if (use_u16) {
                                    reduce_hist_u16_swar_range(h0_u16_words, active_w, 0U, kHistU16Words);
                                } else {
                                    reduce_hist_u32_range(h0, hist_row_l1, active_w, 0U, kHistBins);
                                }
                            }
                        }

                        if (local_y != 0U) {
                            // Send reduced row histogram to group coordinator Level 2 slot.
                            const uint64_t dst = get_noc_addr(coord_x, coord_y, hist_col_l1 + local_y * kHistBytes);
                            l1_release_fence();
                            noc_async_write(hist_row_l1, dst, hist_send_bytes);
                            noc_async_write_barrier();
                            noc_semaphore_inc(coord_col_sem_noc, 1U);
                            noc_semaphore_wait(sem_bcast, 1U);
                            noc_semaphore_set(sem_bcast, 0U);
                            l1_acquire_barrier();
                            prefix = bcast_v[0];
                            pass_status = bcast_v[1];
                            total_valid = bcast_v[2];
                        } else {
                            // Group coordinator: gather Level 2 row-leaders.
                            const bool scan_u16 = use_u16 && (active_h == 1U);
                            const uint32_t* h_scan_u32 = h0;
                            if (active_h > 1U) {
                                col_gather_target += (active_h - 1U);
                                noc_semaphore_wait_min(sem_col_gather, col_gather_target);
                                l1_acquire_barrier();
                                if (use_u16) {
                                    if (active_h > 4U) {
                                        ++sync_step;
                                        sync[0] = kOpReduceHistHi;
                                        sync[1] = HIST_COL_OFF;
                                        sync[2] = active_h;
                                        sync[3] = kReduceU16ToU32;
                                        signal_helper(sync_step);
                                        reduce_hist_u16_to_u32_range(h_col0, h0_u16, hist_col_l1, active_h, 0U, 128U);
                                        wait_helper(sync_step);
                                    } else {
                                        reduce_hist_u16_to_u32_range(
                                            h_col0, h0_u16, hist_col_l1, active_h, 0U, kHistBins);
                                    }
                                    h_scan_u32 = h_col0;
                                } else {
                                    if (active_h > 4U) {
                                        ++sync_step;
                                        sync[0] = kOpReduceHistHi;
                                        sync[1] = HIST_COL_OFF;
                                        sync[2] = active_h;
                                        sync[3] = kReduceU32;
                                        signal_helper(sync_step);
                                        reduce_hist_u32_range(h0, hist_col_l1, active_h, 0U, 128U);
                                        wait_helper(sync_step);
                                    } else {
                                        reduce_hist_u32_range(h0, hist_col_l1, active_h, 0U, kHistBins);
                                    }
                                }
                            }

                            pass_status = 0U;
                            if (shift == static_cast<int>(TOP_SHIFT)) {
                                uint32_t tv = 0U;
                                if (scan_u16) {
                                    for (uint32_t b = 0U; b < kHistBins; ++b) {
                                        tv += h0_u16[b];
                                    }
                                } else {
                                    for (uint32_t b = 0U; b < kHistBins; ++b) {
                                        tv += h_scan_u32[b];
                                    }
                                }
                                total_valid = tv;
                                if (tv == 0U) {
                                    prefix = 0U;
                                    pass_status = 2U;  // all_empty
                                } else if (tv <= kTopK) {
                                    prefix = NEG_INF_ORD;
                                    pass_status = 1U;  // done_early: take all valid keys (> NEG_INF_ORD)
                                }
                            }

                            if (pass_status == 0U) {
                                if (scan_u16) {
                                    for (int b = 255; b >= 0; --b) {
                                        const uint32_t cnt = h0_u16[static_cast<uint32_t>(b)];
                                        if (cnt >= rem) {
                                            prefix |= (static_cast<uint32_t>(b) << static_cast<uint32_t>(shift));
                                            if (cnt == rem) {
                                                pass_status = 1U;
                                            }
                                            break;
                                        }
                                        rem -= cnt;
                                    }
                                } else {
                                    for (int b = 255; b >= 0; --b) {
                                        const uint32_t cnt = h_scan_u32[static_cast<uint32_t>(b)];
                                        if (cnt >= rem) {
                                            prefix |= (static_cast<uint32_t>(b) << static_cast<uint32_t>(shift));
                                            if (cnt == rem) {
                                                pass_status = 1U;
                                            }
                                            break;
                                        }
                                        rem -= cnt;
                                    }
                                }
                            }

                            bcast_v[0] = prefix;
                            bcast_v[1] = pass_status;
                            bcast_v[2] = total_valid;
                            mcast_bcast(16U);
                        }
                    }

                    if (pass_status != 0U) {
                        break;
                    }
                }
            }

            if (pass_status == 2U) {
                if (active_wid == 0U) {
                    for (uint32_t i = 0U; i < kTopK; ++i) {
                        out_ids[i] = kSentinel;
                    }
                    l1_release_fence();
                    noc_async_write(out_ids_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
                    noc_async_write_barrier();
                }
                continue;
            }

            // Pass count: count (gt, eq) strictly for valid keys (k > NEG_INF_ORD).
            const uint32_t thresh = prefix;
            uint32_t brisc_gt = 0U;
            uint32_t brisc_eq = 0U;
            uint32_t nc_gt = 0U;
            uint32_t nc_eq = 0U;
            const bool count_used_helper = cached && (local_n >= kHelperMinElems) && (cached_half < local_n);
            {
                DeviceZoneScopedN("qsa_topk_count");
                if (local_n > 0U) {
                    if (cached) {
                        const uint32_t lead_skip = cached_lead_skip;
                        const uint32_t m_end = count_used_helper ? cached_half : local_n;
                        if (count_used_helper) {
                            ++sync_step;
                            sync[0] = kOpCount;
                            sync[1] = lead_skip;
                            sync[2] = cached_half;
                            sync[3] = local_n;
                            sync[4] = thresh;
                            sync[5] = 0U;
                            signal_helper(sync_step);
                        }
                        count_slice<kIsFp32, false>(scores_l1, lead_skip, 0U, m_end, thresh, brisc_gt, brisc_eq);
                        if (count_used_helper) {
                            wait_helper(sync_step);
                            nc_gt = sync[8];
                            nc_eq = sync[9];
                        }
                    } else {
                        for (uint32_t t_off = 0U; t_off < local_n; t_off += kMaxL1Keys) {
                            const uint32_t rem_t = local_n - t_off;
                            const uint32_t tile_n = (rem_t < kMaxL1Keys) ? rem_t : kMaxL1Keys;
                            const uint32_t lead_skip =
                                read_tile_from_dram(r, start_r + local_off_start + t_off, tile_n);
                            const uint32_t half = compute_half(tile_n);
                            const bool use_helper = (half < tile_n);
                            if (use_helper) {
                                ++sync_step;
                                sync[0] = kOpCount;
                                sync[1] = lead_skip;
                                sync[2] = half;
                                sync[3] = tile_n;
                                sync[4] = thresh;
                                sync[5] = 1U;
                                signal_helper(sync_step);
                            }
                            count_slice<kIsFp32, true>(scores_l1, lead_skip, 0U, half, thresh, brisc_gt, brisc_eq);
                            if (use_helper) {
                                wait_helper(sync_step);
                                nc_gt += sync[8];
                                nc_eq += sync[9];
                            }
                        }
                    }
                }

                volatile tt_l1_ptr uint32_t* my_cnt =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_all_l1 + active_wid * 8U);
                my_cnt[0] = brisc_gt + nc_gt;
                my_cnt[1] = brisc_eq + nc_eq;

                if (active_wid != 0U) {
                    const uint64_t dst_cnt = get_noc_addr(coord_x, coord_y, counts_all_l1 + active_wid * 8U);
                    noc_async_write(counts_all_l1 + active_wid * 8U, dst_cnt, 8U);
                    noc_async_write_barrier();
                    noc_semaphore_inc(coord_col_sem_noc, 1U);
                    noc_semaphore_wait(sem_bcast, 1U);
                    noc_semaphore_set(sem_bcast, 0U);
                    l1_acquire_barrier();
                } else {
                    if (active_cores > 1U) {
                        col_gather_target += (active_cores - 1U);
                        noc_semaphore_wait_min(sem_col_gather, col_gather_target);
                        l1_acquire_barrier();
                    }
                    const volatile tt_l1_ptr uint32_t* cnts =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(counts_all_l1);
                    uint32_t total_gt = 0U;
                    for (uint32_t w = 0U; w < active_cores; ++w) {
                        total_gt += cnts[w * 2U];
                    }
                    const uint32_t n_target = (total_valid < kTopK) ? total_valid : kTopK;
                    uint32_t ties_left = (total_gt < n_target) ? (n_target - total_gt) : 0U;
                    uint32_t off = 0U;
                    for (uint32_t w = 0U; w < active_cores; ++w) {
                        const uint32_t gt_w = cnts[w * 2U];
                        const uint32_t eq_w = cnts[w * 2U + 1U];
                        const uint32_t take_eq = (eq_w < ties_left) ? eq_w : ties_left;
                        ties_left -= take_eq;
                        bcast_v[w * 2U] = off;
                        bcast_v[w * 2U + 1U] = take_eq;
                        off += gt_w + take_eq;
                    }
                    bcast_v[active_cores * 2U] = off;
                    const uint32_t bcast_bytes = (((active_cores * 2U + 1U) * sizeof(uint32_t)) + 15U) & ~15U;
                    mcast_bcast(bcast_bytes);
                }
            }

            // Pass emit: gather selected global IDs in ascending local-offset order.
            {
                DeviceZoneScopedN("qsa_topk_emit");
                const uint32_t my_off = bcast_v[active_wid * 2U];
                const uint32_t my_ties = bcast_v[active_wid * 2U + 1U];
                const uint32_t n_emitted_total = bcast_v[active_cores * 2U];
                uint32_t total_emitted = 0U;

                if (local_n > 0U && (brisc_gt + nc_gt + my_ties) > 0U) {
                    if (cached) {
                        const uint32_t lead_skip = cached_lead_skip;
                        const uint32_t m_end = count_used_helper ? cached_half : local_n;
                        const uint32_t brisc_ties = (brisc_eq < my_ties) ? brisc_eq : my_ties;
                        const uint32_t nc_ties = my_ties - brisc_ties;
                        const uint32_t nc_out_off = my_off + brisc_gt + brisc_ties;
                        const bool use_helper = count_used_helper && (nc_gt + nc_ties > 0U);
                        const uint32_t g_base = start_r + local_off_start;

                        if (use_helper) {
                            ++sync_step;
                            sync[0] = kOpEmit;
                            sync[1] = lead_skip;
                            sync[2] = cached_half;
                            sync[3] = local_n;
                            sync[4] = thresh;
                            sync[5] = g_base;
                            sync[6] = nc_out_off;
                            sync[7] = nc_ties;
                            signal_helper(sync_step);
                        }

                        uint32_t rem_t = brisc_ties;
                        const uint32_t emitted = emit_slice<kIsFp32, kOrderDesc>(
                            scores_l1, lead_skip, 0U, m_end, thresh, g_base, my_off, rem_t, out_ids, out_keys);

                        uint32_t nc_emitted = 0U;
                        if (use_helper) {
                            wait_helper(sync_step);
                            nc_emitted = sync[10];
                        }
                        total_emitted = emitted + nc_emitted;
                    } else {
                        uint32_t emitted = 0U;
                        uint32_t rem_t = my_ties;
                        for (uint32_t t_off = 0U; t_off < local_n; t_off += kMaxL1Keys) {
                            const uint32_t rem_tile = local_n - t_off;
                            const uint32_t tile_n = (rem_tile < kMaxL1Keys) ? rem_tile : kMaxL1Keys;
                            const uint32_t lead_skip =
                                read_tile_from_dram(r, start_r + local_off_start + t_off, tile_n);
                            const uint32_t half = compute_half(tile_n);
                            const bool use_helper = (half < tile_n);
                            if (use_helper) {
                                ++sync_step;
                                sync[0] = kOpConvertOnly;
                                sync[1] = lead_skip;
                                sync[2] = half;
                                sync[3] = tile_n;
                                signal_helper(sync_step);
                            }
                            convert_slice<kIsFp32>(scores_l1, lead_skip, 0U, half);
                            if (use_helper) {
                                wait_helper(sync_step);
                            }
                            const uint32_t g_base = start_r + local_off_start + t_off;
                            emitted += emit_slice<kIsFp32, kOrderDesc>(
                                scores_l1,
                                lead_skip,
                                0U,
                                tile_n,
                                thresh,
                                g_base,
                                my_off + emitted,
                                rem_t,
                                out_ids,
                                out_keys);
                        }
                        total_emitted = emitted;
                    }
                }

                if (active_wid != 0U) {
                    if (total_emitted > 0U) {
                        const uint32_t byte_off = my_off * sizeof(uint32_t);
                        const uint32_t byte_len = total_emitted * sizeof(uint32_t);
                        l1_release_fence();
                        noc_async_write(
                            out_ids_l1 + byte_off, get_noc_addr(coord_x, coord_y, out_ids_l1 + byte_off), byte_len);
                        if constexpr (kOrderDesc) {
                            noc_async_write(
                                out_keys_l1 + byte_off,
                                get_noc_addr(coord_x, coord_y, out_keys_l1 + byte_off),
                                byte_len);
                        }
                        noc_async_write_barrier();
                    }
                    noc_semaphore_inc(coord_col_sem_noc, 1U);
                } else {
                    if (active_cores > 1U) {
                        col_gather_target += (active_cores - 1U);
                        noc_semaphore_wait_min(sem_col_gather, col_gather_target);
                        l1_acquire_barrier();
                    }
                    if constexpr (kFusedBf16) {
                        rank_bf16(out_keys, out_ids, n_emitted_total, reinterpret_cast<u32_alias*>(scores_l1));
                    } else if constexpr (kOrderDesc) {
                        sort_desc_by_key_asc_id(out_keys, out_ids, n_emitted_total);
                    }
                    for (uint32_t i = n_emitted_total; i < kTopK; ++i) {
                        out_ids[i] = kSentinel;
                    }
                    l1_release_fence();
                    noc_async_write(out_ids_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
                    noc_async_write_barrier();
                }
            }
        }
    }

    // 3. Inactive rows r in [m_live, 32): write 0xFFFFFFFF sentinels in parallel from top core IDs downward.
    const uint32_t rev_cid = (TOTAL_CORES - 1U) - global_cid;
    if (m_live + rev_cid < kRows) {
        uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_ids_l1);
        for (uint32_t i = 0U; i < kTopK; ++i) {
            out_ids[i] = kSentinel;
        }
        l1_release_fence();
        for (uint32_t r = m_live + rev_cid; r < kRows; r += TOTAL_CORES) {
            noc_async_write(out_ids_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
        }
        noc_async_write_barrier();
    }

    // 4. Clean helper shutdown + full NoC retirement + semaphore reset for trace replay safety.
    shutdown_helper();
    noc_async_full_barrier();
    noc_semaphore_set(sem_init, 0U);
    noc_semaphore_set(sem_row_gather, 0U);
    noc_semaphore_set(sem_col_gather, 0U);
    noc_semaphore_set(sem_bcast, 0U);
}
