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
constexpr uint32_t kOpSortPacked = 7U;
constexpr uint32_t kOpSplitSmallGt = 8U;

constexpr uint32_t kReduceU32 = 0U;
constexpr uint32_t kReduceU16Swar = 1U;
constexpr uint32_t kReduceU16ToU32 = 2U;

// Strict-aliasing-safe 32-bit word view for buffers also accessed as uint16_t (BF16 pairs, u16 SWAR histograms,
// and parallel descending-sort scratch reusing scores_l1).
using u32_alias = uint32_t __attribute__((__may_alias__));

struct OutPair {
    uint32_t id;
    uint32_t key;
};
static_assert(sizeof(OutPair) == 8U);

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
        for (; i + 3U < end; i += 4U, p32 += 2U) {
            const uint32_t pair0 = p32[0];
            const uint32_t pair1 = p32[1];
            const uint16_t k0 = bf16_to_ordered(static_cast<uint16_t>(pair0 & 0xFFFFU));
            const uint16_t k1 = bf16_to_ordered(static_cast<uint16_t>(pair0 >> 16U));
            const uint16_t k2 = bf16_to_ordered(static_cast<uint16_t>(pair1 & 0xFFFFU));
            const uint16_t k3 = bf16_to_ordered(static_cast<uint16_t>(pair1 >> 16U));
            if constexpr (StoreInPlace) {
                p32[0] = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16U);
                p32[1] = static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16U);
            }
            if (k0 > Traits::kNegInfOrdered) {
                ++hist[k0 >> 8U];
            }
            if (k1 > Traits::kNegInfOrdered) {
                ++hist[k1 >> 8U];
            }
            if (k2 > Traits::kNegInfOrdered) {
                ++hist[k2 >> 8U];
            }
            if (k3 > Traits::kNegInfOrdered) {
                ++hist[k3 >> 8U];
            }
        }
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
                for (; i + 3U < end; i += 4U, p32 += 2U) {
                    const uint32_t pair0 = p32[0];
                    const uint32_t pair1 = p32[1];
                    const uint32_t k0 = pair0 & 0xFFFFU;
                    const uint32_t k1 = pair0 >> 16U;
                    const uint32_t k2 = pair1 & 0xFFFFU;
                    const uint32_t k3 = pair1 >> 16U;
                    if ((k0 & 0xFF00U) == pref16) {
                        ++hist[k0 & 0xFFU];
                    }
                    if ((k1 & 0xFF00U) == pref16) {
                        ++hist[k1 & 0xFFU];
                    }
                    if ((k2 & 0xFF00U) == pref16) {
                        ++hist[k2 & 0xFFU];
                    }
                    if ((k3 & 0xFF00U) == pref16) {
                        ++hist[k3 & 0xFFU];
                    }
                }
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
    uint32_t* out_ids) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    const key_t* keys = reinterpret_cast<const key_t*>(scores_l1) + lead_skip;
    OutPair* out_pairs = reinterpret_cast<OutPair*>(out_ids);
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
                    if constexpr (OrderDesc) {
                        out_pairs[out_off + emitted] = OutPair{g_base + i, static_cast<uint32_t>(k)};
                    } else {
                        out_ids[out_off + emitted] = g_base + i;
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
                    if constexpr (OrderDesc) {
                        out_pairs[out_off + emitted] = OutPair{g_base + i, k0};
                    } else {
                        out_ids[out_off + emitted] = g_base + i;
                    }
                    ++emitted;
                }
                if (k1 >= th && (k1 > th || rt > 0U)) {
                    if (k1 == th) {
                        --rt;
                    }
                    if constexpr (OrderDesc) {
                        out_pairs[out_off + emitted] = OutPair{g_base + i + 1U, k1};
                    } else {
                        out_ids[out_off + emitted] = g_base + i + 1U;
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
                    if constexpr (OrderDesc) {
                        out_pairs[out_off + emitted] = OutPair{g_base + i, static_cast<uint32_t>(k)};
                    } else {
                        out_ids[out_off + emitted] = g_base + i;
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
                if constexpr (OrderDesc) {
                    out_pairs[out_off + emitted] = OutPair{g_base + i, static_cast<uint32_t>(k)};
                } else {
                    out_ids[out_off + emitted] = g_base + i;
                }
                ++emitted;
            }
        }
    }
    rem_t = rt;
    return emitted;
}

FORCE_INLINE uint32_t emit_slice_packed_bf16(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t thresh,
    uint32_t local_base,
    uint32_t out_off,
    uint32_t& rem_t,
    uint32_t* out_packed) {
    using Traits = KeyTraits<false>;
    const uint16_t* keys = reinterpret_cast<const uint16_t*>(scores_l1) + lead_skip;
    const uint16_t th = static_cast<uint16_t>(thresh);
    uint32_t emitted = 0U;
    uint32_t rt = rem_t;
    if (th > Traits::kNegInfOrdered) {
        uint32_t i = begin;
        if (i < end && ((lead_skip + i) & 1U) != 0U) {
            const uint32_t k = keys[i];
            if (k >= th && (k > th || rt > 0U)) {
                if (k == th) {
                    --rt;
                }
                out_packed[out_off + emitted] = (k << 16U) | ((local_base + i) ^ 0xFFFFU);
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
                out_packed[out_off + emitted] = (k0 << 16U) | ((local_base + i) ^ 0xFFFFU);
                ++emitted;
            }
            if (k1 >= th && (k1 > th || rt > 0U)) {
                if (k1 == th) {
                    --rt;
                }
                out_packed[out_off + emitted] = (k1 << 16U) | ((local_base + i + 1U) ^ 0xFFFFU);
                ++emitted;
            }
        }
        if (i < end) {
            const uint32_t k = keys[i];
            if (k >= th && (k > th || rt > 0U)) {
                if (k == th) {
                    --rt;
                }
                out_packed[out_off + emitted] = (k << 16U) | ((local_base + i) ^ 0xFFFFU);
                ++emitted;
            }
        }
        rem_t = rt;
        return emitted;
    }
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t k = keys[i];
        if (k > Traits::kNegInfOrdered) {
            if (k > th || (k == th && rt > 0U)) {
                if (k == th) {
                    --rt;
                }
                out_packed[out_off + emitted] = (k << 16U) | ((local_base + i) ^ 0xFFFFU);
                ++emitted;
            }
        }
    }
    rem_t = rt;
    return emitted;
}

template <bool IsFp32, bool OrderDesc>
FORCE_INLINE uint32_t emit_slice_dispatch(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t thresh,
    uint32_t g_base,
    uint32_t out_off,
    uint32_t& rem_t,
    uint32_t* out_ids,
    bool emit_plain_ids,
    bool emit_packed_bf16) {
    if constexpr (OrderDesc && !IsFp32) {
        if (emit_plain_ids) {
            return emit_slice<false, false>(scores_l1, lead_skip, begin, end, thresh, g_base, out_off, rem_t, out_ids);
        }
        if (emit_packed_bf16) {
            return emit_slice_packed_bf16(scores_l1, lead_skip, begin, end, thresh, g_base, out_off, rem_t, out_ids);
        }
        return emit_slice<false, true>(scores_l1, lead_skip, begin, end, thresh, g_base, out_off, rem_t, out_ids);
    } else {
        (void)emit_plain_ids;
        (void)emit_packed_bf16;
        return emit_slice<IsFp32, OrderDesc>(scores_l1, lead_skip, begin, end, thresh, g_base, out_off, rem_t, out_ids);
    }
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
    for (uint32_t i = 0U; i < kHistU16Words; i += 4U) {
        const uint32_t a0 = dst[i];
        const uint32_t b0 = src[i];
        const uint32_t a1 = dst[i + 1U];
        const uint32_t b1 = src[i + 1U];
        const uint32_t a2 = dst[i + 2U];
        const uint32_t b2 = src[i + 2U];
        const uint32_t a3 = dst[i + 3U];
        const uint32_t b3 = src[i + 3U];
        dst[i] = a0 + b0;
        dst[i + 1U] = a1 + b1;
        dst[i + 2U] = a2 + b2;
        dst[i + 3U] = a3 + b3;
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

// Filters out_pairs[0..n_total-1] (already ordered by id ASC) to keys in [k_lo, k_hi] (full 16-bit keys for BF16;
// byte bins [k_lo, k_hi] at bit shift s_shift for FP32) and sorts the slice into local_sorted[0..my_cnt-1]
// in (key DESC, id ASC) order.
template <bool IsFp32>
FORCE_INLINE void sort_slice_desc(
    const OutPair* out_pairs,
    uint32_t n_total,
    uint32_t s_shift,
    uint32_t k_lo,
    uint32_t k_hi,
    uint32_t my_cnt,
    uint32_t* local_sorted,
    uint32_t scratch_l1) {
    if constexpr (!IsFp32) {
        if (k_lo == k_hi) {
            uint32_t m = 0U;
            for (uint32_t i = 0U; i < n_total; ++i) {
                if (out_pairs[i].key == k_lo) {
                    local_sorted[m++] = out_pairs[i].id;
                }
            }
            return;
        }
        const uint32_t k_span = k_hi - k_lo;
        if (my_cnt <= 32U) {
            OutPair* filt = reinterpret_cast<OutPair*>(scratch_l1);
            uint32_t m = 0U;
            for (uint32_t i = 0U; i < n_total; ++i) {
                const uint32_t k = out_pairs[i].key;
                if ((k - k_lo) <= k_span) {
                    filt[m++] = out_pairs[i];
                }
            }
            for (uint32_t i = 1U; i < m; ++i) {
                const OutPair cur = filt[i];
                uint32_t j = i;
                while (j > 0U && filt[j - 1U].key < cur.key) {
                    filt[j] = filt[j - 1U];
                    --j;
                }
                filt[j] = cur;
            }
            for (uint32_t i = 0U; i < m; ++i) {
                local_sorted[i] = filt[i].id;
            }
            return;
        }
        const uint32_t b_lo = k_lo >> 8U;
        const uint32_t b_hi = k_hi >> 8U;
        if (b_lo == b_hi) {
            const uint32_t lo_span = k_span + 1U;
            uint16_t* cnt = reinterpret_cast<uint16_t*>(scratch_l1);
            for (uint32_t i = 0U; i < lo_span; ++i) {
                cnt[i] = 0U;
            }
            OutPair* filt = reinterpret_cast<OutPair*>(scratch_l1 + kHistU16Bytes);
            uint32_t m = 0U;
            for (uint32_t i = 0U; i < n_total; ++i) {
                const uint32_t d = out_pairs[i].key - k_lo;
                if (d <= k_span) {
                    filt[m++] = out_pairs[i];
                    ++cnt[d];
                }
            }
            uint32_t acc = 0U;
            for (int b = static_cast<int>(lo_span) - 1; b >= 0; --b) {
                const uint32_t v = cnt[b];
                cnt[b] = static_cast<uint16_t>(acc);
                acc += v;
            }
            for (uint32_t i = 0U; i < m; ++i) {
                local_sorted[cnt[filt[i].key - k_lo]++] = filt[i].id;
            }
        } else {
            const uint32_t hi_span = b_hi - b_lo + 1U;
            uint16_t* cnt_lo = reinterpret_cast<uint16_t*>(scratch_l1);
            u32_alias* cnt_lo_w = reinterpret_cast<u32_alias*>(scratch_l1);
            uint16_t* cnt_hi = reinterpret_cast<uint16_t*>(scratch_l1 + kHistU16Bytes);
            OutPair* filt = reinterpret_cast<OutPair*>(scratch_l1 + 2U * kHistU16Bytes);
            OutPair* tmp = reinterpret_cast<OutPair*>(scratch_l1 + 2U * kHistU16Bytes + kTopK * sizeof(OutPair));
            for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                cnt_lo_w[i] = 0U;
            }
            for (uint32_t i = 0U; i < hi_span; ++i) {
                cnt_hi[i] = 0U;
            }
            uint32_t m = 0U;
            uint32_t min_lo = 255U;
            uint32_t max_lo = 0U;
            for (uint32_t i = 0U; i < n_total; ++i) {
                const uint32_t k = out_pairs[i].key;
                if ((k - k_lo) <= k_span) {
                    const uint32_t lo = k & 0xFFU;
                    filt[m++] = out_pairs[i];
                    ++cnt_lo[lo];
                    ++cnt_hi[(k >> 8U) - b_lo];
                    if (lo < min_lo) {
                        min_lo = lo;
                    }
                    if (lo > max_lo) {
                        max_lo = lo;
                    }
                }
            }
            uint32_t acc_lo = 0U;
            for (int b = static_cast<int>(max_lo); b >= static_cast<int>(min_lo); --b) {
                const uint32_t v = cnt_lo[b];
                cnt_lo[b] = static_cast<uint16_t>(acc_lo);
                acc_lo += v;
            }
            uint32_t acc_hi = 0U;
            for (int b = static_cast<int>(hi_span) - 1; b >= 0; --b) {
                const uint32_t v = cnt_hi[b];
                cnt_hi[b] = static_cast<uint16_t>(acc_hi);
                acc_hi += v;
            }
            for (uint32_t i = 0U; i < m; ++i) {
                tmp[cnt_lo[filt[i].key & 0xFFU]++] = filt[i];
            }
            for (uint32_t i = 0U; i < m; ++i) {
                local_sorted[cnt_hi[(tmp[i].key >> 8U) - b_lo]++] = tmp[i].id;
            }
        }
    } else {
        if (s_shift == 0U && k_lo == k_hi) {
            uint32_t m = 0U;
            for (uint32_t i = 0U; i < n_total; ++i) {
                if ((out_pairs[i].key & 0xFFU) == k_lo) {
                    local_sorted[m++] = out_pairs[i].id;
                }
            }
            return;
        }
        uint32_t* slice_keys = reinterpret_cast<uint32_t*>(scratch_l1);
        uint32_t m = 0U;
        for (uint32_t i = 0U; i < n_total; ++i) {
            const uint32_t k = out_pairs[i].key;
            const uint32_t b = (k >> s_shift) & 0xFFU;
            if (b >= k_lo && b <= k_hi) {
                slice_keys[m] = k;
                local_sorted[m] = out_pairs[i].id;
                ++m;
            }
        }
        sort_desc_by_key_asc_id(slice_keys, local_sorted, m);
    }
}

// Descending insertion/Shell sort for small uint32_t buffers (used for packed BF16 values).
FORCE_INLINE void sort_u32_desc(uint32_t* arr, uint32_t n) {
    if (n <= 32U) {
        for (uint32_t j = 1U; j < n; ++j) {
            const uint32_t cur = arr[j];
            uint32_t k = j;
            while (k > 0U && arr[k - 1U] < cur) {
                arr[k] = arr[k - 1U];
                --k;
            }
            arr[k] = cur;
        }
    } else {
        constexpr uint32_t kGaps[4] = {23U, 8U, 3U, 1U};
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t gap = kGaps[g];
            if (gap >= n) {
                continue;
            }
            for (uint32_t j = gap; j < n; ++j) {
                const uint32_t cur = arr[j];
                uint32_t k = j;
                while (k >= gap && arr[k - gap] < cur) {
                    arr[k] = arr[k - gap];
                    k -= gap;
                }
                arr[k] = cur;
            }
        }
    }
}

// Packed BF16 path (len_r <= 65536): packed[i] = (key16 << 16) | (local_idx16 ^ 0xFFFF) so descending uint32
// order is exact (key DESC, id ASC). Split across BRISC + NCRISC on each Row-0 core and merged into local_sorted.
FORCE_INLINE uint32_t filter_and_sort_packed_bf16_range(
    const uint32_t* packed, uint32_t begin, uint32_t end, uint32_t k_lo, uint32_t k_hi, uint32_t* filt) {
    const uint32_t lo32 = k_lo << 16U;
    const uint32_t span32 = ((k_hi - k_lo) << 16U) | 0xFFFFU;
    uint32_t m = 0U;
    uint32_t i = begin;
    for (; i + 3U < end; i += 4U) {
        const uint32_t p0 = packed[i];
        const uint32_t p1 = packed[i + 1U];
        const uint32_t p2 = packed[i + 2U];
        const uint32_t p3 = packed[i + 3U];
        if ((p0 - lo32) <= span32) {
            filt[m++] = p0;
        }
        if ((p1 - lo32) <= span32) {
            filt[m++] = p1;
        }
        if ((p2 - lo32) <= span32) {
            filt[m++] = p2;
        }
        if ((p3 - lo32) <= span32) {
            filt[m++] = p3;
        }
    }
    for (; i < end; ++i) {
        const uint32_t p = packed[i];
        if ((p - lo32) <= span32) {
            filt[m++] = p;
        }
    }
    if (k_lo == k_hi || m <= 1U) {
        return m;
    }
    sort_u32_desc(filt, m);
    return m;
}

FORCE_INLINE void merge_packed_bf16_to_ids(
    const uint32_t* a, uint32_t na, const uint32_t* b, uint32_t nb, bool equal_keys, uint32_t start_r, uint32_t* dst) {
    if (equal_keys) {
        uint32_t o = 0U;
        for (uint32_t i = 0U; i < na; ++i) {
            dst[o++] = start_r + ((a[i] & 0xFFFFU) ^ 0xFFFFU);
        }
        for (uint32_t j = 0U; j < nb; ++j) {
            dst[o++] = start_r + ((b[j] & 0xFFFFU) ^ 0xFFFFU);
        }
        return;
    }
    uint32_t ia = 0U;
    uint32_t ib = 0U;
    uint32_t o = 0U;
    while (ia < na && ib < nb) {
        const uint32_t va = a[ia];
        const uint32_t vb = b[ib];
        if (va > vb) {
            dst[o++] = start_r + ((va & 0xFFFFU) ^ 0xFFFFU);
            ++ia;
        } else {
            dst[o++] = start_r + ((vb & 0xFFFFU) ^ 0xFFFFU);
            ++ib;
        }
    }
    while (ia < na) {
        dst[o++] = start_r + ((a[ia++] & 0xFFFFU) ^ 0xFFFFU);
    }
    while (ib < nb) {
        dst[o++] = start_r + ((b[ib++] & 0xFFFFU) ^ 0xFFFFU);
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
    constexpr uint32_t SPLIT_HIST_OFF = get_compile_time_arg_val(19);
    constexpr uint32_t META_OFF = get_compile_time_arg_val(20);
    constexpr uint32_t WIN_STAGE_OFF = get_compile_time_arg_val(21);
    constexpr uint32_t SYNC_OFF = get_compile_time_arg_val(22);
    constexpr uint32_t MY_HIST_OFF = get_compile_time_arg_val(23);

    constexpr auto scores_args = TensorAccessorArgs<24, 14>();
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
    const uint32_t my_hist_l1 = base_l1 + MY_HIST_OFF;
    const uint32_t counts_all_l1 = base_l1 + COUNTS_ALL_OFF;
    const uint32_t bcast_l1 = base_l1 + BCAST_OFF;
    const uint32_t out_ids_l1 = base_l1 + OUT_IDS_OFF;
    const uint32_t split_hist_l1 = base_l1 + SPLIT_HIST_OFF;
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

            const auto windows_acc = TensorAccessor(windows_args, windows_addr, windows_page_bytes);
            if (has_live_rows != 0U) {
                const auto live_acc = TensorAccessor(live_args, live_addr, live_page_bytes);
                noc_async_read(live_acc.get_noc_addr(0), live_stage_l1, 4U);
                // Speculatively prefetch windows[0] (and stats_out) in parallel with live_rows_table so M_live == 1
                // avoids a second serial DRAM round-trip.
                noc_async_read(windows_acc.get_noc_addr(0), win_stage_l1, 8U);
                if (has_stats_out != 0U) {
                    const auto stats_acc = TensorAccessor(stats_args, stats_addr, stats_page_bytes);
                    noc_async_read(stats_acc.get_noc_addr(0), stats_stage_l1, 8U);
                }
                noc_async_read_barrier();
                l1_acquire_barrier();
                m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_stage_l1);
                if (m_live > kRows) {
                    m_live = kRows;
                }
                if (m_live > 1U) {
                    for (uint32_t r = 1U; r < m_live; ++r) {
                        noc_async_read(windows_acc.get_noc_addr(r), win_stage_l1 + r * 64U, 8U);
                    }
                    noc_async_read_barrier();
                    l1_acquire_barrier();
                }
            } else {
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
            if (TOTAL_CORES > 1U) {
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
        uint16_t* split_hist = reinterpret_cast<uint16_t*>(split_hist_l1);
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

            bool bcast_pending = false;
            auto wait_bcast = [&]() {
                if (bcast_pending) {
                    noc_async_write_barrier();
                    bcast_pending = false;
                }
            };
            auto mcast_bcast = [&](uint32_t bytes) {
                if (active_cores > 1U) {
                    *sem_val = 1U;
                    l1_release_fence();
                    noc_async_write_multicast(bcast_l1, row_mc_bcast, bytes, active_cores - 1U, /*linked=*/true);
                    noc_semaphore_set_multicast(sem_val_l1, row_mc_sem, active_cores - 1U, /*linked=*/false);
                    bcast_pending = true;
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
            bool pass1_h0_zeroed = false;
            if (cached && local_n > 0U) {
                DeviceZoneScopedN("qsa_topk_read");
                const uint32_t g_lo = start_r + local_off_start;
                const uint32_t g_lo_aligned = g_lo & ~(ALIGN_ELEMS - 1U);
                cached_lead_skip = g_lo - g_lo_aligned;
                const uint32_t read_bytes = (cached_lead_skip + local_n) * ELEM_BYTES;
                noc_async_read(scores_acc.get_noc_addr(r, g_lo_aligned * ELEM_BYTES), scores_l1, read_bytes);
                // Overlap Pass-1 histogram zeroing with the DRAM score fetch.
                if (use_u16) {
                    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                        h0_u16_words[i] = 0U;
                    }
                } else {
                    for (uint32_t b = 0U; b < kHistBins; ++b) {
                        h0[b] = 0U;
                    }
                }
                pass1_h0_zeroed = true;
                noc_async_read_barrier();
                l1_acquire_barrier();
                cached_half = compute_half(local_n);
            }

            uint32_t prefix = 0U;
            uint32_t rem = kTopK;
            uint32_t active_n = 0U;
            uint32_t total_valid = 0U;
            uint32_t pass_status = 0U;  // 0=continue, 1=done_early, 2=all_empty
            uint32_t split_shift = TOP_SHIFT;
            uint32_t split_b_max = 0U;
            uint32_t split_b_thresh = 0U;
            bool split_hist_valid = false;
            bool bf16_pass2_lo_hist = false;
            uint32_t bf16_gt_sum = 0U;
            uint32_t bf16_hi_thresh = 0U;
            uint32_t bf16_lo_max = 0U;
            uint32_t bf16_lo_thresh = 0U;
            uint32_t bf16_lo_gt = 0U;
            bool bf16_all_equal = false;
            bool bf16_small_gt = false;
            bool bf16_skip_count = false;
            uint32_t bf16_c0_eq = 0U;
            uint32_t bf16_c0_nc_eq = 0U;
            uint16_t bf16_gt_hi_peer[GRID_W];
            uint32_t my_pass1_gt = 0U;
            uint32_t nc_pass1_gt = 0U;
            bool did_pass2 = false;
            const uint32_t my_hist_src_l1 = (local_x == 0U) ? my_hist_l1 : hist_row_l1;
            const bool count_used_helper = cached && (local_n >= kHelperMinElems) && (cached_half < local_n);
            const bool use_hist_count = (!kIsFp32) && cached && (local_n >= 4096U);

            {
                DeviceZoneScopedN("qsa_topk_radix");
                for (int shift = static_cast<int>(TOP_SHIFT); shift >= 0; shift -= 8) {
                    const bool cached_use_helper =
                        (local_n > 0U) && cached && (local_n >= kHelperMinElems) && (cached_half < local_n);
                    if (cached_use_helper) {
                        ++sync_step;
                        if (shift == static_cast<int>(TOP_SHIFT)) {
                            sync[0] = kOpConvertPass1;
                            sync[1] = cached_lead_skip;
                            sync[2] = cached_half;
                            sync[3] = local_n;
                            sync[4] = 1U;
                            sync[5] = use_u16 ? 1U : 0U;
                        } else {
                            const uint32_t mode = (!kIsFp32 || shift == 16) ? 0U : 1U;
                            sync[0] = kOpRefineHist;
                            sync[1] = cached_lead_skip;
                            sync[2] = cached_half;
                            sync[3] = local_n;
                            sync[4] = static_cast<uint32_t>(shift);
                            sync[5] = prefix;
                            sync[6] = mode;
                            sync[7] = 1U;
                            sync[8] = use_u16 ? 1U : 0U;
                        }
                        signal_helper(sync_step);
                    }
                    if (!(pass1_h0_zeroed && shift == static_cast<int>(TOP_SHIFT))) {
                        if (use_u16) {
                            for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                                h0_u16_words[i] = 0U;
                            }
                        } else {
                            for (uint32_t b = 0U; b < kHistBins; ++b) {
                                h0[b] = 0U;
                            }
                        }
                    }

                    if (local_n > 0U) {
                        if (cached) {
                            const uint32_t lead_skip = cached_lead_skip;
                            const bool use_helper = cached_use_helper;
                            const uint32_t m_end = use_helper ? cached_half : local_n;

                            if (shift == static_cast<int>(TOP_SHIFT)) {
                                if (use_u16) {
                                    hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, 0U, m_end, h0_u16);
                                } else {
                                    hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, 0U, m_end, h0);
                                }
                            } else {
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

                    // Save core's own histogram before Level-1 reduction overwrites hist_row_l1 on local_x == 0.
                    if constexpr (!kIsFp32) {
                        if (use_hist_count && local_x == 0U) {
                            if (use_u16) {
                                u32_alias* dst_w = reinterpret_cast<u32_alias*>(my_hist_l1);
                                for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                                    dst_w[i] = h0_u16_words[i];
                                }
                            } else {
                                uint32_t* dst_u = reinterpret_cast<uint32_t*>(my_hist_l1);
                                for (uint32_t b = 0U; b < kHistBins; ++b) {
                                    dst_u[b] = h0[b];
                                }
                            }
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
                        if constexpr (!kIsFp32 && kOrderDesc) {
                            if (shift == 0) {
                                const uint32_t flags = bcast_v[3];
                                bf16_all_equal = ((flags & 1U) != 0U);
                                bf16_skip_count = ((flags & 2U) != 0U);
                                bf16_small_gt = ((flags & 4U) != 0U);
                            }
                        }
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

                        const bool use_u16_col = use_u16 && (len_r <= 65535U);
                        if (local_y != 0U) {
                            // Send reduced row histogram to group coordinator Level 2 slot.
                            const uint32_t col_stride = use_u16_col ? kHistU16Bytes : kHistBytes;
                            const uint64_t dst = get_noc_addr(coord_x, coord_y, hist_col_l1 + local_y * col_stride);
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
                            if constexpr (!kIsFp32 && kOrderDesc) {
                                if (shift == 0) {
                                    const uint32_t flags = bcast_v[3];
                                    bf16_all_equal = ((flags & 1U) != 0U);
                                    bf16_small_gt = ((flags & 4U) != 0U);
                                }
                            }
                        } else {
                            // Group coordinator: gather Level 2 row-leaders.
                            const bool scan_u16 = use_u16 && (active_h == 1U || use_u16_col);
                            const uint32_t* h_scan_u32 = h0;
                            if (active_h > 1U) {
                                col_gather_target += (active_h - 1U);
                                noc_semaphore_wait_min(sem_col_gather, col_gather_target);
                                l1_acquire_barrier();
                                if (use_u16_col) {
                                    u32_alias* col_u16_w = reinterpret_cast<u32_alias*>(hist_col_l1);
                                    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                                        col_u16_w[i] = h0_u16_words[i];
                                    }
                                    if (active_h > 4U) {
                                        ++sync_step;
                                        sync[0] = kOpReduceHistHi;
                                        sync[1] = HIST_COL_OFF;
                                        sync[2] = active_h;
                                        sync[3] = kReduceU16Swar;
                                        signal_helper(sync_step);
                                        reduce_hist_u16_swar_range(col_u16_w, active_h, 0U, 64U);
                                        wait_helper(sync_step);
                                    } else {
                                        reduce_hist_u16_swar_range(col_u16_w, active_h, 0U, kHistU16Words);
                                    }
                                    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                                        h0_u16_words[i] = col_u16_w[i];
                                    }
                                } else if (use_u16) {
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
                            if (shift == static_cast<int>(TOP_SHIFT) && (kIsFp32 || !kOrderDesc)) {
                                uint32_t tv = 0U;
                                if (scan_u16) {
                                    uint32_t tv_even = 0U;
                                    uint32_t tv_odd = 0U;
                                    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                                        const uint32_t w = h0_u16_words[i];
                                        tv_even += w & 0xFFFFU;
                                        tv_odd += w >> 16U;
                                    }
                                    tv = tv_even + tv_odd;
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
                                    if constexpr (kOrderDesc) {
                                        uint32_t b_lo = 255U;
                                        uint32_t b_hi = 0U;
                                        for (uint32_t b = 0U; b < kHistBins; ++b) {
                                            const uint32_t cnt =
                                                scan_u16 ? static_cast<uint32_t>(h0_u16[b]) : h_scan_u32[b];
                                            split_hist[b] = static_cast<uint16_t>(cnt);
                                            if (cnt > 0U) {
                                                if (b < b_lo) {
                                                    b_lo = b;
                                                }
                                                if (b > b_hi) {
                                                    b_hi = b;
                                                }
                                            }
                                        }
                                        split_shift = TOP_SHIFT;
                                        split_b_thresh = b_lo;
                                        split_b_max = b_hi;
                                        split_hist_valid = true;
                                    }
                                }
                            }

                            if (pass_status == 0U) {
                                if constexpr (!kIsFp32 && kOrderDesc) {
                                    if (bf16_pass2_lo_hist) {
                                        uint16_t* lo_hist = reinterpret_cast<uint16_t*>(nc_hist_l1);
                                        uint32_t first_lo = 0U;
                                        bool found_first = false;
                                        uint32_t lo_gt = 0U;
                                        uint32_t lo_th = 0U;
                                        if (scan_u16) {
                                            for (int wi = static_cast<int>(kHistU16Words) - 1; wi >= 0; --wi) {
                                                const uint32_t w = h0_u16_words[wi];
                                                if (w == 0U) {
                                                    if (found_first) {
                                                        reinterpret_cast<u32_alias*>(lo_hist)[wi] = 0U;
                                                    }
                                                    continue;
                                                }
                                                const uint32_t b_odd = static_cast<uint32_t>(wi) * 2U + 1U;
                                                const uint32_t c_odd = w >> 16U;
                                                if (c_odd != 0U) {
                                                    if (!found_first) {
                                                        first_lo = b_odd;
                                                        found_first = true;
                                                    }
                                                    if (c_odd >= rem) {
                                                        lo_th = b_odd;
                                                        prefix |= b_odd;
                                                        if (c_odd == rem) {
                                                            pass_status = 1U;
                                                        }
                                                        break;
                                                    }
                                                    lo_hist[b_odd] = static_cast<uint16_t>(c_odd);
                                                    lo_gt += c_odd;
                                                    rem -= c_odd;
                                                } else if (found_first) {
                                                    lo_hist[b_odd] = 0U;
                                                }
                                                const uint32_t b_even = static_cast<uint32_t>(wi) * 2U;
                                                const uint32_t c_even = w & 0xFFFFU;
                                                if (c_even != 0U) {
                                                    if (!found_first) {
                                                        first_lo = b_even;
                                                        found_first = true;
                                                    }
                                                    if (c_even >= rem) {
                                                        lo_th = b_even;
                                                        prefix |= b_even;
                                                        if (c_even == rem) {
                                                            pass_status = 1U;
                                                        }
                                                        break;
                                                    }
                                                    lo_hist[b_even] = static_cast<uint16_t>(c_even);
                                                    lo_gt += c_even;
                                                    rem -= c_even;
                                                } else if (found_first) {
                                                    lo_hist[b_even] = 0U;
                                                }
                                            }
                                        } else {
                                            int b = 255;
                                            while (b >= 0 && h_scan_u32[static_cast<uint32_t>(b)] == 0U) {
                                                --b;
                                            }
                                            first_lo = (b >= 0) ? static_cast<uint32_t>(b) : 0U;
                                            for (; b >= 0; --b) {
                                                const uint32_t bu = static_cast<uint32_t>(b);
                                                const uint32_t cnt = h_scan_u32[bu];
                                                if (cnt >= rem) {
                                                    lo_th = bu;
                                                    prefix |= bu;
                                                    if (cnt == rem) {
                                                        pass_status = 1U;
                                                    }
                                                    break;
                                                }
                                                lo_hist[bu] = static_cast<uint16_t>(cnt);
                                                lo_gt += cnt;
                                                rem -= cnt;
                                            }
                                        }
                                        bf16_lo_max = first_lo;
                                        bf16_lo_thresh = lo_th;
                                        bf16_lo_gt = lo_gt;
                                        bf16_all_equal = (bf16_gt_sum == 0U && lo_gt == 0U);
                                        bf16_small_gt = (!bf16_all_equal) && ((bf16_gt_sum + lo_gt) <= 64U);
                                        // lo_hist aliases nc_hist_l1 (the Pass-2 scan only writes bins > lo_th); save
                                        // Core 0's helper-local Pass-2 count at lo_th before overwriting it.
                                        bf16_c0_nc_eq = static_cast<uint32_t>(lo_hist[lo_th]);
                                        if (!bf16_all_equal) {
                                            lo_hist[lo_th] = static_cast<uint16_t>(rem);
                                        }
                                    } else {
                                        uint32_t first_b = 0U;
                                        uint32_t last_b = 0U;
                                        bool found_first = false;
                                        bool found_thresh = false;
                                        uint32_t gt_sum = 0U;
                                        uint32_t b_th = 0U;
                                        if (scan_u16) {
                                            for (int wi = static_cast<int>(kHistU16Words) - 1; wi >= 0; --wi) {
                                                const uint32_t w = h0_u16_words[wi];
                                                if (w == 0U) {
                                                    if (found_first) {
                                                        reinterpret_cast<u32_alias*>(split_hist)[wi] = 0U;
                                                    }
                                                    continue;
                                                }
                                                const uint32_t b_odd = static_cast<uint32_t>(wi) * 2U + 1U;
                                                const uint32_t c_odd = w >> 16U;
                                                if (c_odd != 0U) {
                                                    if (!found_first) {
                                                        first_b = b_odd;
                                                        found_first = true;
                                                    }
                                                    last_b = b_odd;
                                                    if (c_odd >= rem) {
                                                        b_th = b_odd;
                                                        found_thresh = true;
                                                        prefix |= (b_odd << static_cast<uint32_t>(shift));
                                                        if (c_odd == rem) {
                                                            pass_status = 1U;
                                                        }
                                                        break;
                                                    }
                                                    split_hist[b_odd] = static_cast<uint16_t>(c_odd);
                                                    gt_sum += c_odd;
                                                    rem -= c_odd;
                                                } else if (found_first) {
                                                    split_hist[b_odd] = 0U;
                                                }
                                                const uint32_t b_even = static_cast<uint32_t>(wi) * 2U;
                                                const uint32_t c_even = w & 0xFFFFU;
                                                if (c_even != 0U) {
                                                    if (!found_first) {
                                                        first_b = b_even;
                                                        found_first = true;
                                                    }
                                                    last_b = b_even;
                                                    if (c_even >= rem) {
                                                        b_th = b_even;
                                                        found_thresh = true;
                                                        prefix |= (b_even << static_cast<uint32_t>(shift));
                                                        if (c_even == rem) {
                                                            pass_status = 1U;
                                                        }
                                                        break;
                                                    }
                                                    split_hist[b_even] = static_cast<uint16_t>(c_even);
                                                    gt_sum += c_even;
                                                    rem -= c_even;
                                                } else if (found_first) {
                                                    split_hist[b_even] = 0U;
                                                }
                                            }
                                        } else {
                                            int b = 255;
                                            while (b >= 0 && h_scan_u32[static_cast<uint32_t>(b)] == 0U) {
                                                --b;
                                            }
                                            if (b >= 0) {
                                                first_b = static_cast<uint32_t>(b);
                                                found_first = true;
                                            }
                                            for (; b >= 0; --b) {
                                                const uint32_t bu = static_cast<uint32_t>(b);
                                                const uint32_t cnt = h_scan_u32[bu];
                                                if (cnt > 0U) {
                                                    last_b = bu;
                                                }
                                                if (cnt >= rem) {
                                                    b_th = bu;
                                                    found_thresh = true;
                                                    prefix |= (bu << static_cast<uint32_t>(shift));
                                                    if (cnt == rem) {
                                                        pass_status = 1U;
                                                    }
                                                    break;
                                                }
                                                split_hist[bu] = static_cast<uint16_t>(cnt);
                                                gt_sum += cnt;
                                                rem -= cnt;
                                            }
                                        }
                                        if (!found_first) {
                                            total_valid = 0U;
                                            prefix = 0U;
                                            pass_status = 2U;
                                        } else if (!found_thresh) {
                                            total_valid = gt_sum;
                                            prefix = NEG_INF_ORD;
                                            pass_status = 1U;
                                            split_shift = static_cast<uint32_t>(shift);
                                            split_b_max = first_b;
                                            split_b_thresh = last_b;
                                            split_hist_valid = true;
                                        } else {
                                            total_valid = kTopK;
                                            split_hist[b_th] = static_cast<uint16_t>(rem);
                                            split_shift = static_cast<uint32_t>(shift);
                                            split_b_max = first_b;
                                            split_b_thresh = b_th;
                                            split_hist_valid = true;
                                            if (pass_status == 0U) {
                                                bf16_pass2_lo_hist = true;
                                                bf16_gt_sum = gt_sum;
                                                bf16_hi_thresh = b_th;
                                                if (active_h == 1U && use_u16 && gt_sum <= 64U) {
                                                    for (uint32_t w = 1U; w < active_w; ++w) {
                                                        bf16_gt_hi_peer[w] = 0U;
                                                    }
                                                    if (gt_sum > 0U) {
                                                        for (uint32_t b = b_th + 1U; b <= first_b; ++b) {
                                                            if (split_hist[b] != 0U) {
                                                                for (uint32_t w = 1U; w < active_w; ++w) {
                                                                    bf16_gt_hi_peer[w] +=
                                                                        reinterpret_cast<const uint16_t*>(
                                                                            hist_row_l1 + w * kHistU16Bytes)[b];
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else if constexpr (kOrderDesc) {
                                    if (!split_hist_valid) {
                                        uint32_t first_b = 0U;
                                        bool seen_nonzero = false;
                                        uint32_t gt_sum = 0U;
                                        uint32_t b_th = 0U;
                                        for (int b = 255; b >= 0; --b) {
                                            const uint32_t bu = static_cast<uint32_t>(b);
                                            const uint32_t cnt =
                                                scan_u16 ? static_cast<uint32_t>(h0_u16[bu]) : h_scan_u32[bu];
                                            if (cnt > 0U && !seen_nonzero) {
                                                first_b = bu;
                                                seen_nonzero = true;
                                            }
                                            if (cnt >= rem) {
                                                b_th = bu;
                                                prefix |= (bu << static_cast<uint32_t>(shift));
                                                if (cnt == rem) {
                                                    pass_status = 1U;
                                                }
                                                break;
                                            }
                                            split_hist[bu] = static_cast<uint16_t>(cnt);
                                            gt_sum += cnt;
                                            rem -= cnt;
                                        }
                                        if (gt_sum > 0U || pass_status == 1U || shift == 0) {
                                            split_hist[b_th] = static_cast<uint16_t>(rem);
                                            split_shift = static_cast<uint32_t>(shift);
                                            split_b_max = first_b;
                                            split_b_thresh = b_th;
                                            split_hist_valid = true;
                                        }
                                    } else {
                                        for (int b = 255; b >= 0; --b) {
                                            const uint32_t bu = static_cast<uint32_t>(b);
                                            const uint32_t cnt =
                                                scan_u16 ? static_cast<uint32_t>(h0_u16[bu]) : h_scan_u32[bu];
                                            if (cnt >= rem) {
                                                prefix |= (bu << static_cast<uint32_t>(shift));
                                                if (cnt == rem) {
                                                    pass_status = 1U;
                                                }
                                                break;
                                            }
                                            rem -= cnt;
                                        }
                                    }
                                } else {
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
                            }

                            wait_bcast();
                            bcast_v[0] = prefix;
                            bcast_v[1] = pass_status;
                            bcast_v[2] = total_valid;
                            uint32_t pass_bcast_bytes = 16U;
                            if constexpr (!kIsFp32 && kOrderDesc) {
                                if (shift == 0 && (bf16_all_equal || bf16_small_gt)) {
                                    uint32_t flags = bf16_all_equal ? 1U : 4U;
                                    if (active_h == 1U && use_u16) {
                                        bf16_skip_count = true;
                                        flags |= 2U;
                                        const uint16_t* lo_hist = reinterpret_cast<const uint16_t*>(nc_hist_l1);
                                        uint32_t gt_arr[GRID_W];
                                        uint32_t eq_arr[GRID_W];
                                        uint32_t peer_gt_sum = 0U;
                                        uint32_t peer_eq_sum = 0U;
                                        for (uint32_t w = 1U; w < active_w; ++w) {
                                            gt_arr[w] = bf16_gt_hi_peer[w];
                                            const uint32_t eq_w = reinterpret_cast<const uint16_t*>(
                                                hist_row_l1 + w * kHistU16Bytes)[bf16_lo_thresh];
                                            eq_arr[w] = eq_w;
                                            peer_eq_sum += eq_w;
                                        }
                                        if (bf16_lo_gt > 0U) {
                                            for (uint32_t b = bf16_lo_thresh + 1U; b <= bf16_lo_max; ++b) {
                                                if (lo_hist[b] != 0U) {
                                                    for (uint32_t w = 1U; w < active_w; ++w) {
                                                        gt_arr[w] += reinterpret_cast<const uint16_t*>(
                                                            hist_row_l1 + w * kHistU16Bytes)[b];
                                                    }
                                                }
                                            }
                                        }
                                        for (uint32_t w = 1U; w < active_w; ++w) {
                                            peer_gt_sum += gt_arr[w];
                                        }
                                        const uint32_t total_gt = bf16_gt_sum + bf16_lo_gt;
                                        gt_arr[0] = total_gt - peer_gt_sum;
                                        eq_arr[0] = static_cast<uint32_t>(h0_u16[bf16_lo_thresh]) - peer_eq_sum;
                                        bf16_c0_eq = eq_arr[0];
                                        uint32_t ties_left = kTopK - total_gt;
                                        uint32_t off = 0U;
                                        for (uint32_t w = 0U; w < active_w; ++w) {
                                            const uint32_t take_eq = (eq_arr[w] < ties_left) ? eq_arr[w] : ties_left;
                                            ties_left -= take_eq;
                                            bcast_v[4U + w * 2U] = off;
                                            bcast_v[4U + w * 2U + 1U] = take_eq;
                                            off += gt_arr[w] + take_eq;
                                        }
                                        bcast_v[4U + active_w * 2U] = off;
                                        pass_bcast_bytes =
                                            (((4U + active_w * 2U + 1U) * sizeof(uint32_t)) + 15U) & ~15U;
                                    }
                                    bcast_v[3] = flags;
                                } else {
                                    bcast_v[3] = 0U;
                                }
                            } else {
                                bcast_v[3] = 0U;
                            }
                            mcast_bcast(pass_bcast_bytes);
                        }
                    }

                    if constexpr (!kIsFp32) {
                        if (use_hist_count && shift == 8 && pass_status == 0U) {
                            const uint32_t hi_th = (prefix >> 8U) & 0xFFU;
                            uint32_t g = 0U;
                            uint32_t ng = 0U;
                            if (use_u16) {
                                const uint16_t* mh = reinterpret_cast<const uint16_t*>(my_hist_src_l1);
                                const uint16_t* nh = reinterpret_cast<const uint16_t*>(nc_hist_l1);
                                for (uint32_t b = hi_th + 1U; b < kHistBins; ++b) {
                                    g += mh[b];
                                }
                                if (count_used_helper) {
                                    for (uint32_t b = hi_th + 1U; b < kHistBins; ++b) {
                                        ng += nh[b];
                                    }
                                }
                            } else {
                                const uint32_t* mh = reinterpret_cast<const uint32_t*>(my_hist_src_l1);
                                for (uint32_t b = hi_th + 1U; b < kHistBins; ++b) {
                                    g += mh[b];
                                }
                                if (count_used_helper) {
                                    for (uint32_t b = hi_th + 1U; b < kHistBins; ++b) {
                                        ng += hnc[b];
                                    }
                                }
                            }
                            my_pass1_gt = g;
                            nc_pass1_gt = ng;
                        } else if (shift == 0) {
                            did_pass2 = true;
                        }
                    }

                    if (pass_status != 0U) {
                        break;
                    }
                }
            }

            if (pass_status == 2U) {
                if (active_wid == 0U) {
                    wait_bcast();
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
            bool hist_count_no_split = false;
            if constexpr (!kIsFp32 && kOrderDesc) {
                if (bf16_skip_count && bf16_all_equal) {
                    const uint32_t lo_th = thresh & 0xFFU;
                    const uint32_t my_total_eq = (active_wid == 0U) ? bf16_c0_eq : static_cast<uint32_t>(h0_u16[lo_th]);
                    if (count_used_helper) {
                        // Core 0 saved its helper-local Pass-2 count before lo_hist aliased nc_hist_l1.
                        nc_eq = (active_wid == 0U)
                                    ? bf16_c0_nc_eq
                                    : static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(nc_hist_l1)[lo_th]);
                        brisc_eq = my_total_eq - nc_eq;
                    } else {
                        brisc_eq = my_total_eq;
                    }
                }
            }
            if (!bf16_skip_count) {
                DeviceZoneScopedN("qsa_topk_count");
                bool used_hist_count = false;
                if constexpr (!kIsFp32) {
                    if (use_hist_count && did_pass2 && thresh > NEG_INF_ORD) {
                        used_hist_count = true;
                        const uint32_t lo_th = thresh & 0xFFU;
                        uint32_t my_gt = my_pass1_gt;
                        uint32_t my_eq = 0U;
                        const bool helper_valid = count_used_helper && !(kOrderDesc && active_wid == 0U);
                        if (use_u16) {
                            const uint16_t* mh = reinterpret_cast<const uint16_t*>(my_hist_src_l1);
                            my_eq = mh[lo_th];
                            for (uint32_t b = lo_th + 1U; b < kHistBins; ++b) {
                                my_gt += mh[b];
                            }
                            if (helper_valid) {
                                const uint16_t* nh = reinterpret_cast<const uint16_t*>(nc_hist_l1);
                                nc_eq = nh[lo_th];
                                nc_gt = nc_pass1_gt;
                                for (uint32_t b = lo_th + 1U; b < kHistBins; ++b) {
                                    nc_gt += nh[b];
                                }
                            }
                        } else {
                            const uint32_t* mh = reinterpret_cast<const uint32_t*>(my_hist_src_l1);
                            my_eq = mh[lo_th];
                            for (uint32_t b = lo_th + 1U; b < kHistBins; ++b) {
                                my_gt += mh[b];
                            }
                            if (helper_valid) {
                                nc_eq = hnc[lo_th];
                                nc_gt = nc_pass1_gt;
                                for (uint32_t b = lo_th + 1U; b < kHistBins; ++b) {
                                    nc_gt += hnc[b];
                                }
                            }
                        }
                        if (helper_valid) {
                            brisc_gt = my_gt - nc_gt;
                            brisc_eq = my_eq - nc_eq;
                        } else {
                            brisc_gt = my_gt;
                            brisc_eq = my_eq;
                            hist_count_no_split = true;
                        }
                    }
                }
                if (!used_hist_count && local_n > 0U) {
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
                    wait_bcast();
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
                const uint32_t bcast_off_base = bf16_skip_count ? 4U : 0U;
                const uint32_t my_off = bcast_v[bcast_off_base + active_wid * 2U];
                const uint32_t my_ties = bcast_v[bcast_off_base + active_wid * 2U + 1U];
                const uint32_t n_emitted_total = bcast_v[bcast_off_base + active_cores * 2U];
                const uint32_t my_next_off = (active_wid + 1U < active_cores)
                                                 ? bcast_v[bcast_off_base + (active_wid + 1U) * 2U]
                                                 : n_emitted_total;
                const uint32_t my_emit_cnt = my_next_off - my_off;
                uint32_t total_emitted = 0U;

                const bool emit_plain_ids = (!kOrderDesc) || (!kIsFp32 && bf16_all_equal);
                const bool emit_packed_bf16 = kOrderDesc && (!kIsFp32) && (!bf16_all_equal) && (len_r <= 65536U);
                const bool bf16_small_gt_direct = emit_packed_bf16 && bf16_small_gt;
                const uint32_t emit_mode = emit_plain_ids ? 1U : (emit_packed_bf16 ? 2U : 0U);
                if (local_n > 0U && my_emit_cnt > 0U) {
                    if (cached) {
                        const uint32_t lead_skip = cached_lead_skip;
                        const bool split_emit =
                            ((!bf16_skip_count) || bf16_all_equal) && count_used_helper && !hist_count_no_split;
                        const uint32_t m_end = split_emit ? cached_half : local_n;
                        const uint32_t brisc_ties = split_emit ? ((brisc_eq < my_ties) ? brisc_eq : my_ties) : my_ties;
                        const uint32_t nc_ties = my_ties - brisc_ties;
                        const uint32_t nc_out_off = my_off + brisc_gt + brisc_ties;
                        const bool use_helper = split_emit && (nc_gt + nc_ties > 0U);
                        const uint32_t g_base = emit_packed_bf16 ? local_off_start : (start_r + local_off_start);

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
                            sync[8] = emit_mode;
                            signal_helper(sync_step);
                        }

                        uint32_t rem_t = brisc_ties;
                        const uint32_t emitted = emit_slice_dispatch<kIsFp32, kOrderDesc>(
                            scores_l1,
                            lead_skip,
                            0U,
                            m_end,
                            thresh,
                            g_base,
                            my_off,
                            rem_t,
                            out_ids,
                            emit_plain_ids,
                            emit_packed_bf16);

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
                            const uint32_t g_base =
                                emit_packed_bf16 ? (local_off_start + t_off) : (start_r + local_off_start + t_off);
                            emitted += emit_slice_dispatch<kIsFp32, kOrderDesc>(
                                scores_l1,
                                lead_skip,
                                0U,
                                tile_n,
                                thresh,
                                g_base,
                                my_off + emitted,
                                rem_t,
                                out_ids,
                                emit_plain_ids,
                                emit_packed_bf16);
                        }
                        total_emitted = emitted;
                    }
                }

                auto sort_row0_slice = [&](uint32_t n_total_arg,
                                           uint32_t s_shift_arg,
                                           uint32_t k_lo_arg,
                                           uint32_t k_hi_arg,
                                           uint32_t cnt_arg,
                                           uint32_t* local_sorted_dst,
                                           uint32_t scratch_off) __attribute__((always_inline)) {
                    const uint32_t scratch_l1 = base_l1 + scratch_off;
                    if constexpr (!kIsFp32) {
                        if (emit_packed_bf16) {
                            const uint32_t half_n = n_total_arg >> 1U;
                            const uint32_t filt_nc_off = scratch_off + kTopK * sizeof(uint32_t);
                            ++sync_step;
                            sync[0] = kOpSortPacked;
                            sync[1] = half_n;
                            sync[2] = n_total_arg;
                            sync[3] = k_lo_arg;
                            sync[4] = k_hi_arg;
                            sync[5] = filt_nc_off;
                            signal_helper(sync_step);
                            uint32_t* filt_b = reinterpret_cast<uint32_t*>(scratch_l1);
                            const uint32_t nb =
                                filter_and_sort_packed_bf16_range(out_ids, 0U, half_n, k_lo_arg, k_hi_arg, filt_b);
                            wait_helper(sync_step);
                            const uint32_t nnc = sync[10];
                            merge_packed_bf16_to_ids(
                                filt_b,
                                nb,
                                reinterpret_cast<const uint32_t*>(base_l1 + filt_nc_off),
                                nnc,
                                k_lo_arg == k_hi_arg,
                                start_r,
                                local_sorted_dst);
                        } else {
                            sort_slice_desc<false>(
                                reinterpret_cast<const OutPair*>(out_ids_l1),
                                n_total_arg,
                                s_shift_arg,
                                k_lo_arg,
                                k_hi_arg,
                                cnt_arg,
                                local_sorted_dst,
                                scratch_l1);
                        }
                    } else {
                        sort_slice_desc<true>(
                            reinterpret_cast<const OutPair*>(out_ids_l1),
                            n_total_arg,
                            s_shift_arg,
                            k_lo_arg,
                            k_hi_arg,
                            cnt_arg,
                            local_sorted_dst,
                            scratch_l1);
                    }
                };

                if (active_wid != 0U) {
                    if (total_emitted > 0U) {
                        const uint32_t elem_stride =
                            (emit_plain_ids || emit_packed_bf16) ? sizeof(uint32_t) : sizeof(OutPair);
                        const uint32_t byte_off = my_off * elem_stride;
                        const uint32_t byte_len = total_emitted * elem_stride;
                        l1_release_fence();
                        noc_async_write(
                            out_ids_l1 + byte_off, get_noc_addr(coord_x, coord_y, out_ids_l1 + byte_off), byte_len);
                        noc_async_write_barrier();
                    }
                    noc_semaphore_inc(coord_col_sem_noc, 1U);

                    if constexpr (kOrderDesc) {
                        if (local_y == 0U && !bf16_all_equal && !bf16_small_gt_direct) {
                            noc_semaphore_wait(sem_bcast, 1U);
                            noc_semaphore_set(sem_bcast, 0U);
                            l1_acquire_barrier();
                            const uint32_t n_total = bcast_v[0];
                            const uint32_t s_shift = bcast_v[1];
                            const uint32_t p_base = 4U + local_x * 4U;
                            const uint32_t my_out_off = bcast_v[p_base + 0U];
                            const uint32_t my_cnt = bcast_v[p_base + 1U];
                            const uint32_t my_b_lo = bcast_v[p_base + 2U];
                            const uint32_t my_b_hi = bcast_v[p_base + 3U];
                            if (my_cnt > 0U) {
                                const uint32_t dst_byte_off = my_out_off * sizeof(uint32_t);
                                uint32_t* local_sorted = reinterpret_cast<uint32_t*>(scores_l1 + dst_byte_off);
                                sort_row0_slice(
                                    n_total,
                                    s_shift,
                                    my_b_lo,
                                    my_b_hi,
                                    my_cnt,
                                    local_sorted,
                                    SCORES_OFF + kTopK * sizeof(uint32_t));
                                l1_release_fence();
                                noc_async_write(
                                    scores_l1 + dst_byte_off,
                                    get_noc_addr(coord_x, coord_y, scores_l1 + dst_byte_off),
                                    my_cnt * sizeof(uint32_t));
                                noc_async_write_barrier();
                            }
                            // Signal on sem_col_gather (not sem_row_gather) so peers advancing immediately to the
                            // next row's Pass-1 histogram gather (sem_row_gather) cannot satisfy this wait early.
                            noc_semaphore_inc(coord_col_sem_noc, 1U);
                        }
                    }
                } else {
                    if (active_cores > 1U) {
                        col_gather_target += (active_cores - 1U);
                        noc_semaphore_wait_min(sem_col_gather, col_gather_target);
                        l1_acquire_barrier();
                    }
                    if constexpr (kOrderDesc) {
                        if (!kIsFp32 && bf16_all_equal) {
                            wait_bcast();
                            for (uint32_t i = n_emitted_total; i < kTopK; ++i) {
                                out_ids[i] = kSentinel;
                            }
                            l1_release_fence();
                            noc_async_write(out_ids_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
                            noc_async_write_barrier();
                        } else if (!kIsFp32 && bf16_small_gt_direct) {
                            wait_bcast();
                            uint32_t* sorted_ids = reinterpret_cast<uint32_t*>(scores_l1);
                            uint32_t* gt_buf = reinterpret_cast<uint32_t*>(scores_l1 + kTopK * sizeof(uint32_t));
                            const uint32_t gt_nc_off = SCORES_OFF + kTopK * sizeof(uint32_t) + 256U;
                            const uint32_t eq_nc_off = SCORES_OFF + 2U * kTopK * sizeof(uint32_t);
                            const uint32_t half_n = n_emitted_total >> 1U;
                            ++sync_step;
                            sync[0] = kOpSplitSmallGt;
                            sync[1] = half_n;
                            sync[2] = n_emitted_total;
                            sync[3] = thresh;
                            sync[4] = start_r;
                            sync[5] = gt_nc_off;
                            sync[6] = eq_nc_off;
                            signal_helper(sync_step);

                            uint32_t n_gt = 0U;
                            uint32_t eq_pos = bf16_gt_sum + bf16_lo_gt;
                            uint32_t i = 0U;
                            for (; i + 3U < half_n; i += 4U) {
                                const uint32_t p0 = out_ids[i];
                                const uint32_t p1 = out_ids[i + 1U];
                                const uint32_t p2 = out_ids[i + 2U];
                                const uint32_t p3 = out_ids[i + 3U];
                                if ((p0 >> 16U) > thresh) {
                                    gt_buf[n_gt++] = p0;
                                } else {
                                    sorted_ids[eq_pos++] = start_r + ((p0 & 0xFFFFU) ^ 0xFFFFU);
                                }
                                if ((p1 >> 16U) > thresh) {
                                    gt_buf[n_gt++] = p1;
                                } else {
                                    sorted_ids[eq_pos++] = start_r + ((p1 & 0xFFFFU) ^ 0xFFFFU);
                                }
                                if ((p2 >> 16U) > thresh) {
                                    gt_buf[n_gt++] = p2;
                                } else {
                                    sorted_ids[eq_pos++] = start_r + ((p2 & 0xFFFFU) ^ 0xFFFFU);
                                }
                                if ((p3 >> 16U) > thresh) {
                                    gt_buf[n_gt++] = p3;
                                } else {
                                    sorted_ids[eq_pos++] = start_r + ((p3 & 0xFFFFU) ^ 0xFFFFU);
                                }
                            }
                            for (; i < half_n; ++i) {
                                const uint32_t p = out_ids[i];
                                if ((p >> 16U) > thresh) {
                                    gt_buf[n_gt++] = p;
                                } else {
                                    sorted_ids[eq_pos++] = start_r + ((p & 0xFFFFU) ^ 0xFFFFU);
                                }
                            }
                            wait_helper(sync_step);
                            const uint32_t n_gt_nc = sync[9];
                            const uint32_t n_eq_nc = sync[10];
                            const uint32_t* gt_nc = reinterpret_cast<const uint32_t*>(base_l1 + gt_nc_off);
                            for (uint32_t j = 0U; j < n_gt_nc; ++j) {
                                gt_buf[n_gt++] = gt_nc[j];
                            }
                            const uint32_t* eq_nc = reinterpret_cast<const uint32_t*>(base_l1 + eq_nc_off);
                            for (uint32_t j = 0U; j < n_eq_nc; ++j) {
                                sorted_ids[eq_pos++] = eq_nc[j];
                            }
                            sort_u32_desc(gt_buf, n_gt);
                            for (uint32_t j = 0U; j < n_gt; ++j) {
                                sorted_ids[j] = start_r + ((gt_buf[j] & 0xFFFFU) ^ 0xFFFFU);
                            }
                            for (uint32_t j = n_emitted_total; j < kTopK; ++j) {
                                sorted_ids[j] = kSentinel;
                            }
                            l1_release_fence();
                            noc_async_write(scores_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
                            noc_async_write_barrier();
                        } else {
                            wait_bcast();
                            uint32_t* sorted_ids = reinterpret_cast<uint32_t*>(scores_l1);
                            bcast_v[0] = n_emitted_total;
                            bcast_v[1] = split_shift;
                            bcast_v[2] = 0U;
                            bcast_v[3] = 0U;
                            uint32_t cur_off = 0U;
                            if constexpr (!kIsFp32) {
                                const uint16_t* lo_hist = reinterpret_cast<const uint16_t*>(nc_hist_l1);
                                const uint32_t min_hi = bf16_pass2_lo_hist ? (bf16_hi_thresh + 1U) : split_b_thresh;
                                constexpr uint32_t kInvQ16[9] = {
                                    0U, 65536U, 32768U, 21846U, 16384U, 13108U, 10923U, 9363U, 8192U};
                                uint32_t c = 0U;
                                uint32_t cnt = 0U;
                                uint32_t slice_k_hi = 0U;
                                uint32_t slice_k_lo = 1U;
                                uint32_t target = ((n_emitted_total + active_w - 1U) * kInvQ16[active_w]) >> 16U;

                                auto push_bin = [&](uint32_t bk_lo, uint32_t bk_hi, uint32_t h) {
                                    if (cnt > 0U && (c + 1U) < active_w &&
                                        (cnt >= target || (cnt + h > target && (cnt + h - target) > (target - cnt)))) {
                                        bcast_v[4U + c * 4U + 0U] = cur_off;
                                        bcast_v[4U + c * 4U + 1U] = cnt;
                                        bcast_v[4U + c * 4U + 2U] = slice_k_lo;
                                        bcast_v[4U + c * 4U + 3U] = slice_k_hi;
                                        cur_off += cnt;
                                        ++c;
                                        cnt = 0U;
                                        const uint32_t rem_cores = active_w - c;
                                        target =
                                            (((n_emitted_total - cur_off) + rem_cores - 1U) * kInvQ16[rem_cores]) >>
                                            16U;
                                    }
                                    if (cnt == 0U) {
                                        slice_k_hi = bk_hi;
                                    }
                                    slice_k_lo = bk_lo;
                                    cnt += h;
                                };

                                for (int hi = static_cast<int>(split_b_max); hi >= static_cast<int>(min_hi); --hi) {
                                    const uint32_t h = split_hist[hi];
                                    if (h != 0U) {
                                        const uint32_t hi_u = static_cast<uint32_t>(hi);
                                        push_bin(hi_u << 8U, (hi_u << 8U) | 0xFFU, h);
                                    }
                                }
                                if (bf16_pass2_lo_hist) {
                                    const uint32_t hi_prefix = bf16_hi_thresh << 8U;
                                    for (int lo = static_cast<int>(bf16_lo_max); lo >= static_cast<int>(bf16_lo_thresh);
                                         --lo) {
                                        const uint32_t h = lo_hist[lo];
                                        if (h != 0U) {
                                            const uint32_t k = hi_prefix | static_cast<uint32_t>(lo);
                                            push_bin(k, k, h);
                                        }
                                    }
                                }
                                if (cnt > 0U && c < active_w) {
                                    bcast_v[4U + c * 4U + 0U] = cur_off;
                                    bcast_v[4U + c * 4U + 1U] = cnt;
                                    bcast_v[4U + c * 4U + 2U] = slice_k_lo;
                                    bcast_v[4U + c * 4U + 3U] = slice_k_hi;
                                    cur_off += cnt;
                                    ++c;
                                }
                                for (; c < active_w; ++c) {
                                    bcast_v[4U + c * 4U + 0U] = cur_off;
                                    bcast_v[4U + c * 4U + 1U] = 0U;
                                    bcast_v[4U + c * 4U + 2U] = 1U;
                                    bcast_v[4U + c * 4U + 3U] = 0U;
                                }
                            } else {
                                int cur_b = static_cast<int>(split_b_max);
                                const int min_b = static_cast<int>(split_b_thresh);
                                for (uint32_t c = 0U; c < active_w; ++c) {
                                    while (cur_b >= min_b && split_hist[cur_b] == 0U) {
                                        --cur_b;
                                    }
                                    if (cur_b < min_b) {
                                        bcast_v[4U + c * 4U + 0U] = cur_off;
                                        bcast_v[4U + c * 4U + 1U] = 0U;
                                        bcast_v[4U + c * 4U + 2U] = 1U;
                                        bcast_v[4U + c * 4U + 3U] = 0U;
                                        continue;
                                    }
                                    const uint32_t b_hi = static_cast<uint32_t>(cur_b);
                                    uint32_t b_lo = b_hi;
                                    uint32_t cnt = 0U;
                                    if (c + 1U == active_w) {
                                        for (; cur_b >= min_b; --cur_b) {
                                            const uint32_t h = split_hist[cur_b];
                                            if (h > 0U) {
                                                cnt += h;
                                                b_lo = static_cast<uint32_t>(cur_b);
                                            }
                                        }
                                    } else {
                                        const uint32_t rem_elems = n_emitted_total - cur_off;
                                        const uint32_t rem_cores = active_w - c;
                                        const uint32_t target = (rem_elems + rem_cores - 1U) / rem_cores;
                                        while (cur_b >= min_b) {
                                            const uint32_t h = split_hist[cur_b];
                                            if (h == 0U) {
                                                --cur_b;
                                                continue;
                                            }
                                            if (cnt > 0U && (cnt >= target || (cnt + h > target &&
                                                                               (cnt + h - target) > (target - cnt)))) {
                                                break;
                                            }
                                            cnt += h;
                                            b_lo = static_cast<uint32_t>(cur_b);
                                            --cur_b;
                                        }
                                    }
                                    bcast_v[4U + c * 4U + 0U] = cur_off;
                                    bcast_v[4U + c * 4U + 1U] = cnt;
                                    bcast_v[4U + c * 4U + 2U] = b_lo;
                                    bcast_v[4U + c * 4U + 3U] = b_hi;
                                    cur_off += cnt;
                                }
                            }

                            if (active_w > 1U) {
                                const uint64_t r0_mc_pairs = get_noc_multicast_addr(
                                    phys_x[0], phys_y[y0], phys_x[active_w - 1U], phys_y[y0], out_ids_l1);
                                const uint64_t r0_mc_bcast = get_noc_multicast_addr(
                                    phys_x[0], phys_y[y0], phys_x[active_w - 1U], phys_y[y0], bcast_l1);
                                const uint64_t r0_mc_sem = get_noc_multicast_addr(
                                    phys_x[0], phys_y[y0], phys_x[active_w - 1U], phys_y[y0], sem_bcast_l1);
                                const uint32_t elem_bytes = emit_packed_bf16 ? sizeof(uint32_t) : sizeof(OutPair);
                                const uint32_t pairs_bytes = ((n_emitted_total * elem_bytes) + 15U) & ~15U;
                                const uint32_t part_bytes = (((4U + active_w * 4U) * sizeof(uint32_t)) + 15U) & ~15U;
                                *sem_val = 1U;
                                l1_release_fence();
                                if (pairs_bytes > 0U) {
                                    noc_async_write_multicast(
                                        out_ids_l1, r0_mc_pairs, pairs_bytes, active_w - 1U, /*linked=*/true);
                                }
                                noc_async_write_multicast(
                                    bcast_l1, r0_mc_bcast, part_bytes, active_w - 1U, /*linked=*/true);
                                noc_semaphore_set_multicast(sem_val_l1, r0_mc_sem, active_w - 1U, /*linked=*/false);
                            }

                            const uint32_t c0_cnt = bcast_v[5];
                            const uint32_t c0_k_lo = bcast_v[6];
                            const uint32_t c0_k_hi = bcast_v[7];
                            uint32_t* local_sorted = reinterpret_cast<uint32_t*>(scores_l1 + kTopK * sizeof(uint32_t));
                            if (c0_cnt > 0U) {
                                sort_row0_slice(
                                    n_emitted_total,
                                    split_shift,
                                    c0_k_lo,
                                    c0_k_hi,
                                    c0_cnt,
                                    local_sorted,
                                    SCORES_OFF + 2U * kTopK * sizeof(uint32_t));
                                l1_release_fence();
                            }
                            if (active_w > 1U) {
                                noc_async_write_barrier();
                                col_gather_target += (active_w - 1U);
                                noc_semaphore_wait_min(sem_col_gather, col_gather_target);
                                l1_acquire_barrier();
                            }
                            for (uint32_t i = 0U; i < c0_cnt; ++i) {
                                sorted_ids[i] = local_sorted[i];
                            }
                            for (uint32_t i = n_emitted_total; i < kTopK; ++i) {
                                sorted_ids[i] = kSentinel;
                            }
                            l1_release_fence();
                            noc_async_write(scores_l1, picks_acc.get_noc_addr(r), kTopK * sizeof(uint32_t));
                            noc_async_write_barrier();
                        }
                    } else {
                        wait_bcast();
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
