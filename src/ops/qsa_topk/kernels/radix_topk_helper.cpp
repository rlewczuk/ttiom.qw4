// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Lottolabs Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model
// (commit c493aefb6a9ebdacf03690d87be5b30199663787):
//   - code/models/demos/blackhole/qwen4/qsa_radix_topk512_32c_2r_ncrisc.cpp
// Changes for ttiom: supports both BFLOAT16 and FLOAT32 sortable key conversion over all 256 bins with -inf/NaN
// exclusion, 16-bit SWAR and 32-bit histograms, inverted unrolled split-half Level 1/2 histogram reduction, streaming
// tiles for local_n > 16,384, Blackhole L1 D-cache invalidation + release/acquire barriers, and clean shutdown
// handshake for trace replay.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kMaxL1Keys = 16384U;
constexpr uint32_t kHistBins = 256U;
constexpr uint32_t kHistBytes = kHistBins * sizeof(uint32_t);
constexpr uint32_t kHistU16Bytes = kHistBins * sizeof(uint16_t);
constexpr uint32_t kHistU16Words = kHistBins / 2U;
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

// Strict-aliasing-safe 32-bit word view for buffers also accessed as uint16_t (BF16 pairs, u16 SWAR histograms).
using u32_alias = uint32_t __attribute__((__may_alias__));

struct OutPair {
    uint32_t id;
    uint32_t key;
};
static_assert(sizeof(OutPair) == 8U);

FORCE_INLINE void l1_release_fence() { asm volatile("fence" ::: "memory"); }

FORCE_INLINE void compiler_barrier() { asm volatile("" ::: "memory"); }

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

template <bool IsFp32>
FORCE_INLINE void convert_slice(uint32_t scores_l1, uint32_t lead_skip, uint32_t begin, uint32_t end) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    key_t* keys = reinterpret_cast<key_t*>(scores_l1) + lead_skip;
    for (uint32_t i = begin; i < end; ++i) {
        keys[i] = Traits::to_ordered(keys[i]);
    }
}

FORCE_INLINE void reduce_hist_u32_range(
    uint32_t* h0, uint32_t peer_base, uint32_t num_peers, uint32_t begin, uint32_t end) {
    if (num_peers == 8U) {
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
    if (num_peers == 8U) {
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
    if (num_peers == 8U) {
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
    if (m <= 32U) {
        for (uint32_t j = 1U; j < m; ++j) {
            const uint32_t cur = filt[j];
            uint32_t k = j;
            while (k > 0U && filt[k - 1U] < cur) {
                filt[k] = filt[k - 1U];
                --k;
            }
            filt[k] = cur;
        }
    } else {
        constexpr uint32_t kGaps[4] = {23U, 8U, 3U, 1U};
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t gap = kGaps[g];
            if (gap >= m) {
                continue;
            }
            for (uint32_t j = gap; j < m; ++j) {
                const uint32_t cur = filt[j];
                uint32_t k = j;
                while (k >= gap && filt[k - gap] < cur) {
                    filt[k] = filt[k - gap];
                    k -= gap;
                }
                filt[k] = cur;
            }
        }
    }
    return m;
}

}  // namespace

void kernel_main() {
    DeviceZoneScopedN("qsa_topk_helper");

    constexpr uint32_t CB_SCRATCH = get_compile_time_arg_val(0);
    constexpr uint32_t IS_FP32 = get_compile_time_arg_val(1);
    constexpr uint32_t ORDER_DESC = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_M2H = get_compile_time_arg_val(3);
    constexpr uint32_t SEM_H2M = get_compile_time_arg_val(4);
    constexpr uint32_t SCORES_OFF = get_compile_time_arg_val(5);
    constexpr uint32_t ACTIVE_OFF = get_compile_time_arg_val(6);
    constexpr uint32_t HIST_ROW_OFF = get_compile_time_arg_val(7);
    constexpr uint32_t NC_HIST_OFF = get_compile_time_arg_val(8);
    constexpr uint32_t OUT_IDS_OFF = get_compile_time_arg_val(9);
    constexpr uint32_t SYNC_OFF = get_compile_time_arg_val(10);

    constexpr bool kIsFp32 = (IS_FP32 != 0U);
    constexpr bool kOrderDesc = (ORDER_DESC != 0U);

    const uint32_t base_l1 = (get_write_ptr(CB_SCRATCH) + 63U) & ~63U;
    const uint32_t scores_l1 = base_l1 + SCORES_OFF;
    const uint32_t nc_active_l1 = base_l1 + ACTIVE_OFF + (kMaxL1Keys / 2U) * sizeof(uint32_t);
    const uint32_t hist_row_l1 = base_l1 + HIST_ROW_OFF;
    const uint32_t nc_hist_l1 = base_l1 + NC_HIST_OFF;
    const uint32_t out_ids_l1 = base_l1 + OUT_IDS_OFF;
    const uint32_t sync_l1 = base_l1 + SYNC_OFF;

    volatile tt_l1_ptr uint32_t* sem_m2h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_M2H));
    volatile tt_l1_ptr uint32_t* sem_h2m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H2M));
    volatile tt_l1_ptr uint32_t* sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_l1);

    uint32_t* h0 = reinterpret_cast<uint32_t*>(hist_row_l1);
    uint32_t* hnc = reinterpret_cast<uint32_t*>(nc_hist_l1);
    uint16_t* hnc_u16 = reinterpret_cast<uint16_t*>(nc_hist_l1);
    u32_alias* hnc_u16_words = reinterpret_cast<u32_alias*>(nc_hist_l1);
    uint32_t* nc_active = reinterpret_cast<uint32_t*>(nc_active_l1);
    uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_ids_l1);

    auto signal_master = [&](uint32_t val) {
        l1_release_fence();
        *sem_h2m = val;
    };

    uint32_t last_step = 0U;
    uint32_t active_n = 0U;

    while (true) {
        uint32_t step = 0U;
        do {
            invalidate_l1_cache();
            step = *sem_m2h;
        } while (step == last_step);
        compiler_barrier();
        if (step == kCmdShutdown) {
            signal_master(kCmdShutdown);
            break;
        }
        last_step = step;

        const uint32_t op = sync[0];
        if (op == kOpConvertPass1) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            const uint32_t zero_hist = sync[4];
            const uint32_t use_u16 = sync[5];
            if (use_u16 != 0U) {
                if (zero_hist != 0U) {
                    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                        hnc_u16_words[i] = 0U;
                    }
                }
                hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, half, tile_n, hnc_u16);
            } else {
                if (zero_hist != 0U) {
                    for (uint32_t b = 0U; b < kHistBins; ++b) {
                        hnc[b] = 0U;
                    }
                }
                hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, half, tile_n, hnc);
            }
        } else if (op == kOpRefineHist) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            const uint32_t shift = sync[4];
            const uint32_t prefix = sync[5];
            const uint32_t mode = sync[6];
            const uint32_t zero_hist = sync[7];
            const uint32_t use_u16 = sync[8];
            if (use_u16 != 0U) {
                if (zero_hist != 0U) {
                    for (uint32_t i = 0U; i < kHistU16Words; ++i) {
                        hnc_u16_words[i] = 0U;
                    }
                }
                if constexpr (!kIsFp32) {
                    hist_refine_slice<false, false>(scores_l1, lead_skip, half, tile_n, 0U, prefix, hnc_u16);
                } else {
                    if (mode == 0U) {
                        active_n = fp32_refine_active_from_scores(
                            scores_l1, lead_skip, half, tile_n, prefix, nc_active, hnc_u16);
                    } else {
                        active_n = fp32_refine_active_compact(nc_active, active_n, shift, prefix, hnc_u16);
                    }
                }
            } else {
                if (zero_hist != 0U) {
                    for (uint32_t b = 0U; b < kHistBins; ++b) {
                        hnc[b] = 0U;
                    }
                }
                if constexpr (!kIsFp32) {
                    if (mode == 2U) {
                        hist_refine_slice<false, true>(scores_l1, lead_skip, half, tile_n, 0U, prefix, hnc);
                    } else {
                        hist_refine_slice<false, false>(scores_l1, lead_skip, half, tile_n, 0U, prefix, hnc);
                    }
                } else {
                    if (mode == 0U) {
                        active_n =
                            fp32_refine_active_from_scores(scores_l1, lead_skip, half, tile_n, prefix, nc_active, hnc);
                    } else if (mode == 1U) {
                        active_n = fp32_refine_active_compact(nc_active, active_n, shift, prefix, hnc);
                    } else {
                        hist_refine_slice<true, true>(scores_l1, lead_skip, half, tile_n, shift, prefix, hnc);
                    }
                }
            }
        } else if (op == kOpReduceHistHi) {
            const uint32_t peer_base = base_l1 + sync[1];
            const uint32_t num_peers = sync[2];
            const uint32_t reduce_mode = sync[3];
            if (reduce_mode == kReduceU16Swar) {
                reduce_hist_u16_swar_range(reinterpret_cast<u32_alias*>(peer_base), num_peers, 64U, kHistU16Words);
            } else if (reduce_mode == kReduceU16ToU32) {
                reduce_hist_u16_to_u32_range(
                    reinterpret_cast<uint32_t*>(peer_base),
                    reinterpret_cast<const uint16_t*>(hist_row_l1),
                    peer_base,
                    num_peers,
                    128U,
                    kHistBins);
            } else {
                reduce_hist_u32_range(h0, peer_base, num_peers, 128U, kHistBins);
            }
        } else if (op == kOpCount) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            const uint32_t thresh = sync[4];
            const uint32_t need_convert = sync[5];
            uint32_t my_gt = 0U;
            uint32_t my_eq = 0U;
            if (need_convert != 0U) {
                count_slice<kIsFp32, true>(scores_l1, lead_skip, half, tile_n, thresh, my_gt, my_eq);
            } else {
                count_slice<kIsFp32, false>(scores_l1, lead_skip, half, tile_n, thresh, my_gt, my_eq);
            }
            sync[8] = my_gt;
            sync[9] = my_eq;
        } else if (op == kOpEmit) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            const uint32_t thresh = sync[4];
            const uint32_t g_base = sync[5];
            const uint32_t nc_out_off = sync[6];
            uint32_t rem_t = sync[7];
            const uint32_t emit_mode = sync[8];
            if constexpr (kOrderDesc && !kIsFp32) {
                if (emit_mode == 1U) {
                    sync[10] = emit_slice<false, false>(
                        scores_l1, lead_skip, half, tile_n, thresh, g_base, nc_out_off, rem_t, out_ids);
                } else if (emit_mode == 2U) {
                    sync[10] = emit_slice_packed_bf16(
                        scores_l1, lead_skip, half, tile_n, thresh, g_base, nc_out_off, rem_t, out_ids);
                } else {
                    sync[10] = emit_slice<false, true>(
                        scores_l1, lead_skip, half, tile_n, thresh, g_base, nc_out_off, rem_t, out_ids);
                }
            } else {
                sync[10] = emit_slice<kIsFp32, kOrderDesc>(
                    scores_l1, lead_skip, half, tile_n, thresh, g_base, nc_out_off, rem_t, out_ids);
            }
        } else if (op == kOpConvertOnly) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            convert_slice<kIsFp32>(scores_l1, lead_skip, half, tile_n);
        } else if (op == kOpSortPacked) {
            const uint32_t begin = sync[1];
            const uint32_t end = sync[2];
            const uint32_t k_lo = sync[3];
            const uint32_t k_hi = sync[4];
            uint32_t* filt = reinterpret_cast<uint32_t*>(base_l1 + sync[5]);
            sync[10] = filter_and_sort_packed_bf16_range(out_ids, begin, end, k_lo, k_hi, filt);
        } else if (op == kOpSplitSmallGt) {
            const uint32_t begin = sync[1];
            const uint32_t end = sync[2];
            const uint32_t thresh = sync[3];
            const uint32_t start_r = sync[4];
            uint32_t* gt_dst = reinterpret_cast<uint32_t*>(base_l1 + sync[5]);
            uint32_t* eq_dst = reinterpret_cast<uint32_t*>(base_l1 + sync[6]);
            uint32_t n_gt = 0U;
            uint32_t n_eq = 0U;
            uint32_t i = begin;
            for (; i + 3U < end; i += 4U) {
                const uint32_t p0 = out_ids[i];
                const uint32_t p1 = out_ids[i + 1U];
                const uint32_t p2 = out_ids[i + 2U];
                const uint32_t p3 = out_ids[i + 3U];
                if ((p0 >> 16U) > thresh) {
                    gt_dst[n_gt++] = p0;
                } else {
                    eq_dst[n_eq++] = start_r + ((p0 & 0xFFFFU) ^ 0xFFFFU);
                }
                if ((p1 >> 16U) > thresh) {
                    gt_dst[n_gt++] = p1;
                } else {
                    eq_dst[n_eq++] = start_r + ((p1 & 0xFFFFU) ^ 0xFFFFU);
                }
                if ((p2 >> 16U) > thresh) {
                    gt_dst[n_gt++] = p2;
                } else {
                    eq_dst[n_eq++] = start_r + ((p2 & 0xFFFFU) ^ 0xFFFFU);
                }
                if ((p3 >> 16U) > thresh) {
                    gt_dst[n_gt++] = p3;
                } else {
                    eq_dst[n_eq++] = start_r + ((p3 & 0xFFFFU) ^ 0xFFFFU);
                }
            }
            for (; i < end; ++i) {
                const uint32_t p = out_ids[i];
                if ((p >> 16U) > thresh) {
                    gt_dst[n_gt++] = p;
                } else {
                    eq_dst[n_eq++] = start_r + ((p & 0xFFFFU) ^ 0xFFFFU);
                }
            }
            sync[9] = n_gt;
            sync[10] = n_eq;
        }

        signal_master(step);
    }
}
