// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Lottolabs Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model
// (commit c493aefb6a9ebdacf03690d87be5b30199663787):
//   - code/models/demos/blackhole/qwen4/qsa_radix_topk512_32c_2r_ncrisc.cpp
// Changes for ttiom: supports both BFLOAT16 and FLOAT32 sortable key conversion over all 256 bins with -inf/NaN
// exclusion, 32-bit histograms, split-half Level 1/2 histogram reduction, streaming tiles for local_n > 16,384,
// Blackhole L1 D-cache invalidation + release/acquire barriers, and clean shutdown handshake for trace replay.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kMaxL1Keys = 16384U;
constexpr uint32_t kHistBins = 256U;
constexpr uint32_t kHistBytes = kHistBins * sizeof(uint32_t);
constexpr uint32_t kCmdShutdown = 0xFFFFFFFFU;
constexpr uint32_t kOpConvertPass1 = 1U;
constexpr uint32_t kOpRefineHist = 2U;
constexpr uint32_t kOpReduceHistHi = 3U;
constexpr uint32_t kOpCount = 4U;
constexpr uint32_t kOpEmit = 5U;
constexpr uint32_t kOpConvertOnly = 6U;

FORCE_INLINE void l1_release_fence() { asm volatile("fence" ::: "memory"); }

FORCE_INLINE void l1_acquire_barrier() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

FORCE_INLINE uint16_t bf16_to_ordered(uint16_t bits) {
    if ((bits & 0x7FFFU) > 0x7F80U) {
        return 0U;
    }
    if (bits == 0x8000U) {
        bits = 0U;
    }
    const uint16_t mask = (bits & 0x8000U) != 0U ? static_cast<uint16_t>(0xFFFFU) : static_cast<uint16_t>(0x8000U);
    return static_cast<uint16_t>(bits ^ mask);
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

template <bool IsFp32, bool StoreInPlace>
FORCE_INLINE void hist_pass1_slice(
    uint32_t scores_l1, uint32_t lead_skip, uint32_t begin, uint32_t end, uint32_t* hist) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    key_t* keys = reinterpret_cast<key_t*>(scores_l1) + lead_skip;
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

template <bool IsFp32, bool Convert>
FORCE_INLINE void hist_refine_slice(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t shift,
    uint32_t prefix,
    uint32_t* hist) {
    using Traits = KeyTraits<IsFp32>;
    using key_t = typename Traits::key_t;
    const key_t* keys = reinterpret_cast<const key_t*>(scores_l1) + lead_skip;
    if constexpr (!IsFp32) {
        const uint16_t pref16 = static_cast<uint16_t>(prefix);
        for (uint32_t i = begin; i < end; ++i) {
            const uint16_t k = Convert ? Traits::to_ordered(keys[i]) : keys[i];
            if (k > Traits::kNegInfOrdered && (k & 0xFF00U) == pref16) {
                ++hist[k & 0xFFU];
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

FORCE_INLINE uint32_t fp32_refine_active_from_scores(
    uint32_t scores_l1,
    uint32_t lead_skip,
    uint32_t begin,
    uint32_t end,
    uint32_t prefix,
    uint32_t* active,
    uint32_t* hist) {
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

FORCE_INLINE uint32_t
fp32_refine_active_compact(uint32_t* active, uint32_t active_n, uint32_t shift, uint32_t prefix, uint32_t* hist) {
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
    constexpr uint32_t OUT_KEYS_OFF = get_compile_time_arg_val(10);
    constexpr uint32_t SYNC_OFF = get_compile_time_arg_val(11);

    constexpr bool kIsFp32 = (IS_FP32 != 0U);
    constexpr bool kOrderDesc = (ORDER_DESC != 0U);

    const uint32_t base_l1 = (get_write_ptr(CB_SCRATCH) + 63U) & ~63U;
    const uint32_t scores_l1 = base_l1 + SCORES_OFF;
    const uint32_t nc_active_l1 = base_l1 + ACTIVE_OFF + (kMaxL1Keys / 2U) * sizeof(uint32_t);
    const uint32_t hist_row_l1 = base_l1 + HIST_ROW_OFF;
    const uint32_t nc_hist_l1 = base_l1 + NC_HIST_OFF;
    const uint32_t out_ids_l1 = base_l1 + OUT_IDS_OFF;
    const uint32_t out_keys_l1 = base_l1 + OUT_KEYS_OFF;
    const uint32_t sync_l1 = base_l1 + SYNC_OFF;

    volatile tt_l1_ptr uint32_t* sem_m2h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_M2H));
    volatile tt_l1_ptr uint32_t* sem_h2m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_H2M));
    volatile tt_l1_ptr uint32_t* sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_l1);

    uint32_t* h0 = reinterpret_cast<uint32_t*>(hist_row_l1);
    uint32_t* hnc = reinterpret_cast<uint32_t*>(nc_hist_l1);
    uint32_t* nc_active = reinterpret_cast<uint32_t*>(nc_active_l1);
    uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_ids_l1);
    uint32_t* out_keys = reinterpret_cast<uint32_t*>(out_keys_l1);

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
        l1_acquire_barrier();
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
            if (zero_hist != 0U) {
                for (uint32_t b = 0U; b < kHistBins; ++b) {
                    hnc[b] = 0U;
                }
            }
            hist_pass1_slice<kIsFp32, true>(scores_l1, lead_skip, half, tile_n, hnc);
        } else if (op == kOpRefineHist) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            const uint32_t shift = sync[4];
            const uint32_t prefix = sync[5];
            const uint32_t mode = sync[6];
            const uint32_t zero_hist = sync[7];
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
        } else if (op == kOpReduceHistHi) {
            const uint32_t peer_base = base_l1 + sync[1];
            const uint32_t num_peers = sync[2];
            for (uint32_t s = 1U; s < num_peers; ++s) {
                const uint32_t* hs = reinterpret_cast<const uint32_t*>(peer_base + s * kHistBytes);
                for (uint32_t b = 128U; b < kHistBins; ++b) {
                    h0[b] += hs[b];
                }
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
            sync[10] = emit_slice<kIsFp32, kOrderDesc>(
                scores_l1, lead_skip, half, tile_n, thresh, g_base, nc_out_off, rem_t, out_ids, out_keys);
        } else if (op == kOpConvertOnly) {
            const uint32_t lead_skip = sync[1];
            const uint32_t half = sync[2];
            const uint32_t tile_n = sync[3];
            convert_slice<kIsFp32>(scores_l1, lead_skip, half, tile_n);
        }

        signal_master(step);
    }
}
