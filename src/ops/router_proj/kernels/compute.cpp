// SPDX-License-Identifier: Apache-2.0
//
// TRISC compute kernel for router_proj (FP32 DST + UnpackToDestFp32 throughout; never BF16 logits or Q30):
//   Phase 1 (all workers): split-K matmul over KT_PER_WORKER K-tiles across NS subblocks of SBW N-tiles,
//                          accumulating in FP32 DST and packing FP32 partials to CB_PART.
//   Phase 2 (reducers 0..8): deterministic ascending cid = 0..TOTAL_CORES-1 FP32 split-K reduction.
//                            - Reducer 8 zeroes unused rows (r >= m_live) to exact +0.0f and packs shared_gate_out.
//                            - Reducers 0..7 compute local FP32 row_max (into DST 1), zero unused rows of logits
//                              (DST 0), pack CB_LOGITS (+ optional CB_LOGITS_OUT) and CB_LOCAL_MAX.
//   Phase 2b (reducer 0): global_max across reducers 0..7 -> CB_BCAST + CB_GMAX.
//   Phase 3 (reducers 0..7): FP32 SFPU col-bcast subtract global_max, exact FP32 exp_tile<false>, local FP32
//                            row_sum (into DST 1) -> CB_EXP + CB_LOCAL_SUM.
//   Phase 3b (reducer 0): ascending FP32 sum across reducers 0..7 + 3-step NR FP32 reciprocal -> CB_BCAST + CB_INV_SUM.
//   Phase 4 (reducers 0..7): FP32 SFPU col-bcast multiply by inv_sum + exact +0.0f zeroing of rows r >= m_live
//                            -> CB_OUT (probs_out).
//
// Adapted from:
// - src.ref/tensix-kernels @ bee5b52e26cae4ab53eaf687013517088f8be0f5 (moe/kernels/moe_router_fused_compute.cpp,
//   Apache-2.0, Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.)
// - src.ref/tenstorrent/qwen4-35b-p150x1-4 @ cf231d1652151cb8c67df40687ffa24e0b219320 (port/kernels_rt9/,
//   Apache-2.0, SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.)
// Changes: replaces BF16/Q30 path with pure FP32 distributed SFPU softmax (exact exp_tile<false>, SFPU col-bcast
// sub/mul, 3-step NR reciprocal), supports dynamic M_live in [1, 32] with live-4 fast path and exact +0.0f unused rows.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <BinaryOp BINOP>
inline void router_bcast_col_band0(std::uint32_t data, std::uint32_t col, std::uint32_t out) {
    _process_col_bcast_row_band_<BINOP>(
        (col * DEST_TILE_SIZE_RAW) + FACE0_BASE,
        FACE0_BASE,
        FACE1_BASE,
        data * DEST_TILE_SIZE_RAW,
        out * DEST_TILE_SIZE_RAW);
}

template <BinaryOp BINOP>
inline void router_bcast_col_half_tile(std::uint32_t data, std::uint32_t col, std::uint32_t out) {
    const std::uint32_t data_base = data * DEST_TILE_SIZE_RAW;
    const std::uint32_t bcast_base = col * DEST_TILE_SIZE_RAW;
    const std::uint32_t out_base = out * DEST_TILE_SIZE_RAW;
    for (std::uint32_t band = 0; band < NUM_ROW_BANDS_PER_FACE_HALF; ++band) {
        const std::uint32_t band_off = band * ROW_BAND_STRIDE;
        _process_col_bcast_row_band_<BINOP>(
            bcast_base + FACE0_BASE + band_off, FACE0_BASE + band_off, FACE1_BASE + band_off, data_base, out_base);
    }
}
}  // namespace ckernel::sfpu

namespace ttiom_router_proj {

using sfpi::dst_reg;
using sfpi::vFloat;

sfpi_inline vFloat v_max(vFloat a, vFloat b) {
    auto [mn, mx] = sfpi::min_max(a, b);
    (void)mn;
    return mx;
}

// Adds DST tiles 1..BATCH into DST tile 0 in strict ascending order for rows 0..3 of all 32 columns.
template <int BATCH>
inline void add_live4_batch() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = dst_reg[r];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + r]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + r]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + r]);
        }
        dst_reg[r] = acc;
    }
}

// Adds DST tiles 1..BATCH into DST tile 0 in strict ascending order for rows 0..15 (Faces 0 and 1).
template <int BATCH>
inline void add_half_live_batch() {
    for (int r = 0; r < 16; ++r) {
        vFloat acc = dst_reg[r];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + r]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + r]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + r]);
        }
        dst_reg[r] = acc;
    }
}

// Row max of DST 0 -> col 0 of DST 1 (rows 0..3 only), leaving DST 0 unmodified.
inline void row_max_live4_to_dst1() {
    vFloat m = v_max(v_max(vFloat(dst_reg[0]), vFloat(dst_reg[1])), v_max(vFloat(dst_reg[8]), vFloat(dst_reg[9])));
    vFloat t = sfpi::subvec_shflror1(m);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    m = v_max(m, t);
    t = sfpi::subvec_shflror1(m);
    t = sfpi::subvec_shflror1(t);
    m = v_max(m, t);
    dst_reg[32] = v_max(m, sfpi::subvec_shflror1(m));
}

// Row max of DST 0 -> col 0 of DST 1 (rows 0..15, Faces 0 and 1), leaving DST 0 unmodified.
inline void row_max_half_live_to_dst1() {
#pragma GCC unroll 4
    for (int g = 0; g < 8; g += 2) {
        const int left = g;
        const int right = 8 + g;
        vFloat m = v_max(
            v_max(vFloat(dst_reg[left]), vFloat(dst_reg[left + 1])),
            v_max(vFloat(dst_reg[right]), vFloat(dst_reg[right + 1])));
        vFloat t = sfpi::subvec_shflror1(m);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        m = v_max(m, t);
        t = sfpi::subvec_shflror1(m);
        t = sfpi::subvec_shflror1(t);
        m = v_max(m, t);
        dst_reg[32 + left] = v_max(m, sfpi::subvec_shflror1(m));
    }
}

// Row max of DST 0 -> col 0 of DST 1 (all 32 rows), leaving DST 0 unmodified.
inline void row_max_all_to_dst1() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat m = v_max(
                v_max(vFloat(dst_reg[left]), vFloat(dst_reg[left + 1])),
                v_max(vFloat(dst_reg[right]), vFloat(dst_reg[right + 1])));
            vFloat t = sfpi::subvec_shflror1(m);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            m = v_max(m, t);
            t = sfpi::subvec_shflror1(m);
            t = sfpi::subvec_shflror1(t);
            m = v_max(m, t);
            dst_reg[32 + left] = v_max(m, sfpi::subvec_shflror1(m));
        }
    }
}

// Row sum of DST 0 -> col 0 of DST 1 (rows 0..3 only), leaving DST 0 unmodified.
inline void row_sum_live4_to_dst1() {
    vFloat s = (vFloat(dst_reg[0]) + vFloat(dst_reg[1])) + (vFloat(dst_reg[8]) + vFloat(dst_reg[9]));
    vFloat t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    dst_reg[32] = s + sfpi::subvec_shflror1(s);
}

// Row sum of DST 0 -> col 0 of DST 1 (rows 0..15, Faces 0 and 1), leaving DST 0 unmodified.
inline void row_sum_half_live_to_dst1() {
#pragma GCC unroll 4
    for (int g = 0; g < 8; g += 2) {
        const int left = g;
        const int right = 8 + g;
        vFloat s =
            (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) + (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
        vFloat t = sfpi::subvec_shflror1(s);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        s = s + t;
        t = sfpi::subvec_shflror1(s);
        t = sfpi::subvec_shflror1(t);
        s = s + t;
        dst_reg[32 + left] = s + sfpi::subvec_shflror1(s);
    }
}

// Row sum of DST 0 -> col 0 of DST 1 (all 32 rows), leaving DST 0 unmodified.
inline void row_sum_all_to_dst1() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat s = (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) +
                       (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
            vFloat t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            dst_reg[32 + left] = s + sfpi::subvec_shflror1(s);
        }
    }
}

// Coordinator col-0 max batch: DST 0 = max(DST 0, DST 1..BATCH) on rows 0..3.
template <int BATCH>
inline void reduce_max_col0_live4_batch() {
    vFloat acc = dst_reg[0];
    if constexpr (BATCH >= 1) {
        acc = v_max(acc, vFloat(dst_reg[32]));
    }
    if constexpr (BATCH >= 2) {
        acc = v_max(acc, vFloat(dst_reg[64]));
    }
    if constexpr (BATCH >= 3) {
        acc = v_max(acc, vFloat(dst_reg[96]));
    }
    dst_reg[0] = acc;
}

// Coordinator col-0 max batch: DST 0 = max(DST 0, DST 1..BATCH) on rows 0..15.
template <int BATCH>
inline void reduce_max_col0_half_live_batch() {
    constexpr int col0_slots[4] = {0, 2, 4, 6};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int s = col0_slots[i];
        vFloat acc = dst_reg[s];
        if constexpr (BATCH >= 1) {
            acc = v_max(acc, vFloat(dst_reg[32 + s]));
        }
        if constexpr (BATCH >= 2) {
            acc = v_max(acc, vFloat(dst_reg[64 + s]));
        }
        if constexpr (BATCH >= 3) {
            acc = v_max(acc, vFloat(dst_reg[96 + s]));
        }
        dst_reg[s] = acc;
    }
}

// Coordinator col-0 max batch: DST 0 = max(DST 0, DST 1..BATCH) on all 32 rows.
template <int BATCH>
inline void reduce_max_col0_all_batch() {
    constexpr int col0_slots[8] = {0, 2, 4, 6, 16, 18, 20, 22};
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const int s = col0_slots[i];
        vFloat acc = dst_reg[s];
        if constexpr (BATCH >= 1) {
            acc = v_max(acc, vFloat(dst_reg[32 + s]));
        }
        if constexpr (BATCH >= 2) {
            acc = v_max(acc, vFloat(dst_reg[64 + s]));
        }
        if constexpr (BATCH >= 3) {
            acc = v_max(acc, vFloat(dst_reg[96 + s]));
        }
        dst_reg[s] = acc;
    }
}

// Coordinator col-0 ascending sum batch: DST 0 += DST 1..BATCH on rows 0..3.
template <int BATCH>
inline void reduce_sum_col0_live4_batch() {
    vFloat acc = dst_reg[0];
    if constexpr (BATCH >= 1) {
        acc = acc + vFloat(dst_reg[32]);
    }
    if constexpr (BATCH >= 2) {
        acc = acc + vFloat(dst_reg[64]);
    }
    if constexpr (BATCH >= 3) {
        acc = acc + vFloat(dst_reg[96]);
    }
    dst_reg[0] = acc;
}

// Coordinator col-0 ascending sum batch: DST 0 += DST 1..BATCH on rows 0..15.
template <int BATCH>
inline void reduce_sum_col0_half_live_batch() {
    constexpr int col0_slots[4] = {0, 2, 4, 6};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int s = col0_slots[i];
        vFloat acc = dst_reg[s];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + s]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + s]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + s]);
        }
        dst_reg[s] = acc;
    }
}

// Coordinator col-0 ascending sum batch: DST 0 += DST 1..BATCH on all 32 rows.
template <int BATCH>
inline void reduce_sum_col0_all_batch() {
    constexpr int col0_slots[8] = {0, 2, 4, 6, 16, 18, 20, 22};
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const int s = col0_slots[i];
        vFloat acc = dst_reg[s];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + s]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + s]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + s]);
        }
        dst_reg[s] = acc;
    }
}

// Exact FP32 reciprocal for positive softmax sums in [1, 256]: approx_recip + 3 Newton-Raphson steps.
sfpi_inline vFloat fp32_recip_nr(vFloat s) {
    vFloat y = sfpi::approx_recip(s);
    vFloat e = s * y - 2.0f;
    y = y * -e - 0.0f;
    e = s * y - 2.0f;
    y = y * -e - 0.0f;
    vFloat r = 1.0f - s * y;
    y = y * r + y;
    return y;
}

inline void recip_col0_live4() { dst_reg[0] = fp32_recip_nr(vFloat(dst_reg[0])); }

inline void recip_col0_half_live() {
    constexpr int col0_slots[4] = {0, 2, 4, 6};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int s = col0_slots[i];
        dst_reg[s] = fp32_recip_nr(vFloat(dst_reg[s]));
    }
}

inline void recip_col0_all() {
    constexpr int col0_slots[8] = {0, 2, 4, 6, 16, 18, 20, 22};
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const int s = col0_slots[i];
        dst_reg[s] = fp32_recip_nr(vFloat(dst_reg[s]));
    }
}

// Zeroes rows [m_live, 32) of DST 0 to exact +0.0f while leaving rows [0, m_live) untouched.
inline void zero_unused_rows_dst0(uint32_t m_live) {
    const vFloat zero = 0.0f;
    for (uint32_t band = 0; band < 8U; ++band) {
        const uint32_t r0 = 4U * band;
        const uint32_t lo = (m_live > r0) ? (m_live - r0) : 0U;
        if (lo >= 4U) {
            continue;
        }
        const uint32_t left = 8U * (2U * (band / 4U)) + 2U * (band % 4U);
        const uint32_t vecs[4] = {left, left + 1U, left + 8U, left + 9U};
        if (lo == 0U) {
            for (uint32_t v : vecs) {
                dst_reg[v] = zero;
            }
        } else {
            const sfpi::vInt id_lo = static_cast<int>(16U * lo);
            v_if(sfpi::vConstTileId >= id_lo) {
                for (uint32_t v : vecs) {
                    dst_reg[v] = zero;
                }
            }
            v_endif;
        }
    }
}

}  // namespace ttiom_router_proj
#endif

namespace {

inline void zero_unused_rows(uint32_t m_live) {
    if (m_live >= 32U) {
        return;
    }
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::zero_unused_rows_dst0, 0, VectorMode::None, m_live)));
}

inline void sub_col_band0() {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, router_bcast_col_band0, (ckernel::BinaryOp::SUB), 0, 1, 0, VectorMode::None)));
}

inline void sub_col_half_tile() {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        router_bcast_col_half_tile,
        (ckernel::BinaryOp::SUB),
        0,
        1,
        0,
        VectorMode::None)));
}

inline void mul_col_band0() {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, router_bcast_col_band0, (ckernel::BinaryOp::MUL), 0, 1, 0, VectorMode::None)));
}

inline void mul_col_half_tile() {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        router_bcast_col_half_tile,
        (ckernel::BinaryOp::MUL),
        0,
        1,
        0,
        VectorMode::None)));
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_MAX_RECV = get_compile_time_arg_val(4);
    constexpr uint32_t CB_GMAX = get_compile_time_arg_val(5);
    constexpr uint32_t CB_SUM_RECV = get_compile_time_arg_val(6);
    constexpr uint32_t CB_INV_SUM = get_compile_time_arg_val(7);
    constexpr uint32_t CB_LOGITS = get_compile_time_arg_val(8);
    constexpr uint32_t CB_EXP = get_compile_time_arg_val(9);
    constexpr uint32_t CB_LOCAL_MAX = get_compile_time_arg_val(10);
    constexpr uint32_t CB_LOCAL_SUM = get_compile_time_arg_val(11);
    constexpr uint32_t CB_BCAST = get_compile_time_arg_val(12);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(13);
    constexpr uint32_t CB_LOGITS_OUT = get_compile_time_arg_val(14);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(15);
    constexpr uint32_t NT = get_compile_time_arg_val(16);
    constexpr uint32_t SBW = get_compile_time_arg_val(17);
    constexpr uint32_t NS = get_compile_time_arg_val(18);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(19);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(20);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(21);
    constexpr uint32_t HAS_LOGITS_OUT = get_compile_time_arg_val(22);
    constexpr uint32_t USE_RECT = get_compile_time_arg_val(23);
    constexpr uint32_t RECT_X0 = get_compile_time_arg_val(24);
    constexpr uint32_t RECT_Y0 = get_compile_time_arg_val(25);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(26);

    constexpr uint32_t SB_TILES = SBW * KT_PER_WORKER;
    constexpr uint32_t EXPERT_TILES = 8;

    const uint32_t reduce_n = (USE_RECT != 0U) ? ((static_cast<uint32_t>(get_absolute_logical_y()) - RECT_Y0) * RECT_W +
                                                  (static_cast<uint32_t>(get_absolute_logical_x()) - RECT_X0))
                                               : get_arg_val<uint32_t>(0);
    const uint32_t fallback_m_live = get_common_arg_val<uint32_t>(0);

    // Phase 1: split-K FP32 DST matmul over NS subblocks of SBW N-tiles.
    compute_kernel_hw_startup(CB_W, CB_X, CB_PART);
    matmul_init(CB_X, CB_W, 0);
    pack_reconfig_data_format(CB_PART);
    cb_wait_front(CB_X, KT_PER_WORKER);
    {
        DeviceZoneScopedN("router_proj_matmul");
        for (uint32_t sb = 0; sb < NS; ++sb) {
            cb_wait_front(CB_W, SB_TILES);
            cb_reserve_back(CB_PART, SBW);
            tile_regs_acquire();
            for (uint32_t j = 0; j < KT_PER_WORKER; ++j) {
                for (uint32_t s = 0; s < SBW; ++s) {
                    matmul_tiles(CB_X, CB_W, j, s * KT_PER_WORKER + j, s);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t s = 0; s < SBW; ++s) {
                pack_tile(s, CB_PART);
            }
            tile_regs_release();
            cb_push_back(CB_PART, SBW);
            cb_pop_front(CB_W, SB_TILES);
        }
    }
    cb_pop_front(CB_X, KT_PER_WORKER);

    if (reduce_n >= NT) {
        return;
    }

    // Determine active row count M_live in [1, 32].
    uint32_t m_live = fallback_m_live;
    if constexpr (HAS_LIVE_ROWS == 1) {
        cb_wait_front(CB_LIVE, 1);
        const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        cb_pop_front(CB_LIVE, 1);
    }
    if (m_live < 1U) {
        m_live = 1U;
    } else if (m_live > 32U) {
        m_live = 32U;
    }
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
    const bool live_fast = (m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
    const bool half_live = (m_live <= 16U);
#endif

    // Phase 2: ascending-order FP32 split-K reduction (all FP32 CBs unpacked via UnpackToDestFp32).
    reconfig_data_format_srca(CB_RECV);
    {
        DeviceZoneScopedN("router_proj_reduce");
        cb_wait_front(CB_RECV, TOTAL_CORES);
        if (reduce_n == EXPERT_TILES) {
            cb_reserve_back(CB_OUT, 1);
        } else {
            cb_reserve_back(CB_LOGITS, 1);
            cb_reserve_back(CB_LOCAL_MAX, 1);
            if constexpr (HAS_LOGITS_OUT == 1) {
                cb_reserve_back(CB_LOGITS_OUT, 1);
            }
        }

        tile_regs_acquire();
        copy_init(CB_RECV);
        copy_tile(CB_RECV, 0, 0);
        uint32_t cid = 1;
        while (cid < TOTAL_CORES) {
            const uint32_t batch = (TOTAL_CORES - cid >= 3U) ? 3U : (TOTAL_CORES - cid);
            if (cid > 1U) {
                copy_init(CB_RECV);
            }
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_RECV, cid + j, 1 + j);
            }
            if (live_fast) {
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::add_live4_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::add_live4_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::add_live4_batch<1>, 0, VectorMode::None)));
                }
#if TTIOM_ALLOW_HALF_LIVE
            } else if (half_live) {
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::add_half_live_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::add_half_live_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::add_half_live_batch<1>, 0, VectorMode::None)));
                }
#endif
            } else {
                add_binary_tile_init();
                for (uint32_t j = 0; j < batch; ++j) {
                    add_binary_tile(0, 1 + j, 0);
                }
            }
            cid += batch;
        }

        if (reduce_n < EXPERT_TILES) {
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (live_fast) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_router_proj::row_max_live4_to_dst1, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
            } else if (half_live) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_router_proj::row_max_half_live_to_dst1, 0, VectorMode::None)));
#endif
            } else {
                MATH((
                    _llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::row_max_all_to_dst1, 0, VectorMode::None)));
            }
        }
        zero_unused_rows(m_live);

        tile_regs_commit();
        tile_regs_wait();
        if (reduce_n == EXPERT_TILES) {
            pack_reconfig_data_format(CB_OUT);
            pack_tile(0, CB_OUT);
        } else {
            pack_reconfig_data_format(CB_LOGITS);
            pack_tile(0, CB_LOGITS);
            if constexpr (HAS_LOGITS_OUT == 1) {
                pack_tile(0, CB_LOGITS_OUT);
            }
            pack_tile(1, CB_LOCAL_MAX);
        }
        tile_regs_release();

        cb_pop_front(CB_RECV, TOTAL_CORES);
        if (reduce_n == EXPERT_TILES) {
            cb_push_back(CB_OUT, 1);
            return;
        }
        cb_push_back(CB_LOGITS, 1);
        if constexpr (HAS_LOGITS_OUT == 1) {
            cb_push_back(CB_LOGITS_OUT, 1);
        }
        cb_push_back(CB_LOCAL_MAX, 1);
    }

    // Phase 2b (coordinator reducer 0): global_max across reducers 0..7.
    if (reduce_n == 0U) {
        DeviceZoneScopedN("router_proj_gmax");
        cb_wait_front(CB_LOCAL_MAX, 1);
        cb_wait_front(CB_MAX_RECV, EXPERT_TILES - 1U);
        cb_reserve_back(CB_BCAST, 1);
        cb_reserve_back(CB_GMAX, 1);

        tile_regs_acquire();
        copy_init(CB_LOCAL_MAX);
        copy_tile(CB_LOCAL_MAX, 0, 0);
        uint32_t idx = 0;
        while (idx < EXPERT_TILES - 1U) {
            const uint32_t batch = (EXPERT_TILES - 1U - idx >= 3U) ? 3U : (EXPERT_TILES - 1U - idx);
            copy_init(CB_MAX_RECV);
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_MAX_RECV, idx + j, 1 + j);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (live_fast) {
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_live4_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_live4_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_live4_batch<1>, 0, VectorMode::None)));
                }
#if TTIOM_ALLOW_HALF_LIVE
            } else if (half_live) {
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_half_live_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_half_live_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_half_live_batch<1>, 0, VectorMode::None)));
                }
#endif
            } else {
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_all_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_all_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_max_col0_all_batch<1>, 0, VectorMode::None)));
                }
            }
            idx += batch;
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_BCAST);
        pack_tile(0, CB_GMAX);
        tile_regs_release();

        cb_pop_front(CB_LOCAL_MAX, 1);
        cb_pop_front(CB_MAX_RECV, EXPERT_TILES - 1U);
        cb_push_back(CB_BCAST, 1);
        cb_push_back(CB_GMAX, 1);
    }

    // Phase 3 (reducers 0..7): exp(logits - global_max) and local row_sum in FP32 SFPU.
    {
        DeviceZoneScopedN("router_proj_exp_sum");
        cb_wait_front(CB_LOGITS, 1);
        cb_wait_front(CB_GMAX, 1);
        cb_reserve_back(CB_EXP, 1);
        cb_reserve_back(CB_LOCAL_SUM, 1);

        tile_regs_acquire();
        copy_init(CB_LOGITS);
        copy_tile(CB_LOGITS, 0, 0);
        copy_init(CB_GMAX);
        copy_tile(CB_GMAX, 0, 1);

        sfpu_sub_bcast_col_init();
        if (live_fast) {
            sub_col_band0();
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            sub_col_half_tile();
#endif
        } else {
            sfpu_sub_bcast_col(0, 1);
        }

        exp_tile_init<false>();
        if (live_fast) {
            exp_tile<false, false, InputClamping::ClampToNegative, 2>(0, VectorMode::R);
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            exp_tile<false>(0, VectorMode::R);
#endif
        } else {
            exp_tile<false>(0, VectorMode::RC);
        }

        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if (live_fast) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::row_sum_live4_to_dst1, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_router_proj::row_sum_half_live_to_dst1, 0, VectorMode::None)));
#endif
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::row_sum_all_to_dst1, 0, VectorMode::None)));
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_EXP);
        pack_tile(1, CB_LOCAL_SUM);
        tile_regs_release();

        cb_pop_front(CB_LOGITS, 1);
        cb_pop_front(CB_GMAX, 1);
        cb_push_back(CB_EXP, 1);
        cb_push_back(CB_LOCAL_SUM, 1);
    }

    // Phase 3b (coordinator reducer 0): ascending FP32 sum across reducers 0..7 + 3-step NR reciprocal.
    if (reduce_n == 0U) {
        DeviceZoneScopedN("router_proj_inv_sum");
        cb_wait_front(CB_LOCAL_SUM, 1);
        cb_wait_front(CB_SUM_RECV, EXPERT_TILES - 1U);
        cb_reserve_back(CB_BCAST, 1);
        cb_reserve_back(CB_INV_SUM, 1);

        tile_regs_acquire();
        copy_init(CB_LOCAL_SUM);
        copy_tile(CB_LOCAL_SUM, 0, 0);
        uint32_t idx = 0;
        while (idx < EXPERT_TILES - 1U) {
            const uint32_t batch = (EXPERT_TILES - 1U - idx >= 3U) ? 3U : (EXPERT_TILES - 1U - idx);
            copy_init(CB_SUM_RECV);
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_SUM_RECV, idx + j, 1 + j);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (live_fast) {
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_live4_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_live4_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_live4_batch<1>, 0, VectorMode::None)));
                }
#if TTIOM_ALLOW_HALF_LIVE
            } else if (half_live) {
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_half_live_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_half_live_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_half_live_batch<1>, 0, VectorMode::None)));
                }
#endif
            } else {
                if (batch == 3U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_all_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_all_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_router_proj::reduce_sum_col0_all_batch<1>, 0, VectorMode::None)));
                }
            }
            idx += batch;
        }

        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if (live_fast) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::recip_col0_live4, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::recip_col0_half_live, 0, VectorMode::None)));
#endif
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_router_proj::recip_col0_all, 0, VectorMode::None)));
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_BCAST);
        pack_tile(0, CB_INV_SUM);
        tile_regs_release();

        cb_pop_front(CB_LOCAL_SUM, 1);
        cb_pop_front(CB_SUM_RECV, EXPERT_TILES - 1U);
        cb_push_back(CB_BCAST, 1);
        cb_push_back(CB_INV_SUM, 1);
    }

    // Phase 4 (reducers 0..7): probs = exp * inv_sum, zero unused rows r >= m_live to exact +0.0f -> CB_OUT.
    {
        DeviceZoneScopedN("router_proj_norm");
        cb_wait_front(CB_EXP, 1);
        cb_wait_front(CB_INV_SUM, 1);
        cb_reserve_back(CB_OUT, 1);

        tile_regs_acquire();
        copy_init(CB_EXP);
        copy_tile(CB_EXP, 0, 0);
        copy_init(CB_INV_SUM);
        copy_tile(CB_INV_SUM, 0, 1);

        sfpu_mul_bcast_col_init();
        if (live_fast) {
            mul_col_band0();
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            mul_col_half_tile();
#endif
        } else {
            sfpu_mul_bcast_col(0, 1);
        }
        zero_unused_rows(m_live);

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        pack_tile(0, CB_OUT);
        tile_regs_release();

        cb_pop_front(CB_EXP, 1);
        cb_pop_front(CB_INV_SUM, 1);
        cb_push_back(CB_OUT, 1);
    }
}
