// SPDX-License-Identifier: Apache-2.0
// TRISC compute kernel for gr_site_deferred (FP32 DST):
//   Phase 0+1: optional r' = post_s * y + r (exact gr_write_norm SFPU sequence), sum_squares -> CB_SS_PART,
//              and batched hm = r' * (zero_centred ? 1 + w : w) -> CB_HM + CB_HM_FP32.
//   Stream reduce (stream_slot == 0): sum 4 ss_local partials -> r_s = rsqrt(ss_s / 2048 + eps) -> CB_RS_OUT.
//   Phase 2 (overlapped with NCRISC streaming CB_W): batched xn = r_s * hm -> CB_XN.
//   Phase 3: split-K matmul CB_HM x CB_W -> CB_PART (NT partial tiles).
//   Phase 4 (reduce_n < NT): deferred-norm reduction z = sum_{s=0..3} r_s * (sum_{c} P_{s,c}),
//                            followed by SiLU (n < 8) or 2*sigmoid (n == 8) -> CB_OUT.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t CB_W = get_compile_time_arg_val(0);
constexpr uint32_t CB_HM = get_compile_time_arg_val(1);
constexpr uint32_t CB_HM_FP32 = get_compile_time_arg_val(2);
constexpr uint32_t CB_RES = get_compile_time_arg_val(3);
constexpr uint32_t CB_NORM_W = get_compile_time_arg_val(4);
constexpr uint32_t CB_SS_PART = get_compile_time_arg_val(5);
constexpr uint32_t CB_SS_ACC = get_compile_time_arg_val(6);
constexpr uint32_t CB_SS_RECV = get_compile_time_arg_val(7);
constexpr uint32_t CB_RS_OUT = get_compile_time_arg_val(8);
constexpr uint32_t CB_RS_SELF = get_compile_time_arg_val(9);
constexpr uint32_t CB_RS_ALL = get_compile_time_arg_val(10);
constexpr uint32_t CB_PART = get_compile_time_arg_val(11);
constexpr uint32_t CB_RECV = get_compile_time_arg_val(12);
constexpr uint32_t CB_Y = get_compile_time_arg_val(13);
constexpr uint32_t CB_POST = get_compile_time_arg_val(14);
constexpr uint32_t CB_RPRIME = get_compile_time_arg_val(15);
constexpr uint32_t CB_SHARED = get_compile_time_arg_val(16);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(17);
constexpr uint32_t CB_XN = get_compile_time_arg_val(18);
constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(19);
constexpr uint32_t CB_HALF1_OUT = get_compile_time_arg_val(20);
constexpr uint32_t CB_HALF1_IN = get_compile_time_arg_val(21);

constexpr uint32_t NT = get_compile_time_arg_val(22);
constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(23);
constexpr uint32_t CHUNKS_PER_WORKER = get_compile_time_arg_val(24);
constexpr uint32_t BLK_K = get_compile_time_arg_val(25);
constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(26);
constexpr uint32_t WORKERS_PER_STREAM = get_compile_time_arg_val(27);
constexpr bool HAS_WRITE = get_compile_time_arg_val(28) != 0;
constexpr bool HAS_FFN_COMBINE = get_compile_time_arg_val(29) != 0;
constexpr bool ZERO_CENTRED = get_compile_time_arg_val(30) != 0;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(31);
constexpr uint32_t INV_G_BITS = get_compile_time_arg_val(32);
constexpr bool HAS_LIVE_ROWS = get_compile_time_arg_val(33) != 0;

constexpr uint32_t HALF_CORES = TOTAL_CORES / 2;

constexpr uint32_t CHUNK_TILES = 4;
constexpr uint32_t CHUNKS_PER_N = KT_PER_WORKER / BLK_K;
constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t TWO_F32_BITS = 0x40000000U;  // 2.0f

#ifdef TRISC_MATH
namespace ttiom_gr_site_deferred {

using sfpi::dst_reg;
using sfpi::vFloat;

inline void row_sum_all() {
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
            dst_reg[left] = s + sfpi::subvec_shflror1(s);
        }
    }
}

inline void add_live4_01() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
    }
}

inline void add_ss_live4_10() { dst_reg[0] = vFloat(dst_reg[32]) + vFloat(dst_reg[0]); }

inline void write_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) + vFloat(dst_reg[64 + r]);
    }
}

inline void sum_squares_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat t0 = dst_reg[r];
        vFloat t1 = dst_reg[32 + r];
        vFloat t2 = dst_reg[64 + r];
        vFloat t3 = dst_reg[96 + r];
        dst_reg[r] = t0 * t0;
        dst_reg[32 + r] = t1 * t1;
        dst_reg[64 + r] = t2 * t2;
        dst_reg[96 + r] = t3 * t3;
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
        acc = acc + vFloat(dst_reg[64 + r]);
        dst_reg[r] = acc + vFloat(dst_reg[96 + r]);
    }
    vFloat s = (vFloat(dst_reg[0]) + vFloat(dst_reg[1])) + (vFloat(dst_reg[8]) + vFloat(dst_reg[9]));
    vFloat t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    dst_reg[0] = s + sfpi::subvec_shflror1(s);
}

// Batched 2-tile hm on rows 0..3: DST0 = DST0 * (1+DST2), DST1 = DST1 * (1+DST3).
template <bool ZC>
inline void hm_live4_pair() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat w0 = dst_reg[64 + r];
        vFloat w1 = dst_reg[96 + r];
        if constexpr (ZC) {
            w0 = w0 + vFloat(1.0f);
            w1 = w1 + vFloat(1.0f);
        }
        dst_reg[r] = vFloat(dst_reg[r]) * w0;
        dst_reg[32 + r] = vFloat(dst_reg[32 + r]) * w1;
    }
}

// Batched xn on rows 0..3: DST0..N-1 *= DST3 (scale).
template <int N>
inline void xn_live4_batch() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat sc = dst_reg[96 + r];
        dst_reg[r] = vFloat(dst_reg[r]) * sc;
        if constexpr (N >= 2) {
            dst_reg[32 + r] = vFloat(dst_reg[32 + r]) * sc;
        }
        if constexpr (N >= 3) {
            dst_reg[64 + r] = vFloat(dst_reg[64 + r]) * sc;
        }
    }
}

template <int BATCH>
inline void reduce_ss_live4_batch() {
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

inline void scale_add_rsqrt_ss_live4(uint32_t inv_g_bits, uint32_t eps_bits) {
    union {
        uint32_t u;
        float f;
    } ug{inv_g_bits}, ue{eps_bits};
    dst_reg[0] = vFloat(dst_reg[0]) * vFloat(ug.f) + vFloat(ue.f);
    ckernel::sfpu::calculate_rsqrt<false, 1, true, false>();
}

template <int DST_BASE, int BATCH>
inline void add_live4_batch_at() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = dst_reg[DST_BASE * 32 + r];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[(DST_BASE + 1) * 32 + r]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[(DST_BASE + 2) * 32 + r]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[(DST_BASE + 3) * 32 + r]);
        }
        dst_reg[DST_BASE * 32 + r] = acc;
    }
}

template <int DST_A, int DST_B>
inline void mul_live4_ab() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[DST_A * 32 + r] = vFloat(dst_reg[DST_A * 32 + r]) * vFloat(dst_reg[DST_B * 32 + r]);
    }
}

// 4-row accurate FP32 SiLU / 2*sigmoid epilogue on DST0 (rows 0..3 of all 32 cols).
// Matches ckernel_sfpu_silu.h: x stays live across sigmoid for SiLU, so only neg_ln2_hi and p0 are hoisted in LRegs
// while p1 stays a per-row literal.
template <bool IS_POST>
inline void epilogue_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat x = dst_reg[r];
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(x, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        if constexpr (IS_POST) {
            dst_reg[r] = s + s;
        } else {
            dst_reg[r] = x * s;
        }
    }
}

}  // namespace ttiom_gr_site_deferred
#endif

namespace {

uint32_t srca = CB_RES;

inline void copy_with_reconfig(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (srca != cb) {
        reconfig_data_format_srca(srca, cb);
        srca = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void ensure_fp32_copy(uint32_t cb) {
    if (srca != cb) {
        reconfig_data_format_srca(srca, cb);
        srca = cb;
    }
    copy_init(cb);
}

inline void phase0_and_1(bool live_fast) {
    DeviceZoneScopedN("gsd_c_p01");
    constexpr bool hm_done = false;
    cb_wait_front(CB_RES, CHUNK_TILES);
    if constexpr (HAS_WRITE) {
        cb_wait_front(CB_POST, 1);
        cb_wait_front(CB_Y, CHUNK_TILES);
        if constexpr (HAS_FFN_COMBINE) {
            cb_wait_front(CB_SHARED, CHUNK_TILES);
        }

        // 0. Write residual r' into CB_RPRIME (exact gr_write_norm SFPU sequence).
        //    Runs before norm_w so sum_squares -> gsd_ss_tx overlaps with norm_w widening + hm.
        pack_reconfig_data_format(CB_RPRIME);
        if (live_fast) {
            if constexpr (!HAS_FFN_COMBINE) {
                ensure_fp32_copy(CB_Y);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                    if (k == CHUNK_TILES) {
                        cb_wait_front(CB_RES, KT_PER_WORKER);
                        cb_wait_front(CB_Y, KT_PER_WORKER);
                    }
                    cb_reserve_back(CB_RPRIME, 1);
                    tile_regs_acquire();
                    copy_tile(CB_Y, k, 0);
                    copy_tile(CB_POST, 0, 1);
                    copy_tile(CB_RES, k, 2);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_site_deferred::write_live4, 0, VectorMode::None)));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, CB_RPRIME);
                    tile_regs_release();
                    cb_push_back(CB_RPRIME, 1);
                }
            } else {
                for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                    if (k == CHUNK_TILES) {
                        cb_wait_front(CB_RES, KT_PER_WORKER);
                        cb_wait_front(CB_Y, KT_PER_WORKER);
                        cb_wait_front(CB_SHARED, KT_PER_WORKER);
                    }
                    cb_reserve_back(CB_RPRIME, 1);
                    tile_regs_acquire();
                    copy_with_reconfig(CB_Y, k, 0);
                    copy_with_reconfig(CB_SHARED, k, 1);
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_site_deferred::add_live4_01, 0, VectorMode::None)));
                    typecast_tile_init<f32, bf16>();
                    typecast_tile<f32, bf16>(0);
                    ensure_fp32_copy(CB_POST);
                    copy_tile(CB_POST, 0, 1);
                    copy_tile(CB_RES, k, 2);
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_site_deferred::write_live4, 0, VectorMode::None)));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, CB_RPRIME);
                    tile_regs_release();
                    cb_push_back(CB_RPRIME, 1);
                }
            }
        } else {
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                if (k == CHUNK_TILES) {
                    cb_wait_front(CB_RES, KT_PER_WORKER);
                    cb_wait_front(CB_Y, KT_PER_WORKER);
                    if constexpr (HAS_FFN_COMBINE) {
                        cb_wait_front(CB_SHARED, KT_PER_WORKER);
                    }
                }
                cb_reserve_back(CB_RPRIME, 1);
                tile_regs_acquire();
                copy_with_reconfig(CB_Y, k, 0);
                if constexpr (HAS_FFN_COMBINE) {
                    copy_with_reconfig(CB_SHARED, k, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    typecast_tile_init<f32, bf16>();
                    typecast_tile<f32, bf16>(0);
                }
                copy_with_reconfig(CB_POST, 0, 1);
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(0, 1);
                copy_with_reconfig(CB_RES, k, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_RPRIME);
                tile_regs_release();
                cb_push_back(CB_RPRIME, 1);
            }
        }
    } else if constexpr (KT_PER_WORKER > CHUNK_TILES) {
        cb_wait_front(CB_RES, KT_PER_WORKER);
    }

    constexpr uint32_t CB_SRC = HAS_WRITE ? CB_RPRIME : CB_RES;

    // 1a. Sum of squares over KT_PER_WORKER tiles (4 chunks of 4 tiles) -> CB_SS_PART.
    //     Run BEFORE waiting on CB_NORM_W so BRISC finishes widening norm_w in parallel!
    if (live_fast) {
        ensure_fp32_copy(CB_SRC);
        for (uint32_t ch = 0; ch < CHUNKS_PER_WORKER; ++ch) {
            const uint32_t src_base = ch * CHUNK_TILES;
            const bool is_last = (ch + 1 == CHUNKS_PER_WORKER);
            const uint32_t ss_out_cb = is_last ? CB_SS_PART : CB_SS_ACC;
            if (ch > 0) {
                cb_wait_front(CB_SS_ACC, 1);
            }
            pack_reconfig_data_format(ss_out_cb);
            tile_regs_acquire();
            for (uint32_t k = 0; k < CHUNK_TILES; ++k) {
                copy_tile(CB_SRC, src_base + k, k);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH(
                (_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_site_deferred::sum_squares_live4, 0, VectorMode::None)));
            if (ch > 0) {
                copy_tile(CB_SS_ACC, 0, 1);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::add_ss_live4_10, 0, VectorMode::None)));
            }
            tile_regs_commit();
            tile_regs_wait();
            if (ch > 0) {
                cb_pop_front(CB_SS_ACC, 1);
            }
            cb_reserve_back(ss_out_cb, 1);
            pack_tile(0, ss_out_cb);
            tile_regs_release();
            cb_push_back(ss_out_cb, 1);
        }
    } else {
        for (uint32_t ch = 0; ch < CHUNKS_PER_WORKER; ++ch) {
            const uint32_t src_base = ch * CHUNK_TILES;
            const bool is_last = (ch + 1 == CHUNKS_PER_WORKER);
            const uint32_t ss_out_cb = is_last ? CB_SS_PART : CB_SS_ACC;
            if (ch > 0) {
                cb_wait_front(CB_SS_ACC, 1);
            }
            pack_reconfig_data_format(ss_out_cb);
            tile_regs_acquire();
            copy_with_reconfig(CB_SRC, src_base, 0);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            for (uint32_t k = 1; k < CHUNK_TILES; ++k) {
                copy_with_reconfig(CB_SRC, src_base + k, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 1, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_site_deferred::row_sum_all, 0, VectorMode::None)));
            if (ch > 0) {
                copy_with_reconfig(CB_SS_ACC, 0, 1);
                add_binary_tile_init();
                add_binary_tile(1, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (ch > 0) {
                cb_pop_front(CB_SS_ACC, 1);
            }
            cb_reserve_back(ss_out_cb, 1);
            pack_tile(0, ss_out_cb);
            tile_regs_release();
            cb_push_back(ss_out_cb, 1);
        }
    }

    // 1b. Compute hm = r' * (zero_centred ? 1 + w : w) if not already fused above.
    if (!hm_done) {
        cb_wait_front(CB_NORM_W, KT_PER_WORKER);
        pack_reconfig_data_format(CB_HM);
        if (live_fast) {
            ensure_fp32_copy(CB_SRC);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            for (uint32_t k = 0; k < KT_PER_WORKER; k += 2) {
                cb_reserve_back(CB_HM, 2);
                cb_reserve_back(CB_HM_FP32, 2);
                tile_regs_acquire();
                copy_tile(CB_SRC, k, 0);
                copy_tile(CB_SRC, k + 1, 1);
                copy_tile(CB_NORM_W, k, 2);
                copy_tile(CB_NORM_W, k + 1, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::hm_live4_pair<ZERO_CENTRED>, 0, VectorMode::None)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_HM);
                pack_tile(1, CB_HM);
                pack_tile(0, CB_HM_FP32);
                pack_tile(1, CB_HM_FP32);
                tile_regs_release();
                cb_push_back(CB_HM, 2);
                cb_push_back(CB_HM_FP32, 2);
            }
        } else {
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                cb_reserve_back(CB_HM, 1);
                cb_reserve_back(CB_HM_FP32, 1);
                tile_regs_acquire();
                copy_with_reconfig(CB_SRC, k, 0);
                copy_with_reconfig(CB_NORM_W, k, 1);
                if constexpr (ZERO_CENTRED) {
                    binop_with_scalar_tile_init();
                    add_unary_tile(1, 0x3F800000U);  // 1.0f
                }
                sfpu_mul_bcast_row_init();
                sfpu_mul_bcast_row(0, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_HM);
                pack_tile(0, CB_HM_FP32);
                tile_regs_release();
                cb_push_back(CB_HM, 1);
                cb_push_back(CB_HM_FP32, 1);
            }
        }
    }

    cb_pop_front(CB_RES, KT_PER_WORKER);
    cb_pop_front(CB_NORM_W, KT_PER_WORKER);
    if constexpr (HAS_WRITE) {
        cb_pop_front(CB_Y, KT_PER_WORKER);
        cb_pop_front(CB_POST, 1);
        if constexpr (HAS_FFN_COMBINE) {
            cb_pop_front(CB_SHARED, KT_PER_WORKER);
        }
    }
}

inline void stream_reduce_rs(bool live_fast) {
    DeviceZoneScopedN("gsd_c_rs");
    cb_wait_front(CB_SS_RECV, WORKERS_PER_STREAM);
    cb_reserve_back(CB_RS_OUT, 1);
    pack_reconfig_data_format(CB_RS_OUT);
    tile_regs_acquire();
    if (live_fast) {
        ensure_fp32_copy(CB_SS_RECV);
        copy_tile(CB_SS_RECV, 0, 0);
        uint32_t c = 1;
        while (c < WORKERS_PER_STREAM) {
            const uint32_t batch = (WORKERS_PER_STREAM - c >= 3U) ? 3U : (WORKERS_PER_STREAM - c);
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_SS_RECV, c + j, 1 + j);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (batch == 3U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::reduce_ss_live4_batch<3>, 0, VectorMode::None)));
            } else if (batch == 2U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::reduce_ss_live4_batch<2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::reduce_ss_live4_batch<1>, 0, VectorMode::None)));
            }
            c += batch;
        }
        rsqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_gr_site_deferred::scale_add_rsqrt_ss_live4, 0, VectorMode::None, INV_G_BITS, EPS_BITS)));
    } else {
        copy_with_reconfig(CB_SS_RECV, 0, 0);
        for (uint32_t c = 1; c < WORKERS_PER_STREAM; ++c) {
            copy_with_reconfig(CB_SS_RECV, c, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_G_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_RS_OUT);
    tile_regs_release();
    cb_push_back(CB_RS_OUT, 1);
    cb_pop_front(CB_SS_RECV, WORKERS_PER_STREAM);
}

inline void emit_xn(bool live_fast, bool keep_rs_self) {
    DeviceZoneScopedN("gsd_c_xn");
    cb_wait_front(CB_HM_FP32, KT_PER_WORKER);
    cb_wait_front(CB_RS_SELF, 1);
    pack_reconfig_data_format(CB_XN);
    if (live_fast) {
        ensure_fp32_copy(CB_HM_FP32);
        uint32_t k = 0;
        while (k < KT_PER_WORKER) {
            const uint32_t batch = (KT_PER_WORKER - k >= 3U) ? 3U : (KT_PER_WORKER - k);
            cb_reserve_back(CB_XN, batch);
            tile_regs_acquire();
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_HM_FP32, k + j, j);
            }
            copy_tile(CB_RS_SELF, 0, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (batch == 3U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::xn_live4_batch<3>, 0, VectorMode::None)));
            } else if (batch == 2U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::xn_live4_batch<2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::xn_live4_batch<1>, 0, VectorMode::None)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < batch; ++j) {
                pack_tile(j, CB_XN);
            }
            tile_regs_release();
            cb_push_back(CB_XN, batch);
            k += batch;
        }
    } else {
        for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
            cb_reserve_back(CB_XN, 1);
            tile_regs_acquire();
            copy_with_reconfig(CB_HM_FP32, k, 0);
            copy_with_reconfig(CB_RS_SELF, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XN);
            tile_regs_release();
            cb_push_back(CB_XN, 1);
        }
    }
    if (!keep_rs_self) {
        cb_pop_front(CB_RS_SELF, 1);
    }
    cb_pop_front(CB_HM_FP32, KT_PER_WORKER);
}

inline void down_reduce_stream(
    uint32_t reduce_n, uint32_t reduce_s, bool live_fast, bool use_rs_self, bool keep_rs_cb) {
    DeviceZoneScopedN("gsd_c_reduce");
    const uint32_t rs_cb = use_rs_self ? CB_RS_SELF : CB_RS_ALL;
    cb_wait_front(rs_cb, 1);
    cb_wait_front(CB_RECV, WORKERS_PER_STREAM);
    const uint32_t out_cb = (reduce_s > 0) ? CB_HALF1_OUT : CB_OUT;
    cb_reserve_back(out_cb, 1);
    tile_regs_acquire();

    if (live_fast) {
        ensure_fp32_copy(CB_RECV);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        copy_tile(CB_RECV, 0, 0);
    } else {
        copy_with_reconfig(CB_RECV, 0, 0);
    }

    uint32_t c = 1;
    while (c < WORKERS_PER_STREAM) {
        const uint32_t batch = (WORKERS_PER_STREAM - c >= 3U) ? 3U : (WORKERS_PER_STREAM - c);
        if (!live_fast && c > 1) {
            copy_init(CB_RECV);
        }
        for (uint32_t j = 0; j < batch; ++j) {
            copy_tile(CB_RECV, c + j, 1 + j);
        }
        if (live_fast) {
            if (batch == 3U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::add_live4_batch_at<0, 3>, 0, VectorMode::None)));
            } else if (batch == 2U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::add_live4_batch_at<0, 2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::add_live4_batch_at<0, 1>, 0, VectorMode::None)));
            }
        } else {
            add_binary_tile_init();
            for (uint32_t j = 0; j < batch; ++j) {
                add_binary_tile(0, 1 + j, 0);
            }
        }
        c += batch;
    }

    // Scale S_s by r_s: z_s = r_s * S_s in DST 0.
    if (live_fast) {
        copy_tile(rs_cb, 0, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_site_deferred::mul_live4_ab<0, 1>, 0, VectorMode::None)));
    } else {
        copy_with_reconfig(rs_cb, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
    }

    if (reduce_s == 0) {
        // Add z_1, z_2, z_3 from stream 1..3 reducers into DST 0, then apply SiLU / 2*sigmoid.
        cb_wait_front(CB_HALF1_IN, 3);
        if (live_fast) {
            copy_tile(CB_HALF1_IN, 0, 1);
            copy_tile(CB_HALF1_IN, 1, 2);
            copy_tile(CB_HALF1_IN, 2, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_site_deferred::add_live4_batch_at<0, 3>, 0, VectorMode::None)));
        } else {
            for (uint32_t j = 0; j < 3; ++j) {
                copy_with_reconfig(CB_HALF1_IN, j, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        cb_pop_front(CB_HALF1_IN, 3);

        if (reduce_n < 8) {
            if (live_fast) {
                sigmoid_tile_init<false>();
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::epilogue_live4<false>, 0, VectorMode::None)));
            } else {
                silu_tile_init();
                silu_tile(0);
            }
        } else {
            sigmoid_tile_init<false>();
            if (live_fast) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_site_deferred::epilogue_live4<true>, 0, VectorMode::None)));
            } else {
                sigmoid_tile<VectorMode::RC, false>(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, TWO_F32_BITS);
            }
        }
    }

    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    pack_tile(0, out_cb);
    tile_regs_release();
    cb_push_back(out_cb, 1);
    cb_pop_front(CB_RECV, WORKERS_PER_STREAM);
    if (!keep_rs_cb) {
        cb_pop_front(rs_cb, 1);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t packed = get_arg_val<uint32_t>(0);
    const bool is_stream_reducer = ((packed >> 24) & 1U) != 0;
    const bool use_rs_self = ((packed >> 25) & 1U) != 0;
    const uint32_t reduce_n = (packed >> 8) & 0xFFU;
    const uint32_t reduce_s = packed & 0xFFU;

    bool live_fast = false;
    if constexpr (HAS_LIVE_ROWS) {
        cb_wait_front(CB_LIVE_SCRATCH, 1);
        const uint32_t lr_addr = get_tile_address(CB_LIVE_SCRATCH, 0);
        const uint32_t m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        cb_pop_front(CB_LIVE_SCRATCH, 1);
        live_fast = (m_live >= 1U && m_live <= 4U);
    }

    compute_kernel_hw_startup(CB_RES, CB_HM, HAS_WRITE ? CB_RPRIME : CB_HM);

    // Phase 0 + 1: residual write (optional), sum_squares, and hm = r' * (1 + w).
    phase0_and_1(live_fast);

    // Stream reducer computes r_s = rsqrt(ss_s / 2048 + eps) (CB_SS_RECV arrived during hm).
    if (is_stream_reducer) {
        stream_reduce_rs(live_fast);
    }

    // Phase 2: split-K matmul CB_HM x CB_W -> CB_PART (all NT tiles contiguously).
    {
        DeviceZoneScopedN("gsd_c_mm");
        cb_wait_front(CB_HM, KT_PER_WORKER);
        reconfig_data_format(CB_W, CB_HM);
        matmul_init(CB_HM, CB_W, 0);
        pack_reconfig_data_format(CB_PART);
        for (uint32_t ni = 0; ni < NT; ++ni) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                const uint32_t k0 = c * BLK_K;
                cb_wait_front(CB_W, BLK_K);
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(CB_HM, CB_W, k0 + j, j, 0);
                }
                cb_pop_front(CB_W, BLK_K);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_PART, 1);
            pack_tile(0, CB_PART);
            tile_regs_release();
            cb_push_back(CB_PART, 1);
        }
        cb_pop_front(CB_HM, KT_PER_WORKER);
        srca = CB_W;
    }

    // Phase 3 & 4 (single call site per helper so TRISC text stays compact under Watcher):
    // - Stream 1..3 down reducers (reduce_s > 0) run down_reduce_stream FIRST so CB_HALF1_OUT reaches
    //   reduce_s == 0 immediately, then emit_xn overlaps with reduce_s == 0's final add + epilogue + post_wr.
    // - Stream 0 down reducers (reduce_s == 0) run emit_xn FIRST, then down_reduce_stream.
    const bool reduce_first = (reduce_n < NT && reduce_s > 0);
    for (uint32_t step = 0; step < 2U; ++step) {
        if ((step == 0U) == reduce_first) {
            if (reduce_n < NT) {
                down_reduce_stream(
                    reduce_n, reduce_s, live_fast, use_rs_self, /*keep_rs_cb=*/reduce_first && use_rs_self);
            }
        } else {
            emit_xn(live_fast, /*keep_rs_self=*/!reduce_first && use_rs_self);
        }
    }
}
