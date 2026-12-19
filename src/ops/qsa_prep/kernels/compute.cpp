// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_prep: TRISC compute (FP32 DST) shared by Q cores (CAST_BF16 == 0) and K cores (CAST_BF16 == 1).
//   - RMSNorm: exact block_norm G = 256 (chunks = 4, Kc = 2) FP32 reduction order: for each pair c = 0..3, squares
//     tiles 2c and 2c+1 separately (no FMA), adds per element, runs row_sum, accumulates partials c = 0..3 in
//     ascending order, then * fp32(1/256) + eps -> rsqrt, x * scale, * (1.0f + w).
//   - Partial RoPE (last 64 dims, tiles k = 6, 7): FP32 angle = cos_hi + cos_lo / sin_hi + sin_lo, adjacent-pair
//     rotation in SFPU with separate mul/add (no FMA drift).
//   - Output: packed FP32 for Q (CAST_BF16 == 0); rounded once to nearest-even BF16 for K (CAST_BF16 == 1).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_W = get_compile_time_arg_val(1);
constexpr uint32_t CB_COS_HI = get_compile_time_arg_val(2);
constexpr uint32_t CB_COS_LO = get_compile_time_arg_val(3);
constexpr uint32_t CB_SIN_HI = get_compile_time_arg_val(4);
constexpr uint32_t CB_SIN_LO = get_compile_time_arg_val(5);
constexpr uint32_t CB_SCALE = get_compile_time_arg_val(6);
constexpr uint32_t CB_CTRL = get_compile_time_arg_val(7);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(8);
constexpr bool CAST_BF16 = get_compile_time_arg_val(9) != 0;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);

constexpr uint32_t HEAD_TILES = 8U;
constexpr uint32_t ROPE_START_TILE = 6U;
constexpr uint32_t INV_256_BITS = 0x3B800000U;  // fp32(1.0f / 256.0f)
constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

#ifdef TRISC_MATH
namespace ttiom_qsa_prep {

using sfpi::dst_reg;
using sfpi::vFloat;

inline vFloat butterfly8(vFloat s) {
    vFloat t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    return s + sfpi::subvec_shflror1(s);
}

// Chunk 0 (tiles 0, 1 in DST0, DST1) on band-0 (rows 0..3):
// Squares DST0 and DST1 separately (no FMA), adds per element into DST0, row-reduces into DST0 col 0.
inline void sum_sq_chunk0_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat a = dst_reg[r];
        vFloat b = dst_reg[32 + r];
        dst_reg[r] = a * a;
        dst_reg[32 + r] = b * b;
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
    }
    vFloat s = (vFloat(dst_reg[0]) + vFloat(dst_reg[1])) + (vFloat(dst_reg[8]) + vFloat(dst_reg[9]));
    dst_reg[0] = butterfly8(s);
}

// Chunks 1..3 (tiles 2c, 2c+1 in DST1, DST2) on band-0 (rows 0..3):
// Squares DST1 and DST2 separately (no FMA), adds into DST1, row-reduces, accumulates into DST0 col 0.
inline void sum_sq_accum_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat a = dst_reg[32 + r];
        vFloat b = dst_reg[64 + r];
        dst_reg[32 + r] = a * a;
        dst_reg[64 + r] = b * b;
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[32 + r] = vFloat(dst_reg[32 + r]) + vFloat(dst_reg[64 + r]);
    }
    vFloat s =
        (vFloat(dst_reg[32 + 0]) + vFloat(dst_reg[32 + 1])) + (vFloat(dst_reg[32 + 8]) + vFloat(dst_reg[32 + 9]));
    dst_reg[0] = vFloat(dst_reg[0]) + butterfly8(s);
}

// Chunk 0 (tiles 0, 1 in DST0, DST1) on all 32 rows.
inline void sum_sq_chunk0_all() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            const int rs[4] = {left, left + 1, right, right + 1};
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const int r = rs[i];
                vFloat a = dst_reg[r];
                vFloat b = dst_reg[32 + r];
                dst_reg[r] = a * a;
                dst_reg[32 + r] = b * b;
            }
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const int r = rs[i];
                dst_reg[r] = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
            }
            vFloat s = (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) +
                       (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
            dst_reg[left] = butterfly8(s);
        }
    }
}

// Chunks 1..3 (tiles 2c, 2c+1 in DST1, DST2) on all 32 rows, accumulating into DST0 col 0.
inline void sum_sq_accum_all() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            const int rs[4] = {left, left + 1, right, right + 1};
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const int r = rs[i];
                vFloat a = dst_reg[32 + r];
                vFloat b = dst_reg[64 + r];
                dst_reg[32 + r] = a * a;
                dst_reg[64 + r] = b * b;
            }
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const int r = rs[i];
                dst_reg[32 + r] = vFloat(dst_reg[32 + r]) + vFloat(dst_reg[64 + r]);
            }
            vFloat s = (vFloat(dst_reg[32 + left]) + vFloat(dst_reg[32 + left + 1])) +
                       (vFloat(dst_reg[32 + right]) + vFloat(dst_reg[32 + right + 1]));
            dst_reg[left] = vFloat(dst_reg[left]) + butterfly8(s);
        }
    }
}

// Band-0 (rows 0..3): DST1 = DST1 + 1.0f, then DST0 = DST0 * DST1 (separate store to avoid FMA).
inline void add_one_and_mul_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[32 + r] = vFloat(dst_reg[32 + r]) + vFloat(1.0f);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
    }
}

// Band-0 (rows 0..3): DST1 = DST1 + DST2.
inline void add_live4_12() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[32 + r] = vFloat(dst_reg[32 + r]) + vFloat(dst_reg[64 + r]);
    }
}

// Band-0 (rows 0..3): DST2 = DST2 + DST3.
inline void add_live4_23() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[64 + r] = vFloat(dst_reg[64 + r]) + vFloat(dst_reg[96 + r]);
    }
}

// Adjacent-pair RoPE on band-0 (rows 0..3): DST0 = x, DST1 = cos32, DST2 = sin32, DST3 = scratch.
//   out_even = x_even * cos_even - x_odd * sin_even
//   out_odd  = x_odd  * cos_odd  + x_even * sin_odd
inline void rope_pairs_live4() {
    constexpr int evens[2] = {0, 8};
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        const int e = evens[i];
        const int o = e + 1;
        vFloat xe = dst_reg[e];
        vFloat xo = dst_reg[o];
        dst_reg[e] = xe * vFloat(dst_reg[32 + e]);
        dst_reg[o] = xo * vFloat(dst_reg[32 + o]);
        dst_reg[96 + e] = xo * vFloat(dst_reg[64 + e]);
        dst_reg[96 + o] = xe * vFloat(dst_reg[64 + o]);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        const int e = evens[i];
        const int o = e + 1;
        dst_reg[e] = vFloat(dst_reg[e]) - vFloat(dst_reg[96 + e]);
        dst_reg[o] = vFloat(dst_reg[o]) + vFloat(dst_reg[96 + o]);
    }
}

// Adjacent-pair RoPE on all 32 rows.
inline void rope_pairs_all() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 2
        for (int half = 0; half < 16; half += 8) {
#pragma GCC unroll 4
            for (int g = 0; g < 8; g += 2) {
                const int e = pair + half + g;
                const int o = e + 1;
                vFloat xe = dst_reg[e];
                vFloat xo = dst_reg[o];
                dst_reg[e] = xe * vFloat(dst_reg[32 + e]);
                dst_reg[o] = xo * vFloat(dst_reg[32 + o]);
                dst_reg[96 + e] = xo * vFloat(dst_reg[64 + e]);
                dst_reg[96 + o] = xe * vFloat(dst_reg[64 + o]);
            }
        }
    }
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 2
        for (int half = 0; half < 16; half += 8) {
#pragma GCC unroll 4
            for (int g = 0; g < 8; g += 2) {
                const int e = pair + half + g;
                const int o = e + 1;
                dst_reg[e] = vFloat(dst_reg[e]) - vFloat(dst_reg[96 + e]);
                dst_reg[o] = vFloat(dst_reg[o]) + vFloat(dst_reg[96 + o]);
            }
        }
    }
}

}  // namespace ttiom_qsa_prep
#endif

namespace {

uint32_t srca = CB_X;

inline void copy(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (srca != cb) {
        reconfig_data_format_srca(srca, cb);
        srca = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

}  // namespace

void kernel_main() {
    cb_wait_front(CB_CTRL, 1);
    const uint32_t m_live = read_tile_value(CB_CTRL, 0, 0);
    cb_pop_front(CB_CTRL, 1);

    const bool live_fast = (m_live >= 1U && m_live <= 4U);
    compute_kernel_hw_startup(CB_X, CB_SCALE);

    // 1. RMSNorm statistic: exact block_norm G = 256 (chunks = 4, Kc = 2) reduction -> CB_SCALE.
    {
        DeviceZoneScopedN("qp_c_scale");
        cb_wait_front(CB_X, HEAD_TILES);
        cb_reserve_back(CB_SCALE, 1);
        pack_reconfig_data_format(CB_SCALE);
        tile_regs_acquire();
        copy_init(CB_X);
        copy_tile(CB_X, 0, 0);
        copy_tile(CB_X, 1, 1);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if (live_fast) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::sum_sq_chunk0_live4, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::sum_sq_chunk0_all, 0, VectorMode::None)));
        }
        for (uint32_t c = 1; c < 4U; ++c) {
            copy_init(CB_X);
            copy_tile(CB_X, 2U * c, 1);
            copy_tile(CB_X, 2U * c + 1U, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (live_fast) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::sum_sq_accum_live4, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::sum_sq_accum_all, 0, VectorMode::None)));
            }
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_256_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_SCALE);
        tile_regs_release();
        cb_push_back(CB_SCALE, 1);
    }

    // 2. Normalize tiles 0..7, applying FP32 hi+lo partial RoPE on tiles 6..7, optional BF16 cast for K.
    {
        DeviceZoneScopedN("qp_c_norm_rope");
        cb_wait_front(CB_SCALE, 1);
        cb_wait_front(CB_W, HEAD_TILES);
        pack_reconfig_data_format(CB_OUT);

        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            if (k == ROPE_START_TILE) {
                cb_wait_front(CB_COS_HI, 2);
                cb_wait_front(CB_COS_LO, 2);
                cb_wait_front(CB_SIN_HI, 2);
                cb_wait_front(CB_SIN_LO, 2);
            }
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            copy(CB_X, k, 0);
            copy(CB_SCALE, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            copy(CB_W, k, 1);
            if (live_fast) {
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH(
                    (_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::add_one_and_mul_live4, 0, VectorMode::None)));
            } else {
                binop_with_scalar_tile_init();
                add_unary_tile(1, 0x3F800000U);  // 1.0f
                sfpu_mul_bcast_row_init();
                sfpu_mul_bcast_row(0, 1);
            }

            if (k >= ROPE_START_TILE) {
                const uint32_t rt = k - ROPE_START_TILE;
                copy(CB_COS_HI, rt, 1);
                copy(CB_COS_LO, rt, 2);
                if (live_fast) {
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::add_live4_12, 0, VectorMode::None)));
                } else {
                    add_binary_tile_init();
                    add_binary_tile(1, 2, 1);
                }
                copy(CB_SIN_HI, rt, 2);
                copy(CB_SIN_LO, rt, 3);
                if (live_fast) {
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::add_live4_23, 0, VectorMode::None)));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::rope_pairs_live4, 0, VectorMode::None)));
                } else {
                    add_binary_tile_init();
                    add_binary_tile(2, 3, 2);
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_prep::rope_pairs_all, 0, VectorMode::None)));
                }
            }

            if constexpr (CAST_BF16) {
                typecast_tile_init<f32, bf16>();
                typecast_tile<f32, bf16>(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }

        cb_pop_front(CB_COS_HI, 2);
        cb_pop_front(CB_COS_LO, 2);
        cb_pop_front(CB_SIN_HI, 2);
        cb_pop_front(CB_SIN_LO, 2);
        cb_pop_front(CB_W, HEAD_TILES);
        cb_pop_front(CB_SCALE, 1);
        cb_pop_front(CB_X, HEAD_TILES);
    }
}
