// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_index_prep: TRISC compute (FP32 DST) shared by Q cores (IS_K_CORE == 0) and K core (IS_K_CORE == 1).
//   - IS_K_CORE == 1: exits immediately when closing_count == 0; otherwise computes 4-key mean
//     (((k0 + k1) + k2) + k3) * 0.25f (with optional BF16 rounding), then runs the same RMSNorm + partial RoPE +
//     BF16 rounding pipeline on the compacted closing rows.
//   - RMSNorm: exact block_norm G = 128 (chunks = 4) FP32 reduction order (per-tile square -> row_sum -> ascending
//     tile sum -> * 1/128 -> + eps -> rsqrt), then zero-centred (1 + w) scaling.
//   - Partial RoPE (last 64 dims, tiles k = 2, 3): FP32 angle = cos_hi + cos_lo / sin_hi + sin_lo, adjacent-pair
//     rotation in SFPU with separate mul/add (no FMA drift), rounded once to nearest-even BF16.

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
constexpr uint32_t CB_K_MEAN = get_compile_time_arg_val(1);
constexpr uint32_t CB_W = get_compile_time_arg_val(2);
constexpr uint32_t CB_COS_HI = get_compile_time_arg_val(3);
constexpr uint32_t CB_COS_LO = get_compile_time_arg_val(4);
constexpr uint32_t CB_SIN_HI = get_compile_time_arg_val(5);
constexpr uint32_t CB_SIN_LO = get_compile_time_arg_val(6);
constexpr uint32_t CB_SCALE = get_compile_time_arg_val(7);
constexpr uint32_t CB_CTRL = get_compile_time_arg_val(8);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(9);
constexpr bool IS_K_CORE = get_compile_time_arg_val(10) != 0;
constexpr bool ROUND_MEAN_BF16 = get_compile_time_arg_val(11) != 0;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(12);

constexpr uint32_t INV_128_BITS = 0x3C000000U;  // fp32(1.0f / 128.0f)
constexpr uint32_t QUARTER_BITS = 0x3E800000U;  // fp32(0.25f)
constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

#ifdef TRISC_MATH
namespace ttiom_qsa_index_prep {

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

// Exact block_norm G = 128 (chunks = 4) sum-of-squares on band-0 (rows 0..3):
// DST0..3 hold tiles 0..3; squares each tile without FMA, row-reduces each tile, sums ascending into DST0 col 0.
inline void sum_squares_chunks4_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) {
        const int base = t * 32;
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            const int r = base + idxs[i];
            vFloat v = dst_reg[r];
            dst_reg[r] = v * v;
        }
        vFloat s = (vFloat(dst_reg[base + 0]) + vFloat(dst_reg[base + 1])) +
                   (vFloat(dst_reg[base + 8]) + vFloat(dst_reg[base + 9]));
        dst_reg[base + 0] = butterfly8(s);
    }
    vFloat acc = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
    acc = acc + vFloat(dst_reg[64]);
    dst_reg[0] = acc + vFloat(dst_reg[96]);
}

// Exact block_norm G = 128 (chunks = 4) sum-of-squares on all 32 rows.
inline void sum_squares_chunks4_all() {
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) {
        const int base = t * 32;
#pragma GCC unroll 2
        for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
            for (int g = 0; g < 8; g += 2) {
                const int left = base + pair + g;
                const int right = base + pair + 8 + g;
                vFloat a = dst_reg[left];
                vFloat b = dst_reg[left + 1];
                vFloat c = dst_reg[right];
                vFloat d = dst_reg[right + 1];
                dst_reg[left] = a * a;
                dst_reg[left + 1] = b * b;
                dst_reg[right] = c * c;
                dst_reg[right + 1] = d * d;
                vFloat s = (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) +
                           (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
                dst_reg[left] = butterfly8(s);
            }
        }
    }
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            vFloat acc = vFloat(dst_reg[left]) + vFloat(dst_reg[32 + left]);
            acc = acc + vFloat(dst_reg[64 + left]);
            dst_reg[left] = acc + vFloat(dst_reg[96 + left]);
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
//   out_even = x_even * cos_even + (-x_odd) * sin_even
//   out_odd  = x_odd  * cos_odd  +  x_even  * sin_odd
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

// Band-0 (rows 0..3): DST0 = (((DST0 + DST1) + DST2) + DST3) * 0.25f.
inline void mean4_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
        acc = acc + vFloat(dst_reg[64 + r]);
        dst_reg[r] = acc + vFloat(dst_reg[96 + r]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(0.25f);
    }
}

}  // namespace ttiom_qsa_index_prep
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

template <uint32_t CB_SRC>
inline void run_norm_and_rope(bool live_fast) {
    // 1. RMSNorm statistic: exact block_norm G = 128 (chunks = 4) reduction -> CB_SCALE.
    {
        DeviceZoneScopedN("qip_c_scale");
        cb_wait_front(CB_SRC, 4);
        cb_reserve_back(CB_SCALE, 1);
        pack_reconfig_data_format(CB_SCALE);
        tile_regs_acquire();
        if (srca != CB_SRC) {
            reconfig_data_format_srca(srca, CB_SRC);
            srca = CB_SRC;
        }
        copy_init(CB_SRC);
        for (uint32_t k = 0; k < 4U; ++k) {
            copy_tile(CB_SRC, k, k);
        }
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if (live_fast) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_qsa_index_prep::sum_squares_chunks4_live4, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_qsa_index_prep::sum_squares_chunks4_all, 0, VectorMode::None)));
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_128_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_SCALE);
        tile_regs_release();
        cb_push_back(CB_SCALE, 1);
    }

    // 2. Normalize tiles 0..3, applying FP32 hi+lo partial RoPE on tiles 2..3, then round once to BF16.
    {
        DeviceZoneScopedN("qip_c_norm_rope");
        cb_wait_front(CB_SCALE, 1);
        cb_wait_front(CB_W, 4);
        pack_reconfig_data_format(CB_OUT);

        for (uint32_t k = 0; k < 4U; ++k) {
            if (k == 2U) {
                cb_wait_front(CB_COS_HI, 2);
                cb_wait_front(CB_COS_LO, 2);
                cb_wait_front(CB_SIN_HI, 2);
                cb_wait_front(CB_SIN_LO, 2);
            }
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            copy(CB_SRC, k, 0);
            copy(CB_SCALE, 0, 1);
            if (live_fast) {
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(0, 1);
                copy(CB_W, k, 1);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_qsa_index_prep::add_one_and_mul_live4, 0, VectorMode::None)));
            } else {
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(0, 1);
                copy(CB_W, k, 1);
                binop_with_scalar_tile_init();
                add_unary_tile(1, 0x3F800000U);  // 1.0f
                sfpu_mul_bcast_row_init();
                sfpu_mul_bcast_row(0, 1);
            }

            if (k >= 2U) {
                const uint32_t rt = k - 2U;
                copy(CB_COS_HI, rt, 1);
                copy(CB_COS_LO, rt, 2);
                if (live_fast) {
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((
                        _llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_index_prep::add_live4_12, 0, VectorMode::None)));
                } else {
                    add_binary_tile_init();
                    add_binary_tile(1, 2, 1);
                }
                copy(CB_SIN_HI, rt, 2);
                copy(CB_SIN_LO, rt, 3);
                if (live_fast) {
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((
                        _llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_index_prep::add_live4_23, 0, VectorMode::None)));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_qsa_index_prep::rope_pairs_live4, 0, VectorMode::None)));
                } else {
                    add_binary_tile_init();
                    add_binary_tile(2, 3, 2);
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_qsa_index_prep::rope_pairs_all, 0, VectorMode::None)));
                }
            }

            typecast_tile_init<f32, bf16>();
            typecast_tile<f32, bf16>(0);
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
        cb_pop_front(CB_W, 4);
        cb_pop_front(CB_SCALE, 1);
        cb_pop_front(CB_SRC, 4);
    }
}

}  // namespace

void kernel_main() {
    cb_wait_front(CB_CTRL, 1);
    const uint32_t ctrl_val = read_tile_value(CB_CTRL, 0, 0);
    cb_pop_front(CB_CTRL, 1);

    if constexpr (IS_K_CORE) {
        if (ctrl_val == 0U) {
            return;
        }
        const bool live_fast = (ctrl_val <= 4U);
        compute_kernel_hw_startup(CB_X, CB_K_MEAN);

        // 4-key mean: (((k0 + k1) + k2) + k3) * 0.25f (optional BF16 round) -> CB_K_MEAN.
        {
            DeviceZoneScopedN("qip_c_mean4");
            cb_wait_front(CB_X, 16);
            pack_reconfig_data_format(CB_K_MEAN);
            for (uint32_t t = 0; t < 4U; ++t) {
                cb_reserve_back(CB_K_MEAN, 1);
                tile_regs_acquire();
                if (srca != CB_X) {
                    reconfig_data_format_srca(srca, CB_X);
                    srca = CB_X;
                }
                copy_init(CB_X);
                for (uint32_t j = 0; j < 4U; ++j) {
                    copy_tile(CB_X, 4U * t + j, j);
                }
                if (live_fast) {
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH(
                        (_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_index_prep::mean4_live4, 0, VectorMode::None)));
                } else {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    add_binary_tile(0, 2, 0);
                    add_binary_tile(0, 3, 0);
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, QUARTER_BITS);
                }
                if constexpr (ROUND_MEAN_BF16) {
                    typecast_tile_init<f32, bf16>();
                    typecast_tile<f32, bf16>(0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_K_MEAN);
                tile_regs_release();
                cb_push_back(CB_K_MEAN, 1);
            }
            cb_pop_front(CB_X, 16);
        }

        run_norm_and_rope<CB_K_MEAN>(live_fast);
    } else {
        const bool live_fast = (ctrl_val >= 1U && ctrl_val <= 4U);
        compute_kernel_hw_startup(CB_X, CB_SCALE);
        run_norm_and_rope<CB_X>(live_fast);
    }
}
