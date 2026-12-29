// SPDX-License-Identifier: Apache-2.0
// TRISC compute kernel for fused gr_chunk_read (BlockNorm + GrDown + GrUpMix):
//   Stage 1 (BlockNorm): deterministic row_sum tree over 16 tiles, 4-core stream reduction + rsqrt +
//     full-tile scale broadcast, elementwise (x * scale) * w' into CB_XN and CB_XN_MIX.
//   Stage 2 (GrDown): ct_dim=4 N-batched split-K matmul + fixed cid=0..15 FP32 reduction + SiLU / 2*sigmoid.
//   Stage 3 (GrUpMix): ct_dim=4 act @ w_up + sigmoid -> local (g * xn_mix) -> 4-stream combine (0.25 * sum_{s=0..3})
//     -> CB_OUT_FP32 / CB_OUT_BF16.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_gr_chunk_read {

using sfpi::dst_reg;
using sfpi::vFloat;

// Deterministic per-row sum of 32 values into column 0 (matching block_norm's row_sum tree).
inline void row_sum() {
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

[[gnu::noipa]] inline void square_sum_4_rows(int rows) {
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat d0_0 = dst_reg[0];
        vFloat d0_1 = dst_reg[1];
        vFloat a0 = d0_0 * d0_0;
        vFloat a1 = d0_1 * d0_1;
        vFloat d1_0 = dst_reg[32];
        vFloat d1_1 = dst_reg[33];
        a0 = a0 + d1_0 * d1_0;
        a1 = a1 + d1_1 * d1_1;
        vFloat d2_0 = dst_reg[64];
        vFloat d2_1 = dst_reg[65];
        a0 = a0 + d2_0 * d2_0;
        a1 = a1 + d2_1 * d2_1;
        vFloat d3_0 = dst_reg[96];
        vFloat d3_1 = dst_reg[97];
        dst_reg[0] = a0 + d3_0 * d3_0;
        dst_reg[1] = a1 + d3_1 * d3_1;
        dst_reg += 2;
    }
}

[[gnu::noipa]] inline void square_acc_batch3(int rows) {
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat a0 = dst_reg[0];
        vFloat a1 = dst_reg[1];
        vFloat d1_0 = dst_reg[32];
        vFloat d1_1 = dst_reg[33];
        a0 = a0 + d1_0 * d1_0;
        a1 = a1 + d1_1 * d1_1;
        vFloat d2_0 = dst_reg[64];
        vFloat d2_1 = dst_reg[65];
        a0 = a0 + d2_0 * d2_0;
        a1 = a1 + d2_1 * d2_1;
        vFloat d3_0 = dst_reg[96];
        vFloat d3_1 = dst_reg[97];
        dst_reg[0] = a0 + d3_0 * d3_0;
        dst_reg[1] = a1 + d3_1 * d3_1;
        dst_reg += 2;
    }
}

[[gnu::noipa]] inline void mul_scale_weight_rows(int rows) {
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat a0 = vFloat(dst_reg[0]) * vFloat(dst_reg[32]);
        vFloat a1 = vFloat(dst_reg[1]) * vFloat(dst_reg[33]);
        dst_reg[0] = a0 * vFloat(dst_reg[64]);
        dst_reg[1] = a1 * vFloat(dst_reg[65]);
        dst_reg += 2;
    }
}

[[gnu::noipa]] inline void mul_scale_weight_rows_d3(int rows) {
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat a0 = vFloat(dst_reg[96]) * vFloat(dst_reg[32]);
        vFloat a1 = vFloat(dst_reg[97]) * vFloat(dst_reg[33]);
        dst_reg[96] = a0 * vFloat(dst_reg[64]);
        dst_reg[97] = a1 * vFloat(dst_reg[65]);
        dst_reg += 2;
    }
}

// Fast accurate FP32 exp(val) (~7.5e-6 max rel err, ~1.2e-6 sigmoid rel_l2):
// Moroz exp_21f range reduction + constrained degree-4 Chebyshev polynomial (c0 = 1.0f exact so p in [1, 2),
// c1..c3 hoisted in 3 LRegs, BF16-exact c4 in a single SFPLOADI).
sfpi_inline vFloat exp_deg4_fp32(vFloat val, vFloat c1, vFloat c2, vFloat c3) {
    constexpr float c4 = 2.576123894e-30f;  // 0x0e510000 (bf16-exact)
    vFloat xlog2 = sfpi::clamp(val * sfpi::vConstFloatPrgm1 + 127.0f, 0.0f, 254.0f);
    vFloat z = sfpi::as<vFloat>(ckernel::sfpu::_float_to_int32_for_exp_21f_(xlog2));
    sfpi::vInt exp_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag frac_part = sfpi::exman(z);
    vFloat frac = sfpi::convert<vFloat>(frac_part, sfpi::RoundMode::Nearest);
    vFloat p = c4 * frac + c3;
    p = p * frac + c2;
    p = p * frac + c1;
    p = p * frac + 1.0f;
    return sfpi::setexp(p, exp_part);
}

[[gnu::noipa]] inline void sigmoid_mul_pair_rows(int rows) {
    // Fused Dest 0 = sigmoid(Dest 0) * Dest 2; Dest 1 = sigmoid(Dest 1) * Dest 3.
    // Hoists c1..c3 in 3 LRegs (c0 = 1.0f hardware constant) and interleaves exp_deg4 +
    // 1-iter NR reciprocal + mul across tile 0 & 1 to hide 2-cycle SFPU pipeline latency.
    constexpr float c4 = 2.576123894e-30f;  // 0x0e510000 (bf16-exact)
    vFloat c1 = 8.262803603e-08f;
    vFloat c2 = 3.419746152e-15f;
    vFloat c3 = 9.054981871e-23f;
#pragma GCC unroll 8
    for (int r = 0; r < rows; ++r) {
        vFloat x0 = sfpi::clamp(-vFloat(dst_reg[0]) * sfpi::vConstFloatPrgm1 + 127.0f, 0.0f, 254.0f);
        vFloat x1 = sfpi::clamp(-vFloat(dst_reg[32]) * sfpi::vConstFloatPrgm1 + 127.0f, 0.0f, 254.0f);
        vFloat z0 = sfpi::as<vFloat>(ckernel::sfpu::_float_to_int32_for_exp_21f_(x0));
        vFloat z1 = sfpi::as<vFloat>(ckernel::sfpu::_float_to_int32_for_exp_21f_(x1));
        sfpi::vInt e0 = sfpi::exexp(z0, sfpi::ExponentMode::Biased);
        sfpi::vInt e1 = sfpi::exexp(z1, sfpi::ExponentMode::Biased);
        dst_reg[0] = e0;
        dst_reg[32] = e1;
        vFloat f0 = sfpi::convert<vFloat>(sfpi::exman(z0), sfpi::RoundMode::Nearest);
        vFloat f1 = sfpi::convert<vFloat>(sfpi::exman(z1), sfpi::RoundMode::Nearest);
        vFloat p0 = c4 * f0 + c3;
        vFloat p1 = c4 * f1 + c3;
        p0 = p0 * f0 + c2;
        p1 = p1 * f1 + c2;
        p0 = p0 * f0 + c1;
        p1 = p1 * f1 + c1;
        p0 = p0 * f0 + 1.0f;
        p1 = p1 * f1 + 1.0f;
        sfpi::vInt e0_r = dst_reg[0];
        sfpi::vInt e1_r = dst_reg[32];
        vFloat d0 = 1.0f + sfpi::setexp(p0, e0_r);
        vFloat d1 = 1.0f + sfpi::setexp(p1, e1_r);
        vFloat y0 = sfpi::approx_recip(d0);
        vFloat y1 = sfpi::approx_recip(d1);
        vFloat t0 = d0 * y0 - sfpi::vConstFloatPrgm0;
        vFloat t1 = d1 * y1 - sfpi::vConstFloatPrgm0;
        vFloat g0 = y0 * -t0 - 0.0f;
        vFloat g1 = y1 * -t1 - 0.0f;
        dst_reg[0] = g0 * vFloat(dst_reg[64]);
        dst_reg[32] = g1 * vFloat(dst_reg[96]);
        dst_reg++;
    }
}

[[gnu::noipa]] inline void silu_deg4_rows(int rows) {
    // Fast accurate FP32 SiLU: x * sigmoid(x) using constrained degree-4 exp + branchless 1-iter NR reciprocal.
    vFloat c1 = 8.262803603e-08f;
    vFloat c2 = 3.419746152e-15f;
    vFloat c3 = 9.054981871e-23f;
#pragma GCC unroll 8
    for (int r = 0; r < rows; ++r) {
        vFloat x = dst_reg[0];
        vFloat e = exp_deg4_fp32(-x, c1, c2, c3);
        vFloat g = ckernel::sfpu::sfpu_reciprocal_iter<1, true>(1.0f + e);
        dst_reg[0] = x * g;
        dst_reg++;
    }
}

[[gnu::noipa]] inline void add_batch2_d1(int rows) {
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat s0 = vFloat(dst_reg[32]) + vFloat(dst_reg[64]);
        vFloat s1 = vFloat(dst_reg[33]) + vFloat(dst_reg[65]);
        dst_reg[32] = s0 + vFloat(dst_reg[96]);
        dst_reg[33] = s1 + vFloat(dst_reg[97]);
        dst_reg += 2;
    }
}

[[gnu::noipa]] inline void add_d2_quarter_d1(int rows) {
    const vFloat q = 0.25f;
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat s0 = vFloat(dst_reg[32]) + vFloat(dst_reg[64]);
        vFloat s1 = vFloat(dst_reg[33]) + vFloat(dst_reg[65]);
        dst_reg[32] = s0 * q;
        dst_reg[33] = s1 * q;
        dst_reg += 2;
    }
}

template <uint32_t EPS_BITS_T>
[[gnu::noipa]] inline void add_batch3_norm_var(int rows) {
    const vFloat inv = 1.0f / 2048.0f;
    const vFloat eps = __builtin_bit_cast(float, EPS_BITS_T);
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat s0 = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
        vFloat s1 = vFloat(dst_reg[1]) + vFloat(dst_reg[33]);
        s0 = s0 + vFloat(dst_reg[64]);
        s1 = s1 + vFloat(dst_reg[65]);
        s0 = s0 + vFloat(dst_reg[96]);
        s1 = s1 + vFloat(dst_reg[97]);
        dst_reg[0] = s0 * inv + eps;
        dst_reg[1] = s1 * inv + eps;
        dst_reg += 2;
    }
}

[[gnu::noipa]] inline void add_batch3(int rows) {
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat s0 = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
        vFloat s1 = vFloat(dst_reg[1]) + vFloat(dst_reg[33]);
        s0 = s0 + vFloat(dst_reg[64]);
        s1 = s1 + vFloat(dst_reg[65]);
        dst_reg[0] = s0 + vFloat(dst_reg[96]);
        dst_reg[1] = s1 + vFloat(dst_reg[97]);
        dst_reg += 2;
    }
}

[[gnu::noipa]] inline void add_batch3_quarter(int rows) {
    const vFloat q = 0.25f;
#pragma GCC unroll 4
    for (int r = 0; r < rows; r += 2) {
        vFloat s0 = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
        vFloat s1 = vFloat(dst_reg[1]) + vFloat(dst_reg[33]);
        s0 = s0 + vFloat(dst_reg[64]);
        s1 = s1 + vFloat(dst_reg[65]);
        s0 = s0 + vFloat(dst_reg[96]);
        s1 = s1 + vFloat(dst_reg[97]);
        dst_reg[0] = s0 * q;
        dst_reg[1] = s1 * q;
        dst_reg += 2;
    }
}

}  // namespace ttiom_gr_chunk_read
#endif

namespace {

[[gnu::noipa]] void do_matmul_init_shape(uint32_t in0, uint32_t in1, uint32_t ct_dim, uint32_t in1_stride) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init_impl(0, ct_dim, 1, in1_stride, 16, 16, 4, 4, false, false)));
    MATH((llk_math_matmul_init_impl<MATH_FIDELITY, 0>(32, 32, 32, 32, false, 0, ct_dim, 1)));
    if (ct_dim > 1U) {
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(in1, in1_stride)));
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_STREAMS = get_compile_time_arg_val(0);
    constexpr uint32_t CB_NORM_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_NORM_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_NORM_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_NORM_S = get_compile_time_arg_val(4);
    constexpr uint32_t CB_NORM_SCALE = get_compile_time_arg_val(5);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(6);
    constexpr uint32_t CB_XN_MIX = get_compile_time_arg_val(7);
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(8);
    constexpr uint32_t CB_DOWN_PART = get_compile_time_arg_val(9);
    constexpr uint32_t CB_DOWN_RECV = get_compile_time_arg_val(10);
    constexpr uint32_t CB_DOWN_OUT = get_compile_time_arg_val(11);
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(12);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(13);
    constexpr uint32_t CB_UP_PART = get_compile_time_arg_val(14);
    constexpr uint32_t CB_UP_RECV = get_compile_time_arg_val(15);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(16);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(17);
    constexpr uint32_t NT_DOWN = get_compile_time_arg_val(18);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(19);
    constexpr uint32_t EMIT_FP32 = get_compile_time_arg_val(20);
    constexpr uint32_t EMIT_BF16 = get_compile_time_arg_val(21);
    constexpr uint32_t CB_Q8_SCALE = get_compile_time_arg_val(22);
    constexpr uint32_t CB_NORM_W_RAW = get_compile_time_arg_val(23);
    (void)CB_Q8_SCALE;

    constexpr uint32_t TILES_PER_CORE = 16;
    constexpr uint32_t UP_KT = 8;
    constexpr uint32_t TOTAL_DOWN_TILES = NT_DOWN * TILES_PER_CORE;
    constexpr uint32_t TOTAL_UP_TILES = TILES_PER_CORE * UP_KT;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t m_count = get_arg_val<uint32_t>(1);
    const bool is_norm_reducer = (cid % 4U == 0U);
    const uint32_t reduce_n = cid;

    compute_kernel_hw_startup(CB_STREAMS, CB_NORM_PART);

    // One-time broadcast of norm_weight row 0 (arriving in 4-tile batches in CB_NORM_W_RAW) -> CB_NORM_W.
    // Batch 2 tiles per acquire to halve handshake overhead.
    cb_reserve_back(CB_NORM_W, TILES_PER_CORE);
    reconfig_data_format_srca(CB_NORM_W_RAW);
    copy_init(CB_NORM_W_RAW);
    pack_reconfig_data_format(CB_NORM_W);
    for (uint32_t b0 = 0; b0 < TILES_PER_CORE; b0 += 4U) {
        cb_wait_front(CB_NORM_W_RAW, 4U);
        for (uint32_t b = 0; b < 4U; b += 2U) {
            tile_regs_acquire();
            copy_tile(CB_NORM_W_RAW, b, 2);
            copy_tile(CB_NORM_W_RAW, b + 1U, 3);
            fill_tile_init();
            fill_tile(0, 1.0f);
            fill_tile(1, 1.0f);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(0, 2);
            sfpu_mul_bcast_row(1, 3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_NORM_W);
            pack_tile(1, CB_NORM_W);
            tile_regs_release();
        }
        cb_pop_front(CB_NORM_W_RAW, 4U);
    }
    cb_push_back(CB_NORM_W, TILES_PER_CORE);
    cb_wait_front(CB_NORM_W, TILES_PER_CORE);

    DeviceZoneScopedN("gr_chunk_compute");
    for (uint32_t m = 0; m < m_count; ++m) {
        // ---- Stage 1: BlockNorm ----
        cb_wait_front(CB_STREAMS, TILES_PER_CORE);
        reconfig_data_format_srca(CB_STREAMS);
        copy_init(CB_STREAMS);
        pack_reconfig_data_format(CB_NORM_PART);

        // 1a. Local sum of squares (4-tile initial + 4 x 3-tile batched SFPU) + deterministic row_sum tree.
        cb_reserve_back(CB_NORM_PART, 1);
        tile_regs_acquire();
        copy_tile(CB_STREAMS, 0, 0);
        copy_tile(CB_STREAMS, 1, 1);
        copy_tile(CB_STREAMS, 2, 2);
        copy_tile(CB_STREAMS, 3, 3);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::square_sum_4_rows, 0, VectorMode::RC, 8)));
        for (uint32_t k = 4; k < TILES_PER_CORE; k += 3U) {
            copy_tile(CB_STREAMS, k, 1);
            copy_tile(CB_STREAMS, k + 1U, 2);
            copy_tile(CB_STREAMS, k + 2U, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::square_acc_batch3, 0, VectorMode::RC, 8)));
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::row_sum, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_NORM_PART);
        tile_regs_release();
        cb_push_back(CB_NORM_PART, 1);

        // 1b. Stream reducer (cid % 4 == 0): sum 4 partials in fixed c = 0..3 order, * 1/2048 + eps, rsqrt,
        // and broadcast col 0 across all 32 columns ONCE so all 4 stream cores use pure elementwise mul.
        if (is_norm_reducer) {
            cb_wait_front(CB_NORM_RECV, 4);
            cb_reserve_back(CB_NORM_S, 1);
            tile_regs_acquire();
            copy_tile(CB_NORM_RECV, 0, 0);
            copy_tile(CB_NORM_RECV, 1, 1);
            copy_tile(CB_NORM_RECV, 2, 2);
            copy_tile(CB_NORM_RECV, 3, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_chunk_read::add_batch3_norm_var<EPS_BITS>, 0, VectorMode::C, 8)));
            rsqrt_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::calculate_rsqrt<false, 8, DST_ACCUM_MODE, false>, 0, VectorMode::C)));
            fill_tile_init();
            fill_tile(1, 1.0f);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1, CB_NORM_S);
            tile_regs_release();
            cb_pop_front(CB_NORM_RECV, 4);
            cb_push_back(CB_NORM_S, 1);
        }

        // 1c. Normalize 16 tiles into CB_XN (Default) and CB_XN_MIX (UnpackToDestFp32).
        // Batch 2 tiles per acquire, reusing CB_NORM_SCALE in Dest 1 across both tiles.
        cb_wait_front(CB_NORM_SCALE, 1);
        cb_reserve_back(CB_XN, TILES_PER_CORE);
        cb_reserve_back(CB_XN_MIX, TILES_PER_CORE);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        for (uint32_t k = 0; k < TILES_PER_CORE; k += 2U) {
            tile_regs_acquire();
            copy_tile(CB_NORM_SCALE, 0, 1);
            copy_tile(CB_STREAMS, k, 0);
            copy_tile(CB_NORM_W, k, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_chunk_read::mul_scale_weight_rows, 0, VectorMode::RC, 8)));
            copy_tile(CB_STREAMS, k + 1U, 3);
            copy_tile(CB_NORM_W, k + 1U, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_chunk_read::mul_scale_weight_rows_d3, 0, VectorMode::RC, 8)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XN);
            pack_tile(3, CB_XN);
            tile_regs_release();
        }
        cb_pop_front(CB_STREAMS, TILES_PER_CORE);
        cb_pop_front(CB_NORM_SCALE, 1);
        cb_push_back(CB_XN, TILES_PER_CORE);
        cb_push_back(CB_XN_MIX, TILES_PER_CORE);

        // ---- Stage 2: GrDown ----
        if (m == 0U) {
            cb_wait_front(CB_W_DOWN, TOTAL_DOWN_TILES);
        }
        cb_wait_front(CB_XN, TILES_PER_CORE);
        pack_reconfig_data_format(CB_DOWN_PART);

#ifdef GR_DOWN_Q8
        {
            using namespace ttiom::ops::q8_code_matmul_kernel_detail;
            for (uint32_t n = 0; n < NT_DOWN; ++n) {
                cb_wait_front(CB_Q8_SCALE, TILES_PER_CORE);
                tile_regs_acquire();
                clear_dst_tile(2);
                const uint32_t w_base = n * TILES_PER_CORE;
                for (uint32_t k = 0; k < TILES_PER_CORE; ++k) {
                    clear_dst_tile(0);
                    reconfig_data_format(CB_W_DOWN, CB_XN);
                    matmul_init(CB_XN, CB_W_DOWN, 0);
                    matmul_tiles(CB_XN, CB_W_DOWN, k, w_base + k, 0);
                    reconfig_data_format_srca(CB_W_DOWN, CB_Q8_SCALE);
                    copy_init(CB_Q8_SCALE);
                    copy_tile(CB_Q8_SCALE, k, 1);
                    apply_scale_accumulate(2, 0, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                // Keep CB_DOWN_PART 4-tile aligned across m when NT_DOWN == 9 (2 x 4-tile ring).
                const uint32_t push_tiles = (n == 8U) ? 4U : 1U;
                cb_reserve_back(CB_DOWN_PART, push_tiles);
                pack_reconfig_data_format(CB_DOWN_PART);
                pack_tile(2, CB_DOWN_PART);
                tile_regs_release();
                cb_push_back(CB_DOWN_PART, push_tiles);
                cb_pop_front(CB_Q8_SCALE, TILES_PER_CORE);
            }
        }
#else
        reconfig_data_format(CB_W_DOWN, CB_XN);
        do_matmul_init_shape(CB_XN, CB_W_DOWN, 4U, TILES_PER_CORE);
        for (uint32_t n0 = 0; n0 < 8U; n0 += 4U) {
            tile_regs_acquire();
            const uint32_t w_n0 = n0 * TILES_PER_CORE;
            for (uint32_t k = 0; k < TILES_PER_CORE; ++k) {
                UNPACK((llk_unpack_AB_matmul(CB_XN, CB_W_DOWN, k, w_n0 + k, 4, 1, TILES_PER_CORE)));
                MATH((llk_math_matmul<MATH_FIDELITY, 0>(0, 4, 1)));
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_DOWN_PART, 4);
            pack_tile(0, CB_DOWN_PART);
            pack_tile(1, CB_DOWN_PART);
            pack_tile(2, CB_DOWN_PART);
            pack_tile(3, CB_DOWN_PART);
            tile_regs_release();
            cb_push_back(CB_DOWN_PART, 4);
        }
        if constexpr (NT_DOWN > 8U) {
            UNPACK((llk_unpack_AB_matmul_init_impl(0, 1, 1, 1, 16, 16, 4, 4, false, false)));
            MATH((llk_math_matmul_init_impl<MATH_FIDELITY, 0>(32, 32, 32, 32, false, 0, 1, 1)));
            tile_regs_acquire();
            const uint32_t w_n8 = 8U * TILES_PER_CORE;
            for (uint32_t k = 0; k < TILES_PER_CORE; ++k) {
                UNPACK((llk_unpack_AB_matmul(CB_XN, CB_W_DOWN, k, w_n8 + k, 1, 1, 1)));
                MATH((llk_math_matmul<MATH_FIDELITY, 0>(0, 1, 1)));
            }
            tile_regs_commit();
            tile_regs_wait();
            // Reserve/push a full 4-tile slot (packing tile 0) so CB_DOWN_PART stays 4-tile aligned on every m.
            cb_reserve_back(CB_DOWN_PART, 4);
            pack_tile(0, CB_DOWN_PART);
            tile_regs_release();
            cb_push_back(CB_DOWN_PART, 4);
        }
#endif
        // Keep aliased CB_XN / CB_XN_MIX live until Stage 3 finishes.

        if (reduce_n < NT_DOWN) {
            cb_wait_front(CB_DOWN_RECV, 16);
            cb_reserve_back(CB_DOWN_OUT, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_DOWN_RECV);
            copy_init(CB_DOWN_RECV);
            copy_tile(CB_DOWN_RECV, 0, 0);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            for (uint32_t c = 1; c < 16U; c += 3U) {
                copy_tile(CB_DOWN_RECV, c, 1);
                copy_tile(CB_DOWN_RECV, c + 1, 2);
                copy_tile(CB_DOWN_RECV, c + 2, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::add_batch3, 0, VectorMode::RC, 8)));
            }
            if (reduce_n < 8U) {
                sigmoid_tile_init<false>();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::silu_deg4_rows, 0, VectorMode::RC, 8)));
            } else {
                sigmoid_tile_init<false>();
                sigmoid_tile<VectorMode::RC, false>(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x40000000U);  // 2.0f
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_DOWN_OUT);
            tile_regs_release();
            // Pop CB_DOWN_RECV before pushing CB_DOWN_OUT so BRISC can release the group barrier safely.
            cb_pop_front(CB_DOWN_RECV, 16);
            cb_push_back(CB_DOWN_OUT, 1);
        }

        // ---- Stage 3: GrUpMix + local (g * xn_mix) + 4-stream reduce ----
        if (m == 0U) {
            cb_wait_front(CB_W_UP, TOTAL_UP_TILES);
        }
        cb_wait_front(CB_ACT, UP_KT);
        cb_wait_front(CB_XN_MIX, TILES_PER_CORE);
        pack_reconfig_data_format(CB_UP_PART);

#ifdef GR_UP_Q8
        {
            using namespace ttiom::ops::q8_code_matmul_kernel_detail;
            for (uint32_t grp = 0; grp < 4U; ++grp) {
                cb_reserve_back(CB_UP_PART, 4);
                for (uint32_t pair = 0; pair < 2U; ++pair) {
                    constexpr uint32_t SCALE_BATCH = 2U * UP_KT;  // 16 tiles
                    cb_wait_front(CB_Q8_SCALE, SCALE_BATCH);
                    for (uint32_t i = 0; i < 2U; ++i) {
                        const uint32_t n_idx = grp * 4U + pair * 2U + i;
                        const uint32_t w_base = n_idx * UP_KT;
                        tile_regs_acquire();
                        clear_dst_tile(2);
                        for (uint32_t k = 0; k < UP_KT; ++k) {
                            clear_dst_tile(0);
                            reconfig_data_format(CB_W_UP, CB_ACT);
                            matmul_init(CB_ACT, CB_W_UP, 0);
                            matmul_tiles(CB_ACT, CB_W_UP, k, w_base + k, 0);
                            reconfig_data_format_srca(CB_W_UP, CB_Q8_SCALE);
                            copy_init(CB_Q8_SCALE);
                            copy_tile(CB_Q8_SCALE, i * UP_KT + k, 1);
                            apply_scale_accumulate(2, 0, 1);
                        }
                        sigmoid_tile_init<false>();
                        sigmoid_tile<VectorMode::RC, false>(2);
                        reconfig_data_format_srca(CB_XN_MIX);
                        copy_init(CB_XN_MIX);
                        copy_tile(CB_XN_MIX, n_idx, 3);
                        mul_binary_tile_init();
                        mul_binary_tile(2, 3, 2);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(2, CB_UP_PART);
                        tile_regs_release();
                    }
                    cb_pop_front(CB_Q8_SCALE, SCALE_BATCH);
                }
                cb_push_back(CB_UP_PART, 4);
            }
        }
#else
        // Fused ct_dim=2 matmul (act @ w_up) + copy xn_mix + interleaved sigmoid(g) * xn_mix -> CB_UP_PART.
        // Only reprogram Prgm0/1 when clobbered by Stage 1b/2 scalar ops (or on m == 0).
        if (m == 0U || is_norm_reducer || reduce_n == 8U) {
            sigmoid_tile_init<false>();
        }
        reconfig_data_format(CB_W_UP, CB_ACT);
        do_matmul_init_shape(CB_ACT, CB_W_UP, 2U, UP_KT);
        // Streams 4-tile scatter groups to BRISC immediately so NoC scatter overlaps with compute.
        for (uint32_t grp = 0; grp < 4U; ++grp) {
            cb_reserve_back(CB_UP_PART, 4);
            for (uint32_t pair = 0; pair < 2U; ++pair) {
                const uint32_t idx = grp * 4U + pair * 2U;
                const uint32_t w_base = idx * UP_KT;
                tile_regs_acquire();
                if (grp > 0U || pair > 0U) {
                    reconfig_data_format_srca(CB_W_UP);
                    UNPACK((llk_unpack_AB_matmul_init_impl(0, 2, 1, UP_KT, 16, 16, 4, 4, false, false)));
                    MATH((llk_math_matmul_init_impl<MATH_FIDELITY, 0>(32, 32, 32, 32, false, 0, 2, 1)));
                    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_W_UP, UP_KT)));
                }
                for (uint32_t k = 0; k < UP_KT; ++k) {
                    UNPACK((llk_unpack_AB_matmul(CB_ACT, CB_W_UP, k, w_base + k, 2, 1, UP_KT)));
                    MATH((llk_math_matmul<MATH_FIDELITY, 0>(0, 2, 1)));
                }
                reconfig_data_format_srca(CB_XN_MIX);
                copy_init(CB_XN_MIX);
                copy_tile(CB_XN_MIX, idx, 2);
                copy_tile(CB_XN_MIX, idx + 1U, 3);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_chunk_read::sigmoid_mul_pair_rows, 0, VectorMode::RC, 8)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_UP_PART);
                pack_tile(1, CB_UP_PART);
                tile_regs_release();
            }
            cb_push_back(CB_UP_PART, 4);
        }
#endif
        cb_pop_front(CB_ACT, UP_KT);
        cb_pop_front(CB_XN, TILES_PER_CORE);
        cb_pop_front(CB_XN_MIX, TILES_PER_CORE);

        // Stage 3 Phase 2: 4-stream combine in fixed s = 0..3 order -> 0.25 * sum -> CB_OUT_FP32 / CB_OUT_BF16.
        cb_wait_front(CB_UP_RECV, 16);
        if constexpr (EMIT_FP32 != 0) {
            cb_reserve_back(CB_OUT_FP32, 4);
        }
        if constexpr (EMIT_BF16 != 0) {
            cb_reserve_back(CB_OUT_BF16, 4);
        }
        reconfig_data_format_srca(CB_UP_RECV);
        copy_init(CB_UP_RECV);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        // Batch 2 output tiles per acquire to halve pack_reconfig_data_format and acquire overhead.
        for (uint32_t lu = 0; lu < 4U; lu += 2U) {
            tile_regs_acquire();
            copy_tile(CB_UP_RECV, 0 * 4U + lu, 0);
            copy_tile(CB_UP_RECV, 1 * 4U + lu, 1);
            copy_tile(CB_UP_RECV, 2 * 4U + lu, 2);
            copy_tile(CB_UP_RECV, 3 * 4U + lu, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::add_batch3_quarter, 0, VectorMode::RC, 8)));
            copy_tile(CB_UP_RECV, 0 * 4U + lu + 1U, 1);
            copy_tile(CB_UP_RECV, 1 * 4U + lu + 1U, 2);
            copy_tile(CB_UP_RECV, 2 * 4U + lu + 1U, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::add_batch2_d1, 0, VectorMode::RC, 8)));
            copy_tile(CB_UP_RECV, 3 * 4U + lu + 1U, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_chunk_read::add_d2_quarter_d1, 0, VectorMode::RC, 8)));
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (EMIT_FP32 != 0) {
                pack_reconfig_data_format(CB_OUT_FP32);
                pack_tile(0, CB_OUT_FP32);
                pack_tile(1, CB_OUT_FP32);
            }
            if constexpr (EMIT_BF16 != 0) {
                pack_reconfig_data_format(CB_OUT_BF16);
                pack_tile(0, CB_OUT_BF16);
                pack_tile(1, CB_OUT_BF16);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_UP_RECV, 16);
        if constexpr (EMIT_FP32 != 0) {
            cb_push_back(CB_OUT_FP32, 4);
        }
        if constexpr (EMIT_BF16 != 0) {
            cb_push_back(CB_OUT_BF16, 4);
        }
    }

    cb_pop_front(CB_NORM_W, TILES_PER_CORE);
    cb_pop_front(CB_W_DOWN, TOTAL_DOWN_TILES);
    cb_pop_front(CB_W_UP, TOTAL_UP_TILES);
}
