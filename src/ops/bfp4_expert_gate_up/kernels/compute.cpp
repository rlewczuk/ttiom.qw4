// SPDX-License-Identifier: Apache-2.0

// bfp4_expert_gate_up compute (TRISC):
//   Paired native Bfp4_b matmul (gate -> dst 0, up -> dst 1, fp32_dest_acc_en = true, ascending K-tile order)
//   with routing weight unpacked via UnpackToDestFp32 into dst 2, followed by single-pass FP32 SFPU
//   SwiGLU * routing weight (canonical +0.0f when w == 0.0f) and single BF16 pack to cb_out.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_bfp4_expert_gate_up {

using sfpi::dst_reg;
using sfpi::vFloat;

// Single-pass accurate FP32 SwiGLU * w on rows 0..3 (Face 0 rows 0,1 and Face 1 rows 8,9),
// zeroing all remaining rows 4..31 in dst 0. Matches ckernel_sfpu_silu.h LReg budget: only
// neg_ln2_hi and p0 stay live across _sfpu_sigmoid_prgm_<true>, while u and w load afterward.
template <uint32_t LIMIT_BITS>
inline void swiglu_mul_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        const int w_idx = r & ~8;
        vFloat g = dst_reg[r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            g = sfpi::min(g, limit);
        }
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            u = sfpi::clamp(u, -limit, limit);
        }
        vFloat w = dst_reg[64 + w_idx];
        vFloat h = (g * s * u) * w;
        v_if(w == 0.0f) { h = 0.0f; }
        v_endif;
        dst_reg[r] = h;
    }
    const vFloat zero = 0.0f;
    for (int r = 2; r < 8; ++r) {
        dst_reg[r] = zero;
    }
    for (int r = 10; r < 16; ++r) {
        dst_reg[r] = zero;
    }
    for (int r = 16; r < 32; ++r) {
        dst_reg[r] = zero;
    }
}

// Single-pass accurate FP32 SwiGLU * w on rows 0..15 (Face 0 and Face 1), zeroing rows 16..31.
template <uint32_t LIMIT_BITS>
inline void swiglu_mul_live16() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < 16; ++r) {
        const int w_idx = r & ~8;
        vFloat g = dst_reg[r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            g = sfpi::min(g, limit);
        }
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            u = sfpi::clamp(u, -limit, limit);
        }
        vFloat w = dst_reg[64 + w_idx];
        vFloat h = (g * s * u) * w;
        v_if(w == 0.0f) { h = 0.0f; }
        v_endif;
        dst_reg[r] = h;
    }
    const vFloat zero = 0.0f;
    for (int r = 16; r < 32; ++r) {
        dst_reg[r] = zero;
    }
}

// Full-tile (all 32 rows) accurate FP32 SwiGLU * w in dst 0.
template <uint32_t LIMIT_BITS>
inline void swiglu_mul_full() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < 32; ++r) {
        const int w_idx = r & ~8;
        vFloat g = dst_reg[r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            g = sfpi::min(g, limit);
        }
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            u = sfpi::clamp(u, -limit, limit);
        }
        vFloat w = dst_reg[64 + w_idx];
        vFloat h = (g * s * u) * w;
        v_if(w == 0.0f) { h = 0.0f; }
        v_endif;
        dst_reg[r] = h;
    }
}

}  // namespace ttiom_bfp4_expert_gate_up
#endif

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_GATE = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(2);
    constexpr uint32_t CB_WGT_TILE = get_compile_time_arg_val(3);
    constexpr uint32_t CB_META = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(5);
    constexpr uint32_t KT = get_compile_time_arg_val(6);
    constexpr uint32_t KB = get_compile_time_arg_val(7);
    constexpr uint32_t NB = get_compile_time_arg_val(8);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(9);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(10);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W_GATE, CB_OUT);
    sigmoid_tile_init<false>();

    cb_wait_front(CB_META, 1);
    const uint32_t meta_addr = get_tile_address(CB_META, 0);
    const volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_addr);
    const uint32_t active = meta[0];
    const uint32_t m_live = meta[1];
    const uint32_t count = meta[2];
    cb_pop_front(CB_META, 1);

    if (active == 0U) {
        return;
    }

#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
    const bool fast_live = (m_live >= 1U && m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
    const bool half_live = (m_live >= 1U && m_live <= 16U);
#endif

    cb_wait_front(CB_X, KT);

    DeviceZoneScopedN("bfp4_gu_compute");
    for (uint32_t i = 0U; i < count; ++i) {
        cb_wait_front(CB_WGT_TILE, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_WGT_TILE);
        copy_init(CB_WGT_TILE);
        copy_tile(CB_WGT_TILE, 0, 2);
        cb_pop_front(CB_WGT_TILE, 1);

        reconfig_data_format<SrcOrder::Reverse>(CB_X, CB_W_GATE);
        matmul_init(CB_X, CB_W_GATE, 0);
        for (uint32_t b = 0U; b < NB; ++b) {
            const uint32_t k_base = b * KB;
            cb_wait_front(CB_W_GATE, KB);
            if constexpr (FAST_DRAM_8B != 0U && KB >= 16U && (KB % 8U) == 0U) {
                constexpr uint32_t kPagesPerBank = KB / 8U;
                for (uint32_t k0 = 0U; k0 < 8U; ++k0) {
                    for (uint32_t m = 0U; m < kPagesPerBank; ++m) {
                        matmul_tiles(CB_X, CB_W_GATE, k_base + k0 + (m * 8U), (k0 * kPagesPerBank) + m, 0);
                    }
                }
            } else {
                for (uint32_t k = 0U; k < KB; ++k) {
                    matmul_tiles(CB_X, CB_W_GATE, k_base + k, k, 0);
                }
            }
            cb_pop_front(CB_W_GATE, KB);

            cb_wait_front(CB_W_UP, KB);
            if constexpr (FAST_DRAM_8B != 0U && KB >= 16U && (KB % 8U) == 0U) {
                constexpr uint32_t kPagesPerBank = KB / 8U;
                for (uint32_t k0 = 0U; k0 < 8U; ++k0) {
                    for (uint32_t m = 0U; m < kPagesPerBank; ++m) {
                        matmul_tiles(CB_X, CB_W_UP, k_base + k0 + (m * 8U), (k0 * kPagesPerBank) + m, 1);
                    }
                }
            } else {
                for (uint32_t k = 0U; k < KB; ++k) {
                    matmul_tiles(CB_X, CB_W_UP, k_base + k, k, 1);
                }
            }
            cb_pop_front(CB_W_UP, KB);
        }

        if (fast_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_bfp4_expert_gate_up::swiglu_mul_live4<SWIGLU_LIMIT_BITS>, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_bfp4_expert_gate_up::swiglu_mul_live16<SWIGLU_LIMIT_BITS>, 0, VectorMode::None)));
#endif
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_bfp4_expert_gate_up::swiglu_mul_full<SWIGLU_LIMIT_BITS>, 0, VectorMode::None)));
        }
        tile_regs_commit();

        cb_reserve_back(CB_OUT, 1);
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
    }

    cb_pop_front(CB_X, KT);
}
