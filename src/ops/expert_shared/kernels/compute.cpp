// SPDX-License-Identifier: Apache-2.0
//
// TRISC compute kernel for expert_shared (FP32 DST accumulation throughout):
//   Phase 1: gate = x @ W_gate[:, cid] (DST 0), up = x @ W_up[:, cid] (DST 1),
//            accurate FP32 SwiGLU h = gate * sigmoid_accurate(gate) * up -> BF16 CB_H_LOCAL.
//   Gate:    s = sigmoid_accurate(shared_gate) in FP32 -> CB_GATE_SIG.
//   Phase 2: for j in 0..3: out_j = h @ W_down[:, 4*cid+j] (DST 0),
//            out_j *= col0_bcast(s) in FP32 -> FP32 CB_OUT.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ttiom_expert_shared {

using sfpi::dst_reg;
using sfpi::vFloat;

// Accurate FP32 SwiGLU: DST 0 = g * sigmoid_accurate(g) * u (DST 0 = gate, DST 1 = up).
inline void swiglu_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat g = dst_reg[r];
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        dst_reg[r] = (g * s) * u;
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

inline void swiglu_full() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < 32; ++r) {
        vFloat g = dst_reg[r];
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        dst_reg[r] = (g * s) * u;
    }
}

// Accurate FP32 sigmoid on rows 0..3 (all 32 cols) of DST 0.
inline void sigmoid_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
    }
}

// Elementwise FP32 DST 0 *= DST 1 on rows 0..3 (all 32 cols).
inline void mul_dst01_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
    }
}

}  // namespace ttiom_expert_shared
#endif

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_H_LOCAL = get_compile_time_arg_val(2);
    constexpr uint32_t CB_H = get_compile_time_arg_val(3);
    constexpr uint32_t CB_GATE_IN = get_compile_time_arg_val(4);
    constexpr uint32_t CB_GATE_SIG = get_compile_time_arg_val(5);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(6);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(7);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(8);  // 16

    compute_kernel_hw_startup(CB_W, CB_X, CB_H_LOCAL);

    cb_wait_front(CB_LIVE, 1U);
    const uint32_t m_live = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(CB_LIVE, 0U));
    cb_pop_front(CB_LIVE, 1U);
    const bool live4 = (m_live <= 4U);

    DeviceZoneScopedN("expert_shared_mm");

    // Phase 1: gate (DST 0) + up (DST 1) + accurate FP32 SwiGLU -> BF16 CB_H_LOCAL.
    cb_wait_front(CB_X, 64U);
    matmul_init(CB_X, CB_W, 0);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4U; ++c) {
        const uint32_t k0 = c * BLK_K;
        cb_wait_front(CB_W, BLK_K);
        for (uint32_t j = 0; j < BLK_K; ++j) {
            matmul_tiles(CB_X, CB_W, k0 + j, j, 0);
        }
        cb_pop_front(CB_W, BLK_K);
    }
    for (uint32_t c = 0; c < 4U; ++c) {
        const uint32_t k0 = c * BLK_K;
        cb_wait_front(CB_W, BLK_K);
        for (uint32_t j = 0; j < BLK_K; ++j) {
            matmul_tiles(CB_X, CB_W, k0 + j, j, 1);
        }
        cb_pop_front(CB_W, BLK_K);
    }
    sigmoid_tile_init<false>();
    if (live4) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::swiglu_live4, 0, VectorMode::None)));
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::swiglu_full, 0, VectorMode::None)));
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_H_LOCAL, 1U);
    pack_reconfig_data_format(CB_H_LOCAL);
    pack_tile(0, CB_H_LOCAL);
    tile_regs_release();
    cb_push_back(CB_H_LOCAL, 1U);
    cb_pop_front(CB_X, 64U);

    // Compute s = sigmoid_accurate(shared_gate) in FP32 while BRISC all-gathers h.
    cb_wait_front(CB_GATE_IN, 1U);
    reconfig_data_format_srca(CB_W, CB_GATE_IN);
    copy_init(CB_GATE_IN);
    tile_regs_acquire();
    copy_tile(CB_GATE_IN, 0, 0);
    sigmoid_tile_init<false>();
    if (live4) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::sigmoid_live4, 0, VectorMode::None)));
    } else {
        sigmoid_tile<VectorMode::RC, false, true>(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_GATE_SIG, 1U);
    pack_reconfig_data_format(CB_GATE_SIG);
    pack_tile(0, CB_GATE_SIG);
    tile_regs_release();
    cb_push_back(CB_GATE_SIG, 1U);
    cb_pop_front(CB_GATE_IN, 1U);

    // Phase 2: 4 output tiles of down_proj, each multiplied by s -> FP32 CB_OUT.
    cb_wait_front(CB_H, 16U);
    cb_wait_front(CB_GATE_SIG, 1U);
    for (uint32_t j = 0; j < 4U; ++j) {
        reconfig_data_format<SrcOrder::Reverse>(CB_H, CB_W);
        matmul_init(CB_H, CB_W, 0);
        tile_regs_acquire();
        cb_wait_front(CB_W, BLK_K);
        for (uint32_t k = 0; k < BLK_K; ++k) {
            matmul_tiles(CB_H, CB_W, k, k, 0);
        }
        cb_pop_front(CB_W, BLK_K);

        reconfig_data_format_srca(CB_W, CB_GATE_SIG);
        copy_init(CB_GATE_SIG);
        copy_tile(CB_GATE_SIG, 0, 1);
        if (live4) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::mul_dst01_live4, 0, VectorMode::None)));
        } else {
            mul_binary_tile_init();
            mul_binary_tile<true>(0, 1, 0);
        }

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OUT, 1U);
        pack_reconfig_data_format(CB_OUT);
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1U);
    }
    cb_pop_front(CB_H, 16U);
    cb_pop_front(CB_GATE_SIG, 1U);
}
