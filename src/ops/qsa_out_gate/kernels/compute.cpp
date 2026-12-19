// SPDX-License-Identifier: Apache-2.0
// TRISC: fused accurate FP32 sigmoid(gate) * attn in FP32 Dest accumulation (2 tiles per DST acquire).
// Bitwise Exact to ttnn::sigmoid(VecMode::RC, SigmoidMode::ACCURATE) + ttnn::multiply(..., false).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_qsa_out_gate {

using sfpi::dst_reg;
using sfpi::vFloat;

// Fast path (1 <= M_live <= 4): accurate FP32 sigmoid(gate) * attn on rows 0..3 of all 32 cols
// (Face 0 entries 0,1 and Face 1 entries 8,9; each FP32 tile occupies 32 dst_reg rows).
// DST0 = attn0, DST1 = gate0, DST2 = attn1, DST3 = gate1 -> writes DST0 and DST2.
// Uses vConstFloatPrgm0/1 programmed by sigmoid_tile_init<false>().
inline void sigmoid_mul_pair_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    const vFloat p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        const vFloat s0 =
            ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[32 + r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        dst_reg[r] = vFloat(dst_reg[r]) * s0;
        const vFloat s1 =
            ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[96 + r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        dst_reg[64 + r] = vFloat(dst_reg[64 + r]) * s1;
    }
}

}  // namespace ttiom_qsa_out_gate
#endif

void kernel_main() {
    constexpr uint32_t CB_ATTN = get_compile_time_arg_val(0);
    constexpr uint32_t CB_GATE = get_compile_time_arg_val(1);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t CB_LIVE_TRISC = get_compile_time_arg_val(3);
    constexpr uint32_t ATTN_IS_BF16 = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_TILES = get_compile_time_arg_val(6);

    constexpr uint32_t kNumBatches = NUM_TILES / 2U;

    compute_kernel_hw_startup(CB_ATTN, CB_OUT);
    copy_init(CB_ATTN);
    mul_binary_tile_init();
    sigmoid_tile_init<false>();

    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS != 0U) {
        cb_wait_front(CB_LIVE_TRISC, 1);
        const uint32_t lr_addr = get_tile_address(CB_LIVE_TRISC, 0);
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        cb_pop_front(CB_LIVE_TRISC, 1);
    }
    const bool fast_live = (m_live >= 1U && m_live <= 4U);

    DeviceZoneScopedN("qsa_out_gate_compute");
    for (uint32_t batch = 0; batch < kNumBatches; ++batch) {
        cb_wait_front(CB_ATTN, 2);
        cb_wait_front(CB_GATE, 2);

        tile_regs_acquire();
        if constexpr (ATTN_IS_BF16 != 0U) {
            copy_init(CB_ATTN);
        }
        copy_tile(CB_ATTN, 0, 0);
        copy_tile(CB_ATTN, 1, 2);

        if constexpr (ATTN_IS_BF16 != 0U) {
            reconfig_data_format_srca(CB_ATTN, CB_GATE);
            copy_init(CB_GATE);
        }
        copy_tile(CB_GATE, 0, 1);
        copy_tile(CB_GATE, 1, 3);
        if constexpr (ATTN_IS_BF16 != 0U) {
            reconfig_data_format_srca(CB_GATE, CB_ATTN);
        }

        if (fast_live) {
            MATH((
                _llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_out_gate::sigmoid_mul_pair_live4, 0, VectorMode::None)));
        } else {
            sigmoid_tile<VectorMode::RC, false, true>(1);
            sigmoid_tile<VectorMode::RC, false, true>(3);
            mul_binary_tile<true>(0, 1, 0);
            mul_binary_tile<true>(2, 3, 2);
        }

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OUT, 2);
        pack_tile(0, CB_OUT);
        pack_tile(2, CB_OUT);
        tile_regs_release();

        cb_push_back(CB_OUT, 2);
        cb_pop_front(CB_ATTN, 2);
        cb_pop_front(CB_GATE, 2);
    }
}
