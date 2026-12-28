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

inline void swiglu_live16() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < 16; ++r) {
        vFloat g = dst_reg[r];
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        dst_reg[r] = (g * s) * u;
    }
    const vFloat zero = 0.0f;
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

inline void sigmoid_live16() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < 16; ++r) {
        dst_reg[r] = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
    }
}

// Elementwise FP32 DST 0 *= DST 1 on rows 0..3 (all 32 cols), zeroing dead rows 4..31 so full-tile
// readback is deterministic when writer transfers only Faces 0..1 (rows 0..15) for m_live <= 4.
inline void mul_dst01_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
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

inline void mul_dst01_live16() {
    for (int r = 0; r < 16; ++r) {
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
    }
    const vFloat zero = 0.0f;
    for (int r = 16; r < 32; ++r) {
        dst_reg[r] = zero;
    }
}

#ifdef EXPERT_SHARED_Q8
// Exact binary16 -> FP32 bit widening on the 32-wide SFPU for rows 0..15 of DST 3 (Face 0 + Face 1).
// Handles zero, subnormals (frac * 2^-24), normals, Inf, NaN, and sign identically to widen_binary16_bits.
inline void widen_binary16_dst3() {
    using sfpi::dst_reg;
    using sfpi::vFloat;
    using sfpi::vInt;
    using sfpi::vUInt;
    for (int r = 0; r < 16; ++r) {
        vUInt h = dst_reg[3 * 32 + r];
        vUInt sign = (h & 0x8000U) << 16U;
        vUInt abs_h = h & 0x7FFFU;
        vUInt res = sign | ((abs_h << 13U) + 0x38000000U);
        v_if(abs_h < 0x0400U) {
            v_if(abs_h == 0U) { res = sign; }
            v_else {
                vFloat f = sfpi::convert<vFloat>(sfpi::vSMag(abs_h.get()), sfpi::RoundMode::Nearest);
                res = sign | (vUInt(f.get()) - 0x0C000000U);
            }
            v_endif;
        }
        v_elseif(abs_h >= 0x7C00U) { res = sign | 0x7F800000U | ((abs_h & 0x03FFU) << 13U); }
        v_endif;
        dst_reg[3 * 32 + r] = res;
    }
}

// Fused scale-row-broadcast + accumulate + clear-partial for one 4-row band (all 32 cols):
//   DST[acc_base] += DST[part_base] * row_{4*band+SUB}(DST[3]), then zero DST[part_base].
// DST[3] holds all 16 widened FP32 scale strips of a BLK_K=16 chunk in rows 0..15.
template <uint32_t SUB>
inline void scale_acc_clear_band(
    uint32_t acc_base, uint32_t part_base, uint32_t scale_slot_base, uint32_t face_pair_base, uint32_t band_off) {
    using namespace ckernel;
    constexpr InstrModLoadStore IM = InstrModLoadStore::DEFAULT;
    constexpr uint32_t S_LREG = p_sfpu::LREG4 + SUB;
    const uint32_t p_base = part_base + face_pair_base + band_off;
    const uint32_t a_base = acc_base + face_pair_base + band_off;

    TT_SFPLOAD(p_sfpu::LREG4, IM, ADDR_MOD_7, scale_slot_base + 0U);
    TT_SFPLOAD(p_sfpu::LREG5, IM, ADDR_MOD_7, scale_slot_base + 2U);
    TT_SFPLOAD(p_sfpu::LREG6, IM, ADDR_MOD_7, scale_slot_base + 16U);
    TT_SFPLOAD(p_sfpu::LREG7, IM, ADDR_MOD_7, scale_slot_base + 18U);

    TT_SFPLOAD(p_sfpu::LREG0, IM, ADDR_MOD_7, p_base + 0U);
    TT_SFPLOAD(p_sfpu::LREG1, IM, ADDR_MOD_7, p_base + 2U);
    TT_SFPLOAD(p_sfpu::LREG2, IM, ADDR_MOD_7, p_base + 16U);
    TT_SFPLOAD(p_sfpu::LREG3, IM, ADDR_MOD_7, p_base + 18U);

    TTI_SFPTRANSP(0, 0, 0, 0);

    TTI_SFPMUL(p_sfpu::LREG0, S_LREG, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG1, S_LREG, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMUL(p_sfpu::LREG2, S_LREG, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG3, S_LREG, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;

    TTI_SFPTRANSP(0, 0, 0, 0);

    TT_SFPLOAD(p_sfpu::LREG4, IM, ADDR_MOD_7, a_base + 0U);
    TT_SFPLOAD(p_sfpu::LREG5, IM, ADDR_MOD_7, a_base + 2U);
    TT_SFPLOAD(p_sfpu::LREG6, IM, ADDR_MOD_7, a_base + 16U);
    TT_SFPLOAD(p_sfpu::LREG7, IM, ADDR_MOD_7, a_base + 18U);

    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG1, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG2, 0);
    TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
    TTI_SFPNOP;

    TT_SFPSTORE(p_sfpu::LREG0, IM, ADDR_MOD_7, a_base + 0U);
    TT_SFPSTORE(p_sfpu::LREG1, IM, ADDR_MOD_7, a_base + 2U);
    TT_SFPSTORE(p_sfpu::LREG2, IM, ADDR_MOD_7, a_base + 16U);
    TT_SFPSTORE(p_sfpu::LREG3, IM, ADDR_MOD_7, a_base + 18U);

    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TT_SFPSTORE(p_sfpu::LREG0, IM, ADDR_MOD_7, p_base + 0U);
    TT_SFPSTORE(p_sfpu::LREG0, IM, ADDR_MOD_7, p_base + 2U);
    TT_SFPSTORE(p_sfpu::LREG0, IM, ADDR_MOD_7, p_base + 16U);
    TT_SFPSTORE(p_sfpu::LREG0, IM, ADDR_MOD_7, p_base + 18U);
}

template <uint32_t SUB>
inline void scale_acc_clear_live4_sub(uint32_t dst_acc, uint32_t scale_band) {
    scale_acc_clear_band<SUB>(dst_acc * 64U, 128U, 192U + scale_band * 4U, 0U, 0U);
}

template <uint32_t SUB>
inline void scale_acc_clear_live16_sub(uint32_t dst_acc, uint32_t scale_band) {
    const uint32_t acc_base = dst_acc * 64U;
    const uint32_t scale_slot = 192U + scale_band * 4U;
    for (uint32_t b = 0; b < 4U; ++b) {
        scale_acc_clear_band<SUB>(acc_base, 128U, scale_slot, 0U, b * 4U);
    }
}

template <uint32_t SUB>
inline void scale_acc_clear_full_sub(uint32_t dst_acc, uint32_t scale_band) {
    const uint32_t acc_base = dst_acc * 64U;
    const uint32_t scale_slot = 192U + scale_band * 4U;
    for (uint32_t b = 0; b < 4U; ++b) {
        scale_acc_clear_band<SUB>(acc_base, 128U, scale_slot, 0U, b * 4U);
    }
    for (uint32_t b = 0; b < 4U; ++b) {
        scale_acc_clear_band<SUB>(acc_base, 128U, scale_slot, 32U, b * 4U);
    }
}

inline void scale_acc_clear_live4(uint32_t dst_acc, uint32_t j) {
    const uint32_t band = j >> 2U;
    switch (j & 3U) {
        case 0U: scale_acc_clear_live4_sub<0U>(dst_acc, band); break;
        case 1U: scale_acc_clear_live4_sub<1U>(dst_acc, band); break;
        case 2U: scale_acc_clear_live4_sub<2U>(dst_acc, band); break;
        default: scale_acc_clear_live4_sub<3U>(dst_acc, band); break;
    }
}

inline void scale_acc_clear_live16(uint32_t dst_acc, uint32_t j) {
    const uint32_t band = j >> 2U;
    switch (j & 3U) {
        case 0U: scale_acc_clear_live16_sub<0U>(dst_acc, band); break;
        case 1U: scale_acc_clear_live16_sub<1U>(dst_acc, band); break;
        case 2U: scale_acc_clear_live16_sub<2U>(dst_acc, band); break;
        default: scale_acc_clear_live16_sub<3U>(dst_acc, band); break;
    }
}

inline void scale_acc_clear_full(uint32_t dst_acc, uint32_t j) {
    const uint32_t band = j >> 2U;
    switch (j & 3U) {
        case 0U: scale_acc_clear_full_sub<0U>(dst_acc, band); break;
        case 1U: scale_acc_clear_full_sub<1U>(dst_acc, band); break;
        case 2U: scale_acc_clear_full_sub<2U>(dst_acc, band); break;
        default: scale_acc_clear_full_sub<3U>(dst_acc, band); break;
    }
}
#endif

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
#ifdef EXPERT_SHARED_Q8
    constexpr uint32_t CB_S = get_compile_time_arg_val(9);
#endif

    compute_kernel_hw_startup(CB_W, CB_X, CB_H_LOCAL);

    cb_wait_front(CB_LIVE, 1U);
    const uint32_t m_live = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(CB_LIVE, 0U));
    cb_pop_front(CB_LIVE, 1U);
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
    const bool live4 = (m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
    const bool half_live = (m_live <= 16U);
#endif

    DeviceZoneScopedN("expert_shared_mm");

    // Phase 1: gate (DST 0) + up (DST 1) + accurate FP32 SwiGLU -> BF16 CB_H_LOCAL.
    cb_wait_front(CB_X, 64U);
#ifdef EXPERT_SHARED_Q8
    tile_regs_acquire();
    ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(0);
    ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(1);
    ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(2);
    uint32_t srca = CB_W;
    for (uint32_t dst_acc = 0U; dst_acc < 2U; ++dst_acc) {
        for (uint32_t c = 0; c < 4U; ++c) {
            const uint32_t k0 = c * BLK_K;
            cb_wait_front(CB_S, 1U);
            reconfig_data_format_srca(srca, CB_S);
            srca = CB_S;
            copy_init(CB_S);
            copy_tile(CB_S, 0U, 3U);
            cb_pop_front(CB_S, 1U);
            MATH(
                (_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::widen_binary16_dst3, 0U, VectorMode::None)));

            reconfig_data_format_srca(srca, CB_W);
            srca = CB_W;
            matmul_init(CB_X, CB_W, 0);
            cb_wait_front(CB_W, BLK_K);
            if (live4) {
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(CB_X, CB_W, k0 + j, j, 2U);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_expert_shared::scale_acc_clear_live4, 0U, VectorMode::None, dst_acc, j)));
                }
#if TTIOM_ALLOW_HALF_LIVE
            } else if (half_live) {
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(CB_X, CB_W, k0 + j, j, 2U);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_expert_shared::scale_acc_clear_live16, 0U, VectorMode::None, dst_acc, j)));
                }
#endif
            } else {
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(CB_X, CB_W, k0 + j, j, 2U);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_expert_shared::scale_acc_clear_full, 0U, VectorMode::None, dst_acc, j)));
                }
            }
            cb_pop_front(CB_W, BLK_K);
        }
    }
#else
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
#endif
    sigmoid_tile_init<false>();
    if (live4) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::swiglu_live4, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
    } else if (half_live) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::swiglu_live16, 0, VectorMode::None)));
#endif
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
#ifdef EXPERT_SHARED_Q8
    reconfig_data_format_srca(srca, CB_GATE_IN);
#else
    reconfig_data_format_srca(CB_W, CB_GATE_IN);
#endif
    copy_init(CB_GATE_IN);
    tile_regs_acquire();
    copy_tile(CB_GATE_IN, 0, 0);
    sigmoid_tile_init<false>();
    if (live4) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::sigmoid_live4, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
    } else if (half_live) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::sigmoid_live16, 0, VectorMode::None)));
#endif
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
#ifdef EXPERT_SHARED_Q8
        tile_regs_acquire();
        ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(0);
        ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(2);
        srca = CB_W;
        cb_wait_front(CB_S, 1U);
        reconfig_data_format_srca(srca, CB_S);
        srca = CB_S;
        copy_init(CB_S);
        copy_tile(CB_S, 0U, 3U);
        cb_pop_front(CB_S, 1U);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::widen_binary16_dst3, 0U, VectorMode::None)));

        reconfig_data_format_srca(srca, CB_W);
        srca = CB_W;
        matmul_init(CB_H, CB_W, 0);
        cb_wait_front(CB_W, BLK_K);
        if (live4) {
            for (uint32_t k = 0; k < BLK_K; ++k) {
                matmul_tiles(CB_H, CB_W, k, k, 2U);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_expert_shared::scale_acc_clear_live4, 0U, VectorMode::None, 0U, k)));
            }
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            for (uint32_t k = 0; k < BLK_K; ++k) {
                matmul_tiles(CB_H, CB_W, k, k, 2U);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_expert_shared::scale_acc_clear_live16, 0U, VectorMode::None, 0U, k)));
            }
#endif
        } else {
            for (uint32_t k = 0; k < BLK_K; ++k) {
                matmul_tiles(CB_H, CB_W, k, k, 2U);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_expert_shared::scale_acc_clear_full, 0U, VectorMode::None, 0U, k)));
            }
        }
        cb_pop_front(CB_W, BLK_K);

        reconfig_data_format_srca(srca, CB_GATE_SIG);
#else
        matmul_init(CB_H, CB_W, 0);
        tile_regs_acquire();
        cb_wait_front(CB_W, BLK_K);
        for (uint32_t k = 0; k < BLK_K; ++k) {
            matmul_tiles(CB_H, CB_W, k, k, 0);
        }
        cb_pop_front(CB_W, BLK_K);

        reconfig_data_format_srca(CB_W, CB_GATE_SIG);
#endif
        copy_init(CB_GATE_SIG);
        copy_tile(CB_GATE_SIG, 0, 1);
        if (live4) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::mul_dst01_live4, 0, VectorMode::None)));
#if TTIOM_ALLOW_HALF_LIVE
        } else if (half_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_shared::mul_dst01_live16, 0, VectorMode::None)));
#endif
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
