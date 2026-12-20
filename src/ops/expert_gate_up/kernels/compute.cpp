// SPDX-License-Identifier: Apache-2.0
//
// Ported/adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4/port/bsfp4/kernels/emm4_compute.cpp
// (commit cf231d1652151cb8c67df40687ffa24e0b219320, Apache-2.0): forced shared exponent unpack
// (UNP0_FORCED_SHARED_EXP=128, THCON_SEC0_REG2_Force_shared_exp=1 with unpacker stalls),
// SFPLUTFP32 via SFPLOADMACRO (macro 0, +2 store latency, ADDR_MOD_6), 32-element group-split
// post-matmul scale apply (bs_sapply), HiFi2 operand-swapped matmul with transpose_dest<true, true>,
// and subvec_transp column reduction (bs_colacc), adapted to Coded Form's 5<->6 nibble remap,
// multi-row insertion, FP32 gate parking, and accurate FP32 SwiGLU * routing weight.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ttiom_expert_gate_up {

using sfpi::dst_reg;
using sfpi::vFloat;

// Program SFPLOADMACRO macro 0 for SFPLUTFP32 (6-entry FP16 table, sign retained, +2 cycle store latency).
inline void bs_lutmac_init() {
    TTI_SFPLUTFP32(12, 6);
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;  // LUT (MAD unit) has 2-cycle latency
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4, 0);      // macro 0
    TTI_SFPCONFIG(0x110, 8, 1);  // misc: UsesLoadMod0ForStore, WaitForElapsedInstructions (macro 0)
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

// Bit-exact E2M1 LUT for Coded Form's 5 <-> 6 nibble remap:
//   |x| = q/2 in {0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5} -> {0, 0.5, 1, 1.5, 2, 4, 3, 6}
//   breakpoints 0.5, 1, 1.5, 2, 3: 4*2-6=2, 4*2.5-6=4, 6*3-15=3, 6*3.5-15=6.
template <int N_TILES>
inline void bs_lut4_mac() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(4.0f, 6.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-6.0f, -15.0f);
#pragma GCC unroll 64
    for (int s = 0; s < 32 * N_TILES; ++s) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline void bs_zero013() {
    const vFloat z = 0.0f;
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        dst_reg[s] = z;
        dst_reg[32 + s] = z;
        dst_reg[96 + s] = z;
    }
}

inline void bs_zero3() {
    const vFloat z = 0.0f;
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        dst_reg[96 + s] = z;
    }
}

// Z^T (tile 3) += P^T (tile 0) * S^T (tile 2); P^T = 0.
inline void bs_sapply() {
    const vFloat zero = 0.0f;
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        vFloat p = dst_reg[s];
        vFloat sc = dst_reg[64 + s];
        vFloat z = dst_reg[96 + s];
        dst_reg[96 + s] = p * sc + z;
        dst_reg[s] = zero;
    }
}

template <int HP>
inline vFloat bs_colacc() {
    constexpr int h = HP >> 1, p = HP & 1;
    vFloat a = dst_reg[96 + 8 * h + p];
#pragma GCC unroll 8
    for (int k = 1; k < 8; ++k) {
        const int f = h + 2 * (k >> 2), q = k & 3;
        a += dst_reg[96 + 8 * f + 2 * q + p];
    }
    return a;
}

inline void bs_colsum_to_dst0() {
    vFloat a0 = bs_colacc<0>(), a1 = bs_colacc<1>(), a2 = bs_colacc<2>(), a3 = bs_colacc<3>();
    sfpi::subvec_transp(a0, a1, a2, a3);
    dst_reg[0] = (a0 + a1) + (a2 + a3);
}

template <int G4, int SR>
sfpi_inline void bs_dst0_into_strip_sr() {
    constexpr int f_row = (G4 >= 4) ? 2 : 0;
    constexpr int q = G4 & 3;
    constexpr int base_l = 32 + 8 * f_row + 2 * q;
    constexpr int base_r = 32 + 8 * (f_row + 1) + 2 * q;
    if constexpr (SR == 0) {
        vFloat v0 = dst_reg[0];
        vFloat v1 = 0.0f;
        vFloat v2 = 0.0f;
        vFloat v3 = 0.0f;
        sfpi::subvec_transp(v0, v1, v2, v3);
        dst_reg[base_l] = v0;
        dst_reg[base_l + 1] = v1;
        dst_reg[base_r] = v2;
        dst_reg[base_r + 1] = v3;
    } else {
        vFloat v0 = dst_reg[base_l];
        vFloat v1 = dst_reg[base_l + 1];
        vFloat v2 = dst_reg[base_r];
        vFloat v3 = dst_reg[base_r + 1];
        sfpi::subvec_transp(v0, v1, v2, v3);
        if constexpr (SR == 1) {
            v1 = dst_reg[0];
        } else if constexpr (SR == 2) {
            v2 = dst_reg[0];
        } else {
            v3 = dst_reg[0];
        }
        sfpi::subvec_transp(v0, v1, v2, v3);
        dst_reg[base_l] = v0;
        dst_reg[base_l + 1] = v1;
        dst_reg[base_r] = v2;
        dst_reg[base_r + 1] = v3;
    }
    dst_reg[0] = 0.0f;
}

template <int G4>
__attribute__((noinline)) void bs_dst0_into_strip(uint32_t sr) {
    switch (sr) {
        case 0U: bs_dst0_into_strip_sr<G4, 0>(); break;
        case 1U: bs_dst0_into_strip_sr<G4, 1>(); break;
        case 2U: bs_dst0_into_strip_sr<G4, 2>(); break;
        default: bs_dst0_into_strip_sr<G4, 3>(); break;
    }
}

// Column sums of transposed Z (tile 3) inserted into row `row` of Dest tile 1 (uses dst_reg[0] as scratch,
// restoring dst_reg[0] = 0.0f so P^T in tile 0 remains clean for the next row).
inline void bs_colsum_into_row(uint32_t row) {
    bs_colsum_to_dst0();
    const uint32_t sr = row & 3U;
    switch (row >> 2U) {
        case 0U: bs_dst0_into_strip<0>(sr); break;
        case 1U: bs_dst0_into_strip<1>(sr); break;
        case 2U: bs_dst0_into_strip<2>(sr); break;
        case 3U: bs_dst0_into_strip<3>(sr); break;
        case 4U: bs_dst0_into_strip<4>(sr); break;
        case 5U: bs_dst0_into_strip<5>(sr); break;
        case 6U: bs_dst0_into_strip<6>(sr); break;
        default: bs_dst0_into_strip<7>(sr); break;
    }
}

// Single-row accurate FP32 SwiGLU * w (dst 0 = gate, dst 1 = up, dst 2 = wgt -> dst 0).
template <uint32_t LIMIT_BITS>
sfpi_inline void swiglu_mul_row(int r, const vFloat& neg_ln2_hi, const vFloat& p0) {
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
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

// Single-pass accurate FP32 SwiGLU * w on rows 0..3 (dst 0 = gate, dst 1 = up, dst 2 = wgt -> dst 0).
template <uint32_t LIMIT_BITS>
inline void swiglu_mul_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        swiglu_mul_row<LIMIT_BITS>(idxs[i], neg_ln2_hi, p0);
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

// Full-tile (all 32 rows) accurate FP32 SwiGLU * w in dst 0.
template <uint32_t LIMIT_BITS>
inline void swiglu_mul_full() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    for (int r = 0; r < 32; ++r) {
        swiglu_mul_row<LIMIT_BITS>(r, neg_ln2_hi, p0);
    }
}

}  // namespace ttiom_expert_gate_up
#endif

void kernel_main() {
    constexpr uint32_t CB_W_GATE = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(1);
    constexpr uint32_t CB_S_GATE = get_compile_time_arg_val(2);
    constexpr uint32_t CB_S_UP = get_compile_time_arg_val(3);
    constexpr uint32_t CB_A = get_compile_time_arg_val(4);
    constexpr uint32_t CB_WGT_TILE = get_compile_time_arg_val(5);
    constexpr uint32_t CB_META = get_compile_time_arg_val(6);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(7);
    constexpr uint32_t CB_DEC = get_compile_time_arg_val(8);
    constexpr uint32_t CB_GATE_FP32 = get_compile_time_arg_val(9);
    constexpr uint32_t KT = get_compile_time_arg_val(10);
    constexpr uint32_t PB = get_compile_time_arg_val(11);
    constexpr uint32_t NB = get_compile_time_arg_val(12);
    constexpr uint32_t NSO = get_compile_time_arg_val(13);
    constexpr uint32_t A_SLOTS = get_compile_time_arg_val(14);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(15);

    compute_kernel_hw_startup(CB_W_GATE, CB_DEC);

    cb_wait_front(CB_META, 1);
    const uint32_t meta_addr = get_tile_address(CB_META, 0);
    const volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_addr);
    const uint32_t active = meta[0];
    const uint32_t m_live = meta[1];
    const uint32_t count = meta[2];
    cb_pop_front(CB_META, 1);

    if (active == 0U || count == 0U) {
        return;
    }

    const bool fast_live = (m_live >= 1U && m_live <= 4U);
    const bool cached_a = (m_live <= A_SLOTS);
    bool a_waited = false;

    auto decode_matrix = [&](uint32_t cb_w) {
        abs_tile_init();
        MATH((ttiom_expert_gate_up::bs_lutmac_init()));
        reconfig_data_format_srca(cb_w);
        copy_init(cb_w);
        pack_reconfig_data_format(CB_DEC);

        UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
        UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));

        constexpr uint32_t kBlockTiles = 2U * PB;
        for (uint32_t b = 0U; b < NB; ++b) {
            cb_wait_front(cb_w, kBlockTiles);
            for (uint32_t t = 0U; t < kBlockTiles;) {
                if (kBlockTiles - t >= 4U) {
                    cb_reserve_back(CB_DEC, 4U);
                    tile_regs_acquire();
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        copy_tile(cb_w, t + j, j);
                    }
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_expert_gate_up::bs_lut4_mac<4>, 0, VectorMode::RC_custom)));
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        pack_tile(j, CB_DEC);
                    }
                    tile_regs_release();
                    cb_push_back(CB_DEC, 4U);
                    t += 4U;
                } else {
                    cb_reserve_back(CB_DEC, 2U);
                    tile_regs_acquire();
                    copy_tile(cb_w, t, 0U);
                    copy_tile(cb_w, t + 1U, 1U);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_expert_gate_up::bs_lut4_mac<2>, 0, VectorMode::RC_custom)));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0U, CB_DEC);
                    pack_tile(1U, CB_DEC);
                    tile_regs_release();
                    cb_push_back(CB_DEC, 2U);
                    t += 2U;
                }
            }
            cb_pop_front(cb_w, kBlockTiles);
        }

        UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(0)));
        UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
    };

    // Acquires Dest and accumulates multi-row FP32 matrix output into Dest tile 1 (leaves Dest acquired).
    auto matmul_into_dst1 = [&](uint32_t cb_s) {
        cb_wait_front(CB_DEC, KT);
        cb_wait_front(cb_s, NSO);
        if (cached_a && !a_waited) {
            cb_wait_front(CB_A, m_live * KT);
            a_waited = true;
        }

        reconfig_data_format<SrcOrder::Reverse>(CB_DEC, CB_A);
        tile_regs_acquire();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_gate_up::bs_zero013, 0, VectorMode::RC_custom)));

        auto run_row = [&](uint32_t row, uint32_t a_slot) {
            if (row > 0U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_gate_up::bs_zero3, 0, VectorMode::RC_custom)));
            }
            const uint32_t a_base = a_slot * KT;
            for (uint32_t o = 0U; o < NSO; ++o) {
                const uint32_t k0 = 32U * o;
                const uint32_t nk = (KT - k0 < 32U) ? (KT - k0) : 32U;
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                matmul_init(CB_DEC, CB_A, 1);
                for (uint32_t k = 0U; k < nk; ++k) {
                    matmul_tiles(CB_DEC, CB_A, k0 + k, a_base + k0 + k, 0);
                }
                copy_init(cb_s);
                copy_tile(cb_s, o, 2);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_expert_gate_up::bs_sapply, 0, VectorMode::RC_custom)));
            }
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_expert_gate_up::bs_colsum_into_row, 0, VectorMode::RC_custom, row)));
        };

        if (cached_a) {
            for (uint32_t r = 0U; r < m_live; ++r) {
                run_row(r, r);
            }
        } else {
            for (uint32_t r0 = 0U; r0 < m_live; r0 += A_SLOTS) {
                cb_wait_front(CB_A, A_SLOTS * KT);
                const uint32_t n_rows = (m_live - r0 < A_SLOTS) ? (m_live - r0) : A_SLOTS;
                for (uint32_t dr = 0U; dr < n_rows; ++dr) {
                    run_row(r0 + dr, dr);
                }
                cb_pop_front(CB_A, A_SLOTS * KT);
            }
        }
    };

    DeviceZoneScopedN("mxfp4_gu_compute");
    for (uint32_t i = 0U; i < count; ++i) {
        // 1. Gate: decode -> matmul into Dest tile 1 -> park FP32 in CB_GATE_FP32.
        decode_matrix(CB_W_GATE);
        matmul_into_dst1(CB_S_GATE);
        tile_regs_commit();
        cb_reserve_back(CB_GATE_FP32, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_GATE_FP32);
        pack_tile(1, CB_GATE_FP32);
        tile_regs_release();
        cb_push_back(CB_GATE_FP32, 1);
        cb_pop_front(CB_DEC, KT);
        cb_pop_front(CB_S_GATE, NSO);

        // 2. Up: decode -> matmul into Dest tile 1 -> unpack gate (dst 0) & wgt (dst 2) -> FP32 SwiGLU * w -> BF16.
        decode_matrix(CB_W_UP);
        matmul_into_dst1(CB_S_UP);

        cb_wait_front(CB_GATE_FP32, 1);
        cb_wait_front(CB_WGT_TILE, 1);
        reconfig_data_format_srca(CB_GATE_FP32);
        copy_init(CB_GATE_FP32);
        copy_tile(CB_GATE_FP32, 0, 0);
        copy_tile(CB_WGT_TILE, 0, 2);

        sigmoid_tile_init<false>();
        if (fast_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_expert_gate_up::swiglu_mul_live4<SWIGLU_LIMIT_BITS>, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_expert_gate_up::swiglu_mul_full<SWIGLU_LIMIT_BITS>, 0, VectorMode::None)));
        }

        tile_regs_commit();
        cb_reserve_back(CB_OUT, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);

        cb_pop_front(CB_DEC, KT);
        cb_pop_front(CB_S_UP, NSO);
        cb_pop_front(CB_GATE_FP32, 1);
        cb_pop_front(CB_WGT_TILE, 1);
    }

    if (a_waited) {
        cb_pop_front(CB_A, m_live * KT);
    }
}
