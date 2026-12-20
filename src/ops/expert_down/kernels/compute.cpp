// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/bsfp4/kernels/emm4_compute.cpp and port/bsfp4/kernels/emmv_compute.cpp (Apache-2.0).
//
// expert_down compute (TRISC):
//  1. D2: forced-exponent unpack (THCON_SEC0_REG2_Force_shared_exp + UNP0_FORCED_SHARED_EXP=128 with unpacker
//     stalls) over 512 B exponent-less Coded Form code tiles + SFPLUTFP32 via SFPLOADMACRO (macro 0, store at +2
//     latency, exact 5 <-> 6 remapped E2M1 table) -> BF16 cb_dec.
//  2. M: operand-swapped exact HiFi2 matmul V^T (srcB) @ X^T (srcA, transpose=1) -> P^T (Dst[0]), 32-element E8M0
//     BF16 scale multiply Z^T = P^T * S^T (Dst[2]), in-place 32-bit transpose_dest<true, true>(2) (Z^T -> Z),
//     SFPU subvec_transp column sums over faces {0,1} (r0) and {2,3} (r1), and strict ascending-slot FP32
//     accumulation from +0.0f into cb_acc / cb_out (using cb_y when NSO > 1).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {

// SFPLOADMACRO macro 0 for SFPLUTFP32 (FP16 6-entry table, sign retained): load into VD=LREG3 at t0, LUT on MAD
// unit at t1, store at +2 latency (2 cycles LUT latency).
inline void bs_lutmac_init() {
    TTI_SFPLUTFP32(12, 6);
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;  // +2 store latency
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4, 0);      // macro 0
    TTI_SFPCONFIG(0x110, 8, 1);  // misc: UsesLoadMod0ForStore, WaitForElapsedInstructions (macro 0)
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

// Decodes N_TILES consecutive tiles in Dst[0 .. N_TILES-1] from forced-exp |x| = q/2 (Coded Form 5 <-> 6 remapped
// nibbles) to exact E2M1 values: breakpoints {0.5, 1.0, 1.5, 2.0, 3.0}, x on [0, 2), 4x - 6 on [2, 3), 6x - 15
// on [3, +inf), sign retained.
template <int N_TILES>
inline void bs_lut4_mac() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(4.0f, 6.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-6.0f, -15.0f);
    constexpr int kIters = 32 * N_TILES;
#pragma GCC unroll 128
    for (int s = 0; s < kIters; ++s) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline void bs_zero0() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        sfpi::dst_reg[s] = 0.0f;
    }
}

inline void bs_zero03() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        sfpi::dst_reg[s] = 0.0f;
        sfpi::dst_reg[96 + s] = 0.0f;
    }
}

// Dst[2] = Dst[0] * Dst[1] (Z^T = P^T * S^T in FP32); zeroes Dst[0] for the next token-pair pass.
inline void bs_scale_mul_zero0() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        sfpi::vFloat p = sfpi::dst_reg[s];
        sfpi::vFloat sc = sfpi::dst_reg[32 + s];
        sfpi::dst_reg[64 + s] = p * sc;
        sfpi::dst_reg[s] = 0.0f;
    }
}

// Single-row variant (has_r1 == 0): only faces 0 and 2 (cols 0..15 of P^T) are active.
inline void bs_scale_mul_zero0_n1() {
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        sfpi::vFloat p0 = sfpi::dst_reg[i];
        sfpi::vFloat sc0 = sfpi::dst_reg[32 + i];
        sfpi::dst_reg[64 + i] = p0 * sc0;
        sfpi::dst_reg[i] = 0.0f;

        sfpi::vFloat p2 = sfpi::dst_reg[16 + i];
        sfpi::vFloat sc2 = sfpi::dst_reg[48 + i];
        sfpi::dst_reg[80 + i] = p2 * sc2;
        sfpi::dst_reg[16 + i] = 0.0f;
    }
}

// Sums the 4 row-groups (16 rows) of face (FBASE + (HP >> 1)), column-half (HP & 1) of Dst[2] (Z).
template <int FBASE, int HP>
inline sfpi::vFloat bs_colacc_half() {
    constexpr int f = FBASE + (HP >> 1);
    constexpr int p = HP & 1;
    sfpi::vFloat a = sfpi::dst_reg[64 + (8 * f) + p];
    a += sfpi::dst_reg[64 + (8 * f) + 2 + p];
    a += sfpi::dst_reg[64 + (8 * f) + 4 + p];
    a += sfpi::dst_reg[64 + (8 * f) + 6 + p];
    return a;
}

template <int F_ROW, int Q>
inline void bs_add_dst3_group(sfpi::vFloat d0, sfpi::vFloat d1, sfpi::vFloat d2, sfpi::vFloat d3) {
    constexpr int b0 = 96 + (8 * F_ROW) + (2 * Q);
    constexpr int b1 = 96 + (8 * (F_ROW + 1)) + (2 * Q);
    sfpi::dst_reg[b0 + 0] = sfpi::vFloat(sfpi::dst_reg[b0 + 0]) + d0;
    sfpi::dst_reg[b0 + 1] = sfpi::vFloat(sfpi::dst_reg[b0 + 1]) + d1;
    sfpi::dst_reg[b1 + 0] = sfpi::vFloat(sfpi::dst_reg[b1 + 0]) + d2;
    sfpi::dst_reg[b1 + 1] = sfpi::vFloat(sfpi::dst_reg[b1 + 1]) + d3;
}

inline void bs_add_dst3_grp(uint32_t grp, sfpi::vFloat& d0, sfpi::vFloat& d1, sfpi::vFloat& d2, sfpi::vFloat& d3) {
    switch (grp) {
        case 0U: bs_add_dst3_group<0, 0>(d0, d1, d2, d3); break;
        case 1U: bs_add_dst3_group<0, 1>(d0, d1, d2, d3); break;
        case 2U: bs_add_dst3_group<0, 2>(d0, d1, d2, d3); break;
        case 3U: bs_add_dst3_group<0, 3>(d0, d1, d2, d3); break;
        case 4U: bs_add_dst3_group<2, 0>(d0, d1, d2, d3); break;
        case 5U: bs_add_dst3_group<2, 1>(d0, d1, d2, d3); break;
        case 6U: bs_add_dst3_group<2, 2>(d0, d1, d2, d3); break;
        default: bs_add_dst3_group<2, 3>(d0, d1, d2, d3); break;
    }
}

template <int FBASE, int SUBROW>
inline void bs_reduce_add_one(uint32_t grp) {
    sfpi::vFloat a0 = bs_colacc_half<FBASE, 0>();
    sfpi::vFloat a1 = bs_colacc_half<FBASE, 1>();
    sfpi::vFloat a2 = bs_colacc_half<FBASE, 2>();
    sfpi::vFloat a3 = bs_colacc_half<FBASE, 3>();
    sfpi::subvec_transp(a0, a1, a2, a3);
    sfpi::vFloat r = (a0 + a1) + (a2 + a3);

    sfpi::vFloat z0 = 0.0f;
    sfpi::vFloat z1 = 0.0f;
    sfpi::vFloat z2 = 0.0f;
    if constexpr (SUBROW == 0) {
        sfpi::subvec_transp(r, z0, z1, z2);
        bs_add_dst3_grp(grp, r, z0, z1, z2);
    } else if constexpr (SUBROW == 1) {
        sfpi::subvec_transp(z0, r, z1, z2);
        bs_add_dst3_grp(grp, z0, r, z1, z2);
    } else if constexpr (SUBROW == 2) {
        sfpi::subvec_transp(z0, z1, r, z2);
        bs_add_dst3_grp(grp, z0, z1, r, z2);
    } else {
        sfpi::subvec_transp(z0, z1, z2, r);
        bs_add_dst3_grp(grp, z0, z1, z2, r);
    }
}

// Reduces rows 0..15 (faces 0,1) of Dst[2] -> row r0 = 2*pair of Dst[3] in FP32.
inline void bs_reduce_add_r0(uint32_t pair) {
    const uint32_t grp = pair >> 1U;
    if ((pair & 1U) == 0U) {
        bs_reduce_add_one<0, 0>(grp);
    } else {
        bs_reduce_add_one<0, 2>(grp);
    }
}

// Reduces rows 16..31 (faces 2,3) of Dst[2] -> row r1 = 2*pair + 1 of Dst[3] in FP32.
inline void bs_reduce_add_r1(uint32_t pair) {
    const uint32_t grp = pair >> 1U;
    if ((pair & 1U) == 0U) {
        bs_reduce_add_one<2, 1>(grp);
    } else {
        bs_reduce_add_one<2, 3>(grp);
    }
}

// Dst[0] = Dst[0] + Dst[3] in FP32 (used when NSO > 1 to add complete expert Y_u into stripe accumulator).
inline void bs_add_dst3_to_dst0() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        sfpi::dst_reg[s] = sfpi::vFloat(sfpi::dst_reg[s]) + sfpi::vFloat(sfpi::dst_reg[96 + s]);
    }
}

}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t CB_S = get_compile_time_arg_val(1);
    constexpr uint32_t CB_A = get_compile_time_arg_val(2);
    constexpr uint32_t CB_DEC = get_compile_time_arg_val(3);
    constexpr uint32_t CB_ACC = get_compile_time_arg_val(4);
    constexpr uint32_t CB_Y = get_compile_time_arg_val(5);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(6);
    constexpr uint32_t CB_META = get_compile_time_arg_val(7);
    constexpr uint32_t KT = get_compile_time_arg_val(8);
    constexpr uint32_t KB = get_compile_time_arg_val(9);
    constexpr uint32_t NSO = get_compile_time_arg_val(10);

    const uint32_t col_count = get_arg_val<uint32_t>(0);
    if (col_count == 0U) {
        return;
    }

    compute_kernel_hw_startup(CB_W, CB_DEC);

    cb_wait_front(CB_META, 1);
    const uint32_t active = read_tile_value(CB_META, 0, 0);
    const uint32_t m_live = read_tile_value(CB_META, 0, 1);
    cb_pop_front(CB_META, 1);

    if (active == 0U) {
        fill_tile_init();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t col_pass = 0U; col_pass < col_count; ++col_pass) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            fill_tile(0, 0.0f);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
        return;
    }

    const uint32_t n_passes = (m_live + 1U) >> 1U;
    abs_tile_init();
    MATH((ckernel::sfpu::bs_lutmac_init()));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
    UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));

    for (uint32_t col_pass = 0U; col_pass < col_count; ++col_pass) {
        for (uint32_t u = 0U; u < active; ++u) {
            for (uint32_t o = 0U; o < NSO; ++o) {
                const uint32_t k0 = 16U * o;
                const uint32_t nk = (KT - k0 < 16U) ? (KT - k0) : 16U;

                // ---- D2: forced-exponent unpack + SFPLUTFP32 via SFPLOADMACRO -> BF16 cb_dec ----
                {
                    DeviceZoneScopedN("ed_d2");
                    reconfig_data_format_srca(CB_W);
                    copy_init(CB_W);
                    pack_reconfig_data_format(CB_DEC);

                    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
                    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
                    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));

                    cb_wait_front(CB_W, KB);
                    cb_reserve_back(CB_DEC, KB);
                    uint32_t c0 = 0U;
                    for (; c0 + 4U <= nk; c0 += 4U) {
                        tile_regs_acquire();
                        for (uint32_t i = 0U; i < 4U; ++i) {
                            copy_tile(CB_W, c0 + i, i);
                        }
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::bs_lut4_mac<4>, 0, VectorMode::RC_custom)));
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0U; i < 4U; ++i) {
                            pack_tile(i, CB_DEC);
                        }
                        tile_regs_release();
                    }
                    if (c0 < nk) {  // nk is always even (K % 64 == 0), so remaining count is 2
                        tile_regs_acquire();
                        copy_tile(CB_W, c0, 0);
                        copy_tile(CB_W, c0 + 1U, 1);
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::bs_lut4_mac<2>, 0, VectorMode::RC_custom)));
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0, CB_DEC);
                        pack_tile(1, CB_DEC);
                        tile_regs_release();
                    }

                    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
                    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(0)));
                    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));

                    cb_pop_front(CB_W, KB);
                    cb_push_back(CB_DEC, KB);
                }

                // ---- M: swapped HiFi2 matmul, 32-element E8M0 scale apply, transpose_dest, column sums ----
                {
                    DeviceZoneScopedN("ed_m");
                    cb_wait_front(CB_DEC, KB);
                    cb_wait_front(CB_S, 1);

                    tile_regs_acquire();

                    // Load BF16 S^T into Dst[1] once for all token-pair passes of this chunk.
                    reconfig_data_format_srca(CB_S);
                    copy_init(CB_S);
                    copy_tile(CB_S, 0, 1);

                    // Initialize Dst[3] (stripe accumulator when NSO == 1, expert partial Y_u when NSO > 1)
                    // and zero Dst[0] (P^T).
                    if constexpr (NSO == 1U) {
                        if (u == 0U) {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_zero03, 0, VectorMode::RC_custom)));
                        } else {
                            cb_wait_front(CB_ACC, 1);
                            reconfig_data_format_srca(CB_ACC);
                            copy_init(CB_ACC);
                            copy_tile(CB_ACC, 0, 3);
                            cb_pop_front(CB_ACC, 1);
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_zero0, 0, VectorMode::RC_custom)));
                        }
                    } else {
                        if (o == 0U) {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_zero03, 0, VectorMode::RC_custom)));
                        } else {
                            cb_wait_front(CB_Y, 1);
                            reconfig_data_format_srca(CB_Y);
                            copy_init(CB_Y);
                            copy_tile(CB_Y, 0, 3);
                            cb_pop_front(CB_Y, 1);
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_zero0, 0, VectorMode::RC_custom)));
                        }
                    }
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));

                    for (uint32_t p = 0U; p < n_passes; ++p) {
                        const uint32_t has_r1 = (((2U * p) + 1U) < m_live) ? 1U : 0U;
                        cb_wait_front(CB_A, KB);
                        reconfig_data_format(CB_A, CB_DEC);
                        matmul_init(CB_DEC, CB_A, 1);
                        for (uint32_t k = 0U; k < nk; ++k) {
                            matmul_tiles(CB_DEC, CB_A, k, k, 0);
                        }
                        cb_pop_front(CB_A, KB);

                        if (has_r1 != 0U) {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_scale_mul_zero0, 0, VectorMode::RC_custom)));
                        } else {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_scale_mul_zero0_n1, 0, VectorMode::RC_custom)));
                        }
                        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));

                        transpose_dest_init<true, true>();
                        transpose_dest<true, true>(2);

                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::bs_reduce_add_r0, 0, VectorMode::RC_custom, p)));
                        if (has_r1 != 0U) {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                ckernel::sfpu::bs_reduce_add_r1, 0, VectorMode::RC_custom, p)));
                        }
                        if (p + 1U < n_passes) {
                            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                        }
                    }

                    uint32_t pack_src = 3U;
                    uint32_t out_cb = CB_OUT;
                    if constexpr (NSO == 1U) {
                        out_cb = (u + 1U == active) ? CB_OUT : CB_ACC;
                    } else {
                        if (o + 1U < NSO) {
                            out_cb = CB_Y;
                        } else {
                            out_cb = (u + 1U == active) ? CB_OUT : CB_ACC;
                            if (u > 0U) {
                                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                                cb_wait_front(CB_ACC, 1);
                                reconfig_data_format_srca(CB_ACC);
                                copy_init(CB_ACC);
                                copy_tile(CB_ACC, 0, 0);
                                cb_pop_front(CB_ACC, 1);
                                MATH((_llk_math_eltwise_unary_sfpu_params_(
                                    ckernel::sfpu::bs_add_dst3_to_dst0, 0, VectorMode::RC_custom)));
                                pack_src = 0U;
                            }
                        }
                    }

                    tile_regs_commit();
                    cb_reserve_back(out_cb, 1);
                    tile_regs_wait();
                    pack_reconfig_data_format(out_cb);
                    pack_tile(pack_src, out_cb);
                    tile_regs_release();
                    cb_push_back(out_cb, 1);

                    cb_pop_front(CB_DEC, KB);
                    cb_pop_front(CB_S, 1);
                }
            }
        }
    }
}
