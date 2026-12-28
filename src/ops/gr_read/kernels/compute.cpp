// SPDX-License-Identifier: Apache-2.0
// TRISC compute kernel for fused gr_read (GrDown + GrUpMix on Direct16c, R == 32):
//   GrDown Phase 1 (all 16 cores): split-K FP32 DST matmul -> CB_DOWN_PART.
//   GrDown Phase 2 (reducers 0..DOWN_NT-1): fixed-order cid=0..15 FP32 reduction + SiLU (n<8) or 2*sigmoid (n==8).
//   Explicit unpacker/matmul/packer reinit on all 16 cores.
//   GrUpMix Phase 1 (all 16 cores): 4-tile-batched matmul (act @ w_up) + accurate sigmoid -> CB_UP_PART.
//   GrUpMix Phase 2 (all 16 cores): 0.25 * sum_{s=0..3} (g_s * xn_s) in stream order 0..3 -> CB_OUT_FP32/BF16.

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
namespace ttiom_gr_read {

using sfpi::dst_reg;
using sfpi::vFloat;

[[gnu::noipa]] inline void add_batch3(int rows) {
    for (int r = 0; r < rows; ++r) {
        dst_reg[0] = vFloat(dst_reg[0]) + vFloat(dst_reg[32]) + vFloat(dst_reg[64]) + vFloat(dst_reg[96]);
        dst_reg++;
    }
}

[[gnu::noipa]] inline void sigmoid_or_silu_rows(int rows, int mode) {
    // mode: 0 = sigmoid, 1 = 2*sigmoid, 2 = silu (x * sigmoid).
    // Keep p1 and 2.0f as literals so x stays live across _sfpu_sigmoid_prgm_ without exceeding LReg count.
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < rows; ++r) {
        vFloat x = dst_reg[0];
        vFloat y = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(x, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        if (mode == 2) {
            y = x * y;
        } else if (mode == 1) {
            y = y * 2.0f;
        }
        dst_reg[0] = y;
        dst_reg++;
    }
}

[[gnu::noipa]] inline void mix_one_stream_live4(int out_base, bool first) {
    const vFloat q = 0.25f;
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat term = (vFloat(dst_reg[64 + r]) * vFloat(dst_reg[96 + r])) * q;
        if (first) {
            dst_reg[out_base + r] = term;
        } else {
            dst_reg[out_base + r] = vFloat(dst_reg[out_base + r]) + term;
        }
    }
}

[[gnu::noipa]] inline void mix_one_stream(int out_base, int rows, bool first) {
    const vFloat q = 0.25f;
    for (int r = 0; r < rows; ++r) {
        vFloat term = (vFloat(dst_reg[64]) * vFloat(dst_reg[96])) * q;
        if (first) {
            dst_reg[out_base] = term;
        } else {
            dst_reg[out_base] = vFloat(dst_reg[out_base]) + term;
        }
        dst_reg++;
    }
}

}  // namespace ttiom_gr_read
#endif

namespace {

[[gnu::noipa]] void do_matmul_init_shape(
    uint32_t in0, uint32_t in1, uint32_t ct_dim, uint32_t in1_stride, bool half_row) {
    state_configure(in1, in0, __builtin_LINE());
    const uint32_t in0_r_dim = half_row ? 16U : 32U;
    const uint32_t in0_num_faces = half_row ? 2U : 4U;
    UNPACK((llk_unpack_AB_matmul_init_impl(0, ct_dim, 1, in1_stride, 16, 16, 4, in0_num_faces, false, false)));
    MATH((llk_math_matmul_init_impl<MATH_FIDELITY, 0>(in0_r_dim, 32, 32, 32, false, 0, ct_dim, 1)));
}

[[gnu::noipa]] void do_copy_init(uint32_t cb) { copy_init(cb); }

[[gnu::noipa]] void do_copy_tile(uint32_t cb, uint32_t idx, uint32_t dst) { copy_tile(cb, idx, dst); }

[[gnu::noipa]] void do_pack_tile(uint32_t dst, uint32_t cb) { pack_tile(dst, cb); }

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(1);
    constexpr uint32_t CB_DOWN_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_DOWN_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_DOWN_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(5);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(6);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(7);
    constexpr uint32_t CB_UP_PART = get_compile_time_arg_val(8);
    constexpr uint32_t CB_UP_RECV = get_compile_time_arg_val(9);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(10);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(11);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(12);
    constexpr uint32_t DOWN_NT = get_compile_time_arg_val(13);
    constexpr uint32_t DOWN_KT_PER_WORKER = get_compile_time_arg_val(14);
    constexpr uint32_t DOWN_BLK_K = get_compile_time_arg_val(15);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(16);
    constexpr uint32_t UP_KT = get_compile_time_arg_val(17);
    constexpr uint32_t UP_BLK_N = get_compile_time_arg_val(18);
    constexpr uint32_t UP_NT_PER_CORE = get_compile_time_arg_val(19);
    constexpr uint32_t PACK_BF16 = get_compile_time_arg_val(20);
    constexpr uint32_t PACK_FP32 = get_compile_time_arg_val(21);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(22);

    constexpr uint32_t DOWN_CHUNKS_PER_N = DOWN_KT_PER_WORKER / DOWN_BLK_K;
    constexpr uint32_t UP_CHUNK_TILES = UP_BLK_N * UP_KT;
    constexpr uint32_t UP_NUM_GROUPS = UP_NT_PER_CORE / 4;

    const uint32_t reduce_n = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_W_DOWN, CB_IN0, CB_DOWN_PART);
    do_matmul_init_shape(CB_IN0, CB_W_DOWN, 1, 1, false);
    pack_reconfig_data_format(CB_DOWN_PART);

    // ---- GrDown Phase 1: split-K matmul -> CB_DOWN_PART ----
    // Wait for CB_LIVE on TRISC0 before ni=0 so that after ni=0's unpack->math->pack sync, all 3 TRISCs
    // are causally after BRISC's CB_LIVE write and can safely switch ni=1..DOWN_NT-1 to 16x32 half-tile matmul.
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_wait_front(CB_LIVE, 1);
    }
    uint32_t m_live = 32;
    bool fast_live = false;
    bool half_live = false;
    cb_wait_front(CB_IN0, DOWN_KT_PER_WORKER);
    {
        DeviceZoneScopedN("grr_c_down_p1");
#ifdef GR_DOWN_Q8
        using namespace ttiom::ops::q8_code_matmul_kernel_detail;
        for (uint32_t ni = 0; ni < DOWN_NT; ++ni) {
            tile_regs_acquire();
            clear_dst_tile(2);
            for (uint32_t c = 0; c < DOWN_CHUNKS_PER_N; ++c) {
                const uint32_t k0 = c * DOWN_BLK_K;
                cb_wait_front(CB_W_DOWN, DOWN_BLK_K);
                cb_wait_front(CB_DOWN_SCALE, DOWN_BLK_K);
                for (uint32_t j = 0; j < DOWN_BLK_K; ++j) {
                    clear_dst_tile(0);
                    reconfig_data_format_srca(CB_W_DOWN);
                    matmul_init(CB_IN0, CB_W_DOWN, 0);
                    matmul_tiles(CB_IN0, CB_W_DOWN, k0 + j, j, 0);
                    reconfig_data_format_srca(CB_W_DOWN, CB_DOWN_SCALE);
                    copy_init(CB_DOWN_SCALE);
                    copy_tile(CB_DOWN_SCALE, j, 1);
                    apply_scale_accumulate(2, 0, 1);
                }
                cb_pop_front(CB_W_DOWN, DOWN_BLK_K);
                cb_pop_front(CB_DOWN_SCALE, DOWN_BLK_K);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_DOWN_PART, 1);
            pack_reconfig_data_format(CB_DOWN_PART);
            pack_tile(2, CB_DOWN_PART);
            tile_regs_release();
            cb_push_back(CB_DOWN_PART, 1);
        }
#else
        for (uint32_t ni = 0; ni < DOWN_NT; ++ni) {
            if (ni == 1) {
                if constexpr (HAS_LIVE_ROWS != 0) {
                    const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
                    m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
                    fast_live = (m_live >= 1U && m_live <= 4U);
                    half_live = (m_live >= 1U && m_live <= 16U);
                    if (half_live) {
                        do_matmul_init_shape(CB_IN0, CB_W_DOWN, 1, 1, true);
                    }
                }
            }
            tile_regs_acquire();
            for (uint32_t c = 0; c < DOWN_CHUNKS_PER_N; ++c) {
                const uint32_t k0 = c * DOWN_BLK_K;
                cb_wait_front(CB_W_DOWN, DOWN_BLK_K);
                for (uint32_t j = 0; j < DOWN_BLK_K; ++j) {
                    matmul_tiles(CB_IN0, CB_W_DOWN, k0 + j, j, 0);
                }
                cb_pop_front(CB_W_DOWN, DOWN_BLK_K);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_DOWN_PART, 1);
            do_pack_tile(0, CB_DOWN_PART);
            tile_regs_release();
            cb_push_back(CB_DOWN_PART, 1);
        }
#endif
    }
    cb_pop_front(CB_IN0, DOWN_KT_PER_WORKER);

#ifdef GR_DOWN_Q8
    if constexpr (HAS_LIVE_ROWS != 0) {
        const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        fast_live = (m_live >= 1U && m_live <= 4U);
        half_live = (m_live >= 1U && m_live <= 16U);
    }
#endif
    const int sfpu_rows = fast_live ? 2 : 8;
    const auto sfpu_vmode = half_live ? VectorMode::R : VectorMode::RC;

    // ---- GrDown Phase 2: fixed-order FP32 reduction + SiLU / 2*sigmoid ----
    if (reduce_n < DOWN_NT) {
        cb_wait_front(CB_DOWN_RECV, TOTAL_CORES);
        cb_reserve_back(CB_DOWN_OUT, 1);
        tile_regs_acquire();

        reconfig_data_format_srca(CB_DOWN_RECV);
        do_copy_init(CB_DOWN_RECV);
        do_copy_tile(CB_DOWN_RECV, 0, 0);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        for (uint32_t cid = 1; cid < TOTAL_CORES; cid += 3U) {
            do_copy_tile(CB_DOWN_RECV, cid, 1);
            do_copy_tile(CB_DOWN_RECV, cid + 1, 2);
            do_copy_tile(CB_DOWN_RECV, cid + 2, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read::add_batch3, 0, sfpu_vmode, sfpu_rows)));
        }

        if (reduce_n < 8) {
            sigmoid_tile_init<false>();
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_read::sigmoid_or_silu_rows, 0, sfpu_vmode, sfpu_rows, 2)));
        } else if constexpr (DOWN_NT > 8) {
            sigmoid_tile_init<false>();
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_read::sigmoid_or_silu_rows, 0, sfpu_vmode, sfpu_rows, 1)));
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_DOWN_OUT);
        do_pack_tile(0, CB_DOWN_OUT);
        tile_regs_release();
        cb_push_back(CB_DOWN_OUT, 1);
        cb_pop_front(CB_DOWN_RECV, TOTAL_CORES);
    }

    // ---- Transition: explicitly reinitialize unpacker, matmul, and packer on all 16 cores ----
    reconfig_data_format(CB_W_UP, CB_ACT);
#ifdef GR_UP_Q8
    do_matmul_init_shape(CB_ACT, CB_W_UP, 1, 1, false);
#else
    if constexpr (UP_BLK_N == 4U) {
        do_matmul_init_shape(CB_ACT, CB_W_UP, 4, UP_KT, half_live);
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_W_UP, UP_KT)));
    } else {
        do_matmul_init_shape(CB_ACT, CB_W_UP, 1, 1, half_live);
    }
#endif
    pack_reconfig_data_format(CB_UP_PART);

    cb_wait_front(CB_ACT, UP_KT);

    // ---- GrUpMix Phase 1: 4-tile-batched matmul (act @ w_up) + accurate sigmoid ----
    {
        DeviceZoneScopedN("grr_c_up_p1");
#ifdef GR_UP_Q8
        project_q8<CB_ACT, CB_W_UP, CB_UP_PART, UP_KT, UP_NT_PER_CORE, false>();
#else
        sigmoid_tile_init<false>();
        for (uint32_t grp = 0; grp < UP_NUM_GROUPS; ++grp) {
            tile_regs_acquire();
            if constexpr (UP_BLK_N == 4U) {
                cb_wait_front(CB_W_UP, UP_CHUNK_TILES);
                for (uint32_t k = 0; k < UP_KT; ++k) {
                    UNPACK((llk_unpack_AB_matmul(CB_ACT, CB_W_UP, k, k, 4, 1, UP_KT)));
                    MATH((llk_math_matmul<MATH_FIDELITY, 0>(0, 4, 1)));
                }
                cb_pop_front(CB_W_UP, UP_CHUNK_TILES);
            } else {
                for (uint32_t half = 0; half < 2; ++half) {
                    cb_wait_front(CB_W_UP, UP_CHUNK_TILES);
                    const uint32_t d0 = half * 2;
                    for (uint32_t k = 0; k < UP_KT; ++k) {
                        for (uint32_t t = 0; t < 2; ++t) {
                            matmul_tiles(CB_ACT, CB_W_UP, k, t * UP_KT + k, d0 + t);
                        }
                    }
                    cb_pop_front(CB_W_UP, UP_CHUNK_TILES);
                }
            }

            for (uint32_t t = 0; t < 4; ++t) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_read::sigmoid_or_silu_rows, t, sfpu_vmode, sfpu_rows, 0)));
            }

            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_UP_PART, 4);
            for (uint32_t t = 0; t < 4; ++t) {
                do_pack_tile(t, CB_UP_PART);
            }
            tile_regs_release();
            cb_push_back(CB_UP_PART, 4);
        }
#endif
    }

    // ---- GrUpMix Phase 2: 0.25 * sum_{s=0..3} (g_s * xn_s) in strict stream order 0..3 ----
    {
        DeviceZoneScopedN("grr_c_up_p2");
        cb_wait_front(CB_UP_RECV, 16);
        cb_wait_front(CB_XN, 16);
        reconfig_data_format_srca(CB_UP_RECV);
        if constexpr (PACK_FP32 != 0) {
            cb_reserve_back(CB_OUT_FP32, 4);
            if constexpr (PACK_BF16 == 0) {
                pack_reconfig_data_format(CB_OUT_FP32);
            }
        }
        if constexpr (PACK_BF16 != 0) {
            cb_reserve_back(CB_OUT_BF16, 4);
            if constexpr (PACK_FP32 == 0) {
                pack_reconfig_data_format(CB_OUT_BF16);
            }
        }
        do_copy_init(CB_UP_RECV);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        for (uint32_t pair = 0; pair < 2; ++pair) {
            const uint32_t lu0 = pair * 2;
            const uint32_t lu1 = lu0 + 1;
            tile_regs_acquire();
            for (uint32_t s = 0; s < 4; ++s) {
                const bool first = (s == 0);
                do_copy_tile(CB_UP_RECV, s * 4 + lu0, 2);
                do_copy_tile(CB_XN, s * 4 + lu0, 3);
                if (fast_live) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read::mix_one_stream_live4, 0, VectorMode::None, 0, first)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read::mix_one_stream, 0, sfpu_vmode, 0, sfpu_rows, first)));
                }
                do_copy_tile(CB_UP_RECV, s * 4 + lu1, 2);
                do_copy_tile(CB_XN, s * 4 + lu1, 3);
                if (fast_live) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read::mix_one_stream_live4, 0, VectorMode::None, 32, first)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read::mix_one_stream, 0, sfpu_vmode, 32, sfpu_rows, first)));
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (PACK_FP32 != 0) {
                if constexpr (PACK_BF16 != 0) {
                    pack_reconfig_data_format(CB_OUT_FP32);
                }
                do_pack_tile(0, CB_OUT_FP32);
                do_pack_tile(1, CB_OUT_FP32);
            }
            if constexpr (PACK_BF16 != 0) {
                if constexpr (PACK_FP32 != 0) {
                    pack_reconfig_data_format(CB_OUT_BF16);
                }
                do_pack_tile(0, CB_OUT_BF16);
                do_pack_tile(1, CB_OUT_BF16);
            }
            tile_regs_release();
        }
        if constexpr (PACK_FP32 != 0) {
            cb_push_back(CB_OUT_FP32, 4);
        }
        if constexpr (PACK_BF16 != 0) {
            cb_push_back(CB_OUT_BF16, 4);
        }
        cb_pop_front(CB_XN, 16);
        cb_pop_front(CB_UP_RECV, 16);
    }

    cb_pop_front(CB_ACT, UP_KT);
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_pop_front(CB_LIVE, 1);
    }
}
