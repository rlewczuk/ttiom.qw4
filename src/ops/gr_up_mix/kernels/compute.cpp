// SPDX-License-Identifier: Apache-2.0
// TRISC:
//   Phase 1: 4-tile-batched matmul (act @ w_up in K=0..7 order) + accurate sigmoid -> pack FP32 g to CB_PART.
//            Zero unpacker reconfig / matmul_init inside Phase 1.
//   Phase 2: for each of 4 local output tiles, compute 0.25 * sum_{s=0..3} (g_s * xn_s) in strict stream order
//            s = 0..3 -> pack FP32 and/or BF16 outputs.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_gr_up_mix {

using sfpi::dst_reg;
using sfpi::vFloat;

// Phase 1 fast path (1 <= M_live <= 4): accurate FP32 sigmoid on DST0..DST3 for rows 0..3 of all 32 cols
// (Face 0 entries 0,1 and Face 1 entries 8,9; each FP32 tile occupies 32 dst_reg rows).
// Hoists FP32 exp constants out of the loop and uses vConstFloatPrgm1 (1/ln2 from sigmoid_tile_init<false>).
inline void sigmoid_quad_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    const vFloat p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        dst_reg[32 + r] =
            ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[32 + r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        dst_reg[64 + r] =
            ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[64 + r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        dst_reg[96 + r] =
            ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(vFloat(dst_reg[96 + r]), 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
    }
}

// Phase 2 fast path (1 <= M_live <= 4): 2 output tiles batched in DST0 and DST1, scratch in DST2 (g) and DST3 (xn).
template <int OUT_DST, bool FIRST>
inline void mix_one_stream_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    constexpr int base = OUT_DST * 32;
    const vFloat q = 0.25f;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat term = (vFloat(dst_reg[64 + r]) * vFloat(dst_reg[96 + r])) * q;
        if constexpr (FIRST) {
            dst_reg[base + r] = term;
        } else {
            dst_reg[base + r] = vFloat(dst_reg[base + r]) + term;
        }
    }
}

}  // namespace ttiom_gr_up_mix
#endif

namespace {

constexpr uint32_t kOneBits = 0x3F800000U;  // 1.0f for addcmul_tile

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(2);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(3);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(5);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(6);
    constexpr uint32_t PACK_BF16 = get_compile_time_arg_val(7);
    constexpr uint32_t PACK_FP32 = get_compile_time_arg_val(8);
    constexpr uint32_t KT = get_compile_time_arg_val(9);
    constexpr uint32_t BLK_N = get_compile_time_arg_val(10);
    constexpr uint32_t NT_PER_CORE = get_compile_time_arg_val(11);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(12);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(13);

    constexpr uint32_t CHUNK_TILES = BLK_N * KT;  // 2 * 8 = 16
    constexpr uint32_t NUM_GROUPS = NT_PER_CORE / 4;

    compute_kernel_hw_startup(CB_W, CB_ACT, CB_PART);
    matmul_init(CB_ACT, CB_W, 0);
    pack_reconfig_data_format(CB_PART);

    uint32_t m_live = 32;
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_wait_front(CB_LIVE, 1);
        const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        cb_pop_front(CB_LIVE, 1);
    }
    const bool fast_live = (m_live >= 1U && m_live <= 4U);

    cb_wait_front(CB_ACT, KT);

    // Phase 1: 16 N-tiles per core, 4 N-tiles batched per DST acquire, consuming 2-tile weight chunks
    // (32 KiB) so matmul starts after half the initial DRAM burst latency.
    {
        DeviceZoneScopedN("gr_up_mix_p1_mm");
#ifdef GR_Q8
        project_q8<CB_ACT, CB_W, CB_PART, KT, NT_PER_CORE, false>();
#else
        sigmoid_tile_init<false>();
        for (uint32_t grp = 0; grp < NUM_GROUPS; ++grp) {
            tile_regs_acquire();
            cb_wait_front(CB_W, CHUNK_TILES);
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_tiles(CB_ACT, CB_W, k, 0 * KT + k, 0);
                matmul_tiles(CB_ACT, CB_W, k, 1 * KT + k, 1);
            }
            cb_pop_front(CB_W, CHUNK_TILES);

            cb_wait_front(CB_W, CHUNK_TILES);
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_tiles(CB_ACT, CB_W, k, 0 * KT + k, 2);
                matmul_tiles(CB_ACT, CB_W, k, 1 * KT + k, 3);
            }
            cb_pop_front(CB_W, CHUNK_TILES);

            if (fast_live) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_up_mix::sigmoid_quad_live4, 0, VectorMode::None)));
            } else {
                sigmoid_tile<VectorMode::RC, false>(0);
                sigmoid_tile<VectorMode::RC, false>(1);
                sigmoid_tile<VectorMode::RC, false>(2);
                sigmoid_tile<VectorMode::RC, false>(3);
            }

            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_PART, 4);
            pack_tile(0, CB_PART);
            pack_tile(1, CB_PART);
            pack_tile(2, CB_PART);
            pack_tile(3, CB_PART);
            tile_regs_release();
            cb_push_back(CB_PART, 4);
        }
#endif
    }

    // Phase 2: multiply g_s * xn_s and combine 4 streams in strict order s = 0..3 for 4 local output tiles.
    {
        DeviceZoneScopedN("gr_up_mix_p2_mix");
        cb_wait_front(CB_RECV, 16);
        cb_wait_front(CB_XN, 16);
        reconfig_data_format_srca(CB_RECV);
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
        if (fast_live) {
            copy_init(CB_RECV);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            for (uint32_t pair = 0; pair < 2; ++pair) {
                const uint32_t lu0 = pair * 2;
                const uint32_t lu1 = lu0 + 1;
                tile_regs_acquire();
                // Stream 0 for lu0 (DST0) and lu1 (DST1).
                copy_tile(CB_RECV, lu0, 2);
                copy_tile(CB_XN, lu0, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_up_mix::mix_one_stream_live4<0, true>, 0, VectorMode::None)));
                copy_tile(CB_RECV, lu1, 2);
                copy_tile(CB_XN, lu1, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_up_mix::mix_one_stream_live4<1, true>, 0, VectorMode::None)));
                // Streams 1..3 in strict order.
                for (uint32_t s = 1; s < 4; ++s) {
                    copy_tile(CB_RECV, s * 4 + lu0, 2);
                    copy_tile(CB_XN, s * 4 + lu0, 3);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_up_mix::mix_one_stream_live4<0, false>, 0, VectorMode::None)));
                    copy_tile(CB_RECV, s * 4 + lu1, 2);
                    copy_tile(CB_XN, s * 4 + lu1, 3);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_up_mix::mix_one_stream_live4<1, false>, 0, VectorMode::None)));
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (PACK_FP32 != 0) {
                    if constexpr (PACK_BF16 != 0) {
                        pack_reconfig_data_format(CB_OUT_FP32);
                    }
                    pack_tile(0, CB_OUT_FP32);
                    pack_tile(1, CB_OUT_FP32);
                }
                if constexpr (PACK_BF16 != 0) {
                    if constexpr (PACK_FP32 != 0) {
                        pack_reconfig_data_format(CB_OUT_BF16);
                    }
                    pack_tile(0, CB_OUT_BF16);
                    pack_tile(1, CB_OUT_BF16);
                }
                tile_regs_release();
            }
        } else {
            for (uint32_t lu = 0; lu < 4; ++lu) {
                tile_regs_acquire();
                fill_tile_init();
                fill_tile(3, 0.25f);
                copy_init(CB_RECV);
                copy_tile(CB_RECV, 0 * 4 + lu, 1);
                copy_init(CB_XN);
                copy_tile(CB_XN, 0 * 4 + lu, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                mul_binary_tile(1, 3, 0);
                for (uint32_t s = 1; s < 4; ++s) {
                    copy_init(CB_RECV);
                    copy_tile(CB_RECV, s * 4 + lu, 1);
                    copy_init(CB_XN);
                    copy_tile(CB_XN, s * 4 + lu, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);
                    addcmul_tile_init();
                    addcmul_tile<DataFormat::Float32>(0, 1, 3, 0, kOneBits);
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (PACK_FP32 != 0) {
                    if constexpr (PACK_BF16 != 0) {
                        pack_reconfig_data_format(CB_OUT_FP32);
                    }
                    pack_tile(0, CB_OUT_FP32);
                }
                if constexpr (PACK_BF16 != 0) {
                    if constexpr (PACK_FP32 != 0) {
                        pack_reconfig_data_format(CB_OUT_BF16);
                    }
                    pack_tile(0, CB_OUT_BF16);
                }
                tile_regs_release();
            }
        }
        if constexpr (PACK_FP32 != 0) {
            cb_push_back(CB_OUT_FP32, 4);
        }
        if constexpr (PACK_BF16 != 0) {
            cb_push_back(CB_OUT_BF16, 4);
        }
        cb_pop_front(CB_XN, 16);
        cb_pop_front(CB_RECV, 16);
    }

    cb_pop_front(CB_ACT, KT);
}
