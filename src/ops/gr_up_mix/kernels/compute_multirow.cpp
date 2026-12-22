// SPDX-License-Identifier: Apache-2.0
// TRISC: multi-row compute kernel for gr_up_mix (M_TILES > 1).
//   - Pins CB_W (NT_PER_CORE * KT tiles) across all m in [0, M_TILES).
//   - Phase 1: exact k = 0..7 matmul + accurate sigmoid -> pack FP32 g to CB_PART.
//   - Phase 2: exact s = 0..3 stream mix -> pop CB_XN and CB_RECV before pushing CB_OUT_*.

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
    constexpr uint32_t NT_PER_CORE = get_compile_time_arg_val(10);

    constexpr uint32_t TOTAL_W_TILES = NT_PER_CORE * KT;
    constexpr uint32_t NUM_GROUPS = NT_PER_CORE / 4U;

    const uint32_t m_count = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_W, CB_ACT, CB_PART);
    matmul_init(CB_ACT, CB_W, 0);
    pack_reconfig_data_format(CB_PART);
    cb_wait_front(CB_W, TOTAL_W_TILES);

    DeviceZoneScopedN("gr_up_mix_mr_compute");
    for (uint32_t m = 0; m < m_count; ++m) {
        if (m > 0U) {
            reconfig_data_format(CB_W, CB_ACT);
            matmul_init(CB_ACT, CB_W, 0);
            pack_reconfig_data_format(CB_PART);
        }

        cb_wait_front(CB_ACT, KT);

        // Phase 1: 4 groups of 4 N-tiles, exact k = 0..KT-1 matmul + accurate sigmoid.
#ifdef GR_Q8
        project_q8<CB_ACT, CB_W, CB_PART, KT, NT_PER_CORE, true>();
#else
        sigmoid_tile_init<false>();
        for (uint32_t grp = 0; grp < NUM_GROUPS; ++grp) {
            const uint32_t w_grp_base = grp * 4U * KT;
            tile_regs_acquire();
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_tiles(CB_ACT, CB_W, k, w_grp_base + 0U * KT + k, 0);
                matmul_tiles(CB_ACT, CB_W, k, w_grp_base + 1U * KT + k, 1);
            }
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_tiles(CB_ACT, CB_W, k, w_grp_base + 2U * KT + k, 2);
                matmul_tiles(CB_ACT, CB_W, k, w_grp_base + 3U * KT + k, 3);
            }

            sigmoid_tile<VectorMode::RC, false>(0);
            sigmoid_tile<VectorMode::RC, false>(1);
            sigmoid_tile<VectorMode::RC, false>(2);
            sigmoid_tile<VectorMode::RC, false>(3);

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
        cb_pop_front(CB_ACT, KT);

        // Phase 2: multiply g_s * xn_s and combine 4 streams in strict order s = 0..3.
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

        // Pop CB_XN and CB_RECV before pushing CB_OUT_* so BRISC can immediately ack this slot.
        cb_pop_front(CB_XN, 16);
        cb_pop_front(CB_RECV, 16);
        if constexpr (PACK_FP32 != 0) {
            cb_push_back(CB_OUT_FP32, 4);
        }
        if constexpr (PACK_BF16 != 0) {
            cb_push_back(CB_OUT_BF16, 4);
        }
    }

    cb_pop_front(CB_W, TOTAL_W_TILES);
}
