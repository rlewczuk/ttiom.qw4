// SPDX-License-Identifier: Apache-2.0
// TRISC compute kernel for multi-row gr_down (M_TILES > 1):
//   - Pins CB_W (NT * KT_PER_WORKER tiles) across all m in [0, M_TILES).
//   - Phase 1: batches N tiles 4 at a time in DST0..DST3 while preserving exact k = 0..KT_PER_WORKER-1 FPU order.
//   - Phase 2 (reducers): exact cid = 0..TOTAL_CORES-1 FP32 reduction + SiLU / 2*sigmoid, popping CB_RECV before
//     pushing CB_OUT so BRISC can immediately ack slot (m & 1).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(6);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(7);

    constexpr uint32_t TOTAL_W_TILES = NT * KT_PER_WORKER;
    constexpr uint32_t TWO_F32_BITS = 0x40000000U;  // 2.0f

    const uint32_t reduce_n = get_arg_val<uint32_t>(0);
    const uint32_t m_count = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_PART);
    matmul_init(CB_IN0, CB_W, 0);
    pack_reconfig_data_format(CB_PART);
    cb_wait_front(CB_W, TOTAL_W_TILES);
#ifdef GR_Q8
    constexpr uint32_t CB_SCALE = 5;
    cb_wait_front(CB_SCALE, TOTAL_W_TILES);
#endif

    DeviceZoneScopedN("gr_down_mr_compute");
    for (uint32_t m = 0; m < m_count; ++m) {
        if (m > 0U && reduce_n < NT) {
            reconfig_data_format(CB_W, CB_IN0);
            matmul_init(CB_IN0, CB_W, 0);
            pack_reconfig_data_format(CB_PART);
        }

        cb_wait_front(CB_IN0, KT_PER_WORKER);

#ifdef GR_Q8
        gr_q8_partials<NT, KT_PER_WORKER, KT_PER_WORKER, true>();
#else
        // Phase 1: 4-tile N-batched split-K matmul preserving exact k = 0..KT_PER_WORKER-1 FPU order.
        for (uint32_t n0 = 0; n0 < NT; n0 += 4U) {
            const uint32_t batch = (NT - n0 >= 4U) ? 4U : (NT - n0);
            tile_regs_acquire();
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t w_base = (n0 + b) * KT_PER_WORKER;
                for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                    matmul_tiles(CB_IN0, CB_W, k, w_base + k, b);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_PART, batch);
            for (uint32_t b = 0; b < batch; ++b) {
                pack_tile(b, CB_PART);
            }
            tile_regs_release();
            cb_push_back(CB_PART, batch);
        }

#endif
        cb_pop_front(CB_IN0, KT_PER_WORKER);

        // Phase 2: fixed-order FP32 split-K reduction + fused SiLU / 2*sigmoid epilogue.
        if (reduce_n < NT) {
            cb_wait_front(CB_RECV, TOTAL_CORES);
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();

            reconfig_data_format_srca(CB_RECV);
            copy_init(CB_RECV);
            copy_tile(CB_RECV, 0, 0);
            uint32_t cid = 1;
            while (cid < TOTAL_CORES) {
                const uint32_t batch = (TOTAL_CORES - cid >= 3U) ? 3U : (TOTAL_CORES - cid);
                if (cid > 1U) {
                    copy_init(CB_RECV);
                }
                for (uint32_t j = 0; j < batch; ++j) {
                    copy_tile(CB_RECV, cid + j, 1 + j);
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < batch; ++j) {
                    add_binary_tile(0, 1 + j, 0);
                }
                cid += batch;
            }

            if (reduce_n < 8U) {
                silu_tile_init();
                silu_tile(0);
            } else {
                sigmoid_tile_init<false>();
                sigmoid_tile<VectorMode::RC, false>(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, TWO_F32_BITS);
            }

            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            pack_tile(0, CB_OUT);
            tile_regs_release();
            // Pop CB_RECV before pushing CB_OUT so BRISC can immediately ack this slot.
            cb_pop_front(CB_RECV, TOTAL_CORES);
            cb_push_back(CB_OUT, 1);
        }
    }

#ifdef GR_Q8
    cb_pop_front(CB_SCALE, TOTAL_W_TILES);
#endif
    cb_pop_front(CB_W, TOTAL_W_TILES);
}
