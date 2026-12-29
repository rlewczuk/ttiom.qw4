// SPDX-License-Identifier: Apache-2.0
// TRISC: 2D-multicast chunk matmul compute with matched in0_block_w FP32 DEST + packer_l1_acc accumulation.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_BLOCK_H = get_compile_time_arg_val(4);
    constexpr uint32_t OUT_BLOCK_W = get_compile_time_arg_val(5);
    constexpr uint32_t SUBBLOCK_H = get_compile_time_arg_val(6);
    constexpr uint32_t SUBBLOCK_W = get_compile_time_arg_val(7);
    constexpr uint32_t IN0_BLOCK_W = get_compile_time_arg_val(8);
    constexpr uint32_t NUM_BLOCKS_H = get_compile_time_arg_val(9);
    constexpr uint32_t NUM_BLOCKS_W = get_compile_time_arg_val(10);
    constexpr uint32_t NUM_BLOCKS_K = get_compile_time_arg_val(11);

    constexpr uint32_t IN0_BLOCK_TILES = OUT_BLOCK_H * IN0_BLOCK_W;
    constexpr uint32_t W_BLOCK_TILES = IN0_BLOCK_W * OUT_BLOCK_W;
    constexpr uint32_t SUBBLOCK_TILES = SUBBLOCK_H * SUBBLOCK_W;
    constexpr uint32_t NUM_SUB_H = OUT_BLOCK_H / SUBBLOCK_H;
    constexpr uint32_t NUM_SUB_W = OUT_BLOCK_W / SUBBLOCK_W;

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_OUT);
    matmul_block_init(CB_IN0, CB_W, false, SUBBLOCK_W, SUBBLOCK_H, IN0_BLOCK_W);

    DeviceZoneScopedN("ds_chunk_mm");
    for (uint32_t bh = 0; bh < NUM_BLOCKS_H; ++bh) {
        for (uint32_t bw = 0; bw < NUM_BLOCKS_W; ++bw) {
            for (uint32_t bk = 0; bk < NUM_BLOCKS_K; ++bk) {
                const bool first = (bk == 0U);
                const bool last = (bk + 1U == NUM_BLOCKS_K);
                const bool reload = (NUM_BLOCKS_K > 1U) && last;

                cb_wait_front(CB_IN0, IN0_BLOCK_TILES);
                cb_wait_front(CB_W, W_BLOCK_TILES);

                uint32_t in0_sub_off = 0;
                for (uint32_t sbh = 0; sbh < NUM_SUB_H; ++sbh) {
                    uint32_t w_sub_off = 0;
                    for (uint32_t sbw = 0; sbw < NUM_SUB_W; ++sbw) {
                        if (!first && !last) {
                            // Drain previous K-block's L1 partial so reserve_back lands on the same L1 slot.
                            cb_wait_front(CB_PART, SUBBLOCK_TILES);
                            cb_pop_front(CB_PART, SUBBLOCK_TILES);
                        }
                        tile_regs_acquire();
                        if (reload) {
                            reconfig_data_format_srca(CB_W, CB_PART);
                            copy_init(CB_PART);
                            cb_wait_front(CB_PART, SUBBLOCK_TILES);
                            copy_block(CB_PART, 0, 0, SUBBLOCK_TILES);
                            cb_pop_front(CB_PART, SUBBLOCK_TILES);
                            reconfig_data_format_srca(CB_PART, CB_W);
                            matmul_block_init(CB_IN0, CB_W, false, SUBBLOCK_W, SUBBLOCK_H, IN0_BLOCK_W);
                        }
                        uint32_t in0_idx = in0_sub_off;
                        uint32_t w_idx = w_sub_off;
                        for (uint32_t k = 0; k < IN0_BLOCK_W; ++k) {
                            matmul_block(CB_IN0, CB_W, in0_idx, w_idx, 0, false, SUBBLOCK_W, SUBBLOCK_H, IN0_BLOCK_W);
                            in0_idx += 1U;
                            w_idx += OUT_BLOCK_W;
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        if (last) {
                            cb_reserve_back(CB_OUT, SUBBLOCK_TILES);
                            pack_reconfig_data_format(CB_OUT);
                            pack_reconfig_l1_acc(0);
                            pack_block(0, CB_OUT, SUBBLOCK_TILES);
                            tile_regs_release();
                            cb_push_back(CB_OUT, SUBBLOCK_TILES);
                        } else {
                            cb_reserve_back(CB_PART, SUBBLOCK_TILES);
                            pack_reconfig_data_format(CB_PART);
                            pack_reconfig_l1_acc(first ? 0U : 1U);
                            pack_block(0, CB_PART, SUBBLOCK_TILES);
                            tile_regs_release();
                            cb_push_back(CB_PART, SUBBLOCK_TILES);
                        }
                        w_sub_off += SUBBLOCK_W;
                    }
                    in0_sub_off += SUBBLOCK_H * IN0_BLOCK_W;
                }
                cb_pop_front(CB_IN0, IN0_BLOCK_TILES);
                cb_pop_front(CB_W, W_BLOCK_TILES);
            }
        }
    }
}
