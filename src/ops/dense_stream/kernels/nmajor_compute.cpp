// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/kernels_mega/direct_nmajor_compute.cpp (Apache-2.0): TRISC N-major streaming matmul compute.
// Optional matched K-block accumulation (ACCUM_K_BLOCK > 0) folds FP32 DEST block sums through an FP32 L1
// partial in ascending block order using packer_l1_acc, then reloads the partial for the final block.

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
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(3);
    constexpr uint32_t KT = get_compile_time_arg_val(4);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(5);
    constexpr uint32_t ACCUM_K_BLOCK = get_compile_time_arg_val(6);
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;
    constexpr uint32_t NUM_BLOCKS = ACCUM_K_BLOCK > 0 ? (KT / ACCUM_K_BLOCK) : 1U;

    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t n_cnt = get_arg_val<uint32_t>(0);

    if (n_cnt == 0U && start == 0xFFFFU) {
        return;
    }

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_OUT);
    matmul_init(CB_IN0, CB_W, 0);
    constexpr bool STREAM_X = get_compile_time_arg_val(8);
    if constexpr (!STREAM_X) {
        cb_wait_front(CB_IN0, KT);
    }

    if (n_cnt > 0) {
        DeviceZoneScopedN("ds_nmajor_mm");
        if constexpr (NUM_BLOCKS == 1U) {
            for (uint32_t ni = 0; ni < n_cnt; ++ni) {
                tile_regs_acquire();
                for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                    const uint32_t k0 = c * BLK_K;
                    if constexpr (STREAM_X) {
                        cb_wait_front(CB_IN0, BLK_K);
                    }
                    cb_wait_front(CB_W, BLK_K);
                    for (uint32_t j = 0; j < BLK_K; ++j) {
                        const uint32_t x = get_compile_time_arg_val(7) ? (start + k0 + j) % KT : k0 + j;
                        matmul_tiles(CB_IN0, CB_W, STREAM_X ? j : x, j, 0);
                    }
                    if constexpr (STREAM_X) {
                        cb_pop_front(CB_IN0, BLK_K);
                    }
                    cb_pop_front(CB_W, BLK_K);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(CB_OUT, 1);
                pack_reconfig_data_format(CB_OUT);
                pack_tile(0, CB_OUT);
                tile_regs_release();
                cb_push_back(CB_OUT, 1);
            }
        } else {
            for (uint32_t ni = 0; ni < n_cnt; ++ni) {
                for (uint32_t blk = 0; blk < NUM_BLOCKS; ++blk) {
                    const bool last = (blk + 1 == NUM_BLOCKS);
                    if (blk > 0 && !last) {
                        // Drain the previous block's L1 partial; its L1 content stays at the 1-tile CB base.
                        cb_wait_front(CB_PART, 1);
                        cb_pop_front(CB_PART, 1);
                    }
                    tile_regs_acquire();
                    if (last) {
                        reconfig_data_format_srca(CB_PART);
                        copy_init(CB_PART);
                        cb_wait_front(CB_PART, 1);
                        copy_tile(CB_PART, 0, 0);
                        cb_pop_front(CB_PART, 1);
                        reconfig_data_format<SrcOrder::Reverse>(CB_IN0, CB_W);
                        matmul_init(CB_IN0, CB_W, 0);
                    }
                    const uint32_t k0 = blk * ACCUM_K_BLOCK;
                    for (uint32_t j = 0; j < ACCUM_K_BLOCK; ++j) {
                        const uint32_t k = k0 + j;
                        if (k % BLK_K == 0) {
                            cb_wait_front(CB_W, BLK_K);
                        }
                        matmul_tiles(CB_IN0, CB_W, k, k % BLK_K, 0);
                        if (k % BLK_K == BLK_K - 1) {
                            cb_pop_front(CB_W, BLK_K);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (!last) {
                        cb_reserve_back(CB_PART, 1);
                        pack_reconfig_data_format(CB_PART);
                        pack_reconfig_l1_acc(blk == 0 ? 0U : 1U);
                        pack_tile(0, CB_PART);
                        tile_regs_release();
                        cb_push_back(CB_PART, 1);
                    } else {
                        cb_reserve_back(CB_OUT, 1);
                        pack_reconfig_data_format(CB_OUT);
                        pack_reconfig_l1_acc(0);
                        pack_tile(0, CB_OUT);
                        tile_regs_release();
                        cb_push_back(CB_OUT, 1);
                    }
                }
            }
        }
    }

    if constexpr (!STREAM_X) {
        cb_pop_front(CB_IN0, KT);
    }
}
