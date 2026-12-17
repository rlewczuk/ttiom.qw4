// SPDX-License-Identifier: Apache-2.0
// TRISC rotating-bank streaming matmul compute (FP32 Dest acc, exact FP32 L1 partials when valid_cols > 4).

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

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t KT = get_compile_time_arg_val(4);
    constexpr uint32_t CHUNK_COLS = get_compile_time_arg_val(5);
    constexpr uint32_t GROUP_K = get_compile_time_arg_val(6);
    constexpr uint32_t USE_PART = get_compile_time_arg_val(7);

    constexpr uint32_t NUM_GROUPS = KT / GROUP_K;
    constexpr uint32_t DST_CAP = 4;  // fp32_dest_acc_en = true holds 4 tiles per acquire

    const uint32_t valid_cols = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_OUT);
    matmul_init(CB_IN0, CB_W, 0);
    cb_wait_front(CB_IN0, KT);

    if (valid_cols > 0) {
        DeviceZoneScopedN("ds_rot_mm");
        if constexpr (USE_PART == 0) {
            // valid_cols <= 4: keep all output accumulators in DST across the entire K reduction.
            tile_regs_acquire();
            for (uint32_t g = 0; g < NUM_GROUPS; ++g) {
                for (uint32_t h = 0; h < GROUP_K; ++h) {
                    const uint32_t k_idx = g * GROUP_K + h;
                    for (uint32_t col = 0; col < valid_cols; col += CHUNK_COLS) {
                        const uint32_t chunk = (col + CHUNK_COLS <= valid_cols) ? CHUNK_COLS : (valid_cols - col);
                        cb_wait_front(CB_W, CHUNK_COLS);
                        for (uint32_t u = 0; u < chunk; ++u) {
                            matmul_tiles(CB_IN0, CB_W, k_idx, u, col + u);
                        }
                        cb_pop_front(CB_W, CHUNK_COLS);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_OUT, valid_cols);
            pack_reconfig_data_format(CB_OUT);
            for (uint32_t c = 0; c < valid_cols; ++c) {
                pack_tile(c, CB_OUT);
            }
            tile_regs_release();
            cb_push_back(CB_OUT, valid_cols);
        } else {
            // valid_cols > 4: stream exact FP32 partials through CB_PART (UnpackToDestFp32).
            for (uint32_t g = 0; g < NUM_GROUPS; ++g) {
                for (uint32_t h = 0; h < GROUP_K; ++h) {
                    const uint32_t k_idx = g * GROUP_K + h;
                    const bool first_k = (k_idx == 0);
                    const bool last_k = (k_idx + 1 == KT);
                    const uint32_t dst_cb = last_k ? CB_OUT : CB_PART;

                    for (uint32_t col = 0; col < valid_cols; col += CHUNK_COLS) {
                        const uint32_t chunk = (col + CHUNK_COLS <= valid_cols) ? CHUNK_COLS : (valid_cols - col);
                        cb_wait_front(CB_W, CHUNK_COLS);
                        for (uint32_t off = 0; off < chunk; off += DST_CAP) {
                            const uint32_t sub = (off + DST_CAP <= chunk) ? DST_CAP : (chunk - off);
                            tile_regs_acquire();
                            if (!first_k) {
                                reconfig_data_format_srca(CB_PART);
                                copy_init(CB_PART);
                                for (uint32_t u = 0; u < sub; ++u) {
                                    cb_wait_front(CB_PART, 1);
                                    copy_tile(CB_PART, 0, u);
                                    cb_pop_front(CB_PART, 1);
                                }
                                reconfig_data_format<SrcOrder::Reverse>(CB_IN0, CB_W);
                                matmul_init(CB_IN0, CB_W, 0);
                            }
                            for (uint32_t u = 0; u < sub; ++u) {
                                matmul_tiles(CB_IN0, CB_W, k_idx, off + u, u);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_reconfig_data_format(dst_cb);
                            for (uint32_t u = 0; u < sub; ++u) {
                                cb_reserve_back(dst_cb, 1);
                                pack_tile(u, dst_cb);
                                cb_push_back(dst_cb, 1);
                            }
                            tile_regs_release();
                        }
                        cb_pop_front(CB_W, CHUNK_COLS);
                    }
                }
            }
        }
    }

    cb_pop_front(CB_IN0, KT);
}
