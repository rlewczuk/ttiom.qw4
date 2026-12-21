// SPDX-License-Identifier: Apache-2.0
// TRISC compute for dense_stream split-K: each task produces an FP32 partial tile; each owned output tile is
// reduced in fixed ascending partition order into FP32 DEST and packed once to the requested output dtype.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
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
    constexpr uint32_t KT = get_compile_time_arg_val(5);
    constexpr uint32_t SPLIT_K = get_compile_time_arg_val(6);
    constexpr uint32_t CHUNK_TILES = get_compile_time_arg_val(7);

    const uint32_t num_tasks = get_arg_val<uint32_t>(0);
    const uint32_t owned_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t TASK_BASE = 2;

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_OUT);
    matmul_init(CB_IN0, CB_W, 0);
    cb_wait_front(CB_IN0, KT);

    if (num_tasks > 0) {
        DeviceZoneScopedN("ds_splitk_mm");
        for (uint32_t t = 0; t < num_tasks; ++t) {
            const uint32_t k_start = get_arg_val<uint32_t>(TASK_BASE + 2 * t + 0);
            const uint32_t k_end = get_arg_val<uint32_t>(TASK_BASE + 2 * t + 1);
            const uint32_t len = k_end - k_start;
            cb_wait_front(CB_W, CHUNK_TILES);
            tile_regs_acquire();
            for (uint32_t j = 0; j < len; ++j) {
                matmul_tiles(CB_IN0, CB_W, k_start + j, j, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_PART, 1);
            pack_reconfig_data_format(CB_PART);
            pack_tile(0, CB_PART);
            tile_regs_release();
            cb_push_back(CB_PART, 1);
            cb_pop_front(CB_W, CHUNK_TILES);
        }
    }

    if (owned_count > 0) {
        DeviceZoneScopedN("ds_splitk_red");
        const uint32_t own_slots = owned_count * SPLIT_K;
        cb_wait_front(CB_RECV, own_slots);
        for (uint32_t j = 0; j < owned_count; ++j) {
            const uint32_t base = j * SPLIT_K;
            tile_regs_acquire();
            reconfig_data_format_srca(CB_RECV);
            copy_init(CB_RECV);
            copy_tile(CB_RECV, base, 0);
            uint32_t p = 1;
            while (p < SPLIT_K) {
                const uint32_t batch = (SPLIT_K - p >= 3U) ? 3U : (SPLIT_K - p);
                if (p > 1) {
                    copy_init(CB_RECV);
                }
                for (uint32_t u = 0; u < batch; ++u) {
                    copy_tile(CB_RECV, base + p + u, 1 + u);
                }
                add_binary_tile_init();
                for (uint32_t u = 0; u < batch; ++u) {
                    add_binary_tile(0, 1 + u, 0);
                }
                p += batch;
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            pack_reconfig_l1_acc(0);
            cb_reserve_back(CB_OUT, 1);
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
        cb_pop_front(CB_RECV, own_slots);
    }

    cb_pop_front(CB_IN0, KT);
}
