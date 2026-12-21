// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/kernels_mega/direct_nmajor_compute.cpp (Apache-2.0): TRISC N-major streaming matmul compute.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    const uint32_t n_cnt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_OUT);
    matmul_init(CB_IN0, CB_W, 0);
    cb_wait_front(CB_IN0, KT);

    if (n_cnt > 0) {
        DeviceZoneScopedN("ds_nmajor_mm");
        for (uint32_t ni = 0; ni < n_cnt; ++ni) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                const uint32_t k0 = c * BLK_K;
                cb_wait_front(CB_W, BLK_K);
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(CB_IN0, CB_W, k0 + j, j, 0);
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
    }

    cb_pop_front(CB_IN0, KT);
}
