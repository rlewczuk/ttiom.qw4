// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0) for 64-core gr_read (8 cores/DRAM bank):
//   - 16 GrDown worker cores (local_sub == 0): streams w_down_inject (16 K-tiles/worker x DOWN_NT = 144 tiles).
//   - All 64 cores: streams w_up (4 N-tiles/core x 8 K-tiles = 32 contiguous tiles) from local DRAM bank.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(0);
    constexpr uint32_t DOWN_NT = get_compile_time_arg_val(1);
    constexpr uint32_t DOWN_KT_PER_BANK = get_compile_time_arg_val(2);
    constexpr uint32_t DOWN_KT_PER_WORKER = get_compile_time_arg_val(3);
    constexpr uint32_t W_DOWN_TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(5);
    constexpr uint32_t UP_KT = get_compile_time_arg_val(6);
    constexpr uint32_t UP_NT_PER_CORE = get_compile_time_arg_val(7);
    constexpr uint32_t W_UP_TILE_BYTES = get_compile_time_arg_val(8);

    constexpr uint32_t UP_TOTAL_TILES = UP_NT_PER_CORE * UP_KT;
    constexpr uint32_t UP_TOTAL_BYTES = UP_TOTAL_TILES * W_UP_TILE_BYTES;

    const uint32_t w_down_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t down_bank_k_start = get_arg_val<uint32_t>(3);
    const uint32_t up_n_start = get_arg_val<uint32_t>(4);

    // Phase 1: stream w_down_inject (16 K-tiles per N-tile) on the 16 GrDown worker cores (local_sub == 0).
    const uint32_t is_down_worker = get_arg_val<uint32_t>(5);
    if (is_down_worker != 0U) {
        constexpr uint32_t DOWN_N_BYTES = DOWN_KT_PER_WORKER * W_DOWN_TILE_BYTES;
        for (uint32_t n = 0; n < DOWN_NT; ++n) {
            cb_reserve_back(CB_W_DOWN, DOWN_KT_PER_WORKER);
            const uint32_t tile_off = n * DOWN_KT_PER_BANK + down_bank_k_start;
            const uint64_t dram_noc =
                get_noc_addr_from_bank_id<true>(bank_id, w_down_addr + tile_off * W_DOWN_TILE_BYTES);
            noc_async_read(dram_noc, get_write_ptr(CB_W_DOWN), DOWN_N_BYTES);
            noc_async_read_barrier();
            cb_push_back(CB_W_DOWN, DOWN_KT_PER_WORKER);
        }
    }

    // Phase 2: stream w_up (32 contiguous tiles in one burst).
    {
        const uint32_t up_tile_off = up_n_start * UP_KT;
        cb_reserve_back(CB_W_UP, UP_TOTAL_TILES);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + up_tile_off * W_UP_TILE_BYTES),
            get_write_ptr(CB_W_UP),
            UP_TOTAL_BYTES);
        noc_async_read_barrier();
        cb_push_back(CB_W_UP, UP_TOTAL_TILES);
    }
}
