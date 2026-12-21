// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model
// (commit c493aefb6a9ebdacf03690d87be5b30199663787), code/models/demos/blackhole/qwen36/tt/packed_matmul.py
// (Apache-2.0): NCRISC (NOC_0) rotating-bank DRAM weight reader.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK_COLS = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t BANKS = get_compile_time_arg_val(4);
    constexpr uint32_t GROUP_K = get_compile_time_arg_val(5);
    constexpr uint32_t COLS_PER_WORKER = get_compile_time_arg_val(6);
    constexpr uint32_t READ_NOC = get_compile_time_arg_val(7);

    constexpr uint32_t NUM_GROUPS = KT / GROUP_K;
    constexpr uint32_t PAGES_PER_WORKER_PER_BANK = (KT / BANKS) * COLS_PER_WORKER;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t worker_id = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);
    const uint32_t n_end = get_arg_val<uint32_t>(3);

    if (n_start >= n_end) {
        return;
    }

    DeviceZoneScopedN("ds_rot_rd");
    const uint32_t valid_cols = n_end - n_start;

    for (uint32_t g = 0; g < NUM_GROUPS; ++g) {
        const uint32_t bank = (worker_id + g) % BANKS;
        const uint32_t group_bank_page = worker_id * PAGES_PER_WORKER_PER_BANK + (g / BANKS) * GROUP_K * valid_cols;
        for (uint32_t h = 0; h < GROUP_K; ++h) {
            const uint32_t row_bank_page = group_bank_page + h * valid_cols;
            for (uint32_t col = 0; col < valid_cols; col += CHUNK_COLS) {
                const uint32_t chunk = (col + CHUNK_COLS <= valid_cols) ? CHUNK_COLS : (valid_cols - col);
                cb_reserve_back(CB_W, CHUNK_COLS);
                const uint64_t dram_noc =
                    get_noc_addr_from_bank_id<true>(bank, w_addr + (row_bank_page + col) * W_TILE_BYTES, READ_NOC);
                noc_async_read(dram_noc, get_write_ptr(CB_W), chunk * W_TILE_BYTES, READ_NOC);
                noc_async_read_barrier(READ_NOC);
                cb_push_back(CB_W, CHUNK_COLS);
            }
        }
    }
}
