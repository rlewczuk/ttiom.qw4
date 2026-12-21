// SPDX-License-Identifier: Apache-2.0
// NCRISC bank-local N-major DRAM weight reader for dense_stream split-K tasks. Each task reads only its
// [k_start, k_end) slice from the owning bank's packed shard (no padded or unused columns).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t READ_NOC = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK_TILES = get_compile_time_arg_val(4);

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tasks = get_arg_val<uint32_t>(1);
    constexpr uint32_t TASK_BASE = 2;

    if (num_tasks == 0) {
        return;
    }

    DeviceZoneScopedN("ds_splitk_rd");
    for (uint32_t t = 0; t < num_tasks; ++t) {
        const uint32_t bank_id = get_arg_val<uint32_t>(TASK_BASE + 4 * t + 0);
        const uint32_t n_local = get_arg_val<uint32_t>(TASK_BASE + 4 * t + 1);
        const uint32_t k_start = get_arg_val<uint32_t>(TASK_BASE + 4 * t + 2);
        const uint32_t k_end = get_arg_val<uint32_t>(TASK_BASE + 4 * t + 3);
        const uint32_t len = k_end - k_start;
        if (len == 0) {
            continue;
        }
        // Reserve/push the full CB capacity so the fifo write pointer wraps to base after every task;
        // only the task's `len` tiles are read from DRAM (no padded or unused columns).
        cb_reserve_back(CB_W, CHUNK_TILES);
        const uint64_t offset = (static_cast<uint64_t>(n_local) * KT + k_start) * W_TILE_BYTES;
        const uint64_t dram_noc =
            get_noc_addr_from_bank_id<true>(bank_id, w_addr + static_cast<uint32_t>(offset), READ_NOC);
        noc_async_read(dram_noc, get_write_ptr(CB_W), len * W_TILE_BYTES, READ_NOC);
        noc_async_read_barrier(READ_NOC);
        cb_push_back(CB_W, CHUNK_TILES);
    }
}
