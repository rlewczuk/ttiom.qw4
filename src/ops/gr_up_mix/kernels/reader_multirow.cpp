// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): BankLocalNMajor DRAM weight reader for multi-row gr_up_mix.
// Pins this worker's entire NT_PER_CORE * KT weight slice in CB_W once across all M_tiles row tiles.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT_PER_CORE = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(3);

    constexpr uint32_t TOTAL_W_TILES = NT_PER_CORE * KT;
    constexpr uint32_t CHUNK_N = 4;
    constexpr uint32_t CHUNK_TILES = CHUNK_N * KT;
    constexpr uint32_t CHUNK_BYTES = CHUNK_TILES * W_TILE_BYTES;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank_id = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);

    DeviceZoneScopedN("gr_up_mix_mr_rd");
    cb_reserve_back(CB_W, TOTAL_W_TILES);
    uint32_t dst = get_write_ptr(CB_W);
    uint32_t tile_off = n_start * KT;
    for (uint32_t n = 0; n < NT_PER_CORE; n += CHUNK_N) {
        const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
        noc_async_read(dram_noc, dst, CHUNK_BYTES);
        dst += CHUNK_BYTES;
        tile_off += CHUNK_TILES;
    }
    noc_async_read_barrier();
    cb_push_back(CB_W, TOTAL_W_TILES);
#ifdef GR_Q8
    read_scales(bank_id, get_arg_val<uint32_t>(3), n_start * KT, TOTAL_W_TILES);
    const uint32_t m_count = get_arg_val<uint32_t>(4);
    for (uint32_t m = 0; m < m_count; ++m) {
        for (uint32_t n = 0; n < NT_PER_CORE; n += 2) {
            expand_scales(n * KT, 2 * KT);
        }
    }
#endif
}
