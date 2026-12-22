// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): BankLocalNMajor DRAM weight reader for gr_up_mix.
// Reuses OP-DENSE-STREAM's bank-local N-major streaming pattern (blk_n * kt tiles per burst).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t BLK_N = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(3);

    constexpr uint32_t CHUNK_TILES = BLK_N * KT;
    constexpr uint32_t CHUNK_BYTES = CHUNK_TILES * W_TILE_BYTES;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank_id = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);
    const uint32_t n_end = get_arg_val<uint32_t>(3);

    DeviceZoneScopedN("gr_up_mix_rd");
    uint32_t tile_off = n_start * KT;
#ifdef GR_Q8
    read_scales(bank_id, get_arg_val<uint32_t>(4), tile_off, (n_end - n_start) * KT);
#endif
    for (uint32_t n = n_start; n < n_end; n += BLK_N) {
        cb_reserve_back(CB_W, CHUNK_TILES);
        const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
        noc_async_read(dram_noc, get_write_ptr(CB_W), CHUNK_BYTES);
        noc_async_read_barrier();
#ifdef GR_Q8
        expand_scales((n - n_start) * KT, CHUNK_TILES);
#endif
        cb_push_back(CB_W, CHUNK_TILES);
        tile_off += CHUNK_TILES;
    }
}
