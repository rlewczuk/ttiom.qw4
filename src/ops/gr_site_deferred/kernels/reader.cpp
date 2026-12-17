// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0) K-sharded DRAM weight reader for gr_site_deferred (matches gr_down/kernels/reader.cpp).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t KT_PER_BANK = get_compile_time_arg_val(2);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(3);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t RING_DEPTH = get_compile_time_arg_val(6);

    constexpr uint32_t CHUNKS_PER_N = KT_PER_WORKER / BLK_K;
    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t packed = get_arg_val<uint32_t>(0);
    const uint32_t bank_id = packed >> 16;
    const uint32_t bank_k_start = packed & 0xFFFFU;

    DeviceZoneScopedN("gsd_w_rd");
    for (uint32_t n = 0; n < NT; ++n) {
        uint32_t tile_off = n * KT_PER_BANK + bank_k_start;
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            cb_reserve_back(CB_W, BLK_K);
            const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
            noc_async_read(dram_noc, get_write_ptr(CB_W), CHUNK_BYTES);
            noc_async_read_barrier();
            cb_push_back(CB_W, BLK_K);
            tile_off += BLK_K;
        }
    }
}
