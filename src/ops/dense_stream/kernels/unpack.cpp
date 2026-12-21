// SPDX-License-Identifier: Apache-2.0
// Internal temporary reader for packed BankLocalNMajor weights: restores the original [K, N] tile order into a
// call-local interleaved DRAM transient (one read of each packed bank shard, one write per original-order tile).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_STAGE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK_TILES = get_compile_time_arg_val(4);
    constexpr uint32_t READ_NOC = get_compile_time_arg_val(5);
    constexpr uint32_t WRITE_NOC = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t n_start = get_arg_val<uint32_t>(3);
    const uint32_t n_end = get_arg_val<uint32_t>(4);
    const uint32_t out_tile_base = get_arg_val<uint32_t>(5);

    // This kernel uses both NOCs. The kernel config syncs WRITE_NOC; sync READ_NOC's transaction counters too so
    // noc_async_read_barrier compares like with like.
    if constexpr (READ_NOC != WRITE_NOC) {
        noc_local_state_init(READ_NOC);
    }

    if (n_start >= n_end) {
        return;
    }

    cb_reserve_back(CB_STAGE, CHUNK_TILES);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    const auto out_acc = TensorAccessor(out_args, out_addr, W_TILE_BYTES);

    DeviceZoneScopedN("ds_unpack");
    for (uint32_t nl = n_start; nl < n_end; ++nl) {
        const uint32_t global_n = out_tile_base + nl;
        for (uint32_t k0 = 0; k0 < KT; k0 += CHUNK_TILES) {
            const uint32_t chunk = (KT - k0 < CHUNK_TILES) ? (KT - k0) : CHUNK_TILES;
            const uint64_t offset = (static_cast<uint64_t>(nl) * KT + k0) * W_TILE_BYTES;
            const uint64_t src =
                get_noc_addr_from_bank_id<true>(bank_id, w_addr + static_cast<uint32_t>(offset), READ_NOC);
            noc_async_read(src, stage, chunk * W_TILE_BYTES, READ_NOC);
            noc_async_read_barrier(READ_NOC);
            for (uint32_t t = 0; t < chunk; ++t) {
                noc_async_write_page((k0 + t) * NT + global_n, out_acc, stage + t * W_TILE_BYTES, 0, 0, WRITE_NOC);
            }
            noc_async_write_barrier(WRITE_NOC);
        }
    }
}
