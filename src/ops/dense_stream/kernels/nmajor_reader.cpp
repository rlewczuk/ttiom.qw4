// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/kernels_mega/direct_nmajor_dm.cpp (Apache-2.0): NCRISC bank-local N-major DRAM weight reader.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t RING_DEPTH = get_compile_time_arg_val(4);
    constexpr uint32_t USE_TRID_RING = get_compile_time_arg_val(5);
    constexpr uint32_t READ_NOC = get_compile_time_arg_val(6);

    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank_id = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);
    const uint32_t n_end = get_arg_val<uint32_t>(3);

    if (n_start >= n_end) {
        return;
    }

    DeviceZoneScopedN("ds_nmajor_rd");
    uint32_t tile_off = n_start * KT;

    const uint32_t start = get_arg_val<uint32_t>(4);
    auto read_chunk = [&](uint32_t dst) {
        if constexpr (get_compile_time_arg_val(7) == 0) {
            const uint64_t addr = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES, READ_NOC);
            noc_async_read(addr, dst, CHUNK_BYTES, READ_NOC);
            return;
        }
        const uint32_t col = tile_off / KT * KT;
        const uint32_t k = (tile_off + start) % KT;
        // A cyclic burst may wrap back into the same column.
        const uint32_t first = k + BLK_K > KT ? KT - k : BLK_K;
        const uint64_t base = get_noc_addr_from_bank_id<true>(bank_id, w_addr + col * W_TILE_BYTES, READ_NOC);
        noc_async_read(base + k * W_TILE_BYTES, dst, first * W_TILE_BYTES, READ_NOC);
        if (first < BLK_K) {
            noc_async_read(base, dst + first * W_TILE_BYTES, (BLK_K - first) * W_TILE_BYTES, READ_NOC);
        }
    };

    if constexpr (USE_TRID_RING == 0 || CHUNKS_PER_N < RING_DEPTH) {
        for (uint32_t n = n_start; n < n_end; ++n) {
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                cb_reserve_back(CB_W, BLK_K);
                read_chunk(get_write_ptr(CB_W));
                noc_async_read_barrier(READ_NOC);
                cb_push_back(CB_W, BLK_K);
                tile_off += BLK_K;
            }
        }
    } else {
        // Pipelined TRID ring (guarded against short jobs by CHUNKS_PER_N >= RING_DEPTH).
        // Each slot s in [0, RING_DEPTH) is addressed explicitly at cb_base + s * CHUNK_BYTES;
        // cb_reserve_back(CB_W, INFLIGHT * BLK_K) guarantees slot (issued % RING_DEPTH) is free
        // because fifo_wr_ptr tracks `completed` and INFLIGHT = RING_DEPTH - 1.
        constexpr uint32_t INFLIGHT = RING_DEPTH - 1;
        const uint32_t total_chunks = (n_end - n_start) * CHUNKS_PER_N;
        const uint32_t cb_base = get_write_ptr(CB_W);
        uint32_t issued = 0;
        uint32_t completed = 0;

        // Prime the ring (total_chunks >= CHUNKS_PER_N >= RING_DEPTH > INFLIGHT).
        cb_reserve_back(CB_W, INFLIGHT * BLK_K);
        for (uint32_t i = 0; i < INFLIGHT; ++i) {
            const uint32_t slot = issued % RING_DEPTH;
            const uint32_t trid = slot + 1;
            noc_async_read_set_trid(trid, READ_NOC);
            read_chunk(cb_base + slot * CHUNK_BYTES);
            tile_off += BLK_K;
            ++issued;
        }

        while (completed < total_chunks) {
            const uint32_t wait_trid = (completed % RING_DEPTH) + 1;
            noc_async_read_barrier_with_trid(wait_trid, READ_NOC);
            cb_push_back(CB_W, BLK_K);
            ++completed;

            if (issued < total_chunks) {
                cb_reserve_back(CB_W, INFLIGHT * BLK_K);
                const uint32_t slot = issued % RING_DEPTH;
                const uint32_t trid = slot + 1;
                noc_async_read_set_trid(trid, READ_NOC);
                read_chunk(cb_base + slot * CHUNK_BYTES);
                tile_off += BLK_K;
                ++issued;
            }
        }
        noc_async_read_set_trid(0, READ_NOC);
    }
}
