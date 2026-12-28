// SPDX-License-Identifier: Apache-2.0
//
// ttiom engram_add: BRISC (NOC_1) writer + reduction/multicast.
//   Per tile-row rt = 0 .. NUM_TILE_ROWS - 1:
//     1. Sends 1 partial tile (4 packed partial sums) from cb_part to stream s reducer's cb_recv[c] + sem_partials.
//     2. On reducer (c == 0): multicasts 1 scalar tile (gate, scale_n) from cb_s to all 16 workers' cb_scale
//        via noc_async_write_multicast_loopback_src (linked) + noc_semaphore_set_multicast_loopback_src.
//     3. Writes 4 updated streams tiles from cb_out in place to streams[rt] in DRAM.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_PART = get_compile_time_arg_val(0);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(1);
    constexpr uint32_t CB_S = get_compile_time_arg_val(2);
    constexpr uint32_t CB_SCALE = get_compile_time_arg_val(3);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_LIVE_BRISC = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_TILE_ROWS = get_compile_time_arg_val(6);
    constexpr bool HAS_LIVE_ROWS = get_compile_time_arg_val(7) != 0;
    constexpr bool LIVE_IS_DRAM = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t SEM_PARTIALS = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_SCALES = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(11);

    constexpr auto streams_args = TensorAccessorArgs<12>();
    constexpr auto live_args = TensorAccessorArgs<streams_args.next_compile_time_args_offset()>();

    constexpr uint32_t TILES_PER_WORKER = 4;
    constexpr uint32_t CHUNKS = 16;
    constexpr uint32_t STREAM_TILES = 64;
    constexpr uint32_t TOTAL_TILES = 256;
    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t FP32_FACE_BYTES = 1024;
    constexpr uint32_t FP32_ROW_BYTES = 64;

    const uint32_t streams_addr = get_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_arg_val<uint32_t>(1);
    const uint32_t stream = get_arg_val<uint32_t>(2);
    const uint32_t chunk = get_arg_val<uint32_t>(3);
    const uint32_t reducer_xy = get_arg_val<uint32_t>(4);
    const uint32_t mcast_start_xy = get_arg_val<uint32_t>(5);
    const uint32_t mcast_end_xy = get_arg_val<uint32_t>(6);

    const uint32_t stream_tile0 = stream * STREAM_TILES + chunk * TILES_PER_WORKER;

    // 1. Read M_live into BRISC-private 64 B scratch.
    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS) {
        const auto live_acc = TensorAccessor(live_args, live_addr, 4);
        const uint32_t scratch_ptr = get_write_ptr(CB_LIVE_BRISC);
        constexpr uint32_t READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, READ_BYTES);
        noc_async_read_barrier();
        m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
    }
    const bool live_fast = (NUM_TILE_ROWS == 1U && HAS_LIVE_ROWS && m_live >= 1U && m_live <= 16U);

    const auto streams_acc = TensorAccessor(streams_args, streams_addr, FP32_TILE_BYTES);
    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t scale_base = get_write_ptr(CB_SCALE);
    const uint32_t rx = reducer_xy >> 16U;
    const uint32_t ry = reducer_xy & 0xFFFFU;
    const uint32_t mc_x0 = mcast_start_xy >> 16U;
    const uint32_t mc_y0 = mcast_start_xy & 0xFFFFU;
    const uint32_t mc_x1 = mcast_end_xy >> 16U;
    const uint32_t mc_y1 = mcast_end_xy & 0xFFFFU;

    // In live_fast: partials occupy Face 0 + Face 1 (2 KiB: left, left+1, right, right+1);
    // scales occupy Face 0 (left=gate, left+1=scale_n, first m_live*64 B <= 256 B).
    const uint32_t part_xfer_bytes = live_fast ? (2U * FP32_FACE_BYTES) : FP32_TILE_BYTES;
    const uint32_t scale_xfer_bytes = live_fast ? (m_live * FP32_ROW_BYTES) : FP32_TILE_BYTES;

    for (uint32_t rt = 0; rt < NUM_TILE_ROWS; ++rt) {
        const uint32_t wide_tile0 = rt * TOTAL_TILES + stream_tile0;

        // 1. Send partial tile to stream s reducer slot c + semaphore increment.
        {
            DeviceZoneScopedN("ea_w_send_part");
            cb_wait_front(CB_PART, 1);
            const uint32_t src = get_read_ptr(CB_PART);
            noc_async_write(src, get_noc_addr(rx, ry, recv_base + chunk * FP32_TILE_BYTES), part_xfer_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(SEM_PARTIALS)), 1);
            cb_pop_front(CB_PART, 1);
        }

        // 2. Reducer multicasts (gate, scale_n) tile + semaphore to all 16 workers in stream s.
        if (chunk == 0) {
            DeviceZoneScopedN("ea_w_mcast_scale");
            cb_wait_front(CB_S, 1);
            const uint32_t src = get_read_ptr(CB_S);
            const uint64_t mc_scale_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, scale_base);
            const uint64_t mc_sem_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(SEM_SCALES));
            const uint32_t one_addr = get_semaphore(SEM_ONE);
            noc_async_write_multicast_loopback_src(src, mc_scale_dst, scale_xfer_bytes, CHUNKS, true);
            noc_semaphore_set_multicast_loopback_src(one_addr, mc_sem_dst, CHUNKS);
            noc_async_write_barrier();
            cb_pop_front(CB_S, 1);
        }

        // 3. Write 4 updated streams tiles in place to DRAM.
        {
            DeviceZoneScopedN("ea_w_out");
            if (live_fast) {
                const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    cb_wait_front(CB_OUT, 1);
                    const uint32_t src = get_read_ptr(CB_OUT);
                    const uint64_t tile_noc = streams_acc.get_noc_addr(wide_tile0 + k);
                    noc_async_write(src, tile_noc, live_bytes);
                    noc_async_write(src + FP32_FACE_BYTES, tile_noc + FP32_FACE_BYTES, live_bytes);
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT, 1);
                }
            } else {
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    cb_wait_front(CB_OUT, 1);
                    noc_async_write_page(wide_tile0 + k, streams_acc, get_read_ptr(CB_OUT));
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT, 1);
                }
            }
        }
    }

    noc_async_atomic_barrier();
}
