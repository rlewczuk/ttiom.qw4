// SPDX-License-Identifier: Apache-2.0
//
// ttiom gr_write_norm: BRISC (NOC_1) writer.
//   1. Optionally reads M_live from live_rows_table into cb_live_brisc (scratch, never pushed).
//   2. If HAS_WRITE: writes 4 r'_s tiles from cb_rprime to residual_out DRAM (live-face fast path when 1 <= M_live <=
//   4).
//      In WriteOnly modes, pops cb_rprime; in WriteNorm modes, leaves cb_rprime for TRISC phase 2 (which pops it after
//      the reduction barrier, guaranteeing BRISC has finished reading cb_rprime before TRISC pops it).
//   3. If HAS_NORM:
//      - Sends 1 partial tile (or 1 KiB face 0 when 1 <= M_live <= 4) from cb_part to stream s reducer's cb_recv[c]
//        + noc_semaphore_inc(sem_partials).
//      - On reducer (c == 0): multicasts 1 scale tile (or 1 KiB face 0 when 1 <= M_live <= 4) from cb_s to all 16
//        workers' cb_scale via noc_async_write_multicast_loopback_src (linked) +
//        noc_semaphore_set_multicast_loopback_src(sem_one -> sem_scales).
//      - Writes 4 xn_out tiles from cb_xn if XN_MODE == 0 (DRAM) or XN_MODE == 2 (16c L1 shard).
//        If XN_MODE == 1 (64c L1 zero-copy), TRISC packed directly into xn_out's L1 shard.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_RPRIME = get_compile_time_arg_val(0);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(1);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(2);
    constexpr uint32_t CB_S = get_compile_time_arg_val(3);
    constexpr uint32_t CB_SCALE = get_compile_time_arg_val(4);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(5);
    constexpr uint32_t CB_LIVE_BRISC = get_compile_time_arg_val(6);
    constexpr uint32_t HAS_WRITE = get_compile_time_arg_val(7);
    constexpr uint32_t HAS_NORM = get_compile_time_arg_val(8);
    constexpr uint32_t XN_MODE = get_compile_time_arg_val(9);  // 0=DRAM, 1=L1 64c zero-copy, 2=L1 16c
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(10);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_PARTIALS = get_compile_time_arg_val(12);
    constexpr uint32_t SEM_SCALES = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(14);

    constexpr auto res_out_args = TensorAccessorArgs<15>();
    constexpr auto xn_args = TensorAccessorArgs<res_out_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();

    constexpr uint32_t TILES_PER_WORKER = 4;
    constexpr uint32_t CHUNKS = 16;
    constexpr uint32_t STREAM_TILES = 64;
    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t FP32_FACE_BYTES = 1024;
    constexpr uint32_t FP32_ROW_BYTES = 64;

    const uint32_t res_out_addr = get_arg_val<uint32_t>(0);
    const uint32_t xn_addr = get_arg_val<uint32_t>(1);
    const uint32_t live_addr = get_arg_val<uint32_t>(2);
    const uint32_t stream = get_arg_val<uint32_t>(3);
    const uint32_t chunk = get_arg_val<uint32_t>(4);
    const uint32_t reducer_xy = get_arg_val<uint32_t>(5);
    const uint32_t mcast_start_xy = get_arg_val<uint32_t>(6);
    const uint32_t mcast_end_xy = get_arg_val<uint32_t>(7);
    const uint32_t xn_16c_xy = get_arg_val<uint32_t>(8);
    const uint32_t xn_16c_tile_off = get_arg_val<uint32_t>(9);

    const uint32_t stream_tile0 = stream * STREAM_TILES + chunk * TILES_PER_WORKER;

    // 1. Read M_live into BRISC-private 64B scratch.
    uint32_t m_live = 32;
    if constexpr (HAS_LIVE_ROWS == 1) {
        const auto live_acc = TensorAccessor(live_args, live_addr, 4);
        const uint32_t scratch_ptr = get_write_ptr(CB_LIVE_BRISC);
        constexpr uint32_t READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, READ_BYTES);
        noc_async_read_barrier();
        m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
    }
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
#if TTIOM_ALLOW_HALF_LIVE
    const bool live_fast = (m_live >= 1 && m_live <= 16);
#else
    const bool live_fast = (m_live >= 1 && m_live <= 4);
#endif

    // 2. Write residual_out to DRAM as tiles arrive in cb_rprime.
    if constexpr (HAS_WRITE == 1) {
        DeviceZoneScopedN("gwn_w_res_out");
        const auto res_out_acc = TensorAccessor(res_out_args, res_out_addr, FP32_TILE_BYTES);
        if (live_fast) {
            const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                cb_wait_front(CB_RPRIME, k + 1);
                const uint32_t src = get_read_ptr(CB_RPRIME) + k * FP32_TILE_BYTES;
                const uint64_t tile_noc = res_out_acc.get_noc_addr(stream_tile0 + k);
                noc_async_write(src, tile_noc, live_bytes);
                noc_async_write(src + FP32_FACE_BYTES, tile_noc + FP32_FACE_BYTES, live_bytes);
            }
        } else {
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                cb_wait_front(CB_RPRIME, k + 1);
                const uint32_t src = get_read_ptr(CB_RPRIME) + k * FP32_TILE_BYTES;
                noc_async_write_page(stream_tile0 + k, res_out_acc, src);
            }
        }
        if constexpr (HAS_NORM == 0) {
            noc_async_write_barrier();
            cb_pop_front(CB_RPRIME, TILES_PER_WORKER);
        }
    }

    if constexpr (HAS_NORM == 1) {
        const uint32_t recv_base = get_write_ptr(CB_RECV);
        const uint32_t scale_base = get_write_ptr(CB_SCALE);
        const uint32_t rx = reducer_xy >> 16;
        const uint32_t ry = reducer_xy & 0xFFFFU;
        const uint32_t xfer_bytes = live_fast ? (m_live * FP32_ROW_BYTES) : FP32_TILE_BYTES;

        // 3. Send partial to stream s reducer slot c + semaphore increment.
        {
            DeviceZoneScopedN("gwn_w_send_part");
            cb_wait_front(CB_PART, 1);
            const uint32_t src = get_read_ptr(CB_PART);
            noc_async_write(src, get_noc_addr(rx, ry, recv_base + chunk * FP32_TILE_BYTES), xfer_bytes);
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(SEM_PARTIALS)), 1);
            noc_async_writes_flushed();
            cb_pop_front(CB_PART, 1);
        }

        // 4. Reducer multicasts inv_rms scale + semaphore to all 16 workers in stream s.
        if (chunk == 0) {
            DeviceZoneScopedN("gwn_w_mcast_scale");
            cb_wait_front(CB_S, 1);
            const uint32_t src = get_read_ptr(CB_S);
            const uint32_t mc_x0 = mcast_start_xy >> 16;
            const uint32_t mc_y0 = mcast_start_xy & 0xFFFFU;
            const uint32_t mc_x1 = mcast_end_xy >> 16;
            const uint32_t mc_y1 = mcast_end_xy & 0xFFFFU;
            const uint64_t mc_scale_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, scale_base);
            const uint64_t mc_sem_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(SEM_SCALES));
            const uint32_t one_addr = get_semaphore(SEM_ONE);
            noc_async_write_multicast_loopback_src(src, mc_scale_dst, xfer_bytes, CHUNKS, true);
            noc_semaphore_set_multicast_loopback_src(one_addr, mc_sem_dst, CHUNKS);
            noc_async_write_barrier();
            cb_pop_front(CB_S, 1);
        }

        // 5. Write xn_out (DRAM or 16c L1 shard; 64c L1 is zero-copy directly from TRISC).
        if constexpr (XN_MODE == 0) {
            DeviceZoneScopedN("gwn_w_xn_dram");
            const auto xn_acc = TensorAccessor(xn_args, xn_addr, FP32_TILE_BYTES);
            if (live_fast) {
                const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    cb_wait_front(CB_XN, k + 1);
                    const uint32_t src = get_read_ptr(CB_XN) + k * FP32_TILE_BYTES;
                    const uint64_t tile_noc = xn_acc.get_noc_addr(stream_tile0 + k);
                    noc_async_write(src, tile_noc, live_bytes);
                    noc_async_write(src + FP32_FACE_BYTES, tile_noc + FP32_FACE_BYTES, live_bytes);
                }
            } else {
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    cb_wait_front(CB_XN, k + 1);
                    noc_async_write_page(stream_tile0 + k, xn_acc, get_read_ptr(CB_XN) + k * FP32_TILE_BYTES);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_XN, TILES_PER_WORKER);
        } else if constexpr (XN_MODE == 2) {
            DeviceZoneScopedN("gwn_w_xn_16c");
            const uint32_t dx = xn_16c_xy >> 16;
            const uint32_t dy = xn_16c_xy & 0xFFFFU;
            const uint32_t dst_base = xn_addr + xn_16c_tile_off * FP32_TILE_BYTES;
            if (live_fast) {
                const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    cb_wait_front(CB_XN, k + 1);
                    const uint32_t src = get_read_ptr(CB_XN) + k * FP32_TILE_BYTES;
                    const uint32_t dst = dst_base + k * FP32_TILE_BYTES;
                    noc_async_write(src, get_noc_addr(dx, dy, dst), live_bytes);
                    noc_async_write(src + FP32_FACE_BYTES, get_noc_addr(dx, dy, dst + FP32_FACE_BYTES), live_bytes);
                }
            } else {
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    cb_wait_front(CB_XN, k + 1);
                    noc_async_write(
                        get_read_ptr(CB_XN) + k * FP32_TILE_BYTES,
                        get_noc_addr(dx, dy, dst_base + k * FP32_TILE_BYTES),
                        FP32_TILE_BYTES);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_XN, TILES_PER_WORKER);
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
