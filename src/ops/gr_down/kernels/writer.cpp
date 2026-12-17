// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1) dataflow kernel for gr_down:
//   1. Optionally reads M_live from live_rows_table into a 64B-aligned L1 scratch slot.
//   2. Loads this worker's KT_PER_WORKER FP32 xn tiles (zero-copy if 16c L1 matches Direct16c,
//      else direct NOC_1 L1 shard reads or DRAM TensorAccessor reads with live-face fast path for 1 <= M_live <= 4).
//   3. Sends each completed FP32 partial tile n in [0, NT) to reducer core n slot cid + noc_semaphore_inc.
//   4. On reducer cores (reduce_n < NT), waits for all TOTAL_CORES partials, pushes CB_RECV, then writes
//      act_out (zero-copy when L1-sharded, else DRAM) or replicates post_out (4 L1 cores or DRAM).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(1);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(5);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(6);
    constexpr uint32_t XN_MODE = get_compile_time_arg_val(7);  // 0=DRAM, 1=L1 zero-copy, 2=L1 remote
    constexpr uint32_t XN_TILES_PER_SHARD = get_compile_time_arg_val(8);
    constexpr uint32_t ACT_IS_L1_SHARDED = get_compile_time_arg_val(9);
    constexpr uint32_t EMIT_INJECT = get_compile_time_arg_val(10);
    constexpr uint32_t POST_IS_L1_SHARDED = get_compile_time_arg_val(11);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(12);
    constexpr uint32_t LIVE_ROWS_IS_DRAM = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_RECV = get_compile_time_arg_val(14);
    constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(15);

    constexpr auto xn_args = TensorAccessorArgs<16>();
    constexpr auto act_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();

    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t FACE_BYTES = 1024;
    constexpr uint32_t ROW_BYTES = 64;  // 16 FP32 elements per face row

    const uint32_t xn_addr = get_arg_val<uint32_t>(0);
    const uint32_t act_addr = get_arg_val<uint32_t>(1);
    const uint32_t post_addr = get_arg_val<uint32_t>(2);
    const uint32_t live_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid = get_arg_val<uint32_t>(4);
    const uint32_t k_start = get_arg_val<uint32_t>(5);
    const uint32_t reduce_n = get_arg_val<uint32_t>(6);

    const uint32_t sem_recv_addr = get_semaphore(SEM_RECV);
    volatile tt_l1_ptr uint32_t* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_addr);

    // CB_RECV has the same L1 base address on all 16 cores.
    if (reduce_n < NT) {
        cb_reserve_back(CB_RECV, TOTAL_CORES);
    }
    const uint32_t recv_base = get_write_ptr(CB_RECV);

    // 1. Determine active row count M_live (and publish to TRISC via CB_LIVE_SCRATCH on reducer cores).
    uint32_t m_live = 32;
    if constexpr (HAS_LIVE_ROWS == 1) {
        if (XN_MODE != 1 || reduce_n < NT) {
            cb_reserve_back(CB_LIVE_SCRATCH, 1);
            const auto live_acc = TensorAccessor(live_args, live_addr, 4);
            const uint32_t scratch_ptr = get_write_ptr(CB_LIVE_SCRATCH);
            constexpr uint32_t READ_BYTES = LIVE_ROWS_IS_DRAM ? 64U : 4U;
            noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, READ_BYTES);
            noc_async_read_barrier();
            m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
            if (reduce_n < NT) {
                cb_push_back(CB_LIVE_SCRATCH, 1);
            }
        }
    }

    // 2. Load this worker's KT_PER_WORKER FP32 xn tiles into CB_IN0.
    {
        DeviceZoneScopedN("gr_down_xn_rd");
        cb_reserve_back(CB_IN0, KT_PER_WORKER);
        if constexpr (XN_MODE == 0) {
            // DRAM interleaved xn.
            const uint32_t cb0_base = get_write_ptr(CB_IN0);
            const auto xn_acc = TensorAccessor(xn_args, xn_addr, FP32_TILE_BYTES);
            if (m_live >= 1 && m_live <= 4) {
                const uint32_t live_bytes = m_live * ROW_BYTES;
                for (uint32_t j = 0; j < KT_PER_WORKER; ++j) {
                    const uint64_t tile_noc = xn_acc.get_noc_addr(k_start + j);
                    const uint32_t dst = cb0_base + j * FP32_TILE_BYTES;
                    noc_async_read(tile_noc, dst, live_bytes);
                    noc_async_read(tile_noc + FACE_BYTES, dst + FACE_BYTES, live_bytes);
                }
            } else {
                for (uint32_t j = 0; j < KT_PER_WORKER; ++j) {
                    noc_async_read_page(k_start + j, xn_acc, cb0_base + j * FP32_TILE_BYTES);
                }
            }
            noc_async_read_barrier();
        } else if constexpr (XN_MODE == 2) {
            // L1 WIDTH_SHARDED xn on a different core grid (e.g., 64c or non-Direct16c 16c).
            const uint32_t cb0_base = get_write_ptr(CB_IN0);
            const uint32_t num_shards = get_arg_val<uint32_t>(7);
            const uint32_t first_tile_in_shard = get_arg_val<uint32_t>(8);
            const uint32_t tiles_per_read = (XN_TILES_PER_SHARD < KT_PER_WORKER) ? XN_TILES_PER_SHARD : KT_PER_WORKER;
            if (m_live >= 1 && m_live <= 4) {
                const uint32_t live_bytes = m_live * ROW_BYTES;
                uint32_t dst_tile = 0;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    const uint32_t sxy = get_arg_val<uint32_t>(9 + s);
                    const uint32_t sx = sxy >> 16;
                    const uint32_t sy = sxy & 0xFFFFU;
                    const uint32_t base_off = (s == 0 ? first_tile_in_shard : 0U) * FP32_TILE_BYTES;
                    for (uint32_t t = 0; t < tiles_per_read; ++t) {
                        const uint32_t src_addr = xn_addr + base_off + t * FP32_TILE_BYTES;
                        const uint32_t dst_addr = cb0_base + dst_tile * FP32_TILE_BYTES;
                        noc_async_read(get_noc_addr(sx, sy, src_addr), dst_addr, live_bytes);
                        noc_async_read(get_noc_addr(sx, sy, src_addr + FACE_BYTES), dst_addr + FACE_BYTES, live_bytes);
                        ++dst_tile;
                    }
                }
            } else {
                const uint32_t chunk_bytes = tiles_per_read * FP32_TILE_BYTES;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    const uint32_t sxy = get_arg_val<uint32_t>(9 + s);
                    const uint32_t sx = sxy >> 16;
                    const uint32_t sy = sxy & 0xFFFFU;
                    const uint32_t src_addr = xn_addr + (s == 0 ? first_tile_in_shard : 0U) * FP32_TILE_BYTES;
                    const uint32_t dst_addr = cb0_base + s * chunk_bytes;
                    noc_async_read(get_noc_addr(sx, sy, src_addr), dst_addr, chunk_bytes);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(CB_IN0, KT_PER_WORKER);
    }

    // 3. Send each completed FP32 partial tile n to reducer core n slot cid.
    {
        DeviceZoneScopedN("gr_down_part_tx");
        const uint32_t slot_off = cid * FP32_TILE_BYTES;
        for (uint32_t n = 0; n < NT; ++n) {
            const uint32_t rxy = get_common_arg_val<uint32_t>(n);
            const uint32_t rx = rxy >> 16;
            const uint32_t ry = rxy & 0xFFFFU;
            cb_wait_front(CB_PART, 1);
            noc_async_write(get_read_ptr(CB_PART), get_noc_addr(rx, ry, recv_base + slot_off), FP32_TILE_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, sem_recv_addr), 1);
            cb_pop_front(CB_PART, 1);
        }
    }

    // 4. On reducer cores, wait for all TOTAL_CORES partials, trigger TRISC reduction, and write output.
    if (reduce_n < NT) {
        {
            DeviceZoneScopedN("gr_down_recv_wait");
            noc_semaphore_wait(sem_recv, TOTAL_CORES);
            noc_semaphore_set(sem_recv, 0);
            cb_push_back(CB_RECV, TOTAL_CORES);
        }

        if (reduce_n < 8) {
            if constexpr (ACT_IS_L1_SHARDED == 0) {
                DeviceZoneScopedN("gr_down_act_wr");
                const auto act_acc = TensorAccessor(act_args, act_addr, FP32_TILE_BYTES);
                cb_wait_front(CB_OUT, 1);
                noc_async_write_page(reduce_n, act_acc, get_read_ptr(CB_OUT));
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, 1);
            }
        } else if constexpr (EMIT_INJECT == 1) {
            DeviceZoneScopedN("gr_down_post_wr");
            cb_wait_front(CB_OUT, 1);
            const uint32_t src = get_read_ptr(CB_OUT);
            if constexpr (POST_IS_L1_SHARDED == 1) {
                for (uint32_t p = 0; p < 4; ++p) {
                    const uint32_t pxy = get_common_arg_val<uint32_t>(NT + p);
                    noc_async_write(src, get_noc_addr(pxy >> 16, pxy & 0xFFFFU, post_addr), FP32_TILE_BYTES);
                }
                noc_async_write_barrier();
            } else {
                const auto post_acc = TensorAccessor(post_args, post_addr, FP32_TILE_BYTES);
                noc_async_write_page(0, post_acc, src);
                noc_async_write_barrier();
            }
            cb_pop_front(CB_OUT, 1);
        }
    }

    noc_async_atomic_barrier();
}
