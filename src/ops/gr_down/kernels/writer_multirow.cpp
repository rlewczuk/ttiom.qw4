// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1) dataflow kernel for multi-row gr_down (DRAM-interleaved I/O, M_TILES > 1):
//   - Double-buffers xn[m] into CB_IN0 (prefetching m + 1 while m computes/reduces).
//   - Ping-pongs CB_RECV[m & 1] with SEM_RECV_0 / SEM_RECV_1 and monotonic credit SEM_ACK.
//   - Reducers send SEM_ACK immediately once TRISC pushes CB_OUT (having already popped CB_RECV),
//     then write DRAM act_out[m, reduce_n] or post_out[m, 0].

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
    constexpr uint32_t EMIT_INJECT = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_RECV_0 = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_RECV_1 = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_ACK = get_compile_time_arg_val(10);

    constexpr auto xn_args = TensorAccessorArgs<11>();
    constexpr auto act_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();

    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t KT = KT_PER_WORKER * TOTAL_CORES;
    constexpr uint32_t SLOT_BYTES = TOTAL_CORES * FP32_TILE_BYTES;

    const uint32_t xn_addr = get_arg_val<uint32_t>(0);
    const uint32_t act_addr = get_arg_val<uint32_t>(1);
    const uint32_t post_addr = get_arg_val<uint32_t>(2);
    const uint32_t cid = get_arg_val<uint32_t>(3);
    const uint32_t k_start = get_arg_val<uint32_t>(4);
    const uint32_t reduce_n = get_arg_val<uint32_t>(5);
    const uint32_t m_start = get_arg_val<uint32_t>(6);
    const uint32_t m_count = get_arg_val<uint32_t>(7);
    const uint32_t cra_base = get_arg_val<uint32_t>(8);

    const uint32_t sem_recv_0_addr = get_semaphore(SEM_RECV_0);
    const uint32_t sem_recv_1_addr = get_semaphore(SEM_RECV_1);
    const uint32_t sem_ack_addr = get_semaphore(SEM_ACK);
    volatile tt_l1_ptr uint32_t* sem_recv_0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_0_addr);
    volatile tt_l1_ptr uint32_t* sem_recv_1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_1_addr);
    volatile tt_l1_ptr uint32_t* sem_ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ack_addr);

    // CB_RECV has the same L1 base address on all 16 cores.
    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t slot_off = cid * FP32_TILE_BYTES;

    const auto xn_acc = TensorAccessor(xn_args, xn_addr, FP32_TILE_BYTES);
    const auto act_acc = TensorAccessor(act_args, act_addr, FP32_TILE_BYTES);
    const auto post_acc = TensorAccessor(post_args, post_addr, FP32_TILE_BYTES);

    auto issue_xn_read = [&](uint32_t m_idx) {
        cb_reserve_back(CB_IN0, KT_PER_WORKER);
        const uint32_t dst_base = get_write_ptr(CB_IN0);
        const uint32_t row_tile_base = m_idx * KT + k_start;
        for (uint32_t j = 0; j < KT_PER_WORKER; ++j) {
            noc_async_read_page(row_tile_base + j, xn_acc, dst_base + j * FP32_TILE_BYTES);
        }
    };

    DeviceZoneScopedN("gr_down_mr_wr");

    // Prime double-buffered xn pipeline with m_local = 0 (sync) and m_local = 1 (async).
    issue_xn_read(m_start);
    noc_async_read_barrier();
    cb_push_back(CB_IN0, KT_PER_WORKER);
    if (m_count > 1U) {
        issue_xn_read(m_start + 1U);
    }

    for (uint32_t m_local = 0; m_local < m_count; ++m_local) {
        const uint32_t m = m_start + m_local;
        const uint32_t slot = m_local & 1U;
        const uint32_t slot_recv_base = recv_base + slot * SLOT_BYTES;
        const uint32_t slot_sem_recv_addr = (slot == 0U) ? sem_recv_0_addr : sem_recv_1_addr;
        volatile tt_l1_ptr uint32_t* slot_sem_recv = (slot == 0U) ? sem_recv_0 : sem_recv_1;

        if (m_local >= 2U) {
            noc_semaphore_wait_min(sem_ack, (m_local - 1U) * NT);
        }

        // Send NT completed FP32 partial tiles to their reducer cores.
        for (uint32_t n = 0; n < NT; ++n) {
            const uint32_t rxy = get_common_arg_val<uint32_t>(cra_base + n);
            const uint32_t rx = rxy >> 16;
            const uint32_t ry = rxy & 0xFFFFU;
            cb_wait_front(CB_PART, 1);
            noc_async_write(get_read_ptr(CB_PART), get_noc_addr(rx, ry, slot_recv_base + slot_off), FP32_TILE_BYTES);
            noc_semaphore_inc(get_noc_addr(rx, ry, slot_sem_recv_addr), 1);
            noc_async_writes_flushed();
            cb_pop_front(CB_PART, 1);
        }

        // Reducer: receive all TOTAL_CORES partials, trigger TRISC reduction, ack all workers, write DRAM output.
        if (reduce_n < NT) {
            cb_reserve_back(CB_RECV, TOTAL_CORES);
            noc_semaphore_wait(slot_sem_recv, TOTAL_CORES);
            noc_semaphore_set(slot_sem_recv, 0);
            cb_push_back(CB_RECV, TOTAL_CORES);

            cb_wait_front(CB_OUT, 1);
            for (uint32_t w = 0; w < TOTAL_CORES; ++w) {
                const uint32_t wxy = get_common_arg_val<uint32_t>(cra_base + NT + w);
                noc_semaphore_inc(get_noc_addr(wxy >> 16, wxy & 0xFFFFU, sem_ack_addr), 1);
            }
            const uint32_t out_ptr = get_read_ptr(CB_OUT);
            if (reduce_n < 8U) {
                noc_async_write_page(m * 8U + reduce_n, act_acc, out_ptr);
            } else if constexpr (EMIT_INJECT == 1) {
                noc_async_write_page(m, post_acc, out_ptr);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 1);
        }

        // Complete m_local + 1 xn read and prefetch m_local + 2 while TRISC computes m_local + 1.
        if (m_local + 1U < m_count) {
            noc_async_read_barrier();
            cb_push_back(CB_IN0, KT_PER_WORKER);
            if (m_local + 2U < m_count) {
                issue_xn_read(m + 2U);
            }
        }
    }

    // Drain all monotonic acks and reset semaphore to 0 for back-to-back calls.
    noc_semaphore_wait(sem_ack, m_count * NT);
    noc_semaphore_set(sem_ack, 0);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
