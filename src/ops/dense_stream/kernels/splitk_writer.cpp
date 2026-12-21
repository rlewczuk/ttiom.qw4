// SPDX-License-Identifier: Apache-2.0
// BRISC dataflow for dense_stream split-K: activation fanout, FP32 partial send to each tile's reducer slot,
// reducer semaphore wait, and final output writeback (or zero-copy L1-sharded output).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(1);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t KT = get_compile_time_arg_val(4);
    constexpr uint32_t IN0_TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(6);
    constexpr uint32_t IN0_IS_SHARDED = get_compile_time_arg_val(7);
    constexpr uint32_t OUT_IS_SHARDED = get_compile_time_arg_val(8);
    constexpr uint32_t M_LIVE = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_IN0 = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_RECV = get_compile_time_arg_val(11);
    constexpr uint32_t WRITE_NOC = get_compile_time_arg_val(12);
    constexpr uint32_t SPLIT_K = get_compile_time_arg_val(13);

    constexpr auto in0_args = TensorAccessorArgs<14>();
    constexpr auto out_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();

    constexpr uint32_t FP32_TILE_BYTES = 4096;

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t cid = get_arg_val<uint32_t>(2);
    const uint32_t num_tasks = get_arg_val<uint32_t>(3);
    const uint32_t owned_count = get_arg_val<uint32_t>(4);
    constexpr uint32_t TASK_BASE = 5;
    const uint32_t owned_base = TASK_BASE + 3 * num_tasks;
    const uint32_t n_dsts = get_arg_val<uint32_t>(owned_base + owned_count);
    const uint32_t dst_base = owned_base + owned_count + 1;

    const uint32_t own_slots = owned_count * SPLIT_K;
    if (own_slots > 0) {
        cb_reserve_back(CB_RECV, own_slots);
    }
    // CB_RECV is uniform across all workers, so its local base address is the remote slot base too.
    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t sem_recv_addr = get_semaphore(SEM_RECV);
    volatile tt_l1_ptr uint32_t* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_addr);

    ds_fanout_in0<CB_IN0, KT, IN0_TILE_BYTES, IN0_IS_SHARDED, M_LIVE, SEM_IN0, WRITE_NOC, 14>(
        in0_addr, cid, n_dsts, dst_base);

    {
        DeviceZoneScopedN("ds_splitk_part_tx");
        for (uint32_t t = 0; t < num_tasks; ++t) {
            const uint32_t rx = get_arg_val<uint32_t>(TASK_BASE + 3 * t + 0);
            const uint32_t ry = get_arg_val<uint32_t>(TASK_BASE + 3 * t + 1);
            const uint32_t slot = get_arg_val<uint32_t>(TASK_BASE + 3 * t + 2);
            cb_wait_front(CB_PART, 1);
            const uint32_t src = get_read_ptr(CB_PART);
            noc_async_write(src, get_noc_addr(rx, ry, recv_base + slot * FP32_TILE_BYTES), FP32_TILE_BYTES, WRITE_NOC);
            noc_async_write_barrier(WRITE_NOC);
            noc_semaphore_inc(get_noc_addr(rx, ry, sem_recv_addr), 1, WRITE_NOC);
            cb_pop_front(CB_PART, 1);
        }
    }

    if (owned_count > 0) {
        noc_semaphore_wait(sem_recv, own_slots);
        noc_semaphore_set(sem_recv, 0);
        cb_push_back(CB_RECV, own_slots);
        if constexpr (OUT_IS_SHARDED == 0) {
            DeviceZoneScopedN("ds_splitk_out_wr");
            const auto out_acc = TensorAccessor(out_args, out_addr, OUT_TILE_BYTES);
            for (uint32_t j = 0; j < owned_count; ++j) {
                const uint32_t global_n = get_arg_val<uint32_t>(owned_base + j);
                cb_wait_front(CB_OUT, 1);
                noc_async_write_page(global_n, out_acc, get_read_ptr(CB_OUT), 0, 0, WRITE_NOC);
                noc_async_write_barrier(WRITE_NOC);
                cb_pop_front(CB_OUT, 1);
            }
        }
    }
    noc_async_atomic_barrier(WRITE_NOC);
}
