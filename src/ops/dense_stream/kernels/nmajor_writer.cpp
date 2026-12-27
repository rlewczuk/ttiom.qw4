// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/kernels_mega/direct_nmajor_dm.cpp (Apache-2.0): BRISC activation fanout + output writer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t IN0_TILE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t IN0_IS_SHARDED = get_compile_time_arg_val(5);
    constexpr uint32_t OUT_IS_SHARDED = get_compile_time_arg_val(6);
    constexpr uint32_t M_LIVE = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_IN0 = get_compile_time_arg_val(8);
    constexpr uint32_t WRITE_NOC = get_compile_time_arg_val(9);

    constexpr uint32_t BURST = get_compile_time_arg_val(10);
    constexpr auto in0_args = TensorAccessorArgs<11>();
    constexpr auto out_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);
    const uint32_t n_end = get_arg_val<uint32_t>(3);
    const uint32_t out_tile_base = get_arg_val<uint32_t>(4);
    const uint32_t cid = get_arg_val<uint32_t>(5);
    const uint32_t n_dsts = get_arg_val<uint32_t>(6);

    if (n_dsts == 0xFFFFU) {
        return;
    }

    if constexpr (BURST != 0) {
        DeviceZoneScopedN("ds_x_bursts");
        const auto x = TensorAccessor(in0_args, in0_addr, IN0_TILE_BYTES);
        constexpr uint32_t FACE = IN0_TILE_BYTES / 4;
        constexpr uint32_t LIVE = M_LIVE * (FACE / 16);
        const uint32_t start = cid;  // arg 5 carries the cyclic start instead of the fanout index
        const uint32_t sem_addr = get_semaphore(SEM_IN0);
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        // CB_IN0 holds the whole column, so released bursts stay readable by slower peers.
        const bool leader = n_dsts == 3;
        for (uint32_t k = 0; k < KT; k += BURST) {
            cb_reserve_back(CB_IN0, BURST);
            const uint32_t base = get_write_ptr(CB_IN0);
            if (!leader) {
                noc_semaphore_wait_min(sem, k / BURST + 1);
            }
            for (uint32_t j = 0; j < BURST; ++j) {
                const uint64_t src =
                    leader
                        ? x.get_noc_addr((start + k + j) % KT)
                        : get_noc_addr(get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8), base + j * IN0_TILE_BYTES);
                const uint32_t dst = base + j * IN0_TILE_BYTES;
                noc_async_read(src, dst, LIVE, WRITE_NOC);
                noc_async_read(src + FACE, dst + FACE, LIVE, WRITE_NOC);
            }
            noc_async_read_barrier(WRITE_NOC);
            if (leader) {
                for (uint32_t i = 0; i < 3; ++i) {
                    const auto dx = get_arg_val<uint32_t>(7 + 2 * i);
                    const auto dy = get_arg_val<uint32_t>(8 + 2 * i);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem_addr), 1, WRITE_NOC);
                }
            }
            cb_push_back(CB_IN0, BURST);
        }
    } else {
        ds_fanout_in0<
            CB_IN0,
            KT,
            IN0_TILE_BYTES,
            IN0_IS_SHARDED,
            M_LIVE,
            SEM_IN0,
            WRITE_NOC,
            11,
            out_args.next_compile_time_args_offset()>(in0_addr, cid, n_dsts, 7U);
    }

    if constexpr (OUT_IS_SHARDED == 0) {
        if (n_start < n_end) {
            DeviceZoneScopedN("ds_out_wr");
            const auto out_acc = TensorAccessor(out_args, out_addr, OUT_TILE_BYTES);
            for (uint32_t n = n_start; n < n_end; ++n) {
                cb_wait_front(CB_OUT, 1);
                noc_async_write_page(out_tile_base + n, out_acc, get_read_ptr(CB_OUT), 0, 0, WRITE_NOC);
                noc_async_writes_flushed(WRITE_NOC);
                cb_pop_front(CB_OUT, 1);
            }
            if constexpr (IN0_IS_SHARDED != 2U) {
                noc_async_write_barrier(WRITE_NOC);
            }
        }
    }

    if constexpr (IN0_IS_SHARDED == 2U) {
        noc_async_write_barrier(WRITE_NOC);
        noc_async_atomic_barrier(WRITE_NOC);
    }
}
