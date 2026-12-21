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

    constexpr auto in0_args = TensorAccessorArgs<10>();
    constexpr auto out_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);
    const uint32_t n_end = get_arg_val<uint32_t>(3);
    const uint32_t out_tile_base = get_arg_val<uint32_t>(4);
    const uint32_t cid = get_arg_val<uint32_t>(5);
    const uint32_t n_dsts = get_arg_val<uint32_t>(6);

    ds_fanout_in0<CB_IN0, KT, IN0_TILE_BYTES, IN0_IS_SHARDED, M_LIVE, SEM_IN0, WRITE_NOC, 10>(
        in0_addr, cid, n_dsts, 7U);

    if constexpr (OUT_IS_SHARDED == 0) {
        if (n_start < n_end) {
            DeviceZoneScopedN("ds_out_wr");
            const auto out_acc = TensorAccessor(out_args, out_addr, OUT_TILE_BYTES);
            for (uint32_t n = n_start; n < n_end; ++n) {
                cb_wait_front(CB_OUT, 1);
                noc_async_write_page(out_tile_base + n, out_acc, get_read_ptr(CB_OUT), 0, 0, WRITE_NOC);
                noc_async_write_barrier(WRITE_NOC);
                cb_pop_front(CB_OUT, 1);
            }
        }
    }
}
