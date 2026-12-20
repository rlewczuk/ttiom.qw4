// SPDX-License-Identifier: Apache-2.0
//
// ttiom slot_sum: writer (BRISC). Writes each reduced FP32 output tile from cb_out to DRAM.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t tile_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto out = TensorAccessor(out_args, out_addr);

    CircularBuffer out_cb(cb_out);

    for (uint32_t t = tile_start; t < tile_start + tile_count; ++t) {
        out_cb.wait_front(1);
        noc_async_write_page(t, out, out_cb.get_read_ptr());
        noc_async_writes_flushed();
        out_cb.pop_front(1);
    }
    noc_async_write_barrier();
}
