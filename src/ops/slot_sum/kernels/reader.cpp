// SPDX-License-Identifier: Apache-2.0
//
// ttiom slot_sum: reader (NCRISC). For each assigned output tile t in [tile_start, tile_start + tile_count),
// streams src tiles (t + s * num_output_tiles) for s = 0 .. num_slots - 1 into cb_in in fixed read_batch-tile
// chunks. Fixed-size reserve_back/push_back preserves exact CB pointer wrap for every S (including S % 8 != 0);
// only rem = min(read_batch, num_slots - s) tiles are read from DRAM on the tail chunk.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t tile_count = get_arg_val<uint32_t>(2);
    const uint32_t num_slots = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t num_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t read_batch = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();
    const auto src = TensorAccessor(src_args, src_addr);

    CircularBuffer in_cb(cb_in);
    const uint32_t tile_bytes = in_cb.get_tile_size();

    for (uint32_t t = tile_start; t < tile_start + tile_count; ++t) {
        uint32_t tile_id = t;
        for (uint32_t s = 0; s < num_slots; s += read_batch) {
            const uint32_t rem = (num_slots - s < read_batch) ? (num_slots - s) : read_batch;
            in_cb.reserve_back(read_batch);
            uint32_t l1_addr = in_cb.get_write_ptr();
            for (uint32_t j = 0; j < rem; ++j) {
                noc_async_read_page(tile_id, src, l1_addr);
                l1_addr += tile_bytes;
                tile_id += num_output_tiles;
            }
            noc_async_read_barrier();
            in_cb.push_back(read_batch);
        }
    }
}
