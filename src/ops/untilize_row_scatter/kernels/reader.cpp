// SPDX-License-Identifier: Apache-2.0
//
// ttiom untilize_row_scatter: reader (NCRISC). Reads this core's slice of `rows` once into cb_ids (shared with
// writer), then streams block_ct fp32 tiles at a time into cb_in for each assigned (tile_row, strip) work item.
// Tile rows with no valid targets (all rows skipped or out of range) still reserve/push cb_in with zero DRAM reads
// so compute's loop count stays static.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows_addr = get_arg_val<uint32_t>(1);
    const uint32_t work_start = get_arg_val<uint32_t>(2);
    const uint32_t work_count = get_arg_val<uint32_t>(3);
    const uint32_t row_offset = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(1);
    constexpr uint32_t Wt = get_compile_time_arg_val(2);
    constexpr uint32_t strips = get_compile_time_arg_val(3);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t block_ct = get_compile_time_arg_val(5);
    constexpr uint32_t align = get_compile_time_arg_val(6);
    constexpr uint32_t ids_align = get_compile_time_arg_val(7);
    constexpr uint32_t num_dst_rows = get_compile_time_arg_val(8);
    constexpr auto rows_args = TensorAccessorArgs<9>();
    constexpr auto src_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(rows_args, rows_addr);
    const auto src = TensorAccessor(src_args, src_addr);

    CircularBuffer in_cb(cb_in);
    CircularBuffer ids_cb(cb_ids);

    const uint32_t tr_first = work_start / strips;
    const uint32_t tr_last = (work_start + work_count - 1) / strips;
    const uint32_t r_start = tr_first * 32;
    const uint32_t r_end = (tr_last + 1) * 32;
    const uint32_t first = r_start & ~(ids_align / 4 - 1);
    const uint32_t read_bytes = ((r_end - first) * 4 + ids_align - 1) & ~(ids_align - 1);

    ids_cb.reserve_back(1);
    const uint32_t ids_l1 = (ids_cb.get_write_ptr() + align - 1) & ~(align - 1);
    noc_async_read(rows.get_noc_addr(0, first * 4), ids_l1, read_bytes);
    noc_async_read_barrier();
    ids_cb.push_back(1);

    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    const uint32_t limit = row_offset < num_dst_rows ? num_dst_rows - row_offset : 0;
    const uint32_t tile_bytes = in_cb.get_tile_size();

    for (uint32_t w = work_start; w < work_start + work_count; ++w) {
        const uint32_t tr = w / strips;
        const uint32_t strip = w % strips;
        const uint32_t id_base = tr * 32 - first;
        bool any_valid = false;
        for (uint32_t j = 0; j < 32; ++j) {
            if (ids[id_base + j] < limit) {
                any_valid = true;
                break;
            }
        }

        uint32_t tile_id = tr * Wt + strip * strip_tiles;
        for (uint32_t c = 0; c < strip_tiles; c += block_ct) {
            in_cb.reserve_back(block_ct);
            if (any_valid) {
                uint32_t l1_addr = in_cb.get_write_ptr();
                for (uint32_t b = 0; b < block_ct; ++b) {
                    noc_async_read_page(tile_id + b, src, l1_addr);
                    l1_addr += tile_bytes;
                }
                noc_async_read_barrier();
            }
            in_cb.push_back(block_ct);
            tile_id += block_ct;
        }
    }
}
