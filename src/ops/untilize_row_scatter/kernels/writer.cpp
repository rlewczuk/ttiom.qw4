// SPDX-License-Identifier: Apache-2.0
//
// ttiom untilize_row_scatter: writer (BRISC). Waits for reader's row-id slice in cb_ids, then for each assigned
// (tile_row, strip) and each full_ct block in cb_out, scatters valid rows directly to dst at
// (target[j] + row_offset, col_byte_off). Skips all writes for empty tile rows (k == 0).
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t work_start = get_arg_val<uint32_t>(1);
    const uint32_t work_count = get_arg_val<uint32_t>(2);
    const uint32_t row_offset = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(1);
    constexpr uint32_t strips = get_compile_time_arg_val(2);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t full_ct = get_compile_time_arg_val(4);
    constexpr uint32_t align = get_compile_time_arg_val(5);
    constexpr uint32_t ids_align = get_compile_time_arg_val(6);
    constexpr uint32_t num_dst_rows = get_compile_time_arg_val(7);
    constexpr auto dst_args = TensorAccessorArgs<8>();
    const auto dst = TensorAccessor(dst_args, dst_addr);

    constexpr uint32_t full_row_bytes = full_ct * 128;
    constexpr uint32_t num_full_blocks = strip_tiles / full_ct;

    CircularBuffer out_cb(cb_out);
    CircularBuffer ids_cb(cb_ids);

    ids_cb.wait_front(1);
    const uint32_t ids_l1 = (ids_cb.get_read_ptr() + align - 1) & ~(align - 1);
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);

    const uint32_t tr_first = work_start / strips;
    const uint32_t first = (tr_first * 32) & ~(ids_align / 4 - 1);
    const uint32_t limit = row_offset < num_dst_rows ? num_dst_rows - row_offset : 0;

    for (uint32_t w = work_start; w < work_start + work_count; ++w) {
        const uint32_t tr = w / strips;
        const uint32_t strip = w % strips;
        const uint32_t id_base = tr * 32 - first;

        uint8_t valid_j[32];
        uint32_t valid_t[32];
        uint32_t k = 0;
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t t = ids[id_base + j];
            if (t < limit) {
                valid_j[k] = static_cast<uint8_t>(j);
                valid_t[k] = t + row_offset;
                ++k;
            }
        }

        uint32_t col_byte_off = strip * strip_tiles * 128;
        for (uint32_t fb = 0; fb < num_full_blocks; ++fb) {
            out_cb.wait_front(full_ct);
            if (k > 0) {
                const uint32_t l1_base = out_cb.get_read_ptr();
                for (uint32_t i = 0; i < k; ++i) {
                    noc_async_write(
                        l1_base + static_cast<uint32_t>(valid_j[i]) * full_row_bytes,
                        dst.get_noc_addr(valid_t[i], col_byte_off),
                        full_row_bytes);
                }
                noc_async_writes_flushed();
            }
            out_cb.pop_front(full_ct);
            col_byte_off += full_row_bytes;
        }
    }

    noc_async_write_barrier();
    ids_cb.pop_front(1);
}
