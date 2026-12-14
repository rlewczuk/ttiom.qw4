// SPDX-License-Identifier: Apache-2.0
//
// ttiom untilize_row_scatter: compute (TRISC). Unpacks fp32 tiles straight to 32-bit DST (UnpackToDestFp32) and
// runs pack_untilize_block<block_ct, full_ct, true> to produce 32 x (full_ct * 128 B) contiguous row slices in cb_out.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t work_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t block_ct = get_compile_time_arg_val(2);
    constexpr uint32_t full_ct = get_compile_time_arg_val(3);
    constexpr uint32_t num_full_blocks = get_compile_time_arg_val(4);
    constexpr uint32_t blocks_per_full = full_ct / block_ct;

    CircularBuffer in_cb(cb_in);
    CircularBuffer out_cb(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    pack_untilize_init<block_ct, full_ct, true>(cb_in, cb_out);

    const uint32_t total_full_blocks = work_count * num_full_blocks;
    for (uint32_t i = 0; i < total_full_blocks; ++i) {
        out_cb.reserve_back(full_ct);
        for (uint32_t b = 0; b < blocks_per_full; ++b) {
            in_cb.wait_front(block_ct);
            pack_untilize_block<block_ct, full_ct, true>(cb_in, 1, cb_out, b);
            in_cb.pop_front(block_ct);
        }
        out_cb.push_back(full_ct);
    }
    pack_untilize_uninit(cb_out);
}
