// SPDX-License-Identifier: Apache-2.0
//
// ttiom slot_sum: compute (TRISC). For each assigned output tile, initializes DST 0 to +0.0f and folds
// slots s = 0 .. num_slots - 1 in strict ascending order using UnpackToDestFp32 and SFPU add_binary_tile (RNE).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t tile_count = get_arg_val<uint32_t>(0);
    const uint32_t num_slots = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t read_batch = get_compile_time_arg_val(2);

    CircularBuffer in_cb(cb_in);
    CircularBuffer out_cb(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    fill_tile_init();
    add_binary_tile_init();

    for (uint32_t t = 0; t < tile_count; ++t) {
        tile_regs_acquire();
        fill_tile(0, 0.0f);

        for (uint32_t s = 0; s < num_slots; s += read_batch) {
            const uint32_t rem = (num_slots - s < read_batch) ? (num_slots - s) : read_batch;
            in_cb.wait_front(read_batch);
            uint32_t j = 0;
            while (j < rem) {
                const uint32_t batch = (rem - j >= 3U) ? 3U : (rem - j);
                for (uint32_t k = 0; k < batch; ++k) {
                    copy_tile(cb_in, j + k, 1 + k);
                }
                for (uint32_t k = 0; k < batch; ++k) {
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1 + k, 0);
                }
                j += batch;
            }
            in_cb.pop_front(read_batch);
        }

        tile_regs_commit();
        out_cb.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        out_cb.push_back(1);
        tile_regs_release();
    }
}
