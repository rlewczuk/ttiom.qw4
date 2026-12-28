// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_index_prep: BRISC (NOC_1) writer for Q cores (cores 0..3, head h = 0..3).
//   Writes the 4 BF16 tiles of head h from cb_out to ix_q16_out [1, 4, 32, 128] TILE DRAM.
//   On live_fast (1 <= M_live <= 4), writes 64-byte-aligned partial face slices (((M_live + 1) / 2) * 64 B)
//   at offsets 0 (Face 0) and 512 (Face 1).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(0);
    constexpr uint32_t CB_LIVE_BRISC = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(2);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(3);

    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t BF16_TILE_BYTES = 2048U;
    constexpr uint32_t BF16_FACE_BYTES = 512U;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);

    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS == 1) {
        const auto live_acc = TensorAccessor(live_args, live_addr);
        const uint32_t scratch_ptr = get_write_ptr(CB_LIVE_BRISC);
        constexpr uint32_t LIVE_READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, LIVE_READ_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        m_live = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
    }
    const bool live_fast = (m_live >= 1U && m_live <= 16U);

    DeviceZoneScopedN("qip_qw_write");
    const auto out_acc = TensorAccessor(out_args, out_addr);
    const uint32_t tile0 = 4U * head;
    if (live_fast) {
        // BF16 face row is 32 B; round up to 64 B for Blackhole DRAM write alignment.
        const uint32_t write_bytes = ((m_live + 1U) / 2U) * 64U;
        for (uint32_t k = 0; k < 4U; ++k) {
            cb_wait_front(CB_OUT, k + 1U);
            const uint32_t src = get_read_ptr(CB_OUT) + k * BF16_TILE_BYTES;
            const uint64_t tile_noc = out_acc.get_noc_addr(tile0 + k);
            noc_async_write(src, tile_noc, write_bytes);
            noc_async_write(src + BF16_FACE_BYTES, tile_noc + BF16_FACE_BYTES, write_bytes);
        }
    } else {
        for (uint32_t k = 0; k < 4U; ++k) {
            cb_wait_front(CB_OUT, k + 1U);
            const uint32_t src = get_read_ptr(CB_OUT) + k * BF16_TILE_BYTES;
            noc_async_write_page(tile0 + k, out_acc, src);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, 4);
}
