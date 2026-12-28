// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_prep: NCRISC (NOC_0) reader for V cores (2 cores, head g = 0..1).
//   Reads v tiles 8*g..8*g+7 (BF16) into cb_v (c_16) for kv_writer.
//   On live_fast (1 <= M_live <= 4), reads 64-byte-aligned partial face slices (((M_live + 1) / 2) * 64 B)
//   at offsets 0 (Face 0) and 512 (Face 1).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_V = get_compile_time_arg_val(0);
    constexpr uint32_t CB_V_LIVE = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(2);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(3);

    constexpr auto v_args = TensorAccessorArgs<4>();
    constexpr auto live_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    constexpr uint32_t HEAD_TILES = 8U;
    constexpr uint32_t BF16_TILE_BYTES = 2048U;
    constexpr uint32_t BF16_FACE_BYTES = 512U;

    const uint32_t v_addr = get_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);

    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS == 1) {
        const auto live_acc = TensorAccessor(live_args, live_addr);
        const uint32_t live_l1 = get_write_ptr(CB_V_LIVE);
        constexpr uint32_t LIVE_READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), live_l1, LIVE_READ_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        m_live = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(live_l1)[0];
    }
    const bool live_fast = (m_live >= 1U && m_live <= 16U);

    DeviceZoneScopedN("qp_vr_read");
    const auto v_acc = TensorAccessor(v_args, v_addr);
    const uint32_t tile0 = HEAD_TILES * head;
    cb_reserve_back(CB_V, HEAD_TILES);
    const uint32_t v_dst = get_write_ptr(CB_V);
    if (live_fast) {
        // BF16 face row is 32 B; round up to 64 B for Blackhole DRAM read alignment.
        const uint32_t read_bytes = ((m_live + 1U) / 2U) * 64U;
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            const uint64_t tile_noc = v_acc.get_noc_addr(tile0 + k);
            const uint32_t dst = v_dst + k * BF16_TILE_BYTES;
            noc_async_read(tile_noc, dst, read_bytes);
            noc_async_read(tile_noc + BF16_FACE_BYTES, dst + BF16_FACE_BYTES, read_bytes);
        }
    } else {
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            noc_async_read_page(tile0 + k, v_acc, v_dst + k * BF16_TILE_BYTES);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, HEAD_TILES);
}
