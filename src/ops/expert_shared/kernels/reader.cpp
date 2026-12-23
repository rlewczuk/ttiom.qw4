// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC_0) bank-local N-major DRAM weight streamer for expert_shared.
// Streams W_gate (64 tiles), W_up (64 tiles), and W_down (4 * 16 = 64 tiles) sequentially in 16-tile
// contiguous bursts from this core's local DRAM bank into CB_W.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(2);  // 16
    constexpr uint32_t READ_NOC = get_compile_time_arg_val(3);

    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;

    const uint32_t w_gate_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_down_addr = get_arg_val<uint32_t>(2);
    const uint32_t bank_id = get_arg_val<uint32_t>(3);
    const uint32_t sub = get_arg_val<uint32_t>(4);  // 0 or 1 within bank

    DeviceZoneScopedN("expert_shared_rd");

    const uint32_t gu_byte_off = sub * 64U * W_TILE_BYTES;
    const uint32_t dn_byte_off = sub * 64U * W_TILE_BYTES;

    // 1. Stream W_gate[:, cid]: 4 chunks of 16 K-tiles (64 tiles total).
    for (uint32_t c = 0; c < 4U; ++c) {
        cb_reserve_back(CB_W, BLK_K);
        const uint64_t addr =
            get_noc_addr_from_bank_id<true>(bank_id, w_gate_addr + gu_byte_off + c * CHUNK_BYTES, READ_NOC);
        noc_async_read(addr, get_write_ptr(CB_W), CHUNK_BYTES, READ_NOC);
        noc_async_read_barrier(READ_NOC);
        cb_push_back(CB_W, BLK_K);
    }

    // 2. Stream W_up[:, cid]: 4 chunks of 16 K-tiles (64 tiles total).
    for (uint32_t c = 0; c < 4U; ++c) {
        cb_reserve_back(CB_W, BLK_K);
        const uint64_t addr =
            get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + gu_byte_off + c * CHUNK_BYTES, READ_NOC);
        noc_async_read(addr, get_write_ptr(CB_W), CHUNK_BYTES, READ_NOC);
        noc_async_read_barrier(READ_NOC);
        cb_push_back(CB_W, BLK_K);
    }

    // 3. Stream W_down[:, 4*cid .. 4*cid+3]: 4 output tiles, each 16 K-tiles contiguous.
    for (uint32_t j = 0; j < 4U; ++j) {
        cb_reserve_back(CB_W, BLK_K);
        const uint64_t addr =
            get_noc_addr_from_bank_id<true>(bank_id, w_down_addr + dn_byte_off + j * CHUNK_BYTES, READ_NOC);
        noc_async_read(addr, get_write_ptr(CB_W), CHUNK_BYTES, READ_NOC);
        noc_async_read_barrier(READ_NOC);
        cb_push_back(CB_W, BLK_K);
    }
}
