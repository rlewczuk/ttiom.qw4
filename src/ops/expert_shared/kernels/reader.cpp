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
    constexpr uint32_t USE_RECT = get_compile_time_arg_val(4);
    constexpr uint32_t RECT_X0 = get_compile_time_arg_val(5);
    constexpr uint32_t RECT_Y0 = get_compile_time_arg_val(6);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(7);

    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;

    const uint32_t w_gate_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_down_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cid = (USE_RECT != 0U) ? ((static_cast<uint32_t>(get_absolute_logical_y()) - RECT_Y0) * RECT_W +
                                             (static_cast<uint32_t>(get_absolute_logical_x()) - RECT_X0))
                                          : get_arg_val<uint32_t>(0);
    const uint32_t bank_id = cid >> 1U;
    const uint32_t sub = cid & 1U;  // 0 or 1 within bank

    DeviceZoneScopedN("expert_shared_rd");

    const uint32_t gu_byte_off = sub * 64U * W_TILE_BYTES;
    const uint32_t dn_byte_off = sub * 64U * W_TILE_BYTES;

#ifdef EXPERT_SHARED_Q8
    constexpr uint32_t CB_S = get_compile_time_arg_val(8);
    constexpr uint32_t CB_SCR = get_compile_time_arg_val(9);
    constexpr uint32_t SCALE_STRIP_BYTES = get_compile_time_arg_val(10);
    constexpr uint32_t SCALE_CHUNK_BYTES = BLK_K * SCALE_STRIP_BYTES;

    const uint32_t w_gate_s_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t w_up_s_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t w_down_s_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t s_byte_off = sub * 64U * SCALE_STRIP_BYTES;
    const uint32_t scratch_base = get_write_ptr(CB_SCR);

    // Pack all 16 raw binary16 scale strips of a BLK_K=16 chunk into rows 0..15 of one 32x32 tile
    // (Face 0: cols 0..15, Face 1: cols 16..31). Upper 16 bits of even-column words are ignored by
    // widen_binary16_dst3(), so no & 0xFFFF mask is needed. Load 4 words at a time to hide L1 latency.
    auto pack_chunk_u16_to_u32 = [&](uint32_t scr_addr, uint32_t dst_addr) {
        const auto* raw32 = reinterpret_cast<const uint32_t*>(scr_addr);
        auto* dst32 = reinterpret_cast<uint32_t*>(dst_addr);
        for (uint32_t j = 0; j < BLK_K; ++j) {
            const uint32_t* r = raw32 + j * 16U;
            uint32_t* f0 = dst32 + j * 16U;
            uint32_t* f1 = dst32 + 256U + j * 16U;
            const uint32_t a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
            const uint32_t a4 = r[4], a5 = r[5], a6 = r[6], a7 = r[7];
            f0[0] = a0;
            f0[1] = a0 >> 16U;
            f0[2] = a1;
            f0[3] = a1 >> 16U;
            f0[4] = a2;
            f0[5] = a2 >> 16U;
            f0[6] = a3;
            f0[7] = a3 >> 16U;
            f0[8] = a4;
            f0[9] = a4 >> 16U;
            f0[10] = a5;
            f0[11] = a5 >> 16U;
            f0[12] = a6;
            f0[13] = a6 >> 16U;
            f0[14] = a7;
            f0[15] = a7 >> 16U;
            const uint32_t b0 = r[8], b1 = r[9], b2 = r[10], b3 = r[11];
            const uint32_t b4 = r[12], b5 = r[13], b6 = r[14], b7 = r[15];
            f1[0] = b0;
            f1[1] = b0 >> 16U;
            f1[2] = b1;
            f1[3] = b1 >> 16U;
            f1[4] = b2;
            f1[5] = b2 >> 16U;
            f1[6] = b3;
            f1[7] = b3 >> 16U;
            f1[8] = b4;
            f1[9] = b4 >> 16U;
            f1[10] = b5;
            f1[11] = b5 >> 16U;
            f1[12] = b6;
            f1[13] = b6 >> 16U;
            f1[14] = b7;
            f1[15] = b7 >> 16U;
        }
    };

    // 12 sequential 16-tile chunks: 4 W_gate + 4 W_up + 4 W_down.
    // Double-buffer CB_SCR so DRAM read of chunk i+1 overlaps with packing of chunk i.
    auto issue_chunk = [&](uint32_t idx, uint32_t scr_slot) {
        uint32_t w_addr;
        uint32_t w_off;
        uint32_t s_addr;
        uint32_t s_off;
        if (idx < 4U) {
            w_addr = w_gate_addr;
            w_off = gu_byte_off + idx * CHUNK_BYTES;
            s_addr = w_gate_s_addr;
            s_off = s_byte_off + idx * SCALE_CHUNK_BYTES;
        } else if (idx < 8U) {
            const uint32_t c = idx - 4U;
            w_addr = w_up_addr;
            w_off = gu_byte_off + c * CHUNK_BYTES;
            s_addr = w_up_s_addr;
            s_off = s_byte_off + c * SCALE_CHUNK_BYTES;
        } else {
            const uint32_t j = idx - 8U;
            w_addr = w_down_addr;
            w_off = dn_byte_off + j * CHUNK_BYTES;
            s_addr = w_down_s_addr;
            s_off = s_byte_off + j * SCALE_CHUNK_BYTES;
        }
        cb_reserve_back(CB_W, BLK_K);
        const uint32_t ww = get_write_ptr(CB_W);
        const uint32_t scr = scratch_base + scr_slot * SCALE_CHUNK_BYTES;
        noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, w_addr + w_off, READ_NOC), ww, CHUNK_BYTES, READ_NOC);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank_id, s_addr + s_off, READ_NOC), scr, SCALE_CHUNK_BYTES, READ_NOC);
    };

    issue_chunk(0U, 0U);
    for (uint32_t idx = 0; idx < 12U; ++idx) {
        const uint32_t cur_slot = idx & 1U;
        noc_async_read_barrier(READ_NOC);
        asm volatile("" ::: "memory");
        cb_push_back(CB_W, BLK_K);
        if (idx + 1U < 12U) {
            issue_chunk(idx + 1U, cur_slot ^ 1U);
        }
        cb_reserve_back(CB_S, 1U);
        pack_chunk_u16_to_u32(scratch_base + cur_slot * SCALE_CHUNK_BYTES, get_write_ptr(CB_S));
        asm volatile("" ::: "memory");
        cb_push_back(CB_S, 1U);
    }
#else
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
#endif
}
