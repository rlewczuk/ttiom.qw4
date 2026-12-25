// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC_1) activation gather, shared_gate read, 16-core h all-gather, and output writer for expert_shared.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_H_LOCAL = get_compile_time_arg_val(1);
    constexpr uint32_t CB_H = get_compile_time_arg_val(2);
    constexpr uint32_t CB_GATE_IN = get_compile_time_arg_val(3);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(5);
    constexpr uint32_t X_IS_L1_SHARDED = get_compile_time_arg_val(6);
    constexpr uint32_t OUT_MODE = get_compile_time_arg_val(7);  // 0=DRAM, 1=L1 zero-copy, 2=L1 remote
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(8);
    constexpr uint32_t FALLBACK_M_LIVE = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_X = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_H = get_compile_time_arg_val(11);
    constexpr uint32_t WRITE_NOC = get_compile_time_arg_val(12);

    constexpr auto x_args = TensorAccessorArgs<13>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t kBf16TileBytes = 2048U;
    constexpr uint32_t kFp32TileBytes = 4096U;
    constexpr uint32_t kXShardBytes = 4U * kBf16TileBytes;

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t gate_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t live_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid = get_arg_val<uint32_t>(4);
    // Runtime args 5..20: packed (x<<16 | y) of the 16 worker cores (indexed by peer cid 0..15).
    // Runtime args 21..36: packed (x<<16 | y) of the 16 x_shard cores (when X_IS_L1_SHARDED == 1),
    //                      or fanout tree dsts (when X_IS_L1_SHARDED == 0: arg 21 = n_dsts, 22.. = dst x,y).
    // Runtime arg 37: packed (x<<16 | y) of target out_shard core for this cid (when OUT_MODE == 2).

    DeviceZoneScopedN("expert_shared_wr");

    // 0. Publish m_live into CB_LIVE for TRISC.
    uint32_t m_live = FALLBACK_M_LIVE;
    cb_reserve_back(CB_LIVE, 1);
    const uint32_t live_ptr = get_write_ptr(CB_LIVE);
    if constexpr (HAS_LIVE_ROWS != 0U) {
        const auto live_acc = TensorAccessor(live_args, live_addr, 4U);
        noc_async_read_page(0U, live_acc, live_ptr, 0, WRITE_NOC);
        noc_async_read_barrier(WRITE_NOC);
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_ptr);
        if (m_live == 0U || m_live > 32U) {
            m_live = 32U;
        }
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_ptr) = m_live;
    cb_push_back(CB_LIVE, 1);

    // 1. Gather x (64 BF16 tiles) into CB_X.
    cb_reserve_back(CB_X, 64U);
    const uint32_t x_dst_base = get_write_ptr(CB_X);
    if constexpr (X_IS_L1_SHARDED != 0U) {
        if (m_live <= 4U) {
            constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
            for (uint32_t step = 0; step < 16U; ++step) {
                const uint32_t s = (cid + step) & 15U;
                const uint32_t pxy = get_arg_val<uint32_t>(21U + s);
                const uint32_t sx = pxy >> 16U;
                const uint32_t sy = pxy & 0xFFFFU;
                const uint32_t dst_shard = x_dst_base + s * kXShardBytes;
                for (uint32_t t = 0; t < 4U; ++t) {
                    const uint32_t off = t * kBf16TileBytes;
                    noc_async_read_one_packet(
                        get_noc_addr(sx, sy, x_addr + off, WRITE_NOC), dst_shard + off, kHalfTileBytes, WRITE_NOC);
                }
            }
        } else {
            for (uint32_t step = 0; step < 16U; ++step) {
                const uint32_t s = (cid + step) & 15U;
                const uint32_t pxy = get_arg_val<uint32_t>(21U + s);
                const uint64_t src = get_noc_addr(pxy >> 16U, pxy & 0xFFFFU, x_addr, WRITE_NOC);
                noc_async_read(src, x_dst_base + s * kXShardBytes, kXShardBytes, WRITE_NOC);
            }
        }
        noc_async_read_barrier(WRITE_NOC);
    } else {
        const uint32_t sem_x_addr = get_semaphore(SEM_X);
        auto* sem_x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_x_addr);
        if (cid == 0U) {
            const auto x_acc = TensorAccessor(x_args, x_addr, kBf16TileBytes);
            for (uint32_t k = 0; k < 64U; ++k) {
                noc_async_read_page(k, x_acc, x_dst_base + k * kBf16TileBytes, 0, WRITE_NOC);
            }
            noc_async_read_barrier(WRITE_NOC);
        } else {
            noc_semaphore_wait(sem_x, 1U);
            noc_semaphore_set(sem_x, 0U);
        }
        const uint32_t n_dsts = get_arg_val<uint32_t>(21U);
        for (uint32_t d = 0; d < n_dsts; ++d) {
            const uint32_t pxy = get_arg_val<uint32_t>(22U + d);
            const uint32_t dx = pxy >> 16U;
            const uint32_t dy = pxy & 0xFFFFU;
            noc_async_write(x_dst_base, get_noc_addr(dx, dy, x_dst_base, WRITE_NOC), 64U * kBf16TileBytes, WRITE_NOC);
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_x_addr, WRITE_NOC), 1U, WRITE_NOC);
        }
        if (n_dsts > 0U) {
            noc_async_write_barrier(WRITE_NOC);
        }
    }
    cb_push_back(CB_X, 64U);

    // 2. Read shared_gate (1 FP32 tile) into CB_GATE_IN while TRISC runs Phase 1, and broadcast col 0 across cols.
    cb_reserve_back(CB_GATE_IN, 1U);
    {
        const uint32_t g_ptr = get_write_ptr(CB_GATE_IN);
        const auto gate_acc = TensorAccessor(gate_args, gate_addr, kFp32TileBytes);
        noc_async_read_page(0U, gate_acc, g_ptr, 0, WRITE_NOC);
        noc_async_read_barrier(WRITE_NOC);
        volatile tt_l1_ptr uint32_t* g_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g_ptr);
        const uint32_t rows = (m_live <= 4U) ? 4U : 32U;
        for (uint32_t r = 0U; r < rows; ++r) {
            const uint32_t face_row_base = (r < 16U) ? (r * 16U) : (512U + (r - 16U) * 16U);
            const uint32_t val = g_words[face_row_base];
            for (uint32_t c = 1U; c < 16U; ++c) {
                g_words[face_row_base + c] = val;
            }
            const uint32_t right_base = face_row_base + 256U;
            for (uint32_t c = 0U; c < 16U; ++c) {
                g_words[right_base + c] = val;
            }
        }
    }
    cb_push_back(CB_GATE_IN, 1U);

    // 3. All-gather h (16 BF16 tiles) across all 16 worker cores into CB_H.
    cb_wait_front(CB_H_LOCAL, 1U);
    const uint32_t h_src = get_read_ptr(CB_H_LOCAL);
    cb_reserve_back(CB_H, 16U);
    const uint32_t h_dst_base = get_write_ptr(CB_H);
    const uint32_t sem_h_addr = get_semaphore(SEM_H);
    auto* sem_h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_h_addr);

    const uint32_t h_xfer_bytes = (m_live <= 4U) ? (kBf16TileBytes / 2U) : kBf16TileBytes;
    for (uint32_t step = 0; step < 16U; ++step) {
        const uint32_t peer = (cid + step) & 15U;
        const uint32_t pxy = get_arg_val<uint32_t>(5U + peer);
        const uint32_t dx = pxy >> 16U;
        const uint32_t dy = pxy & 0xFFFFU;
        const uint64_t dst = get_noc_addr(dx, dy, h_dst_base + cid * kBf16TileBytes, WRITE_NOC);
        noc_async_write_one_packet(h_src, dst, h_xfer_bytes, WRITE_NOC);
        if (peer != cid) {
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_h_addr, WRITE_NOC), 1U, WRITE_NOC);
        }
    }
    noc_async_write_barrier(WRITE_NOC);
    noc_semaphore_wait(sem_h, 15U);
    noc_semaphore_set(sem_h, 0U);
    cb_pop_front(CB_H_LOCAL, 1U);
    cb_push_back(CB_H, 16U);

    // 4. Write out (4 FP32 tiles) if not zero-copy sharded L1.
    if constexpr (OUT_MODE == 0U) {
        const auto out_acc = TensorAccessor(out_args, out_addr, kFp32TileBytes);
        for (uint32_t j = 0; j < 4U; ++j) {
            cb_wait_front(CB_OUT, 1U);
            noc_async_write_page(4U * cid + j, out_acc, get_read_ptr(CB_OUT), 0, 0, WRITE_NOC);
            noc_async_write_barrier(WRITE_NOC);
            cb_pop_front(CB_OUT, 1U);
        }
    } else if constexpr (OUT_MODE == 2U) {
        const uint32_t pxy = get_arg_val<uint32_t>(37U);
        const uint32_t dx = pxy >> 16U;
        const uint32_t dy = pxy & 0xFFFFU;
        for (uint32_t j = 0; j < 4U; ++j) {
            cb_wait_front(CB_OUT, 1U);
            const uint64_t dst = get_noc_addr(dx, dy, out_addr + j * kFp32TileBytes, WRITE_NOC);
            noc_async_write_one_packet(get_read_ptr(CB_OUT), dst, kFp32TileBytes, WRITE_NOC);
            noc_async_writes_flushed(WRITE_NOC);
            cb_pop_front(CB_OUT, 1U);
        }
        noc_async_write_barrier(WRITE_NOC);
    }

    noc_async_atomic_barrier(WRITE_NOC);
}
