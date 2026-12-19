// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): multi-row DRAM dataflow kernel for gr_up_mix (M_TILES > 1).
//   - Direct DRAM reads of act[m] and xn[m] into double-buffered CB_ACT / CB_XN (prefetching m + 1).
//   - Ping-pong CB_RECV[m & 1] with SEM_RECV_0/1 and per-slot monotonic credit SEM_ACK_0/1 so no
//     fast combiner can prematurely release a slow combiner's CB_RECV slot.
//   - Writes DRAM-interleaved FP32/BF16 outputs and optional DRAM mirror.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;

inline void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16;
    y = packed & 0xFFFFU;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(0);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(5);
    constexpr uint32_t KT = get_compile_time_arg_val(6);
    constexpr uint32_t OUT_BF16_DRAM = get_compile_time_arg_val(7);
    constexpr uint32_t OUT_FP32_DRAM = get_compile_time_arg_val(8);
    constexpr uint32_t MIRROR_BF16 = get_compile_time_arg_val(9);
    constexpr uint32_t MIRROR_FP32 = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_RECV_0 = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_RECV_1 = get_compile_time_arg_val(12);
    constexpr uint32_t SEM_ACK_0 = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_ACK_1 = get_compile_time_arg_val(14);

    constexpr auto act_args = TensorAccessorArgs<15>();
    constexpr auto xn_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto out_bf16_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto out_fp32_args = TensorAccessorArgs<out_bf16_args.next_compile_time_args_offset()>();
    constexpr auto mirror_args = TensorAccessorArgs<out_fp32_args.next_compile_time_args_offset()>();

    constexpr uint32_t PACK_FP32 = (OUT_FP32_DRAM != 0 || MIRROR_FP32 != 0) ? 1U : 0U;
    constexpr uint32_t PACK_BF16 = (OUT_BF16_DRAM != 0 || MIRROR_BF16 != 0) ? 1U : 0U;
    constexpr uint32_t SLOT_BYTES = 16U * kFp32TileBytes;

    uint32_t arg_idx = 0;
    const uint32_t act_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t xn_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_bf16_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_fp32_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mirror_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t stream_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_u_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t m_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t m_count = get_arg_val<uint32_t>(arg_idx++);

    // 4 destination combiner coords (Phase 1 scatter) and 4 source sender coords (Phase 2 ack).
    uint32_t dst_x[4];
    uint32_t dst_y[4];
    for (uint32_t g = 0; g < 4; ++g) {
        unpack_xy(get_arg_val<uint32_t>(arg_idx++), dst_x[g], dst_y[g]);
    }
    uint32_t src_x[4];
    uint32_t src_y[4];
    for (uint32_t s = 0; s < 4; ++s) {
        unpack_xy(get_arg_val<uint32_t>(arg_idx++), src_x[s], src_y[s]);
    }

    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t sem_recv_0_addr = get_semaphore(SEM_RECV_0);
    const uint32_t sem_recv_1_addr = get_semaphore(SEM_RECV_1);
    const uint32_t sem_ack_0_addr = get_semaphore(SEM_ACK_0);
    const uint32_t sem_ack_1_addr = get_semaphore(SEM_ACK_1);
    volatile tt_l1_ptr uint32_t* sem_recv_0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_0_addr);
    volatile tt_l1_ptr uint32_t* sem_recv_1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_1_addr);
    volatile tt_l1_ptr uint32_t* sem_ack_0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ack_0_addr);
    volatile tt_l1_ptr uint32_t* sem_ack_1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ack_1_addr);

    const auto act_acc = TensorAccessor(act_args, act_addr, kFp32TileBytes);
    const auto xn_acc = TensorAccessor(xn_args, xn_addr, kFp32TileBytes);
    const auto out_bf16_acc = TensorAccessor(out_bf16_args, out_bf16_addr, kBf16TileBytes);
    const auto out_fp32_acc = TensorAccessor(out_fp32_args, out_fp32_addr, kFp32TileBytes);
    const auto mirror_acc =
        TensorAccessor(mirror_args, mirror_addr, (MIRROR_BF16 != 0) ? kBf16TileBytes : kFp32TileBytes);

    auto issue_act_xn_read = [&](uint32_t m_idx) {
        cb_reserve_back(CB_ACT, KT);
        const uint32_t act_dst = get_write_ptr(CB_ACT);
        const uint32_t act_row_base = m_idx * KT;
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read_page(act_row_base + k, act_acc, act_dst + k * kFp32TileBytes);
        }

        cb_reserve_back(CB_XN, 16);
        const uint32_t xn_dst = get_write_ptr(CB_XN);
        const uint32_t xn_row_base = m_idx * 256U;
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t stream_base = xn_row_base + s * 64U + out_u_start;
            for (uint32_t lu = 0; lu < 4; ++lu) {
                noc_async_read_page(stream_base + lu, xn_acc, xn_dst + (s * 4U + lu) * kFp32TileBytes);
            }
        }
    };

    DeviceZoneScopedN("gr_up_mix_mr_wr");

    // Prime double-buffered act/xn pipeline with m_local = 0 (sync) and m_local = 1 (async).
    issue_act_xn_read(m_start);
    noc_async_read_barrier();
    cb_push_back(CB_ACT, KT);
    cb_push_back(CB_XN, 16);
    if (m_count > 1U) {
        issue_act_xn_read(m_start + 1U);
    }

    for (uint32_t m_local = 0; m_local < m_count; ++m_local) {
        const uint32_t m = m_start + m_local;
        const uint32_t slot = m_local & 1U;
        const uint32_t slot_recv_base = recv_base + slot * SLOT_BYTES;
        const uint32_t slot_sem_recv_addr = (slot == 0U) ? sem_recv_0_addr : sem_recv_1_addr;
        volatile tt_l1_ptr uint32_t* slot_sem_recv = (slot == 0U) ? sem_recv_0 : sem_recv_1;
        const uint32_t slot_sem_ack_addr = (slot == 0U) ? sem_ack_0_addr : sem_ack_1_addr;
        volatile tt_l1_ptr uint32_t* slot_sem_ack = (slot == 0U) ? sem_ack_0 : sem_ack_1;

        if (m_local >= 2U) {
            noc_semaphore_wait_min(slot_sem_ack, (m_local >> 1U) * 4U);
        }

        // Phase 1: scatter 4 groups of 4 FP32 g tiles to destination combiners' CB_RECV[slot].
        const uint32_t dst_slot_base = slot_recv_base + stream_id * 4U * kFp32TileBytes;
        for (uint32_t grp = 0; grp < 4; ++grp) {
            const uint32_t dx = dst_x[grp];
            const uint32_t dy = dst_y[grp];
            cb_wait_front(CB_PART, 4);
            const uint32_t src_base = get_read_ptr(CB_PART);
            for (uint32_t t = 0; t < 4; ++t) {
                noc_async_write(
                    src_base + t * kFp32TileBytes,
                    get_noc_addr(dx, dy, dst_slot_base + t * kFp32TileBytes),
                    kFp32TileBytes);
            }
            noc_semaphore_inc(get_noc_addr(dx, dy, slot_sem_recv_addr), 1);
            noc_async_writes_flushed();
            cb_pop_front(CB_PART, 4);
        }

        // Phase 2: receive all 4 streams' 4 g tiles and signal TRISC.
        cb_reserve_back(CB_RECV, 16);
        noc_semaphore_wait(slot_sem_recv, 4);
        noc_semaphore_set(slot_sem_recv, 0);
        cb_push_back(CB_RECV, 16);

        // Wait for first TRISC output (TRISC already popped CB_XN and CB_RECV before pushing CB_OUT_*).
        if constexpr (PACK_FP32 != 0) {
            cb_wait_front(CB_OUT_FP32, 4);
        } else {
            cb_wait_front(CB_OUT_BF16, 4);
        }

        // Immediately ack the 4 source cores for this slot.
        for (uint32_t s = 0; s < 4; ++s) {
            noc_semaphore_inc(get_noc_addr(src_x[s], src_y[s], slot_sem_ack_addr), 1);
        }

        const uint32_t out_row_base = m * 64U + out_u_start;
        if constexpr (PACK_FP32 != 0) {
            const uint32_t rd_base = get_read_ptr(CB_OUT_FP32);
            for (uint32_t lu = 0; lu < 4; ++lu) {
                const uint32_t rd = rd_base + lu * kFp32TileBytes;
                if constexpr (OUT_FP32_DRAM != 0) {
                    noc_async_write_page(out_row_base + lu, out_fp32_acc, rd);
                }
                if constexpr (MIRROR_FP32 != 0) {
                    noc_async_write_page(out_row_base + lu, mirror_acc, rd);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT_FP32, 4);
        }
        if constexpr (PACK_BF16 != 0) {
            if constexpr (PACK_FP32 != 0) {
                cb_wait_front(CB_OUT_BF16, 4);
            }
            const uint32_t rd_base = get_read_ptr(CB_OUT_BF16);
            for (uint32_t lu = 0; lu < 4; ++lu) {
                const uint32_t rd = rd_base + lu * kBf16TileBytes;
                if constexpr (OUT_BF16_DRAM != 0) {
                    noc_async_write_page(out_row_base + lu, out_bf16_acc, rd);
                }
                if constexpr (MIRROR_BF16 != 0) {
                    noc_async_write_page(out_row_base + lu, mirror_acc, rd);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT_BF16, 4);
        }

        // Finish m_local + 1 prefetch and start m_local + 2 prefetch.
        if (m_local + 1U < m_count) {
            noc_async_read_barrier();
            cb_push_back(CB_ACT, KT);
            cb_push_back(CB_XN, 16);
            if (m_local + 2U < m_count) {
                issue_act_xn_read(m + 2U);
            }
        }
    }

    // Drain both per-slot ack semaphores and reset to 0 for back-to-back calls.
    const uint32_t num_even = (m_count + 1U) / 2U;
    const uint32_t num_odd = m_count / 2U;
    noc_semaphore_wait(sem_ack_0, num_even * 4U);
    noc_semaphore_set(sem_ack_0, 0);
    if (num_odd > 0U) {
        noc_semaphore_wait(sem_ack_1, num_odd * 4U);
        noc_semaphore_set(sem_ack_1, 0);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
