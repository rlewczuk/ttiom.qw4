// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): 3-stage inter-core NoC + DRAM output writes (streams DRAM reads run on NCRISC NOC_0).
// Stage 1: 4-core per-stream BlockNorm reduction + scale broadcast.
// Stage 2: 16-core GrDown reduction + act[0..7] all-gather + optional post_out DRAM write.
// Stage 3: 4-stream scatter of local (g * xn) + DRAM output writes (x_fp32_out / x_bf16_out).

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
    constexpr uint32_t CB_NORM_PART = get_compile_time_arg_val(0);
    constexpr uint32_t CB_NORM_RECV = get_compile_time_arg_val(1);
    constexpr uint32_t CB_NORM_S = get_compile_time_arg_val(2);
    constexpr uint32_t CB_NORM_SCALE = get_compile_time_arg_val(3);
    constexpr uint32_t CB_DOWN_PART = get_compile_time_arg_val(4);
    constexpr uint32_t CB_DOWN_RECV = get_compile_time_arg_val(5);
    constexpr uint32_t CB_DOWN_OUT = get_compile_time_arg_val(6);
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(7);
    constexpr uint32_t CB_UP_PART = get_compile_time_arg_val(8);
    constexpr uint32_t CB_UP_RECV = get_compile_time_arg_val(9);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(10);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(11);
    constexpr uint32_t NT_DOWN = get_compile_time_arg_val(12);
    constexpr uint32_t EMIT_INJECT = get_compile_time_arg_val(13);
    constexpr uint32_t EMIT_FP32 = get_compile_time_arg_val(14);
    constexpr uint32_t EMIT_BF16 = get_compile_time_arg_val(15);
    constexpr uint32_t SEM_NORM_RECV = get_compile_time_arg_val(16);
    constexpr uint32_t SEM_NORM_SCALE = get_compile_time_arg_val(17);
    constexpr uint32_t SEM_DOWN_RECV = get_compile_time_arg_val(18);
    constexpr uint32_t SEM_ACT_RECV = get_compile_time_arg_val(19);
    constexpr uint32_t SEM_UP_RECV = get_compile_time_arg_val(20);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(21);

    constexpr auto post_args = TensorAccessorArgs<22>();
    constexpr auto out_fp32_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto out_bf16_args = TensorAccessorArgs<out_fp32_args.next_compile_time_args_offset()>();

    constexpr uint32_t OUT_TILES_PER_ROW = 64;

    const uint32_t post_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_fp32_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_bf16_addr = get_arg_val<uint32_t>(2);
    const uint32_t cid = get_arg_val<uint32_t>(3);
    const uint32_t m_start = get_arg_val<uint32_t>(4);
    const uint32_t m_count = get_arg_val<uint32_t>(5);
    const uint32_t cra_base = get_arg_val<uint32_t>(6);
    const uint32_t use_st_mcast = get_arg_val<uint32_t>(7);
    const uint32_t st_mc_start = get_arg_val<uint32_t>(8);
    const uint32_t st_mc_end = get_arg_val<uint32_t>(9);

    uint32_t st_x0 = 0, st_y0 = 0, st_x1 = 0, st_y1 = 0;
    unpack_xy(st_mc_start, st_x0, st_y0);
    unpack_xy(st_mc_end, st_x1, st_y1);

    const uint32_t stream_id = cid / 4U;
    const uint32_t stream_lane = cid % 4U;
    const uint32_t out_u_start = cid * 4U;

    uint32_t grp_x[16];
    uint32_t grp_y[16];
    for (uint32_t i = 0; i < 16; ++i) {
        unpack_xy(get_common_arg_val<uint32_t>(cra_base + i), grp_x[i], grp_y[i]);
    }

    const uint32_t sem_norm_recv_addr = get_semaphore(SEM_NORM_RECV);
    const uint32_t sem_norm_scale_addr = get_semaphore(SEM_NORM_SCALE);
    const uint32_t sem_down_recv_addr = get_semaphore(SEM_DOWN_RECV);
    const uint32_t sem_act_recv_addr = get_semaphore(SEM_ACT_RECV);
    const uint32_t sem_up_recv_addr = get_semaphore(SEM_UP_RECV);
    const uint32_t sem_one_addr = get_semaphore(SEM_ONE);

    volatile tt_l1_ptr uint32_t* sem_norm_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_norm_recv_addr);
    volatile tt_l1_ptr uint32_t* sem_norm_scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_norm_scale_addr);
    volatile tt_l1_ptr uint32_t* sem_down_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_down_recv_addr);
    volatile tt_l1_ptr uint32_t* sem_act_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_act_recv_addr);
    volatile tt_l1_ptr uint32_t* sem_up_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_up_recv_addr);

    const uint32_t norm_recv_base = get_write_ptr(CB_NORM_RECV);
    const uint32_t norm_scale_base = get_write_ptr(CB_NORM_SCALE);
    const uint32_t down_part_base = get_read_ptr(CB_DOWN_PART);
    const uint32_t down_recv_base = get_write_ptr(CB_DOWN_RECV);
    const uint32_t act_base = get_write_ptr(CB_ACT);
    const uint32_t up_part_base = get_read_ptr(CB_UP_PART);
    const uint32_t up_recv_base = get_write_ptr(CB_UP_RECV);

    const auto post_acc = TensorAccessor(post_args, post_addr, kFp32TileBytes);
    const auto out_fp32_acc = TensorAccessor(out_fp32_args, out_fp32_addr, kFp32TileBytes);
    const auto out_bf16_acc = TensorAccessor(out_bf16_args, out_bf16_addr, kBf16TileBytes);

    const uint32_t norm_reducer_cid = stream_id * 4U;
    const uint32_t norm_rx = grp_x[norm_reducer_cid];
    const uint32_t norm_ry = grp_y[norm_reducer_cid];
    const uint32_t up_dst_slot_off = stream_id * 4U * kFp32TileBytes;
    const uint32_t up_dst_cid_base = stream_lane * 4U;

    DeviceZoneScopedN("gr_chunk_wr");

    uint32_t pending_out = 0;
    uint32_t down_slot = 0;
    for (uint32_t m_local = 0; m_local < m_count; ++m_local) {
        const uint32_t m = m_start + m_local;

        // ---- Stage 1: BlockNorm 4-core stream reduction + scale broadcast ----
        // Flush/pop CB_NORM_PART (aliased with CB_DOWN_OUT) and CB_NORM_S (aliased with CB_DOWN_PART/CB_UP_PART)
        // before pushing CB_NORM_SCALE so TRISC cannot overwrite them in Stage 2.
        cb_wait_front(CB_NORM_PART, 1);
        noc_async_write_one_packet(
            get_read_ptr(CB_NORM_PART),
            get_noc_addr(norm_rx, norm_ry, norm_recv_base + stream_lane * kFp32TileBytes),
            kFp32TileBytes);
        noc_semaphore_inc(get_noc_addr(norm_rx, norm_ry, sem_norm_recv_addr), 1);

        if (stream_lane == 0U) {
            cb_reserve_back(CB_NORM_RECV, 4);
            noc_semaphore_wait(sem_norm_recv, 4);
            noc_semaphore_set(sem_norm_recv, 0);
            cb_push_back(CB_NORM_RECV, 4);

            cb_wait_front(CB_NORM_S, 1);
            const uint32_t s_ptr = get_read_ptr(CB_NORM_S);
            if (use_st_mcast != 0U) {
                const uint64_t mc_scale = get_noc_multicast_addr(st_x0, st_y0, st_x1, st_y1, norm_scale_base);
                const uint64_t mc_sem = get_noc_multicast_addr(st_x0, st_y0, st_x1, st_y1, sem_norm_scale_addr);
                noc_async_write_multicast_loopback_src(s_ptr, mc_scale, kFp32TileBytes, 4U, true);
                noc_semaphore_set_multicast_loopback_src(sem_one_addr, mc_sem, 4U);
            } else {
                for (uint32_t p = 0; p < 4U; ++p) {
                    const uint32_t px = grp_x[norm_reducer_cid + p];
                    const uint32_t py = grp_y[norm_reducer_cid + p];
                    noc_async_write_one_packet(s_ptr, get_noc_addr(px, py, norm_scale_base), kFp32TileBytes);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_norm_scale_addr), 1);
                }
            }
        }

        cb_reserve_back(CB_NORM_SCALE, 1);
        noc_semaphore_wait(sem_norm_scale, 1);
        noc_semaphore_set(sem_norm_scale, 0);
        noc_async_writes_flushed();
        cb_pop_front(CB_NORM_PART, 1);
        if (stream_lane == 0U) {
            cb_pop_front(CB_NORM_S, 1);
        }
        cb_push_back(CB_NORM_SCALE, 1);

        // ---- Stage 2: GrDown 16-core reduction + act[0..7] all-gather + optional post_out ----
        // CB_DOWN_PART is double-buffered (8 tiles = 2 x 4-tile slots): defer flush/pop by 1 slot, and
        // flush/pop the final slot and CB_DOWN_OUT before pushing CB_ACT (aliased with CB_UP_PART / CB_NORM_PART).
        uint32_t pending_down = 0U;
        for (uint32_t n0 = 0; n0 < NT_DOWN; n0 += 4U) {
            const uint32_t batch = (NT_DOWN - n0 >= 4U) ? 4U : (NT_DOWN - n0);
            cb_wait_front(CB_DOWN_PART, pending_down + 4U);
            const uint32_t slot_ptr = down_part_base + down_slot * 4U * kFp32TileBytes;
            down_slot ^= 1U;
            for (uint32_t bi = 0; bi < batch; ++bi) {
                const uint32_t b = (bi + cid) % batch;
                const uint32_t n = n0 + b;
                const uint32_t rx = grp_x[n];
                const uint32_t ry = grp_y[n];
                noc_async_write_one_packet(
                    slot_ptr + b * kFp32TileBytes,
                    get_noc_addr(rx, ry, down_recv_base + cid * kFp32TileBytes),
                    kFp32TileBytes);
                noc_semaphore_inc(get_noc_addr(rx, ry, sem_down_recv_addr), 1);
            }
            if (pending_down != 0U) {
                noc_async_writes_flushed();
                cb_pop_front(CB_DOWN_PART, 4U);
            } else {
                pending_down = 4U;
            }
        }

        if (cid < NT_DOWN) {
            cb_reserve_back(CB_DOWN_RECV, 16);
            noc_semaphore_wait(sem_down_recv, 16);
            noc_semaphore_set(sem_down_recv, 0);
            cb_push_back(CB_DOWN_RECV, 16);

            cb_wait_front(CB_DOWN_OUT, 1);
            const uint32_t out_ptr = get_read_ptr(CB_DOWN_OUT);
            if (cid < 8U) {
                const uint32_t act_tile_off = cid * kFp32TileBytes;
                for (uint32_t wi = 0; wi < 16U; ++wi) {
                    const uint32_t w = (wi + cid) & 15U;
                    noc_async_write_one_packet(
                        out_ptr, get_noc_addr(grp_x[w], grp_y[w], act_base + act_tile_off), kFp32TileBytes);
                    noc_semaphore_inc(get_noc_addr(grp_x[w], grp_y[w], sem_act_recv_addr), 1);
                }
            } else if constexpr (EMIT_INJECT != 0) {
                // Include cid == 8 in the Stage 2 barrier so no core can enter m_local + 1
                // Stage 2a and overwrite CB_DOWN_RECV / sem_down_recv before cid == 8 finishes consuming them.
                for (uint32_t wi = 0; wi < 16U; ++wi) {
                    const uint32_t w = (wi + cid) & 15U;
                    noc_semaphore_inc(get_noc_addr(grp_x[w], grp_y[w], sem_act_recv_addr), 1);
                }
                noc_async_write_page(m, post_acc, out_ptr);
            }
        }

        cb_reserve_back(CB_ACT, 8);
        noc_semaphore_wait(sem_act_recv, NT_DOWN);
        noc_semaphore_set(sem_act_recv, 0);
        noc_async_writes_flushed();
        if (pending_down != 0U) {
            cb_pop_front(CB_DOWN_PART, 4U);
        }
        if (cid < NT_DOWN) {
            cb_pop_front(CB_DOWN_OUT, 1);
        }
        cb_push_back(CB_ACT, 8);

        // ---- Stage 3: GrUpMix scatter of local (g * xn) + 4-stream combine + DRAM outputs ----
        // CB_UP_PART is double-buffered (8 tiles = 2 x 4-tile scatter groups): defer flush/pop by 1 group.
        uint32_t pending_up = 0U;
        for (uint32_t grp = 0; grp < 4U; ++grp) {
            const uint32_t dst_cid = up_dst_cid_base + grp;
            const uint32_t dx = grp_x[dst_cid];
            const uint32_t dy = grp_y[dst_cid];
            cb_wait_front(CB_UP_PART, pending_up + 4U);
            const uint32_t rd_ptr = up_part_base + ((grp & 1U) * 4U * kFp32TileBytes);
            noc_async_write_one_packet(
                rd_ptr, get_noc_addr(dx, dy, up_recv_base + up_dst_slot_off), 4U * kFp32TileBytes);
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_up_recv_addr), 1);
            if (pending_up != 0U) {
                noc_async_writes_flushed();
                cb_pop_front(CB_UP_PART, 4U);
            } else {
                pending_up = 4U;
            }
        }

        cb_reserve_back(CB_UP_RECV, 16);
        noc_semaphore_wait(sem_up_recv, 4);
        noc_semaphore_set(sem_up_recv, 0);
        cb_push_back(CB_UP_RECV, 16);
        if (pending_up != 0U) {
            noc_async_writes_flushed();
            cb_pop_front(CB_UP_PART, 4U);
        }

        // Pop previous iteration's double-buffered DRAM outputs now that Stage 1-3a hid their write flush.
        if (pending_out != 0U) {
            if constexpr (EMIT_FP32 != 0) {
                cb_pop_front(CB_OUT_FP32, 4);
            }
            if constexpr (EMIT_BF16 != 0) {
                cb_pop_front(CB_OUT_BF16, 4);
            }
            pending_out = 0U;
        }

        const uint32_t out_row_base = m * OUT_TILES_PER_ROW + out_u_start;
        if constexpr (EMIT_FP32 != 0) {
            cb_wait_front(CB_OUT_FP32, 4);
            const uint32_t rd_base = get_read_ptr(CB_OUT_FP32);
            for (uint32_t lu = 0; lu < 4U; ++lu) {
                noc_async_write_page(out_row_base + lu, out_fp32_acc, rd_base + lu * kFp32TileBytes);
            }
        }
        if constexpr (EMIT_BF16 != 0) {
            cb_wait_front(CB_OUT_BF16, 4);
            const uint32_t rd_base = get_read_ptr(CB_OUT_BF16);
            for (uint32_t lu = 0; lu < 4U; ++lu) {
                noc_async_write_page(out_row_base + lu, out_bf16_acc, rd_base + lu * kBf16TileBytes);
            }
        }
        pending_out = 1U;
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if (pending_out != 0U) {
        if constexpr (EMIT_FP32 != 0) {
            cb_pop_front(CB_OUT_FP32, 4);
        }
        if constexpr (EMIT_BF16 != 0) {
            cb_pop_front(CB_OUT_BF16, 4);
        }
    }
}
