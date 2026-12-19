// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): 2D-multicast prefill activation row-multicast (x == 0 reads DRAM and multicasts across row)
// and DRAM output writes with inline QGate -> (q, gate) head-interleaved split.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbOutFp32 = 16;
constexpr uint32_t kCbOutBf16 = 17;

constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kBf16TileBytes = 2048U;

FORCE_INLINE void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16U;
    y = packed & 0xFFFFU;
}

template <uint32_t MAX_CW, uint32_t NT_B, typename Acc>
FORCE_INLINE void write_prefill_plain(
    uint32_t cb_out, const Acc& acc, uint32_t m_start, uint32_t rh, uint32_t col_start, uint32_t col_end) {
    for (uint32_t c_off = col_start; c_off < col_end; c_off += MAX_CW) {
        const uint32_t rem = col_end - c_off;
        const uint32_t cw = (rem < MAX_CW) ? rem : MAX_CW;
        for (uint32_t r = 0; r < rh; ++r) {
            const uint32_t row_base = (m_start + r) * NT_B;
            for (uint32_t c = 0; c < cw; ++c) {
                cb_wait_front(cb_out, 1);
                noc_async_write_page(row_base + c_off + c, acc, get_read_ptr(cb_out));
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t IN0_TILE_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_CW = get_compile_time_arg_val(2);
    constexpr uint32_t M_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t GRID_R = get_compile_time_arg_val(4);
    constexpr uint32_t GRID_C = get_compile_time_arg_val(5);
    constexpr uint32_t MAX_RH = get_compile_time_arg_val(6);
    constexpr uint32_t NUM_M_PASSES = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_X_READY = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_X_VALID = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(10);

    constexpr auto in0_args = TensorAccessorArgs<11>();
    constexpr auto q_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto ix_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gate_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t ix_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t row_y = get_arg_val<uint32_t>(0);
    const uint32_t is_sender = get_arg_val<uint32_t>(1);
    uint32_t sender_x = 0;
    uint32_t sender_y = 0;
    unpack_xy(get_arg_val<uint32_t>(2), sender_x, sender_y);
    uint32_t mc_x0 = 0;
    uint32_t mc_y0 = 0;
    uint32_t mc_x1 = 0;
    uint32_t mc_y1 = 0;
    unpack_xy(get_arg_val<uint32_t>(3), mc_x0, mc_y0);
    unpack_xy(get_arg_val<uint32_t>(4), mc_x1, mc_y1);

    const uint32_t cs0 = get_arg_val<uint32_t>(5);
    const uint32_t ce0 = get_arg_val<uint32_t>(6);
    const uint32_t cs1 = get_arg_val<uint32_t>(7);
    const uint32_t ce1 = get_arg_val<uint32_t>(8);
    const uint32_t cs2 = get_arg_val<uint32_t>(9);
    const uint32_t ce2 = get_arg_val<uint32_t>(10);
    const uint32_t cs3 = get_arg_val<uint32_t>(11);
    const uint32_t ce3 = get_arg_val<uint32_t>(12);

    const uint32_t ready_addr = get_semaphore(SEM_X_READY);
    const uint32_t valid_addr = get_semaphore(SEM_X_VALID);
    const uint32_t one_addr = get_semaphore(SEM_ONE);
    volatile tt_l1_ptr uint32_t* sem_x_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* sem_x_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready_noc = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t row_mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

    const auto in0_acc = TensorAccessor(in0_args, x_addr, IN0_TILE_BYTES);
    const auto q_acc = TensorAccessor(q_args, q_addr, kFp32TileBytes);
    const auto gate_acc = TensorAccessor(gate_args, gate_addr, kFp32TileBytes);
    const auto k_acc = TensorAccessor(k_args, k_addr, kFp32TileBytes);
    const auto v_acc = TensorAccessor(v_args, v_addr, kBf16TileBytes);
    const auto ix_acc = TensorAccessor(ix_args, ix_addr, kFp32TileBytes);

    constexpr uint32_t PASS_M = GRID_R * MAX_RH;
    DeviceZoneScopedN("qsa_pre_wr");
    for (uint32_t pass = 0; pass < NUM_M_PASSES; ++pass) {
        const uint32_t pass_m_start = pass * PASS_M;
        const uint32_t rem_m = M_TILES - pass_m_start;
        const uint32_t pass_m_rem = (rem_m < PASS_M) ? rem_m : PASS_M;
        const uint32_t r_start = (row_y * MAX_RH < pass_m_rem) ? (row_y * MAX_RH) : pass_m_rem;
        const uint32_t r_end = ((row_y + 1U) * MAX_RH < pass_m_rem) ? ((row_y + 1U) * MAX_RH) : pass_m_rem;
        const uint32_t rh = r_end - r_start;
        if (rh == 0) {
            continue;
        }
        const uint32_t m_start = pass_m_start + r_start;
        const uint32_t in0_tiles = rh * KT;

        // Phase A: row-multicast activation x into CB_IN0 (strictly separated from DRAM writes).
        cb_reserve_back(kCbIn0, in0_tiles);
        if (is_sender != 0) {
            const uint32_t dst = get_write_ptr(kCbIn0);
            const uint32_t tile_base = m_start * KT;
            for (uint32_t i = 0; i < in0_tiles; ++i) {
                noc_async_read_page(tile_base + i, in0_acc, dst + i * IN0_TILE_BYTES);
            }
            noc_async_read_barrier();
            if constexpr (GRID_C > 1) {
                noc_semaphore_wait(sem_x_ready, GRID_C - 1U);
                noc_semaphore_set(sem_x_ready, 0);
                const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                noc_async_write_multicast(dst, mc_dst, in0_tiles * IN0_TILE_BYTES, GRID_C - 1U, true);
                noc_semaphore_set_multicast(one_addr, row_mc_valid, GRID_C - 1U);
                noc_async_write_barrier();
            }
            cb_push_back(kCbIn0, in0_tiles);
        } else {
            noc_semaphore_set(sem_x_valid, 0);
            noc_semaphore_inc(sender_ready_noc, 1);
            noc_semaphore_wait(sem_x_valid, 1);
            cb_push_back(kCbIn0, in0_tiles);
        }

        // Phase B: write all 4 blocks' outputs for this M-pass.
        for (uint32_t c_off = cs0; c_off < ce0; c_off += MAX_CW) {
            const uint32_t rem = ce0 - c_off;
            const uint32_t cw = (rem < MAX_CW) ? rem : MAX_CW;
            for (uint32_t r = 0; r < rh; ++r) {
                const uint32_t row_base = (m_start + r) * 128U;
                for (uint32_t c = 0; c < cw; ++c) {
                    const uint32_t col = c_off + c;
                    const uint32_t head = col >> 4U;
                    const uint32_t local = col & 15U;
                    const uint32_t dst_col = (head << 3U) | (local & 7U);
                    cb_wait_front(kCbOutFp32, 1);
                    const uint32_t rd = get_read_ptr(kCbOutFp32);
                    const uint32_t page = row_base + dst_col;
                    if (local < 8U) {
                        noc_async_write_page(page, q_acc, rd);
                    } else {
                        noc_async_write_page(page, gate_acc, rd);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(kCbOutFp32, 1);
                }
            }
        }

        write_prefill_plain<MAX_CW, 16U>(kCbOutFp32, k_acc, m_start, rh, cs1, ce1);
        write_prefill_plain<MAX_CW, 16U>(kCbOutBf16, v_acc, m_start, rh, cs2, ce2);
        write_prefill_plain<MAX_CW, 20U>(kCbOutFp32, ix_acc, m_start, rh, cs3, ce3);

        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
