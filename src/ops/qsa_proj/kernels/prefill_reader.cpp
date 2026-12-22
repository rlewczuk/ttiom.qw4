// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): 2D-multicast prefill BankLocalNMajor DRAM weight reader (y == 0 reads DRAM and multicasts down col).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;

FORCE_INLINE void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16U;
    y = packed & 0xFFFFU;
}

template <uint32_t KT, uint32_t BLK_K, uint32_t MAX_CW, uint32_t BANKS, uint32_t GRID_R, uint32_t NT_B, uint32_t FMT>
FORCE_INLINE void stream_prefill_block(
    uint32_t w_addr,
    uint32_t scale,
    uint32_t col_start,
    uint32_t col_end,
    uint32_t is_sender,
    uint64_t sender_ready_noc,
    uint32_t mc_x0,
    uint32_t mc_y0,
    uint32_t mc_x1,
    uint32_t mc_y1,
    uint64_t col_mc_valid,
    uint32_t one_addr,
    volatile tt_l1_ptr uint32_t* sem_w_ready,
    volatile tt_l1_ptr uint32_t* sem_w_valid) {
    if (col_start >= col_end) {
        return;
    }
    constexpr uint32_t CB_W = (FMT == 0) ? kCbWBf16 : ((FMT == 1 || FMT == 3) ? kCbWBfp8 : kCbWBfp4);
    constexpr uint32_t W_TILE_BYTES = (FMT == 0) ? 2048U : ((FMT == 1 || FMT == 3) ? 1088U : 576U);
    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;
    constexpr uint32_t SLOT_TILES = MAX_CW * BLK_K;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;
    constexpr uint32_t BASE = NT_B / BANKS;
    constexpr uint32_t REM = NT_B % BANKS;
    constexpr uint32_t THRESH = REM * (BASE + 1U);

    for (uint32_t col = col_start; col < col_end; col += MAX_CW) {
        const uint32_t rem_c = col_end - col;
        const uint32_t cw = (rem_c < MAX_CW) ? rem_c : MAX_CW;

        uint32_t bank[MAX_CW];
        uint32_t nl_kt[MAX_CW];
        if (is_sender != 0) {
            for (uint32_t c = 0; c < cw; ++c) {
                const uint32_t g = col + c;
                if (g < THRESH) {
                    bank[c] = g / (BASE + 1U);
                    nl_kt[c] = (g % (BASE + 1U)) * KT;
                } else {
                    const uint32_t off = g - THRESH;
                    bank[c] = REM + off / BASE;
                    nl_kt[c] = (off % BASE) * KT;
                }
            }
        }

        for (uint32_t kc = 0; kc < CHUNKS_PER_N; ++kc) {
            cb_reserve_back(CB_W, SLOT_TILES);
            if constexpr (FMT == 3) {
                static_assert(MAX_CW == 1);
                cb_reserve_back(5, BLK_K);
            }
            if (is_sender != 0) {
                const uint32_t dst = get_write_ptr(CB_W);
                const uint32_t k0 = kc * BLK_K;
                for (uint32_t c = 0; c < cw; ++c) {
                    const uint32_t byte_off = (nl_kt[c] + k0) * W_TILE_BYTES;
                    const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank[c], w_addr + byte_off);
                    noc_async_read(dram_noc, dst + c * CHUNK_BYTES, CHUNK_BYTES);
                }
                if constexpr (FMT == 3) {
                    read_scales<BLK_K>(bank[0], scale + (nl_kt[0] + k0) * 64);
                }
                noc_async_read_barrier();
                if constexpr (GRID_R > 1) {
                    noc_semaphore_wait(sem_w_ready, GRID_R - 1U);
                    noc_semaphore_set(sem_w_ready, 0);
                    const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                    noc_async_write_multicast(dst, mc_dst, cw * CHUNK_BYTES, GRID_R - 1U, true);
                    if constexpr (FMT == 3) {
                        for (uint32_t j = 0; j < BLK_K; j += 32) {
                            const auto raw = get_write_ptr(5) + (j / 32) * 4096 + 2048;
                            const auto mc = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, raw);
                            noc_async_write_multicast(raw, mc, (BLK_K < 32 ? BLK_K : 32) * 64, GRID_R - 1U, true);
                        }
                    }
                    noc_semaphore_set_multicast(one_addr, col_mc_valid, GRID_R - 1U);
                    noc_async_write_barrier();
                }
            } else {
                noc_semaphore_set(sem_w_valid, 0);
                noc_semaphore_inc(sender_ready_noc, 1);
                noc_semaphore_wait(sem_w_valid, 1);
            }
            if constexpr (FMT == 3) {
                expand_scales<BLK_K>();
                cb_push_back(5, BLK_K);
            }
            cb_push_back(CB_W, SLOT_TILES);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_CW = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);
    constexpr uint32_t GRID_R = get_compile_time_arg_val(4);
    constexpr uint32_t NUM_M_PASSES = get_compile_time_arg_val(5);
    constexpr uint32_t FMT_0 = get_compile_time_arg_val(6);
    constexpr uint32_t FMT_1 = get_compile_time_arg_val(7);
    constexpr uint32_t FMT_2 = get_compile_time_arg_val(8);
    constexpr uint32_t FMT_3 = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_W_READY = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_W_VALID = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(12);

    const uint32_t w0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w2_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t w3_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t is_sender = get_arg_val<uint32_t>(0);
    uint32_t sender_x = 0;
    uint32_t sender_y = 0;
    unpack_xy(get_arg_val<uint32_t>(1), sender_x, sender_y);
    uint32_t mc_x0 = 0;
    uint32_t mc_y0 = 0;
    uint32_t mc_x1 = 0;
    uint32_t mc_y1 = 0;
    unpack_xy(get_arg_val<uint32_t>(2), mc_x0, mc_y0);
    unpack_xy(get_arg_val<uint32_t>(3), mc_x1, mc_y1);

    const uint32_t cs0 = get_arg_val<uint32_t>(4);
    const uint32_t ce0 = get_arg_val<uint32_t>(5);
    const uint32_t cs1 = get_arg_val<uint32_t>(6);
    const uint32_t ce1 = get_arg_val<uint32_t>(7);
    const uint32_t cs2 = get_arg_val<uint32_t>(8);
    const uint32_t ce2 = get_arg_val<uint32_t>(9);
    const uint32_t cs3 = get_arg_val<uint32_t>(10);
    const uint32_t ce3 = get_arg_val<uint32_t>(11);

    const uint32_t ready_addr = get_semaphore(SEM_W_READY);
    const uint32_t valid_addr = get_semaphore(SEM_W_VALID);
    const uint32_t one_addr = get_semaphore(SEM_ONE);
    volatile tt_l1_ptr uint32_t* sem_w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* sem_w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready_noc = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t col_mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

    DeviceZoneScopedN("qsa_pre_rd");
    for (uint32_t pass = 0; pass < NUM_M_PASSES; ++pass) {
        stream_prefill_block<KT, BLK_K, MAX_CW, BANKS, GRID_R, 256U, FMT_0>(
            w0_addr,
            get_common_arg_val<uint32_t>(4),
            cs0,
            ce0,
            is_sender,
            sender_ready_noc,
            mc_x0,
            mc_y0,
            mc_x1,
            mc_y1,
            col_mc_valid,
            one_addr,
            sem_w_ready,
            sem_w_valid);
        stream_prefill_block<KT, BLK_K, MAX_CW, BANKS, GRID_R, 16U, FMT_1>(
            w1_addr,
            get_common_arg_val<uint32_t>(5),
            cs1,
            ce1,
            is_sender,
            sender_ready_noc,
            mc_x0,
            mc_y0,
            mc_x1,
            mc_y1,
            col_mc_valid,
            one_addr,
            sem_w_ready,
            sem_w_valid);
        stream_prefill_block<KT, BLK_K, MAX_CW, BANKS, GRID_R, 16U, FMT_2>(
            w2_addr,
            get_common_arg_val<uint32_t>(6),
            cs2,
            ce2,
            is_sender,
            sender_ready_noc,
            mc_x0,
            mc_y0,
            mc_x1,
            mc_y1,
            col_mc_valid,
            one_addr,
            sem_w_ready,
            sem_w_valid);
        stream_prefill_block<KT, BLK_K, MAX_CW, BANKS, GRID_R, 20U, FMT_3>(
            w3_addr,
            0,
            cs3,
            ce3,
            is_sender,
            sender_ready_noc,
            mc_x0,
            mc_y0,
            mc_x1,
            mc_y1,
            col_mc_valid,
            one_addr,
            sem_w_ready,
            sem_w_valid);
    }
    noc_async_atomic_barrier();
}
