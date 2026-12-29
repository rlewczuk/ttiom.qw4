// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): 2D-multicast chunk BankLocalNMajor weight reader (y == 0 reads owning DRAM banks and multicasts
// down column) and interleaved DRAM output writer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

FORCE_INLINE void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16U;
    y = packed & 0xFFFFU;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t MT = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t OUT_BLOCK_H = get_compile_time_arg_val(6);
    constexpr uint32_t OUT_BLOCK_W = get_compile_time_arg_val(7);
    constexpr uint32_t SUBBLOCK_H = get_compile_time_arg_val(8);
    constexpr uint32_t SUBBLOCK_W = get_compile_time_arg_val(9);
    constexpr uint32_t IN0_BLOCK_W = get_compile_time_arg_val(10);
    constexpr uint32_t NUM_BLOCKS_H = get_compile_time_arg_val(11);
    constexpr uint32_t NUM_BLOCKS_W = get_compile_time_arg_val(12);
    constexpr uint32_t NUM_BLOCKS_K = get_compile_time_arg_val(13);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(14);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(15);
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(16);
    constexpr uint32_t SEM_W_READY = get_compile_time_arg_val(17);
    constexpr uint32_t SEM_W_VALID = get_compile_time_arg_val(18);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(19);
    constexpr auto out_args = TensorAccessorArgs<20>();

    constexpr uint32_t W_BLOCK_TILES = IN0_BLOCK_W * OUT_BLOCK_W;
    constexpr uint32_t W_BLOCK_BYTES = W_BLOCK_TILES * W_TILE_BYTES;
    constexpr uint32_t SUBBLOCK_TILES = SUBBLOCK_H * SUBBLOCK_W;
    constexpr uint32_t NUM_SUB_H = OUT_BLOCK_H / SUBBLOCK_H;
    constexpr uint32_t NUM_SUB_W = OUT_BLOCK_W / SUBBLOCK_W;
    constexpr uint32_t BASE = NT / BANKS;
    constexpr uint32_t REM = NT % BANKS;
    constexpr uint32_t THRESH = REM * (BASE + 1U);
    constexpr uint32_t SAFE_BASE = BASE > 0U ? BASE : 1U;

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t core_m_start = get_arg_val<uint32_t>(0);
    const uint32_t core_n_start = get_arg_val<uint32_t>(1);
    const uint32_t is_sender = get_arg_val<uint32_t>(2);
    uint32_t sender_x = 0;
    uint32_t sender_y = 0;
    unpack_xy(get_arg_val<uint32_t>(3), sender_x, sender_y);
    uint32_t mc_x0 = 0;
    uint32_t mc_y0 = 0;
    uint32_t mc_x1 = 0;
    uint32_t mc_y1 = 0;
    unpack_xy(get_arg_val<uint32_t>(4), mc_x0, mc_y0);
    unpack_xy(get_arg_val<uint32_t>(5), mc_x1, mc_y1);

    const uint32_t ready_addr = get_semaphore(SEM_W_READY);
    const uint32_t valid_addr = get_semaphore(SEM_W_VALID);
    const uint32_t one_addr = get_semaphore(SEM_ONE);
    volatile tt_l1_ptr uint32_t* sem_w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* sem_w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready_noc = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t col_mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

    const auto out_acc = TensorAccessor(out_args, out_addr, OUT_TILE_BYTES);

    DeviceZoneScopedN("ds_chunk_in1_out");
    for (uint32_t bh = 0; bh < NUM_BLOCKS_H; ++bh) {
        const uint32_t m_base = core_m_start + bh * OUT_BLOCK_H;
        for (uint32_t bw = 0; bw < NUM_BLOCKS_W; ++bw) {
            const uint32_t n_base = core_n_start + bw * OUT_BLOCK_W;
            for (uint32_t bk = 0; bk < NUM_BLOCKS_K; ++bk) {
                const uint32_t k_base = bk * IN0_BLOCK_W;
                cb_reserve_back(CB_W, W_BLOCK_TILES);
                if (is_sender != 0) {
                    const uint32_t dst = get_write_ptr(CB_W);
                    for (uint32_t n = 0; n < OUT_BLOCK_W; ++n) {
                        const uint32_t gn = n_base + n;
                        if (gn < NT) {
                            uint32_t bank_id = 0;
                            uint32_t nl = 0;
                            if (gn < THRESH) {
                                bank_id = gn / (BASE + 1U);
                                nl = gn % (BASE + 1U);
                            } else {
                                const uint32_t off = gn - THRESH;
                                bank_id = REM + off / SAFE_BASE;
                                nl = off % SAFE_BASE;
                            }
                            const uint64_t col_base = static_cast<uint64_t>(nl) * KT + k_base;
                            if constexpr (IN0_BLOCK_W == 1U) {
                                const uint64_t src = get_noc_addr_from_bank_id<true>(
                                    bank_id, w_addr + static_cast<uint32_t>(col_base * W_TILE_BYTES));
                                noc_async_read(src, dst + n * W_TILE_BYTES, W_TILE_BYTES);
                            } else {
                                for (uint32_t k = 0; k < IN0_BLOCK_W; ++k) {
                                    const uint64_t src = get_noc_addr_from_bank_id<true>(
                                        bank_id, w_addr + static_cast<uint32_t>((col_base + k) * W_TILE_BYTES));
                                    noc_async_read(src, dst + (k * OUT_BLOCK_W + n) * W_TILE_BYTES, W_TILE_BYTES);
                                }
                            }
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (GRID_Y > 1U) {
                        noc_semaphore_wait(sem_w_ready, GRID_Y - 1U);
                        noc_semaphore_set(sem_w_ready, 0);
                        const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                        noc_async_write_multicast(dst, mc_dst, W_BLOCK_BYTES, GRID_Y - 1U, true);
                        noc_semaphore_set_multicast(one_addr, col_mc_valid, GRID_Y - 1U);
                        noc_async_write_barrier();
                    }
                } else {
                    noc_semaphore_set(sem_w_valid, 0);
                    noc_semaphore_inc(sender_ready_noc, 1);
                    noc_semaphore_wait(sem_w_valid, 1);
                }
                cb_push_back(CB_W, W_BLOCK_TILES);
            }

            for (uint32_t sbh = 0; sbh < NUM_SUB_H; ++sbh) {
                for (uint32_t sbw = 0; sbw < NUM_SUB_W; ++sbw) {
                    cb_wait_front(CB_OUT, SUBBLOCK_TILES);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    uint32_t tile_idx = 0;
                    for (uint32_t sh = 0; sh < SUBBLOCK_H; ++sh) {
                        const uint32_t gm = m_base + sbh * SUBBLOCK_H + sh;
                        for (uint32_t sw = 0; sw < SUBBLOCK_W; ++sw) {
                            const uint32_t gn = n_base + sbw * SUBBLOCK_W + sw;
                            if (gm < MT && gn < NT) {
                                noc_async_write_page(gm * NT + gn, out_acc, rd + tile_idx * OUT_TILE_BYTES);
                            }
                            ++tile_idx;
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, SUBBLOCK_TILES);
                }
            }
            noc_async_write_barrier();
        }
    }
    noc_async_atomic_barrier();
}
