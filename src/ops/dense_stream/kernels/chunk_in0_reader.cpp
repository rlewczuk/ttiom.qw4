// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): 2D-multicast chunk activation reader (x == 0 reads interleaved DRAM x and multicasts across row).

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
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_BLOCK_H = get_compile_time_arg_val(3);
    constexpr uint32_t IN0_BLOCK_W = get_compile_time_arg_val(4);
    constexpr uint32_t NUM_BLOCKS_H = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_BLOCKS_W = get_compile_time_arg_val(6);
    constexpr uint32_t NUM_BLOCKS_K = get_compile_time_arg_val(7);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(8);
    constexpr uint32_t IN0_TILE_BYTES = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_X_READY = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_X_VALID = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(12);
    constexpr auto in0_args = TensorAccessorArgs<13>();

    constexpr uint32_t IN0_BLOCK_TILES = OUT_BLOCK_H * IN0_BLOCK_W;
    constexpr uint32_t IN0_BLOCK_BYTES = IN0_BLOCK_TILES * IN0_TILE_BYTES;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t core_m_start = get_arg_val<uint32_t>(0);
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

    const uint32_t ready_addr = get_semaphore(SEM_X_READY);
    const uint32_t valid_addr = get_semaphore(SEM_X_VALID);
    const uint32_t one_addr = get_semaphore(SEM_ONE);
    volatile tt_l1_ptr uint32_t* sem_x_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* sem_x_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready_noc = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t row_mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

    const auto in0_acc = TensorAccessor(in0_args, x_addr, IN0_TILE_BYTES);

    DeviceZoneScopedN("ds_chunk_in0");
    for (uint32_t bh = 0; bh < NUM_BLOCKS_H; ++bh) {
        const uint32_t m_base = core_m_start + bh * OUT_BLOCK_H;
        for (uint32_t bw = 0; bw < NUM_BLOCKS_W; ++bw) {
            for (uint32_t bk = 0; bk < NUM_BLOCKS_K; ++bk) {
                const uint32_t k_base = bk * IN0_BLOCK_W;
                cb_reserve_back(CB_IN0, IN0_BLOCK_TILES);
                if (is_sender != 0) {
                    const uint32_t dst = get_write_ptr(CB_IN0);
                    uint32_t tile_off = 0;
                    for (uint32_t m = 0; m < OUT_BLOCK_H; ++m) {
                        const uint32_t gm = m_base + m;
                        if (gm < MT) {
                            const uint32_t row_base = gm * KT + k_base;
                            for (uint32_t k = 0; k < IN0_BLOCK_W; ++k) {
                                noc_async_read_page(row_base + k, in0_acc, dst + tile_off * IN0_TILE_BYTES);
                                ++tile_off;
                            }
                        } else {
                            tile_off += IN0_BLOCK_W;
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (GRID_X > 1U) {
                        noc_semaphore_wait(sem_x_ready, GRID_X - 1U);
                        noc_semaphore_set(sem_x_ready, 0);
                        const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                        noc_async_write_multicast(dst, mc_dst, IN0_BLOCK_BYTES, GRID_X - 1U, true);
                        noc_semaphore_set_multicast(one_addr, row_mc_valid, GRID_X - 1U);
                        noc_async_write_barrier();
                    }
                } else {
                    noc_semaphore_set(sem_x_valid, 0);
                    noc_semaphore_inc(sender_ready_noc, 1);
                    noc_semaphore_wait(sem_x_valid, 1);
                }
                cb_push_back(CB_IN0, IN0_BLOCK_TILES);
            }
        }
    }
    noc_async_atomic_barrier();
}
