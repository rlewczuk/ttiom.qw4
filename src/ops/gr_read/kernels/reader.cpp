// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): streams K-sharded DRAM w_down_inject into CB_W_DOWN, then immediately streams
// BankLocalNMajor DRAM w_up into CB_W_UP (overlapping w_up reads with GrDown reduction and act broadcast).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(0);
    constexpr uint32_t DOWN_NT = get_compile_time_arg_val(1);
    constexpr uint32_t DOWN_KT_PER_BANK = get_compile_time_arg_val(2);
    constexpr uint32_t DOWN_KT_PER_WORKER = get_compile_time_arg_val(3);
    constexpr uint32_t DOWN_BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t W_DOWN_TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(6);
    constexpr uint32_t UP_KT = get_compile_time_arg_val(7);
    constexpr uint32_t UP_BLK_N = get_compile_time_arg_val(8);
    constexpr uint32_t W_UP_TILE_BYTES = get_compile_time_arg_val(9);
    constexpr uint32_t CB_W_DOWN_TILES = get_compile_time_arg_val(10);
    constexpr uint32_t CB_W_UP_TILES = get_compile_time_arg_val(11);

    constexpr uint32_t DOWN_CHUNKS_PER_N = DOWN_KT_PER_WORKER / DOWN_BLK_K;
    constexpr uint32_t DOWN_CHUNK_BYTES = DOWN_BLK_K * W_DOWN_TILE_BYTES;
    constexpr uint32_t UP_CHUNK_TILES = UP_BLK_N * UP_KT;
    constexpr uint32_t UP_CHUNK_BYTES = UP_CHUNK_TILES * W_UP_TILE_BYTES;

    const uint32_t w_down_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t down_bank_k_start = get_arg_val<uint32_t>(3);
    const uint32_t up_n_start = get_arg_val<uint32_t>(4);
    const uint32_t up_n_end = get_arg_val<uint32_t>(5);

    // Phase 1: stream w_down_inject (K-sharded DRAM).
    {
        DeviceZoneScopedN("grr_r_w_down");
#ifdef GR_DOWN_Q8
        const uint32_t down_scales_addr = get_arg_val<uint32_t>(6);
        for (uint32_t n = 0; n < DOWN_NT; ++n) {
            uint32_t tile_off = n * DOWN_KT_PER_BANK + down_bank_k_start;
            for (uint32_t c = 0; c < DOWN_CHUNKS_PER_N; ++c) {
                cb_reserve_back(CB_W_DOWN, DOWN_BLK_K);
                const uint64_t dram_noc =
                    get_noc_addr_from_bank_id<true>(bank_id, w_down_addr + tile_off * W_DOWN_TILE_BYTES);
                noc_async_read(dram_noc, get_write_ptr(CB_W_DOWN), DOWN_CHUNK_BYTES);
                cb_reserve_back(CB_DOWN_SCALE, DOWN_BLK_K);
                const uint32_t scratch = get_write_ptr(CB_DOWN_RAW);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank_id, down_scales_addr + tile_off * 64),
                    scratch,
                    DOWN_BLK_K * 64);
                noc_async_read_barrier();
                const auto* raw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
                for (uint32_t j = 0; j < DOWN_BLK_K; ++j) {
                    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_DOWN_SCALE) + 4096 * j);
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        const uint32_t bits =
                            ttiom::ops::q8_code_matmul_kernel_detail::widen_binary16_bits(raw[32 * j + lane]);
                        // Every finite nonzero half is normal in FP32 even after dividing by four.
                        dst[(lane / 16) * 256 + lane % 16] = (bits & 0x7fffffffU) ? bits - (2U << 23) : bits;
                    }
                }
                cb_push_back(CB_DOWN_SCALE, DOWN_BLK_K);
                cb_push_back(CB_W_DOWN, DOWN_BLK_K);
                tile_off += DOWN_BLK_K;
            }
        }
#else
        if constexpr (DOWN_BLK_K == DOWN_KT_PER_WORKER) {
            // Stream 1 N-tile (16 contiguous K-tiles = 17.4 KB bfp8 / 32 KB bf16) per barrier so TRISC starts
            // immediately and overlaps GrDown Phase 1 matmul with DRAM reads without 4-N-tile stall bubbles.
            for (uint32_t n = 0; n < DOWN_NT; ++n) {
                cb_reserve_back(CB_W_DOWN, DOWN_KT_PER_WORKER);
                const uint32_t tile_off = n * DOWN_KT_PER_BANK + down_bank_k_start;
                const uint64_t dram_noc =
                    get_noc_addr_from_bank_id<true>(bank_id, w_down_addr + tile_off * W_DOWN_TILE_BYTES);
                noc_async_read(dram_noc, get_write_ptr(CB_W_DOWN), DOWN_CHUNK_BYTES);
                noc_async_read_barrier();
                cb_push_back(CB_W_DOWN, DOWN_KT_PER_WORKER);
            }
        } else {
            for (uint32_t n = 0; n < DOWN_NT; ++n) {
                uint32_t tile_off = n * DOWN_KT_PER_BANK + down_bank_k_start;
                for (uint32_t c = 0; c < DOWN_CHUNKS_PER_N; ++c) {
                    cb_reserve_back(CB_W_DOWN, DOWN_BLK_K);
                    const uint64_t dram_noc =
                        get_noc_addr_from_bank_id<true>(bank_id, w_down_addr + tile_off * W_DOWN_TILE_BYTES);
                    noc_async_read(dram_noc, get_write_ptr(CB_W_DOWN), DOWN_CHUNK_BYTES);
                    noc_async_read_barrier();
                    cb_push_back(CB_W_DOWN, DOWN_BLK_K);
                    tile_off += DOWN_BLK_K;
                }
            }
        }
#endif
    }

    // Phase 2: stream w_up (BankLocalNMajor DRAM).
    {
        DeviceZoneScopedN("grr_r_w_up");
        uint32_t up_tile_off = up_n_start * UP_KT;
        const uint32_t total_up_tiles = (up_n_end - up_n_start) * UP_KT;
#ifdef GR_UP_Q8
        read_scales(bank_id, get_arg_val<uint32_t>(7), up_tile_off, total_up_tiles);
        for (uint32_t n = up_n_start; n < up_n_end; n += UP_BLK_N) {
            cb_reserve_back(CB_W_UP, UP_CHUNK_TILES);
            const uint64_t dram_noc =
                get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + up_tile_off * W_UP_TILE_BYTES);
            noc_async_read(dram_noc, get_write_ptr(CB_W_UP), UP_CHUNK_BYTES);
            noc_async_read_barrier();
            expand_scales((n - up_n_start) * UP_KT, UP_CHUNK_TILES);
            cb_push_back(CB_W_UP, UP_CHUNK_TILES);
            up_tile_off += UP_CHUNK_TILES;
        }
#else
        if constexpr (CB_W_UP_TILES >= 128U) {
            // All 128 tiles of w_up fit in CB_W_UP and are contiguous in DRAM: issue first 32 tiles (grp 0) so TRISC
            // can start immediately once act arrives, then stream the remaining 96 tiles in one contiguous burst.
            cb_reserve_back(CB_W_UP, UP_CHUNK_TILES);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + up_tile_off * W_UP_TILE_BYTES),
                get_write_ptr(CB_W_UP),
                UP_CHUNK_BYTES);
            noc_async_read_barrier();
            cb_push_back(CB_W_UP, UP_CHUNK_TILES);
            up_tile_off += UP_CHUNK_TILES;

            const uint32_t rem_tiles = total_up_tiles - UP_CHUNK_TILES;
            if (rem_tiles > 0) {
                cb_reserve_back(CB_W_UP, rem_tiles);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + up_tile_off * W_UP_TILE_BYTES),
                    get_write_ptr(CB_W_UP),
                    rem_tiles * W_UP_TILE_BYTES);
                noc_async_read_barrier();
                cb_push_back(CB_W_UP, rem_tiles);
            }
        } else {
            for (uint32_t n = up_n_start; n < up_n_end; n += UP_BLK_N) {
                cb_reserve_back(CB_W_UP, UP_CHUNK_TILES);
                const uint64_t dram_noc =
                    get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + up_tile_off * W_UP_TILE_BYTES);
                noc_async_read(dram_noc, get_write_ptr(CB_W_UP), UP_CHUNK_BYTES);
                noc_async_read_barrier();
                cb_push_back(CB_W_UP, UP_CHUNK_TILES);
                up_tile_off += UP_CHUNK_TILES;
            }
        }
#endif
    }
}
