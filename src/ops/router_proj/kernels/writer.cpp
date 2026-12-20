// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC_1) dataflow kernel for router_proj:
//   1. Reads M_live from live_rows_table (or fallback_m_live runtime arg), clamped to [1, 32].
//   2. Loads this worker's KT_PER_WORKER BF16 x tiles (zero-copy Direct16c L1, NOC_1 remote L1 shard, or DRAM
//      interleaved with 64 B-aligned live-face fast path for 1 <= M_live <= 4).
//   3. Scatters NS subblocks of SBW FP32 partial tiles to dynamic reducers 0..NT-1 (compact live-face for M_live <= 4).
//   4. On reducers 0..7: exchanges col-0 local_max / global_max and local_sum / inv_sum via coordinator reducer 0,
//      then writes FP32 probs_out (and optional FP32 logits_out) to DRAM.
//   5. On reducer 8: writes FP32 shared_gate_out tile 0 to DRAM.
//
// Adapted from:
// - src.ref/tensix-kernels @ bee5b52e26cae4ab53eaf687013517088f8be0f5 (moe/kernels/moe_router_fused_writer.cpp,
//   Apache-2.0, Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.)
// - src.ref/tenstorrent/qwen4-35b-p150x1-4 @ cf231d1652151cb8c67df40687ffa24e0b219320 (port/kernels_rt9/rt9_dm.cpp,
//   Apache-2.0, SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.)
// Changes: replaces BF16/Q30 top-k with pure FP32 distributed softmax scalar exchanges, adds Direct16c L1 / DRAM x
// modes, dynamic live_rows_table (M_live in [1, 32]), optional FP32 logits_out, and trace-safe semaphore resets.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(1);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(2);
    constexpr uint32_t CB_MAX_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_GMAX = get_compile_time_arg_val(4);
    constexpr uint32_t CB_SUM_RECV = get_compile_time_arg_val(5);
    constexpr uint32_t CB_INV_SUM = get_compile_time_arg_val(6);
    constexpr uint32_t CB_LOCAL_MAX = get_compile_time_arg_val(7);
    constexpr uint32_t CB_LOCAL_SUM = get_compile_time_arg_val(8);
    constexpr uint32_t CB_BCAST = get_compile_time_arg_val(9);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(10);
    constexpr uint32_t CB_LOGITS_OUT = get_compile_time_arg_val(11);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(12);
    constexpr uint32_t NT = get_compile_time_arg_val(13);
    constexpr uint32_t SBW = get_compile_time_arg_val(14);
    constexpr uint32_t NS = get_compile_time_arg_val(15);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(16);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(17);
    constexpr uint32_t X_MODE = get_compile_time_arg_val(18);  // 0=DRAM, 1=L1 zero-copy, 2=L1 remote NOC_1
    constexpr uint32_t X_TILES_PER_SHARD = get_compile_time_arg_val(19);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(20);
    constexpr uint32_t LIVE_ROWS_IS_DRAM = get_compile_time_arg_val(21);
    constexpr uint32_t HAS_LOGITS_OUT = get_compile_time_arg_val(22);
    constexpr uint32_t SEM_RECV = get_compile_time_arg_val(23);
    constexpr uint32_t SEM_MAX_GATHER = get_compile_time_arg_val(24);
    constexpr uint32_t SEM_GMAX = get_compile_time_arg_val(25);
    constexpr uint32_t SEM_SUM_GATHER = get_compile_time_arg_val(26);
    constexpr uint32_t SEM_INV_SUM = get_compile_time_arg_val(27);

    constexpr auto x_args = TensorAccessorArgs<28>();
    constexpr auto probs_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sg_args = TensorAccessorArgs<probs_args.next_compile_time_args_offset()>();
    constexpr auto logits_args = TensorAccessorArgs<sg_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();

    constexpr uint32_t BF16_TILE_BYTES = 2048;
    constexpr uint32_t BF16_FACE_BYTES = 512;
    constexpr uint32_t BF16_ROW_BYTES = 32;
    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t FP32_FACE_BYTES = 1024;
    constexpr uint32_t FP32_ROW_BYTES = 64;
    constexpr uint32_t EXPERT_TILES = 8;

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t probs_addr = get_arg_val<uint32_t>(1);
    const uint32_t sg_addr = get_arg_val<uint32_t>(2);
    const uint32_t logits_addr = get_arg_val<uint32_t>(3);
    const uint32_t live_addr = get_arg_val<uint32_t>(4);
    const uint32_t cid = get_arg_val<uint32_t>(5);
    const uint32_t k_start = get_arg_val<uint32_t>(6);
    const uint32_t reduce_n = get_arg_val<uint32_t>(7);
    const uint32_t fallback_m_live = get_arg_val<uint32_t>(8);

    const uint32_t sem_recv_addr = get_semaphore(SEM_RECV);
    const uint32_t sem_max_gather_addr = get_semaphore(SEM_MAX_GATHER);
    const uint32_t sem_gmax_addr = get_semaphore(SEM_GMAX);
    const uint32_t sem_sum_gather_addr = get_semaphore(SEM_SUM_GATHER);
    const uint32_t sem_inv_sum_addr = get_semaphore(SEM_INV_SUM);

    volatile tt_l1_ptr uint32_t* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_addr);
    volatile tt_l1_ptr uint32_t* sem_max_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_max_gather_addr);
    volatile tt_l1_ptr uint32_t* sem_gmax = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gmax_addr);
    volatile tt_l1_ptr uint32_t* sem_sum_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sum_gather_addr);
    volatile tt_l1_ptr uint32_t* sem_inv_sum = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_inv_sum_addr);

    // Reserve this core's remote-targeted receive CBs before capturing their invariant base L1 addresses.
    if (reduce_n < NT) {
        cb_reserve_back(CB_RECV, TOTAL_CORES);
    }
    if (reduce_n == 0U) {
        cb_reserve_back(CB_MAX_RECV, EXPERT_TILES - 1U);
        cb_reserve_back(CB_SUM_RECV, EXPERT_TILES - 1U);
    } else if (reduce_n < EXPERT_TILES) {
        cb_reserve_back(CB_GMAX, 1U);
        cb_reserve_back(CB_INV_SUM, 1U);
    }
    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t max_recv_base = get_write_ptr(CB_MAX_RECV);
    const uint32_t gmax_base = get_write_ptr(CB_GMAX);
    const uint32_t sum_recv_base = get_write_ptr(CB_SUM_RECV);
    const uint32_t inv_sum_base = get_write_ptr(CB_INV_SUM);

    // 1. Determine active row count M_live in [1, 32].
    uint32_t m_live = fallback_m_live;
    if constexpr (HAS_LIVE_ROWS == 1) {
        cb_reserve_back(CB_LIVE, 1);
        const auto live_acc = TensorAccessor(live_args, live_addr, 4);
        const uint32_t scratch_ptr = get_write_ptr(CB_LIVE);
        constexpr uint32_t READ_BYTES = LIVE_ROWS_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, READ_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
        if (reduce_n < NT) {
            cb_push_back(CB_LIVE, 1);
        }
    }
    if (m_live < 1U) {
        m_live = 1U;
    } else if (m_live > 32U) {
        m_live = 32U;
    }
    const bool live_fast = (m_live <= 4U);

    // 2. Load this worker's KT_PER_WORKER BF16 x tiles into CB_X.
    {
        DeviceZoneScopedN("router_proj_x_rd");
        cb_reserve_back(CB_X, KT_PER_WORKER);
        if constexpr (X_MODE == 0) {
            const uint32_t cb0_base = get_write_ptr(CB_X);
            const auto x_acc = TensorAccessor(x_args, x_addr, BF16_TILE_BYTES);
            if (live_fast) {
                const uint32_t dram_live_bytes = ((m_live * BF16_ROW_BYTES) + 63U) & ~63U;
                for (uint32_t j = 0; j < KT_PER_WORKER; ++j) {
                    const uint64_t tile_noc = x_acc.get_noc_addr(k_start + j);
                    const uint32_t dst = cb0_base + j * BF16_TILE_BYTES;
                    noc_async_read(tile_noc, dst, dram_live_bytes);
                    noc_async_read(tile_noc + BF16_FACE_BYTES, dst + BF16_FACE_BYTES, dram_live_bytes);
                }
            } else {
                for (uint32_t j = 0; j < KT_PER_WORKER; ++j) {
                    noc_async_read_page(k_start + j, x_acc, cb0_base + j * BF16_TILE_BYTES);
                }
            }
            noc_async_read_barrier();
        } else if constexpr (X_MODE == 2) {
            const uint32_t cb0_base = get_write_ptr(CB_X);
            const uint32_t num_shards = get_arg_val<uint32_t>(9);
            const uint32_t first_tile_in_shard = get_arg_val<uint32_t>(10);
            const uint32_t tiles_per_read = (X_TILES_PER_SHARD < KT_PER_WORKER) ? X_TILES_PER_SHARD : KT_PER_WORKER;
            if (live_fast) {
                const uint32_t live_bytes = m_live * BF16_ROW_BYTES;
                uint32_t dst_tile = 0;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    const uint32_t sxy = get_arg_val<uint32_t>(11 + s);
                    const uint32_t sx = sxy >> 16;
                    const uint32_t sy = sxy & 0xFFFFU;
                    const uint32_t base_off = (s == 0U ? first_tile_in_shard : 0U) * BF16_TILE_BYTES;
                    for (uint32_t t = 0; t < tiles_per_read; ++t) {
                        const uint32_t src_addr = x_addr + base_off + t * BF16_TILE_BYTES;
                        const uint32_t dst_addr = cb0_base + dst_tile * BF16_TILE_BYTES;
                        noc_async_read(get_noc_addr(sx, sy, src_addr), dst_addr, live_bytes);
                        noc_async_read(
                            get_noc_addr(sx, sy, src_addr + BF16_FACE_BYTES), dst_addr + BF16_FACE_BYTES, live_bytes);
                        ++dst_tile;
                    }
                }
            } else {
                const uint32_t chunk_bytes = tiles_per_read * BF16_TILE_BYTES;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    const uint32_t sxy = get_arg_val<uint32_t>(11 + s);
                    const uint32_t sx = sxy >> 16;
                    const uint32_t sy = sxy & 0xFFFFU;
                    const uint32_t src_addr = x_addr + (s == 0U ? first_tile_in_shard : 0U) * BF16_TILE_BYTES;
                    const uint32_t dst_addr = cb0_base + s * chunk_bytes;
                    noc_async_read(get_noc_addr(sx, sy, src_addr), dst_addr, chunk_bytes);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(CB_X, KT_PER_WORKER);
    }

    // 3. Scatter NS subblocks of SBW FP32 partials to reducers 0..NT-1.
    {
        DeviceZoneScopedN("router_proj_part_tx");
        const uint32_t slot_off = cid * FP32_TILE_BYTES;
        const uint32_t live_fp32_bytes = m_live * FP32_ROW_BYTES;
        for (uint32_t sb = 0; sb < NS; ++sb) {
            cb_wait_front(CB_PART, SBW);
            const uint32_t part_base = get_read_ptr(CB_PART);
            for (uint32_t s = 0; s < SBW; ++s) {
                const uint32_t n = sb * SBW + s;
                const uint32_t rxy = get_common_arg_val<uint32_t>(n);
                const uint32_t rx = rxy >> 16;
                const uint32_t ry = rxy & 0xFFFFU;
                const uint32_t src = part_base + s * FP32_TILE_BYTES;
                const uint32_t dst_l1 = recv_base + slot_off;
                if (live_fast) {
                    noc_async_write(src, get_noc_addr(rx, ry, dst_l1), live_fp32_bytes);
                    noc_async_write(
                        src + FP32_FACE_BYTES, get_noc_addr(rx, ry, dst_l1 + FP32_FACE_BYTES), live_fp32_bytes);
                } else {
                    noc_async_write(src, get_noc_addr(rx, ry, dst_l1), FP32_TILE_BYTES);
                }
            }
            noc_async_write_barrier();
            for (uint32_t s = 0; s < SBW; ++s) {
                const uint32_t n = sb * SBW + s;
                const uint32_t rxy = get_common_arg_val<uint32_t>(n);
                noc_semaphore_inc(get_noc_addr(rxy >> 16, rxy & 0xFFFFU, sem_recv_addr), 1);
            }
            cb_pop_front(CB_PART, SBW);
        }
    }

    auto send_col0 = [&](uint32_t src_l1, uint32_t dst_x, uint32_t dst_y, uint32_t dst_l1) {
        if (m_live <= 16U) {
            noc_async_write(src_l1, get_noc_addr(dst_x, dst_y, dst_l1), m_live * FP32_ROW_BYTES);
        } else {
            noc_async_write(src_l1, get_noc_addr(dst_x, dst_y, dst_l1), FP32_FACE_BYTES);
            noc_async_write(
                src_l1 + 2U * FP32_FACE_BYTES,
                get_noc_addr(dst_x, dst_y, dst_l1 + 2U * FP32_FACE_BYTES),
                (m_live - 16U) * FP32_ROW_BYTES);
        }
    };

    // 4. Reducers 0..8: wait for all TOTAL_CORES partials, run distributed FP32 softmax (0..7), write DRAM outputs.
    if (reduce_n < NT) {
        {
            DeviceZoneScopedN("router_proj_recv_wait");
            noc_semaphore_wait(sem_recv, TOTAL_CORES);
            noc_semaphore_set(sem_recv, 0);
            cb_push_back(CB_RECV, TOTAL_CORES);
        }

        if (reduce_n == EXPERT_TILES) {
            DeviceZoneScopedN("router_proj_sg_wr");
            const auto sg_acc = TensorAccessor(sg_args, sg_addr, FP32_TILE_BYTES);
            cb_wait_front(CB_OUT, 1);
            noc_async_write_page(0, sg_acc, get_read_ptr(CB_OUT));
            noc_async_write_barrier();
            cb_pop_front(CB_OUT, 1);
        } else {
            const uint32_t c0xy = get_common_arg_val<uint32_t>(0);
            const uint32_t c0x = c0xy >> 16;
            const uint32_t c0y = c0xy & 0xFFFFU;

            // 4a. Exchange local_max -> global_max across reducers 0..7.
            {
                DeviceZoneScopedN("router_proj_max_comm");
                if (reduce_n == 0U) {
                    noc_semaphore_wait(sem_max_gather, EXPERT_TILES - 1U);
                    noc_semaphore_set(sem_max_gather, 0);
                    cb_push_back(CB_MAX_RECV, EXPERT_TILES - 1U);

                    cb_wait_front(CB_BCAST, 1);
                    const uint32_t src = get_read_ptr(CB_BCAST);
                    for (uint32_t r = 1U; r < EXPERT_TILES; ++r) {
                        const uint32_t rxy = get_common_arg_val<uint32_t>(r);
                        send_col0(src, rxy >> 16, rxy & 0xFFFFU, gmax_base);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_BCAST, 1);
                    for (uint32_t r = 1U; r < EXPERT_TILES; ++r) {
                        const uint32_t rxy = get_common_arg_val<uint32_t>(r);
                        noc_semaphore_inc(get_noc_addr(rxy >> 16, rxy & 0xFFFFU, sem_gmax_addr), 1);
                    }
                } else {
                    cb_wait_front(CB_LOCAL_MAX, 1);
                    send_col0(get_read_ptr(CB_LOCAL_MAX), c0x, c0y, max_recv_base + (reduce_n - 1U) * FP32_TILE_BYTES);
                    noc_async_write_barrier();
                    cb_pop_front(CB_LOCAL_MAX, 1);
                    noc_semaphore_inc(get_noc_addr(c0x, c0y, sem_max_gather_addr), 1);

                    noc_semaphore_wait(sem_gmax, 1);
                    noc_semaphore_set(sem_gmax, 0);
                    cb_push_back(CB_GMAX, 1);
                }
            }

            // 4b. Exchange local_sum -> inv_sum across reducers 0..7.
            {
                DeviceZoneScopedN("router_proj_sum_comm");
                if (reduce_n == 0U) {
                    noc_semaphore_wait(sem_sum_gather, EXPERT_TILES - 1U);
                    noc_semaphore_set(sem_sum_gather, 0);
                    cb_push_back(CB_SUM_RECV, EXPERT_TILES - 1U);

                    cb_wait_front(CB_BCAST, 1);
                    const uint32_t src = get_read_ptr(CB_BCAST);
                    for (uint32_t r = 1U; r < EXPERT_TILES; ++r) {
                        const uint32_t rxy = get_common_arg_val<uint32_t>(r);
                        send_col0(src, rxy >> 16, rxy & 0xFFFFU, inv_sum_base);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_BCAST, 1);
                    for (uint32_t r = 1U; r < EXPERT_TILES; ++r) {
                        const uint32_t rxy = get_common_arg_val<uint32_t>(r);
                        noc_semaphore_inc(get_noc_addr(rxy >> 16, rxy & 0xFFFFU, sem_inv_sum_addr), 1);
                    }
                } else {
                    cb_wait_front(CB_LOCAL_SUM, 1);
                    send_col0(get_read_ptr(CB_LOCAL_SUM), c0x, c0y, sum_recv_base + (reduce_n - 1U) * FP32_TILE_BYTES);
                    noc_async_write_barrier();
                    cb_pop_front(CB_LOCAL_SUM, 1);
                    noc_semaphore_inc(get_noc_addr(c0x, c0y, sem_sum_gather_addr), 1);

                    noc_semaphore_wait(sem_inv_sum, 1);
                    noc_semaphore_set(sem_inv_sum, 0);
                    cb_push_back(CB_INV_SUM, 1);
                }
            }

            // 4c. Write FP32 probs_out (and optional FP32 logits_out) to DRAM.
            {
                DeviceZoneScopedN("router_proj_out_wr");
                const auto probs_acc = TensorAccessor(probs_args, probs_addr, FP32_TILE_BYTES);
                cb_wait_front(CB_OUT, 1);
                noc_async_write_page(reduce_n, probs_acc, get_read_ptr(CB_OUT));
                if constexpr (HAS_LOGITS_OUT == 1) {
                    const auto logits_acc = TensorAccessor(logits_args, logits_addr, FP32_TILE_BYTES);
                    cb_wait_front(CB_LOGITS_OUT, 1);
                    noc_async_write_page(reduce_n, logits_acc, get_read_ptr(CB_LOGITS_OUT));
                }
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, 1);
                if constexpr (HAS_LOGITS_OUT == 1) {
                    cb_pop_front(CB_LOGITS_OUT, 1);
                }
            }
        }
    }

    noc_async_atomic_barrier();
}
