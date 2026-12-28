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
    constexpr uint32_t USE_RECT = get_compile_time_arg_val(28);
    constexpr uint32_t RECT_X0 = get_compile_time_arg_val(29);
    constexpr uint32_t RECT_Y0 = get_compile_time_arg_val(30);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(31);
    constexpr uint32_t X_SHARD_COMMON_BASE = get_compile_time_arg_val(32);

    constexpr auto x_args = TensorAccessorArgs<33>();
    constexpr auto probs_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sg_args = TensorAccessorArgs<probs_args.next_compile_time_args_offset()>();
    constexpr auto logits_args = TensorAccessorArgs<sg_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
#ifdef ROUTER_PROJ_FUSE_TOPK
    constexpr uint32_t topk_cta_base = live_args.next_compile_time_args_offset();
    constexpr uint32_t CB_TOPK_PROBS = get_compile_time_arg_val(topk_cta_base + 0);
    constexpr uint32_t CB_TOPK_SCRATCH = get_compile_time_arg_val(topk_cta_base + 1);
    constexpr uint32_t SEM_TOPK_GATHER = get_compile_time_arg_val(topk_cta_base + 2);
    constexpr uint32_t M_LIVE_CAP = get_compile_time_arg_val(topk_cta_base + 3);
    constexpr uint32_t HAS_B_TABLES = get_compile_time_arg_val(topk_cta_base + 4);
    constexpr uint32_t GROUPS = get_compile_time_arg_val(topk_cta_base + 5);
    constexpr uint32_t TOPK_ALIGN = get_compile_time_arg_val(topk_cta_base + 6);
    constexpr uint32_t SIGNAL_SHARED_GATE = get_compile_time_arg_val(topk_cta_base + 7);
    constexpr uint32_t SEM_SHARED_GATE = get_compile_time_arg_val(topk_cta_base + 8);
    constexpr uint32_t SHARED_CORES_COUNT = get_compile_time_arg_val(topk_cta_base + 9);
    constexpr uint32_t SIGNAL_GATE_UP = get_compile_time_arg_val(topk_cta_base + 10);
    constexpr uint32_t SEM_GATE_UP = get_compile_time_arg_val(topk_cta_base + 11);
    constexpr uint32_t GATE_UP_USE_MCAST = get_compile_time_arg_val(topk_cta_base + 12);
    constexpr uint32_t GATE_UP_MCAST_START_XY = get_compile_time_arg_val(topk_cta_base + 13);
    constexpr uint32_t GATE_UP_MCAST_END_XY = get_compile_time_arg_val(topk_cta_base + 14);
    constexpr uint32_t GATE_UP_CORES_COUNT = get_compile_time_arg_val(topk_cta_base + 15);
    constexpr uint32_t GATE_UP_CORES_COMMON_BASE = get_compile_time_arg_val(topk_cta_base + 16);

    constexpr auto smap_args = TensorAccessorArgs<topk_cta_base + 17>();
    constexpr auto elig_args = TensorAccessorArgs<smap_args.next_compile_time_args_offset()>();
    constexpr auto picks_args = TensorAccessorArgs<elig_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset()>();
    constexpr auto gw_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
#endif

    constexpr uint32_t BF16_TILE_BYTES = 2048;
    constexpr uint32_t BF16_FACE_BYTES = 512;
    constexpr uint32_t BF16_ROW_BYTES = 32;
    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t FP32_FACE_BYTES = 1024;
    constexpr uint32_t FP32_ROW_BYTES = 64;
    constexpr uint32_t EXPERT_TILES = 8;

    constexpr uint32_t REDUCER_COMMON_BASE = 6U;
    constexpr uint32_t TOPK_COMMON_BASE = REDUCER_COMMON_BASE + NT;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t probs_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sg_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t fallback_m_live = get_common_arg_val<uint32_t>(5);
    const uint32_t cid = (USE_RECT != 0U) ? ((static_cast<uint32_t>(get_absolute_logical_y()) - RECT_Y0) * RECT_W +
                                             (static_cast<uint32_t>(get_absolute_logical_x()) - RECT_X0))
                                          : get_arg_val<uint32_t>(0);
    const uint32_t k_start = cid * KT_PER_WORKER;
    const uint32_t reduce_n = cid;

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
#ifdef ROUTER_PROJ_FUSE_TOPK
    const uint32_t sem_topk_gather_addr = get_semaphore(SEM_TOPK_GATHER);
    volatile tt_l1_ptr uint32_t* sem_topk_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_topk_gather_addr);
    if (reduce_n == 0U) {
        cb_reserve_back(CB_TOPK_PROBS, 1U);
        cb_reserve_back(CB_TOPK_SCRATCH, 1U);
    }
    const uint32_t topk_probs_base = get_write_ptr(CB_TOPK_PROBS);
    const uint32_t topk_scratch_base = (get_write_ptr(CB_TOPK_SCRATCH) + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    const uint32_t elig_l1 = topk_scratch_base;
    const uint32_t smap_l1 = elig_l1 + TOPK_ALIGN;
    const uint32_t picks_l1 = smap_l1 + 512U;
    constexpr uint32_t topk_picks_bytes = (M_LIVE_CAP * 64U + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    constexpr uint32_t topk_idx_bytes = (256U + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    constexpr uint32_t topk_u_bytes = (256U + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    constexpr uint32_t topk_map_bytes = (256U + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    constexpr uint32_t topk_pick_g_bytes = (128U + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    constexpr uint32_t topk_wrows_bytes = (M_LIVE_CAP * 8U * 64U + TOPK_ALIGN - 1U) & ~(TOPK_ALIGN - 1U);
    const uint32_t idx_l1 = picks_l1 + topk_picks_bytes;
    const uint32_t u_l1 = idx_l1 + topk_idx_bytes;
    const uint32_t map_l1 = u_l1 + topk_u_bytes;
    const uint32_t pick_g_l1 = map_l1 + topk_map_bytes;
    const uint32_t wrows_l1 = pick_g_l1 + topk_pick_g_bytes;
    const uint32_t ztile_l1 = wrows_l1 + topk_wrows_bytes;
    const uint32_t gu_wgt_l1 = ztile_l1 + FP32_TILE_BYTES;
#endif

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
    const uint32_t raw_m_live = m_live;
    if (m_live < 1U) {
        m_live = 1U;
    } else if (m_live > 32U) {
        m_live = 32U;
    }
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
    const bool live_fast = (m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
    const bool half_live = (m_live <= 16U);
#else
    const bool half_live = live_fast;
#endif

    // 2. Load this worker's KT_PER_WORKER BF16 x tiles into CB_X.
    {
        DeviceZoneScopedN("router_proj_x_rd");
        cb_reserve_back(CB_X, KT_PER_WORKER);
        if constexpr (X_MODE == 0) {
            const uint32_t cb0_base = get_write_ptr(CB_X);
            const auto x_acc = TensorAccessor(x_args, x_addr, BF16_TILE_BYTES);
            if (half_live) {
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
            constexpr uint32_t safe_tps = (X_TILES_PER_SHARD > 0U) ? X_TILES_PER_SHARD : 1U;
            const uint32_t first_shard = k_start / safe_tps;
            const uint32_t first_tile_in_shard = k_start % safe_tps;
            constexpr uint32_t num_shards = (safe_tps < KT_PER_WORKER) ? (KT_PER_WORKER / safe_tps) : 1U;
            constexpr uint32_t tiles_per_read = (safe_tps < KT_PER_WORKER) ? safe_tps : KT_PER_WORKER;
            if (half_live) {
                const uint32_t live_bytes = m_live * BF16_ROW_BYTES;
                uint32_t dst_tile = 0;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    const uint32_t sxy = get_common_arg_val<uint32_t>(X_SHARD_COMMON_BASE + first_shard + s);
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
                    const uint32_t sxy = get_common_arg_val<uint32_t>(X_SHARD_COMMON_BASE + first_shard + s);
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

#ifdef ROUTER_PROJ_FUSE_TOPK
    // Prefetch eligibility[layer] and slot_map[layer], and pre-zero ztile_l1 on reducer 0,
    // hidden behind the split-K matmul and softmax.
    if (reduce_n == 0U) {
        const uint32_t smap_addr = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 0U);
        const uint32_t elig_addr = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 1U);
        const uint32_t layer = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 5U);
        const auto smap_acc = TensorAccessor(smap_args, smap_addr);
        const auto elig_acc = TensorAccessor(elig_args, elig_addr);
        const uint32_t elig_byte = layer * 4U;
        const uint32_t elig_slice = elig_byte & ~(TOPK_ALIGN - 1U);
        noc_async_read(elig_acc.get_noc_addr(0, elig_slice), elig_l1, TOPK_ALIGN);
        noc_async_read(smap_acc.get_noc_addr(layer), smap_l1, 512U);
        if constexpr (HAS_B_TABLES != 0U) {
            const uint32_t clear_unused_rows = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 7U);
            const uint32_t zero_words = ((clear_unused_rows != 0U) ? 4096U : (M_LIVE_CAP * 64U)) >> 2U;
            auto* ztile_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ztile_l1);
            for (uint32_t c = 0U; c < zero_words; ++c) {
                ztile_ptr[c] = 0U;
            }
        }
    }
#endif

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
                const uint32_t rxy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + n);
                const uint32_t rx = rxy >> 16;
                const uint32_t ry = rxy & 0xFFFFU;
                const uint32_t src = part_base + s * FP32_TILE_BYTES;
                const uint32_t dst_l1 = recv_base + slot_off;
                if (half_live) {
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
                const uint32_t rxy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + n);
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
            const uint32_t out_ptr = get_read_ptr(CB_OUT);
#ifdef ROUTER_PROJ_FUSE_TOPK
            if constexpr (SIGNAL_SHARED_GATE != 0U) {
                if (half_live && raw_m_live != 0U) {
                    const uint64_t sg_noc = sg_acc.get_noc_addr(0);
                    const uint32_t sg_live_bytes = live_fast ? 256U : (m_live * FP32_ROW_BYTES);
                    noc_async_write(out_ptr, sg_noc, sg_live_bytes);
                    noc_async_write_barrier();
                    const uint32_t sem_sg_addr = get_semaphore(SEM_SHARED_GATE);
                    for (uint32_t s = 0U; s < SHARED_CORES_COUNT; ++s) {
                        const uint32_t sxy = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 8U + s);
                        noc_semaphore_inc(get_noc_addr(sxy >> 16, sxy & 0xFFFFU, sem_sg_addr), 1U);
                    }
                    noc_async_write(out_ptr + sg_live_bytes, sg_noc + sg_live_bytes, FP32_TILE_BYTES - sg_live_bytes);
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT, 1);
                } else {
                    noc_async_write_page(0, sg_acc, out_ptr);
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT, 1);
                    const uint32_t sem_sg_addr = get_semaphore(SEM_SHARED_GATE);
                    for (uint32_t s = 0U; s < SHARED_CORES_COUNT; ++s) {
                        const uint32_t sxy = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 8U + s);
                        noc_semaphore_inc(get_noc_addr(sxy >> 16, sxy & 0xFFFFU, sem_sg_addr), 1U);
                    }
                }
            } else {
                noc_async_write_page(0, sg_acc, out_ptr);
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, 1);
            }
#else
            noc_async_write_page(0, sg_acc, out_ptr);
            noc_async_write_barrier();
            cb_pop_front(CB_OUT, 1);
#endif
        } else {
            const uint32_t c0xy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + 0U);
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
                        const uint32_t rxy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + r);
                        send_col0(src, rxy >> 16, rxy & 0xFFFFU, gmax_base);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_BCAST, 1);
                    for (uint32_t r = 1U; r < EXPERT_TILES; ++r) {
                        const uint32_t rxy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + r);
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
                        const uint32_t rxy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + r);
                        send_col0(src, rxy >> 16, rxy & 0xFFFFU, inv_sum_base);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_BCAST, 1);
                    for (uint32_t r = 1U; r < EXPERT_TILES; ++r) {
                        const uint32_t rxy = get_common_arg_val<uint32_t>(REDUCER_COMMON_BASE + r);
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

            // 4c. Write FP32 probs_out (and optional FP32 logits_out) to DRAM, or run fused L1 top-8 routing.
#ifdef ROUTER_PROJ_FUSE_TOPK
            {
                const uint32_t rows_to_push = (m_live < M_LIVE_CAP) ? m_live : M_LIVE_CAP;
                if (reduce_n != 0U) {
                    DeviceZoneScopedN("router_proj_topk_tx");
                    cb_wait_front(CB_OUT, 1);
                    const uint32_t out_ptr = get_read_ptr(CB_OUT);
                    for (uint32_t r = 0U; r < rows_to_push; ++r) {
                        const uint32_t dst_l1 = topk_probs_base + r * 1024U + reduce_n * 128U;
                        noc_async_write(out_ptr + r * 64U, get_noc_addr(c0x, c0y, dst_l1), 64U);
                        noc_async_write(out_ptr + FP32_FACE_BYTES + r * 64U, get_noc_addr(c0x, c0y, dst_l1 + 64U), 64U);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT, 1);
                    noc_semaphore_inc(get_noc_addr(c0x, c0y, sem_topk_gather_addr), 1U);
                } else {
                    DeviceZoneScopedN("router_proj_topk_epilogue");
                    cb_wait_front(CB_OUT, 1);
                    invalidate_l1_cache();
                    const uint32_t out_ptr = get_read_ptr(CB_OUT);
                    for (uint32_t r = 0U; r < rows_to_push; ++r) {
                        const auto* src0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ptr + r * 64U);
                        const auto* src1 =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ptr + FP32_FACE_BYTES + r * 64U);
                        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(topk_probs_base + r * 1024U);
                        for (uint32_t w = 0U; w < 16U; ++w) {
                            dst[w] = src0[w];
                            dst[16U + w] = src1[w];
                        }
                    }
                    cb_pop_front(CB_OUT, 1);

                    // Always wait and reset sem_topk_gather before gating DRAM writes (trace-replay safe).
                    noc_semaphore_wait(sem_topk_gather, EXPERT_TILES - 1U);
                    noc_semaphore_set(sem_topk_gather, 0U);
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    const uint32_t layer = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 5U);
                    const uint32_t elig_byte = layer * 4U;
                    const uint32_t elig_slice = elig_byte & ~(TOPK_ALIGN - 1U);
                    const uint32_t elig_val =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(elig_l1)[(elig_byte - elig_slice) >> 2U];
                    bool gu_signaled = false;
                    uint32_t gu_idx_r_addr = 0U;
                    uint32_t gu_idx_w_addr = 0U;
                    uint32_t gu_wgt_raw_addr = 0U;
                    if constexpr (SIGNAL_GATE_UP != 0U && GATE_UP_USE_MCAST != 0U) {
                        volatile tt_l1_ptr uint32_t* sem_addrs =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9U));
                        noc_semaphore_wait(sem_addrs, 1U);
                        noc_semaphore_set(sem_addrs, 0U);
                        invalidate_l1_cache();
                        gu_idx_r_addr = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6U));
                        gu_idx_w_addr = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7U));
                        gu_wgt_raw_addr = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8U));
                    }

                    if (elig_val != 0U && raw_m_live >= 1U && raw_m_live <= M_LIVE_CAP) {
                        const uint32_t picks_addr = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 2U);
                        const auto picks_acc = TensorAccessor(picks_args, picks_addr);
                        uint16_t top_slot[8];
                        uint32_t w_bits[8];
                        for (uint32_t r = 0U; r < raw_m_live; ++r) {
                            route_top8_row(topk_probs_base + r * 1024U, smap_l1, picks_l1 + r * 64U, top_slot, w_bits);
                        }
                        asm volatile("fence" ::: "memory");
                        for (uint32_t r = 0U; r < raw_m_live; ++r) {
                            noc_async_write(picks_l1 + r * 64U, picks_acc.get_noc_addr(layer * M_LIVE_CAP + r), 64U);
                        }

                        if constexpr (HAS_B_TABLES == 0U) {
                            noc_async_write_barrier();
                        } else {
                            const uint32_t idx_addr = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 3U);
                            const uint32_t gw_addr = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 4U);
                            const uint32_t pad_with_last = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 6U);
                            const uint32_t clear_unused_rows = get_common_arg_val<uint32_t>(TOPK_COMMON_BASE + 7U);

                            // Build strictly ascending distinct-slot union U across all raw_m_live rows (clamped to G).
                            uint32_t seen[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
                            bool all_lt_256 = true;
                            for (uint32_t r = 0U; r < raw_m_live; ++r) {
                                const auto* row_slots =
                                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(picks_l1 + r * 64U + 16U);
                                for (uint32_t j = 0U; j < 8U; ++j) {
                                    const uint16_t s = row_slots[j];
                                    if (s < 256U) {
                                        seen[s >> 5U] |= (1U << (s & 31U));
                                    } else {
                                        all_lt_256 = false;
                                    }
                                }
                            }

                            auto* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);
                            auto* map_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(map_l1);
                            auto* u_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(u_l1);
                            uint32_t n_out = 0U;
                            if (all_lt_256) {
                                for (uint32_t w = 0U; w < 8U; ++w) {
                                    uint32_t mask = seen[w];
                                    while (mask != 0U) {
                                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                                        const uint32_t s = (w << 5U) | bit;
                                        mask &= (mask - 1U);
                                        if (n_out < GROUPS) {
                                            idx_ptr[n_out] = static_cast<uint16_t>(s);
                                            map_ptr[s] = static_cast<uint8_t>(n_out);
                                            ++n_out;
                                        } else {
                                            map_ptr[s] = 0xFFU;
                                        }
                                    }
                                }
                            } else {
                                uint32_t n_u = 0U;
                                for (uint32_t r = 0U; r < raw_m_live; ++r) {
                                    const auto* row_slots =
                                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(picks_l1 + r * 64U + 16U);
                                    for (uint32_t j = 0U; j < 8U; ++j) {
                                        const uint16_t s = row_slots[j];
                                        uint32_t lo = 0U;
                                        uint32_t hi = n_u;
                                        while (lo < hi) {
                                            const uint32_t mid = (lo + hi) >> 1U;
                                            if (u_ptr[mid] < s) {
                                                lo = mid + 1U;
                                            } else {
                                                hi = mid;
                                            }
                                        }
                                        if (lo == n_u || u_ptr[lo] != s) {
                                            for (uint32_t k = n_u; k > lo; --k) {
                                                u_ptr[k] = u_ptr[k - 1U];
                                            }
                                            u_ptr[lo] = s;
                                            ++n_u;
                                        }
                                    }
                                }
                                n_out = (n_u < GROUPS) ? n_u : GROUPS;
                                for (uint32_t g = 0U; g < n_out; ++g) {
                                    idx_ptr[g] = u_ptr[g];
                                }
                            }

                            const uint16_t pad_val = (pad_with_last != 0U) ? idx_ptr[n_out - 1U] : uint16_t{0xFFFFU};
                            for (uint32_t g = n_out; g < GROUPS; ++g) {
                                idx_ptr[g] = pad_val;
                            }

                            const uint32_t zero_bytes = (clear_unused_rows != 0U) ? 4096U : (M_LIVE_CAP * 64U);
                            const auto idx_acc = TensorAccessor(idx_args, idx_addr);
                            const auto gw_acc = TensorAccessor(gw_args, gw_addr);

                            if (raw_m_live == 1U) {
                                // Single-row fast path: write row 0 weights + remaining zero bytes in one
                                // non-overlapping pass with a single DRAM write barrier.
                                const auto* row_slots = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(picks_l1 + 16U);
                                const auto* row_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(picks_l1 + 32U);
                                uint32_t g_acc[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
                                bool g_has[8] = {false, false, false, false, false, false, false, false};
                                for (uint32_t j = 0U; j < 8U; ++j) {
                                    const uint16_t s = row_slots[j];
                                    uint8_t g = 0xFFU;
                                    if (all_lt_256) {
                                        g = map_ptr[s];
                                    } else {
                                        uint32_t lo = 0U;
                                        uint32_t hi = n_out;
                                        while (lo < hi) {
                                            const uint32_t mid = (lo + hi) >> 1U;
                                            if (u_ptr[mid] < s) {
                                                lo = mid + 1U;
                                            } else {
                                                hi = mid;
                                            }
                                        }
                                        if (lo < n_out && u_ptr[lo] == s) {
                                            g = static_cast<uint8_t>(lo);
                                        }
                                    }
                                    if (g < 8U) {
                                        g_acc[g] =
                                            g_has[g]
                                                ? f32_to_bits(__addsf3(bits_to_f32(g_acc[g]), bits_to_f32(row_w[j])))
                                                : row_w[j];
                                        g_has[g] = true;
                                    }
                                }
                                for (uint32_t g = 0U; g < n_out; ++g) {
                                    auto* row_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrows_l1 + g * 64U);
                                    row_ptr[0] = g_acc[g];
                                    for (uint32_t c = 1U; c < 16U; ++c) {
                                        row_ptr[c] = 0U;
                                    }
                                }
                                if constexpr (SIGNAL_GATE_UP != 0U && GATE_UP_USE_MCAST != 0U) {
                                    if (pad_with_last == 0U && GROUPS <= 32U) {
                                        auto* gw_l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gu_wgt_l1);
                                        for (uint32_t g = 0U; g < n_out; ++g) {
                                            gw_l1[g * 4U + 0U] = g_acc[g];
                                            gw_l1[g * 4U + 1U] = 0U;
                                            gw_l1[g * 4U + 2U] = 0U;
                                            gw_l1[g * 4U + 3U] = 0U;
                                        }
                                        volatile tt_l1_ptr uint32_t* two_ptr =
                                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(elig_l1);
                                        *two_ptr = 2U;
                                        asm volatile("fence" ::: "memory");
                                        const uint32_t mc_x0 = GATE_UP_MCAST_START_XY >> 16U;
                                        const uint32_t mc_y0 = GATE_UP_MCAST_START_XY & 0xFFFFU;
                                        const uint32_t mc_x1 = GATE_UP_MCAST_END_XY >> 16U;
                                        const uint32_t mc_y1 = GATE_UP_MCAST_END_XY & 0xFFFFU;
                                        const uint32_t wgt_xfer = ((n_out * 16U) + 63U) & ~63U;
                                        noc_async_write_multicast(
                                            idx_l1,
                                            get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, gu_idx_r_addr),
                                            GROUPS * 2U,
                                            GATE_UP_CORES_COUNT,
                                            true);
                                        noc_async_write_multicast(
                                            idx_l1,
                                            get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, gu_idx_w_addr),
                                            GROUPS * 2U,
                                            GATE_UP_CORES_COUNT,
                                            true);
                                        if (n_out > 0U) {
                                            noc_async_write_multicast(
                                                gu_wgt_l1,
                                                get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, gu_wgt_raw_addr),
                                                wgt_xfer,
                                                GATE_UP_CORES_COUNT,
                                                true);
                                        }
                                        noc_semaphore_set_multicast(
                                            elig_l1,
                                            get_noc_multicast_addr(
                                                mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(SEM_GATE_UP)),
                                            GATE_UP_CORES_COUNT);
                                        gu_signaled = true;
                                    }
                                }
                                asm volatile("fence" ::: "memory");
                                noc_async_write(idx_l1, idx_acc.get_noc_addr(0), GROUPS * 2U);
                                for (uint32_t g = 0U; g < n_out; ++g) {
                                    const uint64_t g_noc = gw_acc.get_noc_addr(g);
                                    noc_async_write(wrows_l1 + g * 64U, g_noc, 64U);
                                    if (zero_bytes > 64U) {
                                        noc_async_write(ztile_l1, g_noc + 64U, zero_bytes - 64U);
                                    }
                                }
                                for (uint32_t g = n_out; g < GROUPS; ++g) {
                                    noc_async_write(ztile_l1, gw_acc.get_noc_addr(g), zero_bytes);
                                }
                                noc_async_write_barrier();
                            } else {
                                asm volatile("fence" ::: "memory");
                                noc_async_write(idx_l1, idx_acc.get_noc_addr(0), GROUPS * 2U);
                                for (uint32_t g = 0U; g < GROUPS; ++g) {
                                    noc_async_write(ztile_l1, gw_acc.get_noc_addr(g), zero_bytes);
                                }

                                // Prepare per-row non-zero weight rows in L1 while zero-pass writes drain;
                                // accumulate duplicate slots within a row with __addsf3.
                                auto* pick_g_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(pick_g_l1);
                                for (uint32_t r = 0U; r < raw_m_live; ++r) {
                                    const auto* row_slots =
                                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(picks_l1 + r * 64U + 16U);
                                    const auto* row_w =
                                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(picks_l1 + r * 64U + 32U);
                                    uint8_t row_g[8];
                                    uint32_t row_acc[8];
                                    uint32_t n_rg = 0U;
                                    for (uint32_t j = 0U; j < 8U; ++j) {
                                        const uint16_t s = row_slots[j];
                                        uint8_t g = 0xFFU;
                                        if (all_lt_256) {
                                            g = map_ptr[s];
                                        } else {
                                            uint32_t lo = 0U;
                                            uint32_t hi = n_out;
                                            while (lo < hi) {
                                                const uint32_t mid = (lo + hi) >> 1U;
                                                if (u_ptr[mid] < s) {
                                                    lo = mid + 1U;
                                                } else {
                                                    hi = mid;
                                                }
                                            }
                                            if (lo < n_out && u_ptr[lo] == s) {
                                                g = static_cast<uint8_t>(lo);
                                            }
                                        }
                                        if (g == 0xFFU) {
                                            continue;
                                        }
                                        uint32_t found = n_rg;
                                        for (uint32_t k = 0U; k < n_rg; ++k) {
                                            if (row_g[k] == g) {
                                                found = k;
                                                break;
                                            }
                                        }
                                        if (found < n_rg) {
                                            row_acc[found] = f32_to_bits(
                                                __addsf3(bits_to_f32(row_acc[found]), bits_to_f32(row_w[j])));
                                        } else {
                                            row_g[n_rg] = g;
                                            row_acc[n_rg] = row_w[j];
                                            ++n_rg;
                                        }
                                    }
                                    for (uint32_t k = 0U; k < 8U; ++k) {
                                        const uint32_t p = r * 8U + k;
                                        if (k < n_rg) {
                                            pick_g_ptr[p] = row_g[k];
                                            auto* row_ptr =
                                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrows_l1 + p * 64U);
                                            row_ptr[0] = row_acc[k];
                                            for (uint32_t c = 1U; c < 16U; ++c) {
                                                row_ptr[c] = 0U;
                                            }
                                        } else {
                                            pick_g_ptr[p] = 0xFFU;
                                        }
                                    }
                                }

                                asm volatile("fence" ::: "memory");
                                noc_async_write_barrier();

                                for (uint32_t r = 0U; r < raw_m_live; ++r) {
                                    const uint32_t row_off = r * 64U;
                                    for (uint32_t k = 0U; k < 8U; ++k) {
                                        const uint32_t p = r * 8U + k;
                                        const uint8_t g = pick_g_ptr[p];
                                        if (g != 0xFFU) {
                                            noc_async_write(wrows_l1 + p * 64U, gw_acc.get_noc_addr(g) + row_off, 64U);
                                        }
                                    }
                                }
                                noc_async_write_barrier();
                            }
                        }
                    }

                    if constexpr (SIGNAL_GATE_UP != 0U) {
                        if (!gu_signaled) {
                            const uint32_t sem_gu_addr = get_semaphore(SEM_GATE_UP);
                            if constexpr (GATE_UP_USE_MCAST != 0U) {
                                volatile tt_l1_ptr uint32_t* one_ptr =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(elig_l1);
                                *one_ptr = 1U;
                                asm volatile("fence" ::: "memory");
                                const uint64_t mc_sem = get_noc_multicast_addr(
                                    GATE_UP_MCAST_START_XY >> 16U,
                                    GATE_UP_MCAST_START_XY & 0xFFFFU,
                                    GATE_UP_MCAST_END_XY >> 16U,
                                    GATE_UP_MCAST_END_XY & 0xFFFFU,
                                    sem_gu_addr);
                                noc_semaphore_set_multicast(elig_l1, mc_sem, GATE_UP_CORES_COUNT);
                                noc_async_write_barrier();
                            } else {
                                for (uint32_t i = 0U; i < GATE_UP_CORES_COUNT; ++i) {
                                    const uint32_t cxy = get_common_arg_val<uint32_t>(GATE_UP_CORES_COMMON_BASE + i);
                                    noc_semaphore_inc(get_noc_addr(cxy >> 16U, cxy & 0xFFFFU, sem_gu_addr), 1U);
                                }
                            }
                        }
                    }
                }
            }
#else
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
#endif
        }
    }

    noc_async_atomic_barrier();
}
