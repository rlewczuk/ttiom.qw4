// SPDX-License-Identifier: Apache-2.0

// bfp4_expert_gate_up writer (BRISC, NOC_1):
//   1. Reads idx (and optional live_rows_table), computes active and pad groups.
//   2. If active > 0: reads x (DRAM interleaved or L1 WIDTH_SHARDED) and active group_weights on sender (0, 0),
//      overlapping item 0 block 0 w_up prefetch on all cores (including sender), and multicasts full-tile x
//      and compact weights via NOC_1 (max -> min) with zero CPU scatter.
//   3. Pushes {active, m_live, count} to TRISC via cb_meta.
//   4. Writes canonical +0.0f tiles to h_out for 0xFFFF pad groups (partitioned across cores).
//   5. For each owned item: pushes 1-tile weight into cb_wgt_tile, streams 576 B Bfp4_b w_up tiles
//      into cb_w_up (bank-staggered by +banks/2 vs NCRISC), and drains ready cb_out tiles to h_out.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kBf16TileBytes = 2048U;

template <uint32_t Base, uint32_t Idx, uint32_t End>
inline uint32_t lookup_ct_arg(uint32_t target) {
    if constexpr (Idx < End) {
        if (target == Idx) {
            return get_compile_time_arg_val(Base + Idx);
        }
        return lookup_ct_arg<Base, Idx + 1U, End>(target);
    }
    return 0U;
}

template <uint32_t Base, uint32_t Idx, uint32_t NumShards, uint32_t TilesPerShard>
inline void issue_l1_x_reads(uint32_t x_addr, uint32_t x_base, bool fast_live) {
    if constexpr (Idx < NumShards) {
        constexpr uint32_t xy = get_compile_time_arg_val(Base + Idx);
        constexpr uint32_t sx = xy >> 16U;
        constexpr uint32_t sy = xy & 0xFFFFU;
        constexpr uint32_t shard_bytes = TilesPerShard * kBf16TileBytes;
        if (fast_live) {
            constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
            for (uint32_t t = 0U; t < TilesPerShard; ++t) {
                const uint32_t off = t * kBf16TileBytes;
                noc_async_read_one_packet(
                    get_noc_addr(sx, sy, x_addr + off), x_base + (Idx * shard_bytes) + off, kHalfTileBytes);
            }
        } else {
            noc_async_read(get_noc_addr(sx, sy, x_addr), x_base + (Idx * shard_bytes), shard_bytes);
        }
        issue_l1_x_reads<Base, Idx + 1U, NumShards, TilesPerShard>(x_addr, x_base, fast_live);
    }
}

inline void fill_row16(uint32_t* __restrict dst, uint32_t val) {
    dst[0] = val;
    dst[1] = val;
    dst[2] = val;
    dst[3] = val;
    dst[4] = val;
    dst[5] = val;
    dst[6] = val;
    dst[7] = val;
    dst[8] = val;
    dst[9] = val;
    dst[10] = val;
    dst[11] = val;
    dst[12] = val;
    dst[13] = val;
    dst[14] = val;
    dst[15] = val;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(1);
    constexpr uint32_t CB_WGT_TILE = get_compile_time_arg_val(2);
    constexpr uint32_t CB_META = get_compile_time_arg_val(3);
    constexpr uint32_t CB_IDX_W = get_compile_time_arg_val(4);
    constexpr uint32_t CB_WGT_RAW = get_compile_time_arg_val(5);
    constexpr uint32_t CB_ZERO = get_compile_time_arg_val(6);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t KT = get_compile_time_arg_val(9);
    constexpr uint32_t NT = get_compile_time_arg_val(10);
    constexpr uint32_t KB = get_compile_time_arg_val(11);
    constexpr uint32_t NB = get_compile_time_arg_val(12);
    constexpr uint32_t BANKS = get_compile_time_arg_val(13);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(14);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(15);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(16);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(17);
    constexpr uint32_t CB_OUT_TILES = get_compile_time_arg_val(18);
    constexpr uint32_t CFG_M_LIVE = get_compile_time_arg_val(19);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(20);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(21);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(22);
    constexpr uint32_t X_IS_L1_SHARDED = get_compile_time_arg_val(23);
    constexpr uint32_t X_TILES_PER_SHARD = get_compile_time_arg_val(24);
    constexpr uint32_t USE_MCAST = get_compile_time_arg_val(25);
    constexpr uint32_t SENDER_XY = get_compile_time_arg_val(26);
    constexpr uint32_t MCAST_START_XY = get_compile_time_arg_val(27);
    constexpr uint32_t MCAST_END_XY = get_compile_time_arg_val(28);
    constexpr uint32_t SEM_READY = get_compile_time_arg_val(29);
    constexpr uint32_t SEM_VALID = get_compile_time_arg_val(30);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(31);
    constexpr uint32_t H_OUT_IS_L1_SHARDED = get_compile_time_arg_val(32);
    constexpr uint32_t H_GRID_W = get_compile_time_arg_val(33);
    constexpr uint32_t H_GRID_H = get_compile_time_arg_val(34);
    constexpr uint32_t H_SHARD_HT = get_compile_time_arg_val(35);
    constexpr uint32_t H_SHARD_WT = get_compile_time_arg_val(36);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(37);
    constexpr uint32_t WAIT_ROUTER_SEM = get_compile_time_arg_val(38);
    constexpr uint32_t SEM_ROUTER_W = get_compile_time_arg_val(39);
    constexpr uint32_t SEM_ROUTER_R = get_compile_time_arg_val(40);
    constexpr uint32_t CB_IDX_R = get_compile_time_arg_val(41);
    constexpr uint32_t ROUTER_R0_XY = get_compile_time_arg_val(42);

    constexpr auto x_args = TensorAccessorArgs<43>();
    constexpr auto w_up_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<w_up_args.next_compile_time_args_offset()>();
    constexpr auto wgt_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto h_out_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<h_out_args.next_compile_time_args_offset()>();
    constexpr uint32_t X_SHARD_XY_OFFSET = live_args.next_compile_time_args_offset();
    constexpr uint32_t H_COL_X_OFFSET = X_SHARD_XY_OFFSET + ((X_IS_L1_SHARDED != 0U) ? (KT / X_TILES_PER_SHARD) : 0U);
    constexpr uint32_t H_ROW_Y_OFFSET = H_COL_X_OFFSET + H_GRID_W;

    constexpr uint32_t kFp32TileBytes = 4096U;
    constexpr uint32_t kFp32FaceBytes = 1024U;
    constexpr uint32_t kFp32RowBytes = 64U;
    constexpr uint32_t kPageBytes = 576U;
    constexpr uint16_t kPad = 0xFFFFU;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t wgt_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t h_out_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t cid =
        static_cast<uint32_t>(get_absolute_logical_y()) * RECT_W + static_cast<uint32_t>(get_absolute_logical_x());

    const auto w_up_acc = TensorAccessor(w_up_args, w_up_addr, kPageBytes);
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const auto wgt_acc = TensorAccessor(wgt_args, wgt_addr, kFp32TileBytes);

    auto write_h_tile = [&](uint32_t g, uint32_t c, uint32_t src_addr) {
        if constexpr (H_OUT_IS_L1_SHARDED != 0U) {
            const uint32_t sx = c / H_SHARD_WT;
            const uint32_t sy = g / H_SHARD_HT;
            const uint32_t local_tile = ((g % H_SHARD_HT) * H_SHARD_WT) + (c % H_SHARD_WT);
            const uint32_t dx = lookup_ct_arg<H_COL_X_OFFSET, 0U, H_GRID_W>(sx);
            const uint32_t dy = lookup_ct_arg<H_ROW_Y_OFFSET, 0U, H_GRID_H>(sy);
            noc_async_write(src_addr, get_noc_addr(dx, dy, h_out_addr + (local_tile * kBf16TileBytes)), kBf16TileBytes);
        } else {
            const auto h_out_acc = TensorAccessor(h_out_args, h_out_addr, kBf16TileBytes);
            noc_async_write_page((g * NT) + c, h_out_acc, src_addr);
        }
    };

    // 1. Read live_rows_table (and idx when WAIT_ROUTER_SEM == 0) into CB_IDX_W scratch.
    const uint32_t idx_base = get_write_ptr(CB_IDX_W);
    const uint32_t live_scratch = idx_base + (3U * IDX_PAGE_BYTES);
    if constexpr (WAIT_ROUTER_SEM == 0U) {
        noc_async_read(idx_acc.get_noc_addr(0), idx_base, IDX_PAGE_BYTES);
    }
    if constexpr (HAS_LIVE_ROWS != 0U) {
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        constexpr uint32_t kLiveReadBytes = (LIVE_IS_DRAM != 0U) ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), live_scratch, kLiveReadBytes);
    }
    if constexpr (WAIT_ROUTER_SEM == 0U || HAS_LIVE_ROWS != 0U) {
        noc_async_read_barrier();
    }

    uint32_t m_live = CFG_M_LIVE;
    if constexpr (HAS_LIVE_ROWS != 0U) {
        const uint32_t v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_scratch)[0];
        m_live = (v >= 1U && v <= 32U) ? v : 32U;
    }
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
    const bool fast_live = (m_live >= 1U && m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
    const bool half_live = (m_live >= 1U && m_live <= 16U);
#else
    const bool half_live = fast_live;
#endif

    auto read_x_local = [&](uint32_t x_base) {
        if constexpr (X_IS_L1_SHARDED != 0U) {
            constexpr uint32_t kNumShards = KT / X_TILES_PER_SHARD;
            issue_l1_x_reads<X_SHARD_XY_OFFSET, 0U, kNumShards, X_TILES_PER_SHARD>(x_addr, x_base, half_live);
        } else {
            const auto x_acc = TensorAccessor(x_args, x_addr, kBf16TileBytes);
            if (half_live) {
                constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
                for (uint32_t k = 0U; k < KT; ++k) {
                    noc_async_read(x_acc.get_noc_addr(k), x_base + (k * kBf16TileBytes), kHalfTileBytes);
                }
            } else {
                for (uint32_t k = 0U; k < KT; ++k) {
                    noc_async_read_page(k, x_acc, x_base + (k * kBf16TileBytes));
                }
            }
        }
    };

    // When WAIT_ROUTER_SEM != 0: send L1 destination addresses from sender (0,0) to router Reducer 0 (if enabled),
    // overlap x read + multicast with the upstream router op, then wait on the router semaphore, wake NCRISC,
    // and read idx only if router signaled DRAM fallback (mode == 1).
    uint32_t router_mode = 1U;
    if constexpr (WAIT_ROUTER_SEM != 0U) {
        if constexpr (ROUTER_R0_XY != 0U) {
            if (cid == 0U) {
                // Place each 4 B address at a 16 B-aligned offset so src_addr % 16 == dst_addr % 16 == 0.
                volatile tt_l1_ptr uint32_t* addrs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_base);
                addrs[0] = get_write_ptr(CB_IDX_R);
                addrs[4] = idx_base;
                addrs[8] = get_write_ptr(CB_WGT_RAW);
                asm volatile("fence" ::: "memory");
                const uint32_t r0x = ROUTER_R0_XY >> 16U;
                const uint32_t r0y = ROUTER_R0_XY & 0xFFFFU;
                noc_async_write(idx_base + 0U, get_noc_addr(r0x, r0y, get_semaphore(6U)), 4U);
                noc_async_write(idx_base + 16U, get_noc_addr(r0x, r0y, get_semaphore(7U)), 4U);
                noc_async_write(idx_base + 32U, get_noc_addr(r0x, r0y, get_semaphore(8U)), 4U);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(r0x, r0y, get_semaphore(9U)), 1U);
            }
        }
        {
            DeviceZoneScopedN("bfp4_gu_x_mcast");
            cb_reserve_back(CB_X, KT);
            const uint32_t x_base = get_write_ptr(CB_X);
            constexpr uint32_t kXXferBytes = KT * kBf16TileBytes;
            if constexpr (USE_MCAST != 0U && NUM_CORES > 1U) {
                const uint32_t ready_addr = get_semaphore(SEM_READY);
                const uint32_t valid_addr = get_semaphore(SEM_VALID);
                const uint32_t one_addr = get_semaphore(SEM_ONE);
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
                volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
                volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
                *one = 1U;

                noc_semaphore_set(valid, 0U);
                const uint64_t sender_ready = get_noc_addr(SENDER_XY >> 16U, SENDER_XY & 0xFFFFU, ready_addr);
                noc_semaphore_inc(sender_ready, 1U);

                if (cid == 0U) {
                    read_x_local(x_base);
                    noc_async_read_barrier();
                    noc_semaphore_wait(ready, NUM_CORES);
                    noc_semaphore_set(ready, 0U);

                    const uint32_t mc_x0 = MCAST_START_XY >> 16U;
                    const uint32_t mc_y0 = MCAST_START_XY & 0xFFFFU;
                    const uint32_t mc_x1 = MCAST_END_XY >> 16U;
                    const uint32_t mc_y1 = MCAST_END_XY & 0xFFFFU;
                    const uint64_t mc_x = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, x_base);
                    const uint64_t mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

                    if (half_live) {
                        constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
                        for (uint32_t k = 0U; k < KT; ++k) {
                            const uint32_t tile_addr = x_base + (k * kBf16TileBytes);
                            const uint64_t mc_tile = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, tile_addr);
                            noc_async_write_multicast(tile_addr, mc_tile, kHalfTileBytes, NUM_CORES - 1U, true);
                        }
                    } else {
                        noc_async_write_multicast(x_base, mc_x, kXXferBytes, NUM_CORES - 1U, true);
                    }
                    noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, NUM_CORES);
                    noc_async_write_barrier();
                }
                noc_semaphore_wait(valid, 1U);
            } else {
                read_x_local(x_base);
                noc_async_read_barrier();
            }
        }
        {
            DeviceZoneScopedN("bfp4_gu_router_wait");
            const uint32_t sem_w_addr = get_semaphore(SEM_ROUTER_W);
            volatile tt_l1_ptr uint32_t* sem_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_addr);
            noc_semaphore_wait_min(sem_w, 1U);
            router_mode = *sem_w;
            noc_semaphore_set(sem_w, 0U);
            const uint32_t sem_r_addr = get_semaphore(SEM_ROUTER_R);
            volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
            noc_semaphore_set(sem_r, router_mode);
        }
        if (router_mode == 2U) {
            invalidate_l1_cache();
        } else {
            noc_async_read(idx_acc.get_noc_addr(0), idx_base, IDX_PAGE_BYTES);
            noc_async_read_barrier();
        }
    }

    volatile tt_l1_ptr uint16_t* raw_idx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_base);
    volatile tt_l1_ptr uint16_t* group_of = raw_idx + (IDX_PAGE_BYTES / 2U);
    volatile tt_l1_ptr uint16_t* pad_of = group_of + (IDX_PAGE_BYTES / 2U);

    uint32_t active = 0U;
    uint32_t n_pad = 0U;
    for (uint32_t g = 0U; g < G; ++g) {
        if (raw_idx[g] != kPad) {
            group_of[active++] = static_cast<uint16_t>(g);
        } else {
            pad_of[n_pad++] = static_cast<uint16_t>(g);
        }
    }

    const uint32_t total = active * NT;
    const uint32_t base = total / NUM_CORES;
    const uint32_t rem = total % NUM_CORES;
    const uint32_t start = (cid * base) + (cid < rem ? cid : rem);
    const uint32_t count = base + (cid < rem ? 1U : 0U);

    const uint32_t wgt_raw_base = get_write_ptr(CB_WGT_RAW);
    volatile tt_l1_ptr uint32_t* wgt_raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wgt_raw_base);

    auto issue_w_up_block = [&](uint32_t slot, uint32_t c, uint32_t b) {
        cb_reserve_back(CB_W_UP, KB);
        const uint32_t dst_base = get_write_ptr(CB_W_UP);
        const uint32_t block_page = (slot * SLOT_PAGES) + (c * KT) + (b * KB);
        const uint32_t rot = ((cid + b + (BANKS >> 1U)) % BANKS) % KB;
        if constexpr (FAST_DRAM_8B != 0U && KB >= 16U && (KB % 8U) == 0U) {
            constexpr uint32_t kPagesPerBank = KB / 8U;
            constexpr uint32_t kBurstBytes = kPagesPerBank * kPageBytes;
            const uint32_t bank_base = block_page & 7U;
            const uint32_t page_row0 = block_page >> 3U;
            const uint32_t rot_b = rot & 7U;
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t k0 = (j + rot_b) & 7U;
                const uint32_t sum_b = bank_base + k0;
                const uint32_t bank_id = sum_b & 7U;
                const uint32_t row = page_row0 + (sum_b >> 3U);
                const uint64_t noc0 = get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + (row * kPageBytes));
                noc_async_read_one_packet(noc0, dst_base + (k0 * kBurstBytes), kBurstBytes);
            }
        } else {
            for (uint32_t j = 0U; j < KB; ++j) {
                const uint32_t k_local = (j + rot < KB) ? (j + rot) : (j + rot - KB);
                noc_async_read_one_packet(
                    w_up_acc.get_noc_addr(block_page + k_local), dst_base + (k_local * kPageBytes), kPageBytes);
            }
        }
    };

    uint32_t prefetched_pushed = 0U;
    uint32_t prefetched_issued = 0U;

    // 2. Read & multicast full-tile x (when WAIT_ROUTER_SEM == 0) and compact group_weights when active > 0.
    // When WAIT_ROUTER_SEM != 0 && router_mode == 2, x, idx, and wgt_raw are already in L1 on every core.
    if (active > 0U) {
        if (router_mode != 2U) {
            DeviceZoneScopedN("bfp4_gu_x_mcast");
            if constexpr (WAIT_ROUTER_SEM == 0U) {
                cb_reserve_back(CB_X, KT);
            }
            const uint32_t x_base = get_write_ptr(CB_X);
            constexpr uint32_t kXXferBytes = KT * kBf16TileBytes;
            const uint32_t wgt_xfer_bytes =
                fast_live ? (((active * 16U) + 63U) & ~63U) : (half_live ? (active * 64U) : (active * 128U));

            auto read_x_and_wgt_local = [&]() {
                // Overlap sender's own item 0 block 0 w_up read with x + group_weights read!
                if (count > 0U) {
                    const uint32_t slot0 = raw_idx[group_of[start / NT]];
                    issue_w_up_block(slot0, start % NT, 0U);
                    prefetched_issued = 1U;
                }

                if constexpr (WAIT_ROUTER_SEM == 0U) {
                    read_x_local(x_base);
                }

                // Overlap batch 0 of group_weights reads into CB_WGT_TILE scratch (8192 B), then extract into wgt_raw.
                const uint32_t wgt_scratch = get_write_ptr(CB_WGT_TILE);
                volatile tt_l1_ptr uint32_t* scratch_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wgt_scratch);

                if (fast_live) {
                    const uint32_t wgt_read_bytes = m_live * kFp32RowBytes;  // <= 256 B
                    for (uint32_t u0 = 0U; u0 < active; u0 += 32U) {
                        const uint32_t batch = (active - u0 < 32U) ? (active - u0) : 32U;
                        for (uint32_t j = 0U; j < batch; ++j) {
                            const uint32_t g = group_of[u0 + j];
                            noc_async_read(wgt_acc.get_noc_addr(g), wgt_scratch + (j * 256U), wgt_read_bytes);
                        }
                        noc_async_read_barrier();
                        for (uint32_t j = 0U; j < batch; ++j) {
                            const uint32_t u = u0 + j;
                            const uint32_t s_off = j * 64U;
                            for (uint32_t r = 0U; r < 4U; ++r) {
                                wgt_raw[(u * 4U) + r] = (r < m_live) ? scratch_u32[s_off + (r * 16U)] : 0U;
                            }
                        }
                    }
                } else if (half_live) {
                    const uint32_t wgt_read_bytes = m_live * kFp32RowBytes;  // <= 1024 B (Face 0)
                    for (uint32_t u0 = 0U; u0 < active; u0 += 8U) {
                        const uint32_t batch = (active - u0 < 8U) ? (active - u0) : 8U;
                        for (uint32_t j = 0U; j < batch; ++j) {
                            const uint32_t g = group_of[u0 + j];
                            noc_async_read(wgt_acc.get_noc_addr(g), wgt_scratch + (j * kFp32FaceBytes), wgt_read_bytes);
                        }
                        noc_async_read_barrier();
                        for (uint32_t j = 0U; j < batch; ++j) {
                            const uint32_t u = u0 + j;
                            const uint32_t s_off = j * 256U;
                            for (uint32_t r = 0U; r < 16U; ++r) {
                                wgt_raw[(u * 16U) + r] = (r < m_live) ? scratch_u32[s_off + (r * 16U)] : 0U;
                            }
                        }
                    }
                } else {
                    for (uint32_t u0 = 0U; u0 < active; u0 += 4U) {
                        const uint32_t batch = (active - u0 < 4U) ? (active - u0) : 4U;
                        for (uint32_t j = 0U; j < batch; ++j) {
                            const uint32_t g = group_of[u0 + j];
                            const uint64_t tile_noc = wgt_acc.get_noc_addr(g);
                            const uint32_t dst = wgt_scratch + (j * 2048U);
                            noc_async_read(tile_noc, dst, kFp32FaceBytes);
                            noc_async_read(tile_noc + (2U * kFp32FaceBytes), dst + kFp32FaceBytes, kFp32FaceBytes);
                        }
                        noc_async_read_barrier();
                        for (uint32_t j = 0U; j < batch; ++j) {
                            const uint32_t u = u0 + j;
                            const uint32_t s_off = j * 512U;
                            for (uint32_t r = 0U; r < 16U; ++r) {
                                wgt_raw[(u * 32U) + r] = (r < m_live) ? scratch_u32[s_off + (r * 16U)] : 0U;
                            }
                            for (uint32_t r = 16U; r < 32U; ++r) {
                                wgt_raw[(u * 32U) + r] =
                                    (r < m_live) ? scratch_u32[s_off + 256U + ((r - 16U) * 16U)] : 0U;
                            }
                        }
                    }
                }
            };

            if constexpr (USE_MCAST != 0U && NUM_CORES > 1U) {
                const uint32_t ready_addr = get_semaphore(SEM_READY);
                const uint32_t valid_addr = get_semaphore(SEM_VALID);
                const uint32_t one_addr = get_semaphore(SEM_ONE);
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
                volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
                volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
                *one = 1U;

                noc_semaphore_set(valid, 0U);
                const uint64_t sender_ready = get_noc_addr(SENDER_XY >> 16U, SENDER_XY & 0xFFFFU, ready_addr);
                noc_semaphore_inc(sender_ready, 1U);

                if (cid == 0U) {
                    read_x_and_wgt_local();
                    noc_semaphore_wait(ready, NUM_CORES);
                    noc_semaphore_set(ready, 0U);

                    const uint32_t mc_x0 = MCAST_START_XY >> 16U;
                    const uint32_t mc_y0 = MCAST_START_XY & 0xFFFFU;
                    const uint32_t mc_x1 = MCAST_END_XY >> 16U;
                    const uint32_t mc_y1 = MCAST_END_XY & 0xFFFFU;
                    const uint64_t mc_x = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, x_base);
                    const uint64_t mc_wgt = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wgt_raw_base);
                    const uint64_t mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

                    if constexpr (WAIT_ROUTER_SEM == 0U) {
                        if (half_live) {
                            constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
                            for (uint32_t k = 0U; k < KT; ++k) {
                                const uint32_t tile_addr = x_base + (k * kBf16TileBytes);
                                const uint64_t mc_tile = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, tile_addr);
                                noc_async_write_multicast(tile_addr, mc_tile, kHalfTileBytes, NUM_CORES - 1U, true);
                            }
                        } else {
                            noc_async_write_multicast(x_base, mc_x, kXXferBytes, NUM_CORES - 1U, true);
                        }
                    }
                    noc_async_write_multicast(wgt_raw_base, mc_wgt, wgt_xfer_bytes, NUM_CORES - 1U, true);
                    noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, NUM_CORES);
                    noc_async_write_barrier();
                } else if (count > 0U) {
                    // Non-sender cores prefetch item 0 w_up on NOC_1 while waiting on x multicast.
                    const uint32_t slot0 = raw_idx[group_of[start / NT]];
                    const uint32_t c0 = start % NT;
                    constexpr uint32_t kPushCap = (NB >= 4U) ? 3U : ((NB >= 2U) ? 1U : 0U);
                    for (uint32_t pb = 0U; pb < kPushCap; ++pb) {
                        issue_w_up_block(slot0, c0, pb);
                        noc_async_read_barrier();
                        cb_push_back(CB_W_UP, KB);
                        ++prefetched_pushed;
                    }
                    if (prefetched_pushed < NB) {
                        issue_w_up_block(slot0, c0, prefetched_pushed);
                        prefetched_issued = prefetched_pushed + 1U;
                    } else {
                        prefetched_issued = prefetched_pushed;
                    }
                }
                noc_semaphore_wait(valid, 1U);
            } else {
                read_x_and_wgt_local();
            }
        }

        cb_push_back(CB_X, KT);
    }

    // 3. Notify TRISC of {active, m_live, count}.
    cb_reserve_back(CB_META, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
    meta[0] = active;
    meta[1] = m_live;
    meta[2] = count;
    cb_push_back(CB_META, 1);

    // 4. Write canonical +0.0f tiles for 0xFFFF pad groups (partitioned across all cores).
    bool wrote_any = false;
    if (n_pad > 0U) {
        const uint32_t total_pad = n_pad * NT;
        const uint32_t p_base = total_pad / NUM_CORES;
        const uint32_t p_rem = total_pad % NUM_CORES;
        const uint32_t p_start = (cid * p_base) + (cid < p_rem ? cid : p_rem);
        const uint32_t p_count = p_base + (cid < p_rem ? 1U : 0U);
        if (p_count > 0U) {
            const uint32_t zero_base = get_write_ptr(CB_ZERO);
            uint32_t* z = reinterpret_cast<uint32_t*>(zero_base);
            for (uint32_t w = 0U; w < (kBf16TileBytes / 4U); w += 16U) {
                fill_row16(z + w, 0U);
            }
            asm volatile("" ::: "memory");
            for (uint32_t p = 0U; p < p_count; ++p) {
                const uint32_t pit = p_start + p;
                const uint32_t pg = pad_of[pit / NT];
                const uint32_t pc = pit % NT;
                write_h_tile(pg, pc, zero_base);
            }
            wrote_any = true;
        }
    }

    if (active == 0U || count == 0U) {
        if (wrote_any) {
            noc_async_write_barrier();
        }
        if constexpr (USE_MCAST != 0U && NUM_CORES > 1U) {
            if (active > 0U || WAIT_ROUTER_SEM != 0U) {
                noc_async_atomic_barrier();
            }
        }
        return;
    }

    // 5. Stream w_up, push cb_wgt_tile, and drain cb_out to h_out.
    DeviceZoneScopedN("bfp4_gu_wup_out");
    uint32_t out_drained = 0U;
    auto drain_one = [&]() {
        const uint32_t d_it = start + out_drained;
        const uint32_t d_g = group_of[d_it / NT];
        const uint32_t d_c = d_it % NT;
        cb_wait_front(CB_OUT, 1);
        write_h_tile(d_g, d_c, get_read_ptr(CB_OUT));
        if (count > CB_OUT_TILES) {
            noc_async_writes_flushed();
        }
        cb_pop_front(CB_OUT, 1);
        ++out_drained;
        wrote_any = true;
    };
    auto drain_ready = [&]() {
        while (out_drained < count && cb_pages_available_at_front(CB_OUT, 1)) {
            drain_one();
        }
    };

    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t it = start + i;
        const uint32_t u = it / NT;
        const uint32_t c = it % NT;
        const uint32_t g = group_of[u];
        const uint32_t slot = raw_idx[g];

        drain_ready();
        if ((i - out_drained) >= CB_OUT_TILES) {
            drain_one();
        }

        // Push 1-tile routing weight into cb_wgt_tile (Face 0 for fast_live, Face 0 & Face 2 otherwise).
        cb_reserve_back(CB_WGT_TILE, 1);
        uint32_t* wtile = reinterpret_cast<uint32_t*>(get_write_ptr(CB_WGT_TILE));
        if (fast_live) {
            for (uint32_t r = 0U; r < 4U; ++r) {
                fill_row16(wtile + (r * 16U), wgt_raw[(u * 4U) + r]);
            }
        } else if (half_live) {
            for (uint32_t r = 0U; r < 16U; ++r) {
                fill_row16(wtile + (r * 16U), wgt_raw[(u * 16U) + r]);
            }
        } else {
            for (uint32_t r = 0U; r < 16U; ++r) {
                fill_row16(wtile + (r * 16U), wgt_raw[(u * 32U) + r]);
            }
            for (uint32_t r = 16U; r < 32U; ++r) {
                fill_row16(wtile + 512U + ((r - 16U) * 16U), wgt_raw[(u * 32U) + r]);
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(CB_WGT_TILE, 1);

        // Stream w_up blocks with +banks/2 stagger relative to NCRISC.
        for (uint32_t b = 0U; b < NB; ++b) {
            if (i == 0U && b < prefetched_pushed) {
                continue;
            }
            if (!(i == 0U && b < prefetched_issued)) {
                issue_w_up_block(slot, c, b);
            }
            noc_async_read_barrier();
            cb_push_back(CB_W_UP, KB);
            drain_ready();
        }
    }

    while (out_drained < count) {
        drain_one();
    }
    if (wrote_any) {
        noc_async_write_barrier();
    }
    if constexpr (USE_MCAST != 0U && NUM_CORES > 1U) {
        noc_async_atomic_barrier();
    }
}
