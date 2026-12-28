// SPDX-License-Identifier: Apache-2.0
//
// bfp4_expert_down writer (BRISC, NOC_1): reads idx and optional live_rows_table, pushes {active, m_live} to TRISC,
// streams h[g_u] via full-duplex pipelined NOC_1 multicast (overlapping next-group DRAM read with current-group
// multicast across a RING_H-deep ring), and writes final FP32 output tiles directly to DRAM or L1 WIDTH_SHARDED cores.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kPageBytes = 576U;
constexpr uint16_t kPad = 0xFFFFU;

template <uint32_t KB, uint32_t FAST_DRAM_8B, typename WAcc>
inline void issue_w_block(const WAcc& w_acc, uint32_t w_addr, uint32_t block_base, uint32_t rot, uint32_t dst) {
    if constexpr (FAST_DRAM_8B != 0U && KB == 16U) {
        constexpr uint32_t kBurstBytes = 2U * kPageBytes;
        const uint32_t bank_base = block_base & 7U;
        const uint32_t page_row0 = block_base >> 3U;
        const uint32_t rot_b = rot & 7U;
        for (uint32_t j = 0; j < 8U; ++j) {
            const uint32_t k0 = (j + rot_b) & 7U;
            const uint32_t sum_b = bank_base + k0;
            const uint32_t bank_id = sum_b & 7U;
            const uint32_t row = page_row0 + (sum_b >> 3U);
            const uint64_t noc0 = get_noc_addr_from_bank_id<true>(bank_id, w_addr + (row * kPageBytes));
            noc_async_read_one_packet(noc0, dst + (k0 * kBurstBytes), kBurstBytes);
        }
    } else {
        for (uint32_t j = 0; j < KB; ++j) {
            const uint32_t k = (j + rot < KB) ? (j + rot) : (j + rot - KB);
            noc_async_read_one_packet(w_acc.get_noc_addr(block_base + k), dst + (k * kPageBytes), kPageBytes);
        }
    }
}

template <uint32_t Base, uint32_t Idx, uint32_t End>
inline uint32_t lookup_shard_xy(uint32_t target) {
    if constexpr (Idx < End) {
        if (target == Idx) {
            return get_compile_time_arg_val(Base + Idx);
        }
        return lookup_shard_xy<Base, Idx + 1U, End>(target);
    }
    return 0U;
}

template <typename HAcc>
inline void read_h_block(const HAcc& h_acc, uint32_t tile_base, uint32_t kb, uint32_t dst_addr, bool fast_live) {
    if (fast_live) {
        // Faces 0 and 1 (rows 0..15) occupy the contiguous first 1024 B of each BF16 tile.
        constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
        for (uint32_t k = 0; k < kb; ++k) {
            noc_async_read(h_acc.get_noc_addr(tile_base + k), dst_addr + (k * kBf16TileBytes), kHalfTileBytes);
        }
    } else {
        for (uint32_t k = 0; k < kb; ++k) {
            noc_async_read_page(tile_base + k, h_acc, dst_addr + (k * kBf16TileBytes));
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_H = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t CB_IDX_W = get_compile_time_arg_val(2);
    constexpr uint32_t CB_META = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t KT = get_compile_time_arg_val(5);
    constexpr uint32_t NT = get_compile_time_arg_val(6);
    constexpr uint32_t KB = get_compile_time_arg_val(7);
    constexpr uint32_t NB = get_compile_time_arg_val(8);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(9);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(10);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(11);
    constexpr uint32_t MAX_COLS = get_compile_time_arg_val(12);
    constexpr uint32_t DEFAULT_M_LIVE = get_compile_time_arg_val(13);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(14);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(15);
    constexpr uint32_t USE_MCAST = get_compile_time_arg_val(16);
    constexpr uint32_t SENDER_PHYS_X = get_compile_time_arg_val(17);
    constexpr uint32_t SENDER_PHYS_Y = get_compile_time_arg_val(18);
    constexpr uint32_t MC_X0 = get_compile_time_arg_val(19);
    constexpr uint32_t MC_Y0 = get_compile_time_arg_val(20);
    constexpr uint32_t MC_X1 = get_compile_time_arg_val(21);
    constexpr uint32_t MC_Y1 = get_compile_time_arg_val(22);
    constexpr uint32_t SEM_READY = get_compile_time_arg_val(23);
    constexpr uint32_t SEM_VALID = get_compile_time_arg_val(24);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(25);
    constexpr uint32_t OUT_IS_L1_SHARDED = get_compile_time_arg_val(26);
    constexpr uint32_t L1_SHARD_TILES = get_compile_time_arg_val(27);
    constexpr uint32_t NUM_SHARDS = get_compile_time_arg_val(28);
    constexpr uint32_t RING_H = get_compile_time_arg_val(29);
    constexpr uint32_t H_IS_L1_SHARDED = get_compile_time_arg_val(30);
    constexpr uint32_t H_GRID_W = get_compile_time_arg_val(31);
    constexpr uint32_t H_GRID_H = get_compile_time_arg_val(32);
    constexpr uint32_t H_SHARD_HT = get_compile_time_arg_val(33);
    constexpr uint32_t H_SHARD_WT = get_compile_time_arg_val(34);
    constexpr uint32_t CB_W1 = get_compile_time_arg_val(35);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(36);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(37);
    constexpr uint32_t W_PAGE_BYTES = get_compile_time_arg_val(38);

    constexpr auto h_args = TensorAccessorArgs<39>();
    constexpr auto idx_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr uint32_t SHARD_XY_OFFSET = w_args.next_compile_time_args_offset();
    constexpr uint32_t H_COL_X_OFFSET = SHARD_XY_OFFSET + NUM_SHARDS;
    constexpr uint32_t H_ROW_Y_OFFSET = H_COL_X_OFFSET + H_GRID_W;

    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t lx = static_cast<uint32_t>(get_absolute_logical_x());
    const uint32_t ly = static_cast<uint32_t>(get_absolute_logical_y());
    const uint32_t cid = (ly * RECT_W) + lx;
    const uint32_t bank_phase = lx + ly;
    constexpr uint32_t BASE_COLS = NT / NUM_CORES;
    constexpr uint32_t REM_COLS = NT % NUM_CORES;
    const uint32_t col_start = (cid * BASE_COLS) + (cid < REM_COLS ? cid : REM_COLS);
    const uint32_t col_count = BASE_COLS + (cid < REM_COLS ? 1U : 0U);

    constexpr uint32_t RAW_MIN = (IDX_PAGE_BYTES > (G * 2U)) ? IDX_PAGE_BYTES : (G * 2U);
    constexpr uint32_t RAW_ALIGNED = (RAW_MIN + 63U) & ~63U;
    constexpr uint32_t GRP_ALIGNED = ((G * 2U) + 63U) & ~63U;
    const uint32_t scratch = (get_write_ptr(CB_IDX_W) + 63U) & ~63U;
    const uint32_t live_scratch = scratch + RAW_ALIGNED + GRP_ALIGNED;

    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    noc_async_read(idx_acc.get_noc_addr(0), scratch, IDX_PAGE_BYTES);
    if constexpr (HAS_LIVE_ROWS != 0U) {
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        noc_async_read(live_acc.get_noc_addr(0), live_scratch, 4U);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* raw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    volatile tt_l1_ptr uint16_t* group_of = raw + (RAW_ALIGNED / 2U);

    uint32_t active = 0;
    for (uint32_t g = 0; g < G; ++g) {
        if (raw[g] != kPad) {
            group_of[active++] = static_cast<uint16_t>(g);
        }
    }

    uint32_t m_live = DEFAULT_M_LIVE;
    if constexpr (HAS_LIVE_ROWS != 0U) {
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_scratch);
    }
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
#if TTIOM_ALLOW_HALF_LIVE
    const bool fast_live = (m_live >= 1U && m_live <= 16U);
#else
    const bool fast_live = (m_live >= 1U && m_live <= 4U);
#endif

    cb_reserve_back(CB_META, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
    meta[0] = active;
    meta[1] = m_live;
    cb_push_back(CB_META, 1);

    const uint32_t ready_addr = get_semaphore(SEM_READY);
    const uint32_t valid_addr = get_semaphore(SEM_VALID);
    const uint32_t one_addr = get_semaphore(SEM_ONE);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
    const uint64_t sender_ready = get_noc_addr(SENDER_PHYS_X, SENDER_PHYS_Y, ready_addr);
    const uint64_t mc_valid = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, valid_addr);

    constexpr uint32_t kBlockBytes = KB * kBf16TileBytes;
    const uint32_t cb_h_base = get_write_ptr(CB_H);

    // Signal once that all cores have entered the kernel and their RING_H cb_h slots are free.
    if constexpr (USE_MCAST != 0U) {
        if (active > 0U) {
            noc_semaphore_inc(sender_ready, 1);
        }
    }

    const uint32_t steps_per_col = active * NB;
    auto read_h_step = [&](uint32_t local_s, uint32_t dst_addr) {
        const uint32_t u = (NB == 1U) ? local_s : (local_s / NB);
        const uint32_t b = (NB == 1U) ? 0U : (local_s - (u * NB));
        const uint32_t g = static_cast<uint32_t>(group_of[u]);
        const uint32_t k_start = b * KB;
        if constexpr (H_IS_L1_SHARDED != 0U) {
            const uint32_t sy = g / H_SHARD_HT;
            const uint32_t local_y = g % H_SHARD_HT;
            const uint32_t src_y = lookup_shard_xy<H_ROW_Y_OFFSET, 0U, H_GRID_H>(sy);
            if (fast_live) {
                constexpr uint32_t kHalfTileBytes = kBf16TileBytes / 2U;
                for (uint32_t k = 0U; k < KB; ++k) {
                    const uint32_t kt_idx = k_start + k;
                    const uint32_t sx = kt_idx / H_SHARD_WT;
                    const uint32_t local_tile = (local_y * H_SHARD_WT) + (kt_idx % H_SHARD_WT);
                    const uint32_t src_x = lookup_shard_xy<H_COL_X_OFFSET, 0U, H_GRID_W>(sx);
                    noc_async_read_one_packet(
                        get_noc_addr(src_x, src_y, h_addr + (local_tile * kBf16TileBytes)),
                        dst_addr + (k * kBf16TileBytes),
                        kHalfTileBytes);
                }
            } else if constexpr ((KB % H_SHARD_WT) == 0U) {
                const uint32_t sx0 = k_start / H_SHARD_WT;
                constexpr uint32_t kShardsPerBlock = KB / H_SHARD_WT;
                constexpr uint32_t kShardBytes = H_SHARD_WT * kBf16TileBytes;
                const uint32_t row_tile_base = local_y * H_SHARD_WT;
                for (uint32_t s = 0U; s < kShardsPerBlock; ++s) {
                    const uint32_t src_x = lookup_shard_xy<H_COL_X_OFFSET, 0U, H_GRID_W>(sx0 + s);
                    noc_async_read(
                        get_noc_addr(src_x, src_y, h_addr + (row_tile_base * kBf16TileBytes)),
                        dst_addr + (s * kShardBytes),
                        kShardBytes);
                }
            } else {
                for (uint32_t k = 0U; k < KB; ++k) {
                    const uint32_t kt_idx = k_start + k;
                    const uint32_t sx = kt_idx / H_SHARD_WT;
                    const uint32_t local_tile = (local_y * H_SHARD_WT) + (kt_idx % H_SHARD_WT);
                    const uint32_t src_x = lookup_shard_xy<H_COL_X_OFFSET, 0U, H_GRID_W>(sx);
                    noc_async_read(
                        get_noc_addr(src_x, src_y, h_addr + (local_tile * kBf16TileBytes)),
                        dst_addr + (k * kBf16TileBytes),
                        kBf16TileBytes);
                }
            }
        } else {
            const auto h_acc = TensorAccessor(h_args, h_addr, kBf16TileBytes);
            read_h_block(h_acc, (g * KT) + k_start, KB, dst_addr, fast_live);
        }
    };

    const auto w_acc = TensorAccessor(w_args, w_addr, W_PAGE_BYTES);
    auto issue_odd_w_step = [&](uint32_t col, uint32_t local_s) {
        const uint32_t u = (NB == 1U) ? local_s : (local_s / NB);
        const uint32_t b = (NB == 1U) ? 0U : (local_s - (u * NB));
        const uint32_t slot = raw[group_of[u]];
        const uint32_t col_base = (slot * SLOT_PAGES) + (col * KT);
        const uint32_t rot = (bank_phase + u + 4U) % KB;
        cb_reserve_back(CB_W1, KB);
        issue_w_block<KB, FAST_DRAM_8B>(w_acc, w_addr, col_base + (b * KB), rot, get_write_ptr(CB_W1));
    };

    uint32_t global_step = 0U;
    for (uint32_t col_pass = 0; col_pass < MAX_COLS; ++col_pass) {
        const bool has_col = (col_pass < col_count);
        const uint32_t col = col_start + col_pass;
        if (steps_per_col > 0U) {
            DeviceZoneScopedN("bfp4_ed_mcast_h");
            if constexpr (USE_MCAST != 0U) {
                if (cid == 0U) {
                    cb_reserve_back(CB_H, KB);
                    if (global_step >= RING_H) {
                        noc_semaphore_inc(sender_ready, 1);
                    }
                    read_h_step(0U, cb_h_base + ((global_step % RING_H) * kBlockBytes));
                    noc_async_read_barrier();

                    for (uint32_t local_s = 0; local_s < steps_per_col; ++local_s, ++global_step) {
                        if (global_step == 0U) {
                            noc_semaphore_wait_min(ready, NUM_CORES);
                        } else if (global_step >= RING_H) {
                            noc_semaphore_wait_min(ready, (global_step - RING_H + 2U) * NUM_CORES);
                        }
                        const uint32_t cur_dst = cb_h_base + ((global_step % RING_H) * kBlockBytes);
                        *one = global_step + 1U;
                        const uint64_t mc_dst = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, cur_dst);
                        noc_async_write_multicast(cur_dst, mc_dst, kBlockBytes, NUM_CORES - 1U, true);
                        noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, NUM_CORES);

                        if (local_s + 1U < steps_per_col) {
                            cb_reserve_back(CB_H, 2U * KB);
                            if (global_step + 1U >= RING_H) {
                                noc_semaphore_inc(sender_ready, 1);
                            }
                            const uint32_t next_dst = cb_h_base + (((global_step + 1U) % RING_H) * kBlockBytes);
                            read_h_step(local_s + 1U, next_dst);
                        }
                        noc_async_write_barrier();
                        noc_semaphore_wait_min(valid, global_step + 1U);
                        cb_push_back(CB_H, KB);
                        if (local_s + 1U < steps_per_col) {
                            noc_async_read_barrier();
                        }
                    }
                } else {
                    // Non-sender cores (63/64): prefetch odd-u w_down on NOC_1 from t=0 while waiting for h multicast.
                    bool w_in_flight = false;
                    if (has_col && active > 1U) {
                        issue_odd_w_step(col, NB);  // u = 1, b = 0
                        w_in_flight = true;
                    }
                    for (uint32_t local_s = 0; local_s < steps_per_col; ++local_s, ++global_step) {
                        cb_reserve_back(CB_H, KB);
                        if (global_step >= RING_H) {
                            noc_semaphore_inc(sender_ready, 1);
                        }
                        noc_semaphore_wait_min(valid, global_step + 1U);
                        cb_push_back(CB_H, KB);
                        if (has_col && w_in_flight) {
                            const uint32_t u = (NB == 1U) ? local_s : (local_s / NB);
                            const uint32_t b = (NB == 1U) ? 0U : (local_s - (u * NB));
                            if constexpr (NB == 1U) {
                                // When NB == 1, finish & push the prefetched odd u on the preceding even local_s
                                // so the next odd u starts one full h-multicast step earlier.
                                if ((u & 1U) == 0U) {
                                    noc_async_read_barrier();
                                    cb_push_back(CB_W1, KB);
                                    w_in_flight = false;
                                    const uint32_t next_odd = u + 3U;
                                    if (next_odd < steps_per_col) {
                                        issue_odd_w_step(col, next_odd);
                                        w_in_flight = true;
                                    }
                                }
                            } else if ((u & 1U) != 0U) {
                                noc_async_read_barrier();
                                cb_push_back(CB_W1, KB);
                                w_in_flight = false;
                                // Prefetch next odd-u block if any.
                                const uint32_t next_s = (b + 1U < NB) ? (local_s + 1U) : ((u + 2U) * NB);
                                if (next_s < steps_per_col) {
                                    issue_odd_w_step(col, next_s);
                                    w_in_flight = true;
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint32_t local_s = 0; local_s < steps_per_col; ++local_s, ++global_step) {
                    cb_reserve_back(CB_H, KB);
                    read_h_step(local_s, get_write_ptr(CB_H));
                    bool issued_w = false;
                    if (has_col && cid != 0U) {
                        const uint32_t u = (NB == 1U) ? local_s : (local_s / NB);
                        if ((u & 1U) != 0U) {
                            issue_odd_w_step(col, local_s);
                            issued_w = true;
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_H, KB);
                    if (issued_w) {
                        cb_push_back(CB_W1, KB);
                    }
                }
            }
        }

        if (col_pass < col_count) {
            DeviceZoneScopedN("bfp4_ed_write_out");
            const uint32_t col = col_start + col_pass;
            cb_wait_front(CB_OUT, 1);
            const uint32_t src = get_read_ptr(CB_OUT);
            if constexpr (OUT_IS_L1_SHARDED != 0U) {
                const uint32_t shard_idx = col / L1_SHARD_TILES;
                const uint32_t local_tile = col % L1_SHARD_TILES;
                const uint32_t xy = lookup_shard_xy<SHARD_XY_OFFSET, 0U, NUM_SHARDS>(shard_idx);
                const uint32_t dx = xy >> 16U;
                const uint32_t dy = xy & 0xFFFFU;
                noc_async_write(src, get_noc_addr(dx, dy, out_addr + (local_tile * kFp32TileBytes)), kFp32TileBytes);
            } else {
                const auto out_acc = TensorAccessor(out_args, out_addr, kFp32TileBytes);
                noc_async_write_page(col, out_acc, src);
            }
            noc_async_write_barrier();
            cb_pop_front(CB_OUT, 1);
        }
    }

    if constexpr (USE_MCAST != 0U) {
        if (active > 0U) {
            if (cid == 0U) {
                noc_semaphore_set(ready, 0);
            }
            noc_semaphore_set(valid, 0);
        }
    }

    noc_async_atomic_barrier();
}
