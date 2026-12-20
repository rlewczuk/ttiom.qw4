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
constexpr uint16_t kPad = 0xFFFFU;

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

    constexpr auto h_args = TensorAccessorArgs<30>();
    constexpr auto idx_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t SHARD_XY_OFFSET = live_args.next_compile_time_args_offset();

    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t cid =
        (static_cast<uint32_t>(get_absolute_logical_y()) * RECT_W) + static_cast<uint32_t>(get_absolute_logical_x());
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
    const bool fast_live = (m_live >= 1U && m_live <= 4U);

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

    const auto h_acc = TensorAccessor(h_args, h_addr, kBf16TileBytes);
    constexpr uint32_t kBlockBytes = KB * kBf16TileBytes;
    const uint32_t cb_h_base = get_write_ptr(CB_H);

    // Signal once that all cores have entered the kernel and their RING_H cb_h slots are free.
    if constexpr (USE_MCAST != 0U) {
        if (active > 0U) {
            noc_semaphore_inc(sender_ready, 1);
        }
    }

    const uint32_t steps_per_col = active * NB;
    auto tile_base_of = [&](uint32_t local_s) -> uint32_t {
        const uint32_t u = (NB == 1U) ? local_s : (local_s / NB);
        const uint32_t b = (NB == 1U) ? 0U : (local_s - (u * NB));
        return (static_cast<uint32_t>(group_of[u]) * KT) + (b * KB);
    };

    uint32_t global_step = 0U;
    for (uint32_t col_pass = 0; col_pass < MAX_COLS; ++col_pass) {
        if (steps_per_col > 0U) {
            DeviceZoneScopedN("bfp4_ed_mcast_h");
            if constexpr (USE_MCAST != 0U) {
                if (cid == 0U) {
                    cb_reserve_back(CB_H, KB);
                    if (global_step >= RING_H) {
                        noc_semaphore_inc(sender_ready, 1);
                    }
                    read_h_block(
                        h_acc, tile_base_of(0U), KB, cb_h_base + ((global_step % RING_H) * kBlockBytes), fast_live);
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
                        noc_async_write_multicast_loopback_src(cur_dst, mc_dst, kBlockBytes, NUM_CORES, true);
                        noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, NUM_CORES);

                        if (local_s + 1U < steps_per_col) {
                            cb_reserve_back(CB_H, 2U * KB);
                            if (global_step + 1U >= RING_H) {
                                noc_semaphore_inc(sender_ready, 1);
                            }
                            const uint32_t next_dst = cb_h_base + (((global_step + 1U) % RING_H) * kBlockBytes);
                            read_h_block(h_acc, tile_base_of(local_s + 1U), KB, next_dst, fast_live);
                        }
                        noc_async_write_barrier();
                        noc_semaphore_wait_min(valid, global_step + 1U);
                        cb_push_back(CB_H, KB);
                        if (local_s + 1U < steps_per_col) {
                            noc_async_read_barrier();
                        }
                    }
                } else {
                    for (uint32_t local_s = 0; local_s < steps_per_col; ++local_s, ++global_step) {
                        cb_reserve_back(CB_H, KB);
                        if (global_step >= RING_H) {
                            noc_semaphore_inc(sender_ready, 1);
                        }
                        noc_semaphore_wait_min(valid, global_step + 1U);
                        cb_push_back(CB_H, KB);
                    }
                }
            } else {
                for (uint32_t local_s = 0; local_s < steps_per_col; ++local_s, ++global_step) {
                    cb_reserve_back(CB_H, KB);
                    read_h_block(h_acc, tile_base_of(local_s), KB, get_write_ptr(CB_H), fast_live);
                    noc_async_read_barrier();
                    cb_push_back(CB_H, KB);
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
