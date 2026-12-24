// SPDX-License-Identifier: Apache-2.0
//
// Ported/adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4/port/bsfp4/kernels/emm4_dm.cpp
// (commit cf231d1652151cb8c67df40687ffa24e0b219320, Apache-2.0): doubling zero-fill + group-split
// activation builder (adapted to 32-element MXFP4 blocks and multi-row caching/chunking) and plain
// noc_async_read_barrier() (avoiding noc_async_read_barrier_with_trid).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCodedPageBytes = 1088U;
constexpr uint32_t kCodeTileBytes = 512U;
constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kFp32FaceBytes = 1024U;
constexpr uint32_t kFp32RowBytes = 64U;
constexpr uint16_t kPad = 0xFFFFU;

template <uint32_t Base, uint32_t Idx, uint32_t NumShards, uint32_t TilesPerShard>
inline void issue_l1_x_reads(uint32_t x_addr, uint32_t x_base) {
    if constexpr (Idx < NumShards) {
        constexpr uint32_t xy = get_compile_time_arg_val(Base + Idx);
        constexpr uint32_t sx = xy >> 16U;
        constexpr uint32_t sy = xy & 0xFFFFU;
        constexpr uint32_t shard_bytes = TilesPerShard * kBf16TileBytes;
        noc_async_read(get_noc_addr(sx, sy, x_addr), x_base + (Idx * shard_bytes), shard_bytes);
        issue_l1_x_reads<Base, Idx + 1U, NumShards, TilesPerShard>(x_addr, x_base);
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

inline uint32_t dec_nonzero_bytes(uint32_t w) {
    uint32_t nz = w | (w >> 4U);
    nz |= nz >> 2U;
    nz |= nz >> 1U;
    return w - (nz & 0x01010101U);
}

inline void store_e8m0_quad(uint32_t* dst, uint32_t wa, uint32_t wb) {
    const uint32_t da = dec_nonzero_bytes(wa);
    const uint32_t db = dec_nonzero_bytes(wb);
    dst[0] = ((da & 0xFFU) << 7U) | ((db & 0xFFU) << 23U);
    dst[8] = ((da & 0xFF00U) >> 1U) | ((db & 0xFF00U) << 15U);
    dst[16] = ((da & 0xFF0000U) >> 9U) | ((db & 0xFF0000U) << 7U);
    dst[24] = ((da >> 24U) << 7U) | ((db >> 24U) << 23U);
}

inline void unpack_coded_scales(uint32_t stg_base, uint32_t s_base, uint32_t kp_base, uint32_t pb) {
    for (uint32_t p = 0U; p < pb; ++p) {
        const uint32_t kp_idx = kp_base + p;
        const uint32_t o = kp_idx >> 4U;
        const uint32_t lp = kp_idx & 15U;
        const uint32_t fh = lp >> 3U;
        const uint32_t fc_pair = lp & 7U;

        const volatile tt_l1_ptr uint32_t* eA =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(stg_base + (p * kCodedPageBytes) + 512U);
        const volatile tt_l1_ptr uint32_t* eB = eA + 8U;

        uint32_t* st_top = reinterpret_cast<uint32_t*>(s_base + (o * kBf16TileBytes)) + (fh * 128U) + fc_pair;
        uint32_t* st_bot = reinterpret_cast<uint32_t*>(s_base + (o * kBf16TileBytes)) + ((2U + fh) * 128U) + fc_pair;
#pragma GCC unroll 4
        for (uint32_t q = 0U; q < 4U; ++q) {
            store_e8m0_quad(st_top + (q * 32U), eA[q], eB[q]);
            store_e8m0_quad(st_bot + (q * 32U), eA[4U + q], eB[4U + q]);
        }
    }
}

inline void zero_trailing_scales(uint32_t s_base, uint32_t nso, uint32_t kp_rem) {
    uint32_t* st = reinterpret_cast<uint32_t*>(s_base + ((nso - 1U) * kBf16TileBytes));
    for (uint32_t lp = kp_rem; lp < 16U; ++lp) {
        const uint32_t fh = lp >> 3U;
        const uint32_t fc_pair = lp & 7U;
        uint32_t* st_top = st + (fh * 128U) + fc_pair;
        uint32_t* st_bot = st + ((2U + fh) * 128U) + fc_pair;
#pragma GCC unroll 16
        for (uint32_t n = 0U; n < 16U; ++n) {
            st_top[n * 8U] = 0U;
            st_bot[n * 8U] = 0U;
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_A = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(2);
    constexpr uint32_t CB_S_UP = get_compile_time_arg_val(3);
    constexpr uint32_t CB_WGT_TILE = get_compile_time_arg_val(4);
    constexpr uint32_t CB_META = get_compile_time_arg_val(5);
    constexpr uint32_t CB_IDX_W = get_compile_time_arg_val(6);
    constexpr uint32_t CB_WGT_RAW = get_compile_time_arg_val(7);
    constexpr uint32_t CB_ZERO = get_compile_time_arg_val(8);
    constexpr uint32_t CB_STG_UP = get_compile_time_arg_val(9);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(10);
    constexpr uint32_t G = get_compile_time_arg_val(11);
    constexpr uint32_t KT = get_compile_time_arg_val(12);
    constexpr uint32_t KP = get_compile_time_arg_val(13);
    constexpr uint32_t NT = get_compile_time_arg_val(14);
    constexpr uint32_t PB = get_compile_time_arg_val(15);
    constexpr uint32_t NB = get_compile_time_arg_val(16);
    constexpr uint32_t NSO = get_compile_time_arg_val(17);
    constexpr uint32_t A_SLOTS = get_compile_time_arg_val(18);
    constexpr uint32_t BANKS = get_compile_time_arg_val(19);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(20);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(21);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(22);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(23);
    constexpr uint32_t STG_BLOCK_BYTES = get_compile_time_arg_val(24);
    constexpr uint32_t CB_OUT_TILES = get_compile_time_arg_val(25);
    constexpr uint32_t CFG_M_LIVE = get_compile_time_arg_val(26);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(27);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(28);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(29);
    constexpr uint32_t X_IS_L1_SHARDED = get_compile_time_arg_val(30);
    constexpr uint32_t X_TILES_PER_SHARD = get_compile_time_arg_val(31);
    constexpr uint32_t USE_MCAST = get_compile_time_arg_val(32);
    constexpr uint32_t SENDER_XY = get_compile_time_arg_val(33);
    constexpr uint32_t MCAST_START_XY = get_compile_time_arg_val(34);
    constexpr uint32_t MCAST_END_XY = get_compile_time_arg_val(35);
    constexpr uint32_t SEM_READY = get_compile_time_arg_val(36);
    constexpr uint32_t SEM_VALID = get_compile_time_arg_val(37);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(38);

    constexpr auto x_args = TensorAccessorArgs<39>();
    constexpr auto w_up_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<w_up_args.next_compile_time_args_offset()>();
    constexpr auto wgt_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_h_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<out_h_args.next_compile_time_args_offset()>();
    constexpr uint32_t X_SHARD_XY_OFFSET = live_args.next_compile_time_args_offset();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t wgt_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_h_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t cid =
        static_cast<uint32_t>(get_absolute_logical_y()) * RECT_W + static_cast<uint32_t>(get_absolute_logical_x());

    const auto w_up_acc = TensorAccessor(w_up_args, w_up_addr, kCodedPageBytes);
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const auto wgt_acc = TensorAccessor(wgt_args, wgt_addr, kFp32TileBytes);
    const auto out_h_acc = TensorAccessor(out_h_args, out_h_addr, kBf16TileBytes);

    // 1. Read idx (and optional live_rows_table overlapped) into CB_IDX_W scratch.
    const uint32_t idx_base = get_write_ptr(CB_IDX_W);
    const uint32_t live_scratch = idx_base + (3U * IDX_PAGE_BYTES);
    noc_async_read(idx_acc.get_noc_addr(0), idx_base, IDX_PAGE_BYTES);
    if constexpr (HAS_LIVE_ROWS != 0U) {
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        constexpr uint32_t kLiveReadBytes = (LIVE_IS_DRAM != 0U) ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), live_scratch, kLiveReadBytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t m_live = CFG_M_LIVE;
    if constexpr (HAS_LIVE_ROWS != 0U) {
        const uint32_t v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_scratch)[0];
        m_live = (v >= 1U && v <= 32U) ? v : 32U;
    }
    const bool fast_live = (m_live >= 1U && m_live <= 4U);
    const bool cached_a = (m_live <= A_SLOTS);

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

    const uint32_t x_base = get_write_ptr(CB_X);
    const uint32_t wgt_raw_base = get_write_ptr(CB_WGT_RAW);
    volatile tt_l1_ptr uint32_t* wgt_raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wgt_raw_base);
    const uint32_t stg0 = get_write_ptr(CB_STG_UP);
    const uint32_t stg1 = stg0 + STG_BLOCK_BYTES;

    auto issue_w_up_block = [&](uint32_t col_base, uint32_t b, uint32_t stg_ptr) {
        const uint32_t block_page = col_base + (b * PB);
        const uint32_t rot = ((cid + b + (BANKS >> 1U)) % BANKS) % PB;
        for (uint32_t j = 0U; j < PB; ++j) {
            const uint32_t p_local = (j + rot < PB) ? (j + rot) : (j + rot - PB);
            noc_async_read(
                w_up_acc.get_noc_addr(block_page + p_local), stg_ptr + (p_local * kCodedPageBytes), kCodedPageBytes);
        }
    };

    bool prefetched_first_w_up = false;

    // 2. Read & multicast full-tile x and compact group_weights when active > 0.
    if (active > 0U) {
        DeviceZoneScopedN("mxfp4_gu_x_mcast");
        constexpr uint32_t kXXferBytes = KT * kBf16TileBytes;
        const uint32_t wgt_xfer_bytes = fast_live ? (((active * 16U) + 63U) & ~63U) : (active * 128U);

        auto read_x_and_wgt_local = [&](bool prefetch_now) {
            if (prefetch_now && count > 0U && cached_a) {
                const uint32_t slot0 = raw_idx[group_of[start / NT]];
                issue_w_up_block((slot0 * SLOT_PAGES) + ((start % NT) * KP), 0U, stg0);
                prefetched_first_w_up = true;
            }

            if constexpr (X_IS_L1_SHARDED != 0U) {
                constexpr uint32_t kNumShards = KT / X_TILES_PER_SHARD;
                issue_l1_x_reads<X_SHARD_XY_OFFSET, 0U, kNumShards, X_TILES_PER_SHARD>(x_addr, x_base);
            } else {
                const auto x_acc = TensorAccessor(x_args, x_addr, kBf16TileBytes);
                for (uint32_t k = 0U; k < KT; ++k) {
                    noc_async_read_page(k, x_acc, x_base + (k * kBf16TileBytes));
                }
            }

            const uint32_t wgt_scratch = get_write_ptr(CB_WGT_TILE);
            volatile tt_l1_ptr uint32_t* scratch_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wgt_scratch);

            if (fast_live) {
                const uint32_t wgt_read_bytes = m_live * kFp32RowBytes;
                for (uint32_t u0 = 0U; u0 < active; u0 += 32U) {
                    const uint32_t batch = (active - u0 < 32U) ? (active - u0) : 32U;
                    for (uint32_t j = 0U; j < batch; ++j) {
                        const uint32_t g = group_of[u0 + j];
                        noc_async_read(wgt_acc.get_noc_addr(g), wgt_scratch + (j * 256U), wgt_read_bytes);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    for (uint32_t j = 0U; j < batch; ++j) {
                        const uint32_t u = u0 + j;
                        const uint32_t s_off = j * 64U;
                        for (uint32_t r = 0U; r < 4U; ++r) {
                            wgt_raw[(u * 4U) + r] = (r < m_live) ? scratch_u32[s_off + (r * 16U)] : 0U;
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
                    invalidate_l1_cache();
                    for (uint32_t j = 0U; j < batch; ++j) {
                        const uint32_t u = u0 + j;
                        const uint32_t s_off = j * 512U;
                        for (uint32_t r = 0U; r < 16U; ++r) {
                            wgt_raw[(u * 32U) + r] = (r < m_live) ? scratch_u32[s_off + (r * 16U)] : 0U;
                        }
                        for (uint32_t r = 16U; r < 32U; ++r) {
                            wgt_raw[(u * 32U) + r] = (r < m_live) ? scratch_u32[s_off + 256U + ((r - 16U) * 16U)] : 0U;
                        }
                    }
                }
            }
            asm volatile("" ::: "memory");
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
                // Keep w_up DRAM read off cid == 0's critical x/wgt multicast barrier; issue it right after mcast.
                read_x_and_wgt_local(false);
                noc_semaphore_wait(ready, NUM_CORES);
                noc_semaphore_set(ready, 0U);

                const uint32_t mc_x0 = MCAST_START_XY >> 16U;
                const uint32_t mc_y0 = MCAST_START_XY & 0xFFFFU;
                const uint32_t mc_x1 = MCAST_END_XY >> 16U;
                const uint32_t mc_y1 = MCAST_END_XY & 0xFFFFU;
                const uint64_t mc_x = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, x_base);
                const uint64_t mc_wgt = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wgt_raw_base);
                const uint64_t mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

                noc_async_write_multicast_loopback_src(x_base, mc_x, kXXferBytes, NUM_CORES, true);
                noc_async_write_multicast_loopback_src(wgt_raw_base, mc_wgt, wgt_xfer_bytes, NUM_CORES, true);
                noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, NUM_CORES);
                if (count > 0U && cached_a) {
                    const uint32_t slot0 = raw_idx[group_of[start / NT]];
                    issue_w_up_block((slot0 * SLOT_PAGES) + ((start % NT) * KP), 0U, stg0);
                    prefetched_first_w_up = true;
                }
                noc_async_write_barrier();
            } else if (count > 0U && cached_a) {
                const uint32_t slot0 = raw_idx[group_of[start / NT]];
                issue_w_up_block((slot0 * SLOT_PAGES) + ((start % NT) * KP), 0U, stg0);
                prefetched_first_w_up = true;
            }
            noc_semaphore_wait(valid, 1U);
        } else {
            read_x_and_wgt_local(true);
        }
        invalidate_l1_cache();
    }

    // 3. Notify TRISC of {active, m_live, count} immediately so TRISC can decode item 0 w_gate
    //    while BRISC builds cb_a and writes any pad tiles.
    cb_reserve_back(CB_META, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
    meta[0] = active;
    meta[1] = m_live;
    meta[2] = count;
    asm volatile("" ::: "memory");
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
                noc_async_write_page((pg * NT) + pc, out_h_acc, zero_base);
            }
            wrote_any = true;
        }
    }

    if (active == 0U || count == 0U) {
        if (wrote_any) {
            noc_async_write_barrier();
        }
        if constexpr (USE_MCAST != 0U && NUM_CORES > 1U) {
            if (active > 0U) {
                noc_async_atomic_barrier();
            }
        }
        return;
    }

    // 5. Build group-split activation tiles into CB_A (using local L1 noc_async_write doubling zero-fill
    //    so prefetched w_up DRAM reads stay in flight, followed by RV32 active half-row scatter).
    auto build_cb_a = [&](uint32_t r_start, uint32_t n_rows, uint32_t cb_tiles) {
        cb_reserve_back(CB_A, cb_tiles);
        const uint32_t a_base = get_write_ptr(CB_A);
        const uint32_t n_tiles = n_rows * KT;
        for (uint32_t z = 0U; z < kBf16TileBytes; z += 512U) {
            noc_async_write(MEM_ZEROS_BASE, get_noc_addr(a_base + z), 512U);
        }
        noc_async_write_barrier();
        for (uint32_t done = 1U; done < n_tiles;) {
            const uint32_t step = (done < n_tiles - done) ? done : (n_tiles - done);
            noc_async_write(a_base, get_noc_addr(a_base + (done * kBf16TileBytes)), step * kBf16TileBytes);
            noc_async_write_barrier();
            done += step;
        }
        for (uint32_t dr = 0U; dr < n_rows; ++dr) {
            const uint32_t r = r_start + dr;
            const uint32_t src_row_off = ((r >> 4U) * 1024U) + ((r & 15U) * 32U);
            const uint32_t dst_row_base = a_base + (dr * KT * kBf16TileBytes);
            for (uint32_t k = 0U; k < KT; ++k) {
                const uint32_t u = k & 31U;
                const uint32_t dst_off = ((u >> 4U) * 1024U) + ((u & 15U) * 32U);
                const volatile tt_l1_ptr uint32_t* sx0 =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(x_base + (k * kBf16TileBytes) + src_row_off);
                const volatile tt_l1_ptr uint32_t* sx1 = sx0 + 128U;
                uint32_t* da0 = reinterpret_cast<uint32_t*>(dst_row_base + (k * kBf16TileBytes) + dst_off);
                uint32_t* da1 = da0 + 128U;
#pragma GCC unroll 8
                for (uint32_t w = 0U; w < 8U; ++w) {
                    da0[w] = sx0[w];
                    da1[w] = sx1[w];
                }
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(CB_A, cb_tiles);
    };

    if (cached_a) {
        DeviceZoneScopedN("mxfp4_gu_build_a");
        build_cb_a(0U, m_live, m_live * KT);
    }

    // 6. Stream w_up + S^T, push cb_wgt_tile, feed chunked cb_a if m_live > A_SLOTS, and drain cb_out.
    DeviceZoneScopedN("mxfp4_gu_wup_out");
    uint32_t out_drained = 0U;
    auto drain_one = [&]() {
        const uint32_t d_it = start + out_drained;
        const uint32_t d_g = group_of[d_it / NT];
        const uint32_t d_c = d_it % NT;
        cb_wait_front(CB_OUT, 1);
        noc_async_write_page((d_g * NT) + d_c, out_h_acc, get_read_ptr(CB_OUT));
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, 1);
        ++out_drained;
        wrote_any = true;
    };
    auto drain_ready = [&]() {
        while (out_drained < count && cb_pages_available_at_front(CB_OUT, 1)) {
            drain_one();
        }
    };

    auto col_base_of = [&](uint32_t item_idx) -> uint32_t {
        const uint32_t it = start + item_idx;
        const uint32_t u = it / NT;
        const uint32_t c = it % NT;
        return (raw_idx[group_of[u]] * SLOT_PAGES) + (c * KP);
    };

    uint32_t blk_slot = 0U;
    bool next_item_prefetched = prefetched_first_w_up;

    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t it = start + i;
        const uint32_t u = it / NT;
        const uint32_t col_base = col_base_of(i);

        drain_ready();
        if ((i - out_drained) >= CB_OUT_TILES) {
            drain_one();
        }

        // Chunked fallback (m_live > A_SLOTS): feed all CB_A chunks for gate before streaming w_up.
        if (!cached_a) {
            for (uint32_t r0 = 0U; r0 < m_live; r0 += A_SLOTS) {
                const uint32_t n_rows = (m_live - r0 < A_SLOTS) ? (m_live - r0) : A_SLOTS;
                build_cb_a(r0, n_rows, A_SLOTS * KT);
            }
        }

        // Push 1-tile routing weight into cb_wgt_tile (Face 0 for fast_live, Face 0 & Face 2 otherwise).
        cb_reserve_back(CB_WGT_TILE, 1);
        uint32_t* wtile = reinterpret_cast<uint32_t*>(get_write_ptr(CB_WGT_TILE));
        if (fast_live) {
            for (uint32_t r = 0U; r < 4U; ++r) {
                fill_row16(wtile + (r * 16U), wgt_raw[(u * 4U) + r]);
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

        // Stream w_up Coded Form pages with +BANKS/2 stagger relative to NCRISC and unpack BF16 S^T.
        cb_reserve_back(CB_S_UP, NSO);
        const uint32_t s_base = get_write_ptr(CB_S_UP);

        if (!next_item_prefetched) {
            issue_w_up_block(col_base, 0U, ((blk_slot & 1U) == 0U) ? stg0 : stg1);
        }
        next_item_prefetched = false;
        for (uint32_t b = 0U; b < NB; ++b) {
            const uint32_t cur_stg = ((blk_slot & 1U) == 0U) ? stg0 : stg1;
            const uint32_t nxt_stg = ((blk_slot & 1U) == 0U) ? stg1 : stg0;
            noc_async_read_barrier();
            invalidate_l1_cache();
            if (b + 1U < NB) {
                issue_w_up_block(col_base, b + 1U, nxt_stg);
            } else if (i + 1U < count) {
                issue_w_up_block(col_base_of(i + 1U), 0U, nxt_stg);
                next_item_prefetched = true;
            }
            ++blk_slot;

            cb_reserve_back(CB_W_UP, 2U * PB);
            const uint32_t w_dst = get_write_ptr(CB_W_UP);
            for (uint32_t p = 0U; p < PB; ++p) {
                const uint32_t src_p = cur_stg + (p * kCodedPageBytes);
                const uint32_t dst_p = w_dst + (p * 2U * kCodeTileBytes);
                noc_async_write(src_p, get_noc_addr(dst_p), kCodeTileBytes);
                noc_async_write(src_p + 576U, get_noc_addr(dst_p + kCodeTileBytes), kCodeTileBytes);
            }
            unpack_coded_scales(cur_stg, s_base, b * PB, PB);
            noc_async_write_barrier();
            cb_push_back(CB_W_UP, 2U * PB);
            drain_ready();
        }
        if constexpr ((KP & 15U) != 0U) {
            zero_trailing_scales(s_base, NSO, KP & 15U);
        }
        asm volatile("" ::: "memory");
        cb_push_back(CB_S_UP, NSO);

        // Chunked fallback (m_live > A_SLOTS): feed all CB_A chunks for up after w_up decode completes.
        if (!cached_a) {
            for (uint32_t r0 = 0U; r0 < m_live; r0 += A_SLOTS) {
                const uint32_t n_rows = (m_live - r0 < A_SLOTS) ? (m_live - r0) : A_SLOTS;
                build_cb_a(r0, n_rows, A_SLOTS * KT);
            }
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
