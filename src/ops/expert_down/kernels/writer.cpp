// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/bsfp4/kernels/emm4_dm.cpp (Apache-2.0).
//
// expert_down writer (BRISC, NOC_1): reads idx and optional live_rows_table, pushes {active, m_live} to TRISC,
// zeroes cb_a once at kernel start (preventing stale-L1 bugs on fresh-L1 partial calls), pipelines h[grp] DRAM
// reads with 2-level NOC_1 fanout across non-rectangular Spread10 workers (dynamic compact ring up to 32 slots
// when m_live <= 4, half-ring backpressure), builds PK=2 group-split activation tiles in cb_a, and writes final
// FP32 outputs directly to Direct16c L1 shard cores or DRAM interleaved.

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

inline void zero_cb_tiles(uint32_t base_addr, uint32_t num_tiles) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0U; z < kBf16TileBytes; z += 512U) {
        noc_async_read(zeros, base_addr + z, 512U);
    }
    noc_async_read_barrier();
    for (uint32_t done = 1U; done < num_tiles;) {
        const uint32_t n = (done < num_tiles - done) ? done : (num_tiles - done);
        noc_async_read(get_noc_addr(base_addr), base_addr + (done * kBf16TileBytes), n * kBf16TileBytes);
        noc_async_read_barrier();
        done += n;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_A = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t CB_H_STG = get_compile_time_arg_val(2);
    constexpr uint32_t CB_IDX_W = get_compile_time_arg_val(3);
    constexpr uint32_t CB_META = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t KT = get_compile_time_arg_val(6);
    [[maybe_unused]] constexpr uint32_t NT = get_compile_time_arg_val(7);
    constexpr uint32_t KB = get_compile_time_arg_val(8);
    constexpr uint32_t NSO = get_compile_time_arg_val(9);
    constexpr uint32_t RING_A = get_compile_time_arg_val(10);
    constexpr uint32_t RING_H = get_compile_time_arg_val(11);
    static_assert(RING_H >= 2U && (RING_H % 2U) == 0U, "expert_down writer requires even RING_H >= 2");
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(12);
    constexpr uint32_t MAX_COLS = get_compile_time_arg_val(13);
    constexpr uint32_t DEFAULT_M_LIVE = get_compile_time_arg_val(14);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(15);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(16);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(17);
    constexpr uint32_t ROOT_PHYS_X = get_compile_time_arg_val(18);
    constexpr uint32_t ROOT_PHYS_Y = get_compile_time_arg_val(19);
    constexpr uint32_t SEM_READY_0 = get_compile_time_arg_val(20);
    constexpr uint32_t SEM_READY_1 = get_compile_time_arg_val(21);
    constexpr uint32_t SEM_VALID = get_compile_time_arg_val(22);
    constexpr uint32_t OUT_IS_L1_SHARDED = get_compile_time_arg_val(23);
    constexpr uint32_t L1_SHARD_TILES = get_compile_time_arg_val(24);
    constexpr uint32_t NUM_SHARDS = get_compile_time_arg_val(25);

    constexpr auto h_args = TensorAccessorArgs<26>();
    constexpr auto idx_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t SHARD_XY_OFFSET = live_args.next_compile_time_args_offset();

    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t col_count = get_arg_val<uint32_t>(2);
    const uint32_t n_dsts = get_arg_val<uint32_t>(3);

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
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint16_t* raw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
    volatile tt_l1_ptr uint16_t* group_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + RAW_ALIGNED);

    uint32_t active = 0U;
    for (uint32_t g = 0U; g < G; ++g) {
        if (raw[g] != kPad) {
            group_of[active++] = static_cast<uint16_t>(g);
        }
    }

    uint32_t m_live = DEFAULT_M_LIVE;
    if constexpr (HAS_LIVE_ROWS != 0U) {
        m_live = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(live_scratch);
        if (m_live == 0U) {
            m_live = 1U;
        } else if (m_live > 32U) {
            m_live = 32U;
        }
    }

    if (col_count > 0U) {
        cb_reserve_back(CB_META, 1);
        volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
        meta[0] = active;
        meta[1] = m_live;
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_META, 1);
    }

    // Zero the entire cb_a ring once at kernel start so untouched rows in PK=2 group-split tiles are always +0.0f.
    if (active > 0U && col_count > 0U) {
        DeviceZoneScopedN("ed_zero_a");
        zero_cb_tiles(get_write_ptr(CB_A), RING_A * KB);
    }

    const uint32_t ready0_addr = get_semaphore(SEM_READY_0);
    const uint32_t ready1_addr = get_semaphore(SEM_READY_1);
    const uint32_t valid_addr = get_semaphore(SEM_VALID);
    volatile tt_l1_ptr uint32_t* ready0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready0_addr);
    volatile tt_l1_ptr uint32_t* ready1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready1_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t root_ready0 = get_noc_addr(ROOT_PHYS_X, ROOT_PHYS_Y, ready0_addr);
    const uint64_t root_ready1 = get_noc_addr(ROOT_PHYS_X, ROOT_PHYS_Y, ready1_addr);

    const auto h_acc = TensorAccessor(h_args, h_addr, kBf16TileBytes);
    const uint32_t h_stg_base = get_write_ptr(CB_H_STG);
    constexpr uint32_t H_STG_TOTAL_BYTES = RING_H * KB * kBf16TileBytes;

    const bool fast_live = (m_live >= 1U && m_live <= 4U);
    const uint32_t live_bytes = m_live * 32U;
    const uint32_t face_stride = (live_bytes + 63U) & ~63U;
    const uint32_t compact_tile = 2U * face_stride;
    const uint32_t slot_bytes = fast_live ? (KB * compact_tile) : (KB * kBf16TileBytes);
    // Pack as many compact slots as fit in cb_h_stg (e.g. 32 slots for m_live<=2, 16 for m_live<=4, 2 for full).
    const uint32_t ring_h_eff = H_STG_TOTAL_BYTES / slot_bytes;
    const uint32_t h_half = ring_h_eff >> 1U;
    const uint32_t n_passes = (m_live + 1U) >> 1U;
    const uint32_t steps_per_col = active * NSO;
    const uint32_t total_steps = MAX_COLS * steps_per_col;

    auto issue_h_read = [&](uint32_t s_idx) {
        const uint32_t in_col = s_idx % steps_per_col;
        const uint32_t u = (NSO == 1U) ? in_col : (in_col / NSO);
        const uint32_t o = (NSO == 1U) ? 0U : (in_col - (u * NSO));
        const uint32_t grp = group_of[u];
        const uint32_t k0 = 16U * o;
        const uint32_t nk = (KT - k0 < 16U) ? (KT - k0) : 16U;
        const uint32_t slot = s_idx % ring_h_eff;
        const uint32_t dst_addr = h_stg_base + (slot * slot_bytes);
        if constexpr (NUM_CORES > 1U) {
            if (s_idx >= ring_h_eff) {
                if (slot == 0U) {
                    const uint32_t wrap = s_idx / ring_h_eff;
                    noc_semaphore_wait_min(ready0, wrap * h_half * (NUM_CORES - 1U));
                } else if (slot == h_half) {
                    const uint32_t wrap = s_idx / ring_h_eff;
                    noc_semaphore_wait_min(ready1, wrap * h_half * (NUM_CORES - 1U));
                }
            }
        }
        const uint32_t tile_base = (grp * KT) + k0;
        if (fast_live) {
            for (uint32_t t = 0U; t < nk; ++t) {
                const uint64_t tile_noc = h_acc.get_noc_addr(tile_base + t);
                const uint32_t dst = dst_addr + (t * compact_tile);
                noc_async_read(tile_noc, dst, face_stride);
                noc_async_read(tile_noc + 512U, dst + face_stride, face_stride);
            }
        } else {
            for (uint32_t t = 0U; t < nk; ++t) {
                noc_async_read_page(tile_base + t, h_acc, dst_addr + (t * kBf16TileBytes));
            }
        }
    };

    // Prefetch step 0 on root so DRAM read overlaps with downstream setup.
    if (cid == 0U && total_steps > 0U) {
        issue_h_read(0U);
    }

    uint32_t step = 0U;
    for (uint32_t col_pass = 0U; col_pass < MAX_COLS; ++col_pass) {
        if (active > 0U) {
            DeviceZoneScopedN("ed_fanout_build_a");
            for (uint32_t u = 0U; u < active; ++u) {
                for (uint32_t o = 0U; o < NSO; ++o, ++step) {
                    const uint32_t k0 = 16U * o;
                    const uint32_t nk = (KT - k0 < 16U) ? (KT - k0) : 16U;
                    const uint32_t xfer_bytes = fast_live ? (nk * compact_tile) : (nk * kBf16TileBytes);
                    const uint32_t slot = step % ring_h_eff;
                    const uint32_t slot_addr = h_stg_base + (slot * slot_bytes);

                    if (cid == 0U) {
                        noc_async_read_barrier();
                        // Immediately launch fanout writes for current step; overlap step+1 DRAM read before waiting.
                        for (uint32_t i = 0U; i < n_dsts; ++i) {
                            const uint32_t xy = get_arg_val<uint32_t>(4U + i);
                            const uint32_t dx = xy >> 16U;
                            const uint32_t dy = xy & 0xFFFFU;
                            noc_async_write(slot_addr, get_noc_addr(dx, dy, slot_addr), xfer_bytes);
                            noc_semaphore_inc(get_noc_addr(dx, dy, valid_addr), 1);
                        }
                        if (step + 1U < total_steps) {
                            issue_h_read(step + 1U);
                        }
                        if (n_dsts > 0U) {
                            noc_async_write_barrier();
                        }
                    } else {
                        noc_semaphore_wait_min(valid, step + 1U);
                        if (n_dsts > 0U) {
                            for (uint32_t i = 0U; i < n_dsts; ++i) {
                                const uint32_t xy = get_arg_val<uint32_t>(4U + i);
                                const uint32_t dx = xy >> 16U;
                                const uint32_t dy = xy & 0xFFFFU;
                                noc_async_write(slot_addr, get_noc_addr(dx, dy, slot_addr), xfer_bytes);
                                noc_semaphore_inc(get_noc_addr(dx, dy, valid_addr), 1);
                            }
                            noc_async_write_barrier();
                        }
                    }

                    if (col_pass < col_count) {
                        // Local L1->L1 32 B row scatter via cached-state NOC_1 writes (zero RV32 D-cache traffic).
                        noc_async_write_one_packet_set_state(get_noc_addr(0), 32U);
                        for (uint32_t p = 0U; p < n_passes; ++p) {
                            const uint32_t r0 = 2U * p;
                            const uint32_t r1 = r0 + 1U;
                            const bool has_r1 = (r1 < m_live);

                            cb_reserve_back(CB_A, KB);
                            const uint32_t a_wr = get_write_ptr(CB_A);
                            for (uint32_t t = 0U; t < nk; ++t) {
                                const uint32_t dst_tile = a_wr + (t * kBf16TileBytes);
                                const uint32_t row_off = t * 32U;
                                if (fast_live) {
                                    const uint32_t src_tile = slot_addr + (t * compact_tile);
                                    noc_async_write_one_packet_with_state(src_tile + (r0 * 32U), dst_tile + row_off);
                                    noc_async_write_one_packet_with_state(
                                        src_tile + face_stride + (r0 * 32U), dst_tile + 512U + row_off);
                                    if (has_r1) {
                                        noc_async_write_one_packet_with_state(
                                            src_tile + (r1 * 32U), dst_tile + 1024U + row_off);
                                        noc_async_write_one_packet_with_state(
                                            src_tile + face_stride + (r1 * 32U), dst_tile + 1536U + row_off);
                                    } else if (m_live > 1U) {
                                        noc_async_write_one_packet_with_state(
                                            MEM_ZEROS_BASE, dst_tile + 1024U + row_off);
                                        noc_async_write_one_packet_with_state(
                                            MEM_ZEROS_BASE, dst_tile + 1536U + row_off);
                                    }
                                } else {
                                    const uint32_t src_tile = slot_addr + (t * kBf16TileBytes);
                                    const uint32_t r0_fb = (r0 >= 16U) ? 1024U : 0U;
                                    const uint32_t r0_off = r0_fb + ((r0 & 15U) * 32U);
                                    noc_async_write_one_packet_with_state(src_tile + r0_off, dst_tile + row_off);
                                    noc_async_write_one_packet_with_state(
                                        src_tile + r0_off + 512U, dst_tile + 512U + row_off);
                                    if (has_r1) {
                                        const uint32_t r1_fb = (r1 >= 16U) ? 1024U : 0U;
                                        const uint32_t r1_off = r1_fb + ((r1 & 15U) * 32U);
                                        noc_async_write_one_packet_with_state(
                                            src_tile + r1_off, dst_tile + 1024U + row_off);
                                        noc_async_write_one_packet_with_state(
                                            src_tile + r1_off + 512U, dst_tile + 1536U + row_off);
                                    } else {
                                        noc_async_write_one_packet_with_state(
                                            MEM_ZEROS_BASE, dst_tile + 1024U + row_off);
                                        noc_async_write_one_packet_with_state(
                                            MEM_ZEROS_BASE, dst_tile + 1536U + row_off);
                                    }
                                }
                            }
                            noc_async_write_barrier();
                            cb_push_back(CB_A, KB);
                        }
                    }

                    if (cid > 0U) {
                        if (step + 1U == total_steps) {
                            noc_semaphore_set(valid, 0);
                        }
                        const bool in_half0 = (slot < h_half);
                        noc_semaphore_inc(in_half0 ? root_ready0 : root_ready1, 1);
                    }
                }
            }
        }

        if (col_pass < col_count) {
            DeviceZoneScopedN("ed_write_out");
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

    if constexpr (NUM_CORES > 1U) {
        if (active > 0U && cid == 0U) {
            const uint32_t fw = total_steps / ring_h_eff;
            const uint32_t rem = total_steps - (fw * ring_h_eff);
            const uint32_t count0 = (fw * h_half) + ((rem < h_half) ? rem : h_half);
            const uint32_t count1 = (fw * h_half) + ((rem > h_half) ? (rem - h_half) : 0U);
            if (count0 > 0U) {
                noc_semaphore_wait_min(ready0, count0 * (NUM_CORES - 1U));
                noc_semaphore_set(ready0, 0);
            }
            if (count1 > 0U) {
                noc_semaphore_wait_min(ready1, count1 * (NUM_CORES - 1U));
                noc_semaphore_set(ready1, 0);
            }
        }
    }

    noc_async_atomic_barrier();
}
