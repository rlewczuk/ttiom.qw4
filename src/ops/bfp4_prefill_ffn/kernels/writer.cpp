// SPDX-License-Identifier: Apache-2.0

// bfp4_prefill_ffn writer (BRISC, NOC_1):
//   - Compacts active work-items and sends per-wave schedule to TRISC via cb_meta.
//   - Stage A:
//       * ROW_MAJOR x (USE_TRISC_TILIZE != 0): group leader (lid == 0) reads full 4 KiB rows into cb_x_rm
//         and issues one single NOC_1 multicast to the group; TRISC runs hardware tilize_block(cb_x_rm -> cb_x).
//       * TILE x (or ring_x == 1): group-parallel 64 B-aligned gather into cb_x + bank-rotated L1 read all-gather.
//       Fills cb_wgt_tile, waits for TRISC to finish cb_h_store, then runs global Barrier 1.
//   - Stage B: fetches h[m, 0..IT-1] from producing group's L1 cb_h_store into cb_h_recv (bank-rotated),
//              then runs global Barrier 2 and pops cb_h_store.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint32_t kAlignBytes = 64U;
constexpr uint32_t kXStageBytes = 4096U;

constexpr uint32_t align_up_64(uint32_t n) { return (n + (kAlignBytes - 1U)) & ~(kAlignBytes - 1U); }

struct WorkItem {
    uint32_t slot;
    uint32_t offset;
    uint32_t count;
};

template <uint32_t Base, uint32_t Lo, uint32_t Hi>
inline uint32_t lookup_ct_arg_bin(uint32_t idx) {
    if constexpr (Lo + 1U >= Hi) {
        return get_compile_time_arg_val(Base + Lo);
    } else {
        constexpr uint32_t Mid = Lo + ((Hi - Lo) >> 1U);
        if (idx < Mid) {
            return lookup_ct_arg_bin<Base, Lo, Mid>(idx);
        }
        return lookup_ct_arg_bin<Base, Mid, Hi>(idx);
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
    constexpr uint32_t CB_WGT_TILE = get_compile_time_arg_val(1);
    constexpr uint32_t CB_H_STORE = get_compile_time_arg_val(2);
    constexpr uint32_t CB_H_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_META = get_compile_time_arg_val(4);
    constexpr uint32_t CB_SCRATCH_W = get_compile_time_arg_val(5);
    constexpr uint32_t SLOTS = get_compile_time_arg_val(6);
    constexpr uint32_t DT = get_compile_time_arg_val(7);
    constexpr uint32_t IT = get_compile_time_arg_val(8);
    constexpr uint32_t MB_WAVE = get_compile_time_arg_val(9);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(10);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(11);
    constexpr uint32_t GROUP_H = get_compile_time_arg_val(12);
    constexpr uint32_t GROUP_SIZE = get_compile_time_arg_val(13);
    constexpr uint32_t NUM_GROUPS = get_compile_time_arg_val(14);
    constexpr uint32_t MAX_IT_PER_CORE = get_compile_time_arg_val(15);
    constexpr uint32_t MAX_WORK_ITEMS = get_compile_time_arg_val(16);
    constexpr uint32_t COUNTS_PAGE_BYTES = get_compile_time_arg_val(17);
    constexpr uint32_t OFFSETS_PAGE_BYTES = get_compile_time_arg_val(18);
    constexpr uint32_t ROWS_PAGE_BYTES = get_compile_time_arg_val(19);
    constexpr uint32_t WGTS_PAGE_BYTES = get_compile_time_arg_val(20);
    constexpr uint32_t X_IS_TILE = get_compile_time_arg_val(21);
    constexpr uint32_t X_PAGE_BYTES = get_compile_time_arg_val(22);
    constexpr uint32_t USE_GRID_MCAST = get_compile_time_arg_val(23);
    constexpr uint32_t GRID_SENDER_XY = get_compile_time_arg_val(24);
    constexpr uint32_t GRID_MC_START_XY = get_compile_time_arg_val(25);
    constexpr uint32_t GRID_MC_END_XY = get_compile_time_arg_val(26);
    constexpr uint32_t USE_GRP_MCAST = get_compile_time_arg_val(27);
    constexpr uint32_t SEM_GRID_READY = get_compile_time_arg_val(28);
    constexpr uint32_t SEM_GRID_GO = get_compile_time_arg_val(29);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(30);
    constexpr uint32_t SEM_GRP_READY = get_compile_time_arg_val(31);
    constexpr uint32_t SEM_GRP_GO = get_compile_time_arg_val(32);
    constexpr uint32_t CB_X_RM = get_compile_time_arg_val(33);
    constexpr uint32_t USE_TRISC_TILIZE = get_compile_time_arg_val(34);

    constexpr auto x_args = TensorAccessorArgs<35>();
    constexpr auto counts_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto wgts_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr uint32_t GRP_XY_OFFSET = wgts_args.next_compile_time_args_offset();
    constexpr uint32_t CORE_XY_OFFSET = GRP_XY_OFFSET + (NUM_GROUPS * 3U);

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t offsets_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t rows_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t wgts_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t lx = static_cast<uint32_t>(get_absolute_logical_x());
    const uint32_t ly = static_cast<uint32_t>(get_absolute_logical_y());
    const uint32_t cid = (ly * RECT_W) + lx;
    const uint32_t g_id = ly / GROUP_H;
    const uint32_t lid = ((ly % GROUP_H) * RECT_W) + lx;

    constexpr uint32_t BASE_COLS = DT / TOTAL_CORES;
    constexpr uint32_t REM_COLS = DT % TOTAL_CORES;
    const uint32_t col_count = BASE_COLS + (cid < REM_COLS ? 1U : 0U);

    constexpr uint32_t BASE_IT = IT / GROUP_SIZE;
    constexpr uint32_t REM_IT = IT % GROUP_SIZE;
    const uint32_t c_in_count = BASE_IT + (lid < REM_IT ? 1U : 0U);
    constexpr uint32_t H_STORE_TILES = MAX_IT_PER_CORE * MB_WAVE;

    constexpr uint32_t BASE_X = DT / GROUP_SIZE;
    constexpr uint32_t REM_X = DT % GROUP_SIZE;
    const uint32_t x_col_start = (USE_GRP_MCAST != 0U) ? ((lid * BASE_X) + (lid < REM_X ? lid : REM_X)) : 0U;
    const uint32_t x_col_count = (USE_GRP_MCAST != 0U) ? (BASE_X + (lid < REM_X ? 1U : 0U)) : DT;

    const uint32_t h_store_base = get_read_ptr(CB_H_STORE);
    const uint64_t self_noc = get_noc_addr(0);

    constexpr uint32_t kCountsBytes = align_up_64(SLOTS * 4U);
    constexpr uint32_t kOffsetsBytes = align_up_64((SLOTS + 1U) * 4U);
    constexpr uint32_t kWorkItemsBytes = align_up_64(MAX_WORK_ITEMS * sizeof(WorkItem));
    constexpr uint32_t kSliceBytes = align_up_64((MB_WAVE * 32U * 4U) + kAlignBytes);

    const uint32_t scratch_base = get_write_ptr(CB_SCRATCH_W);
    const uint32_t counts_l1 = scratch_base;
    const uint32_t offsets_l1 = counts_l1 + kCountsBytes;
    const uint32_t wi_l1 = offsets_l1 + kOffsetsBytes;
    const uint32_t rows_slice_l1 = wi_l1 + kWorkItemsBytes;
    const uint32_t wgts_slice_l1 = rows_slice_l1 + kSliceBytes;
    const uint32_t x_stage_l1 = wgts_slice_l1 + kSliceBytes;

    const auto counts_acc = TensorAccessor(counts_args, counts_addr, COUNTS_PAGE_BYTES);
    const auto offsets_acc = TensorAccessor(offsets_args, offsets_addr, OFFSETS_PAGE_BYTES);
    noc_async_read(counts_acc.get_noc_addr(0), counts_l1, COUNTS_PAGE_BYTES);
    noc_async_read(offsets_acc.get_noc_addr(0), offsets_l1, OFFSETS_PAGE_BYTES);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* slot_counts = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(counts_l1);
    const volatile tt_l1_ptr uint32_t* slot_offsets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(offsets_l1);
    const uint32_t total_active = slot_offsets[SLOTS];

    if (total_active == 0U) {
        cb_reserve_back(CB_META, 1);
        volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
        meta[0] = 0U;
        meta[1] = 0U;
        cb_push_back(CB_META, 1);
        return;
    }

    WorkItem* work_items = reinterpret_cast<WorkItem*>(wi_l1);
    constexpr uint32_t kMaxPicksPerItem = MB_WAVE * 32U;
    uint32_t num_wi = 0U;
    for (uint32_t target_mb = MB_WAVE; target_mb >= 1U; --target_mb) {
        for (uint32_t s = 0U; s < SLOTS; ++s) {
            uint32_t rem = slot_counts[s];
            uint32_t off = slot_offsets[s];
            while (rem > 0U) {
                const uint32_t chunk = (rem > kMaxPicksPerItem) ? kMaxPicksPerItem : rem;
                if (((chunk + 31U) >> 5U) == target_mb) {
                    work_items[num_wi++] = WorkItem{s, off, chunk};
                }
                off += chunk;
                rem -= chunk;
            }
        }
    }
    const uint32_t num_waves = (num_wi + NUM_GROUPS - 1U) / NUM_GROUPS;

    // Zero a 64 B buffer (counts_l1) and, for USE_TRISC_TILIZE, a 4 KiB zero row in x_stage_l1 (unused in tilize mode).
    fill_row16(reinterpret_cast<uint32_t*>(counts_l1), 0U);
    if constexpr (USE_TRISC_TILIZE != 0U) {
        uint32_t* zs = reinterpret_cast<uint32_t*>(x_stage_l1);
        for (uint32_t w = 0U; w < (kXStageBytes / 4U); w += 16U) {
            fill_row16(zs + w, 0U);
        }
    }
    asm volatile("" ::: "memory");
    const uint32_t zero_row64_l1 = counts_l1;

    cb_reserve_back(CB_META, 1);
    volatile tt_l1_ptr uint32_t* init_meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
    init_meta[0] = num_wi;
    init_meta[1] = num_waves;
    init_meta[2] = g_id;
    init_meta[3] = col_count;
    init_meta[4] = c_in_count;
    cb_push_back(CB_META, 1);

    const uint32_t grid_ready_addr = get_semaphore(SEM_GRID_READY);
    const uint32_t grid_go_addr = get_semaphore(SEM_GRID_GO);
    const uint32_t one_addr = get_semaphore(SEM_ONE);
    const uint32_t grp_ready_addr = get_semaphore(SEM_GRP_READY);
    const uint32_t grp_go_addr = get_semaphore(SEM_GRP_GO);
    volatile tt_l1_ptr uint32_t* grid_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grid_ready_addr);
    volatile tt_l1_ptr uint32_t* grid_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grid_go_addr);
    volatile tt_l1_ptr uint32_t* one_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
    volatile tt_l1_ptr uint32_t* grp_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grp_ready_addr);
    volatile tt_l1_ptr uint32_t* grp_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grp_go_addr);

    const uint64_t grid_sender_ready = get_noc_addr(GRID_SENDER_XY >> 16U, GRID_SENDER_XY & 0xFFFFU, grid_ready_addr);
    const uint64_t grid_mc_go = get_noc_multicast_addr(
        GRID_MC_START_XY >> 16U,
        GRID_MC_START_XY & 0xFFFFU,
        GRID_MC_END_XY >> 16U,
        GRID_MC_END_XY & 0xFFFFU,
        grid_go_addr);

    const uint32_t grp_sender_xy = lookup_ct_arg_bin<GRP_XY_OFFSET, 0U, NUM_GROUPS * 3U>(g_id * 3U);
    const uint32_t grp_start_xy = lookup_ct_arg_bin<GRP_XY_OFFSET, 0U, NUM_GROUPS * 3U>((g_id * 3U) + 1U);
    const uint32_t grp_end_xy = lookup_ct_arg_bin<GRP_XY_OFFSET, 0U, NUM_GROUPS * 3U>((g_id * 3U) + 2U);
    const uint64_t grp_sender_ready = get_noc_addr(grp_sender_xy >> 16U, grp_sender_xy & 0xFFFFU, grp_ready_addr);
    const uint64_t grp_mc_go = get_noc_multicast_addr(
        grp_start_xy >> 16U, grp_start_xy & 0xFFFFU, grp_end_xy >> 16U, grp_end_xy & 0xFFFFU, grp_go_addr);

    // Pre-cache physical (x, y) coordinates of all worker cores for O(1) lookup.
    uint32_t core_xy[TOTAL_CORES];
    for (uint32_t c = 0U; c < TOTAL_CORES; ++c) {
        core_xy[c] = lookup_ct_arg_bin<CORE_XY_OFFSET, 0U, TOTAL_CORES>(c);
    }

    uint32_t grid_barrier_step = 0U;
    uint32_t grp_barrier_step = 0U;

    auto grid_barrier = [&]() {
        if constexpr (TOTAL_CORES <= 1U) {
            return;
        }
        ++grid_barrier_step;
        noc_semaphore_inc(grid_sender_ready, 1U);
        if (cid == 0U) {
            noc_semaphore_wait_min(grid_ready, grid_barrier_step * TOTAL_CORES);
            if constexpr (USE_GRID_MCAST != 0U) {
                *one_ptr = grid_barrier_step;
                noc_semaphore_set_multicast_loopback_src(one_addr, grid_mc_go, TOTAL_CORES);
                noc_async_write_barrier();
            } else {
                for (uint32_t c = 0U; c < TOTAL_CORES; ++c) {
                    const uint32_t xy = core_xy[c];
                    noc_semaphore_inc(get_noc_addr(xy >> 16U, xy & 0xFFFFU, grid_go_addr), 1U);
                }
                noc_async_atomic_barrier();
            }
        }
        noc_semaphore_wait_min(grid_go, grid_barrier_step);
    };

    auto grp_barrier = [&]() {
        if constexpr (GROUP_SIZE <= 1U) {
            return;
        }
        ++grp_barrier_step;
        noc_semaphore_inc(grp_sender_ready, 1U);
        if (lid == 0U) {
            noc_semaphore_wait_min(grp_ready, grp_barrier_step * GROUP_SIZE);
            *one_ptr = grp_barrier_step;
            noc_semaphore_set_multicast_loopback_src(one_addr, grp_mc_go, GROUP_SIZE);
            noc_async_write_barrier();
        }
        noc_semaphore_wait_min(grp_go, grp_barrier_step);
    };

    const auto x_acc = TensorAccessor(x_args, x_addr, X_PAGE_BYTES);
    const auto rows_acc = TensorAccessor(rows_args, rows_addr, ROWS_PAGE_BYTES);
    const auto wgts_acc = TensorAccessor(wgts_args, wgts_addr, WGTS_PAGE_BYTES);

    auto push_wgt_tile = [&](const volatile tt_l1_ptr uint32_t* wgts_slice, uint32_t base_j, uint32_t valid) {
        cb_reserve_back(CB_WGT_TILE, 1);
        uint32_t* wtile = reinterpret_cast<uint32_t*>(get_write_ptr(CB_WGT_TILE));
        for (uint32_t r = 0U; r < 16U; ++r) {
            const uint32_t wval = (r < valid) ? wgts_slice[base_j + r] : 0U;
            fill_row16(wtile + (r * 16U), wval);
        }
        for (uint32_t r = 16U; r < 32U; ++r) {
            const uint32_t wval = (r < valid) ? wgts_slice[base_j + r] : 0U;
            fill_row16(wtile + 512U + ((r - 16U) * 16U), wval);
        }
        asm volatile("" ::: "memory");
        cb_push_back(CB_WGT_TILE, 1);
    };

    constexpr uint32_t kRowBytes = DT * 64U;
    auto zero_pad_rm_rows = [&](uint32_t dst_base, uint32_t valid_rows) {
        if (valid_rows >= 32U) {
            return;
        }
        if constexpr (kRowBytes <= kXStageBytes) {
            noc_async_read_one_packet_set_state(self_noc, kRowBytes);
            for (uint32_t j = valid_rows; j < 32U; ++j) {
                noc_async_read_one_packet_with_state(x_stage_l1, dst_base + (j * kRowBytes));
            }
        } else {
            constexpr uint32_t kFullChunks = kRowBytes / kXStageBytes;
            constexpr uint32_t kTailBytes = kRowBytes % kXStageBytes;
            noc_async_read_one_packet_set_state(self_noc, kXStageBytes);
            for (uint32_t j = valid_rows; j < 32U; ++j) {
                const uint32_t row_dst = dst_base + (j * kRowBytes);
                for (uint32_t ch = 0U; ch < kFullChunks; ++ch) {
                    noc_async_read_one_packet_with_state(x_stage_l1, row_dst + (ch * kXStageBytes));
                }
            }
            if constexpr (kTailBytes > 0U) {
                noc_async_read_one_packet_set_state(self_noc, kTailBytes);
                for (uint32_t j = valid_rows; j < 32U; ++j) {
                    noc_async_read_one_packet_with_state(
                        x_stage_l1, dst_base + (j * kRowBytes) + (kFullChunks * kXStageBytes));
                }
            }
        }
    };

    for (uint32_t w = 0U; w < num_waves; ++w) {
        const uint32_t wave_base = w * NUM_GROUPS;
        const uint32_t wave_items = ((num_wi - wave_base) < NUM_GROUPS) ? (num_wi - wave_base) : NUM_GROUPS;

        cb_reserve_back(CB_META, 1);
        volatile tt_l1_ptr uint32_t* wmeta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
        wmeta[0] = wave_items;
        for (uint32_t g = 0U; g < wave_items; ++g) {
            wmeta[1U + g] = (work_items[wave_base + g].count + 31U) >> 5U;
        }
        cb_push_back(CB_META, 1);

        // Stage A: gather x + multicast + cb_wgt_tile.
        if (g_id < wave_items) {
            DeviceZoneScopedN("bfp4_pf_w_stage_a");
            const WorkItem wi = work_items[wave_base + g_id];
            const uint32_t byte_off = wi.offset * 4U;
            const uint32_t aligned_off = byte_off & ~63U;
            const uint32_t lead_bytes = byte_off - aligned_off;
            const uint32_t read_bytes = align_up_64(lead_bytes + (wi.count * 4U));
            noc_async_read(rows_acc.get_noc_addr(0, aligned_off), rows_slice_l1, read_bytes);
            noc_async_read(wgts_acc.get_noc_addr(0, aligned_off), wgts_slice_l1, read_bytes);
            noc_async_read_barrier();

            const volatile tt_l1_ptr uint32_t* rows_slice =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rows_slice_l1 + lead_bytes);
            const volatile tt_l1_ptr uint32_t* wgts_slice =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(wgts_slice_l1 + lead_bytes);
            const uint32_t m_blocks = (wi.count + 31U) >> 5U;
            const uint32_t my_grp_cid_base = g_id * GROUP_SIZE;

            for (uint32_t m = 0U; m < m_blocks; ++m) {
                const uint32_t base_j = m << 5U;
                const uint32_t rem = wi.count - base_j;
                const uint32_t valid = (rem < 32U) ? rem : 32U;

                if constexpr (USE_TRISC_TILIZE != 0U) {
                    // Fast ROW_MAJOR path: lid == 0 reads full rows into CB_X_RM and does ONE multicast!
                    cb_reserve_back(CB_X_RM, DT);
                    const uint32_t x_rm_dst = get_write_ptr(CB_X_RM);
                    constexpr uint32_t kBlockBytes = DT * kBf16TileBytes;

                    if constexpr (USE_GRP_MCAST != 0U && GROUP_SIZE > 1U) {
                        ++grp_barrier_step;
                        noc_semaphore_inc(grp_sender_ready, 1U);
                        if (lid == 0U) {
                            for (uint32_t j = 0U; j < valid; ++j) {
                                const uint32_t r = rows_slice[base_j + j];
                                noc_async_read_page(r, x_acc, x_rm_dst + (j * kRowBytes));
                            }
                            zero_pad_rm_rows(x_rm_dst, valid);
                            noc_async_read_barrier();
                            noc_semaphore_wait_min(grp_ready, grp_barrier_step * GROUP_SIZE);
                            const uint64_t mc_x = get_noc_multicast_addr(
                                grp_start_xy >> 16U,
                                grp_start_xy & 0xFFFFU,
                                grp_end_xy >> 16U,
                                grp_end_xy & 0xFFFFU,
                                x_rm_dst);
                            noc_async_write_multicast(x_rm_dst, mc_x, kBlockBytes, GROUP_SIZE - 1U, true);
                            *one_ptr = grp_barrier_step;
                            noc_semaphore_set_multicast_loopback_src(one_addr, grp_mc_go, GROUP_SIZE);
                            noc_async_write_barrier();
                        } else if (c_in_count > 0U) {
                            push_wgt_tile(wgts_slice, base_j, valid);
                        }
                        noc_semaphore_wait_min(grp_go, grp_barrier_step);
                    } else {
                        for (uint32_t j = 0U; j < valid; ++j) {
                            const uint32_t r = rows_slice[base_j + j];
                            noc_async_read_page(r, x_acc, x_rm_dst + (j * kRowBytes));
                        }
                        zero_pad_rm_rows(x_rm_dst, valid);
                        noc_async_read_barrier();
                    }
                    cb_push_back(CB_X_RM, DT);
                    if (c_in_count > 0U && (lid == 0U || USE_GRP_MCAST == 0U || GROUP_SIZE <= 1U)) {
                        push_wgt_tile(wgts_slice, base_j, valid);
                    }
                } else {
                    // TILE x (or ring_x == 1): group-parallel gather + bank-rotated L1 read all-gather.
                    cb_reserve_back(CB_X, DT);
                    const uint32_t x_dst = get_write_ptr(CB_X);

                    if (x_col_count > 0U) {
                        if constexpr (X_IS_TILE == 0U) {
                            constexpr uint32_t kColsPerChunk = kXStageBytes / 64U;
                            if (x_col_count <= kColsPerChunk) {
                                const uint32_t slice_bytes = x_col_count * 64U;
                                const uint32_t max_rows_batch = kXStageBytes / slice_bytes;
                                for (uint32_t r0 = 0U; r0 < valid; r0 += max_rows_batch) {
                                    const uint32_t batch =
                                        ((valid - r0) < max_rows_batch) ? (valid - r0) : max_rows_batch;
                                    for (uint32_t j = 0U; j < batch; ++j) {
                                        const uint32_t r = rows_slice[base_j + r0 + j];
                                        noc_async_read(
                                            x_acc.get_noc_addr(r, x_col_start * 64U),
                                            x_stage_l1 + (j * slice_bytes),
                                            slice_bytes);
                                    }
                                    noc_async_read_barrier();
                                    noc_async_read_one_packet_set_state(self_noc, 32U);
                                    for (uint32_t j = 0U; j < batch; ++j) {
                                        const uint32_t r_loc = r0 + j;
                                        const uint32_t dst_row_off = ((r_loc >> 4U) * 1024U) + ((r_loc & 15U) * 32U);
                                        const uint32_t src_row = x_stage_l1 + (j * slice_bytes);
                                        for (uint32_t ck = 0U; ck < x_col_count; ++ck) {
                                            const uint32_t tile_dst =
                                                x_dst + ((x_col_start + ck) * kBf16TileBytes) + dst_row_off;
                                            const uint32_t src_c = src_row + (ck * 64U);
                                            noc_async_read_one_packet_with_state(src_c, tile_dst);
                                            noc_async_read_one_packet_with_state(src_c + 32U, tile_dst + 512U);
                                        }
                                    }
                                    noc_async_read_barrier();
                                }
                            } else {
                                for (uint32_t r_loc = 0U; r_loc < valid; ++r_loc) {
                                    const uint32_t r = rows_slice[base_j + r_loc];
                                    const uint32_t dst_row_off = ((r_loc >> 4U) * 1024U) + ((r_loc & 15U) * 32U);
                                    for (uint32_t ck0 = 0U; ck0 < x_col_count; ck0 += kColsPerChunk) {
                                        const uint32_t cc =
                                            ((x_col_count - ck0) < kColsPerChunk) ? (x_col_count - ck0) : kColsPerChunk;
                                        noc_async_read(
                                            x_acc.get_noc_addr(r, (x_col_start + ck0) * 64U), x_stage_l1, cc * 64U);
                                        noc_async_read_barrier();
                                        noc_async_read_one_packet_set_state(self_noc, 32U);
                                        for (uint32_t j = 0U; j < cc; ++j) {
                                            const uint32_t tile_dst =
                                                x_dst + ((x_col_start + ck0 + j) * kBf16TileBytes) + dst_row_off;
                                            const uint32_t src_c = x_stage_l1 + (j * 64U);
                                            noc_async_read_one_packet_with_state(src_c, tile_dst);
                                            noc_async_read_one_packet_with_state(src_c + 32U, tile_dst + 512U);
                                        }
                                        noc_async_read_barrier();
                                    }
                                }
                            }
                        } else {
                            constexpr uint32_t kColsPerChunk = kXStageBytes / 128U;
                            if (x_col_count <= kColsPerChunk) {
                                const uint32_t row_stage_bytes = x_col_count * 128U;
                                const uint32_t max_rows_batch = kXStageBytes / row_stage_bytes;
                                for (uint32_t r0 = 0U; r0 < valid; r0 += max_rows_batch) {
                                    const uint32_t batch =
                                        ((valid - r0) < max_rows_batch) ? (valid - r0) : max_rows_batch;
                                    for (uint32_t j = 0U; j < batch; ++j) {
                                        const uint32_t r = rows_slice[base_j + r0 + j];
                                        const uint32_t tr = r >> 5U;
                                        const uint32_t lr = r & 31U;
                                        const uint32_t src_tb = (lr >> 4U) * 1024U;
                                        const uint32_t src_fr = (lr & 15U) * 32U;
                                        const uint32_t a0 = (src_tb + src_fr) & ~63U;
                                        const uint32_t a1 = (src_tb + 512U + src_fr) & ~63U;
                                        const uint32_t st_row = x_stage_l1 + (j * row_stage_bytes);
                                        for (uint32_t ck = 0U; ck < x_col_count; ++ck) {
                                            const uint32_t page = (tr * DT) + x_col_start + ck;
                                            noc_async_read(x_acc.get_noc_addr(page, a0), st_row + (ck * 128U), 64U);
                                            noc_async_read(
                                                x_acc.get_noc_addr(page, a1), st_row + (ck * 128U) + 64U, 64U);
                                        }
                                    }
                                    noc_async_read_barrier();
                                    noc_async_read_one_packet_set_state(self_noc, 32U);
                                    for (uint32_t j = 0U; j < batch; ++j) {
                                        const uint32_t r = rows_slice[base_j + r0 + j];
                                        const uint32_t odd_off = (r & 1U) * 32U;
                                        const uint32_t r_loc = r0 + j;
                                        const uint32_t dst_row_off = ((r_loc >> 4U) * 1024U) + ((r_loc & 15U) * 32U);
                                        const uint32_t st_row = x_stage_l1 + (j * row_stage_bytes);
                                        for (uint32_t ck = 0U; ck < x_col_count; ++ck) {
                                            const uint32_t tile_dst =
                                                x_dst + ((x_col_start + ck) * kBf16TileBytes) + dst_row_off;
                                            noc_async_read_one_packet_with_state(
                                                st_row + (ck * 128U) + odd_off, tile_dst);
                                            noc_async_read_one_packet_with_state(
                                                st_row + (ck * 128U) + 64U + odd_off, tile_dst + 512U);
                                        }
                                    }
                                    noc_async_read_barrier();
                                }
                            } else {
                                for (uint32_t r_loc = 0U; r_loc < valid; ++r_loc) {
                                    const uint32_t r = rows_slice[base_j + r_loc];
                                    const uint32_t tr = r >> 5U;
                                    const uint32_t lr = r & 31U;
                                    const uint32_t src_tb = (lr >> 4U) * 1024U;
                                    const uint32_t src_fr = (lr & 15U) * 32U;
                                    const uint32_t a0 = (src_tb + src_fr) & ~63U;
                                    const uint32_t a1 = (src_tb + 512U + src_fr) & ~63U;
                                    const uint32_t odd_off = (r & 1U) * 32U;
                                    const uint32_t dst_row_off = ((r_loc >> 4U) * 1024U) + ((r_loc & 15U) * 32U);
                                    for (uint32_t ck0 = 0U; ck0 < x_col_count; ck0 += kColsPerChunk) {
                                        const uint32_t cc =
                                            ((x_col_count - ck0) < kColsPerChunk) ? (x_col_count - ck0) : kColsPerChunk;
                                        for (uint32_t j = 0U; j < cc; ++j) {
                                            const uint32_t page = (tr * DT) + x_col_start + ck0 + j;
                                            noc_async_read(x_acc.get_noc_addr(page, a0), x_stage_l1 + (j * 128U), 64U);
                                            noc_async_read(
                                                x_acc.get_noc_addr(page, a1), x_stage_l1 + (j * 128U) + 64U, 64U);
                                        }
                                        noc_async_read_barrier();
                                        noc_async_read_one_packet_set_state(self_noc, 32U);
                                        for (uint32_t j = 0U; j < cc; ++j) {
                                            const uint32_t tile_dst =
                                                x_dst + ((x_col_start + ck0 + j) * kBf16TileBytes) + dst_row_off;
                                            noc_async_read_one_packet_with_state(
                                                x_stage_l1 + (j * 128U) + odd_off, tile_dst);
                                            noc_async_read_one_packet_with_state(
                                                x_stage_l1 + (j * 128U) + 64U + odd_off, tile_dst + 512U);
                                        }
                                        noc_async_read_barrier();
                                    }
                                }
                            }
                        }

                        if (valid < 32U) {
                            noc_async_read_one_packet_set_state(self_noc, 32U);
                            for (uint32_t r_loc = valid; r_loc < 32U; ++r_loc) {
                                const uint32_t dst_row_off = ((r_loc >> 4U) * 1024U) + ((r_loc & 15U) * 32U);
                                for (uint32_t ck = 0U; ck < x_col_count; ++ck) {
                                    const uint32_t tile_dst =
                                        x_dst + ((x_col_start + ck) * kBf16TileBytes) + dst_row_off;
                                    noc_async_read_one_packet_with_state(zero_row64_l1, tile_dst);
                                    noc_async_read_one_packet_with_state(zero_row64_l1, tile_dst + 512U);
                                }
                            }
                            noc_async_read_barrier();
                        }
                    }

                    if constexpr (USE_GRP_MCAST != 0U && GROUP_SIZE > 1U) {
                        // All-gather via bank-rotated L1 noc_async_read (avoids 16-way multicast VC collision).
                        grp_barrier();
                        for (uint32_t j = 1U; j < GROUP_SIZE; ++j) {
                            const uint32_t peer = (lid + j) % GROUP_SIZE;
                            const uint32_t peer_start = (peer * BASE_X) + (peer < REM_X ? peer : REM_X);
                            const uint32_t peer_count = BASE_X + (peer < REM_X ? 1U : 0U);
                            if (peer_count > 0U) {
                                const uint32_t peer_xy = core_xy[my_grp_cid_base + peer];
                                const uint32_t off = peer_start * kBf16TileBytes;
                                noc_async_read(
                                    get_noc_addr(peer_xy >> 16U, peer_xy & 0xFFFFU, x_dst + off),
                                    x_dst + off,
                                    peer_count * kBf16TileBytes);
                            }
                        }
                        noc_async_read_barrier();
                        grp_barrier();
                    }

                    cb_push_back(CB_X, DT);
                    if (c_in_count > 0U) {
                        push_wgt_tile(wgts_slice, base_j, valid);
                    }
                }
            }

            if (c_in_count > 0U) {
                cb_wait_front(CB_H_STORE, H_STORE_TILES);
            }
        }

        grid_barrier();

        // Stage B: fetch h[m, 0..IT-1] from producing group's L1 cb_h_store into double-buffered cb_h_recv.
        if (col_count > 0U) {
            DeviceZoneScopedN("bfp4_pf_w_stage_b");
            for (uint32_t g = 0U; g < wave_items; ++g) {
                const uint32_t m_blocks = (work_items[wave_base + g].count + 31U) >> 5U;
                const uint32_t grp_cid_base = g * GROUP_SIZE;
                for (uint32_t c_local = 0U; c_local < col_count; ++c_local) {
                    for (uint32_t m = 0U; m < m_blocks; ++m) {
                        cb_reserve_back(CB_H_RECV, IT);
                        const uint32_t dst_base = get_write_ptr(CB_H_RECV);
                        const uint32_t rot = (cid + m) % IT;
                        for (uint32_t j = 0U; j < IT; ++j) {
                            const uint32_t c_in = (j + rot < IT) ? (j + rot) : (j + rot - IT);
                            uint32_t src_lid = 0U;
                            uint32_t src_ci = 0U;
                            if constexpr (BASE_IT == 1U && REM_IT == 0U) {
                                src_lid = c_in;
                                src_ci = 0U;
                            } else if constexpr (BASE_IT == 2U && REM_IT == 0U) {
                                src_lid = c_in >> 1U;
                                src_ci = c_in & 1U;
                            } else if constexpr (BASE_IT == 0U) {
                                src_lid = c_in;
                                src_ci = 0U;
                            } else {
                                if (c_in < (REM_IT * (BASE_IT + 1U))) {
                                    src_lid = c_in / (BASE_IT + 1U);
                                    src_ci = c_in % (BASE_IT + 1U);
                                } else {
                                    const uint32_t rem_c = c_in - (REM_IT * (BASE_IT + 1U));
                                    src_lid = REM_IT + (rem_c / BASE_IT);
                                    src_ci = rem_c % BASE_IT;
                                }
                            }
                            const uint32_t src_xy = core_xy[grp_cid_base + src_lid];
                            const uint32_t src_addr = h_store_base + (((src_ci * MB_WAVE) + m) * kBf16TileBytes);
                            noc_async_read_one_packet(
                                get_noc_addr(src_xy >> 16U, src_xy & 0xFFFFU, src_addr),
                                dst_base + (c_in * kBf16TileBytes),
                                kBf16TileBytes);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_H_RECV, IT);
                    }
                }
            }
        }

        grid_barrier();

        if (g_id < wave_items && c_in_count > 0U) {
            cb_pop_front(CB_H_STORE, H_STORE_TILES);
        }
    }

    if constexpr (TOTAL_CORES > 1U) {
        if (cid == 0U) {
            noc_semaphore_set(grid_ready, 0U);
        }
        noc_semaphore_set(grid_go, 0U);
    }
    if constexpr (USE_GRP_MCAST != 0U && GROUP_SIZE > 1U) {
        if (lid == 0U) {
            noc_semaphore_set(grp_ready, 0U);
        }
        noc_semaphore_set(grp_go, 0U);
    }
    noc_async_atomic_barrier();
}
