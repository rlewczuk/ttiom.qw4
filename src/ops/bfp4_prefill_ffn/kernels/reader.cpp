// SPDX-License-Identifier: Apache-2.0

// bfp4_prefill_ffn reader (NCRISC, NOC_0):
//   - Compacts active slots into virtual work-items capped at MB_WAVE * 32 picks.
//   - Zero-pick fast path: writes canonical +0.0f directly to DRAM out.
//   - Active path: zeroes cb_out_acc via self-NoC DMA, then per wave:
//       Stage A: streams W_gate[:, c_in] and W_up[:, c_in] via FAST_DRAM_8B for this group's work-item.
//       Stage B: for each work-item in the wave (ascending slot order) and each owned output column,
//                streams W_down[:, col] via FAST_DRAM_8B and pipelines cb_out_acc <-> cb_acc_in/cb_acc_out
//                gather/scatter via self-NoC 64 B DMA across m-blocks.
//     After all waves, writes cb_out_acc (already FP32 TILE) to DRAM out.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kPageBytes = 576U;
constexpr uint32_t kAlignBytes = 64U;

constexpr uint32_t align_up_64(uint32_t n) { return (n + (kAlignBytes - 1U)) & ~(kAlignBytes - 1U); }

struct WorkItem {
    uint32_t slot;
    uint32_t offset;
    uint32_t count;
};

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

template <uint32_t KB, uint32_t FAST_DRAM_8B, typename Acc>
inline void issue_w_block(const Acc& acc, uint32_t base_addr, uint32_t block_page, uint32_t rot, uint32_t dst_base) {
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
            const uint64_t noc0 = get_noc_addr_from_bank_id<true>(bank_id, base_addr + (row * kPageBytes));
            noc_async_read_one_packet(noc0, dst_base + (k0 * kBurstBytes), kBurstBytes);
        }
    } else {
        for (uint32_t j = 0U; j < KB; ++j) {
            const uint32_t k_local = (j + rot < KB) ? (j + rot) : (j + rot - KB);
            noc_async_read_one_packet(
                acc.get_noc_addr(block_page + k_local), dst_base + (k_local * kPageBytes), kPageBytes);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_W_GATE = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(2);
    constexpr uint32_t CB_ACC_IN = get_compile_time_arg_val(3);
    constexpr uint32_t CB_ACC_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OUT_ACC = get_compile_time_arg_val(5);
    constexpr uint32_t CB_SCRATCH_R = get_compile_time_arg_val(6);
    constexpr uint32_t SLOTS = get_compile_time_arg_val(7);
    constexpr uint32_t RT = get_compile_time_arg_val(8);
    constexpr uint32_t DT = get_compile_time_arg_val(9);
    constexpr uint32_t IT = get_compile_time_arg_val(10);
    constexpr uint32_t KB_GU = get_compile_time_arg_val(11);
    constexpr uint32_t NB_GU = get_compile_time_arg_val(12);
    constexpr uint32_t KB_DOWN = get_compile_time_arg_val(13);
    constexpr uint32_t NB_DOWN = get_compile_time_arg_val(14);
    constexpr uint32_t MB_WAVE = get_compile_time_arg_val(15);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(16);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(17);
    constexpr uint32_t GROUP_H = get_compile_time_arg_val(18);
    constexpr uint32_t GROUP_SIZE = get_compile_time_arg_val(19);
    constexpr uint32_t NUM_GROUPS = get_compile_time_arg_val(20);
    constexpr uint32_t MAX_WORK_ITEMS = get_compile_time_arg_val(21);
    constexpr uint32_t BANKS = get_compile_time_arg_val(22);
    constexpr uint32_t COUNTS_PAGE_BYTES = get_compile_time_arg_val(23);
    constexpr uint32_t OFFSETS_PAGE_BYTES = get_compile_time_arg_val(24);
    constexpr uint32_t ROWS_PAGE_BYTES = get_compile_time_arg_val(25);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(26);

    constexpr auto w_gate_args = TensorAccessorArgs<27>();
    constexpr auto w_up_args = TensorAccessorArgs<w_gate_args.next_compile_time_args_offset()>();
    constexpr auto w_down_args = TensorAccessorArgs<w_up_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<w_down_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();

    const uint32_t w_gate_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_up_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_down_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t offsets_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t rows_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(6);

    const uint32_t lx = static_cast<uint32_t>(get_absolute_logical_x());
    const uint32_t ly = static_cast<uint32_t>(get_absolute_logical_y());
    const uint32_t cid = (ly * RECT_W) + lx;
    const uint32_t g_id = ly / GROUP_H;
    const uint32_t lid = ((ly % GROUP_H) * RECT_W) + lx;

    constexpr uint32_t BASE_COLS = DT / TOTAL_CORES;
    constexpr uint32_t REM_COLS = DT % TOTAL_CORES;
    const uint32_t col_start = (cid * BASE_COLS) + (cid < REM_COLS ? cid : REM_COLS);
    const uint32_t col_count = BASE_COLS + (cid < REM_COLS ? 1U : 0U);

    constexpr uint32_t BASE_IT = IT / GROUP_SIZE;
    constexpr uint32_t REM_IT = IT % GROUP_SIZE;
    const uint32_t c_in_start = (lid * BASE_IT) + (lid < REM_IT ? lid : REM_IT);
    const uint32_t c_in_count = BASE_IT + (lid < REM_IT ? 1U : 0U);

    constexpr uint32_t SLOT_PAGES = DT * IT;
    constexpr uint32_t kCountsBytes = align_up_64(SLOTS * 4U);
    constexpr uint32_t kOffsetsBytes = align_up_64((SLOTS + 1U) * 4U);
    constexpr uint32_t kWorkItemsBytes = align_up_64(MAX_WORK_ITEMS * sizeof(WorkItem));

    const uint32_t scratch_base = get_write_ptr(CB_SCRATCH_R);
    const uint32_t counts_l1 = scratch_base;
    const uint32_t offsets_l1 = counts_l1 + kCountsBytes;
    const uint32_t wi_l1 = offsets_l1 + kOffsetsBytes;
    const uint32_t rows_slice_l1 = wi_l1 + kWorkItemsBytes;

    const auto counts_acc = TensorAccessor(counts_args, counts_addr, COUNTS_PAGE_BYTES);
    const auto offsets_acc = TensorAccessor(offsets_args, offsets_addr, OFFSETS_PAGE_BYTES);
    noc_async_read(counts_acc.get_noc_addr(0), counts_l1, COUNTS_PAGE_BYTES);
    noc_async_read(offsets_acc.get_noc_addr(0), offsets_l1, OFFSETS_PAGE_BYTES);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* slot_counts = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(counts_l1);
    const volatile tt_l1_ptr uint32_t* slot_offsets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(offsets_l1);
    const uint32_t total_active = slot_offsets[SLOTS];

    const uint32_t out_acc_base = get_write_ptr(CB_OUT_ACC);
    const auto out_acc = TensorAccessor(out_args, out_addr, kFp32TileBytes);
    const uint64_t self_noc = get_noc_addr(0);

    if (total_active == 0U) {
        if (col_count > 0U) {
            uint32_t* z = reinterpret_cast<uint32_t*>(out_acc_base);
            for (uint32_t w = 0U; w < (kFp32TileBytes / 4U); w += 16U) {
                fill_row16(z + w, 0U);
            }
            asm volatile("" ::: "memory");
            for (uint32_t c_local = 0U; c_local < col_count; ++c_local) {
                const uint32_t col = col_start + c_local;
                for (uint32_t tr = 0U; tr < RT; ++tr) {
                    noc_async_write_page((tr * DT) + col, out_acc, out_acc_base);
                }
            }
            noc_async_write_barrier();
        }
        return;
    }

    // Compact active slots into virtual work-items capped at MB_WAVE * 32 picks,
    // bucket-ordered by descending m_blocks (ties by ascending slot, offset) to eliminate
    // Stage A wave-straggler stalls under skewed routing while preserving deterministic FP32 order.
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

    // Zero tile 0 of cb_out_acc on RV32 and fan out to remaining tiles via self-NoC DMA.
    // Also keep a 64 B zero row at counts_l1 (no longer needed after compaction) for padding rows.
    if (col_count > 0U) {
        DeviceZoneScopedN("bfp4_pf_zero_acc");
        uint32_t* z = reinterpret_cast<uint32_t*>(out_acc_base);
        for (uint32_t w = 0U; w < (kFp32TileBytes / 4U); w += 16U) {
            fill_row16(z + w, 0U);
        }
        fill_row16(reinterpret_cast<uint32_t*>(counts_l1), 0U);
        asm volatile("" ::: "memory");
        const uint32_t total_tiles = col_count * RT;
        if (total_tiles > 1U) {
            noc_async_read_one_packet_set_state(self_noc, kFp32TileBytes);
            for (uint32_t t = 1U; t < total_tiles; ++t) {
                noc_async_read_one_packet_with_state(out_acc_base, out_acc_base + (t * kFp32TileBytes));
            }
            noc_async_read_barrier();
        }
    }
    const uint32_t zero_row64_l1 = counts_l1;

    const auto w_gate_acc = TensorAccessor(w_gate_args, w_gate_addr, kPageBytes);
    const auto w_up_acc = TensorAccessor(w_up_args, w_up_addr, kPageBytes);
    const auto w_down_acc = TensorAccessor(w_down_args, w_down_addr, kPageBytes);
    const auto rows_acc = TensorAccessor(rows_args, rows_addr, ROWS_PAGE_BYTES);

    const uint32_t num_waves = (num_wi + NUM_GROUPS - 1U) / NUM_GROUPS;
    for (uint32_t w = 0U; w < num_waves; ++w) {
        const uint32_t wave_base = w * NUM_GROUPS;
        const uint32_t wave_items = ((num_wi - wave_base) < NUM_GROUPS) ? (num_wi - wave_base) : NUM_GROUPS;

        // Stage A: stream all c_in_count columns of W_gate and W_up into cb_w_gate/cb_w_up together.
        if (g_id < wave_items && c_in_count > 0U) {
            DeviceZoneScopedN("bfp4_pf_r_stage_a");
            const WorkItem wi = work_items[wave_base + g_id];
            const uint32_t w_tiles = c_in_count * DT;
            cb_reserve_back(CB_W_GATE, w_tiles);
            cb_reserve_back(CB_W_UP, w_tiles);
            const uint32_t wg_base = get_write_ptr(CB_W_GATE);
            const uint32_t wu_base = get_write_ptr(CB_W_UP);
            for (uint32_t ci = 0U; ci < c_in_count; ++ci) {
                const uint32_t c_in = c_in_start + ci;
                const uint32_t col_base = (wi.slot * SLOT_PAGES) + (c_in * DT);
                const uint32_t wg_dst = wg_base + (ci * DT * kPageBytes);
                const uint32_t wu_dst = wu_base + (ci * DT * kPageBytes);
                for (uint32_t b = 0U; b < NB_GU; ++b) {
                    const uint32_t rot_g = ((cid + ci + b) % BANKS) % KB_GU;
                    const uint32_t rot_u = ((cid + ci + b + (BANKS >> 1U)) % BANKS) % KB_GU;
                    issue_w_block<KB_GU, FAST_DRAM_8B>(
                        w_gate_acc, w_gate_addr, col_base + (b * KB_GU), rot_g, wg_dst + (b * KB_GU * kPageBytes));
                    issue_w_block<KB_GU, FAST_DRAM_8B>(
                        w_up_acc, w_up_addr, col_base + (b * KB_GU), rot_u, wu_dst + (b * KB_GU * kPageBytes));
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_W_GATE, w_tiles);
            cb_push_back(CB_W_UP, w_tiles);
        }

        // Stage B: preload all wave_items' gather_rows once, prefetch W_down on NOC_0 READ,
        // and scatter cb_acc_out -> cb_out_acc on NOC_0 WRITE (full-duplex!).
        if (col_count > 0U) {
            DeviceZoneScopedN("bfp4_pf_r_stage_b");
            constexpr uint32_t kSliceBytes = align_up_64((MB_WAVE * 32U * 4U) + kAlignBytes);
            auto issue_w_down_col = [&](uint32_t slot, uint32_t col, uint32_t g_rot) {
                cb_reserve_back(CB_W_DOWN, IT);
                const uint32_t wd_dst = get_write_ptr(CB_W_DOWN);
                const uint32_t col_base = (slot * SLOT_PAGES) + (col * IT);
                for (uint32_t b = 0U; b < NB_DOWN; ++b) {
                    const uint32_t rot = ((cid + g_rot + b) % BANKS) % KB_DOWN;
                    issue_w_block<KB_DOWN, FAST_DRAM_8B>(
                        w_down_acc, w_down_addr, col_base + (b * KB_DOWN), rot, wd_dst + (b * KB_DOWN * kPageBytes));
                }
            };

            // Issue all wave_items' gather_rows reads + g == 0 W_down read in ONE barrier!
            uint32_t lead_arr[NUM_GROUPS];
            for (uint32_t g = 0U; g < wave_items; ++g) {
                const WorkItem wi = work_items[wave_base + g];
                const uint32_t byte_off = wi.offset * 4U;
                const uint32_t aligned_off = byte_off & ~63U;
                lead_arr[g] = byte_off - aligned_off;
                const uint32_t read_bytes = align_up_64(lead_arr[g] + (wi.count * 4U));
                noc_async_read(rows_acc.get_noc_addr(0, aligned_off), rows_slice_l1 + (g * kSliceBytes), read_bytes);
            }
            issue_w_down_col(work_items[wave_base].slot, col_start, 0U);
            noc_async_read_barrier();
            cb_push_back(CB_W_DOWN, IT);

            for (uint32_t g = 0U; g < wave_items; ++g) {
                const WorkItem wi = work_items[wave_base + g];
                const volatile tt_l1_ptr uint32_t* rows_slice = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                    rows_slice_l1 + (g * kSliceBytes) + lead_arr[g]);
                const uint32_t m_blocks = (wi.count + 31U) >> 5U;

                if (g > 0U) {
                    // Wait for W_down(g) that was prefetched in parallel with g - 1's scatter_batch!
                    noc_async_read_barrier();
                    cb_push_back(CB_W_DOWN, IT);
                }

                for (uint32_t c_local = 0U; c_local < col_count; ++c_local) {
                    const uint32_t col = col_start + c_local;
                    const uint32_t col_acc_base = out_acc_base + (c_local * RT * kFp32TileBytes);

                    if (c_local > 0U) {
                        issue_w_down_col(wi.slot, col, g);
                        noc_async_read_barrier();
                        cb_push_back(CB_W_DOWN, IT);
                    }

                    auto gather_batch = [&](uint32_t m0, uint32_t bm) {
                        noc_async_read_one_packet_set_state(self_noc, 64U);
                        cb_reserve_back(CB_ACC_IN, 4);
                        const uint32_t dst_base = get_write_ptr(CB_ACC_IN);
                        for (uint32_t dm = 0U; dm < bm; ++dm) {
                            const uint32_t base_j = (m0 + dm) << 5U;
                            const uint32_t rem = wi.count - base_j;
                            const uint32_t valid = (rem < 32U) ? rem : 32U;
                            const uint32_t dst_tile = dst_base + (dm * kFp32TileBytes);
                            for (uint32_t j = 0U; j < valid; ++j) {
                                const uint32_t r = rows_slice[base_j + j];
                                const uint32_t src_addr = col_acc_base + ((r >> 4U) << 11U) + ((r & 15U) << 6U);
                                const uint32_t dst_addr = dst_tile + ((j >> 4U) << 11U) + ((j & 15U) << 6U);
                                noc_async_read_one_packet_with_state(src_addr, dst_addr);
                                noc_async_read_one_packet_with_state(src_addr + 1024U, dst_addr + 1024U);
                            }
                            for (uint32_t j = valid; j < 32U; ++j) {
                                const uint32_t dst_addr = dst_tile + ((j >> 4U) << 11U) + ((j & 15U) << 6U);
                                noc_async_read_one_packet_with_state(zero_row64_l1, dst_addr);
                                noc_async_read_one_packet_with_state(zero_row64_l1, dst_addr + 1024U);
                            }
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_ACC_IN, 4);
                    };

                    auto scatter_batch = [&](uint32_t m0, uint32_t bm) {
                        cb_wait_front(CB_ACC_OUT, 4);
                        noc_async_read_one_packet_set_state(self_noc, 64U);
                        const uint32_t src_base = get_read_ptr(CB_ACC_OUT);
                        for (uint32_t dm = 0U; dm < bm; ++dm) {
                            const uint32_t base_j = (m0 + dm) << 5U;
                            const uint32_t rem = wi.count - base_j;
                            const uint32_t valid = (rem < 32U) ? rem : 32U;
                            const uint32_t src_tile = src_base + (dm * kFp32TileBytes);
                            for (uint32_t j = 0U; j < valid; ++j) {
                                const uint32_t r = rows_slice[base_j + j];
                                const uint32_t dst_addr = col_acc_base + ((r >> 4U) << 11U) + ((r & 15U) << 6U);
                                const uint32_t src_addr = src_tile + ((j >> 4U) << 11U) + ((j & 15U) << 6U);
                                noc_async_read_one_packet_with_state(src_addr, dst_addr);
                                noc_async_read_one_packet_with_state(src_addr + 1024U, dst_addr + 1024U);
                            }
                        }
                        noc_async_read_barrier();
                        cb_pop_front(CB_ACC_OUT, 4);
                    };

                    // Double-buffered 4-tile gather/scatter pipeline.
                    const uint32_t bm0 = (m_blocks < 4U) ? m_blocks : 4U;
                    gather_batch(0U, bm0);
                    for (uint32_t m0 = 0U; m0 < m_blocks; m0 += 4U) {
                        const uint32_t bm = ((m_blocks - m0) < 4U) ? (m_blocks - m0) : 4U;
                        if (m0 + 4U < m_blocks) {
                            const uint32_t bm_next = ((m_blocks - (m0 + 4U)) < 4U) ? (m_blocks - (m0 + 4U)) : 4U;
                            gather_batch(m0 + 4U, bm_next);
                        }
                        scatter_batch(m0, bm);
                        if ((m0 + 4U >= m_blocks) && (c_local + 1U == col_count) && (g + 1U < wave_items)) {
                            issue_w_down_col(work_items[wave_base + g + 1U].slot, col_start, g + 1U);
                        }
                    }
                }
            }
        }
    }

    // Write final FP32 TILE cb_out_acc to DRAM out.
    if (col_count > 0U) {
        DeviceZoneScopedN("bfp4_pf_write_out");
        for (uint32_t c_local = 0U; c_local < col_count; ++c_local) {
            const uint32_t col = col_start + c_local;
            const uint32_t col_acc_base = out_acc_base + (c_local * RT * kFp32TileBytes);
            for (uint32_t tr = 0U; tr < RT; ++tr) {
                noc_async_write_page((tr * DT) + col, out_acc, col_acc_base + (tr * kFp32TileBytes));
            }
        }
        noc_async_write_barrier();
    }
}
