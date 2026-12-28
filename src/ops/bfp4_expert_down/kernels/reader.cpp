// SPDX-License-Identifier: Apache-2.0
//
// bfp4_expert_down reader (NCRISC, NOC_0): reads idx once, extracts active slots in strict ascending group order,
// and streams 576 B native Bfp4_b N-major kn tiles into cb_w with bank-staggered same-bank row-hit pairing.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kPageBytes = 576U;
constexpr uint16_t kPad = 0xFFFFU;

template <uint32_t KB, uint32_t FAST_DRAM_8B, typename WAcc>
inline void issue_w_block(const WAcc& w_acc, uint32_t w_addr, uint32_t block_base, uint32_t rot, uint32_t dst) {
    if constexpr (FAST_DRAM_8B != 0U && KB == 16U) {
        // Coalesce k and k+8 (adjacent 576 B pages on the same DRAM bank) into a single 1,152 B read.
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

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t CB_IDX_R = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t KB = get_compile_time_arg_val(5);
    constexpr uint32_t NB = get_compile_time_arg_val(6);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(7);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(9);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(10);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(11);
    constexpr uint32_t W_PAGE_BYTES = get_compile_time_arg_val(12);

    constexpr auto w_args = TensorAccessorArgs<13>();
    constexpr auto idx_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t lx = static_cast<uint32_t>(get_absolute_logical_x());
    const uint32_t ly = static_cast<uint32_t>(get_absolute_logical_y());
    const uint32_t cid = (ly * RECT_W) + lx;
    const uint32_t bank_phase = lx + ly;
    constexpr uint32_t BASE_COLS = NT / NUM_CORES;
    constexpr uint32_t REM_COLS = NT % NUM_CORES;
    const uint32_t col_start = (cid * BASE_COLS) + (cid < REM_COLS ? cid : REM_COLS);
    const uint32_t col_count = BASE_COLS + (cid < REM_COLS ? 1U : 0U);

    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const uint32_t scratch = (get_write_ptr(CB_IDX_R) + 63U) & ~63U;
    noc_async_read_one_packet(idx_acc.get_noc_addr(0), scratch, IDX_PAGE_BYTES);
    noc_async_read_barrier();

    constexpr uint32_t RAW_MIN = (IDX_PAGE_BYTES > (G * 2U)) ? IDX_PAGE_BYTES : (G * 2U);
    constexpr uint32_t RAW_ALIGNED = (RAW_MIN + 63U) & ~63U;
    volatile tt_l1_ptr uint16_t* raw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    volatile tt_l1_ptr uint16_t* slot_of = raw + (RAW_ALIGNED / 2U);

    uint32_t active = 0;
    for (uint32_t g = 0; g < G; ++g) {
        const uint16_t s = raw[g];
        if (s != kPad) {
            slot_of[active++] = s;
        }
    }
    if (active == 0U || col_count == 0U) {
        return;
    }

    DeviceZoneScopedN("bfp4_ed_read_w");
    const auto w_acc = TensorAccessor(w_args, w_addr, W_PAGE_BYTES);
    // Core 0's BRISC drives h multicast, so core 0's NCRISC reads all active groups (batching pairs when NB == 1
    // and col_count == 1 so CB_W write pointer starts at slot 0 and advances in even steps); cores 1..N-1 split
    // even/odd across NCRISC (NOC_0) and BRISC (NOC_1) when NUM_CORES > 1.
    const uint32_t u_step = (cid == 0U) ? 1U : 2U;
    constexpr uint32_t kBlockBytes = KB * kPageBytes;
    for (uint32_t col_pass = 0; col_pass < col_count; ++col_pass) {
        const uint32_t col = col_start + col_pass;
        if (cid == 0U && NB == 1U && col_count == 1U) {
            for (uint32_t u = 0; u < active; u += 2U) {
                const bool has_pair = (u + 1U < active);
                const uint32_t n_slots = has_pair ? 2U : 1U;
                cb_reserve_back(CB_W, n_slots * KB);
                const uint32_t dst0 = get_write_ptr(CB_W);
                const uint32_t col_base0 = (slot_of[u] * SLOT_PAGES) + (col * KT);
                issue_w_block<KB, FAST_DRAM_8B>(w_acc, w_addr, col_base0, (bank_phase + u) % KB, dst0);
                if (has_pair) {
                    const uint32_t col_base1 = (slot_of[u + 1U] * SLOT_PAGES) + (col * KT);
                    issue_w_block<KB, FAST_DRAM_8B>(
                        w_acc, w_addr, col_base1, (bank_phase + u + 1U) % KB, dst0 + kBlockBytes);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W, n_slots * KB);
            }
        } else {
            for (uint32_t u = 0; u < active; u += u_step) {
                const uint32_t slot = slot_of[u];
                const uint32_t col_base = (slot * SLOT_PAGES) + (col * KT);
                const uint32_t rot = (bank_phase + u) % KB;
                for (uint32_t b = 0; b < NB; ++b) {
                    cb_reserve_back(CB_W, KB);
                    issue_w_block<KB, FAST_DRAM_8B>(w_acc, w_addr, col_base + (b * KB), rot, get_write_ptr(CB_W));
                    noc_async_read_barrier();
                    cb_push_back(CB_W, KB);
                }
            }
        }
    }
}
