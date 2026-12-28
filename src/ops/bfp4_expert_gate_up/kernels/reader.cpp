// SPDX-License-Identifier: Apache-2.0

// bfp4_expert_gate_up reader (NCRISC, NOC_0): reads idx once, builds active slot table, and streams
// 576 B native Bfp4_b w_gate tiles into cb_w_gate with per-core bank rotation while preserving
// ascending K-tile order in L1.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_W_GATE = get_compile_time_arg_val(0);
    constexpr uint32_t CB_IDX_R = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t KB = get_compile_time_arg_val(5);
    constexpr uint32_t NB = get_compile_time_arg_val(6);
    constexpr uint32_t BANKS = get_compile_time_arg_val(7);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(8);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(9);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(10);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(11);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(12);
    constexpr uint32_t WAIT_ROUTER_SEM = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_ROUTER_R = get_compile_time_arg_val(14);

    constexpr auto w_gate_args = TensorAccessorArgs<15>();
    constexpr auto idx_args = TensorAccessorArgs<w_gate_args.next_compile_time_args_offset()>();

    constexpr uint32_t kPageBytes = 576U;
    constexpr uint16_t kPad = 0xFFFFU;

    const uint32_t w_gate_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t cid =
        static_cast<uint32_t>(get_absolute_logical_y()) * RECT_W + static_cast<uint32_t>(get_absolute_logical_x());

    uint32_t router_mode = 1U;
    if constexpr (WAIT_ROUTER_SEM != 0U) {
        const uint32_t sem_r_addr = get_semaphore(SEM_ROUTER_R);
        volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
        noc_semaphore_wait_min(sem_r, 1U);
        router_mode = *sem_r;
        noc_semaphore_set(sem_r, 0U);
    }

    const uint32_t idx_base = get_write_ptr(CB_IDX_R);
    if (router_mode == 2U) {
        invalidate_l1_cache();
    } else {
        const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
        noc_async_read(idx_acc.get_noc_addr(0), idx_base, IDX_PAGE_BYTES);
        noc_async_read_barrier();
    }

    volatile tt_l1_ptr uint16_t* raw_idx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_base);
    volatile tt_l1_ptr uint16_t* slot_of = raw_idx + (IDX_PAGE_BYTES / 2U);
    uint32_t active = 0U;
    for (uint32_t g = 0U; g < G; ++g) {
        const uint16_t s = raw_idx[g];
        if (s != kPad) {
            slot_of[active++] = s;
        }
    }
    if (active == 0U) {
        return;
    }

    const uint32_t total = active * NT;
    const uint32_t base = total / NUM_CORES;
    const uint32_t rem = total % NUM_CORES;
    const uint32_t start = (cid * base) + (cid < rem ? cid : rem);
    const uint32_t count = base + (cid < rem ? 1U : 0U);
    if (count == 0U) {
        return;
    }

    DeviceZoneScopedN("bfp4_gu_reader");
    const auto w_gate_acc = TensorAccessor(w_gate_args, w_gate_addr, kPageBytes);
    auto issue_block = [&](uint32_t block_page, uint32_t b, uint32_t dst_base) {
        const uint32_t rot = ((cid + b) % BANKS) % KB;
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
                const uint64_t noc0 = get_noc_addr_from_bank_id<true>(bank_id, w_gate_addr + (row * kPageBytes));
                noc_async_read_one_packet(noc0, dst_base + (k0 * kBurstBytes), kBurstBytes);
            }
        } else {
            for (uint32_t j = 0U; j < KB; ++j) {
                const uint32_t k_local = (j + rot < KB) ? (j + rot) : (j + rot - KB);
                noc_async_read_one_packet(
                    w_gate_acc.get_noc_addr(block_page + k_local), dst_base + (k_local * kPageBytes), kPageBytes);
            }
        }
    };

    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t it = start + i;
        const uint32_t u = it / NT;
        const uint32_t c = it % NT;
        const uint32_t slot = slot_of[u];
        const uint32_t col_base = (slot * SLOT_PAGES) + (c * KT);
        for (uint32_t b = 0U; b < NB; ++b) {
            cb_reserve_back(CB_W_GATE, KB);
            issue_block(col_base + (b * KB), b, get_write_ptr(CB_W_GATE));
            noc_async_read_barrier();
            cb_push_back(CB_W_GATE, KB);
        }
    }
}
