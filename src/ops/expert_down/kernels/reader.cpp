// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/bsfp4/kernels/emm4_dm.cpp (Apache-2.0).
//
// expert_down reader (NCRISC, NOC_0): reads idx once, extracts active slots in strict ascending group order
// (skipping 0xFFFF), streams Coded Form 1,088 B pages in bank-rotated order into double-buffered cb_page_stg
// using plain noc_async_read_barrier() (never noc_async_read_barrier_with_trid), overlaps next chunk's DRAM
// reads with local L1->L1 noc_async_write_one_packet 512 B code-tile splits into cb_w (DataFormat::Bfp4_b,
// page_size=512) and fast 32-bit-word BF16 S^T scale-tile assembly in cb_s.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCodedPageBytes = 1088U;
constexpr uint32_t kCodeTileBytes = 512U;
constexpr uint16_t kPad = 0xFFFFU;

inline uint32_t e8m0_to_bf16_bits(uint32_t exp_byte) { return (exp_byte == 0U) ? 0U : ((exp_byte - 1U) << 7U); }

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t CB_S = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PAGE_STG = get_compile_time_arg_val(2);
    constexpr uint32_t CB_IDX_R = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t KT = get_compile_time_arg_val(5);
    constexpr uint32_t KB = get_compile_time_arg_val(6);
    constexpr uint32_t NSO = get_compile_time_arg_val(7);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(8);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(9);
    constexpr uint32_t W_PAGE_BYTES = get_compile_time_arg_val(10);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(11);

    constexpr auto w_args = TensorAccessorArgs<12>();
    constexpr auto idx_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);

    [[maybe_unused]] const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t col_count = get_arg_val<uint32_t>(2);
    const uint32_t bank_phase = get_arg_val<uint32_t>(3);

    if (col_count == 0U) {
        return;
    }

    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const uint32_t scratch = (get_write_ptr(CB_IDX_R) + 63U) & ~63U;
    noc_async_read(idx_acc.get_noc_addr(0), scratch, IDX_PAGE_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();

    constexpr uint32_t RAW_MIN = (IDX_PAGE_BYTES > (G * 2U)) ? IDX_PAGE_BYTES : (G * 2U);
    constexpr uint32_t RAW_ALIGNED = (RAW_MIN + 63U) & ~63U;
    const volatile tt_l1_ptr uint16_t* raw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
    volatile tt_l1_ptr uint16_t* slot_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + RAW_ALIGNED);

    uint32_t active = 0U;
    for (uint32_t g = 0U; g < G; ++g) {
        const uint16_t s = raw[g];
        if (s != kPad) {
            slot_of[active++] = s;
        }
    }
    if (active == 0U) {
        return;
    }

    DeviceZoneScopedN("ed_read_w");
    const auto w_acc = TensorAccessor(w_args, w_addr, W_PAGE_BYTES);
    constexpr uint32_t KT_PAIRS = KT >> 1U;
    constexpr uint32_t STAGE_BYTES = (((KB >> 1U) * kCodedPageBytes) + 63U) & ~63U;
    const uint32_t stg_base = get_write_ptr(CB_PAGE_STG);

    auto issue_chunk_read = [&](uint32_t col_pass, uint32_t u, uint32_t o, uint32_t dst_stg) {
        const uint32_t col = col_start + col_pass;
        const uint32_t slot = slot_of[u];
        const uint32_t k0 = 16U * o;
        const uint32_t nk = (KT - k0 < 16U) ? (KT - k0) : 16U;
        const uint32_t n_pages = nk >> 1U;
        const uint32_t chunk_page_base = (slot * SLOT_PAGES) + (col * KT_PAIRS) + (k0 >> 1U);
        const uint32_t rot = (bank_phase + u) % n_pages;
        if constexpr (FAST_DRAM_8B != 0U) {
            const uint32_t bank_base = chunk_page_base & 7U;
            const uint32_t row0 = chunk_page_base >> 3U;
            for (uint32_t j = 0U; j < n_pages; ++j) {
                const uint32_t p = (j + rot < n_pages) ? (j + rot) : (j + rot - n_pages);
                const uint32_t sum_b = bank_base + p;
                const uint32_t bank_id = sum_b & 7U;
                const uint32_t row = row0 + (sum_b >> 3U);
                const uint64_t noc_addr = get_noc_addr_from_bank_id<true>(bank_id, w_addr + (row * kCodedPageBytes));
                noc_async_read_one_packet(noc_addr, dst_stg + (p * kCodedPageBytes), kCodedPageBytes);
            }
        } else {
            for (uint32_t j = 0U; j < n_pages; ++j) {
                const uint32_t p = (j + rot < n_pages) ? (j + rot) : (j + rot - n_pages);
                noc_async_read_one_packet(
                    w_acc.get_noc_addr(chunk_page_base + p), dst_stg + (p * kCodedPageBytes), kCodedPageBytes);
            }
        }
    };

    const uint32_t chunks_per_col = active * NSO;
    const uint32_t total_chunks = col_count * chunks_per_col;

    // Prefetch chunk 0 into staging slot 0.
    issue_chunk_read(0U, 0U, 0U, stg_base);

    uint32_t cur_col_pass = 0U;
    uint32_t cur_u = 0U;
    uint32_t cur_o = 0U;
    for (uint32_t chunk = 0U; chunk < total_chunks; ++chunk) {
        const uint32_t cur_stg = stg_base + ((chunk & 1U) * STAGE_BYTES);
        const uint32_t k0 = 16U * cur_o;
        const uint32_t nk = (KT - k0 < 16U) ? (KT - k0) : 16U;
        const uint32_t n_pages = nk >> 1U;

        // Advance next-chunk coordinates for immediate prefetch after current DRAM barrier.
        uint32_t next_o = cur_o + 1U;
        uint32_t next_u = cur_u;
        uint32_t next_col_pass = cur_col_pass;
        if (next_o == NSO) {
            next_o = 0U;
            ++next_u;
            if (next_u == active) {
                next_u = 0U;
                ++next_col_pass;
            }
        }

        // Wait for current chunk's DRAM pages, invalidate D-cache, then immediately launch next chunk's DRAM reads
        // into the alternate staging slot (independent of local L1->L1 noc_async_write_one_packet below).
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (chunk + 1U < total_chunks) {
            const uint32_t next_stg = stg_base + (((chunk + 1U) & 1U) * STAGE_BYTES);
            issue_chunk_read(next_col_pass, next_u, next_o, next_stg);
        }

        cb_reserve_back(CB_W, KB);
        cb_reserve_back(CB_S, 1);
        const uint32_t w_wr = get_write_ptr(CB_W);
        const uint32_t s_wr = get_write_ptr(CB_S);

        // Split 512 B code tiles via local L1->L1 NoC writes with cached state (overlapped with DRAM reads & scales).
        noc_async_write_one_packet_set_state(get_noc_addr(0), kCodeTileBytes);
        for (uint32_t p = 0U; p < n_pages; ++p) {
            const uint32_t pg = cur_stg + (p * kCodedPageBytes);
            noc_async_write_one_packet_with_state(pg, w_wr + ((2U * p) * kCodeTileBytes));
            noc_async_write_one_packet_with_state(pg + 576U, w_wr + (((2U * p) + 1U) * kCodeTileBytes));
        }

        // Assemble Face 0 (rows 0..15) and Face 2 (rows 16..31) of BF16 S^T using 32-bit exponent word loads,
        // then replicate Face 0 -> Face 1 and Face 2 -> Face 3 via two 512 B local NoC writes.
        uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_wr);
        for (uint32_t p = 0U; p < n_pages; ++p) {
            const uint32_t pg = cur_stg + (p * kCodedPageBytes);
            const uint32_t* ea_w = reinterpret_cast<const uint32_t*>(pg + 512U);
            const uint32_t* eb_w = reinterpret_cast<const uint32_t*>(pg + 544U);
#pragma GCC unroll 4
            for (uint32_t q = 0U; q < 4U; ++q) {
                const uint32_t wa0 = ea_w[q];
                const uint32_t wb0 = eb_w[q];
                const uint32_t r0 = q * 4U;
                s_u32[((r0 + 0U) * 8U) + p] = e8m0_to_bf16_bits(wa0 & 0xFFU) | (e8m0_to_bf16_bits(wb0 & 0xFFU) << 16U);
                s_u32[((r0 + 1U) * 8U) + p] =
                    e8m0_to_bf16_bits((wa0 >> 8U) & 0xFFU) | (e8m0_to_bf16_bits((wb0 >> 8U) & 0xFFU) << 16U);
                s_u32[((r0 + 2U) * 8U) + p] =
                    e8m0_to_bf16_bits((wa0 >> 16U) & 0xFFU) | (e8m0_to_bf16_bits((wb0 >> 16U) & 0xFFU) << 16U);
                s_u32[((r0 + 3U) * 8U) + p] = e8m0_to_bf16_bits(wa0 >> 24U) | (e8m0_to_bf16_bits(wb0 >> 24U) << 16U);

                const uint32_t wa1 = ea_w[4U + q];
                const uint32_t wb1 = eb_w[4U + q];
                s_u32[256U + ((r0 + 0U) * 8U) + p] =
                    e8m0_to_bf16_bits(wa1 & 0xFFU) | (e8m0_to_bf16_bits(wb1 & 0xFFU) << 16U);
                s_u32[256U + ((r0 + 1U) * 8U) + p] =
                    e8m0_to_bf16_bits((wa1 >> 8U) & 0xFFU) | (e8m0_to_bf16_bits((wb1 >> 8U) & 0xFFU) << 16U);
                s_u32[256U + ((r0 + 2U) * 8U) + p] =
                    e8m0_to_bf16_bits((wa1 >> 16U) & 0xFFU) | (e8m0_to_bf16_bits((wb1 >> 16U) & 0xFFU) << 16U);
                s_u32[256U + ((r0 + 3U) * 8U) + p] =
                    e8m0_to_bf16_bits(wa1 >> 24U) | (e8m0_to_bf16_bits(wb1 >> 24U) << 16U);
            }
        }
        if (n_pages < 8U) {
            for (uint32_t fr = 0U; fr < 16U; ++fr) {
                for (uint32_t p = n_pages; p < 8U; ++p) {
                    s_u32[(fr * 8U) + p] = 0U;
                    s_u32[256U + (fr * 8U) + p] = 0U;
                }
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_one_packet_with_state(s_wr, s_wr + 512U);
        noc_async_write_one_packet_with_state(s_wr + 1024U, s_wr + 1536U);

        noc_async_write_barrier();
        cb_push_back(CB_W, KB);
        cb_push_back(CB_S, 1);

        cur_o = next_o;
        cur_u = next_u;
        cur_col_pass = next_col_pass;
    }
}
