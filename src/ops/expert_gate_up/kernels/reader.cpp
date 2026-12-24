// SPDX-License-Identifier: Apache-2.0
//
// Ported/adapted from src.ref/tenstorrent/qwen4-35b-p150x1-4/port/bsfp4/kernels/emm4_dm.cpp
// (commit cf231d1652151cb8c67df40687ffa24e0b219320, Apache-2.0): plain noc_async_read_barrier()
// (avoiding the short-job stale-L1 bug in noc_async_read_barrier_with_trid) and 512 B exponent-less
// code-tile streaming, adapted to ttiom's 1,088 B Coded Form pages and direct BF16 S^T unpack.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCodedPageBytes = 1088U;
constexpr uint32_t kCodeTileBytes = 512U;
constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint16_t kPad = 0xFFFFU;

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
    constexpr uint32_t CB_W_GATE = get_compile_time_arg_val(0);
    constexpr uint32_t CB_S_GATE = get_compile_time_arg_val(1);
    constexpr uint32_t CB_IDX_R = get_compile_time_arg_val(2);
    constexpr uint32_t CB_STG_GATE = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t KP = get_compile_time_arg_val(6);
    constexpr uint32_t NT = get_compile_time_arg_val(7);
    constexpr uint32_t PB = get_compile_time_arg_val(8);
    constexpr uint32_t NB = get_compile_time_arg_val(9);
    constexpr uint32_t NSO = get_compile_time_arg_val(10);
    constexpr uint32_t BANKS = get_compile_time_arg_val(11);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(12);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(13);
    constexpr uint32_t IDX_PAGE_BYTES = get_compile_time_arg_val(14);
    constexpr uint32_t SLOT_PAGES = get_compile_time_arg_val(15);
    constexpr uint32_t STG_BLOCK_BYTES = get_compile_time_arg_val(16);

    constexpr auto w_gate_args = TensorAccessorArgs<17>();
    constexpr auto idx_args = TensorAccessorArgs<w_gate_args.next_compile_time_args_offset()>();

    const uint32_t w_gate_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t cid =
        static_cast<uint32_t>(get_absolute_logical_y()) * RECT_W + static_cast<uint32_t>(get_absolute_logical_x());

    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const uint32_t idx_base = get_write_ptr(CB_IDX_R);
    noc_async_read(idx_acc.get_noc_addr(0), idx_base, IDX_PAGE_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();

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

    DeviceZoneScopedN("mxfp4_gu_reader");
    const auto w_gate_acc = TensorAccessor(w_gate_args, w_gate_addr, kCodedPageBytes);
    const uint32_t stg0 = get_write_ptr(CB_STG_GATE);
    const uint32_t stg1 = stg0 + STG_BLOCK_BYTES;

    auto issue_block = [&](uint32_t col_base, uint32_t b, uint32_t stg_ptr) {
        const uint32_t block_page = col_base + (b * PB);
        const uint32_t rot = ((cid + b) % BANKS) % PB;
        for (uint32_t j = 0U; j < PB; ++j) {
            const uint32_t p_local = (j + rot < PB) ? (j + rot) : (j + rot - PB);
            noc_async_read(
                w_gate_acc.get_noc_addr(block_page + p_local), stg_ptr + (p_local * kCodedPageBytes), kCodedPageBytes);
        }
    };

    auto col_base_of = [&](uint32_t item_idx) -> uint32_t {
        const uint32_t it = start + item_idx;
        const uint32_t u = it / NT;
        const uint32_t c = it % NT;
        return (slot_of[u] * SLOT_PAGES) + (c * KP);
    };

    // Prefetch item 0 block 0 before entering the loop, and overlap item i+1 block 0 with item i's final unpack.
    uint32_t blk_slot = 0U;
    issue_block(col_base_of(0U), 0U, stg0);

    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t col_base = col_base_of(i);

        cb_reserve_back(CB_S_GATE, NSO);
        const uint32_t s_base = get_write_ptr(CB_S_GATE);

        for (uint32_t b = 0U; b < NB; ++b) {
            const uint32_t cur_stg = ((blk_slot & 1U) == 0U) ? stg0 : stg1;
            const uint32_t nxt_stg = ((blk_slot & 1U) == 0U) ? stg1 : stg0;
            noc_async_read_barrier();
            invalidate_l1_cache();
            if (b + 1U < NB) {
                issue_block(col_base, b + 1U, nxt_stg);
            } else if (i + 1U < count) {
                issue_block(col_base_of(i + 1U), 0U, nxt_stg);
            }
            ++blk_slot;

            cb_reserve_back(CB_W_GATE, 2U * PB);
            const uint32_t w_dst = get_write_ptr(CB_W_GATE);
            for (uint32_t p = 0U; p < PB; ++p) {
                const uint32_t src_p = cur_stg + (p * kCodedPageBytes);
                const uint32_t dst_p = w_dst + (p * 2U * kCodeTileBytes);
                noc_async_write(src_p, get_noc_addr(dst_p), kCodeTileBytes);
                noc_async_write(src_p + 576U, get_noc_addr(dst_p + kCodeTileBytes), kCodeTileBytes);
            }
            unpack_coded_scales(cur_stg, s_base, b * PB, PB);
            noc_async_write_barrier();
            cb_push_back(CB_W_GATE, 2U * PB);
        }

        if constexpr ((KP & 15U) != 0U) {
            zero_trailing_scales(s_base, NSO, KP & 15U);
        }
        asm volatile("" ::: "memory");
        cb_push_back(CB_S_GATE, NSO);
    }
}
