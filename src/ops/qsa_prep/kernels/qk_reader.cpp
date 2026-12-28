// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_prep: NCRISC (NOC_0) reader shared by Q cores (16 cores, head = 0..15) and K cores (2 cores, head = 0..1).
//   1. Burst 1: reads live_rows_table (if present), positions [32], and norm row 0 (8 * 576 B).
//      When HAS_LIVE_ROWS == 0, also reads all 8 full input FP32 tiles in Burst 1.
//   2. Publishes m_live via cb_ctrl to TRISC.
//   3. Burst 2: reads input tiles 8*head..8*head+7 (live faces 0..1 when 1 <= m_live <= 4) and cos/sin hi+lo rows for
//      active rows in parallel, while widening norm row 0 into cb_w during the DRAM RTT.
//   4. Pushes cb_x immediately after Burst 2 barrier so TRISC starts sum_squares + rsqrt + norm(tiles 0..5) while
//      NCRISC widens cos/sin hi+lo into cb_cos_hi/lo and cb_sin_hi/lo for tiles 6..7.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t HEAD_TILES = 8U;
constexpr uint32_t FP32_TILE_BYTES = 4096U;
constexpr uint32_t FP32_FACE_BYTES = 1024U;
constexpr uint32_t FP32_ROW_BYTES = 64U;
constexpr uint32_t W_ROW0_BYTES = 576U;    // BF16 face 0 row 0 [0..31] .. face 1 row 0 [512..543] (9 * 64 B)
constexpr uint32_t ROPE_ROW_BYTES = 128U;  // 64 * BF16
constexpr uint32_t ROPE_SLAB_BYTES = 32U * ROPE_ROW_BYTES;  // 4096 B

inline void widen_rope_table(uint32_t raw_base, uint32_t cb_out, uint32_t active_rows) {
    cb_reserve_back(cb_out, 2);
    const uint32_t dst_base = get_write_ptr(cb_out);
    auto* dst0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base);
    auto* dst1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + FP32_TILE_BYTES);
    for (uint32_t r = 0; r < active_rows; ++r) {
        const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_base + r * ROPE_ROW_BYTES);
        const uint32_t fbase = (r >= 16U) ? 512U : 0U;
        const uint32_t fr = (r & 15U) * 16U;
        for (uint32_t j = 0; j < 16U; ++j) {
            dst0[fbase + fr + j] = static_cast<uint32_t>(src[j]) << 16;
            dst0[fbase + 256U + fr + j] = static_cast<uint32_t>(src[16U + j]) << 16;
            dst1[fbase + fr + j] = static_cast<uint32_t>(src[32U + j]) << 16;
            dst1[fbase + 256U + fr + j] = static_cast<uint32_t>(src[48U + j]) << 16;
        }
    }
    cb_push_back(cb_out, 2);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_WRAW = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W = get_compile_time_arg_val(2);
    constexpr uint32_t CB_COS_HI = get_compile_time_arg_val(3);
    constexpr uint32_t CB_COS_LO = get_compile_time_arg_val(4);
    constexpr uint32_t CB_SIN_HI = get_compile_time_arg_val(5);
    constexpr uint32_t CB_SIN_LO = get_compile_time_arg_val(6);
    constexpr uint32_t CB_CTRL = get_compile_time_arg_val(7);
    constexpr uint32_t CB_POS_SCRATCH = get_compile_time_arg_val(8);
    constexpr uint32_t CB_ROPE_RAW = get_compile_time_arg_val(9);
    constexpr uint32_t NORM_PER_HEAD = get_compile_time_arg_val(10);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(11);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(12);
    constexpr uint32_t POS_READ_BYTES = get_compile_time_arg_val(13);

    constexpr auto x_args = TensorAccessorArgs<14>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_hi_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_hi_args = TensorAccessorArgs<cos_hi_args.next_compile_time_args_offset()>();
    constexpr auto cos_lo_args = TensorAccessorArgs<sin_hi_args.next_compile_time_args_offset()>();
    constexpr auto sin_lo_args = TensorAccessorArgs<cos_lo_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<sin_lo_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_hi_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_hi_addr = get_arg_val<uint32_t>(3);
    const uint32_t cos_lo_addr = get_arg_val<uint32_t>(4);
    const uint32_t sin_lo_addr = get_arg_val<uint32_t>(5);
    const uint32_t pos_addr = get_arg_val<uint32_t>(6);
    const uint32_t live_addr = get_arg_val<uint32_t>(7);
    const uint32_t seq_len = get_arg_val<uint32_t>(8);
    const uint32_t head = get_arg_val<uint32_t>(9);

    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto cos_hi_acc = TensorAccessor(cos_hi_args, cos_hi_addr);
    const auto sin_hi_acc = TensorAccessor(sin_hi_args, sin_hi_addr);
    const auto cos_lo_acc = TensorAccessor(cos_lo_args, cos_lo_addr);
    const auto sin_lo_acc = TensorAccessor(sin_lo_args, sin_lo_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    const uint32_t scratch_base = get_write_ptr(CB_POS_SCRATCH);
    const uint32_t live_l1 = scratch_base;
    const uint32_t pos_l1 = scratch_base + 64U;
    const uint32_t wraw_l1 = get_write_ptr(CB_WRAW);
    const uint32_t w_tile0 = NORM_PER_HEAD ? (HEAD_TILES * head) : 0U;
    const uint32_t x_tile0 = HEAD_TILES * head;

    // 1. Burst 1: live_rows_table (if present) + positions + norm row 0 (+ input tiles when HAS_LIVE_ROWS == 0).
    {
        DeviceZoneScopedN("qp_qkr_burst1");
        if constexpr (HAS_LIVE_ROWS == 1) {
            const auto live_acc = TensorAccessor(live_args, live_addr);
            constexpr uint32_t LIVE_READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
            noc_async_read(live_acc.get_noc_addr(0), live_l1, LIVE_READ_BYTES);
        }
        noc_async_read(pos_acc.get_noc_addr(0), pos_l1, POS_READ_BYTES);
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            noc_async_read(w_acc.get_noc_addr(w_tile0 + k), wraw_l1 + k * W_ROW0_BYTES, W_ROW0_BYTES);
        }
        if constexpr (HAS_LIVE_ROWS == 0) {
            cb_reserve_back(CB_X, HEAD_TILES);
            const uint32_t x_dst = get_write_ptr(CB_X);
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                noc_async_read_page(x_tile0 + k, x_acc, x_dst + k * FP32_TILE_BYTES);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS == 1) {
        m_live = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(live_l1)[0];
    }
    const bool live_fast = (m_live >= 1U && m_live <= 16U);
    const uint32_t active_rows = live_fast ? m_live : 32U;

    // Publish m_live to TRISC.
    cb_reserve_back(CB_CTRL, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTRL))[0] = m_live;
    cb_push_back(CB_CTRL, 1);

    if constexpr (HAS_LIVE_ROWS == 0) {
        cb_push_back(CB_X, HEAD_TILES);
    }

    // 2. Burst 2: input tiles (when HAS_LIVE_ROWS == 1) + cos/sin hi+lo rows; widen norm row 0 during the RTT.
    const uint32_t rope_raw = get_write_ptr(CB_ROPE_RAW);
    {
        DeviceZoneScopedN("qp_qkr_burst2");
        if constexpr (HAS_LIVE_ROWS == 1) {
            cb_reserve_back(CB_X, HEAD_TILES);
            const uint32_t x_dst = get_write_ptr(CB_X);
            if (live_fast) {
                const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
                for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                    const uint64_t tile_noc = x_acc.get_noc_addr(x_tile0 + k);
                    const uint32_t dst = x_dst + k * FP32_TILE_BYTES;
                    noc_async_read(tile_noc, dst, live_bytes);
                    noc_async_read(tile_noc + FP32_FACE_BYTES, dst + FP32_FACE_BYTES, live_bytes);
                }
            } else {
                for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                    noc_async_read_page(x_tile0 + k, x_acc, x_dst + k * FP32_TILE_BYTES);
                }
            }
        }

        const auto* pos_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_l1);
        for (uint32_t r = 0; r < active_rows; ++r) {
            uint32_t p = pos_ptr[r];
            if (p >= seq_len) {
                p = 0U;
            }
            noc_async_read_page(p, cos_hi_acc, rope_raw + r * ROPE_ROW_BYTES);
            noc_async_read_page(p, cos_lo_acc, rope_raw + ROPE_SLAB_BYTES + r * ROPE_ROW_BYTES);
            noc_async_read_page(p, sin_hi_acc, rope_raw + 2U * ROPE_SLAB_BYTES + r * ROPE_ROW_BYTES);
            noc_async_read_page(p, sin_lo_acc, rope_raw + 3U * ROPE_SLAB_BYTES + r * ROPE_ROW_BYTES);
        }

        // Overlap: widen norm row 0 into CB_W while Burst 2 DRAM reads are in flight.
        cb_reserve_back(CB_W, HEAD_TILES);
        const uint32_t w_dst = get_write_ptr(CB_W);
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wraw_l1 + k * W_ROW0_BYTES);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_dst + k * FP32_TILE_BYTES);
            for (uint32_t i = 0; i < 16U; ++i) {
                const uint32_t v0 = static_cast<uint32_t>(src[i]) << 16;
                const uint32_t v1 = static_cast<uint32_t>(src[256U + i]) << 16;
                dst[i] = v0;
                dst[256U + i] = v1;
                if (live_fast) {
                    for (uint32_t r = 1; r < m_live; ++r) {
                        dst[r * 16U + i] = v0;
                        dst[256U + r * 16U + i] = v1;
                    }
                }
            }
        }
        cb_push_back(CB_W, HEAD_TILES);

        noc_async_read_barrier();
        invalidate_l1_cache();

        if constexpr (HAS_LIVE_ROWS == 1) {
            cb_push_back(CB_X, HEAD_TILES);
        }
    }

    // 3. Widen cos/sin hi+lo into FP32 tiles while TRISC computes sum_squares + rsqrt + norm(tiles 0..5).
    {
        DeviceZoneScopedN("qp_qkr_widen_rope");
        widen_rope_table(rope_raw, CB_COS_HI, active_rows);
        widen_rope_table(rope_raw + ROPE_SLAB_BYTES, CB_COS_LO, active_rows);
        widen_rope_table(rope_raw + 2U * ROPE_SLAB_BYTES, CB_SIN_HI, active_rows);
        widen_rope_table(rope_raw + 3U * ROPE_SLAB_BYTES, CB_SIN_LO, active_rows);
    }
}
