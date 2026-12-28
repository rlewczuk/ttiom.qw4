// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_index_prep: NCRISC (NOC_0) reader for K core (core 4).
//   1. Burst 1: reads live_rows_table (if present), pooled_rows [32], tail_rows [32] (+ full ix_qk raw-K tiles
//      16..19 when HAS_LIVE_ROWS == 0).
//   2. Scans active rows to build closing list (pooled_rows[r] < pooled_num_rows) and tail list
//      (tail_rows[r] < tail_num_rows). Publishes closing_count via cb_ctrl to TRISC (TRISC exits immediately if 0).
//   3. Non-closing fast path (closing_count == 0): reads only live raw-K faces if HAS_LIVE_ROWS == 1, extracts
//      FP32 raw_k rows into cb_tail_handoff, pushes to k_writer, and returns (zero pool/norm/RoPE/state reads).
//   4. Closing path (closing_count > 0):
//      - Burst 2: reads full ix_qk raw-K tiles 16..19 (if HAS_LIVE_ROWS == 1), pool_positions, pool_sources
//        (2D [32, 4] per closing row or 1D [128]), and ix_k_norm row 0.
//      - Burst 3: reads pre-step tail_state[s - 32] rows and cos/sin hi+lo at pool_positions, while widening
//        ix_k_norm into cb_w during the DRAM RTT.
//      - STRICT READ-BEFORE-WRITE BARRIER: only after Burst 3 noc_async_read_barrier() completes does k_reader
//        push cb_tail_handoff to k_writer so k_writer can write tail_state.
//      - Packs compacted 4-source FP32 tiles into cb_x (16 tiles) and widens cos/sin hi+lo for TRISC.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t FP32_TILE_BYTES = 4096U;
constexpr uint32_t BF16_TILE_BYTES = 2048U;
constexpr uint32_t FP32_FACE_BYTES = 1024U;
constexpr uint32_t FP32_ROW_BYTES = 64U;
constexpr uint32_t W_ROW0_BYTES = 576U;
constexpr uint32_t ROPE_ROW_BYTES = 128U;
constexpr uint32_t ROPE_SLAB_BYTES = 32U * ROPE_ROW_BYTES;  // 4096 B
constexpr uint32_t TAIL_ROW_BYTES = 512U;                   // 128 * FP32
constexpr uint32_t RAW_K_TILE0 = 16U;                       // cols 512..639 of [1, 1, 32, 640]

inline void extract_raw_k_row(
    const volatile tt_l1_ptr uint32_t* raw_tiles_u32, uint32_t r, volatile tt_l1_ptr uint32_t* dst_u32) {
    const uint32_t fbase = (r >= 16U) ? 512U : 0U;
    const uint32_t fr = (r & 15U) * 16U;
    for (uint32_t t = 0; t < 4U; ++t) {
        const volatile tt_l1_ptr uint32_t* tile = raw_tiles_u32 + t * 1024U;
        for (uint32_t j = 0; j < 16U; ++j) {
            dst_u32[t * 32U + j] = tile[fbase + fr + j];
            dst_u32[t * 32U + 16U + j] = tile[fbase + 256U + fr + j];
        }
    }
}

inline void widen_rope_table(uint32_t raw_base, uint32_t cb_out, uint32_t count) {
    cb_reserve_back(cb_out, 2);
    const uint32_t dst_base = get_write_ptr(cb_out);
    auto* dst0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base);
    auto* dst1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + FP32_TILE_BYTES);
    for (uint32_t c = 0; c < count; ++c) {
        const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_base + c * ROPE_ROW_BYTES);
        const uint32_t fbase = (c >= 16U) ? 512U : 0U;
        const uint32_t fr = (c & 15U) * 16U;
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
    constexpr uint32_t CB_K_RAW_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t CB_K_WRAW = get_compile_time_arg_val(2);
    constexpr uint32_t CB_W = get_compile_time_arg_val(3);
    constexpr uint32_t CB_COS_HI = get_compile_time_arg_val(4);
    constexpr uint32_t CB_COS_LO = get_compile_time_arg_val(5);
    constexpr uint32_t CB_SIN_HI = get_compile_time_arg_val(6);
    constexpr uint32_t CB_SIN_LO = get_compile_time_arg_val(7);
    constexpr uint32_t CB_CTRL = get_compile_time_arg_val(8);
    constexpr uint32_t CB_K_ROPE_RAW = get_compile_time_arg_val(9);
    constexpr uint32_t CB_K_META = get_compile_time_arg_val(10);
    constexpr uint32_t CB_K_TAIL_STAGING = get_compile_time_arg_val(11);
    constexpr uint32_t CB_TAIL_HANDOFF = get_compile_time_arg_val(12);
    constexpr uint32_t POOL_SOURCES_2D = get_compile_time_arg_val(13);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(14);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(15);
    constexpr uint32_t POOL_POS_READ_BYTES = get_compile_time_arg_val(16);
    constexpr uint32_t POOLED_ROWS_READ_BYTES = get_compile_time_arg_val(17);
    constexpr uint32_t TAIL_ROWS_READ_BYTES = get_compile_time_arg_val(18);
    constexpr uint32_t PS_READ_BYTES = get_compile_time_arg_val(19);

    constexpr auto x_args = TensorAccessorArgs<20>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_hi_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_hi_args = TensorAccessorArgs<cos_hi_args.next_compile_time_args_offset()>();
    constexpr auto cos_lo_args = TensorAccessorArgs<sin_hi_args.next_compile_time_args_offset()>();
    constexpr auto sin_lo_args = TensorAccessorArgs<cos_lo_args.next_compile_time_args_offset()>();
    constexpr auto pool_pos_args = TensorAccessorArgs<sin_lo_args.next_compile_time_args_offset()>();
    constexpr auto pool_src_args = TensorAccessorArgs<pool_pos_args.next_compile_time_args_offset()>();
    constexpr auto pooled_rows_args = TensorAccessorArgs<pool_src_args.next_compile_time_args_offset()>();
    constexpr auto tail_rows_args = TensorAccessorArgs<pooled_rows_args.next_compile_time_args_offset()>();
    constexpr auto tail_state_args = TensorAccessorArgs<tail_rows_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<tail_state_args.next_compile_time_args_offset()>();

    const uint32_t ix_qk_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_hi_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_hi_addr = get_arg_val<uint32_t>(3);
    const uint32_t cos_lo_addr = get_arg_val<uint32_t>(4);
    const uint32_t sin_lo_addr = get_arg_val<uint32_t>(5);
    const uint32_t pool_pos_addr = get_arg_val<uint32_t>(6);
    const uint32_t pool_src_addr = get_arg_val<uint32_t>(7);
    const uint32_t pooled_rows_addr = get_arg_val<uint32_t>(8);
    const uint32_t tail_rows_addr = get_arg_val<uint32_t>(9);
    const uint32_t tail_state_addr = get_arg_val<uint32_t>(10);
    const uint32_t live_addr = get_arg_val<uint32_t>(11);
    const uint32_t seq_len = get_arg_val<uint32_t>(12);
    const uint32_t tail_num_rows = get_arg_val<uint32_t>(13);
    const uint32_t pooled_num_rows = get_arg_val<uint32_t>(14);

    const auto x_acc = TensorAccessor(x_args, ix_qk_addr);
    const auto pooled_rows_acc = TensorAccessor(pooled_rows_args, pooled_rows_addr);
    const auto tail_rows_acc = TensorAccessor(tail_rows_args, tail_rows_addr);

    const uint32_t meta_base = get_write_ptr(CB_K_META);
    const uint32_t live_l1 = meta_base;               // 64 B
    const uint32_t pooled_rows_l1 = meta_base + 64U;  // 128 B
    const uint32_t tail_rows_l1 = meta_base + 192U;   // 128 B
    const uint32_t pool_pos_l1 = meta_base + 320U;    // 128 B
    const uint32_t ps_l1 = meta_base + 448U;          // 2048 B (32 * 64 B or 512 B)
    const uint32_t raw_tiles_l1 = get_write_ptr(CB_K_RAW_TILES);

    // 1. Burst 1: live_rows_table (if present) + pooled_rows + tail_rows (+ raw-K tiles when HAS_LIVE_ROWS == 0).
    {
        DeviceZoneScopedN("qip_kr_burst1");
        if constexpr (HAS_LIVE_ROWS == 1) {
            const auto live_acc = TensorAccessor(live_args, live_addr);
            constexpr uint32_t LIVE_READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
            noc_async_read(live_acc.get_noc_addr(0), live_l1, LIVE_READ_BYTES);
        }
        noc_async_read(pooled_rows_acc.get_noc_addr(0), pooled_rows_l1, POOLED_ROWS_READ_BYTES);
        noc_async_read(tail_rows_acc.get_noc_addr(0), tail_rows_l1, TAIL_ROWS_READ_BYTES);
        if constexpr (HAS_LIVE_ROWS == 0) {
            for (uint32_t t = 0; t < 4U; ++t) {
                noc_async_read_page(RAW_K_TILE0 + t, x_acc, raw_tiles_l1 + t * FP32_TILE_BYTES);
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

    const auto* pooled_rows_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pooled_rows_l1);
    const auto* tail_rows_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tail_rows_l1);

    uint32_t closing_orig[32];
    uint32_t closing_dst[32];
    uint32_t tail_orig[32];
    uint32_t tail_dst[32];
    uint32_t closing_count = 0U;
    uint32_t tail_count = 0U;
    for (uint32_t r = 0; r < active_rows; ++r) {
        const uint32_t pr = pooled_rows_ptr[r];
        if (pr < pooled_num_rows) {
            closing_orig[closing_count] = r;
            closing_dst[closing_count] = pr;
            ++closing_count;
        }
        const uint32_t tr = tail_rows_ptr[r];
        if (tr < tail_num_rows) {
            tail_orig[tail_count] = r;
            tail_dst[tail_count] = tr;
            ++tail_count;
        }
    }

    // Publish closing_count to TRISC immediately (exits right away when 0).
    cb_reserve_back(CB_CTRL, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTRL))[0] = closing_count;
    cb_push_back(CB_CTRL, 1);

    const auto* raw_tiles_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_tiles_l1);

    auto push_tail_handoff = [&]() {
        cb_reserve_back(CB_TAIL_HANDOFF, 1);
        const uint32_t ho_base = get_write_ptr(CB_TAIL_HANDOFF);
        auto* ho_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ho_base);
        ho_u32[0] = tail_count;
        ho_u32[1] = closing_count;
        for (uint32_t i = 0; i < tail_count; ++i) {
            ho_u32[16U + i] = tail_dst[i];
        }
        for (uint32_t c = 0; c < closing_count; ++c) {
            ho_u32[48U + c] = closing_dst[c];
        }
        for (uint32_t i = 0; i < tail_count; ++i) {
            extract_raw_k_row(raw_tiles_u32, tail_orig[i], ho_u32 + 80U + i * 128U);
        }
        cb_push_back(CB_TAIL_HANDOFF, 1);
    };

    // 2. Non-closing fast path: zero pool_sources, pool_positions, ix_k_norm, cos/sin, or tail_state reads.
    if (closing_count == 0U) {
        DeviceZoneScopedN("qip_kr_nonclosing");
        if constexpr (HAS_LIVE_ROWS == 1) {
            if (tail_count > 0U) {
                if (live_fast) {
                    const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
                    for (uint32_t t = 0; t < 4U; ++t) {
                        const uint64_t tile_noc = x_acc.get_noc_addr(RAW_K_TILE0 + t);
                        const uint32_t dst = raw_tiles_l1 + t * FP32_TILE_BYTES;
                        noc_async_read(tile_noc, dst, live_bytes);
                        noc_async_read(tile_noc + FP32_FACE_BYTES, dst + FP32_FACE_BYTES, live_bytes);
                    }
                } else {
                    for (uint32_t t = 0; t < 4U; ++t) {
                        noc_async_read_page(RAW_K_TILE0 + t, x_acc, raw_tiles_l1 + t * FP32_TILE_BYTES);
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
        }
        push_tail_handoff();
        return;
    }

    // 3. Closing path — Burst 2: full raw-K tiles (if HAS_LIVE_ROWS == 1) + pool_positions + pool_sources + ix_k_norm.
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto pool_pos_acc = TensorAccessor(pool_pos_args, pool_pos_addr);
    const auto pool_src_acc = TensorAccessor(pool_src_args, pool_src_addr);
    const uint32_t wraw_l1 = get_write_ptr(CB_K_WRAW);
    {
        DeviceZoneScopedN("qip_kr_burst2");
        if constexpr (HAS_LIVE_ROWS == 1) {
            for (uint32_t t = 0; t < 4U; ++t) {
                noc_async_read_page(RAW_K_TILE0 + t, x_acc, raw_tiles_l1 + t * FP32_TILE_BYTES);
            }
        }
        noc_async_read(pool_pos_acc.get_noc_addr(0), pool_pos_l1, POOL_POS_READ_BYTES);
        if constexpr (POOL_SOURCES_2D == 1) {
            for (uint32_t c = 0; c < closing_count; ++c) {
                noc_async_read(pool_src_acc.get_noc_addr(closing_orig[c]), ps_l1 + c * 64U, PS_READ_BYTES);
            }
        } else {
            noc_async_read(pool_src_acc.get_noc_addr(0), ps_l1, PS_READ_BYTES);
        }
        for (uint32_t k = 0; k < 4U; ++k) {
            noc_async_read(w_acc.get_noc_addr(k), wraw_l1 + k * BF16_TILE_BYTES, W_ROW0_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    // 4. Burst 3: read pre-step tail_state[s - 32] rows + cos/sin hi+lo; widen ix_k_norm during the RTT.
    const auto cos_hi_acc = TensorAccessor(cos_hi_args, cos_hi_addr);
    const auto sin_hi_acc = TensorAccessor(sin_hi_args, sin_hi_addr);
    const auto cos_lo_acc = TensorAccessor(cos_lo_args, cos_lo_addr);
    const auto sin_lo_acc = TensorAccessor(sin_lo_args, sin_lo_addr);
    const auto tail_acc = TensorAccessor(tail_state_args, tail_state_addr);

    const uint32_t rope_raw = get_write_ptr(CB_K_ROPE_RAW);
    const uint32_t tail_staging = get_write_ptr(CB_K_TAIL_STAGING);
    const auto* pool_pos_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pool_pos_l1);
    const auto* ps_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_l1);

    uint32_t sources[32][4];
    {
        DeviceZoneScopedN("qip_kr_burst3");
        for (uint32_t c = 0; c < closing_count; ++c) {
            uint32_t p = pool_pos_ptr[closing_orig[c]];
            if (p >= seq_len) {
                p = 0U;
            }
            noc_async_read_page(p, cos_hi_acc, rope_raw + c * ROPE_ROW_BYTES);
            noc_async_read_page(p, cos_lo_acc, rope_raw + ROPE_SLAB_BYTES + c * ROPE_ROW_BYTES);
            noc_async_read_page(p, sin_hi_acc, rope_raw + 2U * ROPE_SLAB_BYTES + c * ROPE_ROW_BYTES);
            noc_async_read_page(p, sin_lo_acc, rope_raw + 3U * ROPE_SLAB_BYTES + c * ROPE_ROW_BYTES);

            for (uint32_t j = 0; j < 4U; ++j) {
                const uint32_t s = POOL_SOURCES_2D ? ps_ptr[c * 16U + j] : ps_ptr[closing_orig[c] * 4U + j];
                sources[c][j] = s;
                if (s >= 32U) {
                    const uint32_t tslot = s - 32U;
                    if (tslot < tail_num_rows) {
                        noc_async_read_page(tslot, tail_acc, tail_staging + (c * 4U + j) * TAIL_ROW_BYTES);
                    }
                }
            }
        }

        // Overlap: widen ix_k_norm row 0 into CB_W during Burst 3 DRAM RTT.
        const bool k_live_fast = (closing_count <= 4U);
        cb_reserve_back(CB_W, 4);
        const uint32_t w_dst = get_write_ptr(CB_W);
        for (uint32_t k = 0; k < 4U; ++k) {
            const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wraw_l1 + k * BF16_TILE_BYTES);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_dst + k * FP32_TILE_BYTES);
            for (uint32_t i = 0; i < 16U; ++i) {
                const uint32_t v0 = static_cast<uint32_t>(src[i]) << 16;
                const uint32_t v1 = static_cast<uint32_t>(src[256U + i]) << 16;
                dst[i] = v0;
                dst[256U + i] = v1;
                if (k_live_fast) {
                    for (uint32_t c = 1; c < closing_count; ++c) {
                        dst[c * 16U + i] = v0;
                        dst[256U + c * 16U + i] = v1;
                    }
                }
            }
        }
        cb_push_back(CB_W, 4);

        // STRICT READ-BEFORE-WRITE: all tail_state reads complete before handing off tail writes to k_writer.
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    // Now safe for k_writer to write raw_k into tail_state (and prefetch pooled_state).
    push_tail_handoff();

    // 5. Pack compacted 4-source FP32 tiles into CB_X (16 tiles: 4 * t + j for t = 0..3, j = 0..3).
    {
        DeviceZoneScopedN("qip_kr_pack_pool");
        cb_reserve_back(CB_X, 16);
        auto* x_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_X));
        const auto* tail_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tail_staging);

        for (uint32_t c = 0; c < closing_count; ++c) {
            const uint32_t dfbase = (c >= 16U) ? 512U : 0U;
            const uint32_t dfr = (c & 15U) * 16U;
            for (uint32_t j = 0; j < 4U; ++j) {
                const uint32_t s = sources[c][j];
                if (s < 32U) {
                    const uint32_t sfbase = (s >= 16U) ? 512U : 0U;
                    const uint32_t sfr = (s & 15U) * 16U;
                    for (uint32_t t = 0; t < 4U; ++t) {
                        const volatile tt_l1_ptr uint32_t* st = raw_tiles_u32 + t * 1024U;
                        volatile tt_l1_ptr uint32_t* dt = x_u32 + (4U * t + j) * 1024U;
                        for (uint32_t i = 0; i < 16U; ++i) {
                            dt[dfbase + dfr + i] = st[sfbase + sfr + i];
                            dt[dfbase + 256U + dfr + i] = st[sfbase + 256U + sfr + i];
                        }
                    }
                } else if (s - 32U < tail_num_rows) {
                    const volatile tt_l1_ptr uint32_t* sr = tail_u32 + (c * 4U + j) * 128U;
                    for (uint32_t t = 0; t < 4U; ++t) {
                        volatile tt_l1_ptr uint32_t* dt = x_u32 + (4U * t + j) * 1024U;
                        for (uint32_t i = 0; i < 16U; ++i) {
                            dt[dfbase + dfr + i] = sr[t * 32U + i];
                            dt[dfbase + 256U + dfr + i] = sr[t * 32U + 16U + i];
                        }
                    }
                } else {
                    for (uint32_t t = 0; t < 4U; ++t) {
                        volatile tt_l1_ptr uint32_t* dt = x_u32 + (4U * t + j) * 1024U;
                        for (uint32_t i = 0; i < 16U; ++i) {
                            dt[dfbase + dfr + i] = 0U;
                            dt[dfbase + 256U + dfr + i] = 0U;
                        }
                    }
                }
            }
        }
        cb_push_back(CB_X, 16);
    }

    // 6. Widen cos/sin hi+lo for compacted closing rows while TRISC computes mean + RMSNorm + tiles 0..1.
    {
        DeviceZoneScopedN("qip_kr_widen_rope");
        widen_rope_table(rope_raw, CB_COS_HI, closing_count);
        widen_rope_table(rope_raw + ROPE_SLAB_BYTES, CB_COS_LO, closing_count);
        widen_rope_table(rope_raw + 2U * ROPE_SLAB_BYTES, CB_SIN_HI, closing_count);
        widen_rope_table(rope_raw + 3U * ROPE_SLAB_BYTES, CB_SIN_LO, closing_count);
    }
}
