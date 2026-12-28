// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_prep: BRISC (NOC_1) writer shared by K cores (2 cores, head g = 0..1) and V cores (2 cores, head g = 0..1).
//   1. Immediately reads live_rows_table (if present) and kv_rows [64] at startup, filtering valid rows for head g
//      (r < active_rows and dst_row < total_kv_rows; skip_row = 0xFFFFFFFF is skipped).
//   2. If all valid rows for head g are skip_row, drains cb_in and performs zero state reads/writes.
//   3. Prefetches the 8 BFP8_b tiles of the first valid tile row held = dst_row >> 5 while qk_reader/TRISC run.
//   4. Single-tile-row fast path (always hit for m1 and single-tile Verify Windows): streams tile-by-tile (k = 0..7)
//      as cb_in advances, patching all valid rows with tile_row_write's exact integer pack_bfp8_face_row and issuing
//      noc_async_write_page overlapped with TRISC.
//   5. Multi-tile-row general path: waits for all 8 tiles of cb_in and walks valid rows with a held tile-row cache
//      (issuing noc_async_write_barrier before switching tiles so revisiting a tile under permutation is exact).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t HEAD_TILES = 8U;
constexpr uint32_t BF16_TILE_BYTES = 2048U;
constexpr uint32_t BFP8_TILE_BYTES = 1088U;
constexpr uint32_t FACE_VALUES = 256U;

// Exact BFP8_b face-row packer matching src/ops/tile_row_write/kernels/tile_row_write.cpp
// and tt-metal convert_u32_to_bfp<Bfp8_b, false>.
inline void pack_bfp8_face_row(
    const volatile tt_l1_ptr uint16_t* in, volatile tt_l1_ptr uint8_t* exponent, volatile tt_l1_ptr uint8_t* out) {
    uint16_t v[16];
    uint32_t shared = 0;
    for (uint32_t j = 0; j < 16U; ++j) {
        v[j] = in[j];
        const uint32_t e = (v[j] >> 7) & 0xFFU;
        shared = e > shared ? e : shared;
    }
    *exponent = static_cast<uint8_t>(shared);
    for (uint32_t j = 0; j < 16U; ++j) {
        const uint32_t e = (v[j] >> 7) & 0xFFU;
        if (e == 0U) {
            out[j] = 0;
            continue;
        }
        const uint32_t diff = shared - e;
        uint32_t m = (1U << 23) | ((v[j] & 0x7FU) << 16);
        m = diff < 32U ? (m >> diff) : 0U;
        const uint32_t round = m & 0x1FFFFU;
        m >>= 17;
        if (round > 0x10000U || (round == 0x10000U && (m & 1U) != 0U)) {
            ++m;
        }
        m = m > 127U ? 127U : m;
        const uint32_t sign = (m == 0U) ? 0U : ((v[j] >> 15) & 1U);
        out[j] = static_cast<uint8_t>((sign << 7) | m);
    }
}

inline void patch_tile_row(uint32_t tile_l1, const volatile tt_l1_ptr uint16_t* in_tile, uint32_t r, uint32_t dst_i) {
    const uint32_t dst_fr = dst_i & 15U;
    const uint32_t src_fr = r & 15U;
    for (uint32_t h = 0; h < 2U; ++h) {
        const uint32_t src_face = (r >> 4) * 2U + h;
        const uint32_t dst_face = (dst_i >> 4) * 2U + h;
        const volatile tt_l1_ptr uint16_t* in16 = in_tile + src_face * FACE_VALUES + src_fr * 16U;
        const uint32_t dst_at = dst_face * FACE_VALUES + dst_fr * 16U;
        pack_bfp8_face_row(
            in16,
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile_l1 + dst_face * 16U + dst_fr),
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile_l1 + 64U + dst_at));
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_IN = get_compile_time_arg_val(0);
    constexpr uint32_t CB_SCRATCH = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(2);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(3);
    constexpr uint32_t KV_ROWS_READ_BYTES = get_compile_time_arg_val(4);

    constexpr auto state_args = TensorAccessorArgs<5>();
    constexpr auto kv_rows_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<kv_rows_args.next_compile_time_args_offset()>();

    const uint32_t state_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_rows_addr = get_arg_val<uint32_t>(1);
    const uint32_t live_addr = get_arg_val<uint32_t>(2);
    const uint32_t total_kv_rows = get_arg_val<uint32_t>(3);
    const uint32_t head = get_arg_val<uint32_t>(4);

    const uint32_t scratch_base = get_write_ptr(CB_SCRATCH);
    const uint32_t live_l1 = scratch_base;
    const uint32_t kv_rows_l1 = scratch_base + 64U;
    const uint32_t tiles_l1 = scratch_base + 320U;

    const auto state_acc = TensorAccessor(state_args, state_addr);
    const auto kv_rows_acc = TensorAccessor(kv_rows_args, kv_rows_addr);

    // 1. Read live_rows_table (if present) and kv_rows [64] immediately at startup.
    {
        DeviceZoneScopedN("qp_kvw_meta");
        if constexpr (HAS_LIVE_ROWS == 1) {
            const auto live_acc = TensorAccessor(live_args, live_addr);
            constexpr uint32_t LIVE_READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
            noc_async_read(live_acc.get_noc_addr(0), live_l1, LIVE_READ_BYTES);
        }
        noc_async_read(kv_rows_acc.get_noc_addr(0), kv_rows_l1, KV_ROWS_READ_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS == 1) {
        m_live = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(live_l1)[0];
    }
    const uint32_t active_rows = (m_live >= 1U && m_live <= 16U) ? m_live : 32U;

    const auto* kv_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(kv_rows_l1) + head * 32U;
    uint8_t valid_r[32];
    uint32_t valid_dst[32];
    uint32_t valid_count = 0;
    uint32_t first_tr = 0;
    bool single_tile_row = true;

    for (uint32_t r = 0; r < active_rows; ++r) {
        const uint32_t dst_row = kv_ptr[r];
        if (dst_row >= total_kv_rows) {
            continue;
        }
        const uint32_t tr = dst_row >> 5;
        if (valid_count == 0U) {
            first_tr = tr;
        } else if (tr != first_tr) {
            single_tile_row = false;
        }
        valid_r[valid_count] = static_cast<uint8_t>(r);
        valid_dst[valid_count] = dst_row;
        ++valid_count;
    }

    // 2. All rows skipped: drain cb_in without touching state.
    if (valid_count == 0U) {
        cb_wait_front(CB_IN, HEAD_TILES);
        cb_pop_front(CB_IN, HEAD_TILES);
        return;
    }

    // 3. Prefetch the 8 BFP8_b tiles of the first valid tile row while qk_reader/TRISC run.
    uint32_t held = first_tr;
    {
        DeviceZoneScopedN("qp_kvw_prefetch");
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            noc_async_read_page(held * HEAD_TILES + k, state_acc, tiles_l1 + k * BFP8_TILE_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    // 4. Patch and write back.
    if (single_tile_row) {
        DeviceZoneScopedN("qp_kvw_stream_single");
        const uint32_t in_base = get_read_ptr(CB_IN);
        for (uint32_t k = 0; k < HEAD_TILES; ++k) {
            cb_wait_front(CB_IN, k + 1U);
            invalidate_l1_cache();
            const uint32_t tile_l1 = tiles_l1 + k * BFP8_TILE_BYTES;
            const auto* in_tile = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(in_base + k * BF16_TILE_BYTES);
            for (uint32_t v = 0; v < valid_count; ++v) {
                patch_tile_row(tile_l1, in_tile, valid_r[v], valid_dst[v] & 31U);
            }
            noc_async_write_page(held * HEAD_TILES + k, state_acc, tile_l1);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_IN, HEAD_TILES);
        return;
    }

    // 5. Multi-tile-row general path.
    {
        DeviceZoneScopedN("qp_kvw_multi");
        cb_wait_front(CB_IN, HEAD_TILES);
        invalidate_l1_cache();
        const uint32_t in_base = get_read_ptr(CB_IN);

        auto write_back = [&]() {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                noc_async_write_page(held * HEAD_TILES + k, state_acc, tiles_l1 + k * BFP8_TILE_BYTES);
            }
            noc_async_write_barrier();
        };

        for (uint32_t v = 0; v < valid_count; ++v) {
            const uint32_t r = valid_r[v];
            const uint32_t dst_row = valid_dst[v];
            const uint32_t tr = dst_row >> 5;
            if (tr != held) {
                write_back();
                held = tr;
                for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                    noc_async_read_page(held * HEAD_TILES + k, state_acc, tiles_l1 + k * BFP8_TILE_BYTES);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            const uint32_t dst_i = dst_row & 31U;
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                const uint32_t tile_l1 = tiles_l1 + k * BFP8_TILE_BYTES;
                const auto* in_tile =
                    reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(in_base + k * BF16_TILE_BYTES);
                patch_tile_row(tile_l1, in_tile, r, dst_i);
            }
        }
        write_back();
        cb_pop_front(CB_IN, HEAD_TILES);
    }
}
