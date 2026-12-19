// SPDX-License-Identifier: Apache-2.0
//
// ttiom qsa_index_prep: BRISC (NOC_1) writer for K core (core 4).
//   1. Waits on cb_tail_handoff from k_reader (strictly after all pre-step tail_state reads completed).
//   2. Copies extracted FP32 raw_k rows bitwise into tail_state[tail_rows[r]].
//   3. When closing_count == 0, exits immediately with zero pooled_state reads or writes.
//   4. When closing_count > 0, prefetches the first pooled_state BFP8_b tile row while TRISC computes,
//      waits on cb_out (4 BF16 tiles), and patches each closing row into pooled_state in place using
//      tile_row_write's exact integer pack_bfp8_face_row and held tile-row cache.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t TAIL_ROW_BYTES = 512U;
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

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_TAIL_HANDOFF = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t CB_POOLED_SCRATCH = get_compile_time_arg_val(2);

    constexpr auto tail_args = TensorAccessorArgs<3>();
    constexpr auto pooled_args = TensorAccessorArgs<tail_args.next_compile_time_args_offset()>();

    const uint32_t tail_state_addr = get_arg_val<uint32_t>(0);
    const uint32_t pooled_state_addr = get_arg_val<uint32_t>(1);

    cb_wait_front(CB_TAIL_HANDOFF, 1);
    invalidate_l1_cache();

    const uint32_t ho_base = get_read_ptr(CB_TAIL_HANDOFF);
    const auto* ho_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ho_base);
    const uint32_t tail_count = ho_u32[0];
    const uint32_t closing_count = ho_u32[1];
    const auto* tail_dst_rows = ho_u32 + 16U;
    const auto* closing_pooled_rows = ho_u32 + 48U;
    const uint32_t raw_k_base = ho_base + 320U;

    const auto tail_acc = TensorAccessor(tail_args, tail_state_addr);
    const auto pooled_acc = TensorAccessor(pooled_args, pooled_state_addr);
    const uint32_t scratch = get_write_ptr(CB_POOLED_SCRATCH);

    constexpr uint32_t NONE = 0xFFFF'FFFFU;
    uint32_t held = NONE;

    // 1. Write tail_state rows; in parallel, prefetch the first pooled_state tile row if closing.
    {
        DeviceZoneScopedN("qip_kw_tail_write");
        for (uint32_t i = 0; i < tail_count; ++i) {
            noc_async_write_page(tail_dst_rows[i], tail_acc, raw_k_base + i * TAIL_ROW_BYTES);
        }
        if (closing_count > 0U) {
            held = closing_pooled_rows[0] >> 5;
            for (uint32_t k = 0; k < 4U; ++k) {
                noc_async_read_page(held * 4U + k, pooled_acc, scratch + k * BFP8_TILE_BYTES);
            }
        }
        if (tail_count > 0U) {
            noc_async_write_barrier();
        }
    }

    if (closing_count == 0U) {
        cb_pop_front(CB_TAIL_HANDOFF, 1);
        return;
    }

    // 2. Wait for prefetched pooled_state tile row and TRISC's 4 BF16 output tiles, then patch in place.
    {
        DeviceZoneScopedN("qip_kw_pooled_patch");
        noc_async_read_barrier();
        cb_wait_front(CB_OUT, 4);
        invalidate_l1_cache();

        const uint32_t out_base = get_read_ptr(CB_OUT);
        auto write_back = [&]() {
            for (uint32_t k = 0; k < 4U; ++k) {
                noc_async_write_page(held * 4U + k, pooled_acc, scratch + k * BFP8_TILE_BYTES);
            }
            noc_async_write_barrier();
        };

        for (uint32_t c = 0; c < closing_count; ++c) {
            const uint32_t dst_row = closing_pooled_rows[c];
            const uint32_t tr = dst_row >> 5;
            if (tr != held) {
                if (held != NONE) {
                    write_back();
                }
                held = tr;
                for (uint32_t k = 0; k < 4U; ++k) {
                    noc_async_read_page(held * 4U + k, pooled_acc, scratch + k * BFP8_TILE_BYTES);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }

            const uint32_t dst_i = dst_row & 31U;
            const uint32_t dst_fr = dst_i & 15U;
            const uint32_t src_fr = c & 15U;
            for (uint32_t k = 0; k < 4U; ++k) {
                const uint32_t tile_l1 = scratch + k * BFP8_TILE_BYTES;
                const auto* out_tile =
                    reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(out_base + k * BF16_TILE_BYTES);
                for (uint32_t h = 0; h < 2U; ++h) {
                    const uint32_t src_face = (c >> 4) * 2U + h;
                    const uint32_t dst_face = (dst_i >> 4) * 2U + h;
                    const volatile tt_l1_ptr uint16_t* in16 = out_tile + src_face * FACE_VALUES + src_fr * 16U;
                    const uint32_t dst_at = dst_face * FACE_VALUES + dst_fr * 16U;
                    pack_bfp8_face_row(
                        in16,
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile_l1 + dst_face * 16U + dst_fr),
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile_l1 + 64U + dst_at));
                }
            }
        }
        if (held != NONE) {
            write_back();
        }
    }

    cb_pop_front(CB_OUT, 4);
    cb_pop_front(CB_TAIL_HANDOFF, 1);
}
