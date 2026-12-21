// SPDX-License-Identifier: Apache-2.0
//
// Adapted from src/ops/dense_stream/kernels/nmajor_writer.cpp, itself adapted from
// src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/kernels_mega/direct_nmajor_dm.cpp (Apache-2.0).
// Q8 code matmul writer (BRISC, NOC_1): activation fanout (compact live rows <= 4, full 32 rows, L1-sharded or
// DRAM interleaved with a 32-row batch offset) and output write.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t IN0_TILE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t IN0_IS_SHARDED = get_compile_time_arg_val(5);
    constexpr uint32_t OUT_IS_SHARDED = get_compile_time_arg_val(6);
    constexpr uint32_t M_LIVE = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_IN0 = get_compile_time_arg_val(8);
    constexpr uint32_t NT = get_compile_time_arg_val(9);

    constexpr auto in0_args = TensorAccessorArgs<10>();
    constexpr auto out_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t n_start = get_arg_val<uint32_t>(2);
    const uint32_t n_end = get_arg_val<uint32_t>(3);
    const uint32_t out_tile_base = get_arg_val<uint32_t>(4);
    const uint32_t cid = get_arg_val<uint32_t>(5);
    const uint32_t n_dsts = get_arg_val<uint32_t>(6);
    const uint32_t row_tile_offset = get_arg_val<uint32_t>(7);

    {
        DeviceZoneScopedN("q8_in0_fanout");
        cb_reserve_back(CB_IN0, KT);
        if constexpr (IN0_IS_SHARDED == 0) {
            const uint32_t cb0_base = get_write_ptr(CB_IN0);
            constexpr uint32_t FACE_BYTES = IN0_TILE_BYTES / 4;
            constexpr uint32_t ROW_BYTES = FACE_BYTES / 16;
            constexpr uint32_t LIVE_BYTES = M_LIVE * ROW_BYTES;
            constexpr uint32_t FACE_STRIDE = (LIVE_BYTES + 63U) & ~63U;
            constexpr uint32_t COMPACT_TILE_BYTES = 2 * FACE_STRIDE;
            constexpr uint32_t XFER_BYTES = (M_LIVE <= 4) ? (KT * COMPACT_TILE_BYTES) : (KT * IN0_TILE_BYTES);
            const uint32_t sem0_addr = get_semaphore(SEM_IN0);
            volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
            const uint32_t x_page0 = row_tile_offset * KT;

            if (cid == 0) {
                const auto in0_acc = TensorAccessor(in0_args, in0_addr, IN0_TILE_BYTES);
                if constexpr (M_LIVE <= 4) {
                    for (uint32_t k = 0; k < KT; ++k) {
                        const uint64_t tile_noc = in0_acc.get_noc_addr(x_page0 + k);
                        const uint32_t dst = cb0_base + k * COMPACT_TILE_BYTES;
                        noc_async_read(tile_noc, dst, LIVE_BYTES);
                        noc_async_read(tile_noc + FACE_BYTES, dst + FACE_STRIDE, LIVE_BYTES);
                    }
                } else {
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(x_page0 + k, in0_acc, cb0_base + k * IN0_TILE_BYTES);
                    }
                }
                noc_async_read_barrier();

                if (n_dsts > 0) {
                    for (uint32_t i = 0; i < n_dsts; ++i) {
                        const uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                        const uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                        noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES);
                    }
                    noc_async_write_barrier();
                    for (uint32_t i = 0; i < n_dsts; ++i) {
                        const uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                        const uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                        noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                    }
                    noc_async_atomic_barrier();
                }
            } else {
                noc_semaphore_wait_min(sem0, 1);
                noc_semaphore_set(sem0, 0);
                if (n_dsts > 0) {
                    for (uint32_t i = 0; i < n_dsts; ++i) {
                        const uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                        const uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                        noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES);
                    }
                    noc_async_write_barrier();
                    for (uint32_t i = 0; i < n_dsts; ++i) {
                        const uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                        const uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                        noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                    }
                    noc_async_atomic_barrier();
                }
            }

            if constexpr (M_LIVE <= 4) {
                constexpr uint32_t LIVE_WORDS = LIVE_BYTES / 4;
                constexpr uint32_t FACE_STRIDE_W = FACE_STRIDE / 4;
                uint32_t* base = reinterpret_cast<uint32_t*>(cb0_base);
                for (int32_t k = static_cast<int32_t>(KT) - 1; k >= 1; --k) {
                    const uint32_t uk = static_cast<uint32_t>(k);
                    const uint32_t src_w = uk * (COMPACT_TILE_BYTES / 4);
                    const uint32_t dst_f0 = uk * (IN0_TILE_BYTES / 4);
                    const uint32_t dst_f1 = dst_f0 + (FACE_BYTES / 4);
                    for (uint32_t w = 0; w < LIVE_WORDS; ++w) {
                        base[dst_f0 + w] = base[src_w + w];
                        base[dst_f1 + w] = base[src_w + FACE_STRIDE_W + w];
                    }
                }
                constexpr uint32_t F1_W = FACE_BYTES / 4;
                for (uint32_t w = 0; w < LIVE_WORDS; ++w) {
                    base[F1_W + w] = base[FACE_STRIDE_W + w];
                }
            }
        }
        cb_push_back(CB_IN0, KT);
    }

    if constexpr (OUT_IS_SHARDED == 0) {
        if (n_start < n_end) {
            DeviceZoneScopedN("q8_out_wr");
            const auto out_acc = TensorAccessor(out_args, out_addr, OUT_TILE_BYTES);
            const uint32_t out_page0 = row_tile_offset * NT + out_tile_base;
            for (uint32_t n = n_start; n < n_end; ++n) {
                cb_wait_front(CB_OUT, 1);
                noc_async_write_page(out_page0 + n, out_acc, get_read_ptr(CB_OUT));
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, 1);
            }
        }
    }
}
