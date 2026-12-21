// SPDX-License-Identifier: Apache-2.0
// Shared BRISC activation fanout + live-row compaction for dense_stream writers (prepended to
// nmajor_writer.cpp and splitk_writer.cpp).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

// Loads the KT activation tiles into CB_IN0 (core 0 reads DRAM, compacting live rows when M_LIVE <= 4; peers wait
// on SEM_IN0), fans the payload out through the caller's 2-level destination list, and scatters the compact live
// rows backwards into full TILE positions in local L1. `dst_base` is the runtime-arg index of the (x, y) pairs.
template <
    uint32_t CB_IN0,
    uint32_t KT,
    uint32_t IN0_TILE_BYTES,
    uint32_t IN0_IS_SHARDED,
    uint32_t M_LIVE,
    uint32_t SEM_IN0,
    uint32_t WRITE_NOC,
    uint32_t IN0_ARGS_OFFSET>
FORCE_INLINE void ds_fanout_in0(uint32_t in0_addr, uint32_t cid, uint32_t n_dsts, uint32_t dst_base) {
    DeviceZoneScopedN("ds_in0_fanout");
    cb_reserve_back(CB_IN0, KT);
    if constexpr (IN0_IS_SHARDED == 0) {
        constexpr auto in0_args = TensorAccessorArgs<IN0_ARGS_OFFSET>();
        const uint32_t cb0_base = get_write_ptr(CB_IN0);
        constexpr uint32_t FACE_BYTES = IN0_TILE_BYTES / 4;
        constexpr uint32_t ROW_BYTES = FACE_BYTES / 16;
        constexpr uint32_t LIVE_BYTES = M_LIVE * ROW_BYTES;
        // Blackhole DRAM reads require matching 64-byte alignment on src and dst.
        constexpr uint32_t FACE_STRIDE = (LIVE_BYTES + 63U) & ~63U;
        constexpr uint32_t COMPACT_TILE_BYTES = 2 * FACE_STRIDE;
        constexpr uint32_t XFER_BYTES = (M_LIVE <= 4) ? (KT * COMPACT_TILE_BYTES) : (KT * IN0_TILE_BYTES);
        const uint32_t sem0_addr = get_semaphore(SEM_IN0);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

        if (cid == 0) {
            const auto in0_acc = TensorAccessor(in0_args, in0_addr, IN0_TILE_BYTES);
            if constexpr (M_LIVE <= 4) {
                // Read only live rows 0..M_LIVE-1 of faces 0 and 1 contiguously into [cb0_base, cb0_base +
                // XFER_BYTES).
                for (uint32_t k = 0; k < KT; ++k) {
                    const uint64_t tile_noc = in0_acc.get_noc_addr(k);
                    const uint32_t dst = cb0_base + k * COMPACT_TILE_BYTES;
                    noc_async_read(tile_noc, dst, LIVE_BYTES, WRITE_NOC);
                    noc_async_read(tile_noc + FACE_BYTES, dst + FACE_STRIDE, LIVE_BYTES, WRITE_NOC);
                }
            } else {
                for (uint32_t k = 0; k < KT; ++k) {
                    noc_async_read_page(k, in0_acc, cb0_base + k * IN0_TILE_BYTES, 0, WRITE_NOC);
                }
            }
            noc_async_read_barrier(WRITE_NOC);

            for (uint32_t i = 0; i < n_dsts; ++i) {
                const uint32_t dx = get_arg_val<uint32_t>(dst_base + i * 2);
                const uint32_t dy = get_arg_val<uint32_t>(dst_base + i * 2 + 1);
                noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES, WRITE_NOC);
                noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1, WRITE_NOC);
            }
            if (n_dsts > 0) {
                noc_async_write_barrier(WRITE_NOC);
            }
        } else {
            noc_semaphore_wait_min(sem0, 1);
            noc_semaphore_set(sem0, 0);
            if (n_dsts > 0) {
                for (uint32_t i = 0; i < n_dsts; ++i) {
                    const uint32_t dx = get_arg_val<uint32_t>(dst_base + i * 2);
                    const uint32_t dy = get_arg_val<uint32_t>(dst_base + i * 2 + 1);
                    noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES, WRITE_NOC);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1, WRITE_NOC);
                }
                noc_async_write_barrier(WRITE_NOC);
            }
        }

        // Scatter compact live rows backwards into full TILE positions in local L1 (zero overlap).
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
            // k == 0: face 0 is already at offset 0; copy face 1 into FACE_BYTES.
            constexpr uint32_t F1_W = FACE_BYTES / 4;
            for (uint32_t w = 0; w < LIVE_WORDS; ++w) {
                base[F1_W + w] = base[FACE_STRIDE_W + w];
            }
        }
    }
    cb_push_back(CB_IN0, KT);
}
