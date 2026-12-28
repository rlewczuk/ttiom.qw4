// SPDX-License-Identifier: Apache-2.0
// Shared BRISC activation fanout + live-row compaction for dense_stream writers (prepended to
// nmajor_writer.cpp and splitk_writer.cpp).

#include <cstdint>
#include <utility>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

template <uint32_t Offset, uint32_t... Is>
FORCE_INLINE void ds_load_ct_u32(uint32_t* dst, std::integer_sequence<uint32_t, Is...>) {
    ((dst[Is] = get_compile_time_arg_val(Offset + Is)), ...);
}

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
    uint32_t IN0_ARGS_OFFSET,
    uint32_t PEER_CT_OFFSET = 0>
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
        constexpr uint32_t XFER_BYTES = (M_LIVE <= 16) ? (KT * COMPACT_TILE_BYTES) : (KT * IN0_TILE_BYTES);
        const uint32_t sem0_addr = get_semaphore(SEM_IN0);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

        if (cid == 0) {
            const auto in0_acc = TensorAccessor(in0_args, in0_addr, IN0_TILE_BYTES);
            if constexpr (M_LIVE <= 16) {
                // Read only live rows 0..M_LIVE-1 of faces 0 and 1 contiguously into [cb0_base, cb0_base +
                // XFER_BYTES).
                for (uint32_t k = 0; k < KT; ++k) {
                    const uint64_t tile_noc = in0_acc.get_noc_addr(k);
                    const uint32_t dst = cb0_base + k * COMPACT_TILE_BYTES;
                    noc_async_read(tile_noc, dst, FACE_STRIDE, WRITE_NOC);
                    noc_async_read(tile_noc + FACE_BYTES, dst + FACE_STRIDE, FACE_STRIDE, WRITE_NOC);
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
        if constexpr (M_LIVE <= 16) {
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
            // k == 0: face 0 is already at offset 0; copy face 1 backwards into FACE_BYTES (overlap-free for all M_LIVE
            // <= 16).
            constexpr uint32_t F1_W = FACE_BYTES / 4;
            if constexpr (F1_W != FACE_STRIDE_W) {
                for (int32_t w = static_cast<int32_t>(LIVE_WORDS) - 1; w >= 0; --w) {
                    base[F1_W + static_cast<uint32_t>(w)] = base[FACE_STRIDE_W + static_cast<uint32_t>(w)];
                }
            }
        }
    } else if constexpr (IN0_IS_SHARDED == 2) {
        const uint32_t cb0_base = get_write_ptr(CB_IN0);
        constexpr uint32_t N_CORES = get_compile_time_arg_val(PEER_CT_OFFSET);
        constexpr uint32_t SHARD_TILES = KT / N_CORES;
        constexpr uint32_t SHARD_BYTES = SHARD_TILES * IN0_TILE_BYTES;
        const uint32_t my_dst = cb0_base + cid * SHARD_BYTES;
        constexpr uint32_t FACE_BYTES = IN0_TILE_BYTES / 4U;
        constexpr uint32_t ROW_BYTES = FACE_BYTES / 16U;
        constexpr uint32_t LIVE_BYTES = M_LIVE * ROW_BYTES;
        constexpr uint32_t LIVE_SPAN = FACE_BYTES + LIVE_BYTES;
        const uint32_t sem0_addr = get_semaphore(SEM_IN0);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

        uint32_t peers[N_CORES];
        ds_load_ct_u32<PEER_CT_OFFSET + 1U>(peers, std::make_integer_sequence<uint32_t, N_CORES>{});

        // Send our shard to peers in staggered ring order first so peer traffic starts immediately, then copy our
        // local shard via noc_async_read (drained independently of outgoing peer writes) and wait for incoming peer
        // shards before pushing CB_IN0 (outgoing write ACKs overlap with compute and drain before writer exit).
        for (uint32_t step = 1U; step < N_CORES; ++step) {
            uint32_t dst_id = cid + step;
            if (dst_id >= N_CORES) {
                dst_id -= N_CORES;
            }
            const uint32_t packed = peers[dst_id];
            const uint32_t dx = packed >> 16U;
            const uint32_t dy = packed & 0xFFFFU;
            if constexpr (M_LIVE <= 16U && IN0_TILE_BYTES <= 2048U) {
                noc_async_write_one_packet_set_state(get_noc_addr(dx, dy, 0), LIVE_SPAN, WRITE_NOC);
                for (uint32_t t = 0; t < SHARD_TILES; ++t) {
                    const uint32_t src = in0_addr + t * IN0_TILE_BYTES;
                    const uint32_t dst = my_dst + t * IN0_TILE_BYTES;
                    noc_async_write_one_packet_with_state(src, dst, WRITE_NOC);
                }
            } else if constexpr (M_LIVE <= 16U) {
                noc_async_write_one_packet_set_state(get_noc_addr(dx, dy, 0), LIVE_BYTES, WRITE_NOC);
                for (uint32_t t = 0; t < SHARD_TILES; ++t) {
                    const uint32_t src = in0_addr + t * IN0_TILE_BYTES;
                    const uint32_t dst = my_dst + t * IN0_TILE_BYTES;
                    noc_async_write_one_packet_with_state(src, dst, WRITE_NOC);
                    noc_async_write_one_packet_with_state(src + FACE_BYTES, dst + FACE_BYTES, WRITE_NOC);
                }
            } else {
                noc_async_write(in0_addr, get_noc_addr(dx, dy, my_dst), SHARD_BYTES, WRITE_NOC);
            }
            noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1, WRITE_NOC);
        }
        {
            const uint32_t self_packed = peers[cid];
            const uint32_t sx = self_packed >> 16U;
            const uint32_t sy = self_packed & 0xFFFFU;
            if constexpr (M_LIVE <= 16U && IN0_TILE_BYTES <= 2048U) {
                noc_async_read_one_packet_set_state(get_noc_addr(sx, sy, 0), LIVE_SPAN, WRITE_NOC);
                for (uint32_t t = 0; t < SHARD_TILES; ++t) {
                    const uint32_t src = in0_addr + t * IN0_TILE_BYTES;
                    const uint32_t dst = my_dst + t * IN0_TILE_BYTES;
                    noc_async_read_one_packet_with_state(src, dst, WRITE_NOC);
                }
            } else if constexpr (M_LIVE <= 16U) {
                noc_async_read_one_packet_set_state(get_noc_addr(sx, sy, 0), LIVE_BYTES, WRITE_NOC);
                for (uint32_t t = 0; t < SHARD_TILES; ++t) {
                    const uint32_t src = in0_addr + t * IN0_TILE_BYTES;
                    const uint32_t dst = my_dst + t * IN0_TILE_BYTES;
                    noc_async_read_one_packet_with_state(src, dst, WRITE_NOC);
                    noc_async_read_one_packet_with_state(src + FACE_BYTES, dst + FACE_BYTES, WRITE_NOC);
                }
            } else {
                noc_async_read(get_noc_addr(sx, sy, in0_addr), my_dst, SHARD_BYTES, WRITE_NOC);
            }
            noc_async_read_barrier(WRITE_NOC);
        }
        if constexpr (N_CORES > 1U) {
            noc_semaphore_wait_min(sem0, N_CORES - 1U);
            noc_semaphore_set(sem0, 0);
        }
    }
    cb_push_back(CB_IN0, KT);
}
