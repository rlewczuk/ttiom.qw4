// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): dynamic live_rows_table read, Direct16c L1 gather or DRAM fanout of x,
// and DRAM output writes with inline QGate -> (q, gate) head-interleaved split.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbLive = 4;
constexpr uint32_t kCbOutFp32 = 16;
constexpr uint32_t kCbOutBf16 = 17;

constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kFp32FaceBytes = 1024U;
constexpr uint32_t kFp32RowBytes = 64U;
constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint32_t kBf16FaceBytes = 512U;
constexpr uint32_t kBf16RowBytes = 32U;

FORCE_INLINE void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16U;
    y = packed & 0xFFFFU;
}

template <bool IsL1, uint32_t ShardOff, uint32_t In0TileBytes>
struct L1ShardGatherer {
    static FORCE_INLINE void run(uint32_t, uint32_t, uint32_t, bool, uint32_t) {}
};

template <uint32_t ShardOff, uint32_t In0TileBytes>
struct L1ShardGatherer<true, ShardOff, In0TileBytes> {
    static FORCE_INLINE void run(
        uint32_t cid, uint32_t x_addr, uint32_t cb0_base, bool fast_live, uint32_t in0_live_bytes) {
        constexpr uint32_t kFaceBytes = In0TileBytes / 4U;
        constexpr uint32_t kShardBytes = 4U * In0TileBytes;
        const uint32_t shard_xy[16] = {
            get_compile_time_arg_val(ShardOff + 0),
            get_compile_time_arg_val(ShardOff + 1),
            get_compile_time_arg_val(ShardOff + 2),
            get_compile_time_arg_val(ShardOff + 3),
            get_compile_time_arg_val(ShardOff + 4),
            get_compile_time_arg_val(ShardOff + 5),
            get_compile_time_arg_val(ShardOff + 6),
            get_compile_time_arg_val(ShardOff + 7),
            get_compile_time_arg_val(ShardOff + 8),
            get_compile_time_arg_val(ShardOff + 9),
            get_compile_time_arg_val(ShardOff + 10),
            get_compile_time_arg_val(ShardOff + 11),
            get_compile_time_arg_val(ShardOff + 12),
            get_compile_time_arg_val(ShardOff + 13),
            get_compile_time_arg_val(ShardOff + 14),
            get_compile_time_arg_val(ShardOff + 15),
        };
        const uint32_t live_span = kFaceBytes + in0_live_bytes;
        for (uint32_t step = 0; step < 16U; ++step) {
            const uint32_t s = (cid + step) & 15U;
            uint32_t sx = 0;
            uint32_t sy = 0;
            unpack_xy(shard_xy[s], sx, sy);
            const uint32_t dst_shard = cb0_base + s * kShardBytes;
            if (fast_live) {
                noc_async_read_one_packet_set_state(get_noc_addr(sx, sy, 0), live_span);
                for (uint32_t t = 0; t < 4U; ++t) {
                    const uint32_t toff = t * In0TileBytes;
                    noc_async_read_one_packet_with_state(x_addr + toff, dst_shard + toff);
                }
            } else {
                noc_async_read(get_noc_addr(sx, sy, x_addr), dst_shard, kShardBytes);
            }
        }
        noc_async_read_barrier();
    }
};

template <typename Acc>
FORCE_INLINE void write_plain_block(
    uint32_t cb_out,
    const Acc& acc,
    uint32_t ns,
    uint32_t ne,
    uint32_t out_base,
    bool fast_live,
    uint32_t tile_bytes,
    uint32_t face_bytes,
    uint32_t live_bytes) {
    for (uint32_t nl = ns; nl < ne; ++nl) {
        const uint32_t tile_idx = out_base + nl;
        cb_wait_front(cb_out, 1);
        const uint32_t rd = get_read_ptr(cb_out);
        const uint64_t tile_noc = acc.get_noc_addr(tile_idx);
        if (fast_live) {
            noc_async_write(rd, tile_noc, live_bytes);
            noc_async_write(rd + face_bytes, tile_noc + face_bytes, live_bytes);
        } else {
            noc_async_write(rd, tile_noc, tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t IN0_TILE_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t IN0_IS_L1_SHARDED = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(3);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t SEM_IN0 = get_compile_time_arg_val(5);

    constexpr auto in0_args = TensorAccessorArgs<6>();
    constexpr auto q_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto ix_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<ix_args.next_compile_time_args_offset()>();
    constexpr uint32_t kShardOff = live_args.next_compile_time_args_offset();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gate_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t ix_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(6);

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t ns0 = get_arg_val<uint32_t>(1);
    const uint32_t ne0 = get_arg_val<uint32_t>(2);
    const uint32_t ob0 = get_arg_val<uint32_t>(3);
    const uint32_t ns1 = get_arg_val<uint32_t>(4);
    const uint32_t ne1 = get_arg_val<uint32_t>(5);
    const uint32_t ob1 = get_arg_val<uint32_t>(6);
    const uint32_t ns2 = get_arg_val<uint32_t>(7);
    const uint32_t ne2 = get_arg_val<uint32_t>(8);
    const uint32_t ob2 = get_arg_val<uint32_t>(9);
    const uint32_t ns3 = get_arg_val<uint32_t>(10);
    const uint32_t ne3 = get_arg_val<uint32_t>(11);
    const uint32_t ob3 = get_arg_val<uint32_t>(12);

    // 1. Dynamic M_live from optional live_rows_table (1..16 -> live-face; 0, >16, or omitted -> 32 rows).
    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_reserve_back(kCbLive, 1);
        const uint32_t live_l1 = get_write_ptr(kCbLive);
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        noc_async_read(live_acc.get_noc_addr(0), live_l1, 4U);
        noc_async_read_barrier();
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_l1);
        cb_push_back(kCbLive, 1);
        cb_wait_front(kCbLive, 1);
        cb_pop_front(kCbLive, 1);
    }
    const bool fast_live = (m_live >= 1U && m_live <= 16U);

    constexpr uint32_t IN0_FACE_BYTES = IN0_TILE_BYTES / 4U;
    constexpr uint32_t IN0_ROW_BYTES = IN0_FACE_BYTES / 16U;
    const uint32_t in0_live_bytes = m_live * IN0_ROW_BYTES;
    const uint32_t fp32_live_bytes = m_live * kFp32RowBytes;
    const uint32_t bf16_live_bytes = ((m_live * kBf16RowBytes) + 63U) & ~63U;

    // 2. Load activation x into CB_IN0 (staggered Direct16c L1 gather or DRAM 2-level fanout tree).
    {
        DeviceZoneScopedN("qsa_dec_in0");
        cb_reserve_back(kCbIn0, KT);
        const uint32_t cb0_base = get_write_ptr(kCbIn0);

        if constexpr (IN0_IS_L1_SHARDED != 0) {
            L1ShardGatherer<IN0_IS_L1_SHARDED != 0, kShardOff, IN0_TILE_BYTES>::run(
                cid, x_addr, cb0_base, fast_live, in0_live_bytes);
        } else {
            const uint32_t n_dsts = get_arg_val<uint32_t>(13);
            // Blackhole DRAM reads require matching 64-byte alignment on src and dst.
            const uint32_t face_stride = (in0_live_bytes + 63U) & ~63U;
            const uint32_t compact_tile_bytes = 2U * face_stride;
            const uint32_t xfer_bytes = fast_live ? (KT * compact_tile_bytes) : (KT * IN0_TILE_BYTES);

            const uint32_t sem0_addr = get_semaphore(SEM_IN0);
            volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

            if (cid == 0) {
                const auto in0_acc = TensorAccessor(in0_args, x_addr, IN0_TILE_BYTES);
                if (fast_live) {
                    for (uint32_t k = 0; k < KT; ++k) {
                        const uint64_t tile_noc = in0_acc.get_noc_addr(k);
                        const uint32_t dst = cb0_base + k * compact_tile_bytes;
                        noc_async_read(tile_noc, dst, face_stride);
                        noc_async_read(tile_noc + IN0_FACE_BYTES, dst + face_stride, face_stride);
                    }
                } else {
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(k, in0_acc, cb0_base + k * IN0_TILE_BYTES);
                    }
                }
                noc_async_read_barrier();

                for (uint32_t i = 0; i < n_dsts; ++i) {
                    uint32_t dx = 0;
                    uint32_t dy = 0;
                    unpack_xy(get_arg_val<uint32_t>(14U + i), dx, dy);
                    noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), xfer_bytes);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                }
                if (n_dsts > 0) {
                    noc_async_write_barrier();
                }
            } else {
                noc_semaphore_wait_min(sem0, 1);
                noc_semaphore_set(sem0, 0);
                if (n_dsts > 0) {
                    for (uint32_t i = 0; i < n_dsts; ++i) {
                        uint32_t dx = 0;
                        uint32_t dy = 0;
                        unpack_xy(get_arg_val<uint32_t>(14U + i), dx, dy);
                        noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), xfer_bytes);
                        noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                    }
                    noc_async_write_barrier();
                }
            }

            if (fast_live) {
                const uint32_t live_words = in0_live_bytes >> 2U;
                const uint32_t face_stride_w = face_stride >> 2U;
                const uint32_t compact_words = compact_tile_bytes >> 2U;
                constexpr uint32_t kTileWords = IN0_TILE_BYTES >> 2U;
                constexpr uint32_t kFaceWords = IN0_FACE_BYTES >> 2U;
                uint32_t* base = reinterpret_cast<uint32_t*>(cb0_base);
                for (int32_t k = static_cast<int32_t>(KT) - 1; k >= 1; --k) {
                    const uint32_t uk = static_cast<uint32_t>(k);
                    const uint32_t src_w = uk * compact_words;
                    const uint32_t dst_f0 = uk * kTileWords;
                    const uint32_t dst_f1 = dst_f0 + kFaceWords;
                    for (uint32_t w = 0; w < live_words; ++w) {
                        base[dst_f0 + w] = base[src_w + w];
                        base[dst_f1 + w] = base[src_w + face_stride_w + w];
                    }
                }
                if (kFaceWords != face_stride_w) {
                    for (int32_t w = static_cast<int32_t>(live_words) - 1; w >= 0; --w) {
                        base[kFaceWords + static_cast<uint32_t>(w)] = base[face_stride_w + static_cast<uint32_t>(w)];
                    }
                }
            }
        }
        cb_push_back(kCbIn0, KT);
    }

    // 3. Stream output writes for QGate (inline q/gate split), K, V (BF16), and IndexQK.
    {
        DeviceZoneScopedN("qsa_dec_wr");
        const auto q_acc = TensorAccessor(q_args, q_addr, kFp32TileBytes);
        const auto gate_acc = TensorAccessor(gate_args, gate_addr, kFp32TileBytes);
        for (uint32_t nl = ns0; nl < ne0; ++nl) {
            const uint32_t t = ob0 + nl;
            const uint32_t head = t >> 4U;
            const uint32_t local = t & 15U;
            const uint32_t dst_col = (head << 3U) | (local & 7U);
            cb_wait_front(kCbOutFp32, 1);
            const uint32_t rd = get_read_ptr(kCbOutFp32);
            const uint64_t tile_noc = (local < 8U) ? q_acc.get_noc_addr(dst_col) : gate_acc.get_noc_addr(dst_col);
            if (fast_live) {
                noc_async_write(rd, tile_noc, fp32_live_bytes);
                noc_async_write(rd + kFp32FaceBytes, tile_noc + kFp32FaceBytes, fp32_live_bytes);
            } else {
                noc_async_write(rd, tile_noc, kFp32TileBytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(kCbOutFp32, 1);
        }

        const auto k_acc = TensorAccessor(k_args, k_addr, kFp32TileBytes);
        write_plain_block(kCbOutFp32, k_acc, ns1, ne1, ob1, fast_live, kFp32TileBytes, kFp32FaceBytes, fp32_live_bytes);

        const auto v_acc = TensorAccessor(v_args, v_addr, kBf16TileBytes);
        write_plain_block(kCbOutBf16, v_acc, ns2, ne2, ob2, fast_live, kBf16TileBytes, kBf16FaceBytes, bf16_live_bytes);

        const auto ix_acc = TensorAccessor(ix_args, ix_addr, kFp32TileBytes);
        write_plain_block(
            kCbOutFp32, ix_acc, ns3, ne3, ob3, fast_live, kFp32TileBytes, kFp32FaceBytes, fp32_live_bytes);

        noc_async_write_barrier();
    }
}
