// SPDX-License-Identifier: Apache-2.0
// Adapted from dense_stream's nmajor_writer.cpp (Apache-2.0): BRISC (NOC_1) activation fanout + multi-block output
// writer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbOutBf16 = 16;
constexpr uint32_t kCbOutFp32 = 17;

FORCE_INLINE void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16U;
    y = packed & 0xFFFFU;
}

template <bool IsL1, uint32_t ShardOff, uint32_t In0TileBytes, uint32_t MLive>
struct L1ShardGatherer {
    static FORCE_INLINE void run(uint32_t, uint32_t, uint32_t) {}
};

template <uint32_t ShardOff, uint32_t In0TileBytes, uint32_t MLive>
struct L1ShardGatherer<true, ShardOff, In0TileBytes, MLive> {
    static FORCE_INLINE void run(uint32_t cid, uint32_t x_addr, uint32_t cb0_base) {
        constexpr uint32_t kFaceBytes = In0TileBytes / 4U;
        constexpr uint32_t kRowBytes = kFaceBytes / 16U;
        constexpr uint32_t kLiveSpan = kFaceBytes + MLive * kRowBytes;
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
        for (uint32_t step = 0; step < 16U; ++step) {
            const uint32_t s = (cid + step) & 15U;
            uint32_t sx = 0;
            uint32_t sy = 0;
            unpack_xy(shard_xy[s], sx, sy);
            const uint32_t dst_shard = cb0_base + s * kShardBytes;
            if constexpr (MLive <= 16U) {
                noc_async_read_one_packet_set_state(get_noc_addr(sx, sy, 0), kLiveSpan);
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

template <uint32_t ArgsOffset>
FORCE_INLINE void write_strip_tiles(
    uint32_t out_addr,
    uint32_t cb_out,
    uint32_t out_tile_bytes,
    uint32_t out_tile_base,
    uint32_t col_count,
    uint32_t write_chunk) {
    constexpr auto out_args = TensorAccessorArgs<ArgsOffset>();
    const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);
    uint32_t c = 0;
    while (c < col_count) {
        const uint32_t rem = col_count - c;
        const uint32_t n = rem < write_chunk ? rem : write_chunk;
        cb_wait_front(cb_out, n);
        uint32_t l1_src = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(out_tile_base + c + i, out_acc, l1_src);
            l1_src += out_tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);
        c += n;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t M_LIVE = get_compile_time_arg_val(1);
    constexpr uint32_t SEM_IN0 = get_compile_time_arg_val(2);
    constexpr uint32_t IN0_IS_L1_SHARDED = get_compile_time_arg_val(3);
    constexpr uint32_t IN0_TILE_BYTES = 2048;

    constexpr auto in0_args = TensorAccessorArgs<4>();
    constexpr uint32_t off0 = in0_args.next_compile_time_args_offset();
    constexpr auto out0_args = TensorAccessorArgs<off0>();
    constexpr uint32_t off1 = out0_args.next_compile_time_args_offset();
    constexpr auto out1_args = TensorAccessorArgs<off1>();
    constexpr uint32_t off2 = out1_args.next_compile_time_args_offset();
    constexpr auto out2_args = TensorAccessorArgs<off2>();
    constexpr uint32_t off3 = out2_args.next_compile_time_args_offset();
    constexpr auto out3_args = TensorAccessorArgs<off3>();
    constexpr uint32_t off4 = out3_args.next_compile_time_args_offset();
    constexpr auto out4_args = TensorAccessorArgs<off4>();
    constexpr uint32_t off5 = out4_args.next_compile_time_args_offset();
    constexpr auto out5_args = TensorAccessorArgs<off5>();
    constexpr uint32_t off6 = out5_args.next_compile_time_args_offset();
    constexpr auto out6_args = TensorAccessorArgs<off6>();
    constexpr uint32_t off7 = out6_args.next_compile_time_args_offset();
    constexpr auto out7_args = TensorAccessorArgs<off7>();
    constexpr uint32_t kShardOff = out7_args.next_compile_time_args_offset();

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t cid = get_arg_val<uint32_t>(1);
    const uint32_t n_dsts = get_arg_val<uint32_t>(2);

    {
        DeviceZoneScopedN("gdn_proj_in0_fanout");
        cb_reserve_back(kCbIn0, KT);
        const uint32_t cb0_base = get_write_ptr(kCbIn0);
        constexpr uint32_t FACE_BYTES = IN0_TILE_BYTES / 4;
        constexpr uint32_t ROW_BYTES = FACE_BYTES / 16;
        constexpr uint32_t LIVE_BYTES = M_LIVE * ROW_BYTES;
        if constexpr (IN0_IS_L1_SHARDED != 0) {
            L1ShardGatherer<IN0_IS_L1_SHARDED != 0, kShardOff, IN0_TILE_BYTES, M_LIVE>::run(cid, in0_addr, cb0_base);
        } else {
            constexpr uint32_t FACE_STRIDE = (LIVE_BYTES + 63U) & ~63U;
            constexpr uint32_t COMPACT_TILE_BYTES = 2 * FACE_STRIDE;
            constexpr uint32_t XFER_BYTES = (M_LIVE <= 16) ? (KT * COMPACT_TILE_BYTES) : (KT * IN0_TILE_BYTES);
            const uint32_t sem0_addr = get_semaphore(SEM_IN0);
            volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

            if (cid == 0) {
                const auto in0_acc = TensorAccessor(in0_args, in0_addr, IN0_TILE_BYTES);
                if constexpr (M_LIVE <= 16) {
                    for (uint32_t k = 0; k < KT; ++k) {
                        const uint64_t tile_noc = in0_acc.get_noc_addr(k);
                        const uint32_t dst = cb0_base + k * COMPACT_TILE_BYTES;
                        noc_async_read(tile_noc, dst, FACE_STRIDE);
                        noc_async_read(tile_noc + FACE_BYTES, dst + FACE_STRIDE, FACE_STRIDE);
                    }
                } else {
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(k, in0_acc, cb0_base + k * IN0_TILE_BYTES);
                    }
                }
                noc_async_read_barrier();
            } else {
                noc_semaphore_wait_min(sem0, 1);
                noc_semaphore_set(sem0, 0);
            }

            // A sliced projection can leave a forwarding core with no output work.
            // Publish only completed transfers and drain the atomics before returning.
            if (n_dsts > 0) {
                for (uint32_t i = 0; i < n_dsts; ++i) {
                    const uint32_t dx = get_arg_val<uint32_t>(3 + i * 2);
                    const uint32_t dy = get_arg_val<uint32_t>(4 + i * 2);
                    noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES);
                }
                noc_async_write_barrier();
                for (uint32_t i = 0; i < n_dsts; ++i) {
                    const uint32_t dx = get_arg_val<uint32_t>(3 + i * 2);
                    const uint32_t dy = get_arg_val<uint32_t>(4 + i * 2);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                }
                noc_async_atomic_barrier();
            }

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
                constexpr uint32_t F1_W = FACE_BYTES / 4;
                if constexpr (F1_W != FACE_STRIDE_W) {
                    for (int32_t w = static_cast<int32_t>(LIVE_WORDS) - 1; w >= 0; --w) {
                        base[F1_W + static_cast<uint32_t>(w)] = base[FACE_STRIDE_W + static_cast<uint32_t>(w)];
                    }
                }
            }
        }
        cb_push_back(kCbIn0, KT);
    }

    const uint32_t strip_base = 3 + n_dsts * 2;
    const uint32_t num_strips = get_arg_val<uint32_t>(strip_base);
    if (num_strips > 0) {
        DeviceZoneScopedN("gdn_proj_out_wr");
        uint32_t arg_idx = strip_base + 1;
        for (uint32_t s = 0; s < num_strips; ++s) {
            const uint32_t out_addr = get_arg_val<uint32_t>(arg_idx + 0);
            const uint32_t block_idx = get_arg_val<uint32_t>(arg_idx + 1);
            const uint32_t out_is_fp32 = get_arg_val<uint32_t>(arg_idx + 2);
            const uint32_t out_tile_base = get_arg_val<uint32_t>(arg_idx + 3);
            const uint32_t col_count = get_arg_val<uint32_t>(arg_idx + 4);
            const uint32_t write_chunk = get_arg_val<uint32_t>(arg_idx + 5);
            arg_idx += 6;

            const uint32_t cb_out = out_is_fp32 ? kCbOutFp32 : kCbOutBf16;
            const uint32_t out_tile_bytes = out_is_fp32 ? 4096U : 2048U;

            switch (block_idx) {
                case 0:
                    write_strip_tiles<off0>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                case 1:
                    write_strip_tiles<off1>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                case 2:
                    write_strip_tiles<off2>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                case 3:
                    write_strip_tiles<off3>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                case 4:
                    write_strip_tiles<off4>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                case 5:
                    write_strip_tiles<off5>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                case 6:
                    write_strip_tiles<off6>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
                default:
                    write_strip_tiles<off7>(out_addr, cb_out, out_tile_bytes, out_tile_base, col_count, write_chunk);
                    break;
            }
        }
        noc_async_write_barrier();
    }
}
