// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1):
//   OUT_SHARDED == 1: writes CB_OUT directly to Direct16c L1 shard cores on NOC_1.
//   OUT_SHARDED == 0: writes DRAM interleaved output on NOC_1 (full clean pages).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kBf16TileBytes = 2048U;

template <bool OutSharded, uint32_t Off>
struct ShardDstLookup {
    static FORCE_INLINE uint32_t get(uint32_t) { return 0U; }
};

template <uint32_t Off>
struct ShardDstLookup<true, Off> {
    static FORCE_INLINE uint32_t get(uint32_t cid) {
        const uint32_t dst_xy[16] = {
            get_compile_time_arg_val(Off + 0),
            get_compile_time_arg_val(Off + 1),
            get_compile_time_arg_val(Off + 2),
            get_compile_time_arg_val(Off + 3),
            get_compile_time_arg_val(Off + 4),
            get_compile_time_arg_val(Off + 5),
            get_compile_time_arg_val(Off + 6),
            get_compile_time_arg_val(Off + 7),
            get_compile_time_arg_val(Off + 8),
            get_compile_time_arg_val(Off + 9),
            get_compile_time_arg_val(Off + 10),
            get_compile_time_arg_val(Off + 11),
            get_compile_time_arg_val(Off + 12),
            get_compile_time_arg_val(Off + 13),
            get_compile_time_arg_val(Off + 14),
            get_compile_time_arg_val(Off + 15),
        };
        return dst_xy[cid];
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(0);
    constexpr uint32_t ATTN_IS_BF16 = get_compile_time_arg_val(1);
    constexpr uint32_t OUT_SHARDED = get_compile_time_arg_val(2);
    constexpr uint32_t NUM_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t RECT_GRID_W = get_compile_time_arg_val(4);

    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr uint32_t SHARD_DST_OFFSET = out_args.next_compile_time_args_offset();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t cid =
        static_cast<uint32_t>(get_absolute_logical_y()) * RECT_GRID_W + static_cast<uint32_t>(get_absolute_logical_x());
    const uint32_t tile_start = cid * NUM_TILES;
    constexpr uint32_t kNumBatches = NUM_TILES / 2U;

    constexpr uint32_t kOutTileBytes = (ATTN_IS_BF16 != 0U) ? kBf16TileBytes : kFp32TileBytes;
    if constexpr (OUT_SHARDED != 0U) {
        const uint32_t packed = ShardDstLookup < OUT_SHARDED != 0U, SHARD_DST_OFFSET > ::get(cid);
        const uint32_t dst_x = packed >> 16U;
        const uint32_t dst_y = packed & 0xFFFFU;
        const uint64_t dst_base = get_noc_addr(dst_x, dst_y, out_addr);

        DeviceZoneScopedN("qsa_out_gate_write_l1");
        for (uint32_t batch = 0; batch < kNumBatches; ++batch) {
            cb_wait_front(CB_OUT, 2);
            const uint32_t rd_base = get_read_ptr(CB_OUT);
            noc_async_write(rd_base, dst_base + (batch * 2U) * kOutTileBytes, 2U * kOutTileBytes);
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 2);
        }
        noc_async_write_barrier();
    } else {
        const auto out_acc = TensorAccessor(out_args, out_addr, kOutTileBytes);

        DeviceZoneScopedN("qsa_out_gate_write");
        for (uint32_t batch = 0; batch < kNumBatches; ++batch) {
            cb_wait_front(CB_OUT, 2);
            const uint32_t rd_base = get_read_ptr(CB_OUT);
            noc_async_write_page(tile_start + batch * 2U + 0U, out_acc, rd_base);
            noc_async_write_page(tile_start + batch * 2U + 1U, out_acc, rd_base + kOutTileBytes);
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 2);
        }
        noc_async_write_barrier();
    }
}
