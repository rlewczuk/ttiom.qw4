// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1):
//   OUT_SHARDED == 1: parallel gate reader on NOC_1 (TRISC writes directly to L1-sharded CB_OUT).
//   OUT_SHARDED == 0: DRAM interleaved output writer on NOC_1 (full clean pages).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kFp32FaceBytes = 1024U;
constexpr uint32_t kFp32RowBytes = 64U;
constexpr uint32_t kBf16TileBytes = 2048U;

inline void zero_l1_async(uint32_t dst_addr, uint32_t len, uint64_t zeros_noc_addr) {
    uint32_t off = 0;
    while (off < len) {
        const uint32_t rem = len - off;
        const uint32_t chunk = (rem > MEM_ZEROS_SIZE) ? MEM_ZEROS_SIZE : rem;
        noc_async_read(zeros_noc_addr, dst_addr + off, chunk);
        off += chunk;
    }
}

template <uint32_t Base, uint32_t Idx, uint32_t End>
inline uint32_t find_core_id(uint32_t my_xy) {
    if constexpr (Idx < End) {
        if (get_compile_time_arg_val(Base + Idx) == my_xy) {
            return Idx;
        }
        return find_core_id<Base, Idx + 1U, End>(my_xy);
    }
    return 0U;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_GATE = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t CB_LIVE_BRISC = get_compile_time_arg_val(2);
    constexpr uint32_t ATTN_IS_BF16 = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_SHARDED = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_TILES = get_compile_time_arg_val(6);
    constexpr uint32_t RECT_GRID_W = get_compile_time_arg_val(7);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(8);

    constexpr auto gate_args = TensorAccessorArgs<9>();
    constexpr auto out_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr uint32_t CORE_XY_OFFSET = out_args.next_compile_time_args_offset();

    const uint32_t gate_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    uint32_t cid = 0U;
    if constexpr (RECT_GRID_W != 0U) {
        cid = static_cast<uint32_t>(get_absolute_logical_y()) * RECT_GRID_W +
              static_cast<uint32_t>(get_absolute_logical_x());
    } else {
        const uint32_t my_xy =
            (static_cast<uint32_t>(get_absolute_logical_x()) << 8U) | static_cast<uint32_t>(get_absolute_logical_y());
        cid = find_core_id<CORE_XY_OFFSET, 0U, NUM_CORES>(my_xy);
    }
    const uint32_t tile_start = cid * NUM_TILES;
    constexpr uint32_t kNumBatches = NUM_TILES / 2U;

    if constexpr (OUT_SHARDED != 0U) {
        uint32_t m_live = 32U;
        if constexpr (HAS_LIVE_ROWS != 0U) {
            cb_wait_front(CB_LIVE_BRISC, 1);
            m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_LIVE_BRISC));
            cb_pop_front(CB_LIVE_BRISC, 1);
        }

        const bool fast_live = (m_live >= 1U && m_live <= 4U);
        const uint32_t gate_live_bytes = m_live * kFp32RowBytes;
        const uint32_t gate_pad4_bytes = fast_live ? ((4U - m_live) * kFp32RowBytes) : 0U;
        const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
        const auto gate_acc = TensorAccessor(gate_args, gate_addr, kFp32TileBytes);

        DeviceZoneScopedN("qsa_out_gate_read_gate");
        for (uint32_t batch = 0; batch < kNumBatches; ++batch) {
            cb_reserve_back(CB_GATE, 2);
            const uint32_t gate_base = get_write_ptr(CB_GATE);
            const bool init_pad = fast_live && (batch < 2U) && (gate_pad4_bytes > 0U);
            for (uint32_t i = 0; i < 2U; ++i) {
                const uint32_t tile_id = tile_start + batch * 2U + i;
                const uint32_t gate_dst = gate_base + i * kFp32TileBytes;
                if (fast_live) {
                    const uint64_t gate_noc = gate_acc.get_noc_addr(tile_id);
                    noc_async_read(gate_noc, gate_dst, gate_live_bytes);
                    noc_async_read(gate_noc + kFp32FaceBytes, gate_dst + kFp32FaceBytes, gate_live_bytes);
                    if (init_pad) {
                        zero_l1_async(gate_dst + gate_live_bytes, gate_pad4_bytes, zeros_noc);
                        zero_l1_async(gate_dst + kFp32FaceBytes + gate_live_bytes, gate_pad4_bytes, zeros_noc);
                    }
                } else {
                    noc_async_read_page(tile_id, gate_acc, gate_dst);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_GATE, 2);
        }
    } else {
        constexpr uint32_t kOutTileBytes = (ATTN_IS_BF16 != 0U) ? kBf16TileBytes : kFp32TileBytes;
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
