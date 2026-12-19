// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): reads dynamic M_live (optional), streams attn (and gate when OUT_SHARDED == 0) in 2-tile batches.
// On 1 <= M_live <= 4, reads only live face rows and overlaps disjoint MEM_ZEROS_BASE zeroing of padded rows on the
// first pass over the double-buffered 4-tile CBs (batches 0..1).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096U;
constexpr uint32_t kFp32FaceBytes = 1024U;
constexpr uint32_t kFp32RowBytes = 64U;
constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint32_t kBf16FaceBytes = 512U;
constexpr uint32_t kBf16RowBytes = 32U;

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
    constexpr uint32_t CB_ATTN = get_compile_time_arg_val(0);
    constexpr uint32_t CB_GATE = get_compile_time_arg_val(1);
    constexpr uint32_t CB_LIVE_TRISC = get_compile_time_arg_val(2);
    constexpr uint32_t CB_LIVE_BRISC = get_compile_time_arg_val(3);
    constexpr uint32_t ATTN_IS_BF16 = get_compile_time_arg_val(4);
    constexpr uint32_t OUT_SHARDED = get_compile_time_arg_val(5);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(6);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t NUM_TILES = get_compile_time_arg_val(8);
    constexpr uint32_t RECT_GRID_W = get_compile_time_arg_val(9);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(10);

    constexpr auto attn_args = TensorAccessorArgs<11>();
    constexpr auto gate_args = TensorAccessorArgs<attn_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr uint32_t CORE_XY_OFFSET = live_args.next_compile_time_args_offset();

    const uint32_t attn_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gate_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(2);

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

    constexpr uint32_t kAttnTileBytes = (ATTN_IS_BF16 != 0U) ? kBf16TileBytes : kFp32TileBytes;
    constexpr uint32_t kAttnFaceBytes = (ATTN_IS_BF16 != 0U) ? kBf16FaceBytes : kFp32FaceBytes;
    constexpr uint32_t kAttnRowBytes = (ATTN_IS_BF16 != 0U) ? kBf16RowBytes : kFp32RowBytes;

    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS != 0U) {
        DeviceZoneScopedN("qsa_out_gate_live");
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        cb_reserve_back(CB_LIVE_TRISC, 1);
        const uint32_t trisc_l1 = get_write_ptr(CB_LIVE_TRISC);
        noc_async_read(live_acc.get_noc_addr(0), trisc_l1, 4);
        noc_async_read_barrier();
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(trisc_l1);
        if constexpr (OUT_SHARDED != 0U) {
            cb_reserve_back(CB_LIVE_BRISC, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_LIVE_BRISC)) = m_live;
            cb_push_back(CB_LIVE_BRISC, 1);
        }
        cb_push_back(CB_LIVE_TRISC, 1);
    }

    const bool fast_live = (m_live >= 1U && m_live <= 4U);
    const uint32_t attn_live_bytes = m_live * kAttnRowBytes;
    const uint32_t gate_live_bytes = m_live * kFp32RowBytes;
    const uint32_t gate_pad4_bytes = fast_live ? ((4U - m_live) * kFp32RowBytes) : 0U;
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);

    const auto attn_acc = TensorAccessor(attn_args, attn_addr, kAttnTileBytes);
    const auto gate_acc = TensorAccessor(gate_args, gate_addr, kFp32TileBytes);

    {
        DeviceZoneScopedN("qsa_out_gate_read");
        constexpr uint32_t kNumBatches = NUM_TILES / 2U;
        for (uint32_t batch = 0; batch < kNumBatches; ++batch) {
            cb_reserve_back(CB_ATTN, 2);
            const uint32_t attn_base = get_write_ptr(CB_ATTN);
            uint32_t gate_base = 0;
            if constexpr (OUT_SHARDED == 0U) {
                cb_reserve_back(CB_GATE, 2);
                gate_base = get_write_ptr(CB_GATE);
            }

            const bool init_pad = fast_live && (batch < 2U);
            for (uint32_t i = 0; i < 2U; ++i) {
                const uint32_t tile_id = tile_start + batch * 2U + i;
                const uint32_t attn_dst = attn_base + i * kAttnTileBytes;
                if (fast_live) {
                    const uint64_t attn_noc = attn_acc.get_noc_addr(tile_id);
                    noc_async_read(attn_noc, attn_dst, attn_live_bytes);
                    noc_async_read(attn_noc + kAttnFaceBytes, attn_dst + kAttnFaceBytes, attn_live_bytes);
                    if (init_pad) {
                        zero_l1_async(attn_dst + attn_live_bytes, kAttnFaceBytes - attn_live_bytes, zeros_noc);
                        zero_l1_async(
                            attn_dst + kAttnFaceBytes + attn_live_bytes, kAttnFaceBytes - attn_live_bytes, zeros_noc);
                        zero_l1_async(attn_dst + 2U * kAttnFaceBytes, 2U * kAttnFaceBytes, zeros_noc);
                    }
                } else {
                    noc_async_read_page(tile_id, attn_acc, attn_dst);
                }

                if constexpr (OUT_SHARDED == 0U) {
                    const uint32_t gate_dst = gate_base + i * kFp32TileBytes;
                    if (fast_live) {
                        const uint64_t gate_noc = gate_acc.get_noc_addr(tile_id);
                        noc_async_read(gate_noc, gate_dst, gate_live_bytes);
                        noc_async_read(gate_noc + kFp32FaceBytes, gate_dst + kFp32FaceBytes, gate_live_bytes);
                        if (init_pad && gate_pad4_bytes > 0U) {
                            zero_l1_async(gate_dst + gate_live_bytes, gate_pad4_bytes, zeros_noc);
                            zero_l1_async(gate_dst + kFp32FaceBytes + gate_live_bytes, gate_pad4_bytes, zeros_noc);
                        }
                    } else {
                        noc_async_read_page(tile_id, gate_acc, gate_dst);
                    }
                }
            }

            noc_async_read_barrier();
            cb_push_back(CB_ATTN, 2);
            if constexpr (OUT_SHARDED == 0U) {
                cb_push_back(CB_GATE, 2);
            }
        }
    }
}
