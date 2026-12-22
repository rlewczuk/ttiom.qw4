// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;

FORCE_INLINE uint32_t cb_for_fmt(uint32_t w_fmt) {
    if (w_fmt == 0) {
        return kCbWBf16;
    }
    if (w_fmt == 1) {
        return kCbWBfp8;
    }
    return kCbWBfp4;
}

FORCE_INLINE uint32_t tile_bytes_for_fmt(uint32_t w_fmt) {
    if (w_fmt == 0) {
        return 2048U;
    }
    if (w_fmt == 1) {
        return 1088U;
    }
    return 576U;
}

template <uint32_t ArgsOffset, uint32_t KT, uint32_t CTRL_BLK_K>
FORCE_INLINE void read_ctrl_block(
    uint32_t w_addr, uint32_t cb_w, uint32_t w_tile_bytes, uint32_t w_n_tiles, uint32_t col_start, uint32_t col_count) {
    constexpr auto w_args = TensorAccessorArgs<ArgsOffset>();
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    const uint32_t chunk_tiles = get_arg_val<uint32_t>(6);
    for (uint32_t t = 0; t < KT; t += CTRL_BLK_K) {
        cb_reserve_back(cb_w, chunk_tiles);
        uint32_t l1_dst = get_write_ptr(cb_w);
        for (uint32_t r = 0; r < CTRL_BLK_K; ++r) {
            const uint32_t row_base = (t + r) * w_n_tiles + col_start;
            for (uint32_t c = 0; c < col_count; ++c) {
                noc_async_read_page(row_base + c, w_acc, l1_dst);
                l1_dst += w_tile_bytes;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, chunk_tiles);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CTRL_BLK_K = get_compile_time_arg_val(1);

    constexpr uint32_t off0 = 2;
    constexpr auto w0_args = TensorAccessorArgs<off0>();
    constexpr uint32_t off1 = w0_args.next_compile_time_args_offset();
    constexpr auto w1_args = TensorAccessorArgs<off1>();
    constexpr uint32_t off2 = w1_args.next_compile_time_args_offset();
    constexpr auto w2_args = TensorAccessorArgs<off2>();
    constexpr uint32_t off3 = w2_args.next_compile_time_args_offset();
    constexpr auto w3_args = TensorAccessorArgs<off3>();
    constexpr uint32_t off4 = w3_args.next_compile_time_args_offset();
    constexpr auto w4_args = TensorAccessorArgs<off4>();
    constexpr uint32_t off5 = w4_args.next_compile_time_args_offset();
    constexpr auto w5_args = TensorAccessorArgs<off5>();
    constexpr uint32_t off6 = w5_args.next_compile_time_args_offset();
    constexpr auto w6_args = TensorAccessorArgs<off6>();
    constexpr uint32_t off7 = w6_args.next_compile_time_args_offset();

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_idx = get_arg_val<uint32_t>(1);
    const uint32_t w_fmt = get_arg_val<uint32_t>(2);
    const uint32_t w_n_tiles = get_arg_val<uint32_t>(3);
    const uint32_t col_start = get_arg_val<uint32_t>(4);
    const uint32_t col_count = get_arg_val<uint32_t>(5);

    DeviceZoneScopedN("gdn_proj_ctrl_rd");
    const uint32_t cb_w = cb_for_fmt(w_fmt);
    const uint32_t w_tile_bytes = tile_bytes_for_fmt(w_fmt);

    switch (block_idx) {
        case 0:
            read_ctrl_block<off0, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        case 1:
            read_ctrl_block<off1, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        case 2:
            read_ctrl_block<off2, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        case 3:
            read_ctrl_block<off3, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        case 4:
            read_ctrl_block<off4, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        case 5:
            read_ctrl_block<off5, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        case 6:
            read_ctrl_block<off6, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
        default:
            read_ctrl_block<off7, KT, CTRL_BLK_K>(w_addr, cb_w, w_tile_bytes, w_n_tiles, col_start, col_count);
            break;
    }
}
