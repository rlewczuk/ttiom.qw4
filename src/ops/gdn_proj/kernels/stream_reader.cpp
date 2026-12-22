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
    if (w_fmt == 1 || w_fmt == 3) {
        return kCbWBfp8;
    }
    return kCbWBfp4;
}

FORCE_INLINE uint32_t tile_bytes_for_fmt(uint32_t w_fmt) {
    if (w_fmt == 0) {
        return 2048U;
    }
    if (w_fmt == 1 || w_fmt == 3) {
        return 1088U;
    }
    return 576U;
}

template <uint32_t ArgsOffset, uint32_t KT, uint32_t DS_PASS_W, uint32_t DS_BLK_K>
FORCE_INLINE void read_interleaved_strip(
    uint32_t w_addr, uint32_t cb_w, uint32_t w_tile_bytes, uint32_t w_n_tiles, uint32_t col_start, uint32_t col_count) {
    constexpr auto w_args = TensorAccessorArgs<ArgsOffset>();
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    for (uint32_t c_off = 0; c_off < col_count; c_off += DS_PASS_W) {
        const uint32_t rem = col_count - c_off;
        const uint32_t pw = rem < DS_PASS_W ? rem : DS_PASS_W;
        const uint32_t chunk_tiles = DS_BLK_K * pw;
        const uint32_t col_base = col_start + c_off;
        for (uint32_t t = 0; t < KT; t += DS_BLK_K) {
            cb_reserve_back(cb_w, chunk_tiles);
            uint32_t l1_dst = get_write_ptr(cb_w);
            for (uint32_t r = 0; r < DS_BLK_K; ++r) {
                const uint32_t row_base = (t + r) * w_n_tiles + col_base;
                for (uint32_t j = 0; j < pw; ++j) {
                    noc_async_read_page(row_base + j, w_acc, l1_dst);
                    l1_dst += w_tile_bytes;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, chunk_tiles);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t DS_PASS_W = get_compile_time_arg_val(1);
    constexpr uint32_t DS_BLK_K = get_compile_time_arg_val(2);
    constexpr uint32_t NM_BLK_K = get_compile_time_arg_val(3);
    constexpr uint32_t NM_CHUNKS_PER_N = KT / NM_BLK_K;

    constexpr uint32_t off0 = 4;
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

    const uint32_t num_strips = get_arg_val<uint32_t>(0);
    if (num_strips == 0) {
        return;
    }

    DeviceZoneScopedN("gdn_proj_stream_rd");
    uint32_t arg_idx = 1;
    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint32_t w_addr = get_arg_val<uint32_t>(arg_idx + 0);
        const uint32_t block_idx = get_arg_val<uint32_t>(arg_idx + 1);
        const uint32_t w_layout = get_arg_val<uint32_t>(arg_idx + 2);
        const uint32_t w_fmt = get_arg_val<uint32_t>(arg_idx + 3);
        const uint32_t bank_id = get_arg_val<uint32_t>(arg_idx + 4);
        const uint32_t shard_or_wn_tiles = get_arg_val<uint32_t>(arg_idx + 5);
        const uint32_t col_start = get_arg_val<uint32_t>(arg_idx + 6);
        const uint32_t col_count = get_arg_val<uint32_t>(arg_idx + 7);
        const uint32_t k_start = get_arg_val<uint32_t>(arg_idx + 8);
#ifdef GDN_Q8
        const uint32_t scale_addr = get_arg_val<uint32_t>(arg_idx + 9);
#endif
        arg_idx += 10;

        const uint32_t cb_w = cb_for_fmt(w_fmt);
        const uint32_t w_tile_bytes = tile_bytes_for_fmt(w_fmt);

        if (w_layout == 0) {
            // DsKMajor: bank-local [KT, Nbt] row-major tile order, cyclic K-shift starting at k_start.
            const uint32_t nbt = shard_or_wn_tiles;
            for (uint32_t c_off = 0; c_off < col_count; c_off += DS_PASS_W) {
                const uint32_t rem = col_count - c_off;
                const uint32_t pw = rem < DS_PASS_W ? rem : DS_PASS_W;
                const uint32_t row_bytes = pw * w_tile_bytes;
                const uint32_t chunk_tiles = DS_BLK_K * pw;
                const uint32_t col_base = col_start + c_off;
                for (uint32_t t = 0; t < KT; t += DS_BLK_K) {
                    cb_reserve_back(cb_w, chunk_tiles);
                    uint32_t l1_dst = get_write_ptr(cb_w);
                    for (uint32_t r = 0; r < DS_BLK_K; ++r) {
                        uint32_t k = k_start + t + r;
                        if (k >= KT) {
                            k -= KT;
                        }
                        const uint32_t tile_idx = k * nbt + col_base;
                        const uint64_t dram_noc =
                            get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_idx * w_tile_bytes);
                        noc_async_read(dram_noc, l1_dst, row_bytes);
                        l1_dst += row_bytes;
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_w, chunk_tiles);
                }
            }
        } else if (w_layout == 1) {
            // BankLocalNMajor: bank-local [nt_per_bank, KT] N-major tile order.
            const uint32_t chunk_bytes = NM_BLK_K * w_tile_bytes;
            uint32_t tile_off = col_start * KT;
            for (uint32_t n = 0; n < col_count; ++n) {
                for (uint32_t c = 0; c < NM_CHUNKS_PER_N; ++c) {
                    cb_reserve_back(cb_w, NM_BLK_K);
                    const uint64_t dram_noc =
                        get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * w_tile_bytes);
                    noc_async_read(dram_noc, get_write_ptr(cb_w), chunk_bytes);
#ifdef GDN_Q8
                    constexpr uint32_t scale = 5, scratch = 6;
                    if (w_fmt == 3) {
                        cb_reserve_back(scale, NM_BLK_K);
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(bank_id, scale_addr + tile_off * 64),
                            get_write_ptr(scratch),
                            NM_BLK_K * 64);
                    }
#endif
                    noc_async_read_barrier();
#ifdef GDN_Q8
                    if (w_fmt == 3) {
                        auto* raw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(scratch));
                        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(scale));
                        for (uint32_t j = 0; j < NM_BLK_K; ++j) {
                            ttiom::ops::q8_code_matmul_kernel_detail::widen_scale_strip(raw + j * 32, dst + j * 1024);
                        }
                        cb_push_back(scale, NM_BLK_K);
                    }
#endif
                    cb_push_back(cb_w, NM_BLK_K);
                    tile_off += NM_BLK_K;
                }
            }
        } else {
            // Wide Interleaved DRAM weight.
            switch (block_idx) {
                case 0:
                    read_interleaved_strip<off0, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                case 1:
                    read_interleaved_strip<off1, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                case 2:
                    read_interleaved_strip<off2, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                case 3:
                    read_interleaved_strip<off3, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                case 4:
                    read_interleaved_strip<off4, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                case 5:
                    read_interleaved_strip<off5, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                case 6:
                    read_interleaved_strip<off6, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
                default:
                    read_interleaved_strip<off7, KT, DS_PASS_W, DS_BLK_K>(
                        w_addr, cb_w, w_tile_bytes, shard_or_wn_tiles, col_start, col_count);
                    break;
            }
        }
    }
}
