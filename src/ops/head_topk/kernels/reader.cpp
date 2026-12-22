// SPDX-License-Identifier: Apache-2.0
// Adapted from src/ops/gdn_proj/kernels/stream_reader.cpp (Apache-2.0) and
// src/ops/dense_stream/kernels/nmajor_reader.cpp (Apache-2.0): multi-chunk DRAM bank-order weight reader on NOC_0.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kCbW = 1;

}  // namespace

void kernel_main() {
    constexpr bool Q8 = get_compile_time_arg_val(7);
    constexpr uint32_t kCbScale = 5;
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t W_LAYOUT = get_compile_time_arg_val(1);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t DS_PASS_W = get_compile_time_arg_val(3);
    constexpr uint32_t DS_BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t NM_BLK_K = get_compile_time_arg_val(5);
    constexpr uint32_t SHARD_N_TILES = get_compile_time_arg_val(6);
    constexpr uint32_t NM_CHUNKS_PER_N = KT / NM_BLK_K;

    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t k_start = get_arg_val<uint32_t>(1);
    const uint32_t num_chunks = get_arg_val<uint32_t>(2);
    if (num_chunks == 0) {
        return;
    }

    DeviceZoneScopedN("head_topk_rd");
    uint32_t arg_idx = 3;
    for (uint32_t ch = 0; ch < num_chunks; ++ch) {
        const uint32_t w_addr = get_arg_val<uint32_t>(arg_idx + 0);
        const uint32_t col_start = get_arg_val<uint32_t>(arg_idx + 1);
        const uint32_t col_count = get_arg_val<uint32_t>(arg_idx + 2);
        arg_idx += 3;

        if constexpr (W_LAYOUT == 0) {
            // DsKMajor: bank-local [KT, SHARD_N_TILES] row-major tile order, cyclic K-shift starting at k_start.
            // Always reserve/push fixed DS_BLK_K * DS_PASS_W slots so CB pointers never misalign on tail passes.
            constexpr uint32_t SLOT_TILES = DS_BLK_K * DS_PASS_W;
            for (uint32_t c_off = 0; c_off < col_count; c_off += DS_PASS_W) {
                const uint32_t rem = col_count - c_off;
                const uint32_t pw = rem < DS_PASS_W ? rem : DS_PASS_W;
                const uint32_t row_bytes = pw * W_TILE_BYTES;
                const uint32_t col_base = col_start + c_off;
                for (uint32_t t = 0; t < KT; t += DS_BLK_K) {
                    cb_reserve_back(kCbW, SLOT_TILES);
                    uint32_t l1_dst = get_write_ptr(kCbW);
                    for (uint32_t r = 0; r < DS_BLK_K; ++r) {
                        uint32_t k = k_start + t + r;
                        if (k >= KT) {
                            k -= KT;
                        }
                        const uint32_t tile_idx = k * SHARD_N_TILES + col_base;
                        const uint64_t dram_noc =
                            get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_idx * W_TILE_BYTES);
                        noc_async_read(dram_noc, l1_dst, row_bytes);
                        l1_dst += row_bytes;
                    }
                    noc_async_read_barrier();
                    cb_push_back(kCbW, SLOT_TILES);
                }
            }
        } else {
            // BankLocalNMajor: bank-local [nt_per_bank, KT] N-major tile order.
            const uint32_t scales = Q8 ? get_arg_val<uint32_t>(arg_idx++) : 0;
            constexpr uint32_t NM_CHUNK_BYTES = NM_BLK_K * W_TILE_BYTES;
            uint32_t tile_off = col_start * KT;
            for (uint32_t n = 0; n < col_count; ++n) {
                for (uint32_t c = 0; c < NM_CHUNKS_PER_N; ++c) {
                    cb_reserve_back(kCbW, NM_BLK_K);
                    const uint64_t dram_noc =
                        get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
                    noc_async_read(dram_noc, get_write_ptr(kCbW), NM_CHUNK_BYTES);
                    if constexpr (Q8) {
                        cb_reserve_back(kCbScale, NM_BLK_K);
                        const uint32_t dst = get_write_ptr(kCbScale);
                        // Only row zero is consumed. Stage strips in the unused bottom faces of the last tile.
                        static_assert(NM_BLK_K * 64 <= 2048);
                        const uint32_t scratch = dst + NM_BLK_K * 4096 - 2048;
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(bank_id, scales + tile_off * 64), scratch, NM_BLK_K * 64);
                        noc_async_read_barrier();
                        for (uint32_t j = 0; j < NM_BLK_K; ++j) {
                            ttiom::ops::q8_code_matmul_kernel_detail::widen_scale_strip(
                                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + j * 64),
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + j * 4096));
                        }
                        cb_push_back(kCbScale, NM_BLK_K);
                    } else {
                        noc_async_read_barrier();
                    }
                    cb_push_back(kCbW, NM_BLK_K);
                    tile_off += NM_BLK_K;
                }
            }
        }
    }
}
