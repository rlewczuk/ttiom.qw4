// SPDX-License-Identifier: Apache-2.0
//
// Adapted from src/ops/dense_stream/kernels/nmajor_reader.cpp, itself adapted from
// src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320),
// port/kernels_mega/direct_nmajor_dm.cpp (Apache-2.0).
// Q8 code matmul reader (NCRISC, NOC_0): bank-local N-major code chunks from the code tensor and 64-byte scale
// strips from the parallel UINT16 ROW_MAJOR scale tensor, widened exactly into FP32 scale tiles (row 0).
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t CB_S = get_compile_time_arg_val(1);
    constexpr uint32_t CB_SCR = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t S_TILE_BYTES = get_compile_time_arg_val(6);
    constexpr uint32_t SCALE_STRIP_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;
    constexpr uint32_t CODE_CHUNK_BYTES = BLK_K * W_TILE_BYTES;
    constexpr uint32_t SCALE_CHUNK_BYTES = BLK_K * SCALE_STRIP_BYTES;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t n_start = get_arg_val<uint32_t>(3);
    const uint32_t n_end = get_arg_val<uint32_t>(4);

    if (n_start >= n_end) {
        return;
    }

    DeviceZoneScopedN("q8_nmajor_rd");
    uint32_t tile_off = n_start * KT;
    CircularBuffer wb(CB_W);
    CircularBuffer sb(CB_S);
    const uint32_t scratch = CircularBuffer(CB_SCR).get_write_ptr();
    volatile tt_l1_ptr uint16_t* raw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);

    for (uint32_t n = n_start; n < n_end; ++n) {
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            wb.reserve_back(BLK_K);
            sb.reserve_back(BLK_K);
            const uint32_t ww = wb.get_write_ptr();
            const uint32_t sw = sb.get_write_ptr();

            const uint64_t w_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
            noc_async_read(w_noc, ww, CODE_CHUNK_BYTES);
            const uint64_t s_noc = get_noc_addr_from_bank_id<true>(bank_id, s_addr + tile_off * SCALE_STRIP_BYTES);
            noc_async_read(s_noc, scratch, SCALE_CHUNK_BYTES);
            noc_async_read_barrier();

            for (uint32_t j = 0; j < BLK_K; ++j) {
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sw + j * S_TILE_BYTES);
                ttiom::ops::q8_code_matmul_kernel_detail::widen_scale_strip(&raw[j * 32U], dst);
            }
            wb.push_back(BLK_K);
            sb.push_back(BLK_K);
            tile_off += BLK_K;
        }
    }
}
