// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0) K-sharded DRAM weight reader for gr_down (reuses dense_stream's Direct16c streaming pattern).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t KT_PER_BANK = get_compile_time_arg_val(2);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(3);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(5);

    constexpr uint32_t CHUNKS_PER_N = KT_PER_WORKER / BLK_K;
    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank_id = get_arg_val<uint32_t>(1);
    const uint32_t bank_k_start = get_arg_val<uint32_t>(2);

    DeviceZoneScopedN("gr_down_rd");
    for (uint32_t n = 0; n < NT; ++n) {
        uint32_t tile_off = n * KT_PER_BANK + bank_k_start;
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            cb_reserve_back(CB_W, BLK_K);
            const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
            noc_async_read(dram_noc, get_write_ptr(CB_W), CHUNK_BYTES);
#ifdef GR_Q8
            constexpr uint32_t S = 5, RAW = 6;
            cb_reserve_back(S, BLK_K);
            const uint32_t scratch = get_write_ptr(RAW);
            const uint32_t scales = get_arg_val<uint32_t>(3);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank_id, scales + tile_off * 64), scratch, BLK_K * 64);
#endif
            noc_async_read_barrier();
#ifdef GR_Q8
            const auto* raw = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
            for (uint32_t j = 0; j < BLK_K; ++j) {
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(S) + 4096 * j);
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const uint32_t bits =
                        ttiom::ops::q8_code_matmul_kernel_detail::widen_binary16_bits(raw[32 * j + lane]);
                    // Every finite nonzero half is normal in FP32 even after dividing by four.
                    dst[(lane / 16) * 256 + lane % 16] = (bits & 0x7fffffffU) ? bits - (2U << 23) : bits;
                }
            }
            cb_push_back(S, BLK_K);
#endif
            cb_push_back(CB_W, BLK_K);
            tile_off += BLK_K;
        }
    }
}
