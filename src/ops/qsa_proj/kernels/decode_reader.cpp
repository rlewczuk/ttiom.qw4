// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): single-pass BankLocalNMajor DRAM weight reader for QGate, K, V, and IndexQK.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;

template <uint32_t KT, uint32_t BLK_K, uint32_t FMT>
FORCE_INLINE void stream_block(uint32_t w_addr, uint32_t scale, uint32_t bank_id, uint32_t n_start, uint32_t n_end) {
    if (n_start >= n_end) {
        return;
    }
    constexpr uint32_t CB_W = (FMT == 0) ? kCbWBf16 : ((FMT == 1 || FMT == 3) ? kCbWBfp8 : kCbWBfp4);
    constexpr uint32_t W_TILE_BYTES = (FMT == 0) ? 2048U : ((FMT == 1 || FMT == 3) ? 1088U : 576U);
    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    uint32_t byte_off = n_start * KT * W_TILE_BYTES;
    for (uint32_t n = n_start; n < n_end; ++n) {
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            cb_reserve_back(CB_W, BLK_K);
            const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + byte_off);
            noc_async_read(dram_noc, get_write_ptr(CB_W), CHUNK_BYTES);
            if constexpr (FMT == 3) {
                cb_reserve_back(5, BLK_K);
                const auto offset = (n * KT + c * BLK_K) * 64;
                read_scales<BLK_K>(bank_id, scale + offset);
            }
            noc_async_read_barrier();
            if constexpr (FMT == 3) {
                expand_scales<BLK_K>();
                cb_push_back(5, BLK_K);
            }
            cb_push_back(CB_W, BLK_K);
            byte_off += CHUNK_BYTES;
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(1);
    constexpr uint32_t FMT_0 = get_compile_time_arg_val(2);
    constexpr uint32_t FMT_1 = get_compile_time_arg_val(3);
    constexpr uint32_t FMT_2 = get_compile_time_arg_val(4);
    constexpr uint32_t FMT_3 = get_compile_time_arg_val(5);

    const uint32_t w0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w2_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t w3_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t ns0 = get_arg_val<uint32_t>(1);
    const uint32_t ne0 = get_arg_val<uint32_t>(2);
    const uint32_t ns1 = get_arg_val<uint32_t>(3);
    const uint32_t ne1 = get_arg_val<uint32_t>(4);
    const uint32_t ns2 = get_arg_val<uint32_t>(5);
    const uint32_t ne2 = get_arg_val<uint32_t>(6);
    const uint32_t ns3 = get_arg_val<uint32_t>(7);
    const uint32_t ne3 = get_arg_val<uint32_t>(8);

    DeviceZoneScopedN("qsa_dec_rd");
    stream_block<KT, BLK_K, FMT_0>(w0_addr, get_common_arg_val<uint32_t>(4), bank_id, ns0, ne0);
    stream_block<KT, BLK_K, FMT_1>(w1_addr, get_common_arg_val<uint32_t>(5), bank_id, ns1, ne1);
    stream_block<KT, BLK_K, FMT_2>(w2_addr, get_common_arg_val<uint32_t>(6), bank_id, ns2, ne2);
    stream_block<KT, BLK_K, FMT_3>(w3_addr, 0, bank_id, ns3, ne3);
}
