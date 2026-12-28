// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): single-pass BankLocalNMajor DRAM weight reader for QGate, K, V, and IndexQK.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;

template <uint32_t KT, uint32_t BLK_K, uint32_t FMT, uint32_t RING_DEPTH>
FORCE_INLINE void stream_block(
    uint32_t w_addr, uint32_t scale, uint32_t bank_id, uint32_t n_start, uint32_t n_end, uint32_t cb_start) {
    if (n_start >= n_end) {
        return;
    }
    constexpr uint32_t CB_W = (FMT == 0) ? kCbWBf16 : ((FMT == 1 || FMT == 3) ? kCbWBfp8 : kCbWBfp4);
    constexpr uint32_t W_TILE_BYTES = (FMT == 0) ? 2048U : ((FMT == 1 || FMT == 3) ? 1088U : 576U);
    constexpr uint32_t CHUNK_BYTES = BLK_K * W_TILE_BYTES;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    uint32_t byte_off = n_start * KT * W_TILE_BYTES;
    if constexpr (FMT != 3 && RING_DEPTH >= 2U) {
        const uint32_t total_chunks = (n_end - n_start) * CHUNKS_PER_N;
        const uint32_t cb_end = cb_start + RING_DEPTH * CHUNK_BYTES;
        const uint64_t bank_base = get_noc_addr_from_bank_id<true>(bank_id, 0);

        cb_reserve_back(CB_W, BLK_K);
        uint32_t cur_wr = get_write_ptr(CB_W);
        noc_async_read_set_trid(1U);
        noc_async_read(bank_base + (w_addr + byte_off), cur_wr, CHUNK_BYTES);
        byte_off += CHUNK_BYTES;
        uint32_t prev_trid = 1U;

        for (uint32_t i = 1U; i < total_chunks; ++i) {
            const uint32_t cur_trid = 3U - prev_trid;
            cb_reserve_back(CB_W, 2U * BLK_K);
            uint32_t next_wr = cur_wr + CHUNK_BYTES;
            if (next_wr == cb_end) {
                next_wr = cb_start;
            }
            noc_async_read_set_trid(cur_trid);
            noc_async_read(bank_base + (w_addr + byte_off), next_wr, CHUNK_BYTES);
            byte_off += CHUNK_BYTES;
            noc_async_read_barrier_with_trid(prev_trid);
            cb_push_back(CB_W, BLK_K);
            cur_wr = next_wr;
            prev_trid = cur_trid;
        }
        noc_async_read_barrier();
        noc_async_read_set_trid(0U);
        cb_push_back(CB_W, BLK_K);
        return;
    }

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
    constexpr uint32_t RING_DEPTH = get_compile_time_arg_val(6);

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

    const uint32_t cb_start_bf16 =
        (FMT_0 == 0 || FMT_1 == 0 || FMT_2 == 0 || FMT_3 == 0) ? get_write_ptr(kCbWBf16) : 0U;
    const uint32_t cb_start_bfp8 =
        (FMT_0 == 1 || FMT_1 == 1 || FMT_2 == 1 || FMT_3 == 1) ? get_write_ptr(kCbWBfp8) : 0U;
    const uint32_t cb_start_bfp4 =
        (FMT_0 == 2 || FMT_1 == 2 || FMT_2 == 2 || FMT_3 == 2) ? get_write_ptr(kCbWBfp4) : 0U;
    auto cb_start_for = [&](uint32_t fmt) -> uint32_t {
        return (fmt == 0) ? cb_start_bf16 : ((fmt == 1) ? cb_start_bfp8 : cb_start_bfp4);
    };

    DeviceZoneScopedN("qsa_dec_rd");
    stream_block<KT, BLK_K, FMT_0, RING_DEPTH>(
        w0_addr, get_common_arg_val<uint32_t>(4), bank_id, ns0, ne0, cb_start_for(FMT_0));
    stream_block<KT, BLK_K, FMT_1, RING_DEPTH>(
        w1_addr, get_common_arg_val<uint32_t>(5), bank_id, ns1, ne1, cb_start_for(FMT_1));
    stream_block<KT, BLK_K, FMT_2, RING_DEPTH>(
        w2_addr, get_common_arg_val<uint32_t>(6), bank_id, ns2, ne2, cb_start_for(FMT_2));
    stream_block<KT, BLK_K, FMT_3, RING_DEPTH>(w3_addr, 0, bank_id, ns3, ne3, cb_start_for(FMT_3));
}
