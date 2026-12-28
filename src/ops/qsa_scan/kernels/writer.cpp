// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): reads multicast row_kv_len from local L1, extracts active rows [0, write_rows) directly
// from tiled cb_acc faces into cb_stage with inline per-row -inf masking for c >= row_kv_len[r], and
// issues one coalesced DRAM write per active row per batch (up to 512 B per row).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kRows = 32U;
constexpr uint32_t kTileWidth = 32U;

using u32_alias = uint32_t __attribute__((may_alias));
using u16_alias = uint16_t __attribute__((may_alias));

inline __attribute__((always_inline)) void wait_l1_store(uint32_t addr) {
    asm volatile("fence" ::: "memory");
    uint32_t value = *reinterpret_cast<const volatile uint32_t*>(addr & ~3U);
    asm volatile("mv %0, %0" : "+r"(value) : : "memory");
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_ACC = get_compile_time_arg_val(0);
    constexpr uint32_t CB_META_BRISC = get_compile_time_arg_val(1);
    constexpr uint32_t CB_META_MCAST = get_compile_time_arg_val(2);
    constexpr uint32_t CB_STAGE = get_compile_time_arg_val(3);
    constexpr uint32_t FP32_SCORES = get_compile_time_arg_val(4);

    constexpr auto out_args = TensorAccessorArgs<5>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_page = get_common_arg_val<uint32_t>(1);

    cb_wait_front(CB_META_BRISC, 1);
    invalidate_l1_cache();
    const auto* meta = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_META_BRISC));
    const uint32_t my_start = meta[0];
    const uint32_t my_end = meta[1];
    const uint32_t write_rows = meta[2];
    cb_pop_front(CB_META_BRISC, 1);

    if (write_rows == 0U || my_start >= my_end) {
        return;
    }

    // Read multicast row_kv_len (32 x uint32 = 128 B) from local L1 into local stack cache.
    uint32_t rlen[kRows];
    {
        const auto* row_len_p =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META_MCAST) + 64U);
        for (uint32_t r = 0; r < write_rows; ++r) {
            rlen[r] = row_len_p[r];
        }
    }

    constexpr uint32_t kBatchTiles = 4U;
    constexpr uint32_t kElemBytes = (FP32_SCORES != 0U) ? 4U : 2U;
    constexpr uint32_t kTileWords = (FP32_SCORES != 0U) ? 1024U : 512U;
    constexpr uint32_t kFaceRowWords = (FP32_SCORES != 0U) ? 16U : 8U;
    constexpr uint32_t kTileRowWords = 2U * kFaceRowWords;
    constexpr uint32_t kFace1WordOff = (FP32_SCORES != 0U) ? 256U : 128U;
    constexpr uint32_t kFace2WordOff = (FP32_SCORES != 0U) ? 512U : 256U;
    constexpr uint32_t kStageRowBytes = kBatchTiles * kTileWidth * kElemBytes;
    constexpr uint32_t kStageRowWords = kStageRowBytes / 4U;
    constexpr uint32_t kStageBufBytes = kRows * kStageRowBytes;
    constexpr uint32_t kNegInfWord = (FP32_SCORES != 0U) ? 0xFF800000U : 0xFF80FF80U;

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page);
    const uint32_t stage_base = get_write_ptr(CB_STAGE);

    {
        DeviceZoneScopedN("qsa_scan_write");
        uint32_t batch_idx = 0U;
        for (uint32_t kt = my_start; kt < my_end; kt += kBatchTiles, ++batch_idx) {
            const uint32_t n = (kt + kBatchTiles <= my_end) ? kBatchTiles : (my_end - kt);
            const uint32_t batch_col0 = kt * kTileWidth;
            const uint32_t batch_cols = n * kTileWidth;
            const uint32_t batch_col_end = batch_col0 + batch_cols;
            const uint32_t batch_words = n * kTileRowWords;
            const uint32_t write_bytes = batch_cols * kElemBytes;
            const uint32_t col_off_bytes = batch_col0 * kElemBytes;

            cb_wait_front(CB_ACC, n);
            if (batch_idx >= 2U) {
                noc_async_writes_flushed();
            }
            invalidate_l1_cache();
            const uint32_t stage_addr = stage_base + ((batch_idx & 1U) * kStageBufBytes);
            auto* stage_u32 = reinterpret_cast<u32_alias*>(stage_addr);
            const auto* acc_u32 = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_ACC));

            uint32_t last_store_addr = stage_addr;
            for (uint32_t r = 0; r < write_rows; ++r) {
                const uint32_t len = rlen[r];
                auto* dst_row = stage_u32 + r * kStageRowWords;
                const uint32_t row_word_base =
                    (r < 16U) ? (r * kFaceRowWords) : (kFace2WordOff + (r - 16U) * kFaceRowWords);

                if (len <= batch_col0) {
                    for (uint32_t w = 0; w < batch_words; ++w) {
                        dst_row[w] = kNegInfWord;
                    }
                } else if (len >= batch_col_end) {
                    for (uint32_t t = 0; t < n; ++t) {
                        const auto* src0 = acc_u32 + t * kTileWords + row_word_base;
                        const auto* src1 = src0 + kFace1WordOff;
                        auto* d = dst_row + t * kTileRowWords;
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < kFaceRowWords; ++w) {
                            d[w] = src0[w];
                        }
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < kFaceRowWords; ++w) {
                            d[kFaceRowWords + w] = src1[w];
                        }
                    }
                } else {
                    for (uint32_t t = 0; t < n; ++t) {
                        const uint32_t t_col0 = batch_col0 + t * kTileWidth;
                        auto* d = dst_row + t * kTileRowWords;
                        if (t_col0 >= len) {
                            for (uint32_t w = 0; w < kTileRowWords; ++w) {
                                d[w] = kNegInfWord;
                            }
                        } else {
                            const auto* src0 = acc_u32 + t * kTileWords + row_word_base;
                            const auto* src1 = src0 + kFace1WordOff;
#pragma GCC unroll 8
                            for (uint32_t w = 0; w < kFaceRowWords; ++w) {
                                d[w] = src0[w];
                            }
#pragma GCC unroll 8
                            for (uint32_t w = 0; w < kFaceRowWords; ++w) {
                                d[kFaceRowWords + w] = src1[w];
                            }
                            if (len < t_col0 + kTileWidth) {
                                const uint32_t mask_from = len - t_col0;
                                if constexpr (FP32_SCORES == 0U) {
                                    auto* d16 = reinterpret_cast<u16_alias*>(d);
                                    for (uint32_t c = mask_from; c < kTileWidth; ++c) {
                                        d16[c] = 0xFF80U;
                                    }
                                } else {
                                    for (uint32_t c = mask_from; c < kTileWidth; ++c) {
                                        d[c] = 0xFF800000U;
                                    }
                                }
                            }
                        }
                    }
                }
                last_store_addr = stage_addr + r * kStageRowBytes + write_bytes - 4U;
            }

            cb_pop_front(CB_ACC, n);
            wait_l1_store(last_store_addr);
            for (uint32_t r = 0; r < write_rows; ++r) {
                noc_async_write(stage_addr + r * kStageRowBytes, out_acc.get_noc_addr(r, col_off_bytes), write_bytes);
            }
        }
        noc_async_write_barrier();
    }
}
