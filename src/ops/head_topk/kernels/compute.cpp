// SPDX-License-Identifier: Apache-2.0
// Adapted from src/ops/gdn_proj/kernels/stream_compute.cpp (Apache-2.0) and
// src/ops/dense_stream/kernels/nmajor_compute.cpp (Apache-2.0): multi-chunk FP32-dest LM head matmul.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbW = 1;
constexpr uint32_t kCbOut = 16;

}  // namespace

void kernel_main() {
    constexpr bool Q8 = get_compile_time_arg_val(5);
    constexpr uint32_t kCbScale = 5;
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t W_LAYOUT = get_compile_time_arg_val(1);
    constexpr uint32_t DS_PASS_W = get_compile_time_arg_val(2);
    constexpr uint32_t DS_BLK_K = get_compile_time_arg_val(3);
    constexpr uint32_t NM_BLK_K = get_compile_time_arg_val(4);
    constexpr uint32_t NM_CHUNKS_PER_N = KT / NM_BLK_K;

    const uint32_t k_start = get_arg_val<uint32_t>(0);
    const uint32_t num_chunks = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(kCbW, kCbIn0, kCbOut);
    cb_wait_front(kCbIn0, KT);

    if (num_chunks > 0) {
        DeviceZoneScopedN("head_topk_mm");
        uint32_t srca = kCbW;
        if constexpr (Q8) {
            pack_reconfig_data_format(kCbOut);
        } else if constexpr (W_LAYOUT == 1) {
            matmul_init(kCbIn0, kCbW, 0);
        }

        for (uint32_t ch = 0; ch < num_chunks; ++ch) {
            const uint32_t col_count = get_arg_val<uint32_t>(2 + ch);
            if constexpr (W_LAYOUT == 1) {
                for (uint32_t ni = 0; ni < col_count; ++ni) {
                    tile_regs_acquire();
                    if constexpr (Q8) {
                        ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(2);
                    }
                    for (uint32_t c = 0; c < NM_CHUNKS_PER_N; ++c) {
                        const uint32_t k0 = c * NM_BLK_K;
                        cb_wait_front(kCbW, NM_BLK_K);
                        if constexpr (Q8) {
                            cb_wait_front(kCbScale, NM_BLK_K);
                        }
                        for (uint32_t j = 0; j < NM_BLK_K; ++j) {
                            if constexpr (Q8) {
                                ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(0);
                                reconfig_data_format_srca(srca, kCbW);
                                matmul_init(kCbIn0, kCbW, 0);
                            }
                            matmul_tiles(kCbIn0, kCbW, k0 + j, j, 0);
                            if constexpr (Q8) {
                                reconfig_data_format_srca(kCbW, kCbScale);
                                srca = kCbScale;
                                copy_init(kCbScale);
                                copy_tile(kCbScale, j, 1);
                                ttiom::ops::q8_code_matmul_kernel_detail::apply_scale_accumulate(2, 0, 1);
                            }
                        }
                        if constexpr (Q8) {
                            cb_pop_front(kCbScale, NM_BLK_K);
                        }
                        cb_pop_front(kCbW, NM_BLK_K);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(kCbOut, 1);
                    if constexpr (Q8) {
                        pack_reconfig_data_format(kCbOut);
                    }
                    pack_tile(Q8 ? 2 : 0, kCbOut);
                    tile_regs_release();
                    cb_push_back(kCbOut, 1);
                }
            } else {
                constexpr uint32_t SLOT_TILES = DS_BLK_K * DS_PASS_W;
                for (uint32_t c_off = 0; c_off < col_count; c_off += DS_PASS_W) {
                    const uint32_t rem = col_count - c_off;
                    const uint32_t pw = rem < DS_PASS_W ? rem : DS_PASS_W;
                    matmul_block_init(kCbIn0, kCbW, false, pw, 1, 1);
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < KT; t += DS_BLK_K) {
                        cb_wait_front(kCbW, SLOT_TILES);
                        for (uint32_t r = 0; r < DS_BLK_K; ++r) {
                            uint32_t k = k_start + t + r;
                            if (k >= KT) {
                                k -= KT;
                            }
                            matmul_block(kCbIn0, kCbW, k, r * pw, 0, false, pw, 1, 1);
                        }
                        cb_pop_front(kCbW, SLOT_TILES);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(kCbOut, DS_PASS_W);
                    for (uint32_t j = 0; j < pw; ++j) {
                        pack_tile(j, kCbOut);
                    }
                    tile_regs_release();
                    cb_push_back(kCbOut, DS_PASS_W);
                }
            }
        }
    }

    cb_pop_front(kCbIn0, KT);
}
