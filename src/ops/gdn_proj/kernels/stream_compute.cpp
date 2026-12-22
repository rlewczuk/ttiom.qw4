// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;
constexpr uint32_t kCbOutBf16 = 16;
constexpr uint32_t kCbOutFp32 = 17;

FORCE_INLINE uint32_t cb_for_fmt(uint32_t w_fmt) {
    if (w_fmt == 0) {
        return kCbWBf16;
    }
    if (w_fmt == 1 || w_fmt == 3) {
        return kCbWBfp8;
    }
    return kCbWBfp4;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t DS_PASS_W = get_compile_time_arg_val(1);
    constexpr uint32_t DS_BLK_K = get_compile_time_arg_val(2);
    constexpr uint32_t NM_BLK_K = get_compile_time_arg_val(3);
    constexpr uint32_t INIT_CB_W = get_compile_time_arg_val(4);
    constexpr uint32_t INIT_CB_OUT = get_compile_time_arg_val(5);
    constexpr uint32_t NM_CHUNKS_PER_N = KT / NM_BLK_K;

    const uint32_t num_strips = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(INIT_CB_W, kCbIn0, INIT_CB_OUT);
    cb_wait_front(kCbIn0, KT);

    if (num_strips > 0) {
        DeviceZoneScopedN("gdn_proj_stream_mm");
        uint32_t cur_cb_w = INIT_CB_W;
        uint32_t cur_cb_out = INIT_CB_OUT;
        uint32_t arg_idx = 1;

        for (uint32_t s = 0; s < num_strips; ++s) {
            const uint32_t w_layout = get_arg_val<uint32_t>(arg_idx + 0);
            const uint32_t w_fmt = get_arg_val<uint32_t>(arg_idx + 1);
            const uint32_t out_is_fp32 = get_arg_val<uint32_t>(arg_idx + 2);
            const uint32_t col_count = get_arg_val<uint32_t>(arg_idx + 3);
            const uint32_t k_start = get_arg_val<uint32_t>(arg_idx + 4);
            arg_idx += 5;

            const uint32_t cb_w = cb_for_fmt(w_fmt);
            const uint32_t cb_out = out_is_fp32 ? kCbOutFp32 : kCbOutBf16;

            if (cb_w != cur_cb_w) {
                reconfig_data_format_srca(cb_w);
                cur_cb_w = cb_w;
            }
            if (cb_out != cur_cb_out) {
                pack_reconfig_data_format(cb_out);
                cur_cb_out = cb_out;
            }

#ifdef GDN_Q8
            if (w_fmt == 3) {
                constexpr uint32_t kCbScale = 5;
                constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
                constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
                for (uint32_t ni = 0; ni < col_count; ++ni) {
                    tile_regs_acquire();
                    ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(2);
                    for (uint32_t c = 0; c < NM_CHUNKS_PER_N; ++c) {
                        const uint32_t k0 = c * NM_BLK_K;
                        cb_wait_front(kCbWBfp8, NM_BLK_K);
                        cb_wait_front(kCbScale, NM_BLK_K);
                        for (uint32_t j = 0; j < NM_BLK_K; ++j) {
                            ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(0);
                            reconfig_data_format_srca(cur_cb_w, kCbWBfp8);
                            cur_cb_w = kCbWBfp8;
                            matmul_init(kCbIn0, kCbWBfp8, 0);
                            matmul_tiles(kCbIn0, kCbWBfp8, k0 + j, j, 0);
                            reconfig_data_format_srca(cur_cb_w, kCbScale);
                            cur_cb_w = kCbScale;
                            copy_init(kCbScale);
                            copy_tile(kCbScale, j, 1);
                            ttiom::ops::q8_code_matmul_kernel_detail::apply_scale_accumulate(2, 0, 1);
                        }
                        cb_pop_front(kCbWBfp8, NM_BLK_K);
                        cb_pop_front(kCbScale, NM_BLK_K);
                    }
                    if (!out_is_fp32) {
                        typecast_tile_init<f32, bf16>();
                        typecast_tile<f32, bf16>(2);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1);
                    pack_reconfig_data_format(cb_out);
                    pack_tile(2, cb_out);
                    tile_regs_release();
                    cb_push_back(cb_out, 1);
                }

                continue;
            }
#endif
            if (w_layout == 1) {
                // BankLocalNMajor: 1 column per Dest acquire, streaming NM_BLK_K tiles.
                matmul_init(kCbIn0, cb_w, 0);
                for (uint32_t ni = 0; ni < col_count; ++ni) {
                    tile_regs_acquire();
                    for (uint32_t c = 0; c < NM_CHUNKS_PER_N; ++c) {
                        const uint32_t k0 = c * NM_BLK_K;
                        cb_wait_front(cb_w, NM_BLK_K);
                        for (uint32_t j = 0; j < NM_BLK_K; ++j) {
                            matmul_tiles(kCbIn0, cb_w, k0 + j, j, 0);
                        }
                        cb_pop_front(cb_w, NM_BLK_K);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, 1);
                    pack_tile(0, cb_out);
                    tile_regs_release();
                    cb_push_back(cb_out, 1);
                }
            } else {
                // DsKMajor (with cyclic k_start) or wide Interleaved (k_start == 0).
                for (uint32_t c_off = 0; c_off < col_count; c_off += DS_PASS_W) {
                    const uint32_t rem = col_count - c_off;
                    const uint32_t pw = rem < DS_PASS_W ? rem : DS_PASS_W;
                    const uint32_t chunk_tiles = DS_BLK_K * pw;
                    matmul_block_init(kCbIn0, cb_w, false, pw, 1, 1);
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < KT; t += DS_BLK_K) {
                        cb_wait_front(cb_w, chunk_tiles);
                        for (uint32_t r = 0; r < DS_BLK_K; ++r) {
                            uint32_t k = k_start + t + r;
                            if (k >= KT) {
                                k -= KT;
                            }
                            matmul_block(kCbIn0, cb_w, k, r * pw, 0, false, pw, 1, 1);
                        }
                        cb_pop_front(cb_w, chunk_tiles);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(cb_out, pw);
                    for (uint32_t j = 0; j < pw; ++j) {
                        pack_tile(j, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, pw);
                }
            }
        }
    }

    cb_pop_front(kCbIn0, KT);
}
