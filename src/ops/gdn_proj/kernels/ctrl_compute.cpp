// SPDX-License-Identifier: Apache-2.0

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
constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;
constexpr uint32_t kCbPart = 4;
constexpr uint32_t kCbOutBf16 = 16;
constexpr uint32_t kCbOutFp32 = 17;

FORCE_INLINE uint32_t cb_for_fmt(uint32_t w_fmt) {
    if (w_fmt == 0) {
        return kCbWBf16;
    }
    if (w_fmt == 1) {
        return kCbWBfp8;
    }
    return kCbWBfp4;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CTRL_BLK_K = get_compile_time_arg_val(1);
    constexpr uint32_t INIT_CB_W = get_compile_time_arg_val(2);
    constexpr uint32_t INIT_CB_OUT = get_compile_time_arg_val(3);

    const uint32_t w_fmt = get_arg_val<uint32_t>(0);
    const uint32_t out_is_fp32 = get_arg_val<uint32_t>(1);
    const uint32_t col_count = get_arg_val<uint32_t>(2);
    const uint32_t in0_block_w = get_arg_val<uint32_t>(3);

    const uint32_t cb_w = cb_for_fmt(w_fmt);
    const uint32_t cb_out = out_is_fp32 ? kCbOutFp32 : kCbOutBf16;

    compute_kernel_hw_startup(INIT_CB_W, kCbIn0, INIT_CB_OUT);
    if (cb_w != INIT_CB_W) {
        reconfig_data_format_srca(cb_w);
    }
    matmul_init(kCbIn0, cb_w, 0);

    cb_wait_front(kCbIn0, KT);

    {
        DeviceZoneScopedN("gdn_proj_ctrl_mm");
        const uint32_t chunk_tiles = get_arg_val<uint32_t>(4);
        const uint32_t num_blocks = KT / in0_block_w;
        uint32_t w_avail = 0;
        uint32_t w_pos = 0;

        if (num_blocks == 1) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < KT; ++k) {
                if (w_avail == 0) {
                    cb_wait_front(cb_w, chunk_tiles);
                    w_avail = CTRL_BLK_K;
                    w_pos = 0;
                }
                for (uint32_t c = 0; c < col_count; ++c) {
                    matmul_tiles(kCbIn0, cb_w, k, w_pos * col_count + c, c);
                }
                ++w_pos;
                --w_avail;
                if (w_avail == 0) {
                    cb_pop_front(cb_w, chunk_tiles);
                }
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, col_count);
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            for (uint32_t c = 0; c < col_count; ++c) {
                pack_tile(c, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, col_count);
        } else {
            // Matches bmm_large_block_zm_fused_bias_activation.cpp PACKER_L1_ACC path:
            // blocks 0..num_blocks-2 accumulate in L1 fp32 via packer_l1_acc at fixed slots [0, col_count);
            // last block reloads into Dest and packs to cb_out.
            cb_reserve_back(kCbPart, col_count);
            for (uint32_t block = 0; block < num_blocks; ++block) {
                const bool is_last = (block == num_blocks - 1);
                tile_regs_acquire();
                if (is_last) {
                    reconfig_data_format_srca(kCbPart);
                    copy_init(kCbPart);
                    cb_wait_front(kCbPart, col_count);
                    for (uint32_t c = 0; c < col_count; ++c) {
                        copy_tile(kCbPart, c, c);
                    }
                    cb_pop_front(kCbPart, col_count);
                    reconfig_data_format<SrcOrder::Reverse>(kCbIn0, cb_w);
                    matmul_init(kCbIn0, cb_w, 0);
                }
                const uint32_t k_base = block * in0_block_w;
                for (uint32_t r = 0; r < in0_block_w; ++r) {
                    if (w_avail == 0) {
                        cb_wait_front(cb_w, chunk_tiles);
                        w_avail = CTRL_BLK_K;
                        w_pos = 0;
                    }
                    for (uint32_t c = 0; c < col_count; ++c) {
                        matmul_tiles(kCbIn0, cb_w, k_base + r, w_pos * col_count + c, c);
                    }
                    ++w_pos;
                    --w_avail;
                    if (w_avail == 0) {
                        cb_pop_front(cb_w, chunk_tiles);
                    }
                }
                tile_regs_commit();
                if (is_last) {
                    cb_reserve_back(cb_out, col_count);
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_out);
                    pack_reconfig_l1_acc(0);
                    for (uint32_t c = 0; c < col_count; ++c) {
                        pack_tile(c, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, col_count);
                } else {
                    tile_regs_wait();
                    if (block == 0) {
                        pack_reconfig_data_format(kCbPart);
                        pack_reconfig_l1_acc(0);
                    } else if (block == 1) {
                        pack_reconfig_l1_acc(1);
                    }
                    for (uint32_t c = 0; c < col_count; ++c) {
                        pack_tile<true>(c, kCbPart, c);
                    }
                    tile_regs_release();
                    if (block == num_blocks - 2) {
                        cb_push_back(kCbPart, col_count);
                    }
                }
            }
        }
    }

    cb_pop_front(kCbIn0, KT);
}
