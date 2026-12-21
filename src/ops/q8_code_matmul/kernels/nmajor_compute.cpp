// SPDX-License-Identifier: Apache-2.0
//
// Adapted from src/ops/dense_stream/kernels/nmajor_compute.cpp (itself from
// src.ref/tenstorrent/qwen4-35b-p150x1-4, port/kernels_mega/direct_nmajor_compute.cpp, Apache-2.0) and
// src/ops/block_norm/kernels/compute.cpp (copy + SFPU broadcast pattern).
// Q8 code matmul compute (TRISC), fp32 Dest, HiFi4:
//   per output tile n: Dest2 = +0; per 32-K tile j: Dest0 = HiFi4 q_j * x_j (exact); Dest1 = exact widened
//   scale row; Dest0 *= row0(Dest1); Dest2 += Dest0 in FP32 ascending K; pack Dest2 to BF16 (RNE) or FP32.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_S = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t KT = get_compile_time_arg_val(4);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(5);
    constexpr bool OUT_FP32 = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;
    constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

    const uint32_t n_cnt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_OUT);
    pack_reconfig_data_format(CB_OUT);
    cb_wait_front(CB_IN0, KT);

    if (n_cnt > 0) {
        DeviceZoneScopedN("q8_nmajor_mm");
        uint32_t srca = CB_W;
        for (uint32_t ni = 0; ni < n_cnt; ++ni) {
            tile_regs_acquire();
            ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(2);
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                const uint32_t k0 = c * BLK_K;
                cb_wait_front(CB_W, BLK_K);
                cb_wait_front(CB_S, BLK_K);
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(0);
                    reconfig_data_format_srca(srca, CB_W);
                    srca = CB_W;
                    matmul_init(CB_IN0, CB_W, 0);
                    matmul_tiles(CB_IN0, CB_W, k0 + j, j, 0);
                    reconfig_data_format_srca(srca, CB_S);
                    srca = CB_S;
                    copy_init(CB_S);
                    copy_tile(CB_S, j, 1);
                    ttiom::ops::q8_code_matmul_kernel_detail::apply_scale_accumulate(2, 0, 1);
                }
                cb_pop_front(CB_W, BLK_K);
                cb_pop_front(CB_S, BLK_K);
            }
            if constexpr (!OUT_FP32) {
                typecast_tile_init<f32, bf16>();
                typecast_tile<f32, bf16>(2);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_OUT, 1);
            pack_reconfig_data_format(CB_OUT);
            pack_tile(2, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
    }

    cb_pop_front(CB_IN0, KT);
}
