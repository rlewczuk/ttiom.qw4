// SPDX-License-Identifier: Apache-2.0
// TRISC: single-pass decode matmul over QGate, K, V (BF16 out), and IndexQK with per-block format & MathFidelity.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

namespace {

using namespace ckernel;

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbWBf16 = 1;
constexpr uint32_t kCbWBfp8 = 2;
constexpr uint32_t kCbWBfp4 = 3;
constexpr uint32_t kCbOutFp32 = 16;
constexpr uint32_t kCbOutBf16 = 17;

constexpr uint32_t cb_for_fmt(uint32_t fmt) {
    return (fmt == 0) ? kCbWBf16 : ((fmt == 1 || fmt == 3) ? kCbWBfp8 : kCbWBfp4);
}

constexpr MathFidelity to_fidelity(uint32_t code) {
    return (code == 0)
               ? MathFidelity::LoFi
               : ((code == 1) ? MathFidelity::HiFi2 : ((code == 2) ? MathFidelity::HiFi3 : MathFidelity::HiFi4));
}

template <MathFidelity Fid>
ALWI void matmul_init_fid(uint32_t in0_cb_id, uint32_t in1_cb_id) {
    state_configure(in1_cb_id, in0_cb_id, __builtin_LINE());
    MATH((llk_math_matmul_init<Fid, MM_THROTTLE>(in0_cb_id, in1_cb_id, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, 0)));
}

template <uint32_t KT, uint32_t BLK_K, uint32_t FMT, uint32_t FID, uint32_t OUT_CB>
ALWI void run_qsa_block(uint32_t n_cnt, uint32_t& cur_cb_w, uint32_t& cur_cb_out, uint32_t& cur_fid) {
    if (n_cnt == 0) {
        return;
    }
    constexpr uint32_t CB_W = cb_for_fmt(FMT);
    constexpr MathFidelity kFid = to_fidelity(FID);
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    if constexpr (FMT == 3) {
        qsa_scaled_tiles<KT, BLK_K, OUT_CB>(n_cnt);
        cur_cb_w = 5;
        cur_cb_out = OUT_CB;
        cur_fid = 0xFFFFFFFFU;
        return;
    }
    if (CB_W != cur_cb_w) {
        reconfig_data_format_srca(CB_W);
        cur_cb_w = CB_W;
        cur_fid = 0xFFFFFFFFU;
    }
    if (OUT_CB != cur_cb_out) {
        pack_reconfig_data_format(OUT_CB);
        cur_cb_out = OUT_CB;
    }
    if (cur_fid != FID) {
        matmul_init_fid<kFid>(kCbIn0, CB_W);
        cur_fid = FID;
    }

    for (uint32_t ni = 0; ni < n_cnt; ++ni) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            const uint32_t k0 = c * BLK_K;
            cb_wait_front(CB_W, BLK_K);
            for (uint32_t j = 0; j < BLK_K; ++j) {
                UNPACK((llk_unpack_AB_matmul(kCbIn0, CB_W, k0 + j, j)));
                MATH((llk_math_matmul<kFid, MM_THROTTLE>(0)));
            }
            cb_pop_front(CB_W, BLK_K);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(OUT_CB, 1);
        pack_tile(0, OUT_CB);
        tile_regs_release();
        cb_push_back(OUT_CB, 1);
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
    constexpr uint32_t FID_0 = get_compile_time_arg_val(6);
    constexpr uint32_t FID_1 = get_compile_time_arg_val(7);
    constexpr uint32_t FID_2 = get_compile_time_arg_val(8);
    constexpr uint32_t FID_3 = get_compile_time_arg_val(9);

    const uint32_t n_cnt0 = get_arg_val<uint32_t>(0);
    const uint32_t n_cnt1 = get_arg_val<uint32_t>(1);
    const uint32_t n_cnt2 = get_arg_val<uint32_t>(2);
    const uint32_t n_cnt3 = get_arg_val<uint32_t>(3);

    constexpr uint32_t init_cb_w = cb_for_fmt(FMT_0);
    compute_kernel_hw_startup(init_cb_w, kCbIn0, kCbOutFp32);
    cb_wait_front(kCbIn0, KT);

    {
        DeviceZoneScopedN("qsa_dec_mm");
        uint32_t cur_cb_w = init_cb_w;
        uint32_t cur_cb_out = kCbOutFp32;
        uint32_t cur_fid = 0xFFFFFFFFU;

        run_qsa_block<KT, BLK_K, FMT_0, FID_0, kCbOutFp32>(n_cnt0, cur_cb_w, cur_cb_out, cur_fid);
        run_qsa_block<KT, BLK_K, FMT_1, FID_1, kCbOutFp32>(n_cnt1, cur_cb_w, cur_cb_out, cur_fid);
        run_qsa_block<KT, BLK_K, FMT_2, FID_2, kCbOutBf16>(n_cnt2, cur_cb_w, cur_cb_out, cur_fid);
        run_qsa_block<KT, BLK_K, FMT_3, FID_3, kCbOutFp32>(n_cnt3, cur_cb_w, cur_cb_out, cur_fid);
    }

    cb_pop_front(kCbIn0, KT);
}
