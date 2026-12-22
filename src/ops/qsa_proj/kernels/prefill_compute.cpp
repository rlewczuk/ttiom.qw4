// SPDX-License-Identifier: Apache-2.0
// TRISC: 2D-multicast prefill block matmul over QGate, K, V (BF16 out), and IndexQK with per-block format/fidelity.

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
    if (code == 0) {
        return MathFidelity::LoFi;
    }
    if (code == 1) {
        return MathFidelity::HiFi2;
    }
    if (code == 2) {
        return MathFidelity::HiFi3;
    }
    return MathFidelity::HiFi4;
}

template <MathFidelity Fid>
ALWI void matmul_block_init_fid(
    uint32_t in0_cb_id, uint32_t in1_cb_id, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    state_configure(in1_cb_id, in0_cb_id, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, 0, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<Fid, MM_THROTTLE>(in0_cb_id, in1_cb_id, 0, ct_dim, rt_dim)));
}

template <MathFidelity Fid, uint32_t KT, uint32_t BLK_K>
ALWI void matmul_block_chunk_fid(uint32_t in0_cb_id, uint32_t in1_cb_id, uint32_t k0, uint32_t cw, uint32_t rh) {
    for (uint32_t j = 0; j < BLK_K; ++j) {
        UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, k0 + j, j, cw, rh, KT)));
        MATH((llk_math_matmul<Fid, MM_THROTTLE>(0, cw, rh)));
    }
}

template <uint32_t KT, uint32_t BLK_K, uint32_t MAX_CW, uint32_t FMT, uint32_t FID, uint32_t OUT_CB>
ALWI void run_prefill_block(
    uint32_t n_cnt,
    uint32_t rh,
    uint32_t& cur_cb_w,
    uint32_t& cur_cb_out,
    uint32_t& cur_fid,
    uint32_t& cur_cw,
    uint32_t& cur_rh) {
    if (n_cnt == 0) {
        return;
    }
    constexpr uint32_t CB_W = cb_for_fmt(FMT);
    constexpr MathFidelity kFid = to_fidelity(FID);
    constexpr uint32_t SLOT_TILES = MAX_CW * BLK_K;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    if (rh == 0) {
        for (uint32_t c_off = 0; c_off < n_cnt; c_off += MAX_CW) {
            for (uint32_t kc = 0; kc < CHUNKS_PER_N; ++kc) {
                cb_wait_front(CB_W, SLOT_TILES);
                cb_pop_front(CB_W, SLOT_TILES);
                if constexpr (FMT == 3) {
                    cb_wait_front(5, BLK_K);
                    cb_pop_front(5, BLK_K);
                }
            }
        }
        return;
    }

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

    for (uint32_t c_off = 0; c_off < n_cnt; c_off += MAX_CW) {
        const uint32_t rem = n_cnt - c_off;
        const uint32_t cw = (rem < MAX_CW) ? rem : MAX_CW;

        if (cur_fid != FID || cur_cw != cw || cur_rh != rh) {
            matmul_block_init_fid<kFid>(kCbIn0, CB_W, cw, rh, KT);
            UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_W, (cw > 1U) ? BLK_K : 1U)));
            cur_fid = FID;
            cur_cw = cw;
            cur_rh = rh;
        }

        tile_regs_acquire();
        for (uint32_t kc = 0; kc < CHUNKS_PER_N; ++kc) {
            cb_wait_front(CB_W, SLOT_TILES);
            matmul_block_chunk_fid<kFid, KT, BLK_K>(kCbIn0, CB_W, kc * BLK_K, cw, rh);
            cb_pop_front(CB_W, SLOT_TILES);
        }
        tile_regs_commit();
        tile_regs_wait();
        const uint32_t n_out = rh * cw;
        for (uint32_t i = 0; i < n_out; ++i) {
            cb_reserve_back(OUT_CB, 1);
            pack_tile(i, OUT_CB);
            cb_push_back(OUT_CB, 1);
        }
        tile_regs_release();
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_CW = get_compile_time_arg_val(2);
    constexpr uint32_t M_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t GRID_R = get_compile_time_arg_val(4);
    constexpr uint32_t MAX_RH = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_M_PASSES = get_compile_time_arg_val(6);
    constexpr uint32_t FMT_0 = get_compile_time_arg_val(7);
    constexpr uint32_t FMT_1 = get_compile_time_arg_val(8);
    constexpr uint32_t FMT_2 = get_compile_time_arg_val(9);
    constexpr uint32_t FMT_3 = get_compile_time_arg_val(10);
    constexpr uint32_t FID_0 = get_compile_time_arg_val(11);
    constexpr uint32_t FID_1 = get_compile_time_arg_val(12);
    constexpr uint32_t FID_2 = get_compile_time_arg_val(13);
    constexpr uint32_t FID_3 = get_compile_time_arg_val(14);

    const uint32_t row_y = get_arg_val<uint32_t>(0);
    const uint32_t n_cnt0 = get_arg_val<uint32_t>(1);
    const uint32_t n_cnt1 = get_arg_val<uint32_t>(2);
    const uint32_t n_cnt2 = get_arg_val<uint32_t>(3);
    const uint32_t n_cnt3 = get_arg_val<uint32_t>(4);

    constexpr uint32_t init_cb_w = cb_for_fmt(FMT_0);
    compute_kernel_hw_startup(init_cb_w, kCbIn0, kCbOutFp32);

    DeviceZoneScopedN("qsa_pre_mm");
    uint32_t cur_cb_w = init_cb_w;
    uint32_t cur_cb_out = kCbOutFp32;
    uint32_t cur_fid = 0xFFFFFFFFU;
    uint32_t cur_cw = 0;
    uint32_t cur_rh = 0;

    constexpr uint32_t PASS_M = GRID_R * MAX_RH;
    for (uint32_t pass = 0; pass < NUM_M_PASSES; ++pass) {
        const uint32_t pass_m_start = pass * PASS_M;
        const uint32_t rem_m = M_TILES - pass_m_start;
        const uint32_t pass_m_rem = (rem_m < PASS_M) ? rem_m : PASS_M;
        const uint32_t r_start = (row_y * MAX_RH < pass_m_rem) ? (row_y * MAX_RH) : pass_m_rem;
        const uint32_t r_end = ((row_y + 1U) * MAX_RH < pass_m_rem) ? ((row_y + 1U) * MAX_RH) : pass_m_rem;
        const uint32_t rh = r_end - r_start;

        if (rh > 0) {
            cb_wait_front(kCbIn0, rh * KT);
        }

        run_prefill_block<KT, BLK_K, MAX_CW, FMT_0, FID_0, kCbOutFp32>(
            n_cnt0, rh, cur_cb_w, cur_cb_out, cur_fid, cur_cw, cur_rh);
        run_prefill_block<KT, BLK_K, MAX_CW, FMT_1, FID_1, kCbOutFp32>(
            n_cnt1, rh, cur_cb_w, cur_cb_out, cur_fid, cur_cw, cur_rh);
        run_prefill_block<KT, BLK_K, MAX_CW, FMT_2, FID_2, kCbOutBf16>(
            n_cnt2, rh, cur_cb_w, cur_cb_out, cur_fid, cur_cw, cur_rh);
        run_prefill_block<KT, BLK_K, MAX_CW, FMT_3, FID_3, kCbOutFp32>(
            n_cnt3, rh, cur_cb_w, cur_cb_out, cur_fid, cur_cw, cur_rh);

        if (rh > 0) {
            cb_pop_front(kCbIn0, rh * KT);
        }
    }
}
