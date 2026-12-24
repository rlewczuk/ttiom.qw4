// SPDX-License-Identifier: Apache-2.0
//
// ttiom engram_add: TRISC compute, FP32 DST (UnpackToDestFp32).
//   Per tile-row rt = 0 .. NUM_TILE_ROWS - 1:
//     Pass 1: computes 4 partial sums per row over this worker's 4 tiles:
//       slot 0 (left)    = sum key^2
//       slot 1 (left+1)  = sum streams^2
//       slot 2 (right)   = sum (key * W_k) * (streams * W_q)
//       slot 3 (right+1) = sum value^2
//       packed into 1 tile cb_part.
//     Reduce (reducer c == 0):
//       sums cb_recv[0..15] in ascending c = 0..15, computes r_k, r_q, d, gate, r_c, scale_n = gate * r_c,
//       packs gate (left) and scale_n (left+1) into 1 tile cb_s.
//     Pass 2a:
//       gated = value * gate -> cb_gated (4 tiles)
//       n     = value * scale_n * W_c -> cb_n (4 tiles, consumed by NCRISC)
//       c_init = n * conv_w[3] -> cb_c_init (4 tiles)
//     Pass 2b:
//       C = c_init + tap1 * conv_w[2] + tap2 * conv_w[1] + tap3 * conv_w[0]
//       out = gated + silu(C)
//       streams_out = streams + out -> cb_out (4 tiles, written in place by BRISC).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t CB_KEY = get_compile_time_arg_val(0);
constexpr uint32_t CB_STREAMS = get_compile_time_arg_val(1);
constexpr uint32_t CB_VAL = get_compile_time_arg_val(2);
constexpr uint32_t CB_WK = get_compile_time_arg_val(3);
constexpr uint32_t CB_WQ = get_compile_time_arg_val(4);
constexpr uint32_t CB_WC = get_compile_time_arg_val(5);
constexpr uint32_t CB_CONV_W = get_compile_time_arg_val(6);
constexpr uint32_t CB_PART = get_compile_time_arg_val(7);
constexpr uint32_t CB_RECV = get_compile_time_arg_val(8);
constexpr uint32_t CB_S = get_compile_time_arg_val(9);
constexpr uint32_t CB_GATE = get_compile_time_arg_val(10);
constexpr uint32_t CB_SCALE_N = get_compile_time_arg_val(11);
constexpr uint32_t CB_GATED = get_compile_time_arg_val(12);
constexpr uint32_t CB_N = get_compile_time_arg_val(13);
constexpr uint32_t CB_C_INIT = get_compile_time_arg_val(14);
constexpr uint32_t CB_TAP = get_compile_time_arg_val(15);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(16);
constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(17);

constexpr uint32_t NUM_TILE_ROWS = get_compile_time_arg_val(18);
constexpr bool ZERO_CENTRED = get_compile_time_arg_val(19) != 0;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(20);
constexpr uint32_t INV_W_BITS = get_compile_time_arg_val(21);
constexpr uint32_t INV_SQRT_W_BITS = get_compile_time_arg_val(22);
constexpr bool HAS_LIVE_ROWS = get_compile_time_arg_val(23) != 0;

constexpr uint32_t TILES_PER_WORKER = 4;
constexpr uint32_t CHUNKS = 16;

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ttiom_engram_add {

using sfpi::dst_reg;
using sfpi::vFloat;

inline vFloat bits_to_vfloat(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt{bits};
    return vFloat(cvt.f);
}

// Band-0 (rows 0..3) helpers operating only on idxs = {0, 1, 8, 9}.
template <int A, int B, bool ZC>
inline void mul_w_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    constexpr int ab = A * 32;
    constexpr int bb = B * 32;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat w = dst_reg[bb + r];
        if constexpr (ZC) {
            w = w + 1.0f;
        }
        dst_reg[ab + r] = vFloat(dst_reg[ab + r]) * w;
    }
}

template <int ACC, int A, int B, bool FIRST>
inline void mac_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    constexpr int accb = ACC * 32;
    constexpr int ab = A * 32;
    constexpr int bb = B * 32;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat prod = vFloat(dst_reg[ab + r]) * vFloat(dst_reg[bb + r]);
        if constexpr (FIRST) {
            dst_reg[accb + r] = prod;
        } else {
            dst_reg[accb + r] = vFloat(dst_reg[accb + r]) + prod;
        }
    }
}

template <int ACC, int SRC, bool FIRST>
inline void sq_acc_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    constexpr int accb = ACC * 32;
    constexpr int sb = SRC * 32;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat v = dst_reg[sb + r];
        vFloat sq = v * v;
        if constexpr (FIRST) {
            dst_reg[accb + r] = sq;
        } else {
            dst_reg[accb + r] = vFloat(dst_reg[accb + r]) + sq;
        }
    }
}

template <int SRC_TILE, int DST_TILE, int SLOT>
inline void row_sum_live4_into_slot() {
    constexpr int sb = SRC_TILE * 32;
    constexpr int db = DST_TILE * 32;
    vFloat s =
        (vFloat(dst_reg[sb + 0]) + vFloat(dst_reg[sb + 1])) + (vFloat(dst_reg[sb + 8]) + vFloat(dst_reg[sb + 9]));
    vFloat t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    s = s + sfpi::subvec_shflror1(s);
    if constexpr (SLOT == 0) {
        dst_reg[db + 0] = s;
    } else if constexpr (SLOT == 1) {
        dst_reg[db + 1] = s;
    } else if constexpr (SLOT == 2) {
        dst_reg[db + 8] = s;
    } else {
        dst_reg[db + 9] = s;
    }
}

template <int BATCH>
inline void reduce_add_live4_batch() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = dst_reg[r];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + r]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + r]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + r]);
        }
        dst_reg[r] = acc;
    }
}

// Band-0 Pass 2a: DST 0 = value, DST 1 = gate, DST 2 = scale_n, DST 3 = W_c.
// Outputs: DST 0 = gated = value * gate, DST 1 = n = value * scale_n * W_c.
template <bool ZC>
inline void pass2a_gated_n_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat v = dst_reg[r];
        vFloat g = dst_reg[32 + r];
        vFloat sn = dst_reg[64 + r];
        vFloat wc = dst_reg[96 + r];
        if constexpr (ZC) {
            wc = wc + 1.0f;
        }
        dst_reg[r] = v * g;
        dst_reg[32 + r] = (v * sn) * wc;
    }
}

// Band-0: DST 2 = DST 1 * DST 3 (c_init = n * conv_w[3]).
inline void mul_13_to_2_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[64 + r] = vFloat(dst_reg[32 + r]) * vFloat(dst_reg[96 + r]);
    }
}

// Band-0 accurate FP32 SiLU on DST 0 (uses DST 1 as scratch).
inline void silu_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
    {
        const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
        const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
        constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            const int r = idxs[i];
            vFloat c = dst_reg[r];
            dst_reg[32 + r] = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(c, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        }
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat c = dst_reg[r];
        vFloat s = dst_reg[32 + r];
        v_if(c > 20.0f) { s = 1.0f; }
        v_endif;
        v_if(c < -40.0f) { s = 0.0f; }
        v_endif;
        dst_reg[r] = c * s;
    }
}

// Band-0: DST 0 = (DST 0 + DST 1) + DST 2.
inline void add3_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat out = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
        dst_reg[r] = out + vFloat(dst_reg[64 + r]);
    }
}

// Full-tile (all 32 regs) helpers matching the exact SFPI vFloat arithmetic and accumulation order of *_live4.
template <int A, int B, bool ZC>
inline void mul_w_full() {
    constexpr int ab = A * 32;
    constexpr int bb = B * 32;
    for (int r = 0; r < 32; ++r) {
        vFloat w = dst_reg[bb + r];
        if constexpr (ZC) {
            w = w + 1.0f;
        }
        dst_reg[ab + r] = vFloat(dst_reg[ab + r]) * w;
    }
}

template <int ACC, int A, int B, bool FIRST>
inline void mac_full() {
    constexpr int accb = ACC * 32;
    constexpr int ab = A * 32;
    constexpr int bb = B * 32;
    for (int r = 0; r < 32; ++r) {
        vFloat prod = vFloat(dst_reg[ab + r]) * vFloat(dst_reg[bb + r]);
        if constexpr (FIRST) {
            dst_reg[accb + r] = prod;
        } else {
            dst_reg[accb + r] = vFloat(dst_reg[accb + r]) + prod;
        }
    }
}

template <int ACC, int SRC, bool FIRST>
inline void sq_acc_full() {
    constexpr int accb = ACC * 32;
    constexpr int sb = SRC * 32;
    for (int r = 0; r < 32; ++r) {
        vFloat v = dst_reg[sb + r];
        vFloat sq = v * v;
        if constexpr (FIRST) {
            dst_reg[accb + r] = sq;
        } else {
            dst_reg[accb + r] = vFloat(dst_reg[accb + r]) + sq;
        }
    }
}

template <int BATCH>
inline void reduce_add_full_batch() {
    for (int r = 0; r < 32; ++r) {
        vFloat acc = dst_reg[r];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + r]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + r]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + r]);
        }
        dst_reg[r] = acc;
    }
}

template <bool ZC>
inline void pass2a_gated_n_full() {
    for (int r = 0; r < 32; ++r) {
        vFloat v = dst_reg[r];
        vFloat g = dst_reg[32 + r];
        vFloat sn = dst_reg[64 + r];
        vFloat wc = dst_reg[96 + r];
        if constexpr (ZC) {
            wc = wc + 1.0f;
        }
        dst_reg[r] = v * g;
        dst_reg[32 + r] = (v * sn) * wc;
    }
}

inline void mul_13_to_2_full() {
    for (int r = 0; r < 32; ++r) {
        dst_reg[64 + r] = vFloat(dst_reg[32 + r]) * vFloat(dst_reg[96 + r]);
    }
}

inline void add3_full() {
    for (int r = 0; r < 32; ++r) {
        vFloat out = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
        dst_reg[r] = out + vFloat(dst_reg[64 + r]);
    }
}

// Row sum of DST[SRC_TILE] into slot SLOT (0=left, 1=left+1, 2=right, 3=right+1) of DST[DST_TILE].
template <int SRC_TILE, int DST_TILE, int SLOT>
inline void row_sum_into_slot() {
    constexpr int sb = SRC_TILE * 32;
    constexpr int db = DST_TILE * 32;
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat s = (vFloat(dst_reg[sb + left]) + vFloat(dst_reg[sb + left + 1])) +
                       (vFloat(dst_reg[sb + right]) + vFloat(dst_reg[sb + right + 1]));
            vFloat t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            s = s + sfpi::subvec_shflror1(s);
            if constexpr (SLOT == 0) {
                dst_reg[db + left] = s;
            } else if constexpr (SLOT == 1) {
                dst_reg[db + left + 1] = s;
            } else if constexpr (SLOT == 2) {
                dst_reg[db + right] = s;
            } else {
                dst_reg[db + right + 1] = s;
            }
        }
    }
}

// Reducer step 1: from DST 0 (left=sum_kk, left+1=sum_qq, right=sum_kq, right+1=sum_vv),
// prepare DST 1 for rsqrt_tile(1): DST 1[left]=sum_kk/2048+eps, DST 1[left+1]=sum_qq/2048+eps, others=1.0f.
template <bool LIVE_FAST>
inline void reducer_prep_rk_rq(uint32_t inv_w_bits, uint32_t eps_bits) {
    const vFloat inv_w = bits_to_vfloat(inv_w_bits);
    const vFloat eps = bits_to_vfloat(eps_bits);
    const vFloat one = 1.0f;
    constexpr int PAIR_END = LIVE_FAST ? 16 : 32;
    constexpr int G_END = LIVE_FAST ? 2 : 8;
#pragma GCC unroll 2
    for (int pair = 0; pair < PAIR_END; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < G_END; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            dst_reg[32 + left] = vFloat(dst_reg[left]) * inv_w + eps;
            dst_reg[32 + left + 1] = vFloat(dst_reg[left + 1]) * inv_w + eps;
            dst_reg[32 + right] = one;
            dst_reg[32 + right + 1] = one;
        }
    }
}

// Reducer step 2: after rsqrt_tile(1), DST 1[left]=r_k, DST 1[left+1]=r_q.
// Compute d = ((sum_kq * r_k) * r_q) * inv_sqrt_w -> DST 2[left],
// and max(|d|, 1e-6) -> DST 1[left] (others = 1.0f) for sqrt_tile(1).
template <bool LIVE_FAST>
inline void reducer_prep_d(uint32_t inv_sqrt_w_bits) {
    const vFloat inv_sw = bits_to_vfloat(inv_sqrt_w_bits);
    const vFloat clamp_min = 1e-6f;
    const vFloat one = 1.0f;
    constexpr int PAIR_END = LIVE_FAST ? 16 : 32;
    constexpr int G_END = LIVE_FAST ? 2 : 8;
#pragma GCC unroll 2
    for (int pair = 0; pair < PAIR_END; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < G_END; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat d =
                ((vFloat(dst_reg[right]) * vFloat(dst_reg[32 + left])) * vFloat(dst_reg[32 + left + 1])) * inv_sw;
            dst_reg[64 + left] = d;
            vFloat ad = sfpi::abs(d);
            v_if(ad < clamp_min) { ad = clamp_min; }
            v_endif;
            dst_reg[32 + left] = ad;
            dst_reg[32 + left + 1] = one;
            dst_reg[32 + right] = one;
            dst_reg[32 + right + 1] = one;
        }
    }
}

// Reducer step 3: after sqrt_tile(1), DST 1[left] = sqrt(max(|d|, 1e-6)), DST 2[left] = d.
// Split into low-register-pressure loops so only neg_ln2_hi, p0, and x are live across _sfpu_sigmoid_prgm_<true>.
template <bool LIVE_FAST>
inline void reducer_gate_and_prep_rc(uint32_t inv_w_bits, uint32_t eps_bits) {
    constexpr int PAIR_END = LIVE_FAST ? 16 : 32;
    constexpr int G_END = LIVE_FAST ? 2 : 8;
    // 3a: compute signed x -> DST 3[left] (DST 2[left] still holds d).
#pragma GCC unroll 2
    for (int pair = 0; pair < PAIR_END; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < G_END; g += 2) {
            const int left = pair + g;
            vFloat d = dst_reg[64 + left];
            vFloat mag = dst_reg[32 + left];
            vFloat x = mag;
            v_if(d < 0.0f) { x = -mag; }
            v_endif;
            v_if(d == 0.0f) { x = 0.0f; }
            v_endif;
            dst_reg[96 + left] = x;
        }
    }
    // 3b: accurate FP32 sigmoid(x) -> DST 1[left] (only neg_ln2_hi, p0, x live).
    {
        const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
        const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
        constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
#pragma GCC unroll 2
        for (int pair = 0; pair < PAIR_END; pair += 16) {
#pragma GCC unroll 4
            for (int g = 0; g < G_END; g += 2) {
                const int left = pair + g;
                vFloat x = dst_reg[96 + left];
                dst_reg[32 + left] = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(x, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
            }
        }
    }
    // 3c: clamp gate for extreme |x| and d == 0 -> DST 2[left], prep r_c input -> DST 1[left].
    {
        const vFloat inv_w = bits_to_vfloat(inv_w_bits);
        const vFloat eps = bits_to_vfloat(eps_bits);
#pragma GCC unroll 2
        for (int pair = 0; pair < PAIR_END; pair += 16) {
#pragma GCC unroll 4
            for (int g = 0; g < G_END; g += 2) {
                const int left = pair + g;
                const int right = pair + 8 + g;
                vFloat d = dst_reg[64 + left];
                vFloat x = dst_reg[96 + left];
                vFloat gate = dst_reg[32 + left];
                v_if(x > 20.0f) { gate = 1.0f; }
                v_endif;
                v_if(x < -40.0f) { gate = 0.0f; }
                v_endif;
                v_if(d == 0.0f) { gate = 0.5f; }
                v_endif;
                dst_reg[64 + left] = gate;
                vFloat mean_vv = vFloat(dst_reg[right + 1]) * inv_w;
                dst_reg[32 + left] = (gate * gate) * mean_vv + eps;
                dst_reg[32 + left + 1] = 1.0f;
                dst_reg[32 + right] = 1.0f;
                dst_reg[32 + right + 1] = 1.0f;
            }
        }
    }
}

// Reducer step 4: after rsqrt_tile(1), DST 1[left] = r_c, DST 2[left] = gate.
// Write gate -> DST 0[left], scale_n = gate * r_c -> DST 0[left + 1].
template <bool LIVE_FAST>
inline void reducer_finish() {
    constexpr int PAIR_END = LIVE_FAST ? 16 : 32;
    constexpr int G_END = LIVE_FAST ? 2 : 8;
#pragma GCC unroll 2
    for (int pair = 0; pair < PAIR_END; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < G_END; g += 2) {
            const int left = pair + g;
            vFloat gate = dst_reg[64 + left];
            vFloat rc = dst_reg[32 + left];
            dst_reg[left] = gate;
            dst_reg[left + 1] = gate * rc;
        }
    }
}

// Accurate FP32 SiLU on all 32 regs of DST 0 (uses DST 1 as scratch for sigmoid): DST 0 = C * sigmoid_accurate(C).
inline void silu_full() {
    {
        const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
        const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
        constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
        for (int r = 0; r < 32; ++r) {
            vFloat c = dst_reg[r];
            dst_reg[32 + r] = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(c, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        }
    }
    for (int r = 0; r < 32; ++r) {
        vFloat c = dst_reg[r];
        vFloat s = dst_reg[32 + r];
        v_if(c > 20.0f) { s = 1.0f; }
        v_endif;
        v_if(c < -40.0f) { s = 0.0f; }
        v_endif;
        dst_reg[r] = c * s;
    }
}

}  // namespace ttiom_engram_add
#endif

namespace {

uint32_t srca = CB_KEY;

inline void copy(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (srca != cb) {
        reconfig_data_format_srca(srca, cb);
        srca = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void pass1_partials(bool live_fast) {
    DeviceZoneScopedN("ea_c_pass1");
    cb_wait_front(CB_KEY, TILES_PER_WORKER);
    cb_wait_front(CB_STREAMS, TILES_PER_WORKER);
    cb_wait_front(CB_VAL, TILES_PER_WORKER);

    cb_reserve_back(CB_PART, 1);
    pack_reconfig_data_format(CB_PART);
    tile_regs_acquire();

    if (live_fast) {
        // 1. p_kq -> DST 0[8] (slot 2)
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_KEY, k, 1);
            copy(CB_WK, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_engram_add::mul_w_live4<1, 2, ZERO_CENTRED>, 0, VectorMode::None)));
            copy(CB_STREAMS, k, 2);
            copy(CB_WQ, k, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_engram_add::mul_w_live4<2, 3, ZERO_CENTRED>, 0, VectorMode::None)));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::mac_live4<0, 1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::mac_live4<0, 1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::row_sum_live4_into_slot<0, 0, 2>, 0, VectorMode::None)));

        // 2. p_kk -> DST 0[0] (slot 0)
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_KEY, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_live4<1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_live4<1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::row_sum_live4_into_slot<1, 0, 0>, 0, VectorMode::None)));

        // 3. p_qq -> DST 0[1] (slot 1)
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_STREAMS, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_live4<1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_live4<1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::row_sum_live4_into_slot<1, 0, 1>, 0, VectorMode::None)));

        // 4. p_vv -> DST 0[9] (slot 3)
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_VAL, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_live4<1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_live4<1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::row_sum_live4_into_slot<1, 0, 3>, 0, VectorMode::None)));
    } else {
        // 1. p_kq = sum_k (key_k * W_k) * (streams_k * W_q) -> DST 0, then row_sum into DST 0[right] (slot 2).
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_KEY, k, 1);
            copy(CB_WK, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_engram_add::mul_w_full<1, 2, ZERO_CENTRED>, 0, VectorMode::None)));
            copy(CB_STREAMS, k, 2);
            copy(CB_WQ, k, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_engram_add::mul_w_full<2, 3, ZERO_CENTRED>, 0, VectorMode::None)));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::mac_full<0, 1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::mac_full<0, 1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::row_sum_into_slot<0, 0, 2>, 0, VectorMode::None)));

        // 2. p_kk = sum_k key_k^2 -> DST 0[left] (slot 0).
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_KEY, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_full<1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_full<1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::row_sum_into_slot<1, 0, 0>, 0, VectorMode::None)));

        // 3. p_qq = sum_k streams_k^2 -> DST 0[left+1] (slot 1).
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_STREAMS, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_full<1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_full<1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::row_sum_into_slot<1, 0, 1>, 0, VectorMode::None)));

        // 4. p_vv = sum_k value_k^2 -> DST 0[right+1] (slot 3).
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy(CB_VAL, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (k == 0) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_full<1, 2, true>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::sq_acc_full<1, 2, false>, 0, VectorMode::None)));
            }
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::row_sum_into_slot<1, 0, 3>, 0, VectorMode::None)));
    }

    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_PART);
    tile_regs_release();
    cb_push_back(CB_PART, 1);
    cb_pop_front(CB_KEY, TILES_PER_WORKER);
}

inline void reduce_stream(bool live_fast) {
    DeviceZoneScopedN("ea_c_reduce");
    cb_wait_front(CB_RECV, CHUNKS);
    cb_reserve_back(CB_S, 1);
    pack_reconfig_data_format(CB_S);

    tile_regs_acquire();
    if (live_fast) {
        if (srca != CB_RECV) {
            reconfig_data_format_srca(srca, CB_RECV);
            srca = CB_RECV;
        }
        copy_init(CB_RECV);
        copy_tile(CB_RECV, 0, 0);
        uint32_t c = 1;
        while (c < CHUNKS) {
            const uint32_t batch = (CHUNKS - c >= 3U) ? 3U : (CHUNKS - c);
            if (c > 1) {
                copy_init(CB_RECV);
            }
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_RECV, c + j, 1 + j);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (batch == 3U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::reduce_add_live4_batch<3>, 0, VectorMode::None)));
            } else if (batch == 2U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::reduce_add_live4_batch<2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::reduce_add_live4_batch<1>, 0, VectorMode::None)));
            }
            c += batch;
        }
    } else {
        if (srca != CB_RECV) {
            reconfig_data_format_srca(srca, CB_RECV);
            srca = CB_RECV;
        }
        copy_init(CB_RECV);
        copy_tile(CB_RECV, 0, 0);
        uint32_t c = 1;
        while (c < CHUNKS) {
            const uint32_t batch = (CHUNKS - c >= 3U) ? 3U : (CHUNKS - c);
            if (c > 1) {
                copy_init(CB_RECV);
            }
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_RECV, c + j, 1 + j);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (batch == 3U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::reduce_add_full_batch<3>, 0, VectorMode::None)));
            } else if (batch == 2U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::reduce_add_full_batch<2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::reduce_add_full_batch<1>, 0, VectorMode::None)));
            }
            c += batch;
        }
    }

    if (live_fast) {
        // Step 1: r_k, r_q
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::reducer_prep_rk_rq<true>, 0, VectorMode::None, INV_W_BITS, EPS_BITS)));
        rsqrt_tile_init();
        rsqrt_tile(1);

        // Step 2: d and sqrt(max(|d|, 1e-6))
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::reducer_prep_d<true>, 0, VectorMode::None, INV_SQRT_W_BITS)));
        sqrt_tile_init();
        sqrt_tile(1);

        // Step 3: gate and r_c
        sigmoid_tile_init<false>();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::reducer_gate_and_prep_rc<true>, 0, VectorMode::None, INV_W_BITS, EPS_BITS)));
        rsqrt_tile_init();
        rsqrt_tile(1);

        // Step 4: gate -> left, scale_n = gate * r_c -> left + 1
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::reducer_finish<true>, 0, VectorMode::None)));
    } else {
        // Step 1: r_k, r_q
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::reducer_prep_rk_rq<false>, 0, VectorMode::None, INV_W_BITS, EPS_BITS)));
        rsqrt_tile_init();
        rsqrt_tile(1);

        // Step 2: d and sqrt(max(|d|, 1e-6))
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::reducer_prep_d<false>, 0, VectorMode::None, INV_SQRT_W_BITS)));
        sqrt_tile_init();
        sqrt_tile(1);

        // Step 3: gate and r_c
        sigmoid_tile_init<false>();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_engram_add::reducer_gate_and_prep_rc<false>, 0, VectorMode::None, INV_W_BITS, EPS_BITS)));
        rsqrt_tile_init();
        rsqrt_tile(1);

        // Step 4: gate -> left, scale_n = gate * r_c -> left + 1
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::reducer_finish<false>, 0, VectorMode::None)));
    }

    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_S);
    tile_regs_release();

    // Pop cb_recv BEFORE pushing cb_s so reducer BRISC cannot multicast next tile-row before cb_recv is free.
    cb_pop_front(CB_RECV, CHUNKS);
    cb_push_back(CB_S, 1);
}

inline void pass2a_gated_n_cinit(bool live_fast) {
    DeviceZoneScopedN("ea_c_pass2a");
    cb_wait_front(CB_GATE, 1);
    cb_wait_front(CB_SCALE_N, 1);

    if (live_fast) {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            cb_reserve_back(CB_GATED, 1);
            cb_reserve_back(CB_N, 1);
            cb_reserve_back(CB_C_INIT, 1);
            tile_regs_acquire();
            copy(CB_VAL, k, 0);
            copy(CB_GATE, 0, 1);
            copy(CB_SCALE_N, 0, 2);
            copy(CB_WC, k, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_engram_add::pass2a_gated_n_live4<ZERO_CENTRED>, 0, VectorMode::None)));
            copy(CB_CONV_W, 3U * TILES_PER_WORKER + k, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::mul_13_to_2_live4, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_GATED);
            pack_tile(0, CB_GATED);
            pack_reconfig_data_format(CB_N);
            pack_tile(1, CB_N);
            pack_reconfig_data_format(CB_C_INIT);
            pack_tile(2, CB_C_INIT);
            tile_regs_release();
            cb_push_back(CB_GATED, 1);
            cb_push_back(CB_N, 1);
            cb_push_back(CB_C_INIT, 1);
        }
    } else {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            cb_reserve_back(CB_GATED, 1);
            cb_reserve_back(CB_N, 1);
            cb_reserve_back(CB_C_INIT, 1);
            tile_regs_acquire();
            copy(CB_VAL, k, 0);
            copy(CB_GATE, 0, 1);
            copy(CB_SCALE_N, 0, 2);
            copy(CB_WC, k, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_engram_add::pass2a_gated_n_full<ZERO_CENTRED>, 0, VectorMode::None)));
            copy(CB_CONV_W, 3U * TILES_PER_WORKER + k, 3);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::mul_13_to_2_full, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_GATED);
            pack_tile(0, CB_GATED);
            pack_reconfig_data_format(CB_N);
            pack_tile(1, CB_N);
            pack_reconfig_data_format(CB_C_INIT);
            pack_tile(2, CB_C_INIT);
            tile_regs_release();
            cb_push_back(CB_GATED, 1);
            cb_push_back(CB_N, 1);
            cb_push_back(CB_C_INIT, 1);
        }
    }

    cb_pop_front(CB_VAL, TILES_PER_WORKER);
    cb_pop_front(CB_GATE, 1);
    cb_pop_front(CB_SCALE_N, 1);
}

inline void pass2b_conv_silu_add(bool live_fast) {
    DeviceZoneScopedN("ea_c_pass2b");
    cb_wait_front(CB_TAP, 3U * TILES_PER_WORKER);
    cb_wait_front(CB_C_INIT, TILES_PER_WORKER);
    cb_wait_front(CB_GATED, TILES_PER_WORKER);

    pack_reconfig_data_format(CB_OUT);
    if (live_fast) {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            copy(CB_C_INIT, k, 0);
            for (uint32_t j = 0; j < 3U; ++j) {
                const uint32_t w_tap = 2U - j;
                copy(CB_TAP, j * TILES_PER_WORKER + k, 1);
                copy(CB_CONV_W, w_tap * TILES_PER_WORKER + k, 2);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::mac_live4<0, 1, 2, false>, 0, VectorMode::None)));
            }
            sigmoid_tile_init<false>();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::silu_live4, 0, VectorMode::None)));
            copy(CB_GATED, k, 1);
            copy(CB_STREAMS, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::add3_live4, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
    } else {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            copy(CB_C_INIT, k, 0);
            for (uint32_t j = 0; j < 3U; ++j) {
                const uint32_t w_tap = 2U - j;
                copy(CB_TAP, j * TILES_PER_WORKER + k, 1);
                copy(CB_CONV_W, w_tap * TILES_PER_WORKER + k, 2);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_engram_add::mac_full<0, 1, 2, false>, 0, VectorMode::None)));
            }
            sigmoid_tile_init<false>();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::silu_full, 0, VectorMode::None)));
            copy(CB_GATED, k, 1);
            copy(CB_STREAMS, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_engram_add::add3_full, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
    }

    cb_pop_front(CB_TAP, 3U * TILES_PER_WORKER);
    cb_pop_front(CB_C_INIT, TILES_PER_WORKER);
    cb_pop_front(CB_GATED, TILES_PER_WORKER);
    cb_pop_front(CB_STREAMS, TILES_PER_WORKER);
}

}  // namespace

void kernel_main() {
    const uint32_t is_reducer = get_arg_val<uint32_t>(0);

    bool live_fast = false;
    if constexpr (HAS_LIVE_ROWS) {
        cb_wait_front(CB_LIVE_SCRATCH, 1);
        const uint32_t m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(CB_LIVE_SCRATCH, 0));
        cb_pop_front(CB_LIVE_SCRATCH, 1);
        live_fast = (NUM_TILE_ROWS == 1U && m_live >= 1U && m_live <= 4U);
    }

    compute_kernel_hw_startup(CB_KEY, CB_PART);

    // Wait once for weights (kept in CBs across all tile-rows).
    cb_wait_front(CB_WK, TILES_PER_WORKER);
    cb_wait_front(CB_WQ, TILES_PER_WORKER);
    cb_wait_front(CB_WC, TILES_PER_WORKER);
    cb_wait_front(CB_CONV_W, 4U * TILES_PER_WORKER);

    for (uint32_t rt = 0; rt < NUM_TILE_ROWS; ++rt) {
        pass1_partials(live_fast);
        if (is_reducer != 0) {
            reduce_stream(live_fast);
        }
        pass2a_gated_n_cinit(live_fast);
        pass2b_conv_silu_add(live_fast);
    }

    cb_pop_front(CB_WK, TILES_PER_WORKER);
    cb_pop_front(CB_WQ, TILES_PER_WORKER);
    cb_pop_front(CB_WC, TILES_PER_WORKER);
    cb_pop_front(CB_CONV_W, 4U * TILES_PER_WORKER);
}
