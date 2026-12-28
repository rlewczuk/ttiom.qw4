// SPDX-License-Identifier: Apache-2.0
//
// qsa_attention_groups data movement (both RISCs by compile-time arg 0: role 0 = BRISC/K, role 1 = NCRISC/Q+V).
// Direct 4-token BFP8_b group-ID stream: reads picks[r] (K u32s) + list_tails[r] (2 u32s) directly on device,
// deduplicates 32-row KV source tiles within each 8-group chunk, reads contiguous aligned tiles straight into
// cb_k / cb_v with zero copy, and skips padded rows r >= live_rows[0] when live_rows_table is provided.
// Preserves qsa_attention's exact 128-entry piece & fan-in-3 combine tree for bitwise output identity.
//
// Provenance:
// - Directly reused from EXP-QSA-GATHER winning Path A kernel:
//   ttic/perf/experiments/261219-EXP-QSA-GATHER/src/ops/qsa_attention_groups/kernels/dataflow.cpp.
// - Task scheduling, record layout, combine tree, and write_out adapted from ttiom.qw4
//   src/ops/qsa_attention/kernels/dataflow.cpp (Apache-2.0).
// - Dual-DM 4-token BFP8_b sub-block offset helpers and deduplicated BFP8_b tile gather adapted from:
//   - Exit src.ref/tenstorrent/qwen4-35b-p150x1-4 (commit cf231d1652151cb8c67df40687ffa24e0b219320,
//     port/kernels/longkv/qsa_sparse_gather_bf8_dm.cpp, Apache-2.0)
//   - Lottolabs src.ref/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model
//     (commit c493aefb6a9ebdacf03690d87be5b30199663787,
//     code/models/demos/blackhole/qwen4/qsa_bfp8_gather_kernel.cpp, Apache-2.0).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);
constexpr uint32_t picks_width = get_compile_time_arg_val(2);  // K
constexpr uint32_t piece = get_compile_time_arg_val(3);        // P (128)
constexpr uint32_t fan_in = get_compile_time_arg_val(4);       // F (3)
constexpr uint32_t unit_level = get_compile_time_arg_val(5);   // u
constexpr uint32_t unit_pieces = get_compile_time_arg_val(6);  // F^u
constexpr uint32_t slots_per_row = get_compile_time_arg_val(7);
constexpr uint32_t num_cores = get_compile_time_arg_val(8);
constexpr uint32_t pool_depth = get_compile_time_arg_val(9);
constexpr uint32_t top_level = get_compile_time_arg_val(10);
constexpr uint32_t seq = get_compile_time_arg_val(11);
constexpr bool q_fp32 = get_compile_time_arg_val(12) != 0;
constexpr bool has_live_rows = get_compile_time_arg_val(13) != 0;
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(14);
constexpr uint32_t cb_task = get_compile_time_arg_val(15);
constexpr uint32_t cb_q = get_compile_time_arg_val(16);
constexpr uint32_t cb_mask = get_compile_time_arg_val(17);
constexpr uint32_t cb_k = get_compile_time_arg_val(18);
constexpr uint32_t cb_v = get_compile_time_arg_val(19);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(20);
constexpr uint32_t cb_part = get_compile_time_arg_val(21);
constexpr uint32_t cb_min = get_compile_time_arg_val(22);
constexpr uint32_t cb_node = get_compile_time_arg_val(23);
constexpr uint32_t cb_out = get_compile_time_arg_val(24);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(25);
constexpr uint32_t cb_pool = get_compile_time_arg_val(26);
constexpr uint32_t cb_stack = get_compile_time_arg_val(27);
constexpr uint32_t sem_published = get_compile_time_arg_val(28);
constexpr uint32_t sem_written = get_compile_time_arg_val(29);
constexpr uint32_t picks_page = get_compile_time_arg_val(30);
constexpr uint32_t tails_page = get_compile_time_arg_val(31);
constexpr uint32_t live_page = get_compile_time_arg_val(32);
constexpr uint32_t cb_first = get_compile_time_arg_val(33);
constexpr uint32_t kBounceBytes = get_compile_time_arg_val(34);
constexpr uint32_t kStageBytes = get_compile_time_arg_val(35);
constexpr uint32_t cb_vjob = get_compile_time_arg_val(36);
constexpr uint32_t cb_lfirst = get_compile_time_arg_val(37);
constexpr uint32_t cb_lmin = get_compile_time_arg_val(38);
constexpr uint32_t grid_y = get_compile_time_arg_val(39);

constexpr auto q_args = TensorAccessorArgs<40>();
constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto picks_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto tails_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<tails_args.next_compile_time_args_offset()>();
constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

namespace {

constexpr uint32_t kSkip = 0xFFFF'FFFFU;
constexpr uint32_t kEnd = 0, kPiece = 1, kNode = 2, kCopy = 3, kStore = 4, kPublish = 5, kOut = 6, kZero = 7,
                   kInput = 8;
constexpr uint32_t kDt = 8;
constexpr uint32_t kv_tile = 1088;  // BFP8_b 32x32 tile: 64 B exponents + 1,024 B mantissas
constexpr uint32_t es = q_fp32 ? 4 : 2;
constexpr uint32_t q_tile = 1024 * es;
constexpr uint32_t face_row = 16 * es;
constexpr uint32_t f32_tile = 4096;
constexpr uint32_t record_bytes = 4 * f32_tile;
constexpr uint32_t pool_header = ((16 * pool_depth) + 63) & ~63U;
constexpr uint32_t sem_arrived_base = 2;
constexpr uint32_t arrived_slots = 6;
constexpr bool use_push_notify = (slots_per_row <= num_cores) && (top_level * (fan_in - 1) <= arrived_slots);
constexpr uint32_t row_tiles = seq / 32;
constexpr uint32_t seq_groups = seq / 4;
constexpr uint32_t piece_groups = piece / 4;
constexpr uint32_t picks_bytes = ((picks_width * 4) + 63) & ~63U;
constexpr uint32_t kMaxSlotsPerRow = pool_depth - 1;

// Scratch offsets (relative to 64-B aligned scr):
// Role 0: [picks (picks_bytes) | tails (64) | live (64) | 2 x bounce (2*kBounceBytes)]
constexpr uint32_t r0_picks_off = 0;
constexpr uint32_t r0_tails_off = picks_bytes;
constexpr uint32_t r0_live_off = r0_tails_off + 64;
constexpr uint32_t r0_bounce_off = r0_live_off + 64;
// Role 1: [2 x bounce (2*kBounceBytes) | stage (kStageBytes) | zero (64)]
constexpr uint32_t r1_bounce_off = 0;
constexpr uint32_t r1_stage_off = r1_bounce_off + (2u * kBounceBytes);
constexpr uint32_t r1_zero_off = r1_stage_off + kStageBytes;

static_assert((r0_picks_off & 63U) == 0U);
static_assert((r0_tails_off & 63U) == 0U);
static_assert((r0_live_off & 63U) == 0U);
static_assert((r0_bounce_off & 63U) == 0U);
static_assert((r1_bounce_off & 63U) == 0U);
static_assert((r1_stage_off & 63U) == 0U);
static_assert((r1_zero_off & 63U) == 0U);

template <typename T = uint32_t>
FORCE_INLINE volatile tt_l1_ptr T* l1(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr T*>(addr);
}

FORCE_INLINE void local_copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_async_read(get_noc_addr(src), dst, bytes);
}

// BFP8_b 1,088-B tile layout helpers for 4-row sub-block sub in 0..7:
FORCE_INLINE uint32_t bfp8_mant_f0(uint32_t sub) { return (sub < 4u) ? (64u + sub * 64u) : (576u + (sub - 4u) * 64u); }
FORCE_INLINE uint32_t bfp8_mant_f1(uint32_t sub) { return (sub < 4u) ? (320u + sub * 64u) : (832u + (sub - 4u) * 64u); }
FORCE_INLINE uint32_t bfp8_exp_w0(uint32_t sub) { return (sub < 4u) ? sub : (8u + (sub - 4u)); }

struct Banks {
    uint64_t addr[kDt];
    uint32_t stride;
};

template <typename A>
Banks banks_of(const A& acc) {
    Banks b;
    for (uint32_t t = 0; t < kDt; ++t) {
        b.addr[t] = acc.get_noc_addr(t, 0);
    }
    b.stride = static_cast<uint32_t>(acc.get_noc_addr(kDt, 0)) - static_cast<uint32_t>(b.addr[0]);
    return b;
}

// Compute DRAM tile-row offset (in bytes within bank) and 4-row sub-block (0..7) for group b4 and KV head g.
FORCE_INLINE void group_coords(uint32_t b4, uint32_t g, uint32_t stride, uint32_t& tile_off, uint32_t& sub) {
    uint32_t u = 0;
    uint32_t sq_g = b4;
    if (b4 >= seq_groups) {
        u = b4 / seq_groups;
        sq_g = b4 - (u * seq_groups);
    }
    const uint32_t rt = (((u * 2u) + g) * row_tiles) + (sq_g >> 3);
    tile_off = rt * stride;
    sub = sq_g & 7u;
}

// Zero rows [cnt .. 31] of all 8 BFP8_b d-tiles at dst (both exponents and mantissas).
void zero_tail_rows(uint32_t dst, uint32_t cnt) {
    for (uint32_t t = 0; t < kDt; ++t) {
        const uint32_t tile = dst + (t * kv_tile);
        for (uint32_t c = cnt; c < 32u; ++c) {
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t fd = (2u * (c >> 4)) + h;
                *l1<uint8_t>(tile + (16u * fd) + (c & 15u)) = 0;
                volatile tt_l1_ptr uint32_t* m = l1(tile + 64u + (256u * fd) + (16u * (c & 15u)));
                m[0] = 0;
                m[1] = 0;
                m[2] = 0;
                m[3] = 0;
            }
        }
    }
}

struct ChunkPlan {
    uint32_t n_slots;
    uint32_t cnt;
    bool identity;
    uint8_t slot_sub[8];
    uint8_t slot_nrows[8];
    uint8_t slot_u[8];
};

// Stage 1 of pipelined gather: deduplicate source tiles for one 32-token chunk and issue async DRAM reads into bounce.
void issue_chunk_dram(
    const Banks& bk,
    uint32_t g,
    const volatile tt_l1_ptr uint32_t* grp_ids,
    uint32_t n_full,
    bool has_tail,
    uint32_t tail_blk,
    uint32_t tail_cnt,
    uint32_t bounce,
    uint32_t rot,
    ChunkPlan& cp) {
    const uint32_t n_slots = n_full + (has_tail ? 1u : 0u);
    cp.n_slots = n_slots;
    cp.cnt = (n_full * 4u) + (has_tail ? tail_cnt : 0u);
    cp.identity = false;

    uint32_t slot_tile[8];
    for (uint32_t s = 0; s < n_full; ++s) {
        uint32_t off = 0, sub = 0;
        group_coords(grp_ids[s], g, bk.stride, off, sub);
        slot_tile[s] = off;
        cp.slot_sub[s] = static_cast<uint8_t>(sub);
        cp.slot_nrows[s] = 4u;
    }
    if (has_tail) {
        uint32_t off = 0, sub = 0;
        group_coords(tail_blk, g, bk.stride, off, sub);
        slot_tile[n_full] = off;
        cp.slot_sub[n_full] = static_cast<uint8_t>(sub);
        cp.slot_nrows[n_full] = static_cast<uint8_t>(tail_cnt);
    }

    if (n_full == 8u && !has_tail && cp.slot_sub[0] == 0u) {
        const uint32_t t0_off = slot_tile[0];
        bool id = true;
        for (uint32_t s = 1; s < 8u && id; ++s) {
            if (slot_tile[s] != t0_off || cp.slot_sub[s] != s) {
                id = false;
            }
        }
        if (id) {
            cp.identity = true;
            for (uint32_t j = 0; j < kDt; ++j) {
                const uint32_t t = (j + rot) & (kDt - 1u);
                noc_async_read(bk.addr[t] + t0_off, bounce + (t * kv_tile), kv_tile);
            }
            return;
        }
    }

    uint32_t uniq_tile[8];
    uint8_t uniq_hi[8];
    uint32_t n_uniq = 0;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const uint32_t off = slot_tile[s];
        uint32_t found = n_uniq;
        for (uint32_t u = 0; u < n_uniq; ++u) {
            if (uniq_tile[u] == off) {
                found = u;
                break;
            }
        }
        if (found == n_uniq) {
            uniq_tile[n_uniq] = off;
            uniq_hi[n_uniq] = (cp.slot_sub[s] >= 4u) ? 1u : 0u;
            cp.slot_u[s] = static_cast<uint8_t>(n_uniq);
            ++n_uniq;
        } else {
            if (cp.slot_sub[s] >= 4u) {
                uniq_hi[found] = 1u;
            }
            cp.slot_u[s] = static_cast<uint8_t>(found);
        }
    }

    bool has_lo = false, has_hi = false;
    for (uint32_t u = 0; u < n_uniq; ++u) {
        if (uniq_hi[u] == 0u) {
            has_lo = true;
        } else {
            has_hi = true;
        }
    }

    for (uint32_t j = 0; j < kDt; ++j) {
        const uint32_t t = (j + rot) & (kDt - 1u);
        const uint32_t base = static_cast<uint32_t>(bk.addr[t]);
        if (has_lo) {
            noc_async_read_one_packet_set_state(bk.addr[t], 576u);
            for (uint32_t u = 0; u < n_uniq; ++u) {
                if (uniq_hi[u] == 0u) {
                    noc_async_read_one_packet_with_state(base + uniq_tile[u], bounce + (((u * kDt) + t) * kv_tile));
                }
            }
        }
        if (has_hi) {
            noc_async_read_one_packet_set_state(bk.addr[t], kv_tile);
            for (uint32_t u = 0; u < n_uniq; ++u) {
                if (uniq_hi[u] != 0u) {
                    noc_async_read_one_packet_with_state(base + uniq_tile[u], bounce + (((u * kDt) + t) * kv_tile));
                }
            }
        }
    }
}

// Stage 2 of pipelined gather: issue local NoC mantissa DMAs and RV32 exponent copies from bounce into dst.
// Caller must issue noc_async_read_barrier() afterwards (allowing overlap with next chunk's DRAM read).
void issue_chunk_unpack(const ChunkPlan& cp, uint32_t dst, uint32_t bounce) {
    if (cp.identity) {
        local_copy(dst, bounce, kDt * kv_tile);
        return;
    }
    bool used_local_dma = false;
    const uint64_t self = get_noc_addr(0);
    for (uint32_t s = 0; s < cp.n_slots; ++s) {
        const uint32_t sub = cp.slot_sub[s];
        const uint32_t nrows = cp.slot_nrows[s];
        const uint32_t de0 = bfp8_exp_w0(s);
        const uint32_t se0 = bfp8_exp_w0(sub);
        const uint32_t b_base = bounce + (static_cast<uint32_t>(cp.slot_u[s]) * kDt * kv_tile);
        const uint32_t dm0 = bfp8_mant_f0(s);
        const uint32_t dm1 = bfp8_mant_f1(s);
        const uint32_t sm0 = bfp8_mant_f0(sub);
        const uint32_t sm1 = bfp8_mant_f1(sub);

        if (nrows == 4u) {
            if (!used_local_dma) {
                noc_async_read_one_packet_set_state(self, 64u);
                used_local_dma = true;
            }
            for (uint32_t t = 0; t < kDt; ++t) {
                const uint32_t src_t = b_base + (t * kv_tile);
                const uint32_t dst_t = dst + (t * kv_tile);
                noc_async_read_one_packet_with_state(src_t + sm0, dst_t + dm0);
                noc_async_read_one_packet_with_state(src_t + sm1, dst_t + dm1);
                const volatile tt_l1_ptr uint32_t* es_ptr = l1(src_t);
                volatile tt_l1_ptr uint32_t* ed_ptr = l1(dst_t);
                ed_ptr[de0] = es_ptr[se0];
                ed_ptr[de0 + 4u] = es_ptr[se0 + 4u];
            }
        } else {
            const uint32_t deb0 = de0 * 4u, deb1 = (de0 + 4u) * 4u;
            const uint32_t seb0 = se0 * 4u, seb1 = (se0 + 4u) * 4u;
            for (uint32_t t = 0; t < kDt; ++t) {
                const uint32_t src_t = b_base + (t * kv_tile);
                const uint32_t dst_t = dst + (t * kv_tile);
                const volatile tt_l1_ptr uint8_t* s8 = l1<uint8_t>(src_t);
                volatile tt_l1_ptr uint8_t* d8 = l1<uint8_t>(dst_t);
                for (uint32_t i = 0; i < nrows; ++i) {
                    d8[deb0 + i] = s8[seb0 + i];
                    d8[deb1 + i] = s8[seb1 + i];
                    const volatile tt_l1_ptr uint32_t* m0s = l1(src_t + sm0 + (i * 16u));
                    volatile tt_l1_ptr uint32_t* m0d = l1(dst_t + dm0 + (i * 16u));
                    m0d[0] = m0s[0];
                    m0d[1] = m0s[1];
                    m0d[2] = m0s[2];
                    m0d[3] = m0s[3];
                    const volatile tt_l1_ptr uint32_t* m1s = l1(src_t + sm1 + (i * 16u));
                    volatile tt_l1_ptr uint32_t* m1d = l1(dst_t + dm1 + (i * 16u));
                    m1d[0] = m1s[0];
                    m1d[1] = m1s[1];
                    m1d[2] = m1s[2];
                    m1d[3] = m1s[3];
                }
            }
        }
    }
}

// Pipelined double-buffered gather of all `chunks` 32-token K or V chunks of one piece into `cb_dst`.
// Overlaps chunk c's DRAM read (into bounce[c & 1]) with chunk c-1's local NoC unpack (bounce[(c-1) & 1] -> cb_dst).
void gather_piece_pipelined(
    const Banks& bk,
    uint32_t g,
    const volatile tt_l1_ptr uint32_t* grp_ids,
    uint32_t n_piece_groups,
    uint32_t tail_blk,
    uint32_t tc_piece,
    uint32_t chunks,
    uint32_t cb_dst,
    uint32_t bounce,
    uint32_t rot_base) {
    ChunkPlan cp[2];
    auto issue_c = [&](uint32_t c) {
        const uint32_t g_off = c * 8u;
        const uint32_t n_full =
            (n_piece_groups > g_off) ? ((n_piece_groups - g_off < 8u) ? (n_piece_groups - g_off) : 8u) : 0u;
        const bool has_tail = (tc_piece > 0u) && (n_full < 8u) && (g_off + n_full == n_piece_groups);
        issue_chunk_dram(
            bk,
            g,
            grp_ids + g_off,
            n_full,
            has_tail,
            tail_blk,
            tc_piece,
            bounce + ((c & 1u) * kBounceBytes),
            rot_base + c,
            cp[c & 1u]);
    };

    issue_c(0u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t c = 1u; c < chunks; ++c) {
        issue_c(c);
        cb_reserve_back(cb_dst, kDt);
        const uint32_t dst = get_write_ptr(cb_dst);
        const uint32_t prev = (c - 1u) & 1u;
        issue_chunk_unpack(cp[prev], dst, bounce + (prev * kBounceBytes));
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (cp[prev].cnt < 32u) {
            zero_tail_rows(dst, cp[prev].cnt);
        }
        asm volatile("" ::: "memory");
        cb_push_back(cb_dst, kDt);
    }

    const uint32_t last = (chunks - 1u) & 1u;
    cb_reserve_back(cb_dst, kDt);
    const uint32_t dst = get_write_ptr(cb_dst);
    issue_chunk_unpack(cp[last], dst, bounce + (last * kBounceBytes));
    noc_async_read_barrier();
    if (cp[last].cnt < 32u) {
        zero_tail_rows(dst, cp[last].cnt);
    }
    asm volatile("" ::: "memory");
    cb_push_back(cb_dst, kDt);
}

template <typename A>
void gather_q(const A& q, uint32_t r, uint32_t g, uint32_t dst, uint32_t bounce, uint32_t rot) {
    const uint32_t rho = r & 31U;
    const uint32_t row_off = ((2 * (rho / 16)) * 256 * es) + ((rho & 15U) * face_row);
    // For FP32 Q (face_row = 64 B), every face row is 64-B aligned: read 64 B directly into cb_q (8.5x less DRAM
    // traffic and zero local NoC copy). Precompute per-bank base + tile-row stride and use one_packet_set_state.
    if constexpr (q_fp32) {
        if ((dst & 63U) == 0U) {
            if constexpr (q_args.is_dram) {
                const Banks qb = banks_of(q);
                const uint32_t r_tiles = rows / 32U;
                const uint32_t r_base = r / 32U;
                for (uint32_t j = 0; j < kDt; ++j) {
                    const uint32_t t = (j + rot) & (kDt - 1U);
                    const uint32_t bank_base = static_cast<uint32_t>(qb.addr[t]) + row_off;
                    const uint32_t d_tile = dst + (t * q_tile);
                    noc_async_read_one_packet_set_state(qb.addr[t], face_row);
                    for (uint32_t i = 0; i < 8; ++i) {
                        const uint32_t h = (8 * g) + i;
                        const uint32_t a_off = bank_base + (((h * r_tiles) + r_base) * qb.stride);
                        const uint32_t d = d_tile + (i * face_row);
                        noc_async_read_one_packet_with_state(a_off, d);
                        noc_async_read_one_packet_with_state(a_off + (256 * es), d + (256 * es));
                    }
                }
            } else {
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t h = (8 * g) + i;
                    for (uint32_t j = 0; j < kDt; ++j) {
                        const uint32_t t = (j + rot) & (kDt - 1U);
                        const uint64_t a = q.get_noc_addr((((h * (rows / 32)) + (r / 32)) * kDt) + t, row_off);
                        const uint32_t d = dst + (t * q_tile) + (i * face_row);
                        noc_async_read(a, d, face_row);
                        noc_async_read(a + (256 * es), d + (256 * es), face_row);
                    }
                }
            }
            noc_async_read_barrier();
            return;
        }
    }
    const uint32_t lo = row_off & 63U;
    const uint32_t blk = row_off - lo;
    constexpr uint32_t win = (256 * es) + 64;
    constexpr uint32_t slot = (win + 63) & ~63U;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t h = (8 * g) + i;
        for (uint32_t t = 0; t < kDt; ++t) {
            noc_async_read(
                q.get_noc_addr((((h * (rows / 32)) + (r / 32)) * kDt) + t, blk),
                bounce + (((i * kDt) + t) * slot),
                win);
        }
    }
    noc_async_read_barrier();
    noc_async_read_one_packet_set_state(get_noc_addr(0), face_row);
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t t = 0; t < kDt; ++t) {
            const uint32_t from = bounce + (((i * kDt) + t) * slot) + lo;
            for (uint32_t hh = 0; hh < 2; ++hh) {
                noc_async_read_one_packet_with_state(
                    from + (hh * 256 * es), dst + (t * q_tile) + (hh * 256 * es) + (i * face_row));
            }
        }
    }
    noc_async_read_barrier();
}

void write_mask(uint32_t tile, uint32_t cnt) {
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t col = 0; col < 32; ++col) {
            l1(tile)[((col / 16) * 256) + (i * 16) + (col & 15U)] = col < cnt ? 0U : 0xFF80'0000U;
        }
    }
}

struct Core {
    uint32_t x, y;
};

Core core_xy(uint32_t i) {
    const uint32_t xy = get_common_arg_val<uint32_t>(7U + i);
    return {xy & 0xFFFFU, xy >> 16};
}

uint32_t power(uint32_t f, uint32_t e) {
    uint32_t x = 1;
    for (uint32_t i = 0; i < e; ++i) {
        x *= f;
    }
    return x;
}

uint32_t chain_end(uint32_t i) {
    uint32_t e = unit_level;
    for (; i != 0 && i % fan_in == 0; i /= fan_in) {
        ++e;
    }
    return e;
}

uint32_t publication(uint32_t slot) {
    const uint32_t x = slot % num_cores, r = slot / slots_per_row, base = r * slots_per_row;
    const auto upto = [&](uint32_t n) { return n > x ? ((n - x - 1) / num_cores) + 1 : 0; };
    uint32_t k = upto(base);
    uint32_t at = 0;
    for (uint32_t rr = 0; rr < r; ++rr) {
        k -= (at == x ? 1 : 0) + ((at + 1) % num_cores == x ? 1 : 0);
        at = (at + slots_per_row) % num_cores;
    }
    const uint32_t e = chain_end((slot - base) / 2);
    for (uint32_t s = base + ((x + num_cores - (base % num_cores)) % num_cores); s < base + slots_per_row;
         s += num_cores) {
        if (s - base >= 2 && s != slot) {
            const uint32_t es2 = chain_end((s - base) / 2);
            k += (es2 < e || (es2 == e && s < slot)) ? 1 : 0;
        }
    }
    return k + 1;
}

inline uint32_t pool_record(uint32_t pool, uint32_t q) { return pool + pool_header + (q * record_bytes); }

struct Reader {
    uint32_t core, pool, bounce;
    uint32_t writes_issued = 0;
    uint32_t arrived_need[arrived_slots] = {};

    void ctrl(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        cb_reserve_back(cb_ctrl, 1);
        volatile tt_l1_ptr uint32_t* x = l1(get_write_ptr(cb_ctrl));
        x[0] = a;
        x[1] = b;
        x[2] = c;
        x[3] = d;
        cb_push_back(cb_ctrl, 1);
    }

    void task(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e = 0, uint32_t f = 0) {
        cb_reserve_back(cb_task, 1);
        volatile tt_l1_ptr uint32_t* x = l1(get_write_ptr(cb_task));
        x[0] = a;
        x[1] = b;
        x[2] = c;
        x[3] = d;
        x[4] = e;
        x[5] = f;
        cb_push_back(cb_task, 1);
    }

    void local_node(uint32_t first, uint32_t second, bool finish) {
        ctrl(kNode, second != 0 ? 2 : 1, finish ? 1 : 0, 1);
        task(kInput, first, 1, 0);
        if (second != 0) {
            task(kInput, second, 0, 0);
        }
    }

    // Run one piece of (r, g): n_piece_groups full 4-token groups starting at grp_ids, plus optional tc_piece tail
    // tokens from tail_blk (cnt = 4*n_piece_groups + tc_piece).
    void run_piece(
        const Banks& kb,
        uint32_t r,
        uint32_t g,
        const volatile tt_l1_ptr uint32_t* grp_ids,
        uint32_t n_piece_groups,
        uint32_t tail_blk,
        uint32_t tc_piece,
        uint32_t dst,
        uint32_t fresh_q1,
        bool first_of_unit,
        bool last_of_unit,
        uint32_t unit_i,
        uint32_t base_slot,
        uint32_t units_in_row) {
        const uint32_t cnt = (n_piece_groups * 4u) + tc_piece;
        const uint32_t chunks = (cnt + 31u) / 32u;
        const bool masked = (cnt & 31u) != 0u;

        // Dispatch V job first so role 1 starts gather-q + gather-v on NOC_1 in parallel with role 0's gather-k.
        cb_reserve_back(cb_vjob, 1);
        volatile tt_l1_ptr uint32_t* v = l1(get_write_ptr(cb_vjob));
        v[0] = r;
        v[1] = g;
        v[2] = cnt;
        v[3] = first_of_unit ? 1u : 0u;
        v[4] = n_piece_groups;
        v[5] = tail_blk;
        v[6] = tc_piece;
        v[7] = unit_i;
        v[8] = base_slot;
        v[9] = units_in_row;
        for (uint32_t i = 0; i < n_piece_groups; ++i) {
            v[16 + i] = grp_ids[i];
        }
        cb_push_back(cb_vjob, 1);

        task(kPiece, 0, 0, 0, dst, fresh_q1);
        ++writes_issued;
        ctrl(kPiece, chunks, masked ? 1u : 0u, last_of_unit ? 1u : 0u);
        if (masked) {
            cb_reserve_back(cb_mask, 1);
            write_mask(get_write_ptr(cb_mask), cnt & 31u);
            cb_push_back(cb_mask, 1);
        }
        {
            DeviceZoneScopedN("gather-k");
            gather_piece_pipelined(kb, g, grp_ids, n_piece_groups, tail_blk, tc_piece, chunks, cb_k, bounce, core);
        }
    }

    void input(uint32_t rec, bool first = false) {
        const uint32_t cb = first ? cb_first : cb_min;
        cb_reserve_back(cb, 4);
        noc_semaphore_wait_min(l1(get_semaphore(sem_written)), writes_issued);
        local_copy(get_write_ptr(cb), rec, record_bytes);
        noc_async_read_barrier();
        cb_push_back(cb, 4);
    }

    void remote_inputs(
        const uint32_t* from,
        const uint32_t* rec,
        const uint32_t* qs,
        const uint32_t* pub,
        const uint32_t* aslot,
        uint32_t n) {
        for (uint32_t t = 0; t < n; ++t) {
            const Core pc = core_xy(from[t]);
            {
                DeviceZoneScopedN("poll");
                if constexpr (use_push_notify) {
                    const uint32_t sl = aslot[t];
                    noc_semaphore_wait_min(l1(get_semaphore(sem_arrived_base + sl)), ++arrived_need[sl]);
                } else {
                    const uint64_t at = get_noc_addr(pc.x, pc.y, get_semaphore(sem_published));
                    while (true) {
                        noc_async_read(at, bounce, 4);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        if (*l1(bounce) >= pub[t]) {
                            break;
                        }
                    }
                }
            }
            DeviceZoneScopedN("pull");
            cb_reserve_back(cb_min, 4);
            noc_async_read(get_noc_addr(pc.x, pc.y, rec[t]), get_write_ptr(cb_min), record_bytes);
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(pc.x, pc.y, pool + (16 * qs[t])), 1);
            cb_push_back(cb_min, 4);
        }
    }
};

}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t picks_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t tails_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t core =
        (static_cast<uint32_t>(get_absolute_logical_x()) * grid_y) + static_cast<uint32_t>(get_absolute_logical_y());

    const auto q = TensorAccessor(q_args, q_addr, q_tile);
    const auto picks = TensorAccessor(picks_args, picks_addr, picks_page);
    const auto tails = TensorAccessor(tails_args, tails_addr, tails_page);
    const auto out = TensorAccessor(out_args, out_addr, q_tile);
    const auto live_acc = TensorAccessor(live_args, live_addr, live_page);

    const uint32_t scr = (get_write_ptr(cb_scratch) + 63) & ~63U;
    const uint32_t pool = (get_write_ptr(cb_pool) + 63) & ~63U;
    const uint32_t stack = (get_write_ptr(cb_stack) + 63) & ~63U;
    const auto stack_record = [&](uint32_t l) { return stack + (l * record_bytes); };

    if constexpr (role == 0) {
        uint32_t active_rows = rows;
        bool prefetched_row0 = false;
        if constexpr (has_live_rows) {
            noc_async_read(live_acc.get_noc_addr(0), scr + r0_live_off, 4);
            if (core < slots_per_row) {
                noc_async_read(picks.get_noc_addr(0), scr + r0_picks_off, picks_width * 4u);
                noc_async_read(tails.get_noc_addr(0), scr + r0_tails_off, 8u);
                prefetched_row0 = true;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t lr = *l1(scr + r0_live_off);
            active_rows = lr < rows ? lr : rows;
        }
        const Banks kb = banks_of(TensorAccessor(k_args, k_addr, kv_tile));
        Reader rd{.core = core, .pool = pool, .bounce = scr + r0_bounce_off};

        uint32_t k_next = 0;
        for (uint32_t r = 0; r < active_rows; ++r) {
            const uint32_t base = r * slots_per_row;
            const uint32_t k0 = k_next;
            uint32_t count = 0;
            while (core + ((k0 + count) * num_cores) < base + slots_per_row) {
                ++count;
            }
            k_next = k0 + count;
            if (count == 0) {
                continue;
            }

            // Read picks[r] (2 KB for K=512) and list_tails[r] (8 B) once per active row r.
            if (!(r == 0 && prefetched_row0)) {
                DeviceZoneScopedN("read-picks");
                noc_async_read(picks.get_noc_addr(r), scr + r0_picks_off, picks_width * 4u);
                noc_async_read(tails.get_noc_addr(r), scr + r0_tails_off, 8u);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            const volatile tt_l1_ptr uint32_t* p_row = l1(scr + r0_picks_off);
            const volatile tt_l1_ptr uint32_t* t_row = l1(scr + r0_tails_off);
            uint32_t n_groups = 0;
            while (n_groups < picks_width && p_row[n_groups] != kSkip) {
                ++n_groups;
            }
            const uint32_t tail_blk = t_row[0];
            const uint32_t tail_cnt = t_row[1] > 3u ? 3u : t_row[1];
            const uint32_t n_entries = (4u * n_groups) + tail_cnt;
            const uint32_t m_pieces = (n_entries + piece - 1u) / piece;
            const uint32_t units = (m_pieces + unit_pieces - 1u) / unit_pieces;

            bool valid[kMaxSlotsPerRow > 0 ? kMaxSlotsPerRow : 1];
            bool direct_first = false;
            for (uint32_t w = 0; w < count; ++w) {
                const uint32_t s = core + ((k0 + w) * num_cores);
                const uint32_t i = (s - base) / 2u, g = (s - base) & 1u;
                const uint32_t j0 = i * unit_pieces;
                valid[w] = j0 < m_pieces;
                if (!valid[w]) {
                    continue;
                }
                DeviceZoneScopedN("unit");
                const uint32_t qslot = (s / num_cores) % pool_depth;
                const uint32_t pool_rec = pool_record(pool, qslot);
                const uint32_t j1 = (j0 + unit_pieces < m_pieces ? j0 + unit_pieces : m_pieces) - 1u;
                // When this core has 1 slot for row r, unit_level == 0, and will fold remote children at level >= 1,
                // pack cb_part directly into cb_first (eliminates the 16 KB pool -> cb_first local copy).
                const bool will_remote_combine = (count == 1) && (unit_level == 0) && (units > 1) &&
                                                 ((i == 0) || (chain_end(i) > 0 && (i + 1u) < units));
                uint32_t first_dst = pool_rec;
                if (will_remote_combine) {
                    cb_reserve_back(cb_first, 4);
                    first_dst = get_write_ptr(cb_first);
                    direct_first = true;
                }
                for (uint32_t j = j0; j <= j1; ++j) {
                    const uint32_t g0 = j * piece_groups;
                    const uint32_t g1 = g0 + piece_groups;
                    const uint32_t n_pg =
                        (n_groups > g0) ? ((n_groups - g0 < piece_groups) ? (n_groups - g0) : piece_groups) : 0u;
                    const uint32_t tc_p = (tail_cnt > 0u && n_groups >= g0 && n_groups < g1) ? tail_cnt : 0u;
                    const bool last = (j == j1);
                    const uint32_t dst0 = unit_level == 0 ? first_dst : stack_record(0);
                    rd.run_piece(
                        kb,
                        r,
                        g,
                        p_row + g0,
                        n_pg,
                        tail_blk,
                        tc_p,
                        dst0,
                        (unit_level == 0 && !direct_first) ? qslot + 1u : 0u,
                        j == j0,
                        last,
                        i,
                        base,
                        units);
                    uint32_t x = dst0;
                    uint32_t idx = j;
                    for (uint32_t l = 1; l <= unit_level; ++l, idx /= fan_in) {
                        const uint32_t dl = l == unit_level ? pool_rec : stack_record(l);
                        if (idx % fan_in == 0) {
                            rd.task(kCopy, x, dl, l == unit_level ? qslot + 1u : 0u);
                            ++rd.writes_issued;
                        } else {
                            rd.local_node(dl, x, false);
                            rd.task(kStore, dl, 0, 0);
                            ++rd.writes_issued;
                        }
                        if (idx % fan_in != fan_in - 1 && !last) {
                            break;
                        }
                        x = dl;
                    }
                }
            }

            // Combine levels (uses exact `units` computed from picks + list_tails).
            const auto exists = [&](uint32_t x) { return (x / unit_pieces) < units; };
            const auto emit_publish = [&](uint32_t qslot, uint32_t real, uint32_t i, uint32_t g, uint32_t e) {
                if constexpr (use_push_notify) {
                    if (real != 0) {
                        const uint32_t step_i = power(fan_in, e - unit_level);
                        const uint32_t next_step = step_i * fan_in;
                        const uint32_t parent_i = (i / next_step) * next_step;
                        const uint32_t t_in_parent = (i / step_i) % fan_in;
                        const uint32_t parent_core = (base + (2 * parent_i) + g) % num_cores;
                        const uint32_t aslot = ((e - unit_level) * (fan_in - 1)) + (t_in_parent - 1);
                        rd.task(kPublish, qslot, 1, parent_core, aslot);
                    } else {
                        rd.task(kPublish, qslot, 0, 0, 0);
                    }
                } else {
                    rd.task(kPublish, qslot, real, 0, 0);
                }
            };
            const uint32_t max_l = top_level > unit_level ? top_level : unit_level;
            if (count == 1) {
                // Single slot on this core for row r: fuse all combine levels of this core's chain into one kNode
                // command so compute.cpp folds left-associatively in cb_acc with zero cb_node -> pool -> cb_first
                // copies between levels (bitwise identical).
                const uint32_t s = core + (k0 * num_cores);
                const uint32_t i = (s - base) / 2u, g = (s - base) & 1u;
                const uint32_t qslot = (s / num_cores) % pool_depth;
                const uint32_t own = pool_record(pool, qslot);
                const uint32_t e = i == 0 ? max_l : chain_end(i);
                if (!valid[0]) {
                    if (i == 0) {
                        rd.task(kZero, r, g, 0);
                    } else {
                        emit_publish(qslot, 0, i, g, e);
                    }
                } else {
                    uint32_t from[16], rec[16], qs[16], pub[16], aslot[16];
                    uint32_t n = 0;
                    const uint32_t end_l = e < max_l ? e : max_l;
                    for (uint32_t l = unit_level + 1; l <= end_l; ++l) {
                        const uint32_t span = power(fan_in, l);
                        const uint32_t child_span = span / fan_in;
                        if (i == 0 && !exists(child_span)) {
                            break;
                        }
                        const uint32_t index = (i * unit_pieces) / span;
                        for (uint32_t t = 1; t < fan_in; ++t) {
                            const uint32_t c = (index * fan_in) + t;
                            if (!exists(c * child_span)) {
                                break;
                            }
                            const uint32_t sc = base + (2 * c * (child_span / unit_pieces)) + g;
                            from[n] = sc % num_cores;
                            qs[n] = (sc / num_cores) % pool_depth;
                            rec[n] = pool_record(pool, qs[n]);
                            pub[n] = use_push_notify ? 0u : publication(sc);
                            aslot[n] = ((l - unit_level - 1) * (fan_in - 1)) + (t - 1);
                            ++n;
                        }
                    }
                    if (i == 0) {
                        if (n == 0) {
                            rd.local_node(own, 0, true);
                            rd.task(kOut, r, g, 0);
                        } else {
                            DeviceZoneScopedN("node");
                            rd.ctrl(kNode, n + 1, 1, 0);
                            if (direct_first) {
                                noc_semaphore_wait_min(l1(get_semaphore(sem_written)), rd.writes_issued);
                                cb_push_back(cb_first, 4);
                            } else {
                                rd.input(own, true);
                            }
                            rd.remote_inputs(from, rec, qs, pub, aslot, n);
                            rd.task(kOut, r, g, 0);
                        }
                    } else {
                        if (n > 0) {
                            DeviceZoneScopedN("node");
                            rd.ctrl(kNode, n + 1, 0, 0);
                            if (direct_first) {
                                noc_semaphore_wait_min(l1(get_semaphore(sem_written)), rd.writes_issued);
                                cb_push_back(cb_first, 4);
                            } else {
                                rd.input(own, true);
                            }
                            rd.remote_inputs(from, rec, qs, pub, aslot, n);
                            rd.task(kStore, own, direct_first ? qslot + 1u : 0u, 0);
                            ++rd.writes_issued;
                        }
                        emit_publish(qslot, 1, i, g, e);
                    }
                }
            } else {
                for (uint32_t l = unit_level; l <= max_l; ++l) {
                    const uint32_t span = power(fan_in, l);
                    for (uint32_t w = 0; w < count; ++w) {
                        const uint32_t s = core + ((k0 + w) * num_cores);
                        const uint32_t i = (s - base) / 2u, g = (s - base) & 1u;
                        const uint32_t qslot = (s / num_cores) % pool_depth;
                        const uint32_t own = pool_record(pool, qslot);
                        if (i == 0) {
                            if (!valid[w]) {
                                if (l == unit_level) {
                                    rd.task(kZero, r, g, 0);
                                }
                                continue;
                            }
                            if (l > unit_level && !exists(power(fan_in, l - 1))) {
                                continue;
                            }
                        }
                        const uint32_t e = i == 0 ? 0 : chain_end(i);
                        if (i != 0 && (l > e || !valid[w])) {
                            if (l == e) {
                                emit_publish(qslot, 0, i, g, e);
                            }
                            continue;
                        }
                        const bool finish = i == 0 && !exists(span);
                        const uint32_t index = (i * unit_pieces) / span;
                        uint32_t from[16], rec[16], qs[16], pub[16], aslot[16];
                        uint32_t n = 0;
                        if (l > unit_level) {
                            const uint32_t child_span = span / fan_in;
                            for (uint32_t t = 1; t < fan_in; ++t) {
                                const uint32_t c = (index * fan_in) + t;
                                if (!exists(c * child_span)) {
                                    break;
                                }
                                const uint32_t sc = base + (2 * c * (child_span / unit_pieces)) + g;
                                from[n] = sc % num_cores;
                                qs[n] = (sc / num_cores) % pool_depth;
                                rec[n] = pool_record(pool, qs[n]);
                                pub[n] = publication(sc);
                                aslot[n] = 0u;
                                ++n;
                            }
                        }
                        if (n == 0 && finish) {
                            rd.local_node(own, 0, true);
                            rd.task(kOut, r, g, 0);
                        } else if (n > 0 || finish) {
                            DeviceZoneScopedN("node");
                            rd.ctrl(kNode, n + 1, finish ? 1 : 0, 0);
                            rd.input(own, true);
                            rd.remote_inputs(from, rec, qs, pub, aslot, n);
                            if (finish) {
                                rd.task(kOut, r, g, 0);
                            } else {
                                rd.task(kStore, own, 0, 0);
                                ++rd.writes_issued;
                            }
                        }
                        if (i != 0 && l == e) {
                            emit_publish(qslot, 1, i, g, e);
                        }
                    }
                }
            }
        }
        rd.task(kEnd, 0, 0, 0);
        rd.ctrl(kEnd, 0, 0, 0);
        noc_async_atomic_barrier();
    } else {
        // Role 1 (NCRISC / NOC_1): gathers Q and V, manages local records and writes out.
        for (uint32_t i = 0; i < pool_header / 4; ++i) {
            l1(pool)[i] = 0;
        }
        cb_reserve_back(cb_scaler, 1);
        volatile tt_l1_ptr uint32_t* sc_ptr = l1(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; i += 4) {
            sc_ptr[i] = 0x3F80'3F80U;
            sc_ptr[i + 1] = 0x3F80'3F80U;
            sc_ptr[i + 2] = 0x3F80'3F80U;
            sc_ptr[i + 3] = 0x3F80'3F80U;
        }
        cb_push_back(cb_scaler, 1);
        const Banks vb = banks_of(TensorAccessor(v_args, v_addr, kv_tile));
        const uint32_t bounce = scr + r1_bounce_off;
        const uint32_t stage = scr + r1_stage_off;
        const uint32_t zero = scr + r1_zero_off;
        for (uint32_t i = 0; i < 16; ++i) {
            l1(zero)[i] = 0;
        }
        volatile tt_l1_ptr uint32_t* published = l1(get_semaphore(sem_published));
        volatile tt_l1_ptr uint32_t* written = l1(get_semaphore(sem_written));
        uint32_t n_published = 0, n_written = 0;
        uint32_t need[pool_depth];
        for (uint32_t i = 0; i < pool_depth; ++i) {
            need[i] = 0;
        }
        const auto fresh = [&](uint32_t q1) {
            if (q1 != 0) {
                noc_semaphore_wait_min(l1(pool + (16 * (q1 - 1))), need[q1 - 1]);
            }
        };
        const auto wrote = [&] {
            noc_async_read_barrier();
            noc_semaphore_set(written, ++n_written);
        };
        const auto write_out = [&](uint32_t r, uint32_t g, uint32_t src) {
            const uint32_t rho = r & 31U;
            const uint32_t row_off = ((2 * (rho / 16)) * 256 * es) + ((rho & 15U) * face_row);
            const uint32_t lo = row_off & 63U;
            constexpr uint32_t stage1 = (2 * q_tile) + 32;
            if (src != 0) {
                local_copy(stage, src, 2 * q_tile);
                if constexpr (!q_fp32) {
                    local_copy(stage + stage1, src, 2 * q_tile);
                }
                noc_async_read_barrier();
            }
            const auto from_of = [&](uint32_t i, uint32_t t, uint32_t hh) {
                if (src == 0) {
                    return zero + lo;
                }
                const uint32_t tt = t & 3U;
                const uint32_t rel =
                    ((t / 4) * q_tile) + (((2 * (tt / 2)) + hh) * 256 * es) + (((8 * (tt & 1U)) + i) * face_row);
                if constexpr (!q_fp32) {
                    if ((rel & 63U) != lo) {
                        return stage + stage1 + rel;
                    }
                }
                return stage + rel;
            };
            if constexpr (out_args.is_dram) {
                for (uint32_t t = 0; t < kDt; ++t) {
                    const uint64_t a0 = out.get_noc_addr(t, 0);
                    const uint32_t stride =
                        static_cast<uint32_t>(out.get_noc_addr(t + kDt, 0)) - static_cast<uint32_t>(a0);
                    const uint32_t base = static_cast<uint32_t>(a0) + ((((r / 32) * 16) + (8 * g)) * stride) + row_off;
                    noc_async_write_one_packet_set_state(a0, face_row);
                    for (uint32_t i = 0; i < 8; ++i) {
                        for (uint32_t hh = 0; hh < 2; ++hh) {
                            noc_async_write_one_packet_with_state(
                                from_of(i, t, hh), base + (i * stride) + (hh * 256 * es));
                        }
                    }
                }
                noc_async_writes_flushed();
                return;
            }
            for (uint32_t i = 0; i < 8; ++i) {
                for (uint32_t t = 0; t < kDt; ++t) {
                    const uint64_t a = out.get_noc_addr(((r / 32) * 128) + (8 * ((8 * g) + i)) + t, row_off);
                    for (uint32_t hh = 0; hh < 2; ++hh) {
                        noc_async_write(from_of(i, t, hh), a + (hh * 256 * es), face_row);
                    }
                }
            }
            noc_async_writes_flushed();
        };

        uint32_t q_ready_need = 0;
        const auto ready = [&](volatile tt_l1_ptr uint32_t* task) {
            switch (task[0]) {
                case kEnd: return !cb_pages_available_at_front(cb_vjob, 1);
                case kPiece: return cb_pages_available_at_front(cb_part, 10);
                case kStore: return cb_pages_available_at_front(cb_node, 4);
                case kInput: return cb_pages_reservable_at_back(task[2] != 0 ? cb_lfirst : cb_lmin, 4);
                case kOut: return cb_pages_available_at_front(cb_out, 2);
                default: return true;
            }
        };

        while (true) {
            if (!cb_pages_available_at_front(cb_task, 1) || !ready(l1(get_read_ptr(cb_task)))) {
                if (cb_pages_available_at_front(cb_vjob, 1)) {
                    volatile tt_l1_ptr uint32_t* job = l1(get_read_ptr(cb_vjob));
                    const uint32_t r = job[0], g = job[1], cnt = job[2];
                    if (job[3] != 0) {
                        if (!cb_pages_reservable_at_back(cb_q, kDt)) {
                            continue;
                        }
                        DeviceZoneScopedN("gather-q");
                        cb_reserve_back(cb_q, kDt);
                        const uint32_t q_dst = get_write_ptr(cb_q);
                        if constexpr (use_push_notify) {
                            if (r == 0u) {
                                const uint32_t unit_i = job[7];
                                const uint32_t base_slot = job[8];
                                const uint32_t units_in_row = job[9];
                                if (unit_i == 0u) {
                                    gather_q(q, r, g, q_dst, bounce, core);
                                    for (uint32_t pi = 1u; pi < units_in_row; ++pi) {
                                        const Core pc = core_xy((base_slot + (2u * pi) + g) % num_cores);
                                        noc_semaphore_inc(get_noc_addr(pc.x, pc.y, get_semaphore(sem_published)), 1);
                                    }
                                } else {
                                    noc_semaphore_wait_min(published, ++q_ready_need);
                                    const Core rc = core_xy((base_slot + g) % num_cores);
                                    const uint64_t r_base = get_noc_addr(rc.x, rc.y, 0);
                                    noc_async_read_one_packet_set_state(r_base, 8u * face_row);
                                    for (uint32_t t = 0; t < kDt; ++t) {
                                        const uint32_t off = q_dst + (t * q_tile);
                                        noc_async_read_one_packet_with_state(off, off);
                                        noc_async_read_one_packet_with_state(off + (256u * es), off + (256u * es));
                                    }
                                    noc_async_read_barrier();
                                }
                            } else {
                                gather_q(q, r, g, q_dst, bounce, core);
                            }
                        } else {
                            gather_q(q, r, g, q_dst, bounce, core);
                        }
                        cb_push_back(cb_q, kDt);
                        job[3] = 0;
                        continue;
                    }
                    if (cb_pages_reservable_at_back(cb_v, kDt)) {
                        const uint32_t n_pg = job[4];
                        const uint32_t tail_blk = job[5];
                        const uint32_t tc_p = job[6];
                        const uint32_t chunks = (cnt + 31u) / 32u;
                        {
                            DeviceZoneScopedN("gather-v");
                            gather_piece_pipelined(
                                vb, g, job + 16, n_pg, tail_blk, tc_p, chunks, cb_v, bounce, core + 4u);
                        }
                        cb_pop_front(cb_vjob, 1);
                    }
                }
                continue;
            }
            volatile tt_l1_ptr uint32_t* task = l1(get_read_ptr(cb_task));
            const uint32_t type = task[0];
            if (type == kEnd) {
                cb_pop_front(cb_task, 1);
                break;
            }
            if (type == kPiece) {
                const uint32_t dst = task[4], q1 = task[5];
                fresh(q1);
                const uint32_t src = get_read_ptr(cb_part);
                noc_async_read_one_packet_set_state(get_noc_addr(0), 512);
                for (uint32_t x = 0; x < 2; ++x) {
                    for (uint32_t rep = 0; rep < 4; ++rep) {
                        noc_async_read_one_packet_with_state(
                            src + (x * f32_tile), dst + (x * f32_tile) + ((rep / 2) * 2048) + ((rep & 1U) * 512));
                    }
                }
                for (uint32_t t = 0; t < kDt; ++t) {
                    const uint32_t o = dst + ((2 + (t / 4)) * f32_tile);
                    const uint32_t tt = t & 3U;
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc_async_read_one_packet_with_state(
                            src + ((2 + t) * f32_tile) + (h * 1024),
                            o + (((2 * (tt / 2)) + h) * 1024) + ((tt & 1U) * 512));
                    }
                }
                wrote();
                cb_pop_front(cb_part, 10);
            } else if (type == kCopy) {
                fresh(task[3]);
                local_copy(task[2], task[1], record_bytes);
                wrote();
            } else if (type == kStore) {
                fresh(task[2]);
                local_copy(task[1], get_read_ptr(cb_node), record_bytes);
                wrote();
                cb_pop_front(cb_node, 4);
            } else if (type == kInput) {
                const uint32_t cb = task[2] != 0 ? cb_lfirst : cb_lmin;
                cb_reserve_back(cb, 4);
                local_copy(get_write_ptr(cb), task[1], record_bytes);
                noc_async_read_barrier();
                cb_push_back(cb, 4);
            } else if (type == kPublish) {
                if (task[2] != 0) {
                    ++need[task[1]];
                }
                if constexpr (use_push_notify) {
                    if (task[2] != 0) {
                        const Core pc = core_xy(task[3]);
                        noc_semaphore_inc(get_noc_addr(pc.x, pc.y, get_semaphore(sem_arrived_base + task[4])), 1);
                    }
                } else {
                    noc_semaphore_set(published, ++n_published);
                }
            } else if (type == kOut) {
                DeviceZoneScopedN("write-out");
                write_out(task[1], task[2], get_read_ptr(cb_out));
                cb_pop_front(cb_out, 2);
            } else {
                write_out(task[1], task[2], 0);
            }
            cb_pop_front(cb_task, 1);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
