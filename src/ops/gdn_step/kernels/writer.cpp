// SPDX-License-Identifier: Apache-2.0

// gdn_step's writer (BRISC). Started from TTNN's writer_fused_recurrent_gated_delta_rule.cpp
// (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/, tt-metal 670c211f1e): o
// per token, the state once; per-set addressing, face-row writes and the zero rows are new.
//
// The units come from the reader (cb_units_w). First +0 into the rows in no part, at out's tile columns
// c ≡ core (mod cores). Then per unit, per row, per V tile column j (as compute makes them): at row commit the 4
// state tiles of (set, head, column j) to state; o's row 0 into out's row (first_row + r), tile column
// 4 · head + strip · nv + j, as two face rows (fp32: 64 B each; bf16: rounded to nearest even, 32 B each). NoC writes
// need 16 B (DRAM and L1), so face rows go straight into the TILE tensor.
//
// It also reads the state tiles of (set, head) at the strip's tile columns into cb_s0 (k block b of tile column j at
// 4j + b), two units ahead of compute, on its own NoC while the reader reads the conv inputs; and it makes the q and k
// conv weight tiles (cb_wqk) of every unit that starts a key head (record word 6), while
// the reader reads: the conv_w slices of the key head, in compute's row layout (reader.cpp, compute.cpp). Runtime
// args: out, state and conv_w addresses, this core's index.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t hv = get_compile_time_arg_val(0);
constexpr uint32_t num_cores = get_compile_time_arg_val(1);
constexpr bool out_bf16 = get_compile_time_arg_val(2) != 0;
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_state_out = get_compile_time_arg_val(4);
constexpr uint32_t cb_units = get_compile_time_arg_val(5);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(6);
constexpr uint32_t hk = get_compile_time_arg_val(7);
constexpr bool conv_bf16 = get_compile_time_arg_val(8) != 0;
constexpr uint32_t cb_wqk = get_compile_time_arg_val(9);
constexpr uint32_t conv_w_page = get_compile_time_arg_val(10);  // aligned page bytes
constexpr uint32_t cb_s0 = get_compile_time_arg_val(11);
constexpr uint32_t sem_fed = get_compile_time_arg_val(12);
constexpr auto out_args = TensorAccessorArgs<13>();
constexpr auto state_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr auto conv_w_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
#ifdef DEDUP_QK
constexpr uint32_t w_dedup_base = conv_w_args.next_compile_time_args_offset();
constexpr uint32_t cb_qk_rx = get_compile_time_arg_val(w_dedup_base);
constexpr uint32_t cb_qk_tx = get_compile_time_arg_val(w_dedup_base + 1);
constexpr uint32_t sem_qk_rx = get_compile_time_arg_val(w_dedup_base + 2);
constexpr uint32_t grid_y = get_compile_time_arg_val(w_dedup_base + 3);
constexpr uint32_t noc_x_pack[4] = {
    get_compile_time_arg_val(w_dedup_base + 4),
    get_compile_time_arg_val(w_dedup_base + 5),
    get_compile_time_arg_val(w_dedup_base + 6),
    get_compile_time_arg_val(w_dedup_base + 7)};
constexpr uint32_t noc_y_pack[4] = {
    get_compile_time_arg_val(w_dedup_base + 8),
    get_compile_time_arg_val(w_dedup_base + 9),
    get_compile_time_arg_val(w_dedup_base + 10),
    get_compile_time_arg_val(w_dedup_base + 11)};
inline uint64_t peer_noc_addr(uint32_t pc, uint32_t addr) {
    const uint32_t gx = pc / grid_y, gy = pc % grid_y;
    const uint32_t px = (noc_x_pack[gx >> 2] >> ((gx & 3) * 8)) & 0xFFU;
    const uint32_t py = (noc_y_pack[gy >> 2] >> ((gy & 3) * 8)) & 0xFFU;
    return get_noc_addr(px, py, addr);
}
#endif
#ifdef FOLD_NORM
constexpr uint32_t w_norm_base = w_dedup_base + 12;
constexpr uint32_t cb_rscratch = get_compile_time_arg_val(w_norm_base);
constexpr uint32_t cb_part_tx = get_compile_time_arg_val(w_norm_base + 1);
constexpr uint32_t sem_o_rx = get_compile_time_arg_val(w_norm_base + 2);
constexpr uint32_t sem_o_rx2 = get_compile_time_arg_val(w_norm_base + 3);
constexpr uint32_t o_inbox_off = get_compile_time_arg_val(w_norm_base + 4);
#endif

constexpr uint32_t f32_tile = 4096;
constexpr uint32_t esz = out_bf16 ? 2 : 4;
constexpr uint32_t out_tile = 1024 * esz;
constexpr uint32_t face_row = 16 * esz;

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// Byte offset of row r's face row (columns 0-15, or 16-31 when right) in an out tile.
inline uint32_t row_offset(uint32_t r, bool right) {
    return (((((r >> 4) * 2) + (right ? 1 : 0)) * 256) * esz) + ((r & 15) * face_row);
}

using word = uint32_t;
using l1_words = tt_l1_ptr word*;

#ifdef WATCHER_ENABLED
#define GDN_INLINE __attribute__((noinline))
#else
#define GDN_INLINE inline
#endif

// 8 elements from byte address src (bf16: 4-B aligned) as fp32 words. A copy of reader.cpp's (embedded kernels cannot
// include a sibling's).
template <bool bf16>
GDN_INLINE void load8(word (&v)[8], uint32_t src) {
    const tt_l1_ptr word* s = reinterpret_cast<const tt_l1_ptr word*>(src);
    if constexpr (bf16) {
#ifndef WATCHER_ENABLED
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < 4; ++k) {
            const word w = s[k];
            v[2 * k] = w << 16;
            v[(2 * k) + 1] = w & 0xFFFF0000U;
        }
    } else {
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
        for (uint32_t k = 0; k < 8; ++k) {
            v[k] = s[k];
        }
    }
}

// nv tile columns of 32 channels of 4 rows (byte addresses r[j] of channel 0, tap j) into compute's row layout: tap
// j of column t in row 4t + j of faces 0 (channels 0-15) and 1 (16-31). A copy of reader.cpp's.
template <bool bf16>
__attribute__((noinline)) void row_tile(l1_words dst, const uint32_t (&r)[4], uint32_t nv) {
    constexpr uint32_t esz = bf16 ? 2 : 4;
    for (uint32_t t = 0; t < nv; ++t) {
        for (uint32_t j = 0; j < 4; ++j) {
            l1_words d = dst + (16 * ((4 * t) + j));
            const uint32_t base = r[j] + (32 * t * esz);
            word v0[8], v1[8];
            load8<bf16>(v0, base);
            load8<bf16>(v1, base + (8 * esz));
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
            for (uint32_t k = 0; k < 8; ++k) {
                d[k] = v0[k];
                d[8 + k] = v1[k];
            }
            load8<bf16>(v0, base + (16 * esz));
            load8<bf16>(v1, base + (24 * esz));
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
            for (uint32_t k = 0; k < 8; ++k) {
                d[256 + k] = v0[k];
                d[264 + k] = v1[k];
            }
        }
    }
}

// Issue unit n's state reads into cb_s0 (caller calls noc_async_read_barrier + cb_push_back).
template <typename Accessor>
inline void start_read_state(const Accessor& state, volatile tt_l1_ptr uint32_t* rec, uint32_t n, uint32_t nv) {
    volatile tt_l1_ptr uint32_t* u = rec + 4 + (8 * n);
    const uint32_t block = ((u[0] * hv) + u[4]) * 4, col = u[5] * nv;
    cb_reserve_back(cb_s0, 4 * nv);
    const uint32_t dst = get_write_ptr(cb_s0);
    for (uint32_t j = 0; j < nv; ++j) {
        for (uint32_t b = 0; b < 4; ++b) {
            noc_async_read(state.get_noc_addr(((block + b) * 4) + col + j), dst + (((4 * j) + b) * f32_tile), f32_tile);
        }
    }
}

// Key head `key`'s q and k conv weights into cb_wqk (staging: 4 rows of q at byte 0 and k at byte 512, 1 KiB apart).
// When prefetch_state_u0 is true, launches unit 0's DRAM state reads right after conv_w's barrier so state traffic
// overlaps with the RV32 row_tile widening loop.
template <typename Accessor, typename StateAccessor>
GDN_INLINE void qk_weights(
    const Accessor& conv_w,
    uint32_t key,
    uint32_t staging,
    const StateAccessor* state_opt = nullptr,
    volatile tt_l1_ptr uint32_t* rec_opt = nullptr,
    uint32_t nv_opt = 0) {
    constexpr uint32_t esz = conv_bf16 ? 2 : 4;
    for (uint32_t j = 0; j < 4; ++j) {
        noc_async_read(conv_w.get_noc_addr(j, 128 * key * esz), staging + (1024 * j), 128 * esz);
        noc_async_read(conv_w.get_noc_addr(j, ((hk * 128) + (128 * key)) * esz), staging + (1024 * j) + 512, 128 * esz);
    }
    noc_async_read_barrier();
    if (state_opt != nullptr) {
        start_read_state(*state_opt, rec_opt, 0, nv_opt);
    }
    asm volatile("" ::: "memory");
    cb_reserve_back(cb_wqk, 2);
    const l1_words w = reinterpret_cast<l1_words>(get_write_ptr(cb_wqk));
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t o = staging + (512 * h);
        const uint32_t r[4] = {o, o + 1024, o + 2048, o + 3072};
        row_tile<conv_bf16>(w + (1024 * h), r, 4);
    }
    asm volatile("" ::: "memory");
    cb_push_back(cb_wqk, 2);
}

// Unit n's state tiles into cb_s0.
template <typename Accessor>
inline void read_state(const Accessor& state, volatile tt_l1_ptr uint32_t* rec, uint32_t n, uint32_t nv) {
    start_read_state(state, rec, n, nv);
    noc_async_read_barrier();
    cb_push_back(cb_s0, 4 * nv);
}

inline uint32_t to_bf16(uint32_t x) {
    if ((x & 0x7FFFFFFFU) > 0x7F800000U) {
        return (x >> 16) | 0x40U;  // NaN stays NaN
    }
    return (x + 0x7FFFU + ((x >> 16) & 1U)) >> 16;
}

// Pack 16 fp32 elements at `src` into 8 packed bf16 words (32 B) at `dst` (non-volatile, 2 bf16 per store).
GDN_INLINE void pack16_bf16(l1_words dst, const tt_l1_ptr word* src) {
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
    for (uint32_t c = 0; c < 8; ++c) {
        const word x0 = src[2 * c];
        const word x1 = src[(2 * c) + 1];
        dst[c] = to_bf16(x0) | (to_bf16(x1) << 16);
    }
}

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t state_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t conv_w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const auto out = TensorAccessor(out_args, out_addr, out_tile);
    const auto state = TensorAccessor(state_args, state_addr, f32_tile);
    const auto conv_w = TensorAccessor(conv_w_args, conv_w_addr, conv_w_page);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63U;  // 256 B of bf16, the q, k staging, zeros
    const uint32_t bf16_l1 = scratch;
    const uint32_t staging = scratch + 256;  // 4 KiB: the q, k conv_w slices
    const uint32_t zeros = staging + 4096;   // a tile of zeros
    const l1_words bf32 = reinterpret_cast<l1_words>(bf16_l1);
#ifdef DEDUP_QK
    const uint32_t qk_rx_base = get_read_ptr(cb_qk_rx);
    const uint32_t qk_rx_sem_addr = get_semaphore(sem_qk_rx);
#endif
#ifdef FOLD_NORM
    const uint32_t o_inbox_base = ((get_read_ptr(cb_rscratch) + 63) & ~63U) + o_inbox_off;
    const uint32_t o_rx_sem_addr = get_semaphore(sem_o_rx);
    const uint32_t o_rx2_sem_addr = get_semaphore(sem_o_rx2);
#endif

    cb_wait_front(cb_units, 1);
    volatile tt_l1_ptr uint32_t* rec = words(get_read_ptr(cb_units));
    const uint32_t count = rec[0];
    const uint32_t strips = rec[1];
    const uint32_t nv = 4 / strips;
    const uint32_t mask = rec[2];
    const uint32_t total = rec[3];
    constexpr uint32_t ratio = hv / hk;
    // The q, k weights one key head ahead: cb_wqk holds two sets, compute pops a set when the next key head starts.
    uint32_t built = 0;  // unit 0 always starts a key head
    bool state0_prefetched = false;
    const auto build_next = [&](uint32_t from, bool prefetch_u0 = false) {
        for (uint32_t m = from; m < count; ++m) {
            if ((rec[4 + (8 * m) + 6] & 1U) != 0) {
                if (prefetch_u0) {
                    qk_weights(conv_w, rec[4 + (8 * m) + 4] / ratio, staging, &state, rec, nv);
                    state0_prefetched = true;
                } else {
                    qk_weights(conv_w, rec[4 + (8 * m) + 4] / ratio, staging, static_cast<decltype(&state)>(nullptr));
                }
                built = m;
                return;
            }
        }
        built = count;
    };
    if (count > 0) {
#ifdef FOLD_NORM
        // For short single-unit decode (d1/v4, count <= 2), overlap unit 0's state reads with conv_w widening and
        // reader's conv reads; wait for sem_fed only when multi-unit traffic would contend with reader's conv inputs.
        build_next(0, count <= 2);
        if (built < count) {
            build_next(built + 1);
        }
        if (count > 2) {
            volatile tt_l1_ptr uint32_t* fed = words(get_semaphore(sem_fed));
            noc_semaphore_wait(fed, 1);
            noc_semaphore_set(fed, 0);
        }
#else
        build_next(0);
        if (built < count) {
            build_next(built + 1);
        }
        // the state reads once the reader's first conv inputs have landed: 2 MB from every core would delay them
        volatile tt_l1_ptr uint32_t* fed = words(get_semaphore(sem_fed));
        noc_semaphore_wait(fed, 1);
        noc_semaphore_set(fed, 0);
#endif
    }
#ifdef DEDUP_QK
    // Overlap unit 0 row 0's qk_tx send with unit 0's DRAM state reads so peer cores don't stall behind read_state.
    bool sent_u0_r0_qk = false;
    if (count > 0 && (rec[4 + 6] & 16U) != 0) {
        if (!state0_prefetched) {
            start_read_state(state, rec, 0, nv);
        }
        const uint32_t u0_rows = rec[4 + 2];
        const uint32_t p_owner = rec[4 + 6] >> 16;
        cb_wait_front(cb_qk_tx, 2);
        const uint32_t qk_src = get_read_ptr(cb_qk_tx);
        uint32_t prev_pc = core;
        for (uint32_t d = 1; d < ratio * strips; ++d) {
            const uint32_t pc = ((p_owner + (d * u0_rows)) * num_cores) / total;
            if (pc != prev_pc) {
                noc_async_write(qk_src, peer_noc_addr(pc, qk_rx_base), 2 * f32_tile);
                noc_semaphore_inc(peer_noc_addr(pc, qk_rx_sem_addr), 1);
                prev_pc = pc;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_qk_tx, 2);
        noc_async_read_barrier();
        cb_push_back(cb_s0, 4 * nv);
        sent_u0_r0_qk = true;
        if (count > 1) {
            read_state(state, rec, 1, nv);
        }
    } else
#endif
        for (uint32_t n = 0; n < count && n < 2; ++n) {
            if (n == 0 && state0_prefetched) {
                noc_async_read_barrier();
                cb_push_back(cb_s0, 4 * nv);
            } else {
                read_state(state, rec, n, nv);
            }
        }

    // +0 into the rows in no part: runs of zero face rows, in byte order (face f, row i at (256f + 16i) · esz)
    if (mask != ~0U) {
        l1_words z = reinterpret_cast<l1_words>(zeros);
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
        for (uint32_t i = 0; i < out_tile / 4; ++i) {
            z[i] = 0;
        }
        asm volatile("" ::: "memory");
        for (uint32_t c = core; c < hv * 4; c += num_cores) {
            uint32_t run = 0;  // face rows in the current run
            for (uint32_t k = 0; k <= 64; ++k) {
                const uint32_t r = (16 * (k >> 5)) + (k & 15);  // face k >> 4, row k & 15: tile row
                const bool zero = k < 64 && ((mask >> r) & 1U) == 0;
                if (zero) {
                    ++run;
                } else if (run > 0) {
                    noc_async_write(zeros, out.get_noc_addr(c, (k - run) * face_row), run * face_row);
                    run = 0;
                }
            }
        }
    }

    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + 4 + (8 * n);
        const uint32_t set = u[0], first_row = u[1], rows = u[2], commit = u[3], head = u[4], strip = u[5];
        const uint32_t flags = u[6];
        const uint32_t slot_plus1 = u[7];
#ifdef DEDUP_QK
        const bool qk_tx = (flags & 16U) != 0;
        const uint32_t p_owner = flags >> 16;
#endif
#ifdef FOLD_NORM
        const uint32_t norm_mode = (flags >> 5) & 3U;
        const uint32_t norm_peer = (flags >> 7) & 0xFFU;
#endif
        if (n > 0 && n == built) {
            build_next(n + 1);  // after compute's pop of the set before unit n's
        }
        for (uint32_t r = 0; r < rows; ++r) {
            DeviceZoneScopedN("wr-row");
#ifdef DEDUP_QK
            if (qk_tx && !(n == 0 && r == 0 && sent_u0_r0_qk)) {
                cb_wait_front(cb_qk_tx, 2);
                const uint32_t qk_src = get_read_ptr(cb_qk_tx);
                uint32_t prev_pc = core;
                for (uint32_t d = 1; d < ratio * strips; ++d) {
                    const uint32_t pc = ((p_owner + (d * rows)) * num_cores) / total;
                    if (pc != prev_pc) {
                        noc_async_write(qk_src, peer_noc_addr(pc, qk_rx_base + (r * 2 * f32_tile)), 2 * f32_tile);
                        noc_semaphore_inc(peer_noc_addr(pc, qk_rx_sem_addr), 1);
                        prev_pc = pc;
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_qk_tx, 2);
            }
#endif
            const uint32_t row = first_row + r;
            const bool write_state = slot_plus1 != 0 || r + 1 == commit;
            const uint32_t dst_set = slot_plus1 != 0 ? (slot_plus1 - 1 + r) : set;
            const uint32_t block = ((dst_set * hv) + head) * 4;
#if defined(FOLD_NORM) && FOLD_NORM == 3
            // For SplitCol (norm_mode == 3, nv == 2), cb_state_out holds 8 tiles (both columns), so send the 16-B
            // partial sum_sq to peer BEFORE writing state to DRAM, hiding peer exchange behind state writes.
            if (norm_mode == 3) {
                cb_wait_front(cb_part_tx, 1);
                const uint32_t dst_off = 16384 + (strip == 0 ? 0 : 512);
                const uint32_t dst_sem = strip == 0 ? o_rx_sem_addr : o_rx2_sem_addr;
                noc_async_write(
                    get_read_ptr(cb_part_tx), peer_noc_addr(norm_peer, o_inbox_base + dst_off + (r * 16)), 16);
                noc_semaphore_inc(peer_noc_addr(norm_peer, dst_sem), 1);
                noc_async_writes_flushed();
                cb_pop_front(cb_part_tx, 1);
            }
#endif
            for (uint32_t j = 0; j < nv; ++j) {
                const uint32_t col = (strip * nv) + j;
#ifdef FOLD_NORM
                // Send o to head owner BEFORE writing state to DRAM so head owner starts norm while state flushes.
                if (norm_mode == 1) {
                    cb_wait_front(cb_out, 1);
                    const uint32_t src = get_read_ptr(cb_out);
                    const uint32_t dst_off = ((r * 4) + col) * 128;
                    noc_async_write(src, peer_noc_addr(norm_peer, o_inbox_base + dst_off), 64);
                    noc_async_write(src + 1024, peer_noc_addr(norm_peer, o_inbox_base + dst_off + 64), 64);
                    if (r + 1 == rows && j + 1 == nv) {
                        noc_semaphore_inc(peer_noc_addr(norm_peer, o_rx_sem_addr), 1);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 1);
                }
#endif
                if (write_state) {
                    cb_wait_front(cb_state_out, 4);
                    const uint32_t src = get_read_ptr(cb_state_out);
                    for (uint32_t b = 0; b < 4; ++b) {
                        noc_async_write(src + (b * f32_tile), state.get_noc_addr(((block + b) * 4) + col), f32_tile);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_state_out, 4);
                }
#ifndef FOLD_NORM
                cb_wait_front(cb_out, 1);
                const uint32_t src = get_read_ptr(cb_out);
                const uint32_t tile = (4 * head) + col;
                if constexpr (out_bf16) {
                    const tt_l1_ptr word* o = reinterpret_cast<const tt_l1_ptr word*>(src);
                    pack16_bf16(bf32, o);
                    pack16_bf16(bf32 + 8, o + 256);
                    asm volatile("" ::: "memory");
                    noc_async_write(bf16_l1, out.get_noc_addr(tile, row_offset(row, false)), face_row);
                    noc_async_write(bf16_l1 + 32, out.get_noc_addr(tile, row_offset(row, true)), face_row);
                } else {
                    noc_async_write(src, out.get_noc_addr(tile, row_offset(row, false)), face_row);
                    noc_async_write(src + 1024, out.get_noc_addr(tile, row_offset(row, true)), face_row);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
#endif
            }
#ifdef FOLD_NORM
            if (norm_mode != 1) {
                cb_wait_front(cb_out, 1);
                const uint32_t src = get_read_ptr(cb_out);
                const tt_l1_ptr word* o = reinterpret_cast<const tt_l1_ptr word*>(src);
                const uint32_t out_n = norm_mode == 3 ? nv : 4;
                const uint32_t out_t0 = norm_mode == 3 ? (strip * nv) : 0;
                for (uint32_t t = 0; t < out_n; ++t) {
                    pack16_bf16(bf32 + (16 * t), o + (16 * t));
                    pack16_bf16(bf32 + (16 * t) + 8, o + 256 + (16 * t));
                }
                asm volatile("" ::: "memory");
                for (uint32_t t = 0; t < out_n; ++t) {
                    const uint32_t tile = (4 * head) + out_t0 + t;
                    noc_async_write(bf16_l1 + (64 * t), out.get_noc_addr(tile, row_offset(row, false)), face_row);
                    noc_async_write(bf16_l1 + (64 * t) + 32, out.get_noc_addr(tile, row_offset(row, true)), face_row);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
#endif
        }
        if (n + 2 < count) {
            read_state(state, rec, n + 2, nv);
        }
    }
    noc_async_write_barrier();
#if defined(DEDUP_QK) || defined(FOLD_NORM)
    noc_async_atomic_barrier();
#endif
#ifdef FOLD_NORM
    if (count > 0 && count <= 2) {
        volatile tt_l1_ptr uint32_t* fed = words(get_semaphore(sem_fed));
        noc_semaphore_wait(fed, 1);
        noc_semaphore_set(fed, 0);
    }
#endif
    cb_pop_front(cb_units, 1);
}
