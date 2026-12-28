// SPDX-License-Identifier: Apache-2.0

// gdn_step's reader (NCRISC). Started from TTNN's
// reader_fused_recurrent_gated_delta_rule.cpp
// (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/, tt-metal 670c211f1e): its
// per-head initial state read and per-token reads into fp32 CBs; the table, the conv inputs and the history are new.
//
// Every core reads the part table and derives its units (partition.hpp mirrors the formulas on the host): strips S
// per value head, units (part, head, strip) of weight rows dealt to core floor(P_u · cores / T). It hands them to
// compute (cb_units_c) and the writer (cb_units_w): count, S, the mask of rows in a part, then per unit set,
// first_row, rows, commit, head, strip, flags (bit 0: new key head; bit 1: one-row unit sharing q̂, k̂ with the unit
// before; bit 2: has State Slots), and slot_plus1 (slot + 1, or 0 for no slot).
//
// Per unit (key head i = head / (H_v / H_k), nv = 4 / S tiles of V, strip columns s · 32nv … ):
//   window   the conv inputs of its channels, fp32 bits as given (bf16 widened by << 16, exact): rows 0-2 the set's
//            history (conv_state rows 3n …, 64-B aligned slices), row 3 + r the part's row r (from its qkv tiles'
//            rows); channels q 0-127, k 128-255, v 256 … (row stride 384)
//   (cb_wqk, the q and k conv weights at a new key head, is the writer's, in the row layout below)
//   cb_wv    the v conv weights, 1 tile in compute's row layout (compute.cpp: tap j of tile column t in row 4t + j
//            of faces 0 and 1)
//   (cb_s0, the state tiles, is the writer's)
//   per row  cb_tqk (2 tiles, the q, k taps, row layout: 4 tile columns), cb_tv (the v taps, g in entry 16, β in
//            24): taps j = window rows r … r + 3 of the channels
// Word moves are plain loads and stores at compile-time offsets (the RISC's volatile word loop cost ≈ 20 cycles a
// word).
//
// History in place: the unit (part, i · H_v / H_k, 0) owns key head i's q and k channels, every unit its v strip.
// An owner with commit > 0 keeps window rows commit … commit + 2 of its channels in its slot. After its last read,
// every reader adds 1 to core 0's counter; core 0's reader waits for all cores and multicasts the go; then each
// reader writes its slots to conv_state. Nothing waits on the go but these writes.
//
// Runtime args: qkv, g, beta, conv_w, parts, state (unused: the writer's), conv_state addresses, this core's index,
// sender (1 on core 0), core 0's NoC x, y, the multicast rectangle's NoC start x, y and end x, y.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t hk = get_compile_time_arg_val(0);
constexpr uint32_t hv = get_compile_time_arg_val(1);
constexpr uint32_t channels = get_compile_time_arg_val(2);
constexpr uint32_t num_cores = get_compile_time_arg_val(3);
constexpr uint32_t max_units = get_compile_time_arg_val(4);
constexpr bool qkv_bf16 = get_compile_time_arg_val(5) != 0;
constexpr bool conv_bf16 = get_compile_time_arg_val(6) != 0;
constexpr uint32_t cb_tqk = get_compile_time_arg_val(7);
constexpr uint32_t cb_tv = get_compile_time_arg_val(8);
constexpr uint32_t cb_wqk = get_compile_time_arg_val(9);
constexpr uint32_t cb_wv = get_compile_time_arg_val(10);
constexpr uint32_t cb_s0 = get_compile_time_arg_val(11);
constexpr uint32_t cb_units_c = get_compile_time_arg_val(12);
constexpr uint32_t cb_units_w = get_compile_time_arg_val(13);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(14);
constexpr uint32_t sem_count = get_compile_time_arg_val(15);
constexpr uint32_t sem_go = get_compile_time_arg_val(16);
constexpr uint32_t sem_one = get_compile_time_arg_val(17);
constexpr uint32_t sem_fed = get_compile_time_arg_val(18);
constexpr uint32_t conv_w_page = get_compile_time_arg_val(19);  // aligned page bytes
constexpr uint32_t parts_page = get_compile_time_arg_val(20);
constexpr uint32_t conv_state_page = get_compile_time_arg_val(21);
constexpr auto qkv_args = TensorAccessorArgs<22>();
constexpr auto g_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
constexpr auto beta_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto conv_w_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
constexpr auto parts_args = TensorAccessorArgs<conv_w_args.next_compile_time_args_offset()>();
constexpr auto state_args = TensorAccessorArgs<parts_args.next_compile_time_args_offset()>();
constexpr auto conv_state_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
#ifdef FOLD_GATES
constexpr auto neg_a_args = TensorAccessorArgs<conv_state_args.next_compile_time_args_offset()>();
constexpr auto dt_bias_args = TensorAccessorArgs<neg_a_args.next_compile_time_args_offset()>();
#endif
#ifdef DEDUP_QK
#ifdef FOLD_GATES
constexpr uint32_t dedup_cta_base = dt_bias_args.next_compile_time_args_offset();
#else
constexpr uint32_t dedup_cta_base = conv_state_args.next_compile_time_args_offset();
#endif
constexpr uint32_t cb_qk_rx = get_compile_time_arg_val(dedup_cta_base);
constexpr uint32_t sem_qk_rx = get_compile_time_arg_val(dedup_cta_base + 1);
#endif
#ifdef FOLD_NORM
constexpr uint32_t norm_cta_base = dedup_cta_base + 2;
constexpr uint32_t cb_zw = get_compile_time_arg_val(norm_cta_base);
constexpr uint32_t cb_o_in = get_compile_time_arg_val(norm_cta_base + 1);
constexpr uint32_t sem_o_rx = get_compile_time_arg_val(norm_cta_base + 2);
constexpr uint32_t sem_o_rx2 = get_compile_time_arg_val(norm_cta_base + 3);
constexpr uint32_t host_o_inbox_off = get_compile_time_arg_val(norm_cta_base + 4);
constexpr auto z_args = TensorAccessorArgs<norm_cta_base + 5>();
constexpr auto norm_w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
#endif
#ifndef MAX_STRIPS
#define MAX_STRIPS 4
#endif

constexpr uint32_t f32_tile = 4096;
constexpr uint32_t qkv_tile = qkv_bf16 ? 2048 : 4096;
constexpr uint32_t conv_esz = conv_bf16 ? 2 : 4;
constexpr uint32_t row_floats = 384;  // a window row: q 128, k 128, v up to 128
constexpr uint32_t row_bytes = row_floats * 4;
constexpr uint32_t slot_bytes = 3 * row_bytes;
constexpr uint32_t record_words = 8;
constexpr uint32_t header_words = 4;

// The scratch CB's layout, 64-B aligned: table, g and β tiles, qkv tiles, conv_w rows as given, window, history
// slots.
constexpr uint32_t off_table = 0;
constexpr uint32_t off_gb = 640;
constexpr uint32_t off_tiles = off_gb + (2 * f32_tile);
constexpr uint32_t off_weights = off_tiles + (12 * f32_tile);
constexpr uint32_t off_window = off_weights + (4 * row_bytes);
constexpr uint32_t off_slots = off_window + ((3 + 32) * row_bytes);
#ifdef FOLD_GATES
constexpr uint32_t off_gates_const = off_slots + (max_units * slot_bytes);
constexpr uint32_t off_after_gates = off_gates_const + 256;
#else
constexpr uint32_t off_after_gates = off_slots + (max_units * slot_bytes);
#endif
#ifdef FOLD_NORM
constexpr uint32_t off_norm_w = off_after_gates;
constexpr uint32_t off_z_tiles = off_norm_w + 1024;
constexpr uint32_t off_o_inbox = off_z_tiles + 8192;
static_assert(off_o_inbox == host_o_inbox_off, "off_o_inbox must match host scratch_o_inbox_off");
#endif

using word = uint32_t;
using l1_words = tt_l1_ptr word*;

inline void compiler_fence() { asm volatile("" ::: "memory"); }

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

#ifdef WATCHER_ENABLED
#define GDN_INLINE __attribute__((noinline))
#else
#define GDN_INLINE inline
#endif

// 8 elements from byte address src (bf16: 4-B aligned) as fp32 words; every load before any store of the caller.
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

// n (a multiple of 8) elements from byte address src to fp32 words at dst.
template <bool bf16>
__attribute__((noinline)) void widen(l1_words dst, uint32_t src, uint32_t n) {
    constexpr uint32_t esz = bf16 ? 2 : 4;
    for (uint32_t i = 0; i < n; i += 8) {
        word v[8];
        load8<bf16>(v, src + (i * esz));
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
        for (uint32_t k = 0; k < 8; ++k) {
            dst[i + k] = v[k];
        }
    }
}

// nv tile columns of 32 channels of 4 rows (byte addresses r[j] of channel 0, tap j) into compute's row layout: tap
// j of column t in row 4t + j of faces 0 (channels 0-15) and 1 (16-31).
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

// A qkv tile's rows first … first + rows − 1 into dst at their places in the tile: the whole tile, or for a few rows
// the 64-B chunks of their face rows (most cores read every tile of their key head: fewer bytes, less contention).
template <typename Accessor>
GDN_INLINE void read_rows(const Accessor& qkv, uint32_t page, uint32_t dst, uint32_t first, uint32_t rows) {
    if (rows > 4) {
        noc_async_read(qkv.get_noc_addr(page), dst, qkv_tile);
        return;
    }
    constexpr uint32_t esz = qkv_tile / 1024;
    for (uint32_t row = first; row < first + rows; ++row) {
        const uint32_t off = ((((row >> 4) * 512) + ((row & 15) * 16)) * esz) & ~63U;
        noc_async_read(qkv.get_noc_addr(page, off), dst + off, 64);
        noc_async_read(qkv.get_noc_addr(page, off + (256 * esz)), dst + off + (256 * esz), 64);
    }
}

// Write 3 conv-history rows of a unit's owned channels from L1 `src_base` to `conv_state` set `dst_set`.
template <typename Accessor>
__attribute__((noinline)) void write_history(
    const Accessor& conv_state, uint32_t src_base, uint32_t dst_set, uint32_t head, uint32_t strip, uint32_t width) {
    constexpr uint32_t ratio = hv / hk;
    constexpr uint32_t v_base = 2 * hk * 128;
    const uint32_t key = head / ratio;
    const bool owns_qk = strip == 0 && head % ratio == 0;
    for (uint32_t j = 0; j < 3; ++j) {
        const uint32_t page = (3 * dst_set) + j;
        const uint32_t src = src_base + (j * row_bytes);
        if (owns_qk) {
            noc_async_write(src, conv_state.get_noc_addr(page, 128 * key * 4), 512);
            noc_async_write(src + 512, conv_state.get_noc_addr(page, ((hk * 128) + (128 * key)) * 4), 512);
        }
        noc_async_write(
            src + 1024, conv_state.get_noc_addr(page, (v_base + (128 * head) + (strip * width)) * 4), width * 4);
    }
}

// Multicast barrier: wait for all cores' conv_state reads before in-place history writes.
__attribute__((noinline)) void conv_barrier_finish(
    uint32_t sender,
    uint32_t count_addr,
    uint32_t go_addr,
    uint32_t one_addr,
    uint32_t mc_x0,
    uint32_t mc_y0,
    uint32_t mc_x1,
    uint32_t mc_y1) {
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
    if (sender != 0) {
        volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_addr);
        noc_semaphore_wait(cnt, num_cores);
        noc_semaphore_set(cnt, 0);
        noc_semaphore_set_multicast_loopback_src(
            one_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, go_addr), num_cores);
        noc_async_write_barrier();
    }
    noc_semaphore_wait(go, 1);
    noc_semaphore_set(go, 0);
}

#ifdef FOLD_NORM
template <typename NormAcc, typename ZAcc>
__attribute__((noinline)) void read_norm_and_z(
    const NormAcc& norm_w_acc,
    const ZAcc& z_acc,
    uint32_t norm_w_l1,
    uint32_t z_tiles_l1,
    bool read_nw,
    uint32_t nw_t0,
    uint32_t nw_n,
    uint32_t norm_mode,
    uint32_t head,
    uint32_t z_t0,
    uint32_t z_n,
    uint32_t first_row,
    uint32_t rows) {
    if (read_nw) {
        for (uint32_t t = nw_t0; t < nw_t0 + nw_n; ++t) {
            noc_async_read(norm_w_acc.get_noc_addr(t, 0), norm_w_l1 + (t * 128), 64);
            noc_async_read(norm_w_acc.get_noc_addr(t, 512), norm_w_l1 + (t * 128) + 64, 64);
        }
    }
    if (norm_mode != 1) {
        for (uint32_t t = 0; t < z_n; ++t) {
            const uint32_t page = (4 * head) + z_t0 + t;
            const uint32_t dst = z_tiles_l1 + (t * 2048);
            if (rows > 4) {
                noc_async_read(z_acc.get_noc_addr(page), dst, 2048);
            } else {
                for (uint32_t zr = first_row; zr < first_row + rows; ++zr) {
                    const uint32_t off = ((((zr >> 4) * 512) + ((zr & 15) * 16)) * 2) & ~63U;
                    noc_async_read(z_acc.get_noc_addr(page, off), dst + off, 64);
                    noc_async_read(z_acc.get_noc_addr(page, off + 512), dst + off + 512, 64);
                }
            }
        }
    }
}

__attribute__((noinline)) void widen_norm_w(uint32_t norm_w_l1, uint32_t nw_t0, uint32_t nw_n) {
    for (uint32_t t = nw_t0; t < nw_t0 + nw_n; ++t) {
        l1_words nw = reinterpret_cast<l1_words>(norm_w_l1 + 512) + (32 * t);
        widen<true>(nw, norm_w_l1 + (t * 128), 16);
        widen<true>(nw + 16, norm_w_l1 + (t * 128) + 64, 16);
    }
}
#endif

void kernel_main() {
    uint32_t carg = 0;
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t conv_w_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t parts_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t conv_state_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t sender_x = get_common_arg_val<uint32_t>(carg++);
    const uint32_t sender_y = get_common_arg_val<uint32_t>(carg++);
    const uint32_t mc_x0 = get_common_arg_val<uint32_t>(carg++);
    const uint32_t mc_y0 = get_common_arg_val<uint32_t>(carg++);
    const uint32_t mc_x1 = get_common_arg_val<uint32_t>(carg++);
    const uint32_t mc_y1 = get_common_arg_val<uint32_t>(carg++);
#ifdef FOLD_GATES
    const uint32_t neg_a_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t dt_bias_addr = get_common_arg_val<uint32_t>(carg++);
    const auto neg_a = TensorAccessor(neg_a_args, neg_a_addr, f32_tile);
    const auto dt_bias = TensorAccessor(dt_bias_args, dt_bias_addr, f32_tile);
#endif
#ifdef FOLD_NORM
    const uint32_t z_addr = get_common_arg_val<uint32_t>(carg++);
    const uint32_t norm_w_addr = get_common_arg_val<uint32_t>(carg++);
    const auto z_acc = TensorAccessor(z_args, z_addr, 2048);
    const auto norm_w_acc = TensorAccessor(norm_w_args, norm_w_addr, 2048);
#endif
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t sender = core == 0 ? 1U : 0U;

    const auto qkv = TensorAccessor(qkv_args, qkv_addr, qkv_tile);
    const auto g = TensorAccessor(g_args, g_addr, f32_tile);
    const auto beta = TensorAccessor(beta_args, beta_addr, f32_tile);
    const auto conv_w = TensorAccessor(conv_w_args, conv_w_addr, conv_w_page);
    const auto parts = TensorAccessor(parts_args, parts_addr, parts_page);
    const auto conv_state = TensorAccessor(conv_state_args, conv_state_addr, conv_state_page);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63U;
    const uint32_t table_l1 = scratch + off_table;
    const uint32_t gb_l1 = scratch + off_gb;
    const uint32_t tiles_l1 = scratch + off_tiles;
    const uint32_t weights_l1 = scratch + off_weights;
    const uint32_t window_l1 = scratch + off_window;
    const uint32_t slots_l1 = scratch + off_slots;
#ifdef FOLD_GATES
    const uint32_t gates_const_l1 = scratch + off_gates_const;
#endif
#ifdef FOLD_NORM
    const uint32_t norm_w_l1 = scratch + off_norm_w;
    const uint32_t z_tiles_l1 = scratch + off_z_tiles;
    const uint32_t o_inbox_l1 = scratch + off_o_inbox;
#endif

    // Read only the part table at t = 0 so all cores avoid a bank-0 storm on neg_a/norm_w before cb_units is pushed;
    // active cores (count > 0) fetch neg_a and norm_w overlapped with unit 0's rd-reads below.
    noc_async_read(parts.get_noc_addr(0), table_l1, 640);
    noc_async_read_barrier();
    constexpr uint32_t ratio = hv / hk;
    volatile tt_l1_ptr uint32_t* table = words(table_l1);
    uint32_t n_parts = 0;
    uint32_t sum = 0, most = 0, mask = 0;
    while (n_parts < 32 && table[(4 * n_parts) + 2] != 0) {
        const uint32_t rows = table[(4 * n_parts) + 2];
        sum += rows;
        most = rows > most ? rows : most;
        mask |= (rows == 32 ? ~0U : ((1U << rows) - 1U)) << table[(4 * n_parts) + 1];
        ++n_parts;
    }
    uint32_t strips = MAX_STRIPS;
    if (MAX_STRIPS > 1 && n_parts > 0 && sum * hv >= most * num_cores) {
        strips = 1;
    } else if (MAX_STRIPS > 2 && n_parts > 0 && 2 * sum * hv >= most * num_cores) {
        strips = 2;
    }
    const uint32_t nv = 4 / strips;
    const uint32_t width = 32 * nv;
    const uint32_t per_part = hv * strips;
    const uint32_t total = sum * per_part;

    cb_reserve_back(cb_units_c, 1);
    cb_reserve_back(cb_units_w, 1);
    volatile tt_l1_ptr uint32_t* rec = words(get_write_ptr(cb_units_c));
    uint32_t count = 0;
    if (total > 0) {
        const uint32_t lo = ceil_div(core * total, num_cores);
        const uint32_t hi = ceil_div((core + 1) * total, num_cores);
        uint32_t base = 0;
        uint32_t last_key = ~0U, last_part = ~0U;
#ifdef DEDUP_QK
        uint32_t last_key_wqk = ~0U;
#endif
        for (uint32_t p = 0; p < n_parts; ++p) {
            const uint32_t rows = table[(4 * p) + 2];
            const uint32_t first = lo > base ? ceil_div(lo - base, rows) : 0;
            uint32_t end = hi > base ? ceil_div(hi - base, rows) : 0;
            end = end < per_part ? end : per_part;
            for (uint32_t k = first; k < end; ++k) {
                ASSERT(count < max_units);  // partition.hpp's bound
                volatile tt_l1_ptr uint32_t* u = rec + header_words + (count * record_words);
                const uint32_t head = k / strips;
                u[0] = table[4 * p];
                u[1] = table[(4 * p) + 1];
                u[2] = rows;
                u[3] = table[(4 * p) + 3];
                u[4] = head;
                u[5] = k % strips;
                const uint32_t slot_plus1 = table[128 + p];
                const uint32_t has_slot = slot_plus1 != 0 ? 1U : 0U;
#ifdef DEDUP_QK
                const uint32_t key = head / ratio;
                const uint32_t k_owner = key * ratio * strips;
                const uint32_t k_last = ((key + 1) * ratio * strips) - 1;
                const uint32_t p_owner = base + (k_owner * rows);
                const uint32_t c_owner = (p_owner * num_cores) / total;
                const uint32_t c_last = ((base + (k_last * rows)) * num_cores) / total;
                // Cross-core semaphore wait cycle-freedom: units are assigned contiguously to cores in monotonic
                // (part, head, strip) order.
                // - qk_tx / qk_rx (sem_qk_rx): waiters only wait on strictly earlier cores (c_owner < core), acyclic.
                // - Owner norm (FOLD_NORM != 3, sem_o_rx): strips 0..strips-2 push to the last strip's core
                //   c_own >= sender_core, so waits only point to same or earlier cores, acyclic.
                // - SplitCol norm (FOLD_NORM == 3, sem_o_rx / sem_o_rx2): peer cores c0 < c1 exchange 16-B partial
                //   sums using disjoint buffers and disjoint semaphores, both posting noc_async_write + inc before
                //   waiting, so neither can block the other's send.
                // Cross-core Q/K dedup only when the owner unit is the first unit on c_owner (avoids multi-unit
                // pipeline stalls in high-unit tables like s32, where same_core_shared already handles ~90%).
                const uint32_t c_owner_lo = ceil_div(c_owner * total, num_cores);
                const bool can_xcore = rows <= 4 && total <= 65535 && p_owner == c_owner_lo;
                const bool same_core_shared = rows <= 4 && p == last_part && key == last_key;
                const bool qk_rx = can_xcore && count == 0 && c_owner < core;
                const bool qk_tx = can_xcore && head == key * ratio && (k % strips) == 0 && c_last > core;
                const uint32_t shared = same_core_shared ? 1U : 0U;
                const uint32_t new_key = (!qk_rx && !same_core_shared && key != last_key_wqk) ? 1U : 0U;
                if (new_key != 0) {
                    last_key_wqk = key;
                }
                uint32_t f = new_key | (shared << 1) | (has_slot << 2) | ((qk_rx ? 1U : 0U) << 3) |
                             ((qk_tx ? 1U : 0U) << 4) | ((qk_tx ? p_owner : 0U) << 16);
#ifdef FOLD_NORM
                uint32_t norm_mode = 0, norm_peer = 0;
                const uint32_t st = k % strips;
                if (strips > 1) {
#if FOLD_NORM == 3
                    const uint32_t c0 = ((base + (head * 2 * rows)) * num_cores) / total;
                    const uint32_t c1 = ((base + (((head * 2) + 1) * rows)) * num_cores) / total;
                    if (c0 < c1) {
                        norm_mode = 3;
                        norm_peer = st == 0 ? c1 : c0;
                    } else {
                        norm_mode = st == 0 ? 1 : 2;
                        norm_peer = core;
                    }
#else
                    const uint32_t c_own = ((base + (((head * strips) + strips - 1) * rows)) * num_cores) / total;
                    norm_mode = st < strips - 1 ? 1 : 2;
                    norm_peer = c_own;
#endif
                }
                f |= (norm_mode << 5) | (norm_peer << 7);
#endif
                u[6] = f;
#else
                const uint32_t new_key = head / ratio != last_key ? 1U : 0U;
                const uint32_t shared = rows == 1 && p == last_part && head / ratio == last_key ? 1U : 0U;
                u[6] = new_key | (shared << 1) | (has_slot << 2);
#endif
                u[7] = slot_plus1;
                last_key = head / ratio;
                last_part = p;
                ++count;
            }
            base += rows * per_part;
        }
    }
    rec[0] = count;
    rec[1] = strips;
    rec[2] = mask;
    rec[3] = total;
    {
        volatile tt_l1_ptr uint32_t* w = words(get_write_ptr(cb_units_w));
        for (uint32_t i = 0; i < header_words + (count * record_words); ++i) {
            w[i] = rec[i];
        }
    }
    cb_push_back(cb_units_c, 1);
    cb_push_back(cb_units_w, 1);

    constexpr uint32_t v_base = 2 * hk * 128;  // v's first channel
    const bool early_hist = (n_parts == 1 && per_part <= num_cores);
    // When early_hist && DEDUP_QK && (num_cores % per_part == 0) && most <= 4 && total <= 65535, every key head's
    // owner core satisfies p_owner == c_owner_lo, so only qk_tx owners read/write q,k in conv_state and every core
    // reads/writes only its own disjoint v strip: no cross-core conv_state hazard exists, skipping the 64-core sync.
#ifdef DEDUP_QK
    const bool disjoint_hist = early_hist && (num_cores % per_part == 0) && most <= 4 && total <= 65535;
#else
    constexpr bool disjoint_hist = false;
#endif
    const uint32_t count_addr = get_semaphore(sem_count);
    const uint32_t go_addr = get_semaphore(sem_go);
    const uint32_t one_addr = get_semaphore(sem_one);
    if (early_hist && count == 0) {
        if (!disjoint_hist) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, count_addr), 1);
            conv_barrier_finish(sender, count_addr, go_addr, one_addr, mc_x0, mc_y0, mc_x1, mc_y1);
        }
        return;
    }
    const l1_words window = reinterpret_cast<l1_words>(window_l1);
    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + header_words + (n * record_words);
        const uint32_t set = u[0], first_row = u[1], rows = u[2], commit = u[3], head = u[4], strip = u[5];
#ifdef DEDUP_QK
        const bool qk_rx = (u[6] & 8U) != 0;
        const bool shared = ((u[6] & 2U) != 0) || qk_rx;  // q̂, k̂ reused from same core or received from owner core
#else
        const bool shared = (u[6] & 2U) != 0;  // one row, q̂ and k̂ of the unit before: no q, k inputs
#endif
#ifdef FOLD_NORM
        const uint32_t norm_mode = (u[6] >> 5) & 3U;
        const uint32_t z_n = norm_mode == 3 ? nv : 4;
        const uint32_t z_t0 = norm_mode == 3 ? (strip * nv) : 0;
#endif
        const uint32_t slot_plus1 = u[7];
        const uint32_t key = head / ratio;
        const uint32_t q_ch = 128 * key, k_ch = (hk * 128) + (128 * key),
                       v_ch = v_base + (128 * head) + (strip * width);

        {
            DeviceZoneScopedN("rd-reads");
            // conv weights: rows 0-3 of the unit's v channels
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t dst = weights_l1 + (j * row_bytes);
                noc_async_read(conv_w.get_noc_addr(j, v_ch * conv_esz), dst + 1024, width * conv_esz);
            }
            // history: the set's 3 rows of the unit's channels
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t page = (3 * set) + j;
                const uint32_t dst = window_l1 + (j * row_bytes);
                if (!shared) {
                    noc_async_read(conv_state.get_noc_addr(page, q_ch * 4), dst, 512);
                    noc_async_read(conv_state.get_noc_addr(page, k_ch * 4), dst + 512, 512);
                }
                noc_async_read(conv_state.get_noc_addr(page, v_ch * 4), dst + 1024, width * 4);
            }
            // qkv: the 8 + nv tiles of the unit's channels (one tile row), g and β of its head
            for (uint32_t t = shared ? 8 : 0; t < 8 + nv; ++t) {
                const uint32_t page = t < 4 ? (q_ch / 32) + t : t < 8 ? (k_ch / 32) + t - 4 : (v_ch / 32) + t - 8;
                read_rows(qkv, page, tiles_l1 + (t * f32_tile), first_row, rows);
            }
            // g and β (or a and b when FOLD_GATES): the face row of (row, head) for each of the unit's rows
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t row = first_row + r;
                const uint32_t e = (((row >> 4) * 512) + ((row & 15) * 16) + (((head % 32) >> 4) * 256)) * 4;
                noc_async_read(g.get_noc_addr(head / 32, e), gb_l1 + e, 64);
                noc_async_read(beta.get_noc_addr(head / 32, e), gb_l1 + f32_tile + e, 64);
            }
#ifdef FOLD_GATES
            if constexpr (hv > 32) {
                const uint32_t ce = (((head % 32) >> 4) * 256) * 4;
                noc_async_read(neg_a.get_noc_addr(head / 32, ce), gates_const_l1, 64);
                noc_async_read(dt_bias.get_noc_addr(head / 32, ce), gates_const_l1 + 64, 64);
            } else if (n == 0) {
                noc_async_read(neg_a.get_noc_addr(0, 0), gates_const_l1, 64);
                noc_async_read(neg_a.get_noc_addr(0, 1024), gates_const_l1 + 64, 64);
                noc_async_read(dt_bias.get_noc_addr(0, 0), gates_const_l1 + 128, 64);
                noc_async_read(dt_bias.get_noc_addr(0, 1024), gates_const_l1 + 192, 64);
            }
#endif
#ifdef FOLD_NORM
            if (!early_hist) {
                read_norm_and_z(
                    norm_w_acc,
                    z_acc,
                    norm_w_l1,
                    z_tiles_l1,
                    n == 0,
                    0U,
                    4U,
                    norm_mode,
                    head,
                    z_t0,
                    z_n,
                    first_row,
                    rows);
            }
#endif
            {
                DeviceZoneScopedN("rd-wait");
                noc_async_read_barrier();
            }
            compiler_fence();
            if (n == 0) {
                *words(get_semaphore(sem_fed)) = 1;  // the writer's state reads may start (they would delay these)
                if (early_hist && !disjoint_hist) {
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                    noc_semaphore_inc(get_noc_addr(sender_x, sender_y, count_addr), 1);
                }
            }
        }

        bool qk0_pushed = false;
        {
            DeviceZoneScopedN("rd-relayout");
            // On early_hist qk-owner cores, widen q/k for row 0 and push cb_tqk first so TRISC starts prep_qk
            // immediately while NCRISC widens v and builds cb_wv/cb_tv.
            if (early_hist && !shared) {
                const uint32_t e0 = ((first_row >> 4) * 512) + ((first_row & 15) * 16);
                for (uint32_t t = 0; t < 8; ++t) {
                    const uint32_t src = tiles_l1 + (t * f32_tile);
                    l1_words d = window + (3 * row_floats) + (32 * t);
                    widen<qkv_bf16>(d, src + (e0 * (qkv_tile / 1024)), 16);
                    widen<qkv_bf16>(d + 16, src + ((e0 + 256) * (qkv_tile / 1024)), 16);
                }
                const uint32_t wq0[4] = {
                    window_l1, window_l1 + row_bytes, window_l1 + (2 * row_bytes), window_l1 + (3 * row_bytes)};
                const uint32_t wk0[4] = {wq0[0] + 512, wq0[1] + 512, wq0[2] + 512, wq0[3] + 512};
                cb_reserve_back(cb_tqk, 2);
                const l1_words tq = reinterpret_cast<l1_words>(get_write_ptr(cb_tqk));
                row_tile<false>(tq, wq0, 4);
                row_tile<false>(tq + 1024, wk0, 4);
                compiler_fence();
                cb_push_back(cb_tqk, 2);
                qk0_pushed = true;
            }
            // the part's rows into window rows 3 …: row R of a tile is face row R & 15 of faces 2(R >> 4), + 1
            for (uint32_t t = shared ? 8 : 0; t < 8 + nv; ++t) {
                const uint32_t col0 = t < 8 ? 32 * t : 256 + (32 * (t - 8));
                const uint32_t src = tiles_l1 + (t * f32_tile);
                const uint32_t r0 = (qk0_pushed && t < 8) ? 1U : 0U;
                for (uint32_t r = r0; r < rows; ++r) {
                    const uint32_t row = first_row + r;
                    const uint32_t e = ((row >> 4) * 512) + ((row & 15) * 16);
                    l1_words d = window + ((3 + r) * row_floats) + col0;
                    widen<qkv_bf16>(d, src + (e * (qkv_tile / 1024)), 16);
                    widen<qkv_bf16>(d + 16, src + ((e + 256) * (qkv_tile / 1024)), 16);
                }
            }
            // the v weights into their tile (the writer makes the q, k ones); a staged conv_w row holds v at byte 1024
            cb_reserve_back(cb_wv, 1);
            {
                const uint32_t o = weights_l1 + 1024;
                const uint32_t r[4] = {o, o + row_bytes, o + (2 * row_bytes), o + (3 * row_bytes)};
                row_tile<conv_bf16>(reinterpret_cast<l1_words>(get_write_ptr(cb_wv)), r, nv);
            }
            compiler_fence();
            cb_push_back(cb_wv, 1);
#ifdef FOLD_NORM
            if (!early_hist && n == 0) {
                widen_norm_w(norm_w_l1, 0U, 4U);
            }
#endif
        }

        // History: for State Slots, sets != set are read by no unit and go straight from window_l1 to conv_state;
        // slot + r == set (in place) or a no-slot commit > 0 is saved into slots_l1 and written after the barrier.
        // When early_hist is true (1 part, count <= 1 on every core), history is written directly from window_l1
        // after the early barrier inside r == 0, overlapped with TRISC compute.
        if (!early_hist) {
            if (slot_plus1 != 0) {
                const uint32_t slot = slot_plus1 - 1;
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t dst_set = slot + r;
                    const uint32_t src_base = window_l1 + ((r + 1) * row_bytes);
                    if (dst_set == set) {
                        noc_async_read(get_noc_addr(src_base), slots_l1 + (n * slot_bytes), slot_bytes);
                        noc_async_read_barrier();
                    } else {
                        write_history(conv_state, src_base, dst_set, head, strip, width);
                    }
                }
            } else if (commit > 0) {
                noc_async_read(get_noc_addr(window_l1 + (commit * row_bytes)), slots_l1 + (n * slot_bytes), slot_bytes);
                noc_async_read_barrier();
            }
        }

        // per row: the taps, g and β
        const l1_words gt = reinterpret_cast<l1_words>(gb_l1);
        const l1_words bt = reinterpret_cast<l1_words>(gb_l1 + f32_tile);
        const uint32_t hc = head % 32;
#ifdef FOLD_GATES
        const word neg_av = hv <= 32 ? reinterpret_cast<l1_words>(gates_const_l1)[hc]
                                     : reinterpret_cast<l1_words>(gates_const_l1)[hc & 15];
        const word dt_biasv = hv <= 32 ? reinterpret_cast<l1_words>(gates_const_l1 + 128)[hc]
                                       : reinterpret_cast<l1_words>(gates_const_l1 + 64)[hc & 15];
#endif
#ifdef DEDUP_QK
        if (qk_rx) {
            cb_reserve_back(cb_qk_rx, 2 * rows);
        }
#endif
        for (uint32_t r = 0; r < rows; ++r) {
            DeviceZoneScopedN("rd-row");
            const uint32_t w0 = window_l1 + (r * row_bytes);
            const uint32_t wq[4] = {w0, w0 + row_bytes, w0 + (2 * row_bytes), w0 + (3 * row_bytes)};
            const uint32_t wk[4] = {wq[0] + 512, wq[1] + 512, wq[2] + 512, wq[3] + 512};
            const uint32_t wv[4] = {wq[0] + 1024, wq[1] + 1024, wq[2] + 1024, wq[3] + 1024};
            if (!shared && !(r == 0 && qk0_pushed)) {
                cb_reserve_back(cb_tqk, 2);
                const l1_words tq = reinterpret_cast<l1_words>(get_write_ptr(cb_tqk));
                row_tile<false>(tq, wq, 4);
                row_tile<false>(tq + 1024, wk, 4);
                compiler_fence();
                cb_push_back(cb_tqk, 2);
            }
            cb_reserve_back(cb_tv, 1);
            const l1_words tv = reinterpret_cast<l1_words>(get_write_ptr(cb_tv));
            row_tile<false>(tv, wv, nv);
            const uint32_t row = first_row + r;
            const uint32_t e = ((row >> 4) * 512) + ((row & 15) * 16) + ((hc >> 4) * 256) + (hc & 15);
            const word gv = gt[e], bv = bt[e];
#ifndef WATCHER_ENABLED
#pragma GCC unroll 16
#endif
            for (uint32_t k = 0; k < 64; ++k) {
                tv[512 + k] = gv;  // face 2, rows 0-3: entries 16, 17 (g or a)
                tv[768 + k] = bv;  // face 3, rows 0-3: entries 24, 25 (beta or b)
#ifdef FOLD_GATES
                tv[512 + 64 + k] = dt_biasv;  // face 2, rows 4-7: entries 18, 19 (dt_bias)
                tv[768 + 64 + k] = neg_av;    // face 3, rows 4-7: entries 26, 27 (neg_a)
#endif
            }
            compiler_fence();
            cb_push_back(cb_tv, 1);
            if (early_hist && r == 0) {
#ifdef FOLD_NORM
                // Launch deferred norm_w + z reads so they overlap with the conv_state barrier, history writes, and
                // TRISC prep/recurrence.
                const uint32_t nw_t0 = norm_mode == 3 ? z_t0 : 0U;
                const uint32_t nw_n = norm_mode == 3 ? z_n : 4U;
                read_norm_and_z(
                    norm_w_acc,
                    z_acc,
                    norm_w_l1,
                    z_tiles_l1,
                    true,
                    nw_t0,
                    nw_n,
                    norm_mode,
                    head,
                    z_t0,
                    z_n,
                    first_row,
                    rows);
#endif
                if (!disjoint_hist) {
                    conv_barrier_finish(sender, count_addr, go_addr, one_addr, mc_x0, mc_y0, mc_x1, mc_y1);
                }
                if (slot_plus1 != 0) {
                    const uint32_t slot = slot_plus1 - 1;
                    for (uint32_t sr = 0; sr < rows; ++sr) {
                        write_history(conv_state, window_l1 + ((sr + 1) * row_bytes), slot + sr, head, strip, width);
                    }
                } else if (commit > 0) {
                    write_history(conv_state, window_l1 + (commit * row_bytes), set, head, strip, width);
                }
            }
#ifdef DEDUP_QK
            if (qk_rx) {
                noc_semaphore_wait_min(words(get_semaphore(sem_qk_rx)), r + 1);
                cb_push_back(cb_qk_rx, 2);
            }
#endif
#ifdef FOLD_NORM
            if (early_hist && r == 0) {
                noc_async_read_barrier();
                compiler_fence();
                const uint32_t nw_t0 = norm_mode == 3 ? z_t0 : 0U;
                const uint32_t nw_n = norm_mode == 3 ? z_n : 4U;
                widen_norm_w(norm_w_l1, nw_t0, nw_n);
            }
#endif
#ifdef FOLD_NORM
#if FOLD_NORM != 2
            if (norm_mode == 2) {
                // Wait AFTER pushing cb_tqk/cb_tv so this strip's recurrence runs in parallel with strips 0..S-2.
                if (r == 0) {
                    noc_semaphore_wait_min(words(get_semaphore(sem_o_rx)), strips - 1);
                    noc_semaphore_set(words(get_semaphore(sem_o_rx)), 0);
                }
                cb_reserve_back(cb_o_in, 1);
                const l1_words oi = reinterpret_cast<l1_words>(get_write_ptr(cb_o_in));
                const uint32_t n_in = 4 - nv;
                const l1_words ib = reinterpret_cast<l1_words>(o_inbox_l1 + (r * 4 * 128));
                for (uint32_t t = 0; t < n_in; ++t) {
                    for (uint32_t k = 0; k < 16; ++k) {
                        oi[(16 * t) + k] = ib[(32 * t) + k];
                        oi[256 + (16 * t) + k] = ib[(32 * t) + 16 + k];
                    }
                }
                compiler_fence();
                cb_push_back(cb_o_in, 1);
            }
#endif
            if (norm_mode != 1) {
                cb_reserve_back(cb_zw, 1);
                const l1_words zw = reinterpret_cast<l1_words>(get_write_ptr(cb_zw));
                const l1_words nw = reinterpret_cast<l1_words>(norm_w_l1 + 512);
                const uint32_t e = ((row >> 4) * 512) + ((row & 15) * 16);
                for (uint32_t t = 0; t < z_n; ++t) {
                    const uint32_t zsrc = z_tiles_l1 + (t * 2048);
                    widen<true>(zw + (16 * t), zsrc + (e * 2), 16);
                    widen<true>(zw + 256 + (16 * t), zsrc + ((e + 256) * 2), 16);
                    const uint32_t wo = (z_t0 + t) * 32;
#ifndef WATCHER_ENABLED
#pragma GCC unroll 8
#endif
                    for (uint32_t k = 0; k < 16; ++k) {
                        zw[512 + (16 * t) + k] = nw[wo + k];
                        zw[768 + (16 * t) + k] = nw[wo + 16 + k];
                    }
                }
#if FOLD_NORM == 3
                if (norm_mode == 3) {
                    const uint32_t rx_sem = strip == 1 ? sem_o_rx : sem_o_rx2;
                    const uint32_t rx_buf = o_inbox_l1 + 16384 + (strip == 1 ? 0 : 512) + (r * 16);
                    noc_semaphore_wait_min(words(get_semaphore(rx_sem)), r + 1);
                    const word peer_sum = *words(rx_buf);
#ifndef WATCHER_ENABLED
#pragma GCC unroll 16
#endif
                    for (uint32_t k = 0; k < 64; ++k) {
                        zw[512 + 64 + k] = peer_sum;  // face 2, rows 4-7: entry 18
                    }
                }
#endif
                compiler_fence();
                cb_push_back(cb_zw, 1);
            }
#endif
        }
#ifdef FOLD_NORM
        if (norm_mode == 3) {
            noc_semaphore_set(words(get_semaphore(strip == 1 ? sem_o_rx : sem_o_rx2)), 0);
        }
#endif
#ifdef DEDUP_QK
        if (qk_rx) {
            noc_semaphore_set(words(get_semaphore(sem_qk_rx)), 0);
        }
#endif
        if (slot_plus1 != 0) {
            noc_async_writes_flushed();  // direct conv_state writes read window_l1; flush before next unit overwrites
                                         // it
        }
    }

    // The barrier: every core's history reads are done; then the owned slots go to conv_state.
    DeviceZoneScopedN("rd-end");
    if (!early_hist) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, count_addr), 1);
        conv_barrier_finish(sender, count_addr, go_addr, one_addr, mc_x0, mc_y0, mc_x1, mc_y1);
        for (uint32_t n = 0; n < count; ++n) {
            volatile tt_l1_ptr uint32_t* u = rec + header_words + (n * record_words);
            const uint32_t set = u[0], rows = u[2], commit = u[3], head = u[4], strip = u[5], slot_plus1 = u[7];
            const bool deferred =
                commit > 0 || (slot_plus1 != 0 && set >= slot_plus1 - 1 && set < (slot_plus1 - 1) + rows);
            if (!deferred) {
                continue;
            }
            write_history(conv_state, slots_l1 + (n * slot_bytes), set, head, strip, width);
        }
    }
    noc_async_write_barrier();
}
