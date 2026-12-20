// SPDX-License-Identifier: Apache-2.0

// bfp4_slot_matmul reader (BRISC, NOC 0): reads 576 B native Bfp4_b tiles directly into cb_w
// (N-major kn orientation, zero SFPU decode), supporting scan, grouped (with kPad = 0xFFFF),
// shared-x multicast, and group-parallel execution.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_w = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t cb_count = get_compile_time_arg_val(2);
constexpr uint32_t cb_sel = get_compile_time_arg_val(3);
constexpr uint32_t kb = get_compile_time_arg_val(4);             // K tiles per block
constexpr uint32_t nb = get_compile_time_arg_val(5);             // K blocks
constexpr uint32_t mt = get_compile_time_arg_val(6);             // x tile rows of a unit
constexpr uint32_t kt = get_compile_time_arg_val(7);             // K tiles
constexpr uint32_t nt = get_compile_time_arg_val(8);             // output tile columns
constexpr uint32_t slot_pages = get_compile_time_arg_val(9);     // Bfp4_b pages of one slot (= kt * nt)
constexpr uint32_t select_len = get_compile_time_arg_val(10);    // S (scan) or n (grouped)
constexpr uint32_t grouped = get_compile_time_arg_val(11);       // 0 scan, 1 grouped
constexpr uint32_t x_shared = get_compile_time_arg_val(12);      // x [1, 1, 32, K] shared across units
constexpr uint32_t select_bytes = get_compile_time_arg_val(13);  // select's aligned page
constexpr uint32_t num_cores = get_compile_time_arg_val(14);
constexpr uint32_t sem_ready = get_compile_time_arg_val(15);
constexpr uint32_t sem_valid = get_compile_time_arg_val(16);
constexpr uint32_t sem_one = get_compile_time_arg_val(17);
constexpr uint32_t group_parallel = get_compile_time_arg_val(18);  // 1 when !x_shared && mt == 1
constexpr uint32_t max_part_cols = get_compile_time_arg_val(19);
constexpr auto w_args = TensorAccessorArgs<20>();
constexpr auto x_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t page_bytes = 576;  // one Bfp4_b tile: 64 exp + 512 nibble bytes
constexpr uint32_t x_tile = 2048;     // one bf16 tile
constexpr bool shared = x_shared != 0 && nb == 1;
constexpr uint16_t kPad = 0xFFFF;

template <typename A>
inline uint32_t load_units(const A& sel, uint32_t scratch) {
    noc_async_read(sel.get_noc_addr(0), scratch, select_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    if constexpr (grouped != 0) {
        volatile tt_l1_ptr uint16_t* group_of = v + (select_bytes / 2);
        uint32_t a = 0;
        for (uint32_t g = 0; g < select_len; ++g) {
            if (v[g] != kPad) {
                group_of[a++] = static_cast<uint16_t>(g);
            }
        }
        return a;
    }
    uint32_t a = 0;
    for (uint32_t s = 0; s < select_len; ++s) {
        if ((v[s] & 0x7FFFU) != 0) {
            v[a++] = static_cast<uint16_t>(s);
        }
    }
    return a;
}

inline uint32_t first_item(uint32_t u, uint32_t core) {
    return (core + num_cores - ((u * nt) % num_cores)) % num_cores;
}
inline uint32_t item_count(uint32_t first) { return first < nt ? ((nt - 1 - first) / num_cores) + 1 : 0; }

template <typename A>
inline void read_w(const A& w, CircularBuffer& wb, uint32_t first_page) {
    wb.reserve_back(kb);
    const uint32_t base = wb.get_write_ptr();
    for (uint32_t k = 0; k < kb; ++k) {
        noc_async_read(w.get_noc_addr(first_page + k), base + (k * page_bytes), page_bytes);
    }
    noc_async_read_barrier();
    wb.push_back(kb);
}

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sel_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t core = get_arg_val<uint32_t>(arg++);
    const uint32_t sender = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_x = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_y = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(arg++);

    const auto w = TensorAccessor(w_args, w_addr, page_bytes);
    const auto x = TensorAccessor(x_args, x_addr, x_tile);
    const auto sel = TensorAccessor(sel_args, sel_addr, select_bytes);
    CircularBuffer wb(cb_w);
    CircularBuffer xb(cb_x);

    const uint32_t scratch = (get_write_ptr(cb_sel) + 63) & ~63U;
    const uint32_t units = load_units(sel, scratch);
    volatile tt_l1_ptr uint16_t* slot_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    volatile tt_l1_ptr uint16_t* group_of = slot_of + (select_bytes / 2);

    cb_reserve_back(cb_count, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_count)) = units;
    cb_push_back(cb_count, 1);

    constexpr uint32_t block_tiles = mt * kb;

    if constexpr (group_parallel != 0) {
        const uint32_t total = units * nt;
        const uint32_t base = total / num_cores;
        const uint32_t rem = total % num_cores;
        const uint32_t start = (core * base) + (core < rem ? core : rem);
        const uint32_t end = start + base + (core < rem ? 1U : 0U);
        uint32_t g = start;
        while (g < end) {
            const uint32_t u = g / nt;
            const uint32_t c0 = g % nt;
            uint32_t span = nt - c0;
            if (span > end - g) {
                span = end - g;
            }
            if constexpr (nb > 1) {
                if (span > max_part_cols) {
                    span = max_part_cols;
                }
            }
            const uint32_t grp = grouped != 0 ? group_of[u] : 0;
            const uint32_t slot = grouped != 0 ? slot_of[grp] : slot_of[u];
            const uint32_t xr = grouped != 0 ? grp * mt : slot;
            const uint32_t slot_base = slot * slot_pages;
            for (uint32_t b = 0; b < nb; ++b) {
                xb.reserve_back(block_tiles);
                const uint32_t dst = xb.get_write_ptr();
                for (uint32_t m = 0; m < mt; ++m) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc_async_read(
                            x.get_noc_addr(((xr + m) * kt) + (b * kb) + k), dst + (((m * kb) + k) * x_tile), x_tile);
                    }
                }
                noc_async_read_barrier();
                xb.push_back(block_tiles);
                const uint32_t block_off = b * kb;
                for (uint32_t i = 0; i < span; ++i) {
                    read_w(w, wb, slot_base + ((c0 + i) * kt) + block_off);
                }
            }
            g += span;
        }
        return;
    }

    const uint32_t ready_addr = get_semaphore(sem_ready);
    const uint32_t valid_addr = get_semaphore(sem_valid);
    const uint32_t one_addr = get_semaphore(sem_one);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
    *one = 1;
    const uint64_t sender_ready = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);

    if constexpr (shared) {
        if (units > 0) {
            xb.reserve_back(block_tiles);
            const uint32_t dst = xb.get_write_ptr();
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(sender_ready, 1);
            bool x_pushed = false;
            if (sender != 0) {
                noc_semaphore_wait(ready, num_cores);
                noc_semaphore_set(ready, 0);
                for (uint32_t m = 0; m < mt; ++m) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc_async_read(x.get_noc_addr((m * kt) + k), dst + (((m * kb) + k) * x_tile), x_tile);
                    }
                }
                noc_async_read_barrier();
                const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                noc_async_write_multicast_loopback_src(dst, mc_dst, block_tiles * x_tile, num_cores, true);
                noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, num_cores);
                noc_async_write_barrier();
                noc_semaphore_wait(valid, 1);
                xb.push_back(block_tiles);
                x_pushed = true;
            }
            constexpr uint32_t item_step = num_cores * kt;
            for (uint32_t u = 0; u < units; ++u) {
                const uint32_t g = grouped != 0 ? group_of[u] : 0;
                const uint32_t slot = grouped != 0 ? slot_of[g] : slot_of[u];
                const uint32_t first = first_item(u, core);
                const uint32_t n_items = item_count(first);
                const uint32_t page0 = (slot * slot_pages) + (first * kt);
                for (uint32_t i = 0; i < n_items; ++i) {
                    read_w(w, wb, page0 + (i * item_step));
                    if (!x_pushed) {
                        noc_semaphore_wait(valid, 1);
                        xb.push_back(block_tiles);
                        x_pushed = true;
                    }
                }
            }
            if (!x_pushed) {
                noc_semaphore_wait(valid, 1);
                xb.push_back(block_tiles);
            }
        }
        return;
    }

    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t g = grouped != 0 ? group_of[u] : 0;
        const uint32_t slot = grouped != 0 ? slot_of[g] : slot_of[u];
        const uint32_t xr = x_shared != 0 ? 0 : (grouped != 0 ? g * mt : slot);
        const uint32_t first = first_item(u, core);
        const uint32_t n_items = item_count(first);
        const uint32_t page0 = (slot * slot_pages) + (first * kt);
        constexpr uint32_t item_step = num_cores * kt;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t block_page = page0 + (b * kb);
            uint32_t i0 = 0;
            if (n_items > 0) {
                read_w(w, wb, block_page);
                i0 = 1;
            }
            xb.reserve_back(block_tiles);
            const uint32_t dst = xb.get_write_ptr();
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(sender_ready, 1);
            if (sender != 0) {
                noc_semaphore_wait(ready, num_cores);
                noc_semaphore_set(ready, 0);
                for (uint32_t m = 0; m < mt; ++m) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc_async_read(
                            x.get_noc_addr(((xr + m) * kt) + (b * kb) + k), dst + (((m * kb) + k) * x_tile), x_tile);
                    }
                }
                noc_async_read_barrier();
                const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                noc_async_write_multicast_loopback_src(dst, mc_dst, block_tiles * x_tile, num_cores, true);
                noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, num_cores);
                noc_async_write_barrier();
            }
            noc_semaphore_wait(valid, 1);
            xb.push_back(block_tiles);
            for (uint32_t i = i0; i < n_items; ++i) {
                read_w(w, wb, block_page + (i * item_step));
            }
        }
    }
}
