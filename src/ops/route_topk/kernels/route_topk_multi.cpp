// SPDX-License-Identifier: Apache-2.0
//
// Multi-core BRISC exact 2..16-row top-8 routing kernel (m_live_cap cores, one row per core):
// 1. Every core reads eligibility[layer] and live_rows[0] in parallel; exits with zero writes and
//    zero semaphore traffic if elig == 0, m_live == 0, m_live > m_live_cap, or cid >= m_live.
// 2. Active core cid reads row cid (rows 0..15 sit in faces 0 & 1 of probs tiles 0..7) and
//    slot_map[layer], computes exact top-8/renorm/slots via route_top8_row, and writes 64 B
//    picks_out[layer][cid].
// 3. When has_b_tables == 1, workers cid in [1, m_live) gather their 64 B records to core 0's
//    merge_l1 + cid * 64 and signal sem_merge. Core 0 builds the strictly ascending distinct-slot
//    union U (clamped to G), writes padded b_tables->idx, zeroes b_tables->group_weights
//    ([0, m_live_cap) or all 32 rows when clear_unused_rows != 0), and scatters per-row weights.
// Expects route_topk_common.cpp prepended.

void kernel_main() {
    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t merge_x = get_arg_val<uint32_t>(1);
    const uint32_t merge_y = get_arg_val<uint32_t>(2);

    const uint32_t probs_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t smap_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t elig_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t picks_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t gw_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t layer = get_common_arg_val<uint32_t>(7);
    const uint32_t pad_with_last = get_common_arg_val<uint32_t>(8);
    const uint32_t clear_unused_rows = get_common_arg_val<uint32_t>(9);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);
    constexpr uint32_t m_live_cap = get_compile_time_arg_val(2);
    constexpr uint32_t has_b_tables = get_compile_time_arg_val(3);
    constexpr uint32_t groups = get_compile_time_arg_val(4);
    constexpr uint32_t live_read_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t sem_merge_id = get_compile_time_arg_val(6);

    constexpr auto probs_args = TensorAccessorArgs<7>();
    constexpr auto live_args = TensorAccessorArgs<probs_args.next_compile_time_args_offset()>();
    constexpr auto smap_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr auto elig_args = TensorAccessorArgs<smap_args.next_compile_time_args_offset()>();
    constexpr auto picks_args = TensorAccessorArgs<elig_args.next_compile_time_args_offset()>();

    const auto probs = TensorAccessor(probs_args, probs_addr);
    const auto live = TensorAccessor(live_args, live_addr);
    const auto smap = TensorAccessor(smap_args, smap_addr);
    const auto elig = TensorAccessor(elig_args, elig_addr);
    const auto picks = TensorAccessor(picks_args, picks_addr);

    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t base = (scratch_cb.get_write_ptr() + align - 1U) & ~(align - 1U);
    const uint32_t elig_l1 = base;
    const uint32_t live_l1 = elig_l1 + align;
    const uint32_t probs_l1 = live_l1 + align;
    const uint32_t smap_l1 = probs_l1 + 1024U;
    const uint32_t merge_l1 = smap_l1 + 512U;
    const uint32_t picks_l1 = (has_b_tables != 0U) ? (merge_l1 + cid * 64U) : merge_l1;

    // 1. Gate first: every core reads eligibility[layer] and live_rows[0] identically before branching.
    const uint32_t elig_byte = layer * 4U;
    const uint32_t elig_slice = elig_byte & ~(align - 1U);
    noc_async_read(elig.get_noc_addr(0, elig_slice), elig_l1, align);
    noc_async_read(live.get_noc_addr(0), live_l1, live_read_bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const auto* elig_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(elig_l1);
    const auto* live_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_l1);
    const uint32_t elig_val = elig_ptr[(elig_byte - elig_slice) >> 2U];
    const uint32_t m_live = live_ptr[0];
    if (elig_val == 0U || m_live == 0U || m_live > m_live_cap || cid >= m_live) {
        return;
    }

    // 2. Burst-read row cid (0..15 -> face 0 at cid * 64, face 1 at 1024 + cid * 64) + slot_map[layer] (512 B).
    const uint32_t at = cid * 64U;
    for (uint32_t t = 0U; t < 8U; ++t) {
        const uint64_t tile = probs.get_noc_addr(t);
        noc_async_read(tile + at, probs_l1 + t * 128U, 64U);
        noc_async_read(tile + at + 1024U, probs_l1 + t * 128U + 64U, 64U);
    }
    noc_async_read(smap.get_noc_addr(layer), smap_l1, 512U);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // 3. Exact top-8 selection, renormalization, slot translation, and 64 B picks_out packing.
    uint16_t top_slot[8];
    uint32_t w_bits[8];
    route_top8_row(probs_l1, smap_l1, picks_l1, top_slot, w_bits);

    asm volatile("fence" ::: "memory");
    noc_async_write(picks_l1, picks.get_noc_addr(layer * m_live_cap + cid), 64U);

    if constexpr (has_b_tables == 0U) {
        noc_async_write_barrier();
    } else {
        const uint32_t sem_merge_addr = get_semaphore(sem_merge_id);
        if (cid != 0U) {
            // Overlap picks_out DRAM write with L1 gather to core 0's merge_l1 + cid * 64.
            noc_async_write(picks_l1, get_noc_addr(merge_x, merge_y, picks_l1), 64U);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(merge_x, merge_y, sem_merge_addr), 1U);
            noc_async_atomic_barrier();
            return;
        }

        if (m_live > 1U) {
            auto* sem_merge = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_merge_addr);
            noc_semaphore_wait(sem_merge, m_live - 1U);
            noc_semaphore_set(sem_merge, 0U);
            invalidate_l1_cache();
        }

        constexpr uint32_t merge_bytes = (m_live_cap * 64U + align - 1U) & ~(align - 1U);
        constexpr uint32_t idx_bytes = (256U + align - 1U) & ~(align - 1U);
        constexpr uint32_t u_bytes = (256U + align - 1U) & ~(align - 1U);
        constexpr uint32_t map_bytes = (256U + align - 1U) & ~(align - 1U);
        constexpr uint32_t pick_g_bytes = (128U + align - 1U) & ~(align - 1U);
        constexpr uint32_t wrows_bytes = (m_live_cap * 8U * 64U + align - 1U) & ~(align - 1U);
        const uint32_t idx_l1 = merge_l1 + merge_bytes;
        const uint32_t u_l1 = idx_l1 + idx_bytes;
        const uint32_t map_l1 = u_l1 + u_bytes;
        const uint32_t pick_g_l1 = map_l1 + map_bytes;
        const uint32_t wrows_l1 = pick_g_l1 + pick_g_bytes;
        const uint32_t ztile_l1 = wrows_l1 + wrows_bytes;

        // 4. Build strictly ascending distinct-slot union U across all m_live rows (clamped to G).
        uint32_t seen[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
        bool all_lt_256 = true;
        for (uint32_t r = 0U; r < m_live; ++r) {
            const auto* row_slots = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(merge_l1 + r * 64U + 16U);
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint16_t s = row_slots[j];
                if (s < 256U) {
                    seen[s >> 5U] |= (1U << (s & 31U));
                } else {
                    all_lt_256 = false;
                }
            }
        }

        auto* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);
        auto* map_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(map_l1);
        auto* u_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(u_l1);
        uint32_t n_out = 0U;
        if (all_lt_256) {
            for (uint32_t w = 0U; w < 8U; ++w) {
                uint32_t mask = seen[w];
                while (mask != 0U) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
                    const uint32_t s = (w << 5U) | bit;
                    mask &= (mask - 1U);
                    if (n_out < groups) {
                        idx_ptr[n_out] = static_cast<uint16_t>(s);
                        map_ptr[s] = static_cast<uint8_t>(n_out);
                        ++n_out;
                    } else {
                        map_ptr[s] = 0xFFU;
                    }
                }
            }
        } else {
            uint32_t n_u = 0U;
            for (uint32_t r = 0U; r < m_live; ++r) {
                const auto* row_slots = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(merge_l1 + r * 64U + 16U);
                for (uint32_t j = 0U; j < 8U; ++j) {
                    const uint16_t s = row_slots[j];
                    uint32_t lo = 0U;
                    uint32_t hi = n_u;
                    while (lo < hi) {
                        const uint32_t mid = (lo + hi) >> 1U;
                        if (u_ptr[mid] < s) {
                            lo = mid + 1U;
                        } else {
                            hi = mid;
                        }
                    }
                    if (lo == n_u || u_ptr[lo] != s) {
                        for (uint32_t k = n_u; k > lo; --k) {
                            u_ptr[k] = u_ptr[k - 1U];
                        }
                        u_ptr[lo] = s;
                        ++n_u;
                    }
                }
            }
            n_out = (n_u < groups) ? n_u : groups;
            for (uint32_t g = 0U; g < n_out; ++g) {
                idx_ptr[g] = u_ptr[g];
            }
        }

        const uint16_t pad_val = (pad_with_last != 0U) ? idx_ptr[n_out - 1U] : uint16_t{0xFFFFU};
        for (uint32_t g = n_out; g < groups; ++g) {
            idx_ptr[g] = pad_val;
        }

        // 5. Write b_tables->idx and zero-pass group_weights tiles while populating wrows_l1 in L1.
        const uint32_t zero_bytes = (clear_unused_rows != 0U) ? 4096U : (m_live_cap * 64U);
        const uint32_t zero_words = zero_bytes >> 2U;
        auto* ztile_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ztile_l1);
        for (uint32_t c = 0U; c < zero_words; ++c) {
            ztile_ptr[c] = 0U;
        }

        constexpr auto idx_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset()>();
        constexpr auto gw_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
        const auto idx = TensorAccessor(idx_args, idx_addr);
        const auto gw = TensorAccessor(gw_args, gw_addr);

        asm volatile("fence" ::: "memory");
        noc_async_write(idx_l1, idx.get_noc_addr(0), groups * 2U);
        for (uint32_t g = 0U; g < groups; ++g) {
            noc_async_write(ztile_l1, gw.get_noc_addr(g), zero_bytes);
        }

        auto* pick_g_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(pick_g_l1);
        for (uint32_t r = 0U; r < m_live; ++r) {
            const auto* row_slots = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(merge_l1 + r * 64U + 16U);
            const auto* row_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(merge_l1 + r * 64U + 32U);
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t p = r * 8U + j;
                const uint16_t s = row_slots[j];
                uint8_t g = 0xFFU;
                if (all_lt_256) {
                    g = map_ptr[s];
                } else {
                    uint32_t lo = 0U;
                    uint32_t hi = n_out;
                    while (lo < hi) {
                        const uint32_t mid = (lo + hi) >> 1U;
                        if (u_ptr[mid] < s) {
                            lo = mid + 1U;
                        } else {
                            hi = mid;
                        }
                    }
                    if (lo < n_out && u_ptr[lo] == s) {
                        g = static_cast<uint8_t>(lo);
                    }
                }
                pick_g_ptr[p] = g;
                if (g != 0xFFU) {
                    auto* row_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrows_l1 + p * 64U);
                    row_ptr[0] = row_w[j];
                    for (uint32_t c = 1U; c < 16U; ++c) {
                        row_ptr[c] = 0U;
                    }
                }
            }
        }

        // Wait for zero-pass DRAM writes before scattering non-zero weights into the same tiles.
        asm volatile("fence" ::: "memory");
        noc_async_write_barrier();

        for (uint32_t r = 0U; r < m_live; ++r) {
            const uint32_t row_off = r * 64U;
            for (uint32_t j = 0U; j < 8U; ++j) {
                const uint32_t p = r * 8U + j;
                const uint8_t g = pick_g_ptr[p];
                if (g != 0xFFU) {
                    noc_async_write(wrows_l1 + p * 64U, gw.get_noc_addr(g) + row_off, 64U);
                }
            }
        }
        noc_async_write_barrier();
    }
}
