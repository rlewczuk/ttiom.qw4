// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC_0) reader/coordinator kernel for route_prefill.
// Phase 1: all C cores x 2 RISCs perform exact top-8 routing and picks_out writes.
// Phase 2: S in {1, 2, 4, 8} cores x 2 RISCs perform parallel histogram, prefix sum, and scatter.
// Expects route_prefill_common.cpp prepended.

void kernel_main() {
    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t tr_begin = get_arg_val<uint32_t>(1);
    const uint32_t tr_end = get_arg_val<uint32_t>(2);
    const uint32_t merge_x = get_arg_val<uint32_t>(3);
    const uint32_t merge_y = get_arg_val<uint32_t>(4);

    const uint32_t probs_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t smap_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t elig_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t picks_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t slot_counts_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t slot_offsets_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t gather_rows_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t gather_weights_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t target_planes_addr = get_common_arg_val<uint32_t>(9);
    const uint32_t layer = get_common_arg_val<uint32_t>(10);

    constexpr uint32_t cb_worker = get_compile_time_arg_val(0);
    constexpr uint32_t cb_merge = get_compile_time_arg_val(1);
    constexpr uint32_t align = get_compile_time_arg_val(2);
    constexpr uint32_t rows = get_compile_time_arg_val(3);
    constexpr uint32_t num_cores = get_compile_time_arg_val(4);
    constexpr uint32_t num_p2_cores = get_compile_time_arg_val(5);
    constexpr uint32_t live_read_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t sem_merge_id = get_compile_time_arg_val(7);
    constexpr uint32_t sem_tile_ready_id = get_compile_time_arg_val(8);
    constexpr uint32_t sem_tile_done_id = get_compile_time_arg_val(9);
    constexpr uint32_t sem_p2_go_id = get_compile_time_arg_val(10);
    constexpr uint32_t sem_p2_done_id = get_compile_time_arg_val(11);
    constexpr uint32_t sem_p2_peer_id = get_compile_time_arg_val(12);
    // Compile-time args 13..20: packed (phys_x << 16) | phys_y for Phase-2 cores 0..7.

    constexpr auto probs_args = TensorAccessorArgs<21>();
    constexpr auto live_args = TensorAccessorArgs<probs_args.next_compile_time_args_offset()>();
    constexpr auto smap_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr auto elig_args = TensorAccessorArgs<smap_args.next_compile_time_args_offset()>();
    constexpr auto picks_args = TensorAccessorArgs<elig_args.next_compile_time_args_offset()>();
    constexpr auto slot_counts_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset()>();
    constexpr auto slot_offsets_args = TensorAccessorArgs<slot_counts_args.next_compile_time_args_offset()>();
    constexpr auto gather_rows_args = TensorAccessorArgs<slot_offsets_args.next_compile_time_args_offset()>();
    constexpr auto gather_weights_args = TensorAccessorArgs<gather_rows_args.next_compile_time_args_offset()>();
    constexpr auto target_planes_args = TensorAccessorArgs<gather_weights_args.next_compile_time_args_offset()>();

    const auto probs = TensorAccessor(probs_args, probs_addr);
    const auto live = TensorAccessor(live_args, live_addr);
    const auto smap = TensorAccessor(smap_args, smap_addr);
    const auto elig = TensorAccessor(elig_args, elig_addr);
    const auto picks = TensorAccessor(picks_args, picks_addr);

    const WorkerLayout wl = compute_worker_layout(get_write_ptr(cb_worker), align);
    const MergeLayout ml = compute_merge_layout(get_write_ptr(cb_merge), rows, align);

    const uint32_t sem_merge_addr = get_semaphore(sem_merge_id);
    const uint32_t sem_p2_peer_addr = get_semaphore(sem_p2_peer_id);
    auto* sem_merge = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_merge_addr);
    auto* sem_tile_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tile_ready_id));
    auto* sem_tile_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tile_done_id));
    auto* sem_p2_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p2_go_id));
    auto* sem_p2_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p2_done_id));
    auto* sem_p2_peer = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p2_peer_addr);

    // 1. Read eligibility[layer], live_rows[0], and slot_map[layer] in one batch.
    const uint32_t elig_byte = layer * 4U;
    const uint32_t elig_slice = elig_byte & ~(align - 1U);
    noc_async_read(elig.get_noc_addr(0, elig_slice), wl.elig, align);
    noc_async_read(live.get_noc_addr(0), wl.live, live_read_bytes);
    noc_async_read(smap.get_noc_addr(layer), wl.smap, 512U);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const auto* elig_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wl.elig);
    auto* live_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wl.live);
    const uint32_t elig_val = elig_ptr[(elig_byte - elig_slice) >> 2U];
    const uint32_t m_live = live_ptr[0];
    const uint32_t m_live_eff = (elig_val != 0U && m_live >= 1U && m_live <= rows) ? m_live : 0U;

    live_ptr[0] = m_live_eff;
    asm volatile("fence" ::: "memory");
    noc_semaphore_set(sem_tile_ready, 1U);

    if (m_live_eff == 0U) {
        noc_semaphore_wait(sem_tile_done, 1U);
        noc_semaphore_set(sem_tile_ready, 0U);
        noc_semaphore_set(sem_tile_done, 0U);
        return;
    }

    // 2. Phase 1: parallel top-8 routing over assigned tile-rows (BRISC rows 0..15, NCRISC rows 16..31).
    uint32_t step = 1U;
    for (uint32_t tr = tr_begin; tr < tr_end; ++tr) {
        const uint32_t r_tile_base = tr * 32U;
        if (r_tile_base >= m_live_eff) {
            break;
        }
        const uint32_t tile_base = tr * 8U;
        for (uint32_t t = 0U; t < 8U; ++t) {
            noc_async_read(probs.get_noc_addr(tile_base + t), wl.probs + t * 4096U, 4096U);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        ++step;
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(sem_tile_ready, step);

        const uint32_t brisc_end = (r_tile_base + 16U <= m_live_eff) ? 16U : (m_live_eff - r_tile_base);
        const uint32_t dst_rows_base = (cid == 0U) ? (ml.rows_buf + r_tile_base * 48U) : wl.local_rows;
        for (uint32_t r_loc = 0U; r_loc < brisc_end; ++r_loc) {
            route_prefill_row(wl.probs, r_loc, wl.smap, wl.picks + r_loc * 64U, dst_rows_base + r_loc * 48U);
        }

        asm volatile("fence" ::: "memory");
        const uint32_t picks_row_base = layer * rows + r_tile_base;
        for (uint32_t r_loc = 0U; r_loc < brisc_end; ++r_loc) {
            noc_async_write(wl.picks + r_loc * 64U, picks.get_noc_addr(picks_row_base + r_loc), 64U);
        }
        if (cid != 0U) {
            noc_async_write(wl.local_rows, get_noc_addr(merge_x, merge_y, ml.rows_buf + r_tile_base * 48U), 768U);
        }
        noc_async_write_barrier();
        noc_semaphore_wait(sem_tile_done, step);
    }

    if (step == 1U) {
        noc_semaphore_wait(sem_tile_done, 1U);
    }

    if (cid >= num_p2_cores) {
        noc_semaphore_set(sem_tile_ready, 0U);
        noc_semaphore_set(sem_tile_done, 0U);
        noc_semaphore_inc(get_noc_addr(merge_x, merge_y, sem_merge_addr), 1U);
        noc_async_atomic_barrier();
        return;
    }

    // 3. Phase 2.0: gather all Phase-1 rows on Core 0 and broadcast rows_buf to Phase-2 peers 1..S-1.
    constexpr uint32_t p2_xy[8] = {
        get_compile_time_arg_val(13),
        get_compile_time_arg_val(14),
        get_compile_time_arg_val(15),
        get_compile_time_arg_val(16),
        get_compile_time_arg_val(17),
        get_compile_time_arg_val(18),
        get_compile_time_arg_val(19),
        get_compile_time_arg_val(20),
    };

    if (cid == 0U) {
        if (num_cores > 1U) {
            noc_semaphore_wait(sem_merge, num_cores - 1U);
            noc_semaphore_set(sem_merge, 0U);
        }
        invalidate_l1_cache();

        if constexpr (num_p2_cores > 1U) {
            // Core 0 BRISC (NOC_0) sends rows_buf to peers 1..(S/2); NCRISC (NOC_1) sends to (S/2+1)..(S-1).
            asm volatile("fence" ::: "memory");
            noc_semaphore_set(sem_p2_go, 1U);
            const uint32_t rows_bytes = align_up_pow2(m_live_eff * 48U, align);
            constexpr uint32_t brisc_peer_end = (num_p2_cores / 2U) + 1U;
            for (uint32_t p = 1U; p < brisc_peer_end; ++p) {
                const uint32_t px = p2_xy[p] >> 16U;
                const uint32_t py = p2_xy[p] & 0xFFFFU;
                noc_async_write(ml.rows_buf, get_noc_addr(px, py, ml.rows_buf), rows_bytes);
            }
            noc_async_write_barrier();
            for (uint32_t p = 1U; p < brisc_peer_end; ++p) {
                const uint32_t px = p2_xy[p] >> 16U;
                const uint32_t py = p2_xy[p] & 0xFFFFU;
                noc_semaphore_inc(get_noc_addr(px, py, sem_p2_peer_addr), 1U);
            }
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_p2_done, 1U);
        }
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(sem_p2_go, 2U);
    } else {
        noc_semaphore_inc(get_noc_addr(merge_x, merge_y, sem_merge_addr), 1U);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem_p2_peer, 1U);
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(sem_p2_go, 2U);
    }

    // 4. Phase 2a: parallel histogram on Cores 0..S-1 (2*S RISCs).
    const uint32_t r_core_begin = (m_live_eff * cid) / num_p2_cores;
    const uint32_t r_core_end = (m_live_eff * (cid + 1U)) / num_p2_cores;
    const uint32_t r_mid = (r_core_begin + r_core_end) >> 1U;
    histogram_rows(ml.rows_buf, r_core_begin, r_mid, ml.cnt_a);

    noc_semaphore_wait(sem_p2_done, 2U);
    invalidate_l1_cache();

    auto* cnt_a = reinterpret_cast<uint32_t*>(ml.cnt_a);
    const auto* cnt_b = reinterpret_cast<const uint32_t*>(ml.cnt_b);
    for (uint32_t s = 0U; s < 256U; ++s) {
        cnt_a[s] += cnt_b[s];
    }

    // 5. Phase 2b: Core 0 reduces S histograms, computes prefix sum, writes slot_counts/slot_offsets to DRAM,
    //    and broadcasts slot_offsets to peers 1..S-1.
    if (cid != 0U) {
        asm volatile("fence" ::: "memory");
        noc_async_write(ml.cnt_a, get_noc_addr(merge_x, merge_y, ml.cnt_peers + (cid - 1U) * ml.cnt_stride), 256U * 4U);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(merge_x, merge_y, sem_merge_addr), 1U);
        noc_async_atomic_barrier();

        noc_semaphore_wait(sem_p2_peer, 2U);
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(sem_p2_go, 3U);
    } else {
        if constexpr (num_p2_cores > 1U) {
            noc_semaphore_wait(sem_merge, num_p2_cores - 1U);
            noc_semaphore_set(sem_merge, 0U);
            invalidate_l1_cache();
        }

        auto* sc = reinterpret_cast<uint32_t*>(ml.slot_counts);
        auto* so = reinterpret_cast<uint32_t*>(ml.slot_offsets);
        uint32_t running = 0U;
        for (uint32_t s = 0U; s < 256U; ++s) {
            uint32_t c = cnt_a[s];
            for (uint32_t p = 1U; p < num_p2_cores; ++p) {
                const auto* peer_cnt = reinterpret_cast<const uint32_t*>(ml.cnt_peers + (p - 1U) * ml.cnt_stride);
                c += peer_cnt[s];
            }
            sc[s] = c;
            so[s] = running;
            running += c;
        }
        so[256U] = running;

        const auto slot_counts_acc = TensorAccessor(slot_counts_args, slot_counts_addr);
        const auto slot_offsets_acc = TensorAccessor(slot_offsets_args, slot_offsets_addr);
        asm volatile("fence" ::: "memory");
        noc_async_write(ml.slot_counts, slot_counts_acc.get_noc_addr(0), 256U * 4U);
        noc_async_write(ml.slot_offsets, slot_offsets_acc.get_noc_addr(0), 257U * 4U);
        if constexpr (num_p2_cores > 1U) {
            const uint32_t so_bytes = align_up_pow2(257U * 4U, align);
            for (uint32_t p = 1U; p < num_p2_cores; ++p) {
                const uint32_t px = p2_xy[p] >> 16U;
                const uint32_t py = p2_xy[p] & 0xFFFFU;
                noc_async_write(ml.slot_offsets, get_noc_addr(px, py, ml.slot_offsets), so_bytes);
            }
            noc_async_write_barrier();
            for (uint32_t p = 1U; p < num_p2_cores; ++p) {
                const uint32_t px = p2_xy[p] >> 16U;
                const uint32_t py = p2_xy[p] & 0xFFFFU;
                noc_semaphore_inc(get_noc_addr(px, py, sem_p2_peer_addr), 1U);
            }
            noc_async_atomic_barrier();
        }
        noc_semaphore_set(sem_p2_go, 3U);
    }

    // 6. Phase 2c: parallel scatter on Cores 0..S-1 (BRISC owns [lo_b, hi_b), NCRISC owns [hi_b, hi_n)).
    constexpr uint32_t slots_per_core = 256U / num_p2_cores;
    constexpr uint32_t slots_per_risc = slots_per_core / 2U;
    const uint32_t lo_b = cid * slots_per_core;
    const uint32_t hi_n = lo_b + slots_per_core;

    scatter_slot_range<slots_per_risc>(ml, rows, m_live_eff, lo_b);

    noc_semaphore_wait(sem_p2_done, 3U);
    invalidate_l1_cache();

    // 7. Phase 2d: peers send their scattered slices to Core 0; Core 0 writes 64 B-aligned DRAM bursts.
    const auto* so = reinterpret_cast<const uint32_t*>(ml.slot_offsets);
    if (cid != 0U) {
        const uint32_t off_elems = so[lo_b];
        const uint32_t cnt_elems = so[hi_n] - off_elems;
        if (cnt_elems > 0U) {
            const uint32_t byte_off = off_elems * 4U;
            const uint32_t byte_len = cnt_elems * 4U;
            asm volatile("fence" ::: "memory");
            noc_async_write(
                ml.gather_rows + byte_off, get_noc_addr(merge_x, merge_y, ml.gather_rows + byte_off), byte_len);
            noc_async_write(
                ml.gather_weights + byte_off, get_noc_addr(merge_x, merge_y, ml.gather_weights + byte_off), byte_len);
            noc_async_write(
                ml.target_planes + byte_off, get_noc_addr(merge_x, merge_y, ml.target_planes + byte_off), byte_len);
            noc_async_write_barrier();
        }
        noc_semaphore_set(sem_tile_ready, 0U);
        noc_semaphore_set(sem_tile_done, 0U);
        noc_semaphore_set(sem_p2_go, 0U);
        noc_semaphore_set(sem_p2_done, 0U);
        noc_semaphore_set(sem_p2_peer, 0U);
        noc_semaphore_inc(get_noc_addr(merge_x, merge_y, sem_merge_addr), 1U);
        noc_async_atomic_barrier();
        return;
    }

    if constexpr (num_p2_cores > 1U) {
        noc_semaphore_wait(sem_merge, num_p2_cores - 1U);
        noc_semaphore_set(sem_merge, 0U);
        invalidate_l1_cache();
    }

    const auto gather_rows_acc = TensorAccessor(gather_rows_args, gather_rows_addr);
    const auto gather_weights_acc = TensorAccessor(gather_weights_args, gather_weights_addr);
    const auto target_planes_acc = TensorAccessor(target_planes_args, target_planes_addr);
    const uint32_t burst_bytes = align_up_pow2(m_live_eff * 32U, align);
    asm volatile("fence" ::: "memory");
    noc_async_write(ml.gather_rows, gather_rows_acc.get_noc_addr(0), burst_bytes);
    noc_async_write(ml.gather_weights, gather_weights_acc.get_noc_addr(0), burst_bytes);
    noc_async_write(ml.target_planes, target_planes_acc.get_noc_addr(0), burst_bytes);
    noc_async_write_barrier();

    noc_semaphore_set(sem_tile_ready, 0U);
    noc_semaphore_set(sem_tile_done, 0U);
    noc_semaphore_set(sem_p2_go, 0U);
    noc_semaphore_set(sem_p2_done, 0U);
    noc_semaphore_set(sem_p2_peer, 0U);
}
