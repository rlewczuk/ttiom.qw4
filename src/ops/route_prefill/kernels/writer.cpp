// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC_1) worker kernel for route_prefill.
// Expects route_prefill_common.cpp prepended.

void kernel_main() {
    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t tr_begin = get_arg_val<uint32_t>(1);
    const uint32_t tr_end = get_arg_val<uint32_t>(2);
    const uint32_t merge_x = get_arg_val<uint32_t>(3);
    const uint32_t merge_y = get_arg_val<uint32_t>(4);

    const uint32_t picks_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t layer = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_worker = get_compile_time_arg_val(0);
    constexpr uint32_t cb_merge = get_compile_time_arg_val(1);
    constexpr uint32_t align = get_compile_time_arg_val(2);
    constexpr uint32_t rows = get_compile_time_arg_val(3);
    constexpr uint32_t num_p2_cores = get_compile_time_arg_val(4);
    constexpr uint32_t sem_tile_ready_id = get_compile_time_arg_val(5);
    constexpr uint32_t sem_tile_done_id = get_compile_time_arg_val(6);
    constexpr uint32_t sem_p2_go_id = get_compile_time_arg_val(7);
    constexpr uint32_t sem_p2_done_id = get_compile_time_arg_val(8);
    constexpr uint32_t sem_p2_peer_id = get_compile_time_arg_val(9);
    // Compile-time args 10..17: packed (phys_x << 16) | phys_y for Phase-2 cores 0..7.

    constexpr auto picks_args = TensorAccessorArgs<18>();
    const auto picks = TensorAccessor(picks_args, picks_addr);

    const WorkerLayout wl = compute_worker_layout(get_write_ptr(cb_worker), align);
    const MergeLayout ml = compute_merge_layout(get_write_ptr(cb_merge), rows, align);

    const uint32_t sem_p2_peer_addr = get_semaphore(sem_p2_peer_id);
    auto* sem_tile_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tile_ready_id));
    auto* sem_tile_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_tile_done_id));
    auto* sem_p2_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p2_go_id));
    auto* sem_p2_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p2_done_id));

    // 1. Wait for BRISC's eligibility / m_live_eff broadcast and ack step 1.
    noc_semaphore_wait(sem_tile_ready, 1U);
    invalidate_l1_cache();
    const auto* live_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wl.live);
    const uint32_t m_live_eff = live_ptr[0];
    asm volatile("fence" ::: "memory");
    noc_semaphore_set(sem_tile_done, 1U);

    if (m_live_eff == 0U) {
        return;
    }

    // 2. Phase 1: route rows 16..31 of each assigned live tile-row.
    uint32_t step = 1U;
    for (uint32_t tr = tr_begin; tr < tr_end; ++tr) {
        const uint32_t r_tile_base = tr * 32U;
        if (r_tile_base >= m_live_eff) {
            break;
        }
        ++step;
        noc_semaphore_wait(sem_tile_ready, step);
        invalidate_l1_cache();

        if (r_tile_base + 16U < m_live_eff) {
            const uint32_t ncrisc_end = (r_tile_base + 32U <= m_live_eff) ? 32U : (m_live_eff - r_tile_base);
            const uint32_t dst_rows_base = (cid == 0U) ? (ml.rows_buf + r_tile_base * 48U) : wl.local_rows;
            for (uint32_t r_loc = 16U; r_loc < ncrisc_end; ++r_loc) {
                route_prefill_row(wl.probs, r_loc, wl.smap, wl.picks + r_loc * 64U, dst_rows_base + r_loc * 48U);
            }
            asm volatile("fence" ::: "memory");
            const uint32_t picks_row_base = layer * rows + r_tile_base;
            for (uint32_t r_loc = 16U; r_loc < ncrisc_end; ++r_loc) {
                noc_async_write(wl.picks + r_loc * 64U, picks.get_noc_addr(picks_row_base + r_loc), 64U);
            }
            if (cid != 0U) {
                noc_async_write(
                    wl.local_rows + 768U, get_noc_addr(merge_x, merge_y, ml.rows_buf + r_tile_base * 48U + 768U), 768U);
            }
            noc_async_write_barrier();
        }

        asm volatile("fence" ::: "memory");
        noc_semaphore_set(sem_tile_done, step);
    }

    if (cid >= num_p2_cores) {
        return;
    }

    // 3. Core 0 NCRISC helps broadcast rows_buf to peers (S/2 + 1)..(S - 1) over NOC_1.
    if (cid == 0U && num_p2_cores > 1U) {
        constexpr uint32_t p2_xy[8] = {
            get_compile_time_arg_val(10),
            get_compile_time_arg_val(11),
            get_compile_time_arg_val(12),
            get_compile_time_arg_val(13),
            get_compile_time_arg_val(14),
            get_compile_time_arg_val(15),
            get_compile_time_arg_val(16),
            get_compile_time_arg_val(17),
        };
        noc_semaphore_wait(sem_p2_go, 1U);
        invalidate_l1_cache();
        const uint32_t rows_bytes = align_up_pow2(m_live_eff * 48U, align);
        constexpr uint32_t ncrisc_peer_begin = (num_p2_cores / 2U) + 1U;
        for (uint32_t p = ncrisc_peer_begin; p < num_p2_cores; ++p) {
            const uint32_t px = p2_xy[p] >> 16U;
            const uint32_t py = p2_xy[p] & 0xFFFFU;
            noc_async_write(ml.rows_buf, get_noc_addr(px, py, ml.rows_buf), rows_bytes);
        }
        if constexpr (ncrisc_peer_begin < num_p2_cores) {
            noc_async_write_barrier();
            for (uint32_t p = ncrisc_peer_begin; p < num_p2_cores; ++p) {
                const uint32_t px = p2_xy[p] >> 16U;
                const uint32_t py = p2_xy[p] & 0xFFFFU;
                noc_semaphore_inc(get_noc_addr(px, py, sem_p2_peer_addr), 1U);
            }
            noc_async_atomic_barrier();
        }
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(sem_p2_done, 1U);
    }

    // 4. Phase 2a on Cores 0..S-1: NCRISC histograms [r_mid, r_core_end) into cnt_b.
    noc_semaphore_wait(sem_p2_go, 2U);
    invalidate_l1_cache();

    const uint32_t r_core_begin = (m_live_eff * cid) / num_p2_cores;
    const uint32_t r_core_end = (m_live_eff * (cid + 1U)) / num_p2_cores;
    const uint32_t r_mid = (r_core_begin + r_core_end) >> 1U;
    histogram_rows(ml.rows_buf, r_mid, r_core_end, ml.cnt_b);

    asm volatile("fence" ::: "memory");
    noc_semaphore_set(sem_p2_done, 2U);

    // 5. Phase 2c on Cores 0..S-1: NCRISC scatters slots [lo_n, hi_n) in ascending r order.
    noc_semaphore_wait(sem_p2_go, 3U);
    invalidate_l1_cache();

    constexpr uint32_t slots_per_core = 256U / num_p2_cores;
    constexpr uint32_t slots_per_risc = slots_per_core / 2U;
    const uint32_t lo_n = cid * slots_per_core + slots_per_risc;

    scatter_slot_range<slots_per_risc>(ml, rows, m_live_eff, lo_n);

    asm volatile("fence" ::: "memory");
    noc_semaphore_set(sem_p2_done, 3U);
}
