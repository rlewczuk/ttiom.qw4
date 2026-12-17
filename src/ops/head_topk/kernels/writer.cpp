// SPDX-License-Identifier: Apache-2.0
// Adapted from src/ops/gdn_proj/kernels/writer.cpp and src/ops/dense_stream/kernels/nmajor_writer.cpp (Apache-2.0):
// BRISC (NOC_1) activation fanout, overlapped FP32 tile scan (fast-reject top-k + exact argmax, offloaded 3-way to
// adjacent helper core BRISC+NCRISC when > 8 rows are active), optional logits writeback, and row-owned 16-way gather
// merge.
// Shared scan helpers and includes are prepended from scan_common.cpp in head_topk.cpp.

namespace {

constexpr uint32_t kCbIn0 = 0;
constexpr uint32_t kCbRows = 2;
constexpr uint32_t kCbLocal = 3;
constexpr uint32_t kCbMerge = 4;
constexpr uint32_t kCbOut = 16;

}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t M_LIVE = get_compile_time_arg_val(1);
    constexpr uint32_t VOCAB = get_compile_time_arg_val(2);
    constexpr uint32_t TOPK = get_compile_time_arg_val(3);
    constexpr uint32_t HAS_LOGITS = get_compile_time_arg_val(4);
    constexpr uint32_t WRITE_CHUNK = get_compile_time_arg_val(5);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(6);
    constexpr uint32_t LOCAL_REC_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t LOCAL_REC_STRIDE = get_compile_time_arg_val(8);
    constexpr uint32_t OUT_REC_BYTES = get_compile_time_arg_val(9);
    constexpr uint32_t OUT_REC_STRIDE = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_IN0 = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_MERGE = get_compile_time_arg_val(12);
    constexpr uint32_t SEM_HELPER_PROD0 = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_HELPER_PROD1 = get_compile_time_arg_val(14);
    constexpr uint32_t SEM_HELPER_CONS0 = get_compile_time_arg_val(15);
    constexpr uint32_t SEM_HELPER_CONS1 = get_compile_time_arg_val(16);

    constexpr uint32_t IN0_TILE_BYTES = 2048;
    constexpr uint32_t OUT_TILE_BYTES = 4096;
    constexpr uint32_t ROWS_BYTES = kHeadRows * 4U;

    constexpr auto in0_args = TensorAccessorArgs<17>();
    constexpr uint32_t rows_off = in0_args.next_compile_time_args_offset();
    constexpr auto rows_args = TensorAccessorArgs<rows_off>();
    constexpr uint32_t rec_off = rows_args.next_compile_time_args_offset();
    constexpr auto rec_args = TensorAccessorArgs<rec_off>();
    constexpr uint32_t logits_off = rec_args.next_compile_time_args_offset();
    constexpr auto logits_args = TensorAccessorArgs<logits_off>();

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows_addr = get_arg_val<uint32_t>(1);
    const uint32_t rec_addr = get_arg_val<uint32_t>(2);
    const uint32_t logits_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid = get_arg_val<uint32_t>(4);
    const uint32_t helper_x = get_arg_val<uint32_t>(5);
    const uint32_t helper_y = get_arg_val<uint32_t>(6);
    const uint32_t n_dsts = get_arg_val<uint32_t>(7);
    const uint32_t phys_base = 8 + n_dsts * 2;
    const uint32_t chunk_base = phys_base + TOTAL_CORES * 2;

    // 1. Activation x 2-level fanout on NOC_1 (reused from gdn_proj / dense_stream).
    {
        DeviceZoneScopedN("head_topk_in0_fanout");
        cb_reserve_back(kCbIn0, KT);
        const uint32_t cb0_base = get_write_ptr(kCbIn0);
        constexpr uint32_t FACE_BYTES = IN0_TILE_BYTES / 4;
        constexpr uint32_t ROW_BYTES = FACE_BYTES / 16;
        constexpr uint32_t LIVE_BYTES = M_LIVE * ROW_BYTES;
        constexpr uint32_t FACE_STRIDE = (LIVE_BYTES + 63U) & ~63U;
        constexpr uint32_t COMPACT_TILE_BYTES = 2 * FACE_STRIDE;
        constexpr uint32_t XFER_BYTES = (M_LIVE <= 4) ? (KT * COMPACT_TILE_BYTES) : (KT * IN0_TILE_BYTES);
        const uint32_t sem0_addr = get_semaphore(SEM_IN0);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

        if (cid == 0) {
            const auto in0_acc = TensorAccessor(in0_args, in0_addr, IN0_TILE_BYTES);
            if constexpr (M_LIVE <= 4) {
                for (uint32_t k = 0; k < KT; ++k) {
                    const uint64_t tile_noc = in0_acc.get_noc_addr(k);
                    const uint32_t dst = cb0_base + k * COMPACT_TILE_BYTES;
                    noc_async_read(tile_noc, dst, LIVE_BYTES);
                    noc_async_read(tile_noc + FACE_BYTES, dst + FACE_STRIDE, LIVE_BYTES);
                }
            } else {
                for (uint32_t k = 0; k < KT; ++k) {
                    noc_async_read_page(k, in0_acc, cb0_base + k * IN0_TILE_BYTES);
                }
            }
            noc_async_read_barrier();

            for (uint32_t i = 0; i < n_dsts; ++i) {
                const uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                const uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES);
                noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
            }
            if (n_dsts > 0) {
                noc_async_write_barrier();
            }
        } else {
            noc_semaphore_wait_min(sem0, 1);
            noc_semaphore_set(sem0, 0);
            if (n_dsts > 0) {
                for (uint32_t i = 0; i < n_dsts; ++i) {
                    const uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                    const uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                    noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), XFER_BYTES);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                }
                noc_async_write_barrier();
            }
        }

        if constexpr (M_LIVE <= 4) {
            constexpr uint32_t LIVE_WORDS = LIVE_BYTES / 4;
            constexpr uint32_t FACE_STRIDE_W = FACE_STRIDE / 4;
            uint32_t* base = reinterpret_cast<uint32_t*>(cb0_base);
            for (int32_t k = static_cast<int32_t>(KT) - 1; k >= 1; --k) {
                const uint32_t uk = static_cast<uint32_t>(k);
                const uint32_t src_w = uk * (COMPACT_TILE_BYTES / 4);
                const uint32_t dst_f0 = uk * (IN0_TILE_BYTES / 4);
                const uint32_t dst_f1 = dst_f0 + (FACE_BYTES / 4);
                for (uint32_t w = 0; w < LIVE_WORDS; ++w) {
                    base[dst_f0 + w] = base[src_w + w];
                    base[dst_f1 + w] = base[src_w + FACE_STRIDE_W + w];
                }
            }
            constexpr uint32_t F1_W = FACE_BYTES / 4;
            for (uint32_t w = 0; w < LIVE_WORDS; ++w) {
                base[F1_W + w] = base[FACE_STRIDE_W + w];
            }
        }
        cb_push_back(kCbIn0, KT);
    }

    // 2. Read rows table (128 B) into kCbRows and partition active rows (all local if <= 8, else 3-way with helper).
    const uint32_t rows_l1 = get_write_ptr(kCbRows);
    {
        const auto rows_acc = TensorAccessor(rows_args, rows_addr, ROWS_BYTES);
        noc_async_read_page(0, rows_acc, rows_l1);
        noc_async_read_barrier();
    }
    const volatile tt_l1_ptr uint32_t* rows_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rows_l1);

    uint32_t all_active[kHeadRows];
    uint32_t num_active = 0;
    uint32_t active_mask = 0;
    uint8_t row_ai[kHeadRows];
    for (uint32_t r = 0; r < M_LIVE; ++r) {
        if (rows_ptr[r] != kSkipRow) {
            row_ai[r] = static_cast<uint8_t>(num_active);
            all_active[num_active++] = r;
            active_mask |= (1U << r);
        }
    }

    const bool use_helper = (num_active > kHelperThreshold);
    const uint32_t local_base = get_write_ptr(kCbLocal);
    const uint32_t keys_base = local_base + kHeadRows * LOCAL_REC_STRIDE;

    uint32_t my_rows[kHeadRows];
    uint32_t my_row_off[kHeadRows];
    uint32_t* my_rec[kHeadRows];
    uint32_t* my_keys[kHeadRows];
    uint32_t my_thresh[kHeadRows];
    uint32_t num_my = 0;

    for (uint32_t ai = 0; ai < num_active; ++ai) {
        if (!use_helper || (ai % 3U) == 0U) {
            const uint32_t r = all_active[ai];
            const uint32_t mi = num_my++;
            my_rows[mi] = r;
            my_row_off[mi] = ((r < 16U) ? 0U : 512U) + (r & 15U) * 16U;
            uint32_t* rec = reinterpret_cast<uint32_t*>(local_base + r * LOCAL_REC_STRIDE);
            rec[0] = 0U;
            rec[1] = kInvalidId;
            rec[2] = 0U;
            rec[3] = 0U;
            my_rec[mi] = rec;
            my_keys[mi] = reinterpret_cast<uint32_t*>(keys_base + r * TOPK * 4U);
            my_thresh[mi] = 0U;
        }
    }

    // 3. Stream output tiles from TRISC: optionally forward to helper, write logits, and scan our rows.
    const uint32_t out_base = get_read_ptr(kCbOut);  // identical L1 address on worker and helper
    constexpr uint32_t SLOT_BYTES = WRITE_CHUNK * OUT_TILE_BYTES;
    const uint32_t sem_prod0_addr = get_semaphore(SEM_HELPER_PROD0);
    const uint32_t sem_prod1_addr = get_semaphore(SEM_HELPER_PROD1);
    const uint32_t sem_cons0_addr = get_semaphore(SEM_HELPER_CONS0);
    const uint32_t sem_cons1_addr = get_semaphore(SEM_HELPER_CONS1);
    volatile tt_l1_ptr uint32_t* sem_cons0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_cons0_addr);
    volatile tt_l1_ptr uint32_t* sem_cons1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_cons1_addr);
    const uint64_t helper_prod0_noc = get_noc_addr(helper_x, helper_y, sem_prod0_addr);
    const uint64_t helper_prod1_noc = get_noc_addr(helper_x, helper_y, sem_prod1_addr);

    const uint32_t num_chunks = get_arg_val<uint32_t>(chunk_base);
    uint32_t batch_idx = 0;
    if (num_chunks > 0) {
        DeviceZoneScopedN("head_topk_scan");
        const auto logits_acc = TensorAccessor(logits_args, logits_addr, OUT_TILE_BYTES);
        uint32_t arg_idx = chunk_base + 1;
        for (uint32_t ch = 0; ch < num_chunks; ++ch) {
            const uint32_t global_tile_base = get_arg_val<uint32_t>(arg_idx + 0);
            const uint32_t col_count = get_arg_val<uint32_t>(arg_idx + 1);
            arg_idx += 2;

            uint32_t c = 0;
            while (c < col_count) {
                const uint32_t rem = col_count - c;
                const uint32_t n = rem < WRITE_CHUNK ? rem : WRITE_CHUNK;
                cb_wait_front(kCbOut, WRITE_CHUNK);
                const uint32_t tile_l1 = get_read_ptr(kCbOut);

                if (use_helper) {
                    if (batch_idx >= 2U) {
                        noc_semaphore_wait_min(sem_cons0, batch_idx - 1U);
                        noc_semaphore_wait_min(sem_cons1, batch_idx - 1U);
                    }
                    const uint32_t h_dst = out_base + (batch_idx & 1U) * SLOT_BYTES;
                    noc_async_write(tile_l1, get_noc_addr(helper_x, helper_y, h_dst), n * OUT_TILE_BYTES);
                    noc_async_write_barrier();
                    noc_semaphore_inc(helper_prod0_noc, 1);
                    noc_semaphore_inc(helper_prod1_noc, 1);
                }

                if constexpr (HAS_LOGITS != 0) {
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_write_page(global_tile_base + c + j, logits_acc, tile_l1 + j * OUT_TILE_BYTES);
                    }
                }

                if (num_my > 0) {
                    scan_tile_batch<TOPK, VOCAB>(
                        tile_l1, global_tile_base + c, n, num_my, my_row_off, my_rec, my_keys, my_thresh);
                }

                if constexpr (HAS_LOGITS != 0) {
                    noc_async_write_barrier();
                }
                cb_pop_front(kCbOut, WRITE_CHUNK);
                ++batch_idx;
                c += n;
            }
        }
    }

    if (use_helper && batch_idx > 0) {
        noc_semaphore_wait_min(sem_cons0, batch_idx);
        noc_semaphore_wait_min(sem_cons1, batch_idx);
        noc_semaphore_set(sem_cons0, 0);
        noc_semaphore_set(sem_cons1, 0);
    }

    if (num_active == 0) {
        return;
    }

    // 4. Row-owned gather merge across TOTAL_CORES workers (1 sem_merge inc per remote-sent row).
    DeviceZoneScopedN("head_topk_merge");
    const uint32_t merge_base = get_write_ptr(kCbMerge);
    constexpr uint32_t ROWS_PER_OWNER = (kHeadRows + TOTAL_CORES - 1U) / TOTAL_CORES;
    const uint32_t stage_base = merge_base + ROWS_PER_OWNER * TOTAL_CORES * LOCAL_REC_STRIDE;
    const uint32_t sem_merge_addr = get_semaphore(SEM_MERGE);
    volatile tt_l1_ptr uint32_t* sem_merge = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_merge_addr);

    uint32_t sent_count = 0;
    for (uint32_t mi = 0; mi < num_my; ++mi) {
        const uint32_t r = my_rows[mi];
        const uint32_t owner = r % TOTAL_CORES;
        if (owner == cid) {
            continue;
        }
        const uint32_t slot = r / TOTAL_CORES;
        const uint32_t dx = get_arg_val<uint32_t>(phys_base + owner * 2 + 0);
        const uint32_t dy = get_arg_val<uint32_t>(phys_base + owner * 2 + 1);
        const uint32_t src_addr = local_base + r * LOCAL_REC_STRIDE;
        const uint32_t dst_addr = merge_base + (slot * TOTAL_CORES + cid) * LOCAL_REC_STRIDE;
        noc_async_write(src_addr, get_noc_addr(dx, dy, dst_addr), LOCAL_REC_BYTES);
        ++sent_count;
    }
    if (sent_count > 0) {
        noc_async_write_barrier();
        for (uint32_t mi = 0; mi < num_my; ++mi) {
            const uint32_t r = my_rows[mi];
            const uint32_t owner = r % TOTAL_CORES;
            if (owner == cid) {
                continue;
            }
            const uint32_t dx = get_arg_val<uint32_t>(phys_base + owner * 2 + 0);
            const uint32_t dy = get_arg_val<uint32_t>(phys_base + owner * 2 + 1);
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_merge_addr), 1);
        }
        noc_async_atomic_barrier();
    }

    // Count expected sem_merge increments for all active rows owned by this worker.
    uint32_t expected_incs = 0;
    bool owns_any = false;
    for (uint32_t slot = 0; slot < ROWS_PER_OWNER; ++slot) {
        const uint32_t r = cid + slot * TOTAL_CORES;
        if (r < M_LIVE && (active_mask & (1U << r))) {
            owns_any = true;
            const bool local_self = !use_helper || ((row_ai[r] % 3U) == 0U);
            expected_incs += local_self ? (TOTAL_CORES - 1U) : TOTAL_CORES;
        }
    }
    if (!owns_any) {
        return;
    }

    if (expected_incs > 0) {
        noc_semaphore_wait_min(sem_merge, expected_incs);
        noc_semaphore_set(sem_merge, 0);
    }

    const auto rec_acc = TensorAccessor(rec_args, rec_addr, OUT_REC_BYTES);
    uint32_t ptrs[TOTAL_CORES];
    uint32_t counts[TOTAL_CORES];
    const uint32_t* srcs[TOTAL_CORES];

    for (uint32_t slot = 0; slot < ROWS_PER_OWNER; ++slot) {
        const uint32_t r = cid + slot * TOTAL_CORES;
        if (r >= M_LIVE || !(active_mask & (1U << r))) {
            continue;
        }
        const bool local_self = !use_helper || ((row_ai[r] % 3U) == 0U);

        uint32_t best_bits = 0U;
        uint32_t best_id = kInvalidId;
        uint32_t total_nf = 0U;

        for (uint32_t s = 0; s < TOTAL_CORES; ++s) {
            const uint32_t src_addr = (s == cid && local_self)
                                          ? (local_base + r * LOCAL_REC_STRIDE)
                                          : (merge_base + (slot * TOTAL_CORES + s) * LOCAL_REC_STRIDE);
            const uint32_t* loc = reinterpret_cast<const uint32_t*>(src_addr);
            srcs[s] = loc;
            ptrs[s] = 0U;
            counts[s] = loc[3];
            total_nf += loc[2];

            const uint32_t lid = loc[1];
            if (lid == kInvalidId) {
                continue;
            }
            const uint32_t lbits = loc[0];
            if (best_id == kInvalidId || argmax_f32_greater(lbits, best_bits) ||
                (!argmax_f32_greater(best_bits, lbits) && lid < best_id)) {
                best_bits = lbits;
                best_id = lid;
            }
        }

        const uint32_t out_l1 = stage_base + slot * OUT_REC_STRIDE;
        uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_l1);
        out_u32[0] = best_id;
        out_u32[1] = total_nf;

        for (uint32_t out_i = 0; out_i < TOPK; ++out_i) {
            uint32_t best_s = TOTAL_CORES;
            uint32_t best_ckey = 0U;
            uint32_t best_cid = kInvalidId;
            for (uint32_t s = 0; s < TOTAL_CORES; ++s) {
                const uint32_t p = ptrs[s];
                if (p >= counts[s]) {
                    continue;
                }
                const uint32_t bits = srcs[s][4 + 2 * p];
                const uint32_t id = srcs[s][4 + 2 * p + 1];
                const uint32_t ckey = canonical_f32_key(bits, ordered_f32_key(bits));
                if (best_s == TOTAL_CORES || ckey > best_ckey || (ckey == best_ckey && id < best_cid)) {
                    best_s = s;
                    best_ckey = ckey;
                    best_cid = id;
                }
            }
            if (best_s == TOTAL_CORES) {
                out_u32[2 + 2 * out_i] = 0U;
                out_u32[2 + 2 * out_i + 1] = 0U;
            } else {
                const uint32_t p = ptrs[best_s]++;
                out_u32[2 + 2 * out_i] = srcs[best_s][4 + 2 * p];
                out_u32[2 + 2 * out_i + 1] = srcs[best_s][4 + 2 * p + 1];
            }
        }

        noc_async_write_page(r, rec_acc, out_l1);
    }

    noc_async_write_barrier();
}
