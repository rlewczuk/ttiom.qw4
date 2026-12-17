// SPDX-License-Identifier: Apache-2.0
// Dedicated scan helper kernel for head_topk (runs on both BRISC with ROLE=1 and NCRISC with ROLE=2 on 16 adjacent
// helper cores whenever > 8 rows are active, splitting 32-row FP32 top-k scanning 3-way across worker BRISC + helper
// BRISC + helper NCRISC).
// Shared scan helpers and includes are prepended from scan_common.cpp in head_topk.cpp.

namespace {

constexpr uint32_t kCbRows = 2;
constexpr uint32_t kCbLocal = 3;
constexpr uint32_t kCbMerge = 4;
constexpr uint32_t kCbOut = 16;

}  // namespace

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);  // 1 = BRISC, 2 = NCRISC
    constexpr uint32_t M_LIVE = get_compile_time_arg_val(1);
    constexpr uint32_t VOCAB = get_compile_time_arg_val(2);
    constexpr uint32_t TOPK = get_compile_time_arg_val(3);
    constexpr uint32_t WRITE_CHUNK = get_compile_time_arg_val(4);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(5);
    constexpr uint32_t LOCAL_REC_BYTES = get_compile_time_arg_val(6);
    constexpr uint32_t LOCAL_REC_STRIDE = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_PROD = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_CONS = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_MERGE = get_compile_time_arg_val(10);

    constexpr uint32_t OUT_TILE_BYTES = 4096;
    constexpr uint32_t ROWS_BYTES = kHeadRows * 4U;
    constexpr auto rows_args = TensorAccessorArgs<11>();

    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t cid = get_arg_val<uint32_t>(1);
    const uint32_t worker_x = get_arg_val<uint32_t>(2);
    const uint32_t worker_y = get_arg_val<uint32_t>(3);
    const uint32_t phys_base = 4;
    const uint32_t chunk_base = phys_base + TOTAL_CORES * 2;

    // Each RISC reads rows into its own 128-byte half of kCbRows.
    const uint32_t rows_l1 = get_write_ptr(kCbRows) + ((ROLE == 1U) ? 0U : ROWS_BYTES);
    {
        const auto rows_acc = TensorAccessor(rows_args, rows_addr, ROWS_BYTES);
        noc_async_read_page(0, rows_acc, rows_l1);
        noc_async_read_barrier();
    }
    const volatile tt_l1_ptr uint32_t* rows_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rows_l1);

    uint32_t num_active = 0;
    uint32_t my_rows[12];
    uint32_t my_row_off[12];
    uint32_t* my_rec[12];
    uint32_t* my_keys[12];
    uint32_t my_thresh[12];
    uint32_t num_my = 0;

    const uint32_t local_base = get_write_ptr(kCbLocal);
    const uint32_t keys_base = local_base + kHeadRows * LOCAL_REC_STRIDE;

    for (uint32_t r = 0; r < M_LIVE; ++r) {
        if (rows_ptr[r] != kSkipRow) {
            const uint32_t ai = num_active++;
            if ((ai % 3U) == ROLE) {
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
    }

    if (num_active <= kHelperThreshold) {
        return;
    }

    const uint32_t out_base = get_write_ptr(kCbOut);
    constexpr uint32_t SLOT_BYTES = WRITE_CHUNK * OUT_TILE_BYTES;
    const uint32_t sem_prod_addr = get_semaphore(SEM_PROD);
    const uint32_t sem_cons_addr = get_semaphore(SEM_CONS);
    const uint32_t sem_merge_addr = get_semaphore(SEM_MERGE);
    volatile tt_l1_ptr uint32_t* sem_prod = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_prod_addr);
    const uint64_t worker_cons_noc = get_noc_addr(worker_x, worker_y, sem_cons_addr);

    const uint32_t num_chunks = get_arg_val<uint32_t>(chunk_base);
    if (num_chunks > 0) {
        DeviceZoneScopedN("head_topk_helper_scan");
        uint32_t arg_idx = chunk_base + 1;
        uint32_t batch_idx = 0;
        for (uint32_t ch = 0; ch < num_chunks; ++ch) {
            const uint32_t global_tile_base = get_arg_val<uint32_t>(arg_idx + 0);
            const uint32_t col_count = get_arg_val<uint32_t>(arg_idx + 1);
            arg_idx += 2;

            uint32_t c = 0;
            while (c < col_count) {
                const uint32_t rem = col_count - c;
                const uint32_t n = rem < WRITE_CHUNK ? rem : WRITE_CHUNK;
                noc_semaphore_wait_min(sem_prod, batch_idx + 1U);
                const uint32_t tile_l1 = out_base + (batch_idx & 1U) * SLOT_BYTES;

                scan_tile_batch<TOPK, VOCAB>(
                    tile_l1, global_tile_base + c, n, num_my, my_row_off, my_rec, my_keys, my_thresh);

                noc_semaphore_inc(worker_cons_noc, 1);
                ++batch_idx;
                c += n;
            }
        }
        noc_semaphore_set(sem_prod, 0);
    }

    // Send each scanned row's local record to its owner worker's kCbMerge and signal sem_merge (1 inc per row).
    const uint32_t merge_base = get_write_ptr(kCbMerge);
    for (uint32_t mi = 0; mi < num_my; ++mi) {
        const uint32_t r = my_rows[mi];
        const uint32_t owner = r % TOTAL_CORES;
        const uint32_t slot = r / TOTAL_CORES;
        const uint32_t dx = get_arg_val<uint32_t>(phys_base + owner * 2 + 0);
        const uint32_t dy = get_arg_val<uint32_t>(phys_base + owner * 2 + 1);
        const uint32_t src_addr = local_base + r * LOCAL_REC_STRIDE;
        const uint32_t dst_addr = merge_base + (slot * TOTAL_CORES + cid) * LOCAL_REC_STRIDE;
        noc_async_write(src_addr, get_noc_addr(dx, dy, dst_addr), LOCAL_REC_BYTES);
    }
    if (num_my > 0) {
        noc_async_write_barrier();
        for (uint32_t mi = 0; mi < num_my; ++mi) {
            const uint32_t r = my_rows[mi];
            const uint32_t owner = r % TOTAL_CORES;
            const uint32_t dx = get_arg_val<uint32_t>(phys_base + owner * 2 + 0);
            const uint32_t dy = get_arg_val<uint32_t>(phys_base + owner * 2 + 1);
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_merge_addr), 1);
        }
    }
    noc_async_atomic_barrier();
}
