// SPDX-License-Identifier: Apache-2.0
// Hold the bank-local binary16 strips in scratch. Only two columns at a time need widening.
inline void read_scales(uint32_t bank, uint32_t addr, uint32_t start, uint32_t count) {
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr + start * 64), get_write_ptr(CB_RAW), count * 64);
    noc_async_read_barrier();
}
inline void expand_scales(uint32_t offset, uint32_t count) {
    cb_reserve_back(CB_SCALE, count);
    auto* raw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_RAW));
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_SCALE));
    for (uint32_t j = 0; j < count; ++j) {
        ttiom::ops::q8_code_matmul_kernel_detail::widen_scale_strip(raw + (offset + j) * 32, dst + j * 1024);
    }
    cb_push_back(CB_SCALE, count);
}
