// SPDX-License-Identifier: Apache-2.0
template <uint32_t BLK_K>
FORCE_INLINE void read_scales(uint32_t bank_id, uint32_t addr) {
    // Stage raw strips in the unused bottom faces of the reserved tiles.
    for (uint32_t j = 0; j < BLK_K; j += 32) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank_id, addr + j * 64),
            get_write_ptr(5) + (j / 32) * 4096 + 2048,
            (BLK_K < 32 ? BLK_K : 32) * 64);
    }
}

template <uint32_t BLK_K>
FORCE_INLINE void expand_scales() {
    const auto dst = get_write_ptr(5);
    for (uint32_t j = 0; j < BLK_K; j++) {
        const auto raw = dst + (j / 32) * 4096 + 2048 + (j % 32) * 64;
        ttiom::ops::q8_code_matmul_kernel_detail::widen_scale_strip(
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + j * 4096));
    }
}
