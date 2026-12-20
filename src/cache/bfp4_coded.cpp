// SPDX-License-Identifier: Apache-2.0

#include "cache/bfp4_coded.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache/bfp8_coded.hpp"
#include "cache/mxfp4_coded.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

namespace ttiom::cache::detail {

namespace {

// Pack 16 fp32 values into 1 shared exponent byte + 8 packed nibble bytes (exact match to
// tt::tt_metal::convert_u32_to_bfp<Bfp4_b, false>, ties-to-even, -0 canonicalized to +0).
bool pack_bfp4_group16(const float* src, std::uint8_t* exp_out, std::uint8_t* nib_out, std::uint8_t& bad_exp) {
    std::uint32_t words[16];
    std::uint32_t shared = 0;
    for (int j = 0; j < 16; ++j) {
        std::memcpy(&words[j], src + j, sizeof(std::uint32_t));
        shared = std::max(shared, (words[j] >> 23U) & 255U);
    }
    if (shared == 255U) {
        bad_exp = 255U;
        return false;
    }
    constexpr int kShift = 24 - 3;
    constexpr std::uint32_t kLimit = 7U;
    std::uint8_t codes[16];
    bool any_nz = false;
    for (int j = 0; j < 16; ++j) {
        const std::uint32_t exponent = (words[j] >> 23U) & 255U;
        const std::uint32_t diff = shared - exponent;
        std::uint32_t mantissa = (words[j] & 0x7FFFFFU) | 0x800000U;
        mantissa = diff >= 32U ? 0U : (mantissa >> diff);
        mantissa = (mantissa + ((1U << (kShift - 1)) - 1U) + ((mantissa >> kShift) & 1U)) >> kShift;
        mantissa = exponent != 0 ? std::min(mantissa, kLimit) : 0U;
        if (mantissa != 0U) {
            any_nz = true;
            codes[j] = static_cast<std::uint8_t>(mantissa | ((words[j] >> 31U) << 3U));
        } else {
            codes[j] = 0U;
        }
    }
    *exp_out = any_nz ? static_cast<std::uint8_t>(shared) : 0U;
    for (int b = 0; b < 8; ++b) {
        nib_out[b] = static_cast<std::uint8_t>(codes[2 * b] | (codes[(2 * b) + 1] << 4U));
    }
    return true;
}

}  // namespace

std::optional<Bfp4ConvertError> bfp4_kn_strips_from_gguf(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    if (!is_bfp8_convertible(type)) {
        throw std::invalid_argument(
            "bfp4_kn_strips_from_gguf: unsupported GGUF type " + std::to_string(static_cast<std::uint32_t>(type)));
    }
    if (cols == 0 || cols % 32 != 0) {
        throw std::invalid_argument("bfp4_kn_strips_from_gguf: cols must be a positive multiple of 32");
    }
    const std::size_t in_strip = gguf_strip_bytes(type, cols);
    const std::size_t out_strip = bfp4_strip_bytes(cols);
    if (src.size() % in_strip != 0 || dst.size() % out_strip != 0 ||
        (src.size() / in_strip) != (dst.size() / out_strip)) {
        throw std::invalid_argument("bfp4_kn_strips_from_gguf: buffer size mismatch");
    }
    if (src.empty()) {
        return std::nullopt;
    }
    const auto tr = gguf::traits(type);
    const std::size_t row_bytes = (cols / tr.block_elems) * tr.block_bytes;
    const std::size_t strips = src.size() / in_strip;
    const std::size_t kt = cols / 32;

    // Dequantize one 32-row strip [32, cols], then pack each 32x32 kn tile (rows=K, cols=N=32).
    std::vector<float> strip_f32(kStripRows * cols);
    float group16[16];

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const std::byte* strip_src = src.data() + (strip * in_strip);
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + (strip * out_strip));
        for (std::size_t n = 0; n < kStripRows; ++n) {
            const auto row_src = std::span<const std::byte>(strip_src + (n * row_bytes), row_bytes);
            gguf::dequantize_row(type, row_src, std::span<float>(strip_f32.data() + (n * cols), cols), cols);
        }
        // For each K-tile tk in [0, kt), pack tile (tk, strip) in kn orientation:
        // tile row r = 16*(f/2) + fr corresponds to K = 32*tk + r;
        // tile col c = 16*(f%2) + fc corresponds to N-in-strip = c.
        for (std::size_t tk = 0; tk < kt; ++tk) {
            std::uint8_t* page = strip_dst + (tk * kBfp4PageBytes);
            for (std::size_t f = 0; f < 4; ++f) {
                const std::size_t k_face = (f / 2) * 16;
                const std::size_t n_face = (f % 2) * 16;
                for (std::size_t fr = 0; fr < 16; ++fr) {
                    const std::size_t k = (tk * 32) + k_face + fr;
                    for (std::size_t fc = 0; fc < 16; ++fc) {
                        group16[fc] = strip_f32[((n_face + fc) * cols) + k];
                    }
                    std::uint8_t bad_exp = 0;
                    if (!pack_bfp4_group16(group16, page + (16 * f) + fr, page + 64 + (128 * f) + (8 * fr), bad_exp)) {
                        return Bfp4ConvertError{(strip * kStripRows) + n_face, k, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

}  // namespace ttiom::cache::detail
