// SPDX-License-Identifier: Apache-2.0

#include "cache/bfp8_coded.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache/mxfp4_coded.hpp"
#include "host/cpu_features.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

namespace ttiom::cache::detail {

namespace {

bool pack_face_row_scalar(const float* src, std::uint8_t* exp_out, std::uint8_t* codes_out, std::uint8_t& bad_exp) {
    std::uint32_t words[16];
    std::uint32_t shared = 0;
    for (int j = 0; j < 16; ++j) {
        std::memcpy(&words[j], src + j, sizeof(std::uint32_t));
        shared = std::max(shared, (words[j] >> 23U) & 255U);
    }
    if (shared != 0 && (shared < kMinValidBfp8Exp || shared > kMaxValidBfp8Exp)) {
        bad_exp = static_cast<std::uint8_t>(shared);
        return false;
    }
    *exp_out = static_cast<std::uint8_t>(shared);

    // Match tt::tt_metal::bfp_simd::row_scalar<7, float> exactly.
    constexpr int kShift = 24 - 7;
    constexpr std::uint32_t kLimit = (1U << 7) - 1;
    for (int j = 0; j < 16; ++j) {
        const std::uint32_t exponent = (words[j] >> 23U) & 255U;
        const std::uint32_t diff = shared - exponent;
        std::uint32_t mantissa = (words[j] & 0x7FFFFFU) | 0x800000U;
        mantissa = diff >= 32U ? 0U : (mantissa >> diff);
        mantissa = (mantissa + ((1U << (kShift - 1)) - 1U) + ((mantissa >> kShift) & 1U)) >> kShift;
        mantissa = exponent != 0 ? std::min(mantissa, kLimit) : 0U;
        const std::uint32_t code = mantissa != 0 ? (mantissa | ((words[j] >> 31U) << 7U)) : 0U;
        codes_out[j] = static_cast<std::uint8_t>(code);
    }
    return true;
}

}  // namespace

bool is_bfp8_convertible(gguf::Type type) noexcept {
    switch (type) {
        case gguf::Type::I8:
        case gguf::Type::I32:
        case gguf::Type::I64: return false;
        default: break;
    }
    try {
        (void)gguf::traits(type);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

std::size_t gguf_strip_bytes(gguf::Type type, std::size_t cols) {
    if (!is_bfp8_convertible(type)) {
        throw std::invalid_argument(
            "gguf_strip_bytes: unsupported GGUF type " + std::to_string(static_cast<std::uint32_t>(type)));
    }
    const auto tr = gguf::traits(type);
    if (cols == 0 || cols % tr.block_elems != 0) {
        throw std::invalid_argument(
            "gguf_strip_bytes: cols (" + std::to_string(cols) + ") must be a positive multiple of block_elems (" +
            std::to_string(tr.block_elems) + ")");
    }
    return kStripRows * (cols / tr.block_elems) * tr.block_bytes;
}

std::optional<Bfp8ConvertError> bfp8_strips_from_gguf_scalar(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    const auto tr = gguf::traits(type);
    const std::size_t row_bytes = (cols / tr.block_elems) * tr.block_bytes;
    const std::size_t in_strip = kStripRows * row_bytes;
    const std::size_t out_strip = bfp8_strip_bytes(cols);
    const std::size_t strips = src.size() / in_strip;
    const std::size_t tiles_per_strip = cols / 32;

    std::vector<float> row_buf(cols);

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const std::byte* strip_src = src.data() + strip * in_strip;
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + strip * out_strip);
        for (std::size_t i = 0; i < kStripRows; ++i) {
            const auto row_src = std::span<const std::byte>(strip_src + i * row_bytes, row_bytes);
            gguf::dequantize_row(type, row_src, row_buf, cols);
            const std::size_t face_row_base = (i < 16 ? 0 : 2);
            const std::size_t fr = i & 15U;
            for (std::size_t tc = 0; tc < tiles_per_strip; ++tc) {
                std::uint8_t* page = strip_dst + tc * kBfp8PageBytes;
                for (std::size_t half = 0; half < 2; ++half) {
                    const std::size_t face = face_row_base + half;
                    std::uint8_t bad_exp = 0;
                    if (!pack_face_row_scalar(
                            row_buf.data() + tc * 32 + half * 16,
                            page + 16 * face + fr,
                            page + 64 + 256 * face + 16 * fr,
                            bad_exp)) {
                        return Bfp8ConvertError{strip * kStripRows + i, tc * 32 + half * 16, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Bfp8ConvertError> bfp8_strips_from_gguf(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    if (!is_bfp8_convertible(type)) {
        throw std::invalid_argument(
            "bfp8_strips_from_gguf: unsupported GGUF type " + std::to_string(static_cast<std::uint32_t>(type)));
    }
    if (cols == 0 || cols % 32 != 0) {
        throw std::invalid_argument(
            "bfp8_strips_from_gguf: cols (" + std::to_string(cols) + ") must be a positive multiple of 32");
    }
    const std::size_t in_strip = gguf_strip_bytes(type, cols);
    const std::size_t out_strip = bfp8_strip_bytes(cols);
    if (src.size() % in_strip != 0 || dst.size() % out_strip != 0 ||
        (src.size() / in_strip) != (dst.size() / out_strip)) {
        throw std::invalid_argument(
            "bfp8_strips_from_gguf: buffer size mismatch (src=" + std::to_string(src.size()) +
            ", in_strip=" + std::to_string(in_strip) + ", dst=" + std::to_string(dst.size()) +
            ", out_strip=" + std::to_string(out_strip) + ")");
    }
    if (src.empty()) {
        return std::nullopt;
    }
    const auto f = host::detail::cpu_features();
    if (f.avx512f && f.avx512bw && f.avx512vl && f.f16c) {
        return bfp8_strips_from_gguf_avx512(type, src, dst, cols);
    }
    return bfp8_strips_from_gguf_scalar(type, src, dst, cols);
}

}  // namespace ttiom::cache::detail
