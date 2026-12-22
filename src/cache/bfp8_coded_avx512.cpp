// SPDX-License-Identifier: Apache-2.0

#include "cache/bfp8_coded.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cache/mxfp4_coded.hpp"
#include "host/bfp8_face_encode_avx512.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

namespace ttiom::cache::detail {

namespace {

// Packs 16 fp32 words into 1 shared exponent byte + 16 sign|magnitude bytes, matching
// tt::tt_metal::bfp_simd::row_avx512<7, float> bitwise. Returns false and writes `bad_exp`
// when shared != 0 and (shared < 7 || shared > 254) (catches both out-of-range and NaN/Inf).
inline bool pack_face_row_avx512(__m512i words, std::uint8_t* exp_out, std::uint8_t* codes_out, std::uint8_t& bad_exp) {
    const host::detail::Bfp8FaceRowAvx512 row = host::detail::encode_bfp8_face_row_avx512(words);
    const auto shared = static_cast<std::uint8_t>(row.shared);
    if (__builtin_expect(shared != 0 && (shared < kMinValidBfp8Exp || shared > kMaxValidBfp8Exp), 0)) {
        bad_exp = shared;
        return false;
    }
    *exp_out = shared;
    host::detail::store_bfp8_face_codes(codes_out, row.codes);
    return true;
}

std::optional<Bfp8ConvertError> pack_bf16_avx512(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    const std::size_t row_bytes = cols * 2;
    const std::size_t in_strip = kStripRows * row_bytes;
    const std::size_t out_strip = bfp8_strip_bytes(cols);
    const std::size_t strips = src.size() / in_strip;
    const std::size_t tiles_per_strip = cols / 32;

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const auto* strip_src = reinterpret_cast<const std::uint8_t*>(src.data() + strip * in_strip);
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + strip * out_strip);
        for (std::size_t i = 0; i < kStripRows; ++i) {
            const std::uint8_t* row_src = strip_src + i * row_bytes;
            const std::size_t face_row_base = (i < 16 ? 0 : 2);
            const std::size_t fr = i & 15U;
            for (std::size_t tc = 0; tc < tiles_per_strip; ++tc) {
                std::uint8_t* page = strip_dst + tc * kBfp8PageBytes;
                for (std::size_t half = 0; half < 2; ++half) {
                    const std::size_t face = face_row_base + half;
                    const __m256i bf16 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_src + (tc * 32 + half * 16) * 2));
                    const __m512i words = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16), 16);
                    std::uint8_t bad_exp = 0;
                    if (__builtin_expect(
                            !pack_face_row_avx512(
                                words, page + 16 * face + fr, page + 64 + 256 * face + 16 * fr, bad_exp),
                            0)) {
                        return Bfp8ConvertError{strip * kStripRows + i, tc * 32 + half * 16, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Bfp8ConvertError> pack_f16_avx512(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    const std::size_t row_bytes = cols * 2;
    const std::size_t in_strip = kStripRows * row_bytes;
    const std::size_t out_strip = bfp8_strip_bytes(cols);
    const std::size_t strips = src.size() / in_strip;
    const std::size_t tiles_per_strip = cols / 32;

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const auto* strip_src = reinterpret_cast<const std::uint8_t*>(src.data() + strip * in_strip);
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + strip * out_strip);
        for (std::size_t i = 0; i < kStripRows; ++i) {
            const std::uint8_t* row_src = strip_src + i * row_bytes;
            const std::size_t face_row_base = (i < 16 ? 0 : 2);
            const std::size_t fr = i & 15U;
            for (std::size_t tc = 0; tc < tiles_per_strip; ++tc) {
                std::uint8_t* page = strip_dst + tc * kBfp8PageBytes;
                for (std::size_t half = 0; half < 2; ++half) {
                    const std::size_t face = face_row_base + half;
                    const __m256i f16 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_src + (tc * 32 + half * 16) * 2));
                    const __m512i words = _mm512_castps_si512(_mm512_cvtph_ps(f16));
                    std::uint8_t bad_exp = 0;
                    if (__builtin_expect(
                            !pack_face_row_avx512(
                                words, page + 16 * face + fr, page + 64 + 256 * face + 16 * fr, bad_exp),
                            0)) {
                        return Bfp8ConvertError{strip * kStripRows + i, tc * 32 + half * 16, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Bfp8ConvertError> pack_f32_avx512(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    const std::size_t row_bytes = cols * 4;
    const std::size_t in_strip = kStripRows * row_bytes;
    const std::size_t out_strip = bfp8_strip_bytes(cols);
    const std::size_t strips = src.size() / in_strip;
    const std::size_t tiles_per_strip = cols / 32;

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const auto* strip_src = reinterpret_cast<const std::uint8_t*>(src.data() + strip * in_strip);
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + strip * out_strip);
        for (std::size_t i = 0; i < kStripRows; ++i) {
            const std::uint8_t* row_src = strip_src + i * row_bytes;
            const std::size_t face_row_base = (i < 16 ? 0 : 2);
            const std::size_t fr = i & 15U;
            for (std::size_t tc = 0; tc < tiles_per_strip; ++tc) {
                std::uint8_t* page = strip_dst + tc * kBfp8PageBytes;
                for (std::size_t half = 0; half < 2; ++half) {
                    const std::size_t face = face_row_base + half;
                    const __m512i words = _mm512_loadu_si512(row_src + (tc * 32 + half * 16) * 4);
                    std::uint8_t bad_exp = 0;
                    if (__builtin_expect(
                            !pack_face_row_avx512(
                                words, page + 16 * face + fr, page + 64 + 256 * face + 16 * fr, bad_exp),
                            0)) {
                        return Bfp8ConvertError{strip * kStripRows + i, tc * 32 + half * 16, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Bfp8ConvertError> pack_q8_0_avx512(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    constexpr std::size_t kQ8BlockBytes = 34;  // 2 B fp16 scale + 32 int8 weights
    const std::size_t tiles_per_strip = cols / 32;
    const std::size_t row_bytes = tiles_per_strip * kQ8BlockBytes;
    const std::size_t in_strip = kStripRows * row_bytes;
    const std::size_t out_strip = bfp8_strip_bytes(cols);
    const std::size_t strips = src.size() / in_strip;

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const auto* strip_src = reinterpret_cast<const std::uint8_t*>(src.data() + strip * in_strip);
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + strip * out_strip);
        for (std::size_t i = 0; i < kStripRows; ++i) {
            const std::uint8_t* row_src = strip_src + i * row_bytes;
            const std::size_t face_row_base = (i < 16 ? 0 : 2);
            const std::size_t fr = i & 15U;
            for (std::size_t tc = 0; tc < tiles_per_strip; ++tc) {
                const std::uint8_t* blk = row_src + tc * kQ8BlockBytes;
                std::uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, sizeof(d_bits));
                const __m512 dv = _mm512_set1_ps(_cvtsh_ss(d_bits));
                std::uint8_t* page = strip_dst + tc * kBfp8PageBytes;
                for (std::size_t half = 0; half < 2; ++half) {
                    const std::size_t face = face_row_base + half;
                    const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2 + half * 16));
                    const __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q8)), dv);
                    std::uint8_t bad_exp = 0;
                    if (__builtin_expect(
                            !pack_face_row_avx512(
                                _mm512_castps_si512(f),
                                page + 16 * face + fr,
                                page + 64 + 256 * face + 16 * fr,
                                bad_exp),
                            0)) {
                        return Bfp8ConvertError{strip * kStripRows + i, tc * 32 + half * 16, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

}  // namespace

std::optional<Bfp8ConvertError> bfp8_strips_from_gguf_avx512(
    gguf::Type type, std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    switch (type) {
        case gguf::Type::BF16: return pack_bf16_avx512(src, dst, cols);
        case gguf::Type::F16: return pack_f16_avx512(src, dst, cols);
        case gguf::Type::F32: return pack_f32_avx512(src, dst, cols);
        case gguf::Type::Q8_0: return pack_q8_0_avx512(src, dst, cols);
        default: break;
    }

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
                    const __m512i words = _mm512_loadu_si512(row_buf.data() + tc * 32 + half * 16);
                    std::uint8_t bad_exp = 0;
                    if (__builtin_expect(
                            !pack_face_row_avx512(
                                words, page + 16 * face + fr, page + 64 + 256 * face + 16 * fr, bad_exp),
                            0)) {
                        return Bfp8ConvertError{strip * kStripRows + i, tc * 32 + half * 16, bad_exp};
                    }
                }
            }
        }
    }
    return std::nullopt;
}

}  // namespace ttiom::cache::detail
