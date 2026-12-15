// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-shim.h"

using ttiom::gguf::dequantize_row;
using ttiom::gguf::traits;
using ttiom::gguf::Type;

namespace {

constexpr std::uint16_t kFp16One = 0x3C00U;      // 1.0
constexpr std::uint16_t kFp16Half = 0x3800U;     // 0.5
constexpr std::uint16_t kFp16Quarter = 0x3400U;  // 0.25
constexpr std::uint16_t kFp16Two = 0x4000U;      // 2.0
constexpr std::uint16_t kFp16NegOne = 0xBC00U;   // -1.0

void put_u16(std::vector<std::byte>& buf, std::size_t off, std::uint16_t v) { std::memcpy(buf.data() + off, &v, 2); }

void put_u32(std::vector<std::byte>& buf, std::size_t off, std::uint32_t v) { std::memcpy(buf.data() + off, &v, 4); }

void put_u8(std::vector<std::byte>& buf, std::size_t off, std::uint8_t v) { buf[off] = static_cast<std::byte>(v); }

void put_i8(std::vector<std::byte>& buf, std::size_t off, std::int8_t v) {
    buf[off] = static_cast<std::byte>(static_cast<std::uint8_t>(v));
}

void check_close(float actual, float expected, float rel = 1e-5F) {
    if (expected == 0.0F) {
        CHECK(actual == 0.0F);
    } else {
        CHECK(std::fabs(actual - expected) <= std::fabs(expected) * rel + 1e-7F);
    }
}

std::uint8_t get_u8(const std::byte* p, std::size_t off) { return static_cast<std::uint8_t>(p[off]); }

std::int8_t get_i8(const std::byte* p, std::size_t off) { return static_cast<std::int8_t>(get_u8(p, off)); }

std::uint16_t get_u16(const std::byte* p, std::size_t off) {
    std::uint16_t v = 0;
    std::memcpy(&v, p + off, 2);
    return v;
}

std::uint32_t get_u32(const std::byte* p, std::size_t off) {
    std::uint32_t v = 0;
    std::memcpy(&v, p + off, 4);
    return v;
}

std::vector<std::byte> make_pattern_bytes(std::size_t n, std::uint64_t seed) {
    std::vector<std::byte> out(n);
    std::uint64_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        out[i] = static_cast<std::byte>((z & 0xFFU) | 0x01U);  // always non-zero so high bits / masks are active
    }
    return out;
}

// Independent element-wise scalar reference oracle for K-quants and I-quants.
// Computes element e in [0, block_elems) directly from raw block bytes without sharing loop structure
// with src/loader/gguf_dequant.cpp.
float ref_k_i_elem(Type type, const std::byte* blk, std::size_t e) {
    switch (type) {
        case Type::Q2_K: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 80));
            const float dmin = ggml_shim_fp16_to_fp32(get_u16(blk, 82));
            const std::size_t half = e / 128;
            const std::size_t in_half = e % 128;
            const std::size_t group = in_half / 32;
            const std::size_t sub = (in_half % 32) / 16;
            const std::size_t l = in_half % 16;
            const std::size_t is = half * 8 + group * 2 + sub;
            const std::uint8_t sc = get_u8(blk, is);
            const std::uint8_t qb = get_u8(blk, 16 + half * 32 + sub * 16 + l);
            const int q = static_cast<int>((qb >> (2 * group)) & 3U);
            return d * static_cast<float>(sc & 0xFU) * static_cast<float>(q) - dmin * static_cast<float>(sc >> 4);
        }
        case Type::Q3_K: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 108));
            const std::size_t half = e / 128;
            const std::size_t in_half = e % 128;
            const std::size_t group = in_half / 32;
            const std::size_t sub = (in_half % 32) / 16;
            const std::size_t l = in_half % 16;
            const std::size_t is = half * 8 + group * 2 + sub;
            const std::uint8_t lo4 = is < 8 ? static_cast<std::uint8_t>(get_u8(blk, 96 + is) & 0xFU)
                                            : static_cast<std::uint8_t>((get_u8(blk, 96 + is - 8) >> 4) & 0xFU);
            const std::uint8_t hi2 = static_cast<std::uint8_t>((get_u8(blk, 96 + 8 + (is % 4)) >> (2 * (is / 4))) & 3U);
            const int s6 = static_cast<int>(lo4 | (hi2 << 4)) - 32;
            const std::size_t hm_idx = sub * 16 + l;
            const std::size_t hm_bit = half * 4 + group;
            const int q2 = static_cast<int>((get_u8(blk, 32 + half * 32 + hm_idx) >> (2 * group)) & 3U);
            const int hbit = (get_u8(blk, hm_idx) >> hm_bit) & 1U;
            return d * static_cast<float>(s6) * static_cast<float>(q2 - (hbit != 0 ? 0 : 4));
        }
        case Type::Q4_K:
        case Type::Q5_K: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const float dmin = ggml_shim_fp16_to_fp32(get_u16(blk, 2));
            const std::size_t chunk64 = e / 64;
            const std::size_t in64 = e % 64;
            const std::size_t hi = in64 / 32;
            const std::size_t l = in64 % 32;
            const std::size_t is = chunk64 * 2 + hi;
            std::uint8_t sc = 0;
            std::uint8_t m = 0;
            if (is < 4) {
                sc = static_cast<std::uint8_t>(get_u8(blk, 4 + is) & 63U);
                m = static_cast<std::uint8_t>(get_u8(blk, 4 + is + 4) & 63U);
            } else {
                sc =
                    static_cast<std::uint8_t>((get_u8(blk, 4 + is + 4) & 0xFU) | ((get_u8(blk, 4 + is - 4) >> 6) << 4));
                m = static_cast<std::uint8_t>((get_u8(blk, 4 + is + 4) >> 4) | ((get_u8(blk, 4 + is) >> 6) << 4));
            }
            const std::size_t qs_off = type == Type::Q4_K ? 16U : 48U;
            const std::uint8_t qb = get_u8(blk, qs_off + chunk64 * 32 + l);
            int q = hi != 0 ? static_cast<int>(qb >> 4) : static_cast<int>(qb & 0xFU);
            if (type == Type::Q5_K && (((get_u8(blk, 16 + l) >> is) & 1U) != 0)) {
                q += 16;
            }
            return (d * static_cast<float>(sc)) * static_cast<float>(q) - dmin * static_cast<float>(m);
        }
        case Type::Q6_K: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 208));
            const std::size_t half = e / 128;
            const std::size_t in_half = e % 128;
            const std::size_t quad = in_half / 32;
            const std::size_t l = in_half % 32;
            const std::size_t sc_idx = half * 8 + quad * 2 + (l / 16);
            const std::uint8_t qlb = get_u8(blk, half * 64 + (quad % 2) * 32 + l);
            const std::uint8_t lo4 =
                quad < 2 ? static_cast<std::uint8_t>(qlb & 0xFU) : static_cast<std::uint8_t>(qlb >> 4);
            const std::uint8_t hi2 = static_cast<std::uint8_t>((get_u8(blk, 128 + half * 32 + l) >> (2 * quad)) & 3U);
            const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
            return d * static_cast<float>(get_i8(blk, 192 + sc_idx)) * static_cast<float>(q);
        }
        case Type::IQ4_NL: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t j = e % 16;
            const std::uint8_t qb = get_u8(blk, 2 + j);
            const std::uint8_t nib =
                e >= 16 ? static_cast<std::uint8_t>(qb >> 4) : static_cast<std::uint8_t>(qb & 0xFU);
            return d * static_cast<float>(kvalues_iq4nl[nib]);
        }
        case Type::IQ4_XS: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::uint16_t scales_h = get_u16(blk, 2);
            const std::size_t ib = e / 32;
            const std::size_t in32 = e % 32;
            const std::size_t j = in32 % 16;
            const int ls = static_cast<int>((get_u8(blk, 4 + ib / 2) >> (4 * (ib % 2))) & 0xFU) |
                           static_cast<int>(((scales_h >> (2 * ib)) & 3U) << 4);
            const std::uint8_t qb = get_u8(blk, 8 + ib * 16 + j);
            const std::uint8_t nib =
                in32 >= 16 ? static_cast<std::uint8_t>(qb >> 4) : static_cast<std::uint8_t>(qb & 0xFU);
            return d * static_cast<float>(ls - 32) * static_cast<float>(kvalues_iq4nl[nib]);
        }
        case Type::IQ2_XXS: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t ib32 = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::uint32_t aux0 = get_u32(blk, 2 + 8 * ib32);
            const std::uint32_t aux1 = get_u32(blk, 2 + 8 * ib32 + 4);
            const float db = d * (0.5F + static_cast<float>(aux1 >> 28)) * 0.25F;
            const std::uint8_t gidx = static_cast<std::uint8_t>((aux0 >> (8 * l)) & 0xFFU);
            const std::uint8_t gv = static_cast<std::uint8_t>((iq2xxs_grid[gidx] >> (8 * j)) & 0xFFU);
            const std::uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
            return db * static_cast<float>(gv) * ((signs & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
        }
        case Type::IQ2_XS: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t ib32 = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::uint8_t sb = get_u8(blk, 66 + ib32);
            const std::uint8_t snib = l < 2 ? static_cast<std::uint8_t>(sb & 0xFU) : static_cast<std::uint8_t>(sb >> 4);
            const float db = d * (0.5F + static_cast<float>(snib)) * 0.25F;
            const std::uint16_t q16 = get_u16(blk, 2 + 2 * (4 * ib32 + l));
            const std::uint8_t gv = static_cast<std::uint8_t>((iq2xs_grid[q16 & 511U] >> (8 * j)) & 0xFFU);
            const std::uint8_t signs = ksigns_iq2xs[q16 >> 9];
            return db * static_cast<float>(gv) * ((signs & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
        }
        case Type::IQ2_S: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t ib32 = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::uint8_t sb = get_u8(blk, 74 + ib32);
            const std::uint8_t snib = l < 2 ? static_cast<std::uint8_t>(sb & 0xFU) : static_cast<std::uint8_t>(sb >> 4);
            const float dl = d * (0.5F + static_cast<float>(snib)) * 0.25F;
            const unsigned hi2 = (static_cast<unsigned>(get_u8(blk, 66 + ib32)) >> (2 * l)) & 3U;
            const unsigned idx = static_cast<unsigned>(get_u8(blk, 2 + 4 * ib32 + l)) | (hi2 << 8);
            const std::uint8_t gv = static_cast<std::uint8_t>((iq2s_grid[idx] >> (8 * j)) & 0xFFU);
            const std::uint8_t sgn = get_u8(blk, 34 + 4 * ib32 + l);
            return dl * static_cast<float>(gv) * ((sgn & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
        }
        case Type::IQ3_XXS: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t ib32 = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::uint32_t aux = get_u32(blk, 66 + 4 * ib32);
            const float db = d * (0.5F + static_cast<float>(aux >> 28)) * 0.5F;
            const std::uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127U];
            const std::size_t half4 = j / 4;
            const std::size_t k = j % 4;
            const std::uint8_t gidx = get_u8(blk, 2 + 8 * ib32 + 2 * l + half4);
            const std::uint8_t gv = static_cast<std::uint8_t>((iq3xxs_grid[gidx] >> (8 * k)) & 0xFFU);
            return db * static_cast<float>(gv) * ((signs & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
        }
        case Type::IQ3_S: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t ib32 = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::uint8_t sb = get_u8(blk, 106 + ib32 / 2);
            const std::uint8_t snib =
                (ib32 % 2 == 0) ? static_cast<std::uint8_t>(sb & 0xFU) : static_cast<std::uint8_t>(sb >> 4);
            const float db = d * static_cast<float>(1 + 2 * static_cast<int>(snib));
            const std::size_t half4 = j / 4;
            const std::size_t k = j % 4;
            const unsigned qhb = (static_cast<unsigned>(get_u8(blk, 66 + ib32)) >> (2 * l + half4)) & 1U;
            const unsigned idx = static_cast<unsigned>(get_u8(blk, 2 + 8 * ib32 + 2 * l + half4)) | (qhb << 8);
            const std::uint8_t gv = static_cast<std::uint8_t>((iq3s_grid[idx] >> (8 * k)) & 0xFFU);
            const std::uint8_t sgn = get_u8(blk, 74 + 4 * ib32 + l);
            return db * static_cast<float>(gv) * ((sgn & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
        }
        case Type::IQ1_S: {
            const float d = ggml_shim_fp16_to_fp32(get_u16(blk, 0));
            const std::size_t ib = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::uint16_t qh16 = get_u16(blk, 34 + 2 * ib);
            const float dl = d * static_cast<float>(2 * ((qh16 >> 12) & 7U) + 1U);
            const float delta = (qh16 & 0x8000U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA;
            const unsigned idx = static_cast<unsigned>(get_u8(blk, 2 + 4 * ib + l)) |
                                 ((static_cast<unsigned>(qh16 >> (3 * l)) & 7U) << 8);
            const auto gv = static_cast<std::int8_t>((iq1s_grid[idx] >> (8 * j)) & 0xFFU);
            return dl * (static_cast<float>(gv) + delta);
        }
        case Type::IQ1_M: {
            const std::uint16_t sc[4]{get_u16(blk, 48), get_u16(blk, 50), get_u16(blk, 52), get_u16(blk, 54)};
            const auto d_f16 = static_cast<std::uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
            const float d = ggml_shim_fp16_to_fp32(d_f16);
            const std::size_t ib = e / 32;
            const std::size_t l = (e % 32) / 8;
            const std::size_t j = e % 8;
            const std::size_t sc_shift = 6 * (ib % 2) + (l < 2 ? 0U : 3U);
            const float dl = d * static_cast<float>(2 * ((sc[ib / 2] >> sc_shift) & 7U) + 1U);
            const std::uint8_t qhb = get_u8(blk, 32 + 2 * ib + (l / 2));
            const std::uint8_t qhn =
                (l % 2 == 0) ? static_cast<std::uint8_t>(qhb & 0xFU) : static_cast<std::uint8_t>(qhb >> 4);
            const unsigned idx =
                static_cast<unsigned>(get_u8(blk, 4 * ib + l)) | ((static_cast<unsigned>(qhn) & 7U) << 8);
            const float delta = (qhn & 8U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA;
            const auto gv = static_cast<std::int8_t>((iq1s_grid[idx] >> (8 * j)) & 0xFFU);
            return dl * (static_cast<float>(gv) + delta);
        }
        default: throw std::invalid_argument("unexpected type in ref_k_i_elem");
    }
}

void stamp_block_scales(
    Type type, std::vector<std::byte>& buf, std::size_t blk_off, std::uint16_t d, std::uint16_t dmin) {
    switch (type) {
        case Type::Q2_K:
            put_u16(buf, blk_off + 80, d);
            put_u16(buf, blk_off + 82, dmin);
            break;
        case Type::Q3_K: put_u16(buf, blk_off + 108, d); break;
        case Type::Q4_K:
        case Type::Q5_K:
            put_u16(buf, blk_off + 0, d);
            put_u16(buf, blk_off + 2, dmin);
            break;
        case Type::Q6_K: put_u16(buf, blk_off + 208, d); break;
        case Type::IQ1_M: {
            for (std::size_t k = 0; k < 4; ++k) {
                std::uint16_t sc = get_u16(buf.data(), blk_off + 48 + 2 * k);
                const auto nib = static_cast<std::uint16_t>((d >> (4 * k)) & 0xFU);
                sc = static_cast<std::uint16_t>((sc & 0x0FFFU) | (nib << 12));
                put_u16(buf, blk_off + 48 + 2 * k, sc);
            }
            break;
        }
        default: put_u16(buf, blk_off + 0, d); break;
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("dequant: invalid arguments throw std::invalid_argument") {
        std::vector<std::byte> src(1024, std::byte{0});
        std::vector<float> dst(512, 0.0F);

        for (Type bad : {Type::I8, Type::I32, Type::I64, static_cast<Type>(99U)}) {
            CHECK_THROWS_AS(dequantize_row(bad, src, dst, 0), std::invalid_argument);
            CHECK_THROWS_AS(dequantize_row(bad, src, dst, 32), std::invalid_argument);
        }

        // n not divisible by block_elems
        CHECK_THROWS_AS(dequantize_row(Type::MXFP4, src, dst, 31), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_row(Type::Q8_0, src, dst, 16), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_row(Type::Q4_K, src, dst, 128), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_row(Type::IQ2_XXS, src, dst, 32), std::invalid_argument);

        // src too small
        CHECK_THROWS_AS(
            dequantize_row(Type::MXFP4, std::span<const std::byte>(src).first(16), dst, 32), std::invalid_argument);
        CHECK_THROWS_AS(
            dequantize_row(Type::Q4_K, std::span<const std::byte>(src).first(143), dst, 256), std::invalid_argument);
        CHECK_THROWS_AS(
            dequantize_row(Type::F32, std::span<const std::byte>(src).first(3), dst, 1), std::invalid_argument);

        // dst too small
        CHECK_THROWS_AS(dequantize_row(Type::MXFP4, src, std::span<float>(dst).first(31), 32), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_row(Type::F8_E4M3, src, std::span<float>(dst).first(3), 4), std::invalid_argument);

        // n == 0 succeeds for valid types without dereferencing spans
        for (Type ok : {Type::F32, Type::F16, Type::BF16, Type::F8_E4M3, Type::MXFP4, Type::Q4_K, Type::IQ1_M}) {
            CHECK_NOTHROW(dequantize_row(ok, {}, {}, 0));
        }
    }

    TEST_CASE("dequant: F32, F16, BF16, and F8_E4M3 (all 256 values including subnormals and NaN)") {
        // F32
        {
            const std::array<float, 5> in{0.0F, -0.0F, 1.5F, -42.25F, 1e-20F};
            std::array<float, 5> out{};
            dequantize_row(Type::F32, std::as_bytes(std::span<const float>(in)), out, in.size());
            for (std::size_t i = 0; i < in.size(); ++i) {
                CHECK(std::bit_cast<std::uint32_t>(out[i]) == std::bit_cast<std::uint32_t>(in[i]));
            }
        }
        // F16
        {
            const std::array<std::uint16_t, 7> in{0x0000U, 0x8000U, 0x3C00U, 0xBC00U, 0x3E00U, 0x0001U, 0x7BFFU};
            const std::array<float, 7> expected{0.0F, -0.0F, 1.0F, -1.0F, 1.5F, 5.960464477539063e-8F, 65504.0F};
            std::array<float, 7> out{};
            dequantize_row(Type::F16, std::as_bytes(std::span<const std::uint16_t>(in)), out, in.size());
            CHECK_FALSE(std::signbit(out[0]));
            CHECK(std::signbit(out[1]));
            for (std::size_t i = 0; i < in.size(); ++i) {
                CHECK(out[i] == expected[i]);
            }
        }
        // BF16
        {
            const std::array<std::uint16_t, 6> in{0x0000U, 0x8000U, 0x3F80U, 0xBF80U, 0x4049U, 0x0001U};
            const std::array<float, 6> expected{
                0.0F, -0.0F, 1.0F, -1.0F, 3.140625F, std::bit_cast<float>(std::uint32_t{0x00010000U})};
            std::array<float, 6> out{};
            dequantize_row(Type::BF16, std::as_bytes(std::span<const std::uint16_t>(in)), out, in.size());
            for (std::size_t i = 0; i < in.size(); ++i) {
                CHECK(std::bit_cast<std::uint32_t>(out[i]) == std::bit_cast<std::uint32_t>(expected[i]));
            }
        }
        // F8_E4M3: exhaustive check of all 256 OCP FP8 E4M3FN byte values
        {
            std::array<std::byte, 256> in{};
            for (std::size_t i = 0; i < 256; ++i) {
                in[i] = static_cast<std::byte>(i);
            }
            std::array<float, 256> out{};
            dequantize_row(Type::F8_E4M3, in, out, 256);
            for (std::size_t i = 0; i < 256; ++i) {
                CAPTURE(i);
                const std::uint8_t x = static_cast<std::uint8_t>(i);
                const bool neg = (x & 0x80U) != 0;
                const std::uint8_t ax = x & 0x7FU;
                if (ax == 0x7FU) {
                    CHECK(std::isnan(out[i]));
                    continue;
                }
                const int exp = (ax >> 3) & 0xFU;
                const int man = ax & 0x7U;
                double mag = 0.0;
                if (exp == 0) {
                    mag = static_cast<double>(man) * std::ldexp(1.0, -9);
                } else {
                    mag = (1.0 + static_cast<double>(man) / 8.0) * std::ldexp(1.0, exp - 7);
                }
                const float expected = static_cast<float>(neg ? -mag : mag);
                CHECK(std::bit_cast<std::uint32_t>(out[i]) == std::bit_cast<std::uint32_t>(expected));
            }
            CHECK(out[0x38] == 1.0F);
            CHECK(out[0x7E] == 448.0F);
            CHECK(out[0xFE] == -448.0F);
        }
    }

    TEST_CASE("dequant: MXFP4 and legacy quants (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0)") {
        // MXFP4: 2 blocks (64 elements): block 0 e=127 (scale=1.0), block 1 e=0 (subnormal scale=2^-127)
        {
            std::vector<std::byte> src(2 * 17, std::byte{0});
            // Block 0: e=127 => half-scale = 0.5, kvalues_mxfp4[0..15] * 0.5 =
            // {0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6}
            put_u8(src, 0, 127);
            for (std::size_t j = 0; j < 16; ++j) {
                const std::uint8_t lo = static_cast<std::uint8_t>(j);
                const std::uint8_t hi = static_cast<std::uint8_t>(15 - j);
                put_u8(src, 1 + j, static_cast<std::uint8_t>(lo | (hi << 4)));
            }
            // Block 1: e=0 => half-scale = 2^-128, all nibbles = 0x2 (kvalue=2 => 2^-127)
            put_u8(src, 17, 0);
            for (std::size_t j = 0; j < 16; ++j) {
                put_u8(src, 18 + j, 0x22U);
            }
            std::vector<float> out(64);
            dequantize_row(Type::MXFP4, src, out, 64);
            constexpr std::array<float, 16> e2m1{
                0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, 0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
            for (std::size_t j = 0; j < 16; ++j) {
                CHECK(out[j] == e2m1[j]);
                CHECK(out[16 + j] == e2m1[15 - j]);
            }
            const float expected_sub = std::ldexp(1.0F, -127);
            for (std::size_t j = 32; j < 64; ++j) {
                CHECK(out[j] == expected_sub);
            }
        }

        // Q4_0: d=0.5, qs[j] = (j) | ((15-j)<<4) => low = (j-8)*0.5, high = (7-j)*0.5
        {
            std::vector<std::byte> src(18, std::byte{0});
            put_u16(src, 0, kFp16Half);
            for (std::size_t j = 0; j < 16; ++j) {
                put_u8(src, 2 + j, static_cast<std::uint8_t>(j | ((15 - j) << 4)));
            }
            std::vector<float> out(32);
            dequantize_row(Type::Q4_0, src, out, 32);
            for (std::size_t j = 0; j < 16; ++j) {
                CHECK(out[j] == (static_cast<float>(j) - 8.0F) * 0.5F);
                CHECK(out[16 + j] == (7.0F - static_cast<float>(j)) * 0.5F);
            }
        }

        // Q4_1: d=0.25, m=-1.0
        {
            std::vector<std::byte> src(20, std::byte{0});
            put_u16(src, 0, kFp16Quarter);
            put_u16(src, 2, kFp16NegOne);
            for (std::size_t j = 0; j < 16; ++j) {
                put_u8(src, 4 + j, static_cast<std::uint8_t>(j | ((15 - j) << 4)));
            }
            std::vector<float> out(32);
            dequantize_row(Type::Q4_1, src, out, 32);
            for (std::size_t j = 0; j < 16; ++j) {
                CHECK(out[j] == static_cast<float>(j) * 0.25F - 1.0F);
                CHECK(out[16 + j] == static_cast<float>(15 - j) * 0.25F - 1.0F);
            }
        }

        // Q5_0: d=1.0, qh=0xAAAA5555 (alternating high bits)
        {
            std::vector<std::byte> src(22, std::byte{0});
            put_u16(src, 0, kFp16One);
            const std::uint32_t qh = 0xAAAA5555U;
            put_u32(src, 2, qh);
            for (std::size_t j = 0; j < 16; ++j) {
                put_u8(src, 6 + j, static_cast<std::uint8_t>((j & 0xFU) | (((j + 3) & 0xFU) << 4)));
            }
            std::vector<float> out(32);
            dequantize_row(Type::Q5_0, src, out, 32);
            for (std::size_t j = 0; j < 16; ++j) {
                const int h0 = ((qh >> j) & 1U) ? 16 : 0;
                const int h1 = ((qh >> (j + 16)) & 1U) ? 16 : 0;
                CHECK(out[j] == static_cast<float>((static_cast<int>(j) | h0) - 16));
                CHECK(out[16 + j] == static_cast<float>((static_cast<int>((j + 3) & 0xFU) | h1) - 16));
            }
        }

        // Q5_1: d=0.5, m=2.0, qh=0xF0F00F0F
        {
            std::vector<std::byte> src(24, std::byte{0});
            put_u16(src, 0, kFp16Half);
            put_u16(src, 2, kFp16Two);
            const std::uint32_t qh = 0xF0F00F0FU;
            put_u32(src, 4, qh);
            for (std::size_t j = 0; j < 16; ++j) {
                put_u8(src, 8 + j, static_cast<std::uint8_t>(j | ((15 - j) << 4)));
            }
            std::vector<float> out(32);
            dequantize_row(Type::Q5_1, src, out, 32);
            for (std::size_t j = 0; j < 16; ++j) {
                const int h0 = ((qh >> j) & 1U) ? 16 : 0;
                const int h1 = ((qh >> (j + 16)) & 1U) ? 16 : 0;
                CHECK(out[j] == static_cast<float>(static_cast<int>(j) | h0) * 0.5F + 2.0F);
                CHECK(out[16 + j] == static_cast<float>(static_cast<int>(15 - j) | h1) * 0.5F + 2.0F);
            }
        }

        // Q8_0: d=0.25, qs[j] = -16 + j
        {
            std::vector<std::byte> src(34, std::byte{0});
            put_u16(src, 0, kFp16Quarter);
            for (std::size_t j = 0; j < 32; ++j) {
                put_i8(src, 2 + j, static_cast<std::int8_t>(static_cast<int>(j) - 16));
            }
            std::vector<float> out(32);
            dequantize_row(Type::Q8_0, src, out, 32);
            for (std::size_t j = 0; j < 32; ++j) {
                CHECK(out[j] == static_cast<float>(static_cast<int>(j) - 16) * 0.25F);
            }
        }
    }

    TEST_CASE("dequant: K-quants (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K)") {
        // Q2_K: layout = scales[16] (0..15), qs[64] (16..79), d (80..81), dmin (82..83)
        {
            std::vector<std::byte> src(84, std::byte{0});
            put_u16(src, 80, kFp16Half);     // d = 0.5
            put_u16(src, 82, kFp16Quarter);  // dmin = 0.25
            // Sub-block 0 (elems 0..15): scale=3, min=2 -> dl=1.5, ml=0.5; qs[0..15] low 2 bits = 2 -> 1.5*2 - 0.5
            // = 2.5 Sub-block 1 (elems 16..31): scale=4, min=1 -> dl=2.0, ml=0.25; qs[16..31] low 2 bits = 3 -> 2.0*3 -
            // 0.25 = 5.75
            put_u8(src, 0, static_cast<std::uint8_t>(3U | (2U << 4)));
            put_u8(src, 1, static_cast<std::uint8_t>(4U | (1U << 4)));
            for (std::size_t l = 0; l < 16; ++l) {
                put_u8(src, 16 + l, 0x02U);
                put_u8(src, 16 + 16 + l, 0x03U);
            }
            std::vector<float> out(256);
            dequantize_row(Type::Q2_K, src, out, 256);
            for (std::size_t l = 0; l < 16; ++l) {
                check_close(out[l], 2.5F);
                check_close(out[16 + l], 5.75F);
            }
            // Sub-blocks with zero scale & zero min give 0
            CHECK(out[32] == 0.0F);
            CHECK(out[255] == 0.0F);
        }

        // Q3_K: layout = hmask[32] (0..31), qs[64] (32..95), scales[12] (96..107), d (108..109)
        {
            std::vector<std::byte> src(110, std::byte{0});
            put_u16(src, 108, kFp16Half);  // d = 0.5
            // Set scales[0] low nibble = 5 (scale[0] = 5 + 0 = 5 -> 5 - 32 = -27 -> dl = -13.5)
            // Set scales[8] bits 0..1 = 2 (adds 2<<4 = 32 to scale[0] -> 37 - 32 = +5 -> dl = 2.5)
            put_u8(src, 96 + 0, 5U);
            put_u8(src, 96 + 8, 2U);
            // Element 0: hmask[0] bit 0 = 1 (no -4), qs[0] bits 0..1 = 3 => q = 3 => 2.5 * 3 = 7.5
            // Element 1: hmask[1] bit 0 = 0 (-4), qs[1] bits 0..1 = 1 => q = 1 - 4 = -3 => 2.5 * -3 = -7.5
            put_u8(src, 0, 1U);
            put_u8(src, 1, 0U);
            put_u8(src, 32 + 0, 3U);
            put_u8(src, 32 + 1, 1U);
            std::vector<float> out(256);
            dequantize_row(Type::Q3_K, src, out, 256);
            check_close(out[0], 7.5F);
            check_close(out[1], -7.5F);
        }

        // Q4_K: layout = d (0..1), dmin (2..3), scales[12] (4..15), qs[128] (16..143)
        {
            std::vector<std::byte> src(144, std::byte{0});
            put_u16(src, 0, kFp16Quarter);  // d = 0.25
            put_u16(src, 2, kFp16Half);     // dmin = 0.5
            // Sub-block 0 (j=0, <4): sc = scales[0]&63 = 4, m = scales[4]&63 = 3 -> d1=1.0, m1=1.5
            // Sub-block 1 (j=1, <4): sc = scales[1]&63 = 8, m = scales[5]&63 = 1 -> d2=2.0, m2=0.5
            // Sub-block 4 (j=4, >=4): sc = (scales[8]&0xF) | ((scales[0]>>6)<<4) = 2 | (1<<4) = 18 -> d1=4.5
            //                         m  = (scales[8]>>4)  | ((scales[4]>>6)<<4) = 1 | (2<<4) = 33 -> m1=16.5
            put_u8(src, 4 + 0, static_cast<std::uint8_t>(4U | (1U << 6)));
            put_u8(src, 4 + 1, 8U);
            put_u8(src, 4 + 4, static_cast<std::uint8_t>(3U | (2U << 6)));
            put_u8(src, 4 + 5, 1U);
            put_u8(src, 4 + 8, static_cast<std::uint8_t>(2U | (1U << 4)));
            put_u8(src, 16 + 0, static_cast<std::uint8_t>(5U | (7U << 4)));  // elem 0 = 5, elem 32 = 7
            put_u8(src, 16 + 64, 4U);                                        // elem 128 = 4
            std::vector<float> out(256);
            dequantize_row(Type::Q4_K, src, out, 256);
            check_close(out[0], 1.0F * 5.0F - 1.5F);     // 3.5
            check_close(out[32], 2.0F * 7.0F - 0.5F);    // 13.5
            check_close(out[128], 4.5F * 4.0F - 16.5F);  // 1.5
        }

        // Q5_K: layout = d (0..1), dmin (2..3), scales[12] (4..15), qh[32] (16..47), qs[128] (48..175)
        {
            std::vector<std::byte> src(176, std::byte{0});
            put_u16(src, 0, kFp16Half);     // d = 0.5
            put_u16(src, 2, kFp16Quarter);  // dmin = 0.25
            put_u8(src, 4 + 0, 2U);         // d1 = 1.0
            put_u8(src, 4 + 1, 4U);         // d2 = 2.0
            put_u8(src, 4 + 4, 4U);         // m1 = 1.0
            put_u8(src, 4 + 5, 8U);         // m2 = 2.0
            put_u8(src, 16 + 0, 0x03U);     // qh[0]: bit 0 (u1=1) and bit 1 (u2=2) set -> +16 on elem 0 and elem 32
            put_u8(src, 48 + 0, static_cast<std::uint8_t>(3U | (5U << 4)));  // elem 0 = 3+16=19, elem 32 = 5+16=21
            std::vector<float> out(256);
            dequantize_row(Type::Q5_K, src, out, 256);
            check_close(out[0], 1.0F * 19.0F - 1.0F);   // 18.0
            check_close(out[32], 2.0F * 21.0F - 2.0F);  // 40.0
        }

        // Q6_K: layout = ql[128] (0..127), qh[64] (128..191), scales[16] (192..207), d (208..209)
        {
            std::vector<std::byte> src(210, std::byte{0});
            put_u16(src, 208, kFp16Half);  // d = 0.5
            // scales[0]=2, scales[2]=-3, scales[4]=4, scales[6]=1
            put_i8(src, 192 + 0, 2);
            put_i8(src, 192 + 2, -3);
            put_i8(src, 192 + 4, 4);
            put_i8(src, 192 + 6, 1);
            // l=0: ql[0] = 0x35 (q1 low=5, q3 low=3), ql[32] = 0x24 (q2 low=4, q4 low=2)
            // qh[0] = (2<<0) | (1<<2) | (3<<4) | (0<<6)
            // q1 = (5 | 32) - 32 = 5   -> 0.5 * 2  * 5   = 5.0
            // q2 = (4 | 16) - 32 = -12 -> 0.5 * -3 * -12 = 18.0
            // q3 = (3 | 48) - 32 = 19  -> 0.5 * 4  * 19  = 38.0
            // q4 = (2 | 0)  - 32 = -30 -> 0.5 * 1  * -30 = -15.0
            put_u8(src, 0, 0x35U);
            put_u8(src, 32, 0x24U);
            put_u8(src, 128, static_cast<std::uint8_t>((2U << 0) | (1U << 2) | (3U << 4)));
            std::vector<float> out(256);
            dequantize_row(Type::Q6_K, src, out, 256);
            check_close(out[0], 5.0F);
            check_close(out[32], 18.0F);
            check_close(out[64], 38.0F);
            check_close(out[96], -15.0F);
        }
    }

    TEST_CASE("dequant: I-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS)") {
        // IQ4_NL: layout = d (0..1), qs[16] (2..17); kvalues_iq4nl[0]=-127, [8]=1, [15]=113
        {
            std::vector<std::byte> src(18, std::byte{0});
            put_u16(src, 0, kFp16Half);  // d = 0.5
            put_u8(src, 2, static_cast<std::uint8_t>(0U | (15U << 4)));
            put_u8(src, 3, static_cast<std::uint8_t>(8U | (8U << 4)));
            std::vector<float> out(32);
            dequantize_row(Type::IQ4_NL, src, out, 32);
            check_close(out[0], 0.5F * -127.0F);
            check_close(out[16], 0.5F * 113.0F);
            check_close(out[1], 0.5F * 1.0F);
            check_close(out[17], 0.5F * 1.0F);
        }

        // IQ4_XS: layout = d (0..1), scales_h (2..3), scales_l[4] (4..7), qs[128] (8..135)
        {
            std::vector<std::byte> src(136, std::byte{0});
            put_u16(src, 0, kFp16Half);  // d = 0.5
            // ib=0: ls = (scales_l[0]&0xf) | ((scales_h&3)<<4) = 5 | (2<<4) = 37 => dl = 0.5 * (37 - 32) = 2.5
            put_u16(src, 2, 2U);
            put_u8(src, 4, 5U);
            put_u8(src, 8, static_cast<std::uint8_t>(15U | (0U << 4)));  // elem 0: 113, elem 16: -127
            std::vector<float> out(256);
            dequantize_row(Type::IQ4_XS, src, out, 256);
            check_close(out[0], 2.5F * 113.0F);
            check_close(out[16], 2.5F * -127.0F);
        }

        // IQ2_XXS: layout = d (0..1), qs[32*2] (2..65)
        // ib32=0: aux32[0] bytes = grid indices {1, 0, 0, 0}; aux32[1] = (3 << 28) | (1 << 0)
        // db = 1.0 * (0.5 + 3) * 0.25 = 0.875
        // iq2xxs_grid[1] = 0x080808080808082b -> bytes[0]=0x2b (43), bytes[1..7]=0x08 (8)
        // ksigns_iq2xs[1] = 129 = 0x81 -> bit 0 and bit 7 negative, bits 1..6 positive
        {
            std::vector<std::byte> src(66, std::byte{0});
            put_u16(src, 0, kFp16One);
            put_u32(src, 2, 0x00000001U);
            put_u32(src, 6, (3U << 28) | 1U);
            std::vector<float> out(256);
            dequantize_row(Type::IQ2_XXS, src, out, 256);
            check_close(out[0], -0.875F * 43.0F);
            check_close(out[1], 0.875F * 8.0F);
            check_close(out[7], -0.875F * 8.0F);
        }

        // IQ2_XS: layout = d (0..1), qs[32] u16 (2..65), scales[8] (66..73)
        // ib32=0: scales[0] = 0x21 -> db[0] = 1.0*(0.5+1)*0.25 = 0.375, db[1] = 1.0*(0.5+2)*0.25 = 0.625
        // qs[0] = 1 | (1 << 9) -> grid=iq2xs_grid[1] (bytes[0]=43, [1..7]=8), signs=ksigns_iq2xs[1]=0x81
        {
            std::vector<std::byte> src(74, std::byte{0});
            put_u16(src, 0, kFp16One);
            put_u16(src, 2, static_cast<std::uint16_t>(1U | (1U << 9)));
            put_u8(src, 66, 0x21U);
            std::vector<float> out(256);
            dequantize_row(Type::IQ2_XS, src, out, 256);
            check_close(out[0], -0.375F * 43.0F);
            check_close(out[1], 0.375F * 8.0F);
            check_close(out[7], -0.375F * 8.0F);
            check_close(out[16], 0.625F * 8.0F);
        }

        // IQ2_S: layout = d (0..1), qs[64] (2..65), qh[8] (66..73), scales[8] (74..81)
        // signs = qs + 32 (offset 34..65). scales[0] = 0x01 -> db[0]=0.375. qs[0]=1, signs[0]=0x01 (bit 0 neg)
        {
            std::vector<std::byte> src(82, std::byte{0});
            put_u16(src, 0, kFp16One);
            put_u8(src, 2, 1U);      // qs[0] -> iq2s_grid[1]: bytes[0]=43, [1..7]=8
            put_u8(src, 34, 0x01U);  // signs[0]: bit 0 neg
            put_u8(src, 74, 0x01U);  // scales[0]
            std::vector<float> out(256);
            dequantize_row(Type::IQ2_S, src, out, 256);
            check_close(out[0], -0.375F * 43.0F);
            check_close(out[1], 0.375F * 8.0F);
        }

        // IQ3_XXS: layout = d (0..1), qs[96] (2..97); scales_and_signs = qs + 64 (offset 66..97)
        // ib32=0: aux32 = (1 << 28) | 1 -> db = 1.0*(0.5+1)*0.5 = 0.75, signs = ksigns_iq2xs[1] = 0x81
        // qs[0]=1 -> iq3xxs_grid[1] = 0x04040414 -> {0x14=20, 4, 4, 4}; qs[1]=0 -> {4, 4, 4, 4}
        {
            std::vector<std::byte> src(98, std::byte{0});
            put_u16(src, 0, kFp16One);
            put_u8(src, 2, 1U);
            put_u32(src, 66, (1U << 28) | 1U);
            std::vector<float> out(256);
            dequantize_row(Type::IQ3_XXS, src, out, 256);
            check_close(out[0], -0.75F * 20.0F);
            check_close(out[1], 0.75F * 4.0F);
            check_close(out[7], -0.75F * 4.0F);
        }

        // IQ3_S: layout = d (0..1), qs[64] (2..65), qh[8] (66..73), signs[32] (74..105), scales[4] (106..109)
        // ib32=0: scales[0] = 0x21 -> db1 = 0.5*(1+2*1) = 1.5, db2 = 0.5*(1+2*2) = 2.5
        // qs[0]=1 -> iq3s_grid[1] = 0x01010103 -> {3, 1, 1, 1}, signs[0] = 0x01 (bit 0 neg)
        {
            std::vector<std::byte> src(110, std::byte{0});
            put_u16(src, 0, kFp16Half);
            put_u8(src, 2, 1U);
            put_u8(src, 74, 0x01U);
            put_u8(src, 106, 0x21U);
            std::vector<float> out(256);
            dequantize_row(Type::IQ3_S, src, out, 256);
            check_close(out[0], -1.5F * 3.0F);
            check_close(out[1], 1.5F * 1.0F);
            check_close(out[32], 2.5F * 1.0F);
        }

        // IQ1_S: layout = d (0..1), qs[32] (2..33), qh[8] u16 (34..49)
        // ib=0: d=0.5, qh[0] = (2<<12) | 0x8000 -> dl = 0.5*(2*2+1)=2.5, delta = -0.125
        // qs[0]=1 -> iq1s_grid[1] = 0xffffffffffffff01 -> int8[0]=+1, int8[1..7]=-1
        {
            std::vector<std::byte> src(50, std::byte{0});
            put_u16(src, 0, kFp16Half);
            put_u8(src, 2, 1U);
            put_u16(src, 34, static_cast<std::uint16_t>((2U << 12) | 0x8000U));
            std::vector<float> out(256);
            dequantize_row(Type::IQ1_S, src, out, 256);
            check_close(out[0], 2.5F * (1.0F - 0.125F));
            check_close(out[1], 2.5F * (-1.0F - 0.125F));
        }

        // IQ1_M: layout = qs[32] (0..31), qh[16] (32..47), scales[8] (48..55)
        // Pack d = kFp16One (0x3C00) into high 4 bits of each u16 in scales[0..3]:
        // sc[0] = (0x0<<12) | 1 (dl1 scale nibble=1 -> 2*1+1=3) | (2<<3) (dl2 scale nibble=2 -> 2*2+1=5)
        // sc[1] = (0x0<<12), sc[2] = (0xC<<12), sc[3] = (0x3<<12) => scale.u16 = 0x3C00 = 1.0
        // qs[0]=1, qh[0]=0x08 (delta[0]=-0.125)
        {
            std::vector<std::byte> src(56, std::byte{0});
            put_u8(src, 0, 1U);
            put_u8(src, 32, 0x08U);
            put_u16(src, 48, static_cast<std::uint16_t>(1U | (2U << 3)));
            put_u16(src, 50, 0x0000U);
            put_u16(src, 52, 0xC000U);
            put_u16(src, 54, 0x3000U);
            std::vector<float> out(256);
            dequantize_row(Type::IQ1_M, src, out, 256);
            check_close(out[0], 3.0F * (1.0F - 0.125F));
            check_close(out[1], 3.0F * (-1.0F - 0.125F));
            check_close(out[16], 5.0F * (-1.0F + 0.125F));
        }
    }

    TEST_CASE("dequant: multi-block K-quants and I-quants full-row verification") {
        // Every K-quant and I-quant is tested over nb = 2 blocks with non-zero bytes in all fields
        // (exercising shift > 0, second 128-element half, odd ib % 2 == 1, non-zero qh high-index bits,
        // and multi-block pointer advancement), verifying every output element against ref_k_i_elem.
        constexpr std::array<Type, 14> kTypes = {
            Type::Q2_K,
            Type::Q3_K,
            Type::Q4_K,
            Type::Q5_K,
            Type::Q6_K,
            Type::IQ4_NL,
            Type::IQ4_XS,
            Type::IQ2_XXS,
            Type::IQ2_XS,
            Type::IQ2_S,
            Type::IQ3_XXS,
            Type::IQ3_S,
            Type::IQ1_S,
            Type::IQ1_M,
        };
        constexpr std::size_t kNb = 2;
        std::uint64_t seed = 0x123456789ABCDEF0ULL;
        for (Type type : kTypes) {
            CAPTURE(type);
            const auto tr = traits(type);
            const std::size_t total_elems = kNb * tr.block_elems;
            std::vector<std::byte> src = make_pattern_bytes(kNb * tr.block_bytes, seed++);
            stamp_block_scales(type, src, 0, kFp16Half, kFp16Quarter);
            stamp_block_scales(type, src, tr.block_bytes, kFp16NegOne, kFp16Two);

            std::vector<float> out(total_elems, 0.0F);
            dequantize_row(type, src, out, total_elems);

            for (std::size_t b = 0; b < kNb; ++b) {
                const std::byte* blk = src.data() + b * tr.block_bytes;
                for (std::size_t e = 0; e < tr.block_elems; ++e) {
                    const float want = ref_k_i_elem(type, blk, e);
                    check_close(out[b * tr.block_elems + e], want);
                }
            }
        }
    }
}
