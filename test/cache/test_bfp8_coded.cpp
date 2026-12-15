// SPDX-License-Identifier: Apache-2.0

// Unit tests for on-the-fly GGML quant / BF16 / F16 / F32 -> uniform bfp8_b 1,088 B page conversion
// (012-QW4-PORTABLE-GGUF/PROMOTE-CONVERT).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "bfp8.hpp"
#include "cache/bfp8_coded.hpp"
#include "host/cpu_features.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

using namespace ttiom::cache::detail;
using ttiom::gguf::Type;
using ttiom::host::detail::CpuFeatures;
using ttiom::host::detail::ScopedCpuFeatures;
using ttiom::test::devexp::decode_bfp8_pages;

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

bool has_avx512_bfp8() {
    const auto f = ttiom::host::detail::cpu_features();
    return f.avx512f && f.avx512bw && f.avx512vl && f.f16c;
}

std::vector<std::byte> read_binary_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    REQUIRE(in.good());
    const auto size = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    std::vector<std::byte> buf(size);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size));
    REQUIRE(in.good());
    return buf;
}

// Writes a finite normal IEEE-754 fp16 value (~2^-8 .. ~2^2) into two bytes.
void write_valid_fp16(std::byte* dst, std::uint64_t& state, bool allow_negative = true) {
    const std::uint16_t sign = (allow_negative && (splitmix64(state) & 1U) != 0) ? 0x8000U : 0x0000U;
    const auto exp = static_cast<std::uint16_t>(7U + (splitmix64(state) % 11U));  // 2^-8 .. 2^2
    const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x03FFU);
    const std::uint16_t h = static_cast<std::uint16_t>(sign | (exp << 10U) | man);
    std::memcpy(dst, &h, 2);
}

// Writes a finite normal BF16 value into two bytes.
void write_valid_bf16(std::byte* dst, std::uint64_t& state) {
    const std::uint16_t sign = (splitmix64(state) & 1U) != 0 ? 0x8000U : 0x0000U;
    const auto exp = static_cast<std::uint16_t>(115U + (splitmix64(state) % 24U));
    const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x7FU);
    const std::uint16_t b = static_cast<std::uint16_t>(sign | (exp << 7U) | man);
    std::memcpy(dst, &b, 2);
}

// Generates deterministic valid raw GGUF bytes for `rows x cols` of `type` with finite normal scales
// so dequantized values stay well inside bfp8_b's valid exponent range [7, 254].
std::vector<std::byte> make_valid_gguf_matrix(Type type, std::size_t rows, std::size_t cols, std::uint64_t seed) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t blocks_per_row = cols / tr.block_elems;
    const std::size_t total_blocks = rows * blocks_per_row;
    std::vector<std::byte> out(total_blocks * tr.block_bytes);
    std::uint64_t state = seed;

    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<std::byte>(splitmix64(state) & 0xFFU);
    }

    for (std::size_t b = 0; b < total_blocks; ++b) {
        std::byte* blk = out.data() + b * tr.block_bytes;
        switch (type) {
            case Type::BF16: write_valid_bf16(blk, state); break;
            case Type::F16: write_valid_fp16(blk, state); break;
            case Type::F32: {
                const std::uint32_t sign = (splitmix64(state) & 1U) != 0 ? 0x80000000U : 0U;
                const auto exp = static_cast<std::uint32_t>(115U + (splitmix64(state) % 24U));
                const auto man = static_cast<std::uint32_t>(splitmix64(state) & 0x7FFFFFU);
                const std::uint32_t bits = sign | (exp << 23U) | man;
                std::memcpy(blk, &bits, 4);
                break;
            }
            case Type::MXFP4:
                // Valid E8M0 scale in [115, 138] -> values well within [7, 254].
                blk[0] = static_cast<std::byte>(115U + (splitmix64(state) % 24U));
                break;
            case Type::Q8_0:
            case Type::IQ4_NL:
            case Type::IQ1_S:
                // fp16 scale at byte 0.
                write_valid_fp16(blk, state, /*allow_negative=*/false);
                break;
            case Type::Q4_K:
            case Type::Q5_K:
                // fp16 d at byte 0, fp16 dmin at byte 2.
                write_valid_fp16(blk, state, /*allow_negative=*/false);
                write_valid_fp16(blk + 2, state, /*allow_negative=*/false);
                break;
            case Type::Q2_K:
                // fp16 d at byte 80, fp16 dmin at byte 82.
                write_valid_fp16(blk + 80, state, /*allow_negative=*/false);
                write_valid_fp16(blk + 82, state, /*allow_negative=*/false);
                break;
            case Type::Q3_K:
                // fp16 d at byte 108.
                write_valid_fp16(blk + 108, state, /*allow_negative=*/false);
                break;
            case Type::Q6_K:
                // fp16 d at byte 208.
                write_valid_fp16(blk + 208, state, /*allow_negative=*/false);
                break;
            default: break;
        }
    }
    return out;
}

// Independent reference bfp8_b packer matching tt-metal's bfp_simd::row_scalar<7, float>
// directly over an already-dequantized row-major fp32 matrix [rows, cols].
std::vector<std::byte> reference_pack_bfp8(std::span<const float> w, std::size_t rows, std::size_t cols) {
    const std::size_t rt = rows / 32;
    const std::size_t ct = cols / 32;
    std::vector<std::byte> out(rt * ct * kBfp8PageBytes);
    for (std::size_t tr = 0; tr < rt; ++tr) {
        for (std::size_t tc = 0; tc < ct; ++tc) {
            auto* page = reinterpret_cast<std::uint8_t*>(out.data() + (tr * ct + tc) * kBfp8PageBytes);
            for (std::size_t f = 0; f < 4; ++f) {
                for (std::size_t fr = 0; fr < 16; ++fr) {
                    const std::size_t r = 32 * tr + 16 * (f / 2) + fr;
                    const std::size_t c0 = 32 * tc + 16 * (f % 2);
                    std::uint32_t words[16];
                    std::uint32_t shared = 0;
                    for (std::size_t fc = 0; fc < 16; ++fc) {
                        std::memcpy(&words[fc], &w[r * cols + c0 + fc], 4);
                        shared = std::max(shared, (words[fc] >> 23U) & 255U);
                    }
                    page[16 * f + fr] = static_cast<std::uint8_t>(shared);
                    for (std::size_t fc = 0; fc < 16; ++fc) {
                        const std::uint32_t exp = (words[fc] >> 23U) & 255U;
                        const std::uint32_t diff = shared - exp;
                        std::uint32_t man = (words[fc] & 0x7FFFFFU) | 0x800000U;
                        man = diff >= 32U ? 0U : (man >> diff);
                        man = (man + ((1U << 16) - 1U) + ((man >> 17U) & 1U)) >> 17U;
                        man = exp != 0 ? std::min(man, 127U) : 0U;
                        const std::uint32_t code = man != 0 ? (man | ((words[fc] >> 31U) << 7U)) : 0U;
                        page[64 + 256 * f + 16 * fr + fc] = static_cast<std::uint8_t>(code);
                    }
                }
            }
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("bfp8_coded: matches tt-metal pack_as_bfp_tiles<Bfp8_b> reference fixtures bitwise") {
        const std::filesystem::path rtn_dir(TTIOM_RTN_DATA_DIR);
        const auto check_fixture = [&](const char* in_name, const char* ref_name, bool as_bf16) {
            const auto in_bytes = read_binary_file(rtn_dir / in_name);
            const auto ref_pages = read_binary_file(rtn_dir / ref_name);
            REQUIRE(in_bytes.size() == 256 * 32 * sizeof(float));
            REQUIRE(ref_pages.size() == 8 * kBfp8PageBytes);

            // Check each 32x32 tile (strip) independently; skip tiles containing subnormals/e<7 if any.
            std::size_t checked_tiles = 0;
            for (std::size_t tile = 0; tile < 8; ++tile) {
                const auto ref_tile =
                    std::span<const std::byte>(ref_pages).subspan(tile * kBfp8PageBytes, kBfp8PageBytes);
                bool valid_range = true;
                for (std::size_t e = 0; e < 64; ++e) {
                    const auto exp = std::to_integer<std::uint8_t>(ref_tile[e]);
                    if (exp != 0 && (exp < kMinValidBfp8Exp || exp > kMaxValidBfp8Exp)) {
                        valid_range = false;
                        break;
                    }
                }
                if (!valid_range) {
                    continue;
                }
                ++checked_tiles;
                const auto f32_tile =
                    std::span<const std::byte>(in_bytes).subspan(tile * 1024 * sizeof(float), 1024 * sizeof(float));
                std::vector<std::byte> src_buf;
                std::span<const std::byte> src = f32_tile;
                Type type = Type::F32;
                if (as_bf16) {
                    type = Type::BF16;
                    src_buf.resize(1024 * 2);
                    for (std::size_t i = 0; i < 1024; ++i) {
                        std::uint32_t w = 0;
                        std::memcpy(&w, f32_tile.data() + i * 4, 4);
                        const auto bf = static_cast<std::uint16_t>(w >> 16U);
                        std::memcpy(src_buf.data() + i * 2, &bf, 2);
                    }
                    src = src_buf;
                }

                std::vector<std::byte> dst_s(kBfp8PageBytes);
                REQUIRE(!bfp8_strips_from_gguf_scalar(type, src, dst_s, 32).has_value());
                CHECK(dst_s == std::vector<std::byte>(ref_tile.begin(), ref_tile.end()));

                if (has_avx512_bfp8()) {
                    std::vector<std::byte> dst_a(kBfp8PageBytes);
                    REQUIRE(!bfp8_strips_from_gguf_avx512(type, src, dst_a, 32).has_value());
                    CHECK(dst_a == dst_s);
                }
            }
            CHECK(checked_tiles > 0);
        };

        check_fixture("inputs_f32.bin", "bfp8_host_f32.bin", false);
        check_fixture("inputs_bf16.bin", "bfp8_host_bf16.bin", true);
    }

    TEST_CASE("bfp8_coded: scalar, AVX-512, and reference match across all quant types and BF16/F16/MXFP4") {
        const std::array<Type, 11> types = {
            Type::BF16,
            Type::F16,
            Type::MXFP4,
            Type::Q8_0,
            Type::Q6_K,
            Type::Q5_K,
            Type::Q4_K,
            Type::IQ4_NL,
            Type::Q3_K,
            Type::Q2_K,
            Type::IQ1_S,
        };
        constexpr std::size_t rows = 64;
        constexpr std::size_t cols = 256;  // multiple of 256 for K-quants and I-quants

        for (const Type type : types) {
            CAPTURE(ttiom::gguf::type_name(type));
            const auto src = make_valid_gguf_matrix(type, rows, cols, 1000ULL + static_cast<std::uint64_t>(type));
            const std::size_t out_bytes = (rows / 32) * bfp8_strip_bytes(cols);

            std::vector<std::byte> dst_scalar(out_bytes);
            REQUIRE(!bfp8_strips_from_gguf_scalar(type, src, dst_scalar, cols).has_value());

            // Dequantize full matrix independently and compare against reference_pack_bfp8.
            const auto tr = ttiom::gguf::traits(type);
            const std::size_t row_bytes = (cols / tr.block_elems) * tr.block_bytes;
            std::vector<float> fp32(rows * cols);
            for (std::size_t r = 0; r < rows; ++r) {
                ttiom::gguf::dequantize_row(
                    type,
                    std::span<const std::byte>(src).subspan(r * row_bytes, row_bytes),
                    std::span<float>(fp32).subspan(r * cols, cols),
                    cols);
            }
            const auto ref = reference_pack_bfp8(fp32, rows, cols);
            CHECK(dst_scalar == ref);

            // MXFP4 -> bfp8_b must be bit-exact (zero quantization loss).
            if (type == Type::MXFP4) {
                const auto decoded = decode_bfp8_pages(dst_scalar, static_cast<int>(rows), static_cast<int>(cols));
                REQUIRE(decoded.data->size() == fp32.size());
                for (std::size_t i = 0; i < fp32.size(); ++i) {
                    CHECK((*decoded.data)[i] == fp32[i]);
                }
            }

            if (has_avx512_bfp8()) {
                std::vector<std::byte> dst_avx(out_bytes);
                REQUIRE(!bfp8_strips_from_gguf_avx512(type, src, dst_avx, cols).has_value());
                CHECK(dst_avx == dst_scalar);
            }

            std::vector<std::byte> dst_dispatch(out_bytes);
            REQUIRE(!bfp8_strips_from_gguf(type, src, dst_dispatch, cols).has_value());
            CHECK(dst_dispatch == dst_scalar);

            // Runtime fallback when AVX-512 / F16C is absent.
            CpuFeatures no_avx512{};
            ScopedCpuFeatures scope(no_avx512);
            std::vector<std::byte> dst_fallback(out_bytes);
            REQUIRE(!bfp8_strips_from_gguf(type, src, dst_fallback, cols).has_value());
            CHECK(dst_fallback == dst_scalar);
        }
    }

    TEST_CASE("bfp8_coded: Qwen4 matrix shapes [512, 2048] and [2048, 512] produce P=1,024 pages bitwise identically") {
        const std::array<std::pair<std::size_t, std::size_t>, 2> shapes = {{{512, 2048}, {2048, 512}}};
        const std::array<Type, 3> types = {Type::BF16, Type::Q8_0, Type::Q4_K};
        for (const Type type : types) {
            for (const auto& [rows, cols] : shapes) {
                CAPTURE(ttiom::gguf::type_name(type));
                CAPTURE(rows);
                CAPTURE(cols);
                const auto src = make_valid_gguf_matrix(type, rows, cols, rows * 17ULL + cols);
                const std::size_t out_bytes = (rows / 32) * bfp8_strip_bytes(cols);
                REQUIRE(out_bytes == 1024 * kBfp8PageBytes);  // P = 1,024 pages = 1,114,112 B

                std::vector<std::byte> dst_scalar(out_bytes);
                REQUIRE(!bfp8_strips_from_gguf_scalar(type, src, dst_scalar, cols).has_value());

                if (has_avx512_bfp8()) {
                    std::vector<std::byte> dst_avx(out_bytes);
                    REQUIRE(!bfp8_strips_from_gguf_avx512(type, src, dst_avx, cols).has_value());
                    CHECK(dst_avx == dst_scalar);
                }
            }
        }
    }

    TEST_CASE("bfp8_coded: all-zero rows, 0x80 (-0) clearing, and boundary exponents e=7 and e=254") {
        constexpr std::size_t rows = 32;
        constexpr std::size_t cols = 32;
        std::vector<float> f32(rows * cols, 0.0F);

        // Row 0: all +0.0f; Row 1: all -0.0f.
        for (std::size_t c = 0; c < cols; ++c) {
            f32[1 * cols + c] = -0.0F;
        }
        // Row 2, left face: max exp = 127 (1.0f), tiny negative value (-1e-10f) whose quantized mantissa rounds to 0 ->
        // must be 0x00, not 0x80.
        f32[2 * cols + 0] = 1.0F;
        f32[2 * cols + 1] = -1.0e-10F;
        // Row 3, left face: boundary exponent e = 7.
        f32[3 * cols + 0] = std::bit_cast<float>(std::uint32_t{7U} << 23U);
        // Row 4, right face: boundary exponent e = 254.
        f32[4 * cols + 16] = std::bit_cast<float>((std::uint32_t{254U} << 23U) | 0x400000U);

        const auto src = std::as_bytes(std::span<const float>(f32));
        std::vector<std::byte> dst_s(kBfp8PageBytes);
        REQUIRE(!bfp8_strips_from_gguf_scalar(Type::F32, src, dst_s, cols).has_value());

        // Check all-zero rows (row 0 and row 1) have exp 0 and all codes 0x00.
        for (std::size_t r : {std::size_t{0}, std::size_t{1}}) {
            CHECK(std::to_integer<unsigned>(dst_s[r]) == 0U);
            CHECK(std::to_integer<unsigned>(dst_s[16 + r]) == 0U);
            for (std::size_t c = 0; c < 16; ++c) {
                CHECK(std::to_integer<unsigned>(dst_s[64 + 16 * r + c]) == 0U);
                CHECK(std::to_integer<unsigned>(dst_s[64 + 256 + 16 * r + c]) == 0U);
            }
        }
        // Check 0x80 never appears anywhere in the page (specifically row 2 col 1).
        CHECK(std::to_integer<unsigned>(dst_s[64 + 16 * 2 + 1]) == 0x00U);
        for (std::size_t m = 0; m < 1024; ++m) {
            CHECK(std::to_integer<unsigned>(dst_s[64 + m]) != 0x80U);
        }
        // Check boundary exponents stored as 7 and 254.
        CHECK(std::to_integer<unsigned>(dst_s[3]) == 7U);
        CHECK(std::to_integer<unsigned>(dst_s[16 + 4]) == 254U);

        if (has_avx512_bfp8()) {
            std::vector<std::byte> dst_a(kBfp8PageBytes);
            REQUIRE(!bfp8_strips_from_gguf_avx512(Type::F32, src, dst_a, cols).has_value());
            CHECK(dst_a == dst_s);
        }
    }

    TEST_CASE("bfp8_coded: out-of-range exponents (< 7) and non-finite (NaN/Inf) are rejected") {
        constexpr std::size_t rows = 32;
        constexpr std::size_t cols = 32;
        std::vector<std::byte> dst_s(kBfp8PageBytes);
        std::vector<std::byte> dst_a(kBfp8PageBytes);

        // Out-of-range nonzero exponents: e = 1, 6.
        for (const std::uint32_t bad_exp : {1U, 6U}) {
            std::vector<float> f32(rows * cols, 0.0F);
            f32[17 * cols + 20] = std::bit_cast<float>(bad_exp << 23U);
            const auto src = std::as_bytes(std::span<const float>(f32));

            const auto err_s = bfp8_strips_from_gguf_scalar(Type::F32, src, dst_s, cols);
            REQUIRE(err_s.has_value());
            CHECK(err_s->row == 17);
            CHECK(err_s->face_col == 16);
            CHECK(err_s->exp == static_cast<std::uint8_t>(bad_exp));

            if (has_avx512_bfp8()) {
                const auto err_a = bfp8_strips_from_gguf_avx512(Type::F32, src, dst_a, cols);
                REQUIRE(err_a.has_value());
                CHECK(err_a->row == 17);
                CHECK(err_a->face_col == 16);
                CHECK(err_a->exp == static_cast<std::uint8_t>(bad_exp));
            }
        }

        // Non-finite values (+Inf, -Inf, qNaN) in F32, BF16, F16, and Q8_0 fast paths.
        for (const float bad_val :
             {std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::quiet_NaN()}) {
            std::vector<float> f32(rows * cols, 1.0F);
            f32[5 * cols + 3] = bad_val;
            const auto src_f32 = std::as_bytes(std::span<const float>(f32));

            const auto err_s = bfp8_strips_from_gguf_scalar(Type::F32, src_f32, dst_s, cols);
            REQUIRE(err_s.has_value());
            CHECK(err_s->row == 5);
            CHECK(err_s->face_col == 0);
            CHECK(err_s->exp == 255);
            if (has_avx512_bfp8()) {
                const auto err_a = bfp8_strips_from_gguf_avx512(Type::F32, src_f32, dst_a, cols);
                REQUIRE(err_a.has_value());
                CHECK(err_a->row == 5);
                CHECK(err_a->face_col == 0);
                CHECK(err_a->exp == 255);
            }

            // BF16 fast path.
            std::vector<std::uint16_t> bf16(rows * cols, 0x3F80U);
            bf16[5 * cols + 3] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(bad_val) >> 16U);
            const auto src_bf16 = std::as_bytes(std::span<const std::uint16_t>(bf16));
            REQUIRE(bfp8_strips_from_gguf_scalar(Type::BF16, src_bf16, dst_s, cols).has_value());
            if (has_avx512_bfp8()) {
                const auto err_a = bfp8_strips_from_gguf_avx512(Type::BF16, src_bf16, dst_a, cols);
                REQUIRE(err_a.has_value());
                CHECK(err_a->exp == 255);
            }
        }

        // F16 Inf/NaN fast path.
        for (const std::uint16_t bad_f16 : {std::uint16_t{0x7C00U}, std::uint16_t{0x7E00U}}) {
            std::vector<std::uint16_t> f16(rows * cols, 0x3C00U);
            f16[9 * cols + 18] = bad_f16;
            const auto src_f16 = std::as_bytes(std::span<const std::uint16_t>(f16));
            const auto err_s = bfp8_strips_from_gguf_scalar(Type::F16, src_f16, dst_s, cols);
            REQUIRE(err_s.has_value());
            CHECK(err_s->row == 9);
            CHECK(err_s->face_col == 16);
            CHECK(err_s->exp == 255);
            if (has_avx512_bfp8()) {
                const auto err_a = bfp8_strips_from_gguf_avx512(Type::F16, src_f16, dst_a, cols);
                REQUIRE(err_a.has_value());
                CHECK(err_a->row == 9);
                CHECK(err_a->face_col == 16);
                CHECK(err_a->exp == 255);
            }
        }

        // Q8_0 Inf scale fast path.
        {
            auto q8 = make_valid_gguf_matrix(Type::Q8_0, rows, cols, 42);
            const std::uint16_t inf_f16 = 0x7C00U;
            std::memcpy(q8.data() + 11 * 34, &inf_f16, 2);
            const auto err_s = bfp8_strips_from_gguf_scalar(Type::Q8_0, q8, dst_s, cols);
            REQUIRE(err_s.has_value());
            CHECK(err_s->row == 11);
            CHECK(err_s->exp == 255);
            if (has_avx512_bfp8()) {
                const auto err_a = bfp8_strips_from_gguf_avx512(Type::Q8_0, q8, dst_a, cols);
                REQUIRE(err_a.has_value());
                CHECK(err_a->row == 11);
                CHECK(err_a->exp == 255);
            }
        }
    }

    TEST_CASE("bfp8_coded: preconditions reject invalid types, cols, or mismatched strip sizes") {
        std::vector<std::byte> src(gguf_strip_bytes(Type::BF16, 32));
        std::vector<std::byte> dst(bfp8_strip_bytes(32));
        std::vector<std::byte> small(16);

        CHECK(!is_bfp8_convertible(Type::I8));
        CHECK(!is_bfp8_convertible(Type::I32));
        CHECK(!is_bfp8_convertible(Type::I64));
        CHECK_THROWS_AS(bfp8_strips_from_gguf(Type::I32, src, dst, 32), std::invalid_argument);
        CHECK_THROWS_AS(bfp8_strips_from_gguf(Type::BF16, src, dst, 0), std::invalid_argument);
        CHECK_THROWS_AS(bfp8_strips_from_gguf(Type::BF16, src, dst, 16), std::invalid_argument);
        CHECK_THROWS_AS(bfp8_strips_from_gguf(Type::Q4_K, src, dst, 32), std::invalid_argument);  // block_elems = 256
        CHECK_THROWS_AS(bfp8_strips_from_gguf(Type::BF16, src, small, 32), std::invalid_argument);
        CHECK_THROWS_AS(bfp8_strips_from_gguf(Type::BF16, small, dst, 32), std::invalid_argument);
        CHECK(!bfp8_strips_from_gguf(Type::BF16, {}, {}, 32).has_value());
    }
}
