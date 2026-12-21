// SPDX-License-Identifier: Apache-2.0

// Host unit tests for GGUF EmbeddingTable loading and dense TILED_NFACES tilization.

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "dense/embedding.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace fs = std::filesystem;
using ttiom::GgufSet;
using ttiom::dense::EmbeddingTable;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;

fs::path temp_dir() {
    if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
        return fs::path(d);
    }
    return fs::temp_directory_path();
}

struct ScopedFile {
    fs::path path;
    ~ScopedFile() { fs::remove(path); }
};

std::uint16_t f32_to_bf16(float v) {
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t h = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
    return h == 0x8000U ? std::uint16_t{0} : h;
}

std::uint16_t f32_to_f16(float v) {
    // Simple exact encoder for normal test values (|v| in [2^-14, 65504] or 0).
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t sign = static_cast<std::uint16_t>((b >> 16) & 0x8000U);
    const int exp = static_cast<int>((b >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = (b >> 13) & 0x3FFU;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

// Writes a minimal valid qwen4exp GGUF with 1 layer and 1 expert so GgufSet opens it.
void add_min_qwen4_header(GgufWriter& w, std::uint32_t hidden = 256, std::uint32_t inter = 256) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", 1);
    w.add_u32("qwen4exp.expert_count", 1);
    w.add_u32("qwen4exp.embedding_length", hidden);
    w.add_u32("qwen4exp.expert_feed_forward_length", inter);
    w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {hidden, inter, 1});
    w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {hidden, inter, 1});
    w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {inter, hidden, 1});
}

// Encodes valid zero-free / finite payloads for representative quant types (width must be 256).
std::vector<std::byte> make_quant_payload(Type type, std::uint32_t vocab, std::uint32_t width) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t row_bytes = (width / tr.block_elems) * tr.block_bytes;
    std::vector<std::byte> buf(std::size_t{vocab} * row_bytes, std::byte{0});
    if (type == Type::MXFP4) {
        // E8M0 scale = 127 (2^0 = 1.0), nibbles = 0x21 (elements 1.0, 2.0) etc.
        for (std::size_t b = 0; b < buf.size(); b += 17) {
            buf[b] = static_cast<std::byte>(127);
            for (std::size_t j = 1; j < 17; ++j) {
                buf[b + j] = static_cast<std::byte>(((b + j) & 0x7U) | ((((b + j + 1) & 0x7U)) << 4));
            }
        }
    } else if (type == Type::Q8_0) {
        // f16 scale = 0.25f (0x3400), followed by 32 int8 quants.
        const std::uint16_t d = f32_to_f16(0.25f);
        for (std::size_t b = 0; b < buf.size(); b += 34) {
            std::memcpy(buf.data() + b, &d, 2);
            for (std::size_t j = 0; j < 32; ++j) {
                buf[b + 2 + j] = static_cast<std::byte>(static_cast<std::int8_t>(static_cast<int>(j) - 16));
            }
        }
    } else if (type == Type::Q4_K) {
        // f16 d = 0.5f, f16 dmin = 0.125f, scales & qs non-zero.
        const std::uint16_t d = f32_to_f16(0.5f);
        const std::uint16_t dmin = f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 144) {
            std::memcpy(buf.data() + b, &d, 2);
            std::memcpy(buf.data() + b + 2, &dmin, 2);
            for (std::size_t j = 4; j < 144; ++j) {
                buf[b + j] = static_cast<std::byte>((b + j) & 0x3FU);
            }
        }
    } else if (type == Type::Q6_K) {
        // 128 ql, 64 qh, 16 scales (int8), 2 f16 d at offset 208.
        const std::uint16_t d = f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 210) {
            for (std::size_t j = 0; j < 192; ++j) {
                buf[b + j] = static_cast<std::byte>((b + j * 7) & 0xFFU);
            }
            for (std::size_t j = 192; j < 208; ++j) {
                buf[b + j] = static_cast<std::byte>(static_cast<std::int8_t>(2));
            }
            std::memcpy(buf.data() + b + 208, &d, 2);
        }
    }
    return buf;
}

}  // namespace

TEST_CASE("EmbeddingTable::load(GgufSet): BF16, F32, F16, and -0 canonicalization") {
    constexpr std::uint32_t kWidth = 32;
    constexpr std::uint32_t kVocab = 4;
    const ScopedFile file{temp_dir() / "test_emb_unquant.gguf"};

    // BF16 with -0.0 (0x8000) canonicalized to +0.0 (0x0000).
    {
        std::vector<std::byte> payload(std::size_t{kVocab} * kWidth * 2);
        std::vector<std::uint16_t> expected(std::size_t{kVocab} * kWidth);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const std::uint16_t h =
                (i == 5) ? std::uint16_t{0x8000U} : f32_to_bf16((static_cast<float>(i) * 0.25f) - 4.0f);
            std::memcpy(payload.data() + (i * 2), &h, 2);
            expected[i] = (i == 5) ? std::uint16_t{0x0000U} : h;
        }
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::BF16, {kWidth, kVocab}, payload);
        w.write(file.path);

        const GgufSet set(file.path);
        const EmbeddingTable emb = EmbeddingTable::load(set);
        CHECK(emb.vocab() == static_cast<int>(kVocab));
        CHECK(emb.width() == static_cast<int>(kWidth));
        std::vector<std::byte> gathered(2 * emb.row_bytes());
        const std::vector<std::int32_t> tokens{3, 0};
        emb.gather(tokens, gathered);
        for (std::size_t c = 0; c < kWidth; ++c) {
            std::uint16_t got0 = 0, got1 = 0;
            std::memcpy(&got0, gathered.data() + (c * 2), 2);
            std::memcpy(&got1, gathered.data() + emb.row_bytes() + (c * 2), 2);
            CHECK(got0 == expected[3 * kWidth + c]);
            CHECK(got1 == expected[0 * kWidth + c]);
        }
    }

    // F32 -> BF16 RNE + -0 canonicalization.
    {
        std::vector<std::byte> payload(std::size_t{kVocab} * kWidth * 4);
        std::vector<std::uint16_t> expected(std::size_t{kVocab} * kWidth);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const float v = (i == 3) ? -0.0f : (static_cast<float>(i) * 0.125f - 2.0f);
            std::memcpy(payload.data() + (i * 4), &v, 4);
            expected[i] = f32_to_bf16(v);
        }
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::F32, {kWidth, kVocab}, payload);
        w.write(file.path);

        const EmbeddingTable emb = EmbeddingTable::load(GgufSet(file.path));
        std::vector<std::byte> gathered(emb.row_bytes());
        const std::vector<std::int32_t> tokens{0};
        emb.gather(tokens, gathered);
        for (std::size_t c = 0; c < kWidth; ++c) {
            std::uint16_t got = 0;
            std::memcpy(&got, gathered.data() + (c * 2), 2);
            CHECK(got == expected[c]);
        }
    }

    // F16 -> BF16.
    {
        std::vector<std::byte> payload(std::size_t{kVocab} * kWidth * 2);
        std::vector<std::uint16_t> expected(std::size_t{kVocab} * kWidth);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const float v = static_cast<float>(static_cast<int>(i) - 64) * 0.5f;
            const std::uint16_t f16 = f32_to_f16(v);
            std::memcpy(payload.data() + (i * 2), &f16, 2);
            expected[i] = f32_to_bf16(v);
        }
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::F16, {kWidth, kVocab}, payload);
        w.write(file.path);

        const EmbeddingTable emb = EmbeddingTable::load(GgufSet(file.path));
        std::vector<std::byte> gathered(emb.row_bytes());
        const std::vector<std::int32_t> tokens{2};
        emb.gather(tokens, gathered);
        for (std::size_t c = 0; c < kWidth; ++c) {
            std::uint16_t got = 0;
            std::memcpy(&got, gathered.data() + (c * 2), 2);
            CHECK(got == expected[2 * kWidth + c]);
        }
    }
}

TEST_CASE("EmbeddingTable::load(GgufSet): quantized GGML types (Q8_0, Q6_K, Q4_K, MXFP4)") {
    constexpr std::uint32_t kWidth = 256;
    constexpr std::uint32_t kVocab = 3;
    const ScopedFile file{temp_dir() / "test_emb_quant.gguf"};

    for (const Type type : {Type::Q8_0, Type::Q6_K, Type::Q4_K, Type::MXFP4}) {
        CAPTURE(ttiom::gguf::type_name(type));
        const std::vector<std::byte> payload = make_quant_payload(type, kVocab, kWidth);
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", type, {kWidth, kVocab}, payload);
        w.write(file.path);

        const EmbeddingTable emb = EmbeddingTable::load(GgufSet(file.path));
        CHECK(emb.vocab() == static_cast<int>(kVocab));
        CHECK(emb.width() == static_cast<int>(kWidth));

        const std::size_t src_row_bytes = payload.size() / kVocab;
        std::vector<float> ref_row(kWidth);
        std::vector<std::byte> gathered(emb.row_bytes());
        for (std::uint32_t r = 0; r < kVocab; ++r) {
            const std::vector<std::int32_t> tokens{static_cast<std::int32_t>(r)};
            emb.gather(tokens, gathered);
            ttiom::gguf::dequantize_row(
                type, std::span(payload).subspan(r * src_row_bytes, src_row_bytes), ref_row, kWidth);
            for (std::uint32_t c = 0; c < kWidth; ++c) {
                std::uint16_t got = 0;
                std::memcpy(&got, gathered.data() + (c * 2), 2);
                CHECK(got == f32_to_bf16(ref_row[c]));
            }
        }
    }
}

TEST_CASE("EmbeddingTable::load(GgufSet): rejects missing, invalid rank/type, and non-finite values") {
    const ScopedFile file{temp_dir() / "test_emb_errors.gguf"};

    // Missing token_embd.weight.
    {
        GgufWriter w;
        add_min_qwen4_header(w);
        w.write(file.path);
        CHECK_THROWS_AS((void)EmbeddingTable::load(GgufSet(file.path)), std::invalid_argument);
    }

    // Wrong rank (1-D).
    {
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::BF16, {64});
        w.write(file.path);
        CHECK_THROWS_AS((void)EmbeddingTable::load(GgufSet(file.path)), std::invalid_argument);
    }

    // Unsupported type (I32).
    {
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::I32, {32, 4});
        w.write(file.path);
        CHECK_THROWS_AS((void)EmbeddingTable::load(GgufSet(file.path)), std::invalid_argument);
    }

    // Non-finite BF16 (NaN).
    {
        std::vector<std::byte> payload(32 * 2 * 2, std::byte{0});
        const std::uint16_t nan_bf16 = 0x7FC0U;
        std::memcpy(payload.data() + 6, &nan_bf16, 2);
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::BF16, {32, 2}, payload);
        w.write(file.path);
        CHECK_THROWS_AS((void)EmbeddingTable::load(GgufSet(file.path)), std::invalid_argument);
    }

    // Non-finite F32 (Inf).
    {
        std::vector<std::byte> payload(32 * 2 * 4, std::byte{0});
        const float inf = std::numeric_limits<float>::infinity();
        std::memcpy(payload.data() + 12, &inf, 4);
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::F32, {32, 2}, payload);
        w.write(file.path);
        CHECK_THROWS_AS((void)EmbeddingTable::load(GgufSet(file.path)), std::invalid_argument);
    }
}

namespace {

// Reference TILED_NFACES index formula from docs/formats.md § Dense TILED_NFACES tile layout.
template <typename T>
T read_tiled(std::span<const std::byte> tiled, std::uint32_t ct, std::uint32_t r, std::uint32_t c) {
    const std::uint32_t t = ((r / 32U) * ct) + (c / 32U);
    const std::uint32_t i = r % 32U;
    const std::uint32_t j = c % 32U;
    const std::uint32_t f = (2U * (i / 16U)) + (j / 16U);
    const std::uint32_t m = (256U * f) + (16U * (i % 16U)) + (j % 16U);
    const std::size_t off = (std::size_t{t} * 1024U + m) * sizeof(T);
    T val{};
    std::memcpy(&val, tiled.data() + off, sizeof(T));
    return val;
}

}  // namespace

TEST_CASE("dense::tilize: nk/kn bf16 and fp32 with non-tile-aligned dims and column padding") {
    // 1. nk bf16: [5, 37] -> [32, 64] tiles.
    {
        constexpr std::uint32_t R = 5, C = 37;
        std::vector<std::uint16_t> src(std::size_t{R} * C);
        for (std::size_t i = 0; i < src.size(); ++i) {
            src[i] = f32_to_bf16(static_cast<float>(i) * 0.5f - 20.0f);
        }
        std::vector<std::byte> out;
        ttiom::dense::tilize_nk_bf16(std::as_bytes(std::span(src)), R, C, out);
        REQUIRE(out.size() == 2U * ttiom::dense::kBf16TileBytes);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t c = 0; c < 64U; ++c) {
                const std::uint16_t want = (r < R && c < C) ? src[std::size_t{r} * C + c] : std::uint16_t{0};
                CHECK(read_tiled<std::uint16_t>(out, 2U, r, c) == want);
            }
        }
    }

    // 2. nk f32: [3, 35] -> [32, 64] tiles.
    {
        constexpr std::uint32_t R = 3, C = 35;
        std::vector<float> src(std::size_t{R} * C);
        for (std::size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<float>(i) * 0.25f - 10.0f;
        }
        std::vector<std::byte> out;
        ttiom::dense::tilize_nk_f32(std::as_bytes(std::span(src)), R, C, out);
        REQUIRE(out.size() == 2U * ttiom::dense::kFp32TileBytes);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t c = 0; c < 64U; ++c) {
                const float want = (r < R && c < C) ? src[std::size_t{r} * C + c] : 0.0f;
                CHECK(read_tiled<float>(out, 2U, r, c) == want);
            }
        }
    }

    // 3. kn bf16 with column padding: [valid_n=19, K=35] -> [K=35, padded_n=64] -> [64, 64] tiles.
    {
        constexpr std::uint32_t K = 35, valid_n = 19, padded_n = 64;
        std::vector<std::uint16_t> src(std::size_t{valid_n} * K);
        for (std::uint32_t n = 0; n < valid_n; ++n) {
            for (std::uint32_t k = 0; k < K; ++k) {
                src[std::size_t{n} * K + k] = f32_to_bf16(static_cast<float>(n * 100 + k) * 0.125f);
            }
        }
        std::vector<std::byte> out;
        ttiom::dense::tilize_kn_bf16(std::as_bytes(std::span(src)), K, valid_n, padded_n, out);
        REQUIRE(out.size() == 4U * ttiom::dense::kBf16TileBytes);
        for (std::uint32_t r = 0; r < 64U; ++r) {
            for (std::uint32_t c = 0; c < 64U; ++c) {
                const std::uint16_t want = (r < K && c < valid_n) ? src[std::size_t{c} * K + r] : std::uint16_t{0};
                CHECK(read_tiled<std::uint16_t>(out, 2U, r, c) == want);
            }
        }
    }

    // 4. kn f32: [valid_n=17, K=33] -> [K=33, padded_n=32] -> [64, 32] tiles.
    {
        constexpr std::uint32_t K = 33, valid_n = 17, padded_n = 32;
        std::vector<float> src(std::size_t{valid_n} * K);
        for (std::size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<float>(i) * 0.0625f;
        }
        std::vector<std::byte> out;
        ttiom::dense::tilize_kn_f32(std::as_bytes(std::span(src)), K, valid_n, padded_n, out);
        REQUIRE(out.size() == 2U * ttiom::dense::kFp32TileBytes);
        for (std::uint32_t r = 0; r < 64U; ++r) {
            for (std::uint32_t c = 0; c < 32U; ++c) {
                const float want = (r < K && c < valid_n) ? src[std::size_t{c} * K + r] : 0.0f;
                CHECK(read_tiled<float>(out, 1U, r, c) == want);
            }
        }
    }
}

TEST_CASE("dense::dequantize_rows: quant types, -0 canonicalization, and non-finite rejection") {
    // MXFP4 & Q8_0 dequantize_rows_to_bf16 matches gguf::dequantize_row + RNE.
    for (const Type type : {Type::MXFP4, Type::Q8_0, Type::Q4_K, Type::Q6_K}) {
        CAPTURE(ttiom::gguf::type_name(type));
        constexpr std::uint32_t rows = 3, cols = 256;
        const std::vector<std::byte> payload = make_quant_payload(type, rows, cols);
        std::vector<float> f32_out;
        std::vector<std::byte> bf16_out;
        ttiom::dense::dequantize_rows_to_f32(type, payload, rows, cols, f32_out);
        ttiom::dense::dequantize_rows_to_bf16(type, payload, rows, cols, bf16_out);
        REQUIRE(f32_out.size() == std::size_t{rows} * cols);
        REQUIRE(bf16_out.size() == std::size_t{rows} * cols * 2U);
        for (std::size_t i = 0; i < f32_out.size(); ++i) {
            std::uint16_t got = 0;
            std::memcpy(&got, bf16_out.data() + (i * 2U), 2U);
            CHECK(got == f32_to_bf16(f32_out[i]));
        }
    }

    // -0.0f canonicalized to +0.0f in both f32 and bf16.
    {
        const std::vector<float> src{-0.0f, 1.5f, -0.0f, -2.0f};
        std::vector<float> f32_out;
        std::vector<std::byte> bf16_out;
        ttiom::dense::dequantize_rows_to_f32(Type::F32, std::as_bytes(std::span(src)), 2U, 2U, f32_out);
        ttiom::dense::dequantize_rows_to_bf16(Type::F32, std::as_bytes(std::span(src)), 2U, 2U, bf16_out);
        CHECK(std::bit_cast<std::uint32_t>(f32_out[0]) == 0U);
        CHECK(std::bit_cast<std::uint32_t>(f32_out[2]) == 0U);
        std::uint16_t b0 = 1;
        std::memcpy(&b0, bf16_out.data(), 2U);
        CHECK(b0 == 0U);
    }

    // NaN/Inf rejected.
    {
        const std::vector<float> bad{1.0f, std::numeric_limits<float>::quiet_NaN()};
        std::vector<float> f32_out;
        std::vector<std::byte> bf16_out;
        CHECK_THROWS_AS(
            ttiom::dense::dequantize_rows_to_f32(Type::F32, std::as_bytes(std::span(bad)), 1U, 2U, f32_out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ttiom::dense::dequantize_rows_to_bf16(Type::F32, std::as_bytes(std::span(bad)), 1U, 2U, bf16_out),
            std::invalid_argument);
    }
}

TEST_CASE("dense::resolve_matrix_plan: today's layouts, byte stages and fallback reasons") {
    using namespace ttiom::dense;
    const DensePolicy base_policy;
    const MatrixConstraints constraints{.dram_banks = 8, .dram_cores = 110};

    // Interleaved [1, 256] bf16: one tile row, eight tile columns.
    {
        MatrixRequest req;
        req.internal_name = "layers.0.linear_attn.norm.weight";
        req.family = "norm";
        req.rows = 1;
        req.cols = 256;
        const MatrixPlan plan = resolve_matrix_plan(req, base_policy, constraints);
        validate_matrix_plan(plan);
        CHECK(plan.logical == LogicalFormat::Bf16);
        CHECK(plan.storage == ttnn::DataType::BFLOAT16);
        CHECK(plan.fidelity == Fidelity::HiFi4);
        CHECK(plan.layout.kind == LayoutKind::Interleaved);
        CHECK(plan.layout.k_tiles == 1U);
        CHECK(plan.layout.n_tiles == 8U);
        CHECK(plan.layout.padded_rows == 32U);
        CHECK(plan.layout.padded_cols == 256U);
        CHECK(plan.useful_bytes == 512U);
        CHECK(plan.tile_bytes == 8U * 2048U);
        CHECK(plan.chunk_bytes == 8U * 2048U);
        CHECK(plan.bank_bytes == 8U * 2048U);
        CHECK(plan.padded_bytes == 8U * 2048U);
        CHECK(plan.fallback_reason.empty());
    }

    // Width-sharded [256, 384] (12 N tiles -> 16 with 2 readers over 8 banks; pads=true).
    {
        MatrixRequest req;
        req.internal_name = "layers.0.linear_attn.in_proj_z.weight";
        req.family = "gdn_z";
        req.rows = 256;
        req.cols = 384;
        req.layout = LayoutKind::WidthSharded;
        req.stream_eligible = true;
        const MatrixConstraints sharded{8, 110, 2, 1, ttnn::DataType::FLOAT32, true};
        const MatrixPlan plan = resolve_matrix_plan(req, base_policy, sharded);
        validate_matrix_plan(plan);
        CHECK(plan.layout.kind == LayoutKind::WidthSharded);
        CHECK(plan.layout.banks == 8U);
        CHECK(plan.layout.readers == 2U);
        CHECK(plan.layout.chunks == 1U);
        CHECK(plan.layout.chunk_tiles == 16U);
        CHECK(plan.layout.k_tiles == 8U);
        CHECK(plan.layout.n_tiles == 12U);
        CHECK(plan.layout.padded_rows == 256U);
        CHECK(plan.layout.padded_cols == 512U);
        CHECK(plan.useful_bytes == 256U * 384U * 2U);
        CHECK(plan.tile_bytes == 8U * 12U * 2048U);
        CHECK(plan.chunk_bytes == 8U * 12U * 2048U);
        CHECK(plan.bank_bytes == 8U * 16U * 2048U);
        CHECK(plan.padded_bytes == 8U * 16U * 2048U);
    }

    // Bank-order [512, 960] (30 N tiles -> 4 per bank over 8 banks).
    {
        MatrixRequest req;
        req.internal_name = "layers.0.attn_hyper_connection.input_mix_weight_up.weight";
        req.family = "gr_hc";
        req.rows = 512;
        req.cols = 960;
        req.layout = LayoutKind::BankOrder;
        const MatrixPlan plan = resolve_matrix_plan(req, base_policy, constraints);
        validate_matrix_plan(plan);
        CHECK(plan.layout.kind == LayoutKind::BankOrder);
        CHECK(plan.layout.banks == 8U);
        CHECK(plan.layout.nt_per_bank == 4U);
        CHECK(plan.layout.padded_rows == 512U);
        CHECK(plan.layout.padded_cols == 1024U);
        CHECK(plan.useful_bytes == 512U * 960U * 2U);
        CHECK(plan.tile_bytes == 16U * 30U * 2048U);
        CHECK(plan.chunk_bytes == plan.tile_bytes);
        CHECK(plan.bank_bytes == 16U * 8U * 4U * 2048U);
        CHECK(plan.padded_bytes == plan.bank_bytes);
    }

    // Fused GR down: [512, 34] -> 64 padded columns.
    {
        MatrixRequest req;
        req.internal_name = "layers.0.attn_hyper_connection.down_inject.weight";
        req.family = "gr_hc";
        req.rows = 512;
        req.cols = 34;
        req.layout = LayoutKind::FusedGrDown;
        const MatrixPlan plan = resolve_matrix_plan(req, base_policy, constraints);
        validate_matrix_plan(plan);
        CHECK(plan.layout.kind == LayoutKind::FusedGrDown);
        CHECK(plan.layout.padded_rows == 512U);
        CHECK(plan.layout.padded_cols == 64U);
        CHECK(plan.useful_bytes == 512U * 34U * 2U);
        CHECK(plan.tile_bytes == 16U * 2U * 2048U);
        CHECK(plan.padded_bytes == 16U * 2U * 2048U);
    }

    // Policy requests without a producer/consumer in this leaf fall back and record their reasons.
    {
        MatrixRequest req;
        req.internal_name = "layers.0.linear_attn.in_proj_qkv.weight";
        req.family = "gdn_qkv";
        req.rows = 256;
        req.cols = 512;
        req.layout = LayoutKind::WidthSharded;
        req.stream_eligible = true;
        req.sources = {
            MatrixSource{.type = Type::MXFP4, .dims = {256, 512}},
            MatrixSource{.type = Type::BF16, .dims = {256, 512}}};
        const MatrixConstraints sharded{8, 110, 2, 1, ttnn::DataType::FLOAT32, false};

        const DensePolicy stream = parse_dense_policy(true, true, false, false, "", "");
        const MatrixPlan p1 = resolve_matrix_plan(req, stream, sharded);
        CHECK(p1.layout.kind == LayoutKind::WidthSharded);
        CHECK(p1.layout.k_order == KOrder::Standard);
        CHECK(p1.fallback_reason.find("qwen4.dense_stream") != std::string::npos);
        CHECK(p1.fallback_reason.find("qwen4.dense_reordered") != std::string::npos);

        const DensePolicy auto8 = parse_dense_policy(false, false, true, false, "", "");
        const MatrixPlan p2 = resolve_matrix_plan(req, auto8, sharded);
        CHECK(p2.logical == LogicalFormat::Bf16);
        CHECK(p2.fallback_reason.find("qwen4.dense_auto_bfp8") != std::string::npos);
        CHECK(p2.fallback_reason.find("mixed source types (MXFP4,BF16)") != std::string::npos);

        MatrixRequest q8 = req;
        q8.sources = {MatrixSource{.type = Type::Q8_0, .dims = {256, 512}}};
        q8.family = "lm_head";
        const DensePolicy q8p = parse_dense_policy(false, false, false, true, "", "");
        const MatrixPlan p3 = resolve_matrix_plan(q8, q8p, sharded);
        CHECK(p3.logical == LogicalFormat::Bf16);
        CHECK(p3.fallback_reason.find("qwen4.dense_q8_codes") != std::string::npos);

        MatrixRequest bf16 = req;
        bf16.sources = {MatrixSource{.type = Type::BF16, .dims = {256, 512}}};
        bf16.family = "gdn_z";
        const DensePolicy lossy = parse_dense_policy(false, false, false, false, "gdn_z,shared", "gdn_z=hifi2");
        const MatrixPlan p4 = resolve_matrix_plan(bf16, lossy, sharded);
        CHECK(p4.fidelity == Fidelity::HiFi4);  // fallback keeps today's plan
        CHECK(p4.fallback_reason.find("qwen4.dense_lossy: bfp8_b producer unavailable") != std::string::npos);

        bf16.family = "shared";
        const MatrixPlan p5 = resolve_matrix_plan(bf16, lossy, sharded);
        CHECK(p5.fallback_reason.find("qwen4.dense_lossy: q8_code producer unavailable") != std::string::npos);

        // Lossy applies only to BF16 sources; Q4_K is not requested as lossy (auto_bfp8 is off).
        MatrixRequest q4 = req;
        q4.sources = {MatrixSource{.type = Type::Q4_K, .dims = {256, 512}}};
        q4.family = "gdn_z";
        const MatrixPlan p6 = resolve_matrix_plan(q4, lossy, sharded);
        CHECK(p6.fallback_reason.empty());

        // Protected family keeps its precision.
        MatrixRequest router = req;
        router.family = "router";
        router.sources = {MatrixSource{.type = Type::MXFP4, .dims = {256, 512}}};
        const MatrixPlan p7 = resolve_matrix_plan(router, auto8, sharded);
        CHECK(p7.fallback_reason.empty());
        CHECK(p7.logical == LogicalFormat::Bf16);

        // A bank-order Fused/GR matrix satisfies dense_stream without a fallback reason, and still records reordered.
        MatrixRequest bank;
        bank.internal_name = "layers.0.attn_hyper_connection.input_mix_weight_up.weight";
        bank.family = "gr_hc";
        bank.rows = 256;
        bank.cols = 512;
        bank.layout = LayoutKind::BankOrder;
        bank.stream_eligible = true;
        const MatrixPlan p8 = resolve_matrix_plan(bank, stream, constraints);
        CHECK(p8.fallback_reason.find("qwen4.dense_stream") == std::string::npos);
        CHECK(p8.fallback_reason.find("qwen4.dense_reordered") != std::string::npos);

        // A matrix with a non-tile dimension is not a dense_stream / dense_reordered request site.
        MatrixRequest narrow;
        narrow.internal_name = "layers.0.attn_hyper_connection.hc_norm.weight";
        narrow.family = "norm";
        narrow.rows = 128;
        narrow.cols = 40;
        narrow.sources = {MatrixSource{.type = Type::BF16, .dims = {128, 40}}};
        const MatrixPlan p9 = resolve_matrix_plan(narrow, stream, MatrixConstraints{});
        CHECK(p9.fallback_reason.empty());
    }
}

TEST_CASE("dense::parse_dense_policy: canonical vocabulary, validation and parsing rules") {
    using namespace ttiom::dense;
    const DensePolicy p = parse_dense_policy(
        true, true, true, true, "shared,gdn_z,lm_head,qsa_k", "shared=hifi4,gdn_z=hifi2,lm_head=lofi");
    CHECK(p.lossy == std::vector<std::string>{"qsa_k", "lm_head", "gdn_z", "shared"});
    REQUIRE(p.lossy_fidelity.size() == 3U);
    CHECK(p.lossy_fidelity[0] == std::pair<std::string, Fidelity>{"lm_head", Fidelity::LoFi});
    CHECK(p.lossy_fidelity[1] == std::pair<std::string, Fidelity>{"gdn_z", Fidelity::HiFi2});
    CHECK(p.lossy_fidelity[2] == std::pair<std::string, Fidelity>{"shared", Fidelity::HiFi4});

    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "bogus", ""), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "gdn_z,gdn_z", ""), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "gdn_z,", ""), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "", "gdn_z=hifi2"), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "gdn_z", "gdn_z=fast"), std::invalid_argument);
    CHECK_THROWS_AS(
        parse_dense_policy(true, false, false, false, "gdn_z", "gdn_z=hifi2,gdn_z=lofi"), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "shared", "shared=hifi2"), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(true, false, false, false, "gdn_z", "gdn_z=hifi2=hifi4"), std::invalid_argument);
    CHECK_THROWS_AS(parse_dense_policy(false, true, false, false, "", ""), std::invalid_argument);

    // engine::Config and parse_dense_policy share these canonicalizers and subset check.
    CHECK(canonical_dense_lossy("shared,qsa_k") == "qsa_k,shared");
    CHECK(canonical_dense_lossy("").empty());
    CHECK(canonical_dense_lossy_fidelity("shared=hifi4,gdn_z=hifi2") == "gdn_z=hifi2,shared=hifi4");
    CHECK(canonical_dense_lossy_fidelity("").empty());
    CHECK_THROWS_AS(canonical_dense_lossy("bogus"), std::invalid_argument);
    CHECK_THROWS_AS(canonical_dense_lossy_fidelity("gdn_z=hifi2=hifi4"), std::invalid_argument);
    CHECK_NOTHROW(check_dense_lossy_fidelity_subset("shared,qsa_k", "shared=hifi4"));
    CHECK_THROWS_AS(check_dense_lossy_fidelity_subset("qsa_k", "gdn_z=hifi2"), std::invalid_argument);
}

TEST_CASE("dense::validate_matrix_plan: rejects storage, dims, layout and byte mismatches") {
    using namespace ttiom::dense;
    MatrixRequest req;
    req.internal_name = "layers.0.mlp.shared_expert.gate_proj.weight";
    req.family = "shared";
    req.rows = 256;
    req.cols = 512;
    const MatrixPlan good = resolve_matrix_plan(req, DensePolicy{}, MatrixConstraints{});
    validate_matrix_plan(good);

    MatrixPlan bad = good;
    bad.resolved = false;
    CHECK_THROWS_WITH_AS(validate_matrix_plan(bad), doctest::Contains("not resolved"), std::invalid_argument);

    bad = good;
    bad.storage = ttnn::DataType::FLOAT32;
    CHECK_THROWS_AS(validate_matrix_plan(bad), std::invalid_argument);

    bad = good;
    bad.layout.padded_cols = 480;
    CHECK_THROWS_AS(validate_matrix_plan(bad), std::invalid_argument);

    bad = good;
    bad.padded_bytes += 32;
    CHECK_THROWS_AS(validate_matrix_plan(bad), std::invalid_argument);

    bad = good;
    bad.rows = 0;
    CHECK_THROWS_AS(validate_matrix_plan(bad), std::invalid_argument);

    MatrixRequest sharded = req;
    sharded.layout = LayoutKind::WidthSharded;
    MatrixConstraints c{.dram_banks = 8, .dram_cores = 110, .readers = 2, .chunks = 1};
    const MatrixPlan ws = resolve_matrix_plan(sharded, DensePolicy{}, c);
    validate_matrix_plan(ws);
    bad = ws;
    bad.layout.readers = 0;
    CHECK_THROWS_AS(validate_matrix_plan(bad), std::invalid_argument);
}

TEST_CASE("dense::dense_plan_digest: deterministic XXH3-128 fixture, order invariance and tuple changes") {
    using namespace ttiom::dense;
    MatrixPlan fixture;
    fixture.internal_name = "layers.0.self_attn.q_proj.weight";
    fixture.role = MatrixRole::Backbone;
    fixture.family = "qsa_q";
    fixture.logical = LogicalFormat::Bf16;
    fixture.storage = ttnn::DataType::BFLOAT16;
    fixture.fidelity = Fidelity::HiFi2;
    fixture.layout.kind = LayoutKind::WidthSharded;
    fixture.layout.k_order = KOrder::Standard;
    fixture.layout.banks = 8;
    fixture.layout.readers = 2;
    fixture.layout.chunks = 1;
    fixture.layout.chunk_tiles = 16;
    fixture.layout.k_tiles = 8;
    fixture.layout.n_tiles = 16;
    fixture.layout.padded_rows = 256;
    fixture.layout.padded_cols = 512;
    fixture.resolved = true;
    const std::array one{fixture};
    const std::string digest = dense_plan_digest(one).hex();
    CHECK(digest == "3353daf650c61dffba158554af8a20be");

    // Permutation invariance over two names.
    MatrixPlan second = fixture;
    second.internal_name = "layers.0.self_attn.o_proj.weight";
    const std::array order_a{fixture, second};
    const std::array order_b{second, fixture};
    CHECK(dense_plan_digest(order_a) == dense_plan_digest(order_b));

    // Each tuple component changes the digest.
    const auto differs = [&](MatrixPlan changed) {
        const std::array plans{changed};
        return dense_plan_digest(plans).hex() != digest;
    };
    {
        MatrixPlan p = fixture;
        p.internal_name = "layers.1.self_attn.q_proj.weight";
        CHECK(differs(p));
    }
    {
        MatrixPlan p = fixture;
        p.logical = LogicalFormat::Fp32;
        p.storage = ttnn::DataType::FLOAT32;
        CHECK(differs(p));
    }
    {
        // Q8Code and Bfp8B share BFLOAT8_B storage but hash differently.
        MatrixPlan q8 = fixture;
        q8.logical = LogicalFormat::Q8Code;
        q8.storage = ttnn::DataType::BFLOAT8_B;
        MatrixPlan bfp8 = fixture;
        bfp8.logical = LogicalFormat::Bfp8B;
        bfp8.storage = ttnn::DataType::BFLOAT8_B;
        const std::array a{q8}, b{bfp8};
        CHECK(dense_plan_digest(a) != dense_plan_digest(b));
    }
    {
        MatrixPlan p = fixture;
        p.layout.kind = LayoutKind::Interleaved;
        CHECK(differs(p));
    }
    {
        MatrixPlan p = fixture;
        p.layout.banks = 4;
        CHECK(differs(p));
    }
    {
        MatrixPlan p = fixture;
        p.layout.chunk_tiles = 32;
        CHECK(differs(p));
    }
    {
        MatrixPlan p = fixture;
        p.layout.padded_cols = 1024;
        CHECK(differs(p));
    }
    {
        MatrixPlan p = fixture;
        p.layout.k_order = KOrder::Reordered;
        CHECK(differs(p));
    }
    {
        MatrixPlan p = fixture;
        p.fidelity = Fidelity::LoFi;
        CHECK(differs(p));
    }
    {
        // Fallback reasons and byte totals are not hashed.
        MatrixPlan p = fixture;
        p.fallback_reason = "qwen4.dense_stream: bank-order consumer unavailable";
        p.useful_bytes = 1;
        p.padded_bytes = 2;
        CHECK_FALSE(differs(p));
    }
}
