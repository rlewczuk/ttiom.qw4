// SPDX-License-Identifier: Apache-2.0

// engram_ple_gguf_host: direct GGUF PLE HashPolicy, RowReader, Lookup, and EngramStage over synthetic GgufSet fixtures.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "host/alloc_hook.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf_set.hpp"

using namespace ttiom::engram;
using ttiom::GgufSet;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;

namespace {

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(std::string_view tag) {
        static std::atomic<std::uint64_t> seq{0};
        const char* base_env = std::getenv("TTIOM_TEST_TMP_DIR");
        const std::filesystem::path base = (base_env != nullptr && base_env[0] != '\0')
                                               ? std::filesystem::path(base_env)
                                               : std::filesystem::temp_directory_path();
        path = base / ("ttiom_ple_gguf_" + std::string(tag) + "_" + std::to_string(seq.fetch_add(1)));
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

template <typename E, typename F>
bool throws_naming(F&& f, std::string_view what) {
    try {
        f();
    } catch (const E& e) {
        INFO(e.what());
        return std::string_view(e.what()).find(what) != std::string_view::npos;
    }
    return false;
}

struct PleFixtureOptions {
    std::uint32_t alignment = 4096;
    bool multi_shard = false;  // when true, places per_layer_token_embd.{weight,scale} in shard 1 of 2
    bool layers_u32 = false;   // emit qwen4exp.ple.layers as UINT32 instead of INT32
    bool emit_layers = true;
    std::vector<std::int32_t> layers = {1};
    bool emit_ngram_size = true;
    std::uint32_t ngram_size = 3;
    bool emit_heads_per_ngram = true;
    std::uint32_t heads_per_ngram = 8;
    bool emit_conv_kernel = true;
    std::uint32_t conv_kernel = 4;
    bool emit_eos = true;
    std::uint32_t eos_token_id = static_cast<std::uint32_t>(kEos);
    std::optional<std::uint32_t> image_token_id{};
    bool bad_image_token_type = false;
    std::optional<std::uint32_t> ple_head_dim_kv = static_cast<std::uint32_t>(kRowValues);
    bool emit_multipliers = true;
    std::vector<std::uint64_t> multipliers = {3, 5, 7};
    bool emit_offsets = true;
    std::vector<std::uint64_t> offsets = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45};
    bool emit_vocab_sizes = true;
    std::vector<std::uint64_t> vocab_sizes = {3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3};
    bool emit_weight = true;
    Type weight_type = Type::Q8_0;
    std::vector<std::uint64_t> weight_ne = {static_cast<std::uint64_t>(kRowValues), 48};
    std::vector<std::byte> weight_payload{};
    std::optional<float> scale{};
    bool bad_scale_type = false;
    bool bad_scale_shape = false;
};

void add_minimal_qwen4_meta(GgufWriter& w, std::uint32_t alignment) {
    w.set_alignment(alignment);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", 2);
    w.add_u32("qwen4exp.expert_count", 1);
    w.add_u32("qwen4exp.embedding_length", 32);
    w.add_u32("qwen4exp.expert_feed_forward_length", 32);
}

void add_minimal_experts(GgufWriter& w) {
    for (int layer = 0; layer < 2; ++layer) {
        const std::string pfx = "blk." + std::to_string(layer) + ".";
        w.add_tensor(pfx + "ffn_gate_up_exps.weight", Type::F32, {32, 64, 1});
        w.add_tensor(pfx + "ffn_down_exps.weight", Type::F32, {32, 32, 1});
    }
}

void add_ple_metadata(GgufWriter& w, const PleFixtureOptions& opt) {
    if (opt.emit_layers) {
        if (opt.layers_u32) {
            std::vector<std::uint32_t> u(opt.layers.begin(), opt.layers.end());
            w.add_array_u32("qwen4exp.ple.layers", u);
        } else {
            w.add_array_i32("qwen4exp.ple.layers", opt.layers);
        }
    }
    if (opt.emit_ngram_size) {
        w.add_u32("qwen4exp.ple.ngram_size", opt.ngram_size);
    }
    if (opt.emit_heads_per_ngram) {
        w.add_u32("qwen4exp.ple.heads_per_ngram", opt.heads_per_ngram);
    }
    if (opt.emit_conv_kernel) {
        w.add_u32("qwen4exp.ple.conv_kernel", opt.conv_kernel);
    }
    if (opt.emit_eos) {
        w.add_u32("qwen4exp.ple.eos_token_id", opt.eos_token_id);
    }
    if (opt.bad_image_token_type) {
        w.add_i32("qwen4exp.ple.image_token_id", 123);
    } else if (opt.image_token_id.has_value()) {
        w.add_u32("qwen4exp.ple.image_token_id", *opt.image_token_id);
    }
    if (opt.ple_head_dim_kv.has_value()) {
        w.add_u32("qwen4exp.embedding_length_per_layer_input", *opt.ple_head_dim_kv);
    }
    if (opt.emit_multipliers) {
        w.add_array_u64("qwen4exp.ple.layer_multipliers", opt.multipliers);
    }
    if (opt.emit_offsets) {
        w.add_array_u64("qwen4exp.ple.head_offsets", opt.offsets);
    }
    if (opt.emit_vocab_sizes) {
        w.add_array_u64("qwen4exp.ple.head_vocab_sizes", opt.vocab_sizes);
    }
}

void add_ple_tensors(GgufWriter& w, const PleFixtureOptions& opt) {
    if (opt.emit_weight) {
        w.add_tensor("per_layer_token_embd.weight", opt.weight_type, opt.weight_ne, opt.weight_payload);
    }
    if (opt.bad_scale_type) {
        w.add_tensor("per_layer_token_embd.scale", Type::F16, {1});
    } else if (opt.bad_scale_shape) {
        w.add_tensor("per_layer_token_embd.scale", Type::F32, {2});
    } else if (opt.scale.has_value()) {
        std::vector<std::byte> raw(sizeof(float));
        const float v = *opt.scale;
        std::memcpy(raw.data(), &v, sizeof(float));
        w.add_tensor("per_layer_token_embd.scale", Type::F32, {1}, std::move(raw));
    }
}

std::filesystem::path write_fixture(const std::filesystem::path& dir, const PleFixtureOptions& opt) {
    if (!opt.multi_shard) {
        GgufWriter w;
        add_minimal_qwen4_meta(w, opt.alignment);
        add_ple_metadata(w, opt);
        add_minimal_experts(w);
        add_ple_tensors(w, opt);
        const auto p = dir / "model.gguf";
        w.write(p);
        return p;
    }

    const int ple_tensor_count =
        (opt.emit_weight ? 1 : 0) + ((opt.bad_scale_type || opt.bad_scale_shape || opt.scale.has_value()) ? 1 : 0);
    const std::int32_t total_tensors = 4 + ple_tensor_count;

    GgufWriter s0;
    add_minimal_qwen4_meta(s0, opt.alignment);
    add_ple_metadata(s0, opt);
    s0.add_u16("split.no", 0);
    s0.add_u16("split.count", 2);
    s0.add_i32("split.tensors.count", total_tensors);
    add_minimal_experts(s0);
    const auto p0 = dir / "model-00001-of-00002.gguf";
    s0.write(p0);

    GgufWriter s1;
    s1.set_alignment(opt.alignment);
    s1.add_u16("split.no", 1);
    s1.add_u16("split.count", 2);
    s1.add_i32("split.tensors.count", total_tensors);
    add_ple_tensors(s1, opt);
    const auto p1 = dir / "model-00002-of-00002.gguf";
    s1.write(p1);
    return p0;
}

}  // namespace

TEST_CASE("PLE-GGUF: HashConstants::from and HashPolicy::open on single-file and multi-shard GgufSet") {
    for (const bool multi : {false, true}) {
        TempDir tmp(multi ? "policy_multi" : "policy_single");
        PleFixtureOptions opt;
        opt.multi_shard = multi;
        opt.layers_u32 = multi;  // exercise both INT32 and UINT32
        opt.image_token_id = 248045U;
        const GgufSet gguf(write_fixture(tmp.path, opt));

        const HashConstants c = HashConstants::from(gguf);
        CHECK(c.version == 2);
        CHECK(c.hash_family == "qwen4");
        CHECK(c.layer_ids == std::vector<int>{1});
        CHECK(c.multipliers == std::vector<std::int64_t>{3, 5, 7});
        CHECK(c.primes.size() == static_cast<std::size_t>(kColumns));
        CHECK(c.offsets.size() == static_cast<std::size_t>(kColumns));

        const HashPolicy policy = HashPolicy::open(gguf);
        const HashPolicy reference(c, HashConfig::qwen4());

        std::array<std::uint32_t, kColumns> got{}, exp{};
        const std::array<std::int32_t, 2> prev{10, 20};
        policy.rows(0, prev, 30, got);
        reference.rows(0, prev, 30, exp);
        CHECK(got == exp);
    }
}

TEST_CASE("PLE-GGUF: HashPolicy::open accepts optional keys omitted") {
    TempDir tmp("policy_optional");
    PleFixtureOptions opt;
    opt.ple_head_dim_kv = std::nullopt;
    opt.image_token_id = std::nullopt;
    const GgufSet gguf(write_fixture(tmp.path, opt));
    CHECK_NOTHROW((void)HashPolicy::open(gguf));
}

TEST_CASE("PLE-GGUF: HashPolicy::open rejects missing keys, bad tensor shapes/types, and out-of-range heads") {
    SUBCASE("missing qwen4exp.ple.layers") {
        TempDir tmp("no_layers");
        PleFixtureOptions opt;
        opt.emit_layers = false;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "qwen4exp.ple.layers"));
    }

    SUBCASE("missing qwen4exp.ple.layer_multipliers") {
        TempDir tmp("no_mult");
        PleFixtureOptions opt;
        opt.emit_multipliers = false;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(
            throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "qwen4exp.ple.layer_multipliers"));
    }

    SUBCASE("missing per_layer_token_embd.weight") {
        TempDir tmp("no_weight");
        PleFixtureOptions opt;
        opt.emit_weight = false;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "per_layer_token_embd.weight"));
    }

    SUBCASE("wrong ne[0] != 128") {
        TempDir tmp("bad_ne0");
        PleFixtureOptions opt;
        opt.weight_ne = {64, 48};
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "per_layer_token_embd.weight"));
    }

    SUBCASE("256-elem block quant Q4_K rejected for ne[0] == 128") {
        TempDir tmp("bad_q4k");
        PleFixtureOptions opt;
        opt.weight_type = Type::Q4_K;
        const auto path = write_fixture(tmp.path, opt);
        CHECK(throws_naming<std::runtime_error>(
            [&] {
                const GgufSet gguf(path);
                (void)HashPolicy::open(gguf);
            },
            "Q4_K"));
    }

    SUBCASE("non-dequantizable type I8 rejected") {
        TempDir tmp("bad_i8");
        PleFixtureOptions opt;
        opt.weight_type = Type::I8;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "I8"));
    }

    SUBCASE("mismatched qwen4exp.embedding_length_per_layer_input") {
        TempDir tmp("bad_dim_kv");
        PleFixtureOptions opt;
        opt.ple_head_dim_kv = 64U;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>(
            [&] { (void)HashPolicy::open(gguf); }, "qwen4exp.embedding_length_per_layer_input"));
    }

    SUBCASE("bad qwen4exp.ple.image_token_id type") {
        TempDir tmp("bad_img_id");
        PleFixtureOptions opt;
        opt.bad_image_token_type = true;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "qwen4exp.ple.image_token_id"));
    }

    SUBCASE("head offset + vocab_size > ple_rows") {
        TempDir tmp("head_overflow");
        PleFixtureOptions opt;
        opt.offsets.back() = 46;
        opt.vocab_sizes.back() = 3;  // 46 + 3 = 49 > 48
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "per_layer_token_embd.weight"));
    }

    SUBCASE("invalid hash multiplier (even)") {
        TempDir tmp("even_mult");
        PleFixtureOptions opt;
        opt.multipliers = {2, 5, 7};
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "multiplier"));
    }

    SUBCASE("non-F32 per_layer_token_embd.scale") {
        TempDir tmp("bad_scale_type");
        PleFixtureOptions opt;
        opt.weight_type = Type::F8_E4M3;
        opt.bad_scale_type = true;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "per_layer_token_embd.scale"));
    }

    SUBCASE("wrong-size per_layer_token_embd.scale") {
        TempDir tmp("bad_scale_shape");
        PleFixtureOptions opt;
        opt.weight_type = Type::F8_E4M3;
        opt.bad_scale_shape = true;
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "per_layer_token_embd.scale"));
    }

    SUBCASE("INT32_MAX in qwen4exp.ple.layers rejected without signed overflow") {
        TempDir tmp("max_layer");
        PleFixtureOptions opt;
        opt.layers = {std::numeric_limits<std::int32_t>::max()};
        const GgufSet gguf(write_fixture(tmp.path, opt));
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(gguf); }, "layer_ids"));
    }

    SUBCASE("mismatched qwen4exp.ple.* scalars name shard and GGUF key") {
        const auto check_scalar = [](const char* tag, auto mutate, std::string_view key) {
            TempDir tmp(tag);
            PleFixtureOptions opt;
            mutate(opt);
            const auto path = write_fixture(tmp.path, opt);
            const GgufSet gguf(path);
            try {
                (void)HashPolicy::open(gguf);
                FAIL_CHECK("expected throw for " << key);
            } catch (const std::runtime_error& e) {
                const std::string_view msg(e.what());
                INFO(msg);
                CHECK(msg.find(path.filename().string()) != std::string_view::npos);
                CHECK(msg.find(key) != std::string_view::npos);
            }
        };
        check_scalar("bad_ngram", [](PleFixtureOptions& o) { o.ngram_size = 4; }, "qwen4exp.ple.ngram_size");
        check_scalar("bad_heads", [](PleFixtureOptions& o) { o.heads_per_ngram = 4; }, "qwen4exp.ple.heads_per_ngram");
        check_scalar("bad_conv", [](PleFixtureOptions& o) { o.conv_kernel = 2; }, "qwen4exp.ple.conv_kernel");
        check_scalar("bad_eos", [](PleFixtureOptions& o) { o.eos_token_id = 1; }, "qwen4exp.ple.eos_token_id");
    }
}

namespace {

bfloat16 ref_bf16_rne(float v) {
    const auto u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u >> 16) | 0x0040u));
    }
    return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16));
}

float ref_fp16(std::uint16_t h) {
    const bool neg = (h & 0x8000u) != 0;
    const unsigned e = (h >> 10) & 0x1Fu;
    const unsigned m = h & 0x3FFu;
    if (e == 31) {
        if (m == 0) {
            return neg ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        }
        return std::numeric_limits<float>::quiet_NaN();
    }
    const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24)
                            : std::ldexp(1.0 + static_cast<double>(m) / 1024.0, static_cast<int>(e) - 15);
    return static_cast<float>(neg ? -v : v);
}

// Independent IEEE/OCP FP8 E4M3FN decode (bias 7, 0x7F/0xFF = NaN, no Inf).
float ref_f8_e4m3(std::uint8_t b) {
    const bool neg = (b & 0x80u) != 0;
    const unsigned e = (b >> 3) & 0x0Fu;
    const unsigned m = b & 0x07u;
    if (e == 15 && m == 7) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const double v =
        e == 0 ? std::ldexp(static_cast<double>(m), -9) : std::ldexp(1.0 + static_cast<double>(m) / 8.0, int(e) - 7);
    return static_cast<float>(neg ? -v : v);
}

std::uint16_t read_u16_le(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<unsigned>(p[0]) | (std::to_integer<unsigned>(p[1]) << 8));
}

// Independent reference decoder for one 128-element row into bfloat16 (no call to production decode_row).
std::vector<bfloat16> ref_decode_row(Type type, std::span<const std::byte> raw, float scale, bool has_scale) {
    std::vector<bfloat16> out(static_cast<std::size_t>(kRowValues));
    if (type == Type::BF16) {
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(bfloat16));
        return out;
    }
    if (type == Type::F16) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = ref_bf16_rne(ref_fp16(read_u16_le(raw.data() + i * 2)));
        }
        return out;
    }
    if (type == Type::F8_E4M3) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            const float v = ref_f8_e4m3(std::to_integer<std::uint8_t>(raw[i]));
            out[i] = ref_bf16_rne(has_scale ? v * scale : v);
        }
        return out;
    }
    if (type == Type::Q8_0) {
        for (std::size_t b = 0; b < 4; ++b) {
            const std::byte* blk = raw.data() + b * 34;
            const float d = ref_fp16(read_u16_le(blk));
            for (std::size_t i = 0; i < 32; ++i) {
                const auto q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(blk[2 + i]));
                out[b * 32 + i] = ref_bf16_rne(static_cast<float>(q) * d);
            }
        }
        return out;
    }
    if (type == Type::Q4_0) {
        for (std::size_t b = 0; b < 4; ++b) {
            const std::byte* blk = raw.data() + b * 18;
            const float d = ref_fp16(read_u16_le(blk));
            for (std::size_t j = 0; j < 16; ++j) {
                const auto byte = std::to_integer<std::uint8_t>(blk[2 + j]);
                const int lo = static_cast<int>(byte & 0x0Fu) - 8;
                const int hi = static_cast<int>(byte >> 4) - 8;
                out[b * 32 + j] = ref_bf16_rne(static_cast<float>(lo) * d);
                out[b * 32 + 16 + j] = ref_bf16_rne(static_cast<float>(hi) * d);
            }
        }
        return out;
    }
    if (type == Type::MXFP4) {
        // ggml's kvalues_mxfp4 stores integer 0 (not -0.0) for nibble 8.
        static constexpr std::array<float, 16> kFp4 = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        for (std::size_t b = 0; b < 4; ++b) {
            const std::byte* blk = raw.data() + b * 17;
            const auto e = std::to_integer<std::uint8_t>(blk[0]);
            const float d = (e == 0) ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, static_cast<int>(e) - 127);
            for (std::size_t j = 0; j < 16; ++j) {
                const auto byte = std::to_integer<std::uint8_t>(blk[1 + j]);
                out[b * 32 + j] = ref_bf16_rne(kFp4[byte & 0x0Fu] * d);
                out[b * 32 + 16 + j] = ref_bf16_rne(kFp4[byte >> 4] * d);
            }
        }
        return out;
    }
    throw std::logic_error("ref_decode_row: unhandled type");
}

// Deterministic, finite payload for `rows` rows of `type` (avoids NaN scales while covering signs/subnormals).
std::vector<std::byte> make_payload(Type type, std::size_t rows) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t row_bytes = (static_cast<std::size_t>(kRowValues) / tr.block_elems) * tr.block_bytes;
    std::vector<std::byte> data(rows * row_bytes);
    for (std::size_t r = 0; r < rows; ++r) {
        std::byte* row = data.data() + r * row_bytes;
        if (type == Type::BF16) {
            for (std::size_t i = 0; i < static_cast<std::size_t>(kRowValues); ++i) {
                const float v = static_cast<float>(static_cast<int>((r * 37 + i * 13) % 200) - 100) * 0.125f;
                const bfloat16 bf = ref_bf16_rne(v);
                std::memcpy(row + i * 2, &bf, 2);
            }
        } else if (type == Type::F16) {
            for (std::size_t i = 0; i < static_cast<std::size_t>(kRowValues); ++i) {
                const std::uint16_t sign = ((r + i) & 1u) ? 0x8000u : 0x0000u;
                const std::uint16_t exp = static_cast<std::uint16_t>(((r * 5 + i) % 20) + 5);
                const std::uint16_t mant = static_cast<std::uint16_t>((r * 29 + i * 7) & 0x3FFu);
                const std::uint16_t h = static_cast<std::uint16_t>(sign | (exp << 10) | mant);
                row[i * 2] = static_cast<std::byte>(h & 0xFFu);
                row[i * 2 + 1] = static_cast<std::byte>(h >> 8);
            }
        } else if (type == Type::F8_E4M3) {
            for (std::size_t i = 0; i < static_cast<std::size_t>(kRowValues); ++i) {
                auto b = static_cast<std::uint8_t>((r * 41 + i * 17) & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) {
                    b = 0x7Eu;  // avoid NaN so bitwise equality is unambiguous
                }
                row[i] = static_cast<std::byte>(b);
            }
        } else if (type == Type::Q8_0) {
            for (std::size_t b = 0; b < 4; ++b) {
                std::byte* blk = row + b * 34;
                const std::uint16_t h = static_cast<std::uint16_t>(0x3400u + ((r * 7 + b * 3) & 0x07FFu));
                blk[0] = static_cast<std::byte>(h & 0xFFu);
                blk[1] = static_cast<std::byte>(h >> 8);
                for (std::size_t i = 0; i < 32; ++i) {
                    blk[2 + i] = static_cast<std::byte>((r * 31 + b * 11 + i * 7) & 0xFFu);
                }
            }
        } else if (type == Type::Q4_0) {
            for (std::size_t b = 0; b < 4; ++b) {
                std::byte* blk = row + b * 18;
                const std::uint16_t h = static_cast<std::uint16_t>(0x3800u + ((r * 5 + b * 13) & 0x07FFu));
                blk[0] = static_cast<std::byte>(h & 0xFFu);
                blk[1] = static_cast<std::byte>(h >> 8);
                for (std::size_t j = 0; j < 16; ++j) {
                    blk[2 + j] = static_cast<std::byte>((r * 19 + b * 23 + j * 13) & 0xFFu);
                }
            }
        } else if (type == Type::MXFP4) {
            for (std::size_t b = 0; b < 4; ++b) {
                std::byte* blk = row + b * 17;
                blk[0] = static_cast<std::byte>(120u + ((r * 3 + b * 5) % 15u));  // valid E8M0
                for (std::size_t j = 0; j < 16; ++j) {
                    blk[1 + j] = static_cast<std::byte>((r * 29 + b * 7 + j * 11) & 0xFFu);
                }
            }
        }
    }
    return data;
}

bool same_bits(std::span<const bfloat16> a, std::span<const bfloat16> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

}  // namespace

TEST_CASE("PLE-GGUF: RowReader decodes Q8_0, F8_E4M3 (+/- scale), BF16, F16, MXFP4, and Q4_0 bitwise-identically") {
    struct Case {
        const char* name;
        Type type;
        std::optional<float> scale;
        bool multi_shard;
    };
    const std::array<Case, 7> cases = {{
        {"Q8_0", Type::Q8_0, std::nullopt, false},
        {"F8_E4M3_scaled", Type::F8_E4M3, 2.375f, true},
        {"F8_E4M3_unscaled", Type::F8_E4M3, std::nullopt, false},
        {"BF16", Type::BF16, std::nullopt, true},
        {"F16", Type::F16, std::nullopt, false},
        {"MXFP4", Type::MXFP4, std::nullopt, true},
        {"Q4_0", Type::Q4_0, std::nullopt, false},
    }};

    for (const auto& tc : cases) {
        const std::string name(tc.name);
        CAPTURE(name);
        TempDir tmp(tc.name);
        constexpr std::size_t kRows = 48;
        PleFixtureOptions opt;
        opt.multi_shard = tc.multi_shard;
        opt.weight_type = tc.type;
        opt.weight_ne = {static_cast<std::uint64_t>(kRowValues), kRows};
        opt.weight_payload = make_payload(tc.type, kRows);
        opt.scale = tc.scale;
        const GgufSet gguf(write_fixture(tmp.path, opt));

        Config cfg;
        cfg.decode_readers = 2;
        cfg.batch_readers = 4;
        RowReader reader(gguf, cfg);

        const std::vector<std::uint32_t> ids = {47, 0, 30, 31, 15, 30, 0, 42, 7, 47};
        const auto tr = ttiom::gguf::traits(tc.type);
        const std::size_t row_bytes = (static_cast<std::size_t>(kRowValues) / tr.block_elems) * tr.block_bytes;

        for (const Path path : {Path::Decode, Path::Batch}) {
            std::vector<bfloat16> got(ids.size() * static_cast<std::size_t>(kRowValues));
            const std::size_t distinct = reader.issue(0, 1, ids, path, std::span<bfloat16>(got));
            CHECK(distinct == 7);
            CHECK(reader.wait(0) == 7);

            for (std::size_t i = 0; i < ids.size(); ++i) {
                const auto raw_row =
                    std::span<const std::byte>(opt.weight_payload).subspan(ids[i] * row_bytes, row_bytes);
                const auto exp = ref_decode_row(tc.type, raw_row, tc.scale.value_or(1.0f), tc.scale.has_value());
                const auto got_row = std::span<const bfloat16>(got).subspan(i * kRowValues, kRowValues);
                CHECK(same_bits(got_row, exp));
            }
        }
    }
}

TEST_CASE("PLE-GGUF: RowReader direct unpadded addressing straddles 4 KiB boundaries at alignment 32 and 4096") {
    for (const std::uint32_t alignment : {32U, 4096U}) {
        CAPTURE(alignment);
        TempDir tmp("unpadded_" + std::to_string(alignment));
        constexpr std::size_t kRows = 64;  // 64 * 136 B = 8704 B, straddles 4 KiB and 8 KiB
        PleFixtureOptions opt;
        opt.alignment = alignment;
        opt.weight_type = Type::Q8_0;
        opt.weight_ne = {static_cast<std::uint64_t>(kRowValues), kRows};
        opt.weight_payload = make_payload(Type::Q8_0, kRows);
        const GgufSet gguf(write_fixture(tmp.path, opt));

        Config cfg;
        cfg.decode_readers = 2;
        cfg.batch_readers = 2;
        RowReader reader(gguf, cfg);

        const std::vector<std::uint32_t> ids = {0, 29, 30, 31, 59, 60, 61, 63, 30};
        std::vector<std::byte> raw_out(ids.size() * kRowBytes);
        CHECK(reader.read(1, ids, Path::Batch, raw_out) == 8);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto exp = std::span<const std::byte>(opt.weight_payload).subspan(ids[i] * kRowBytes, kRowBytes);
            const auto got = std::span<const std::byte>(raw_out).subspan(i * kRowBytes, kRowBytes);
            CHECK(std::memcmp(got.data(), exp.data(), kRowBytes) == 0);
        }
    }
}

TEST_CASE("PLE-GGUF: RowReader validates layer/row bounds and reports truncated shard short reads") {
    TempDir tmp("reader_errors");
    constexpr std::size_t kRows = 48;
    PleFixtureOptions opt;
    opt.multi_shard = true;
    opt.weight_type = Type::Q8_0;
    opt.weight_ne = {static_cast<std::uint64_t>(kRowValues), kRows};
    opt.weight_payload = make_payload(Type::Q8_0, kRows);
    const auto p0 = write_fixture(tmp.path, opt);
    const GgufSet gguf(p0);

    Config cfg;
    cfg.decode_readers = 1;
    cfg.batch_readers = 1;
    RowReader reader(gguf, cfg);

    SUBCASE("out-of-range layer") {
        std::vector<std::byte> buf(kRowBytes);
        const std::array<std::uint32_t, 1> ids{0};
        CHECK(throws_naming<std::out_of_range>([&] { (void)reader.read(0, ids, Path::Decode, buf); }, "layer 0"));
    }

    SUBCASE("out-of-range row") {
        std::vector<std::byte> buf(kRowBytes);
        const std::array<std::uint32_t, 1> ids{static_cast<std::uint32_t>(kRows)};
        CHECK(throws_naming<std::out_of_range>([&] { (void)reader.read(1, ids, Path::Decode, buf); }, "row 48"));
    }

    SUBCASE("truncated shard short read names shard, layer, and row") {
        const auto found = gguf.find("per_layer_token_embd.weight");
        REQUIRE(found.has_value());
        const auto shard_path = gguf.shard_paths()[found->shard];
        const std::uint64_t trunc_to = found->info->offset + 47 * kRowBytes + 17;  // cut mid-row 47
        std::filesystem::resize_file(shard_path, trunc_to);

        std::vector<bfloat16> out(static_cast<std::size_t>(kRowValues));
        const std::array<std::uint32_t, 1> ids{47};
        reader.issue(0, 1, ids, Path::Decode, std::span<bfloat16>(out));
        CHECK(throws_naming<std::runtime_error>([&] { (void)reader.wait(0); }, "layer 1 row 47"));
    }
}

namespace {

std::vector<bfloat16> expected_step_rows(
    const HashPolicy& policy,
    Type type,
    std::span<const std::byte> payload,
    std::optional<float> scale,
    std::span<const std::uint32_t> row_ids) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t row_bytes = (static_cast<std::size_t>(kRowValues) / tr.block_elems) * tr.block_bytes;
    std::vector<bfloat16> out;
    out.reserve(row_ids.size() * static_cast<std::size_t>(kRowValues));
    for (const std::uint32_t id : row_ids) {
        const auto raw_row = payload.subspan(static_cast<std::size_t>(id) * row_bytes, row_bytes);
        const auto decoded = ref_decode_row(type, raw_row, scale.value_or(1.0f), scale.has_value());
        out.insert(out.end(), decoded.begin(), decoded.end());
    }
    (void)policy;
    return out;
}

}  // namespace

TEST_CASE("PLE-GGUF: Lookup and EngramStage round-trip across Decode, Prefill, Score, and multi-session") {
    struct Case {
        const char* name;
        bool multi_shard;
        Type type;
        std::optional<float> scale;
    };
    const std::array<Case, 2> cases = {{
        {"single_q8_0", false, Type::Q8_0, std::nullopt},
        {"multi_f8_scaled", true, Type::F8_E4M3, 1.75f},
    }};

    for (const auto& tc : cases) {
        const std::string name(tc.name);
        CAPTURE(name);
        TempDir tmp("roundtrip_" + name);
        constexpr std::size_t kRows = 48;
        PleFixtureOptions opt;
        opt.multi_shard = tc.multi_shard;
        opt.weight_type = tc.type;
        opt.weight_ne = {static_cast<std::uint64_t>(kRowValues), kRows};
        opt.weight_payload = make_payload(tc.type, kRows);
        opt.scale = tc.scale;
        const GgufSet gguf(write_fixture(tmp.path, opt));

        const HashPolicy policy = HashPolicy::open(gguf);
        Config cfg;
        cfg.decode_readers = 2;
        cfg.batch_readers = 4;

        Lookup lookup(gguf, policy, cfg);
        SessionHashers ref_hashers(policy);

        // 1. Prefill step (Session 0, positions 0..3)
        const std::vector<std::int32_t> prefill_toks = {11, 22, 33, 44};
        const ttiom::dense::Step prefill{ttiom::dense::Mode::Prefill, prefill_toks, 0, ttiom::dense::Logits::None};
        lookup.begin(prefill);
        const auto got_prefill = lookup.wait(1);
        const auto exp_prefill =
            expected_step_rows(policy, tc.type, opt.weight_payload, tc.scale, ref_hashers.hash(prefill));
        CHECK(same_bits(got_prefill, exp_prefill));
        CHECK(lookup.timings().rows == prefill_toks.size() * static_cast<std::size_t>(kColumns));

        // 2. Decode step (Session 0, position 4)
        const std::vector<std::int32_t> decode_tok = {55};
        const ttiom::dense::Step decode{ttiom::dense::Mode::Decode, decode_tok, 4, ttiom::dense::Logits::None};
        lookup.begin(decode);
        const auto got_decode = lookup.wait(1);
        const auto exp_decode =
            expected_step_rows(policy, tc.type, opt.weight_payload, tc.scale, ref_hashers.hash(decode));
        CHECK(same_bits(got_decode, exp_decode));

        // 3. Score step (Session 0, positions 5..7)
        const std::vector<std::int32_t> score_toks = {66, 77, 88};
        const ttiom::dense::Step score{ttiom::dense::Mode::Score, score_toks, 5, ttiom::dense::Logits::None};
        lookup.begin(score);
        const auto got_score = lookup.wait(1);
        const auto exp_score =
            expected_step_rows(policy, tc.type, opt.weight_payload, tc.scale, ref_hashers.hash(score));
        CHECK(same_bits(got_score, exp_score));

        // 4. Multi-session step: Session 0 continues at pos 8 (Decode), Session 1 seeded at pos 3 (Prefill 3..5)
        const std::array<std::int32_t, 2> tail = {101, 202};
        lookup.seed(1, 3, tail);
        ref_hashers.seed(1, 3, tail);

        const std::vector<std::int32_t> ms_toks = {99, 303, 404, 505};
        const std::vector<std::int32_t> ms_sessions = {0, 1, 1, 1};
        const std::vector<std::int64_t> ms_positions = {8, 3, 4, 5};
        const std::vector<ttiom::dense::Mode> ms_modes = {
            ttiom::dense::Mode::Decode,
            ttiom::dense::Mode::Prefill,
            ttiom::dense::Mode::Prefill,
            ttiom::dense::Mode::Prefill};
        const ttiom::dense::Step multi{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ms_toks,
            .start_pos = 8,
            .logits = ttiom::dense::Logits::None,
            .sessions = ms_sessions,
            .positions = ms_positions,
            .modes = ms_modes};
        lookup.begin(multi);
        const auto got_multi = lookup.wait(1);
        const auto exp_multi =
            expected_step_rows(policy, tc.type, opt.weight_payload, tc.scale, ref_hashers.hash(multi));
        CHECK(same_bits(got_multi, exp_multi));

        // 5. EngramStage over GgufSet: begin, reset, seed, timings
        EngramStage stage(gguf, policy, cfg);
        stage.reset(0);
        stage.seed(1, 3, tail);
        stage.begin(prefill);
        CHECK(stage.timings().rows == prefill_toks.size() * static_cast<std::size_t>(kColumns));
        CHECK(stage.timings().unique_rows > 0);
    }
}

TEST_CASE("PLE-GGUF: Lookup over GgufSet performs zero heap allocations on steady-state begin/wait") {
    for (const Type type : {Type::Q8_0, Type::F8_E4M3}) {
        TempDir tmp(type == Type::Q8_0 ? "alloc_q8" : "alloc_f8");
        constexpr std::size_t kRows = 48;
        PleFixtureOptions opt;
        opt.weight_type = type;
        opt.weight_ne = {static_cast<std::uint64_t>(kRowValues), kRows};
        opt.weight_payload = make_payload(type, kRows);
        if (type == Type::F8_E4M3) {
            opt.scale = 1.5f;
        }
        const GgufSet gguf(write_fixture(tmp.path, opt));
        const HashPolicy policy = HashPolicy::open(gguf);

        Config cfg;
        cfg.decode_readers = 2;
        cfg.batch_readers = 2;
        Lookup lookup(gguf, policy, cfg);
        lookup.reserve(16);

        const std::vector<std::int32_t> prefill_toks = {1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<std::int32_t> decode_tok = {9};
        const ttiom::dense::Step prefill{ttiom::dense::Mode::Prefill, prefill_toks, 0, ttiom::dense::Logits::None};
        const ttiom::dense::Step decode{ttiom::dense::Mode::Decode, decode_tok, 8, ttiom::dense::Logits::None};

        // Warm up once before measuring.
        lookup.begin(prefill);
        (void)lookup.wait(1);
        lookup.reset(0);

        ttiom::test::host::start_counting_allocations();
        lookup.begin(prefill);
        (void)lookup.wait(1);
        lookup.begin(decode);
        (void)lookup.wait(1);
        const std::size_t allocs = ttiom::test::host::stop_counting_allocations();
        CHECK(allocs == 0);
    }
}
