// SPDX-License-Identifier: Apache-2.0

// Qwen's q8_0 Engram decode, RowReader, and Lookup on in-process synthetic qwen4exp GGUFs (suite `host`)
// and on $TTIOM_MODEL against engram_sample.py's 4,096 sampled checkpoint rows (suite `model`).

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "support/gguf_writer.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

using ttiom::GgufSet;
using ttiom::engram::Config;
using ttiom::engram::dequantize_q8_0;
using ttiom::engram::HashConfig;
using ttiom::engram::HashConstants;
using ttiom::engram::HashPolicy;
using ttiom::engram::kColumns;
using ttiom::engram::kRowBytes;
using ttiom::engram::kRowFormat;
using ttiom::engram::kRowValues;
using ttiom::engram::Path;
using ttiom::engram::RowReader;

constexpr int kLayer = 1;
constexpr std::uint32_t kRows = 80;
constexpr std::uint32_t kPaddingFrom = 76;

float fp16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) >> 15) & 1U;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
    const std::uint32_t frac = static_cast<std::uint32_t>(h) & 0x3FFU;
    float v = 0.0f;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(frac), -24);
    } else if (exp == 31) {
        v = frac == 0 ? INFINITY : NAN;
    } else {
        v = std::ldexp(static_cast<float>(1024U + frac), static_cast<int>(exp) - 25);
    }
    return sign != 0 ? -v : v;
}

std::vector<std::uint16_t> bits(std::span<const bfloat16> v) {
    std::vector<std::uint16_t> out;
    out.reserve(v.size());
    for (const bfloat16 x : v) {
        out.push_back(std::bit_cast<std::uint16_t>(x));
    }
    return out;
}

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void add_base_qwen4exp(ttiom::test::GgufWriter& w) {
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", 2);
    w.add_u32("qwen4exp.expert_count", 2);
    w.add_u32("qwen4exp.embedding_length", 32);
    w.add_u32("qwen4exp.expert_feed_forward_length", 32);
    for (int l = 0; l < 2; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        w.add_tensor(pfx + "ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
        w.add_tensor(pfx + "ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
        w.add_tensor(pfx + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
    }
    w.add_array_i32("qwen4exp.ple.layers", {kLayer});
    w.add_array_u64("qwen4exp.ple.layer_multipliers", {3, 5, 7});
    const std::vector<std::uint64_t> primes{3, 5, 7, 3, 5, 7, 3, 5, 3, 5, 7, 3, 5, 7, 3, 5};
    std::vector<std::uint64_t> offsets;
    std::uint64_t off = 0;
    for (const std::uint64_t p : primes) {
        offsets.push_back(off);
        off += p;
    }
    REQUIRE(off == kPaddingFrom);
    w.add_array_u64("qwen4exp.ple.head_vocab_sizes", primes);
    w.add_array_u64("qwen4exp.ple.head_offsets", offsets);
    w.add_u32("qwen4exp.ple.ngram_size", 3);
    w.add_u32("qwen4exp.ple.heads_per_ngram", 8);
    w.add_u32("qwen4exp.ple.conv_kernel", 4);
    w.add_u32("qwen4exp.ple.eos_token_id", 248044);
    w.add_u32("qwen4exp.embedding_length_per_layer_input", kRowValues);
}

struct SyntheticEngram {
    std::filesystem::path dir;
    std::vector<std::byte> stored;
    std::vector<std::uint16_t> decoded;
    std::unique_ptr<GgufSet> valid;
    std::unique_ptr<GgufSet> bad_type;

    SyntheticEngram() {
        const std::filesystem::path base = [] {
            if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
                return std::filesystem::path(d);
            }
            return std::filesystem::temp_directory_path();
        }();
        dir = base / "test_qwen4_engram_synth";
        std::filesystem::create_directories(dir);

        // Deterministic Q8_0 rows covering normal, negative, and subnormal fp16 scales.
        constexpr std::array<std::uint16_t, 8> kScales{0x3c00, 0x3800, 0x4000, 0x3400, 0xbc00, 0x0400, 0x0001, 0x3e00};
        stored.resize(static_cast<std::size_t>(kRows) * kRowBytes);
        decoded.resize(static_cast<std::size_t>(kRows) * kRowValues);
        for (std::uint32_t r = 0; r < kRows; ++r) {
            for (std::size_t b = 0; b < 4; ++b) {
                const std::uint16_t scale_bits = kScales[(r * 4 + b) % kScales.size()];
                const float scale = fp16_to_f32(scale_bits);
                const std::size_t boff = static_cast<std::size_t>(r) * kRowBytes + b * 34;
                std::memcpy(stored.data() + boff, &scale_bits, sizeof(scale_bits));
                for (std::size_t j = 0; j < 32; ++j) {
                    const auto q =
                        static_cast<std::int8_t>(static_cast<int>((r * 37U + b * 13U + j * 7U) % 255U) - 127);
                    stored[boff + 2 + j] = static_cast<std::byte>(q);
                    const bfloat16 bf(scale * static_cast<float>(q));
                    decoded[static_cast<std::size_t>(r) * kRowValues + b * 32 + j] = std::bit_cast<std::uint16_t>(bf);
                }
            }
        }

        {
            ttiom::test::GgufWriter w;
            add_base_qwen4exp(w);
            w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::Q8_0, {kRowValues, kRows}, stored);
            const auto path = dir / "valid.gguf";
            w.write(path);
            valid = std::make_unique<GgufSet>(path);
        }
        {
            ttiom::test::GgufWriter w;
            add_base_qwen4exp(w);
            w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::I32, {kRowValues, 4});
            const auto path = dir / "bad_type.gguf";
            w.write(path);
            bad_type = std::make_unique<GgufSet>(path);
        }
    }

    ~SyntheticEngram() {
        valid.reset();
        bad_type.reset();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

const SyntheticEngram& synth() {
    static const SyntheticEngram s;
    return s;
}

// The ids of the RowReader cases: duplicates, the first and the last row, a block's last slot and the next block's
// first, padding rows past the hash buckets.
std::vector<std::uint32_t> ids() {
    return {0, 0, 29, 30, kRows - 1, kPaddingFrom, kPaddingFrom + 1, 29, 1, 2, kRows - 1};
}

void check_refused(const std::function<void()>& make, const std::string& a, const std::string& b) {
    try {
        make();
        FAIL("not refused");
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        INFO(what);
        CHECK(what.find(a) != std::string::npos);
        CHECK(what.find(b) != std::string::npos);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qwen4 engram: layout constants and synthetic GGUF PLE metadata") {
        CHECK(kRowFormat == "q8_0");
        CHECK(kRowValues == 128);
        CHECK(kRowBytes == 136);
        const auto found = synth().valid->find("per_layer_token_embd.weight");
        REQUIRE(found.has_value());
        CHECK(found->info->type == ttiom::gguf::Type::Q8_0);
        CHECK(found->info->ne == std::vector<std::uint64_t>{kRowValues, kRows});
        const HashConstants c = HashConstants::from(*synth().valid);
        CHECK(c.hash_family == "qwen4");
        CHECK(c.layer_ids == std::vector<int>{kLayer});
        CHECK(c.multipliers == std::vector<std::int64_t>{3, 5, 7});
    }

    TEST_CASE("qwen4 engram: dequantize_q8_0 decodes every synthetic row to its bf16 bit for bit") {
        const auto& s = synth();
        REQUIRE(s.stored.size() == static_cast<std::size_t>(kRows) * kRowBytes);
        REQUIRE(s.decoded.size() == static_cast<std::size_t>(kRows) * kRowValues);
        std::vector<bfloat16> out(kRowValues);
        int wrong = 0;
        for (std::size_t r = 0; r < kRows; ++r) {
            dequantize_q8_0(std::span(s.stored.data() + r * kRowBytes, kRowBytes), out);
            const auto want = std::span(s.decoded).subspan(r * kRowValues, kRowValues);
            wrong += bits(out) != std::vector<std::uint16_t>(want.begin(), want.end());
        }
        CHECK(wrong == 0);
        CHECK_THROWS_AS(dequantize_q8_0(std::vector<std::byte>(132), out), std::invalid_argument);
    }

    TEST_CASE("qwen4 engram: RowReader reads synthetic rows, raw and decoded, on both paths") {
        const auto& s = synth();
        RowReader reader(*s.valid, Config{.decode_readers = 2, .batch_readers = 2});
        const auto list = ids();
        for (const Path path : {Path::Decode, Path::Batch}) {
            std::vector<std::byte> raw(list.size() * kRowBytes);
            CHECK(reader.read(kLayer, list, path, raw) == 8);
            std::vector<bfloat16> values(list.size() * kRowValues);
            reader.issue(0, kLayer, list, path, std::span<bfloat16>(values));
            CHECK(reader.wait(0) == 8);
            for (std::size_t i = 0; i < list.size(); ++i) {
                CAPTURE(i);
                CHECK(std::memcmp(raw.data() + i * kRowBytes, s.stored.data() + list[i] * kRowBytes, kRowBytes) == 0);
                const auto want = std::span(s.decoded).subspan(list[i] * kRowValues, kRowValues);
                CHECK(
                    bits(std::span(values).subspan(i * kRowValues, kRowValues)) ==
                    std::vector<std::uint16_t>(want.begin(), want.end()));
            }
        }
    }

    TEST_CASE("qwen4 engram: a GGUF with unsupported PLE tensor type is refused by RowReader and Lookup") {
        const auto& s = synth();
        check_refused([&] { RowReader(*s.bad_type, Config{}); }, "per_layer_token_embd.weight", "I32");
        const HashPolicy policy = HashPolicy::open(*s.valid);
        check_refused(
            [&] { ttiom::engram::Lookup(*s.bad_type, policy, Config{}); }, "per_layer_token_embd.weight", "I32");
    }

    TEST_CASE("qwen4 engram: Lookup reads the policy's hashed rows bit for bit") {
        const auto& s = synth();
        const HashPolicy policy = HashPolicy::open(*s.valid);
        ttiom::engram::Lookup lookup(*s.valid, policy, Config{.decode_readers = 1, .batch_readers = 1});
        const std::vector<std::int32_t> tokens{1};
        lookup.begin(ttiom::dense::Step{ttiom::dense::Mode::Prefill, tokens, 0, ttiom::dense::Logits::None});
        const auto got = lookup.wait(kLayer);
        REQUIRE(got.size() == static_cast<std::size_t>(kColumns * kRowValues));

        std::array<std::uint32_t, kColumns> expected_ids{};
        policy.rows(0, {}, 1, expected_ids);
        std::vector<std::uint16_t> want;
        want.reserve(static_cast<std::size_t>(kColumns * kRowValues));
        for (const std::uint32_t id : expected_ids) {
            const auto row = std::span(s.decoded).subspan(static_cast<std::size_t>(id) * kRowValues, kRowValues);
            want.insert(want.end(), row.begin(), row.end());
        }
        CHECK(bits(got) == want);
    }
}

// On Qwen's portable GGUF ($TTIOM_MODEL): model_qwen4_engram's sample of engram_sample.py.
#ifdef TTIOM_QWEN4_ENGRAM_SAMPLE
TEST_SUITE("model") {
    TEST_CASE("qwen4 engram: 4,096 sampled rows of $TTIOM_MODEL decode to rtn's rows bit for bit") {
        const auto path = ttiom::test::require_path("TTIOM_MODEL");
        if (!std::filesystem::is_regular_file(path)) {
            std::cerr << "skipped: no regular file at " << path.string() << "\n";
            std::exit(77);
        }
        const std::filesystem::path sample = TTIOM_QWEN4_ENGRAM_SAMPLE;
        const auto id_bytes = read_file(sample / "ids.u32");
        std::vector<std::uint32_t> list(id_bytes.size() / 4);
        std::memcpy(list.data(), id_bytes.data(), id_bytes.size());
        REQUIRE(list.size() == 4096);
        const auto want_bytes = read_file(sample / "rows.bf16");
        REQUIRE(want_bytes.size() == list.size() * kRowValues * 2);

        const GgufSet real(path);
        const auto found = real.find("per_layer_token_embd.weight");
        REQUIRE(found.has_value());
        CHECK(found->info->ne.size() == 2);
        CHECK(found->info->ne[0] == static_cast<std::uint64_t>(kRowValues));
        CHECK(found->info->ne[1] == 160'003'584);
        const HashConstants c = HashConstants::from(real);
        REQUIRE(c.layer_ids.size() == 1);
        const int layer = c.layer_ids[0];
        RowReader reader(real, Config{});
        std::vector<bfloat16> values(list.size() * kRowValues);
        reader.issue(0, layer, list, Path::Batch, std::span<bfloat16>(values));
        reader.wait(0);
        CHECK(std::memcmp(values.data(), want_bytes.data(), want_bytes.size()) == 0);
    }
}
#endif
