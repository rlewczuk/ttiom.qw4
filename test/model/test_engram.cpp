// SPDX-License-Identifier: Apache-2.0

// Qwen's q8_0 Engram decode, RowReader, and Lookup on the converter-built mini Engram File
// (qwen4-model/engram.gguf, version 2) of test/loader/make_fixtures.py, against the generator's rows:
// ttiom.convert.rtn's q8_0 of the checkpoint rows and its decode then .bfloat16().

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>

#include "test_paths.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/engram_file.hpp"

namespace {

using json = nlohmann::json;
using ttiom::EngramFile;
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

const std::filesystem::path& fixtures() {
    static const std::filesystem::path dir = TTIOM_LOADER_FIXTURES;
    return dir;
}

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

const json& record() {
    static const json r = [] {
        std::ifstream f(fixtures() / "record.json");
        REQUIRE(f);
        return json::parse(f);
    }();
    return r;
}

const json& q() { return record()["qwen4"]["engram"]; }

const EngramFile& file() {
    static const EngramFile f =
        EngramFile::open(fixtures() / record()["qwen4"]["dir"].get<std::string>() / "engram.gguf");
    return f;
}

// The generator's rows: stored (136 B each) and decoded (128 bf16 bits each).
const std::vector<char>& stored() {
    static const std::vector<char> s = read_file(fixtures() / q()["stored"].get<std::string>());
    return s;
}

const std::vector<std::uint16_t>& decoded() {
    static const std::vector<std::uint16_t> d = [] {
        const auto bytes = read_file(fixtures() / q()["bf16"].get<std::string>());
        std::vector<std::uint16_t> v(bytes.size() / 2);
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return v;
    }();
    return d;
}

std::vector<std::uint16_t> bits(std::span<const bfloat16> v) {
    std::vector<std::uint16_t> out;
    for (const bfloat16 x : v) {
        out.push_back(std::bit_cast<std::uint16_t>(x));
    }
    return out;
}

// The ids of the RowReader cases: duplicates, the first and the last row, a block's last slot and the next block's
// first, padding rows past the hash buckets.
std::vector<std::uint32_t> ids() {
    const auto rows = q()["rows"].get<std::uint32_t>();
    const auto padding = q()["padding_from"].get<std::uint32_t>();
    return {0, 0, 29, 30, rows - 1, padding, padding + 1, 29, 1, 2, rows - 1};
}

void check_refused(const std::function<void()>& make, const std::string& a, const std::string& b) {
    try {
        make();
        FAIL("not refused");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        INFO(what);
        CHECK(what.find(a) != std::string::npos);
        CHECK(what.find(b) != std::string::npos);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qwen4 engram: the file is version 2 of Qwen's q8_0 layout") {
        CHECK(kRowFormat == "q8_0");
        CHECK(kRowValues == 128);
        CHECK(kRowBytes == 136);
        CHECK(file().version() == 2);
        CHECK(file().row_format() == kRowFormat);
        CHECK(file().row_values() == static_cast<std::uint32_t>(kRowValues));
        CHECK(file().row_bytes() == kRowBytes);
        CHECK(file().hash_family() == "qwen4");
        CHECK(file().rows(q()["layer"].get<int>()) == q()["rows"].get<std::uint64_t>());
    }

    TEST_CASE("qwen4 engram: dequantize_q8_0 decodes every generator row to its bf16 bit for bit") {
        const auto n = q()["rows"].get<std::size_t>();
        REQUIRE(stored().size() == n * kRowBytes);
        REQUIRE(decoded().size() == n * kRowValues);
        std::vector<bfloat16> out(kRowValues);
        int wrong = 0;
        for (std::size_t r = 0; r < n; ++r) {
            dequantize_q8_0(std::as_bytes(std::span(stored().data() + r * kRowBytes, kRowBytes)), out);
            const auto want = std::span(decoded()).subspan(r * kRowValues, kRowValues);
            wrong += bits(out) != std::vector<std::uint16_t>(want.begin(), want.end());
        }
        CHECK(wrong == 0);
        CHECK_THROWS_AS(dequantize_q8_0(std::vector<std::byte>(132), out), std::invalid_argument);
    }

    TEST_CASE("qwen4 engram: RowReader reads the generator's rows, raw and decoded, on both paths") {
        RowReader reader(file(), Config{.decode_readers = 2, .batch_readers = 2});
        const int layer = q()["layer"].get<int>();
        const auto list = ids();
        for (const Path path : {Path::Decode, Path::Batch}) {
            std::vector<std::byte> raw(list.size() * kRowBytes);
            CHECK(reader.read(layer, list, path, raw) == 8);
            std::vector<bfloat16> values(list.size() * kRowValues);
            reader.issue(0, layer, list, path, std::span<bfloat16>(values));
            CHECK(reader.wait(0) == 8);
            for (std::size_t i = 0; i < list.size(); ++i) {
                CAPTURE(i);
                CHECK(std::memcmp(raw.data() + i * kRowBytes, stored().data() + list[i] * kRowBytes, kRowBytes) == 0);
                const auto want = std::span(decoded()).subspan(list[i] * kRowValues, kRowValues);
                CHECK(
                    bits(std::span(values).subspan(i * kRowValues, kRowValues)) ==
                    std::vector<std::uint16_t>(want.begin(), want.end()));
            }
        }
    }

    TEST_CASE("qwen4 engram: a file with another row_format is refused by RowReader and Lookup naming both") {
        const EngramFile other = EngramFile::open(fixtures() / record()["engram"]["other_format"].get<std::string>());
        check_refused([&] { RowReader(other, Config{}); }, "other", "q8_0");
        const HashPolicy policy(HashConstants::from(file()), HashConfig::qwen4());
        check_refused([&] { ttiom::engram::Lookup(other, policy, Config{}); }, "other", "q8_0");
    }

    TEST_CASE("qwen4 engram: Lookup reads the policy's hashed rows bit for bit") {
        const HashPolicy policy(HashConstants::from(file()), HashConfig::qwen4());
        ttiom::engram::Lookup lookup(file(), policy, Config{.decode_readers = 1, .batch_readers = 1});
        const std::vector<std::int32_t> tokens{1};
        lookup.begin(ttiom::dense::Step{ttiom::dense::Mode::Prefill, tokens, 0, ttiom::dense::Logits::None});
        const auto got = lookup.wait(q()["layer"].get<int>());
        REQUIRE(got.size() == static_cast<std::size_t>(kColumns * kRowValues));

        std::array<std::uint32_t, kColumns> expected_ids{};
        policy.rows(0, {}, 1, expected_ids);
        std::vector<std::uint16_t> want;
        want.reserve(static_cast<std::size_t>(kColumns * kRowValues));
        for (const std::uint32_t id : expected_ids) {
            const auto row = std::span(decoded()).subspan(static_cast<std::size_t>(id) * kRowValues, kRowValues);
            want.insert(want.end(), row.begin(), row.end());
        }
        CHECK(bits(got) == want);
    }
}

// On Qwen's real Model Directory: model_qwen4_engram's sample of engram_sample.py.
TEST_SUITE("model") {
    TEST_CASE("qwen4 engram: 4,096 sampled rows of the real file decode to rtn's rows bit for bit") {
        const auto dir = ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR");
        if (!std::filesystem::exists(dir / "engram.gguf")) {
            std::cerr << "skipped: no " << (dir / "engram.gguf").string()
                      << "; ttiom-convert build writes it (python/tests/qwen4/convert/test_model.py)\n";
            std::exit(77);
        }
        const std::filesystem::path sample = TTIOM_QWEN4_ENGRAM_SAMPLE;
        const auto id_bytes = read_file(sample / "ids.u32");
        std::vector<std::uint32_t> list(id_bytes.size() / 4);
        std::memcpy(list.data(), id_bytes.data(), id_bytes.size());
        REQUIRE(list.size() == 4096);
        const auto want_bytes = read_file(sample / "rows.bf16");
        REQUIRE(want_bytes.size() == list.size() * kRowValues * 2);

        const EngramFile real = EngramFile::open(dir / "engram.gguf");
        CHECK(real.version() == 2);
        CHECK(real.layers().size() == 1);
        const int layer = real.layers()[0];
        CHECK(real.rows(layer) == 160'003'584);
        RowReader reader(real, Config{});
        std::vector<bfloat16> values(list.size() * kRowValues);
        reader.issue(0, layer, list, Path::Batch, std::span<bfloat16>(values));
        reader.wait(0);
        CHECK(std::memcmp(values.data(), want_bytes.data(), want_bytes.size()) == 0);
    }
}
