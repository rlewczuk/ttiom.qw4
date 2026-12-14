// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/error.hpp"

using ttiom::EngramFile;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using ttiom::test::loader::shm_copy;
using json = nlohmann::json;

namespace {

constexpr std::size_t kRowBytes = 136;
constexpr std::size_t kRowsPerBlock = 30;
constexpr int kLayer = 1;

const json& engram() { return record()["engram"]; }

EngramFile open_synthetic() { return EngramFile::open(fixture(engram()["file"].get<std::string>())); }

// The same file from a tmpfs copy, for the cases of thousands of row reads: their O_DIRECT reads do not wait on the
// fixtures' disk (29.6 s and 15.9 s with /v/data2 saturated, 0.1 s quiet; 002-ENGINE/TESTS-SLOW-UNDER-DATA2-IO).
EngramFile open_synthetic_shm() { return EngramFile::open(shm_copy(engram()["file"].get<std::string>())); }

using Row = std::array<std::byte, kRowBytes>;

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Layer 1's rows from the oracle file engram.py wrote, independent of the Engram File.
const std::vector<Row>& oracle() {
    static const std::vector<Row> rows = [] {
        const auto bytes = read_file(fixture(engram()["rows"][std::to_string(kLayer)].get<std::string>()));
        std::vector<Row> table(bytes.size() / sizeof(Row));
        std::memcpy(table.data(), bytes.data(), table.size() * sizeof(Row));
        return table;
    }();
    return rows;
}

// The record's absolute offset of the tensor of name.
std::uint64_t tensor_offset(const std::string& name) {
    for (const auto& t : engram()["tensors"]) {
        if (t["name"].get<std::string>() == name) {
            return t["offset"].get<std::uint64_t>();
        }
    }
    FAIL("no tensor " << name << " in the record");
    return 0;
}

std::uint64_t table_offset(int layer) { return tensor_offset("layers." + std::to_string(layer) + ".engram.rows"); }

Row read_row(const EngramFile& file, int layer, std::uint64_t row) {
    Row got{};
    file.read_row(layer, row, got);
    return got;
}

// The record's value of a key, read back with the getter of its recorded type.
void check_value(const ttiom::gguf::Reader& reader, const json& kv) {
    const auto key = kv["key"].get<std::string>();
    const auto type = kv["type"].get<std::string>();
    const json& value = kv["value"];
    CAPTURE(key);
    if (!kv["array"].get<bool>()) {
        if (type == "STRING") {
            CHECK(reader.get<std::string>(key) == value.get<std::string>());
        } else {
            REQUIRE(type == "UINT32");
            CHECK(reader.get<std::uint32_t>(key) == value.get<std::uint32_t>());
        }
    } else if (type == "STRING") {
        CHECK(reader.get_array<std::string>(key) == value.get<std::vector<std::string>>());
    } else if (type == "INT32") {
        CHECK(reader.get_array<std::int32_t>(key) == value.get<std::vector<std::int32_t>>());
    } else if (type == "UINT16") {
        CHECK(reader.get_array<std::uint16_t>(key) == value.get<std::vector<std::uint16_t>>());
    } else {
        REQUIRE(type == "UINT64");
        CHECK(reader.get_array<std::uint64_t>(key) == value.get<std::vector<std::uint64_t>>());
    }
}

// EngramFile::open(path) throws LoadError whose message contains the path and word.
void check_open_fails(const std::filesystem::path& path, const std::string& word) {
    CAPTURE(path);
    try {
        EngramFile::open(path);
        FAIL("no LoadError");
    } catch (const ttiom::LoadError& e) {
        const std::string what = e.what();
        CHECK_MESSAGE(what.find(path.string()) != std::string::npos, "path not in: " << what);
        CHECK_MESSAGE(what.find(word) != std::string::npos, "'" << word << "' not in: " << what);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("engram: open gives the synthetic v2 file's layout, layers, rows, path and keys") {
        const EngramFile file = open_synthetic();
        CHECK(file.path() == fixture(engram()["file"].get<std::string>()));
        CHECK(file.version() == 2);
        CHECK(file.row_format() == "q8_0");
        CHECK(file.row_values() == 128);
        CHECK(file.row_bytes() == kRowBytes);
        CHECK(file.rows_per_block() == kRowsPerBlock);
        CHECK(file.hash_family() == "qwen4");
        CHECK(std::vector<int>(file.layers().begin(), file.layers().end()) == std::vector<int>{kLayer});

        std::vector<std::int32_t> num_embeddings;
        std::vector<std::string> keys;
        for (const auto& kv : engram()["kv"]) {
            keys.push_back(kv["key"].get<std::string>());
            if (keys.back() == "ttiom-engram.num_embeddings") {
                num_embeddings = kv["value"].get<std::vector<std::int32_t>>();
            }
        }
        REQUIRE(num_embeddings.size() == 1);
        CHECK(file.rows(kLayer) == static_cast<std::uint64_t>(num_embeddings[0]));

        const auto& metadata = file.metadata();
        CHECK(std::vector<std::string>(metadata.keys().begin(), metadata.keys().end()) == keys);
        for (const auto& kv : engram()["kv"]) {
            check_value(metadata, kv);
        }
        CHECK(metadata.data_offset() == ttiom::engram_data_offset);
        CHECK(metadata.data_offset() == engram()["data_offset"].get<std::uint64_t>());
    }

    TEST_CASE("engram: row_offset follows docs/formats.md and holds the oracle's row") {
        const EngramFile file = open_synthetic();
        const auto bytes = read_file(file.path());
        const auto& rows = oracle();
        REQUIRE(file.rows(kLayer) == rows.size());
        for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{29}, std::uint64_t{30}, rows.size() - 1}) {
            CAPTURE(r);
            const std::uint64_t offset = file.row_offset(kLayer, r);
            CHECK(
                offset ==
                table_offset(kLayer) + r / kRowsPerBlock * ttiom::engram_block_bytes + r % kRowsPerBlock * kRowBytes);
            REQUIRE(offset + sizeof(Row) <= bytes.size());
            CHECK(std::memcmp(bytes.data() + offset, rows[r].data(), sizeof(Row)) == 0);
        }
    }

    TEST_CASE("engram: read_row gives the oracle's first, last and 1,000 random rows") {
        const EngramFile file = open_synthetic_shm();
        std::mt19937_64 rng(20261103);
        const auto& rows = oracle();
        std::vector<std::uint64_t> picks{0, 29, 30, rows.size() - 1};
        std::uniform_int_distribution<std::uint64_t> pick(0, rows.size() - 1);
        for (int i = 0; i < 1000; ++i) {
            picks.push_back(pick(rng));
        }
        int wrong = 0;
        for (const std::uint64_t r : picks) {
            wrong += read_row(file, kLayer, r) != rows[r];
        }
        CHECK(wrong == 0);
    }

    TEST_CASE("engram: 16 threads sharing one EngramFile all read the oracle's rows") {
        const EngramFile file = open_synthetic_shm();
        const auto& oracle_rows = oracle();  // loaded before the threads start
        std::atomic<int> wrong{0};
        std::vector<std::thread> threads;
        threads.reserve(16);
        for (int t = 0; t < 16; ++t) {
            threads.emplace_back([&, t] {
                std::mt19937_64 rng(2000 + t);
                for (int i = 0; i < 1000; ++i) {
                    const std::uint64_t r =
                        std::uniform_int_distribution<std::uint64_t>(0, oracle_rows.size() - 1)(rng);
                    if (read_row(file, kLayer, r) != oracle_rows[r]) {
                        wrong.fetch_add(1);
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        CHECK(wrong.load() == 0);
    }

    TEST_CASE("engram: a layer without a table, a row past the table, or a wrong dst size throws") {
        const EngramFile file = open_synthetic();
        Row dst{};
        for (const int layer : {0, 2, 14}) {
            CAPTURE(layer);
            CHECK_THROWS_AS(file.rows(layer), std::out_of_range);
            CHECK_THROWS_AS(file.row_offset(layer, 0), std::out_of_range);
            CHECK_THROWS_AS(file.read_row(layer, 0, dst), std::out_of_range);
            CHECK_THROWS_AS(file.primes(layer), std::out_of_range);
            CHECK_THROWS_AS(file.offsets(layer), std::out_of_range);
            CHECK_THROWS_AS(file.multipliers(layer), std::out_of_range);
        }
        const std::uint64_t rows = oracle().size();
        CHECK_THROWS_AS(file.row_offset(kLayer, rows), std::out_of_range);
        CHECK_THROWS_AS(file.read_row(kLayer, rows, dst), std::out_of_range);
        CHECK_NOTHROW(file.read_row(kLayer, rows - 1, dst));

        std::array<std::byte, kRowBytes - 1> short_row{};
        CHECK_THROWS_AS(file.read_row(kLayer, 0, short_row), std::invalid_argument);
    }

    TEST_CASE("engram: hash tables equal the record's") {
        const EngramFile file = open_synthetic();
        using Values = std::vector<std::int64_t>;
        const auto values = [](std::span<const std::int64_t> s) { return Values(s.begin(), s.end()); };
        CHECK(values(file.primes(kLayer)) == engram()["primes"].get<Values>());
        CHECK(values(file.offsets(kLayer)) == engram()["offsets"].get<Values>());
        CHECK(values(file.multipliers(kLayer)) == engram()["multipliers"].get<Values>());
        CHECK(file.primes(kLayer).size() == 16);
        CHECK(file.multipliers(kLayer).size() == 3);
    }

    TEST_CASE("engram: version 1 is refused with LoadError naming the file and version_major") {
        check_open_fails(fixture("engram-bad/version1.gguf"), "version_major");
    }

    TEST_CASE("engram: each faulty file throws LoadError naming the file and its broken rule") {
        const json& bad = engram()["bad"];
        CHECK(bad.size() == 6);
        for (const auto& [name, word] : bad.items()) {
            check_open_fails(fixture(name), word.get<std::string>());
        }
    }

    TEST_CASE("engram: a generic GGUF throws LoadError naming the file and general.architecture") {
        check_open_fails(
            fixture(record()["gguf"]["files"]["generic-a4096.gguf"]["file"].get<std::string>()),
            "general.architecture");
    }

    TEST_CASE("engram: a missing file throws LoadError naming the path") {
        check_open_fails(fixture("model/no-such-engram.gguf"), "no-such-engram.gguf");
    }
}
