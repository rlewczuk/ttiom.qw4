// SPDX-License-Identifier: Apache-2.0

// RUNTIME on the host: the embedding gather on the synthetic Device Pack, the E0 region plan, Config validation
// (dense::detail::check_config) and the hook defaults. Expected bytes come from record.json's offsets, never from
// the PackTensor under test.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/embedding.hpp"
#include "dense/runtime.hpp"
#include "loader_test.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/io.hpp"

using ttiom::DevicePack;
using ttiom::dense::Config;
using ttiom::dense::e0_regions;
using ttiom::dense::E0Region;
using ttiom::dense::EmbeddingTable;
using ttiom::dense::detail::check_config;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;

namespace {

constexpr int kExperts = 256;
constexpr int kTopK = 8;

const DevicePack& synthetic_pack() {
    static const DevicePack pack = DevicePack::open(fixture("model/device-pack.gguf"));
    return pack;
}

const nlohmann::json& record_tensor(const std::string& name) {
    for (const auto& t : record()["pack"]["tensors"]) {
        if (t["name"] == name) {
            return t;
        }
    }
    throw std::runtime_error("no tensor " + name + " in record.json");
}

}  // namespace

TEST_CASE("EmbeddingTable::gather returns each token's row of the Pack") {
    const DevicePack& pack = synthetic_pack();
    const auto& rec = record_tensor("embed.weight");
    const auto vocab = record()["pack"]["vocab"].get<int>();
    const auto width = rec["shape"][2].get<std::size_t>();
    const std::size_t row = width * 2;
    REQUIRE(rec["size"].get<std::size_t>() == static_cast<std::size_t>(vocab) * row);

    const EmbeddingTable table(pack, *pack.find("embed.weight"));
    CHECK(table.vocab() == vocab);
    CHECK(table.width() == static_cast<int>(width));

    const std::vector<std::int32_t> tokens{0, 7, vocab - 1, 7, 513};
    std::vector<std::byte> out(tokens.size() * row);
    table.gather(tokens, out);
    ttiom::io::AlignedBuffer buf;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        CAPTURE(i);
        const ttiom::FileRange range{
            .file = 0, .offset = rec["offset"].get<std::uint64_t>() + (tokens[i] * row), .size = row};
        const auto expected = pack.read(range, buf);
        CHECK(std::memcmp(out.data() + (i * row), expected.data(), row) == 0);
    }

    CHECK_THROWS_AS(table.gather(std::vector<std::int32_t>{vocab}, std::span(out).first(row)), std::out_of_range);
    CHECK_THROWS_AS(table.gather(std::vector<std::int32_t>{-1}, std::span(out).first(row)), std::out_of_range);
    CHECK_THROWS_AS(table.gather(tokens, std::span(out).first(row)), std::out_of_range);
}

TEST_CASE("The E0 region plan zeroes the rows that turned into padding") {
    CHECK(e0_regions(16, 1) == std::vector<E0Region>{{0, 1, false}, {1, 15, true}});
    CHECK(e0_regions(1, 16) == std::vector<E0Region>{{0, 16, false}});
    CHECK(e0_regions(20, 20) == std::vector<E0Region>{{0, 20, false}});
    CHECK(e0_regions(0, 1) == std::vector<E0Region>{{0, 1, false}});
}

TEST_CASE("check_config refuses a Config the Runtime does not run") {
    CHECK_NOTHROW(check_config(Config{}, kExperts, kTopK));
    for (const int chunk : {32, 224, 256, 512, 1'024, 4'096}) {
        CAPTURE(chunk);
        CHECK_NOTHROW(check_config(Config{.context_length = 1, .chunk_tokens = chunk}, kExperts, kTopK));
    }
    for (const Config& c : {
             Config{.chunk_tokens = 48},
             Config{.chunk_tokens = 0},
             Config{.chunk_tokens = 16},
             Config{.context_length = 0},
             Config{.context_length = -1},
             Config{.alternates = -1},
             Config{.alternates = kExperts - kTopK + 1},
         }) {
        CAPTURE(c.context_length);
        CAPTURE(c.chunk_tokens);
        CAPTURE(c.alternates);
        CHECK_THROWS_AS(check_config(c, kExperts, kTopK), std::invalid_argument);
    }
    CHECK_NOTHROW(check_config(Config{.alternates = kExperts - kTopK}, kExperts, kTopK));
}

TEST_CASE("check_config: sweep_tokens 0 or a multiple of chunk_tokens, above it only past 32-row chunks") {
    CHECK(Config{}.sweep_tokens == 0);
    CHECK(ttiom::dense::sweep_rows(Config{}) == 2'048);
    CHECK(ttiom::dense::sweep_rows(Config{.chunk_tokens = 128, .sweep_tokens = 512}) == 512);
    for (const Config& c : {
             Config{.chunk_tokens = 128, .sweep_tokens = 128},
             Config{.chunk_tokens = 128, .sweep_tokens = 512},
             Config{.chunk_tokens = 2'048, .sweep_tokens = 32'768},
             Config{.context_length = 16, .chunk_tokens = 32, .sweep_tokens = 32},
         }) {
        CAPTURE(c.chunk_tokens);
        CAPTURE(c.sweep_tokens);
        CHECK_NOTHROW(check_config(c, kExperts, kTopK));
    }
    for (const Config& c : {
             Config{.chunk_tokens = 128, .sweep_tokens = 64},                          // below the chunk
             Config{.chunk_tokens = 128, .sweep_tokens = 320},                         // not a multiple
             Config{.chunk_tokens = 128, .sweep_tokens = -128},                        // negative
             Config{.chunk_tokens = 32, .sweep_tokens = 64},                           // a sweep needs the chunk shape
             Config{.context_length = 256, .chunk_tokens = 128, .sweep_tokens = 512},  // past the context
         }) {
        CAPTURE(c.chunk_tokens);
        CAPTURE(c.sweep_tokens);
        CHECK_THROWS_AS(check_config(c, kExperts, kTopK), std::invalid_argument);
    }
}

namespace {

// Hooks that override only what a chunk-step hook overrides.
struct PlainMoe : ttiom::dense::MoeHook {
    int route(const ttiom::dense::MoeInput&) override { return 0; }
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor&) override {}
};
struct PlainEngram : ttiom::dense::EngramHook {
    std::vector<std::pair<std::size_t, int>> uploads;  // (Step rows, layer)
    void upload(const ttiom::dense::Step& step, int layer) override { uploads.emplace_back(step.tokens.size(), layer); }
    const ttnn::Tensor& rows(int, int) override {
        static const ttnn::Tensor kNone;
        return kNone;
    }
};

}  // namespace

TEST_CASE("Hook defaults: cold_sum throws, the row-range upload forwards a whole Step and throws for a part") {
    using ttiom::dense::Mode;
    using ttiom::dense::MoeInput;
    using ttiom::dense::Step;
    const std::vector<std::int32_t> tokens(300, 7);
    const Step step{.mode = Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = ttiom::dense::Logits::None};
    PlainMoe moe;
    const MoeInput in{
        .step = step,
        .layer = 3,
        .rows = 128,
        .k = kTopK,
        .picks = {},
        .weights = {},
        .x_host = {},
        .chunk = 1,
        .chunks = 3,
        .first_row = 128};
    CHECK(
        MoeInput{.step = step, .layer = 0, .rows = 1, .k = kTopK, .picks = {}, .weights = {}, .x_host = {}}.chunks ==
        1);
    CHECK_THROWS_AS(moe.cold_sum(in), std::logic_error);
    PlainEngram plain;
    ttiom::dense::EngramHook& engram = plain;  // as DENSE calls it: PlainEngram's upload hides the overload
    engram.upload(step, 1, 0, 300);
    CHECK(plain.uploads == std::vector<std::pair<std::size_t, int>>{{300, 1}});
    CHECK_THROWS_AS(engram.upload(step, 14, 128, 128), std::logic_error);
    CHECK_THROWS_AS(engram.upload(step, 14, 0, 128), std::logic_error);
    CHECK(plain.uploads.size() == 1);
}

TEST_CASE("check_config: sessions outside [1, 32] throw, 2 to 32 pass") {
    CHECK(Config{}.sessions == 1);
    for (const int sessions : {1, 2, 32}) {
        CAPTURE(sessions);
        CHECK_NOTHROW(check_config(Config{.sessions = sessions}, kExperts, kTopK));
    }
    for (const int sessions : {0, -1, 33}) {
        CAPTURE(sessions);
        CHECK_THROWS_AS(check_config(Config{.sessions = sessions}, kExperts, kTopK), std::invalid_argument);
    }
}
