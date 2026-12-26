// SPDX-License-Identifier: Apache-2.0

// engram_lookup_host (LOOKUP spec § Tests): the host half of Engram. Hashing, row reads, and Lookup on an in-process
// synthetic portable qwen4exp GGUF, and q8_0 dequantization against an independent fp16 decode.

#include <doctest/doctest.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "../host/alloc_hook.hpp"
#include "engram/testing_lookup.hpp"
#include "gguf_writer.hpp"
#include "model/model.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/gguf_set.hpp"

using namespace ttiom::engram;
using ttiom::GgufSet;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;

namespace {

constexpr int kTokenValues = kColumns * kRowValues;  // 2048 per token and layer
constexpr int kPleLayer = 1;
constexpr std::array<int, kLayers> kTestLayers{kPleLayer};
constexpr std::uint64_t kRowsPerHead = 64;
constexpr std::uint64_t kTableRows = static_cast<std::uint64_t>(kColumns) * kRowsPerHead;  // 16 * 64 = 1024

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(std::string_view tag) {
        static std::atomic<std::uint64_t> seq{0};
        const char* base_env = std::getenv("TTIOM_TEST_TMP_DIR");
        const std::filesystem::path base = (base_env != nullptr && base_env[0] != '\0')
                                               ? std::filesystem::path(base_env)
                                               : std::filesystem::temp_directory_path();
        path = base / ("ttiom_engram_lookup_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" +
                       std::to_string(seq.fetch_add(1)));
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

std::uint16_t bits(bfloat16 v) { return std::bit_cast<std::uint16_t>(v); }

// Independent IEEE fp16 decode via ldexp for testing dequantize_q8_0.
float fp16_ref(std::uint16_t h) {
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

std::vector<std::byte> make_q8_0_payload(std::size_t rows) {
    std::vector<std::byte> data(rows * kRowBytes);
    for (std::size_t r = 0; r < rows; ++r) {
        std::byte* row = data.data() + r * kRowBytes;
        for (std::size_t b = 0; b < 4; ++b) {
            std::byte* blk = row + b * 34;
            const std::uint16_t h = static_cast<std::uint16_t>(0x3400u + ((r * 7 + b * 3) & 0x07FFu));
            blk[0] = static_cast<std::byte>(h & 0xFFu);
            blk[1] = static_cast<std::byte>(h >> 8);
            for (std::size_t i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<std::byte>((r * 31 + b * 11 + i * 7) & 0xFFu);
            }
        }
    }
    return data;
}

struct SyntheticFixture {
    TempDir tmp{"fixture"};
    std::vector<std::byte> payload;
    std::filesystem::path gguf_path;
    GgufSet gguf;
    HashPolicy policy;

    static std::filesystem::path write_gguf(const std::filesystem::path& dir, const std::vector<std::byte>& payload) {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 2);
        w.add_u32("qwen4exp.expert_count", 1);
        w.add_u32("qwen4exp.embedding_length", 32);
        w.add_u32("qwen4exp.expert_feed_forward_length", 32);
        w.add_array_i32("qwen4exp.ple.layers", {kPleLayer});
        w.add_u32("qwen4exp.ple.ngram_size", 3);
        w.add_u32("qwen4exp.ple.heads_per_ngram", 8);
        w.add_u32("qwen4exp.ple.conv_kernel", 4);
        w.add_u32("qwen4exp.ple.eos_token_id", static_cast<std::uint32_t>(kEos));
        w.add_u32("qwen4exp.embedding_length_per_layer_input", static_cast<std::uint32_t>(kRowValues));
        w.add_array_u64("qwen4exp.ple.layer_multipliers", {3, 5, 7});
        std::vector<std::uint64_t> offsets(static_cast<std::size_t>(kColumns));
        std::vector<std::uint64_t> vocab_sizes(static_cast<std::size_t>(kColumns), kRowsPerHead);
        for (std::size_t c = 0; c < static_cast<std::size_t>(kColumns); ++c) {
            offsets[c] = c * kRowsPerHead;
        }
        w.add_array_u64("qwen4exp.ple.head_offsets", offsets);
        w.add_array_u64("qwen4exp.ple.head_vocab_sizes", vocab_sizes);
        for (int layer = 0; layer < 2; ++layer) {
            const std::string pfx = "blk." + std::to_string(layer) + ".";
            w.add_tensor(pfx + "ffn_gate_up_exps.weight", Type::F32, {32, 64, 1});
            w.add_tensor(pfx + "ffn_down_exps.weight", Type::F32, {32, 32, 1});
        }
        w.add_tensor(
            "per_layer_token_embd.weight", Type::Q8_0, {static_cast<std::uint64_t>(kRowValues), kTableRows}, payload);
        const auto path = dir / "model.gguf";
        w.write(path);
        return path;
    }

    SyntheticFixture() :
        payload(make_q8_0_payload(kTableRows)),
        gguf_path(write_gguf(tmp.path, payload)),
        gguf(gguf_path),
        policy(HashPolicy::open(gguf)) {}
};

const SyntheticFixture& synthetic_fixture() {
    static const SyntheticFixture fx;
    return fx;
}

// The ids of tokens [0, n) hashed in steps of `rows` (the last one shorter), Decode for 1 row, Score for `score`.
std::vector<std::uint32_t> hash_in_steps(
    Hasher& hasher, std::span<const std::int32_t> tokens, std::size_t rows, bool score = false) {
    std::vector<std::uint32_t> ids;
    for (std::size_t start = 0; start < tokens.size(); start += rows) {
        const auto n = std::min(rows, tokens.size() - start);
        const Mode mode = score ? Mode::Score : n == 1 && rows == 1 ? Mode::Decode : Mode::Prefill;
        const auto step_ids = hasher.hash(
            Step{mode, tokens.subspan(start, n), static_cast<std::int64_t>(start), ttiom::dense::Logits::None});
        ids.insert(ids.end(), step_ids.begin(), step_ids.end());
    }
    return ids;
}

// A step with per-row fields, built run by run: each run is one Session's rows at consecutive positions.
struct Rows {
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<Mode> modes;

    // tokens of session at positions [start, start + tokens.size()); mode Decode for one row, else Prefill.
    Rows& run(int session, std::span<const std::int32_t> run_tokens, std::int64_t start) {
        for (std::size_t i = 0; i < run_tokens.size(); ++i) {
            tokens.push_back(run_tokens[i]);
            sessions.push_back(session);
            positions.push_back(start + static_cast<std::int64_t>(i));
            modes.push_back(run_tokens.size() == 1 ? Mode::Decode : Mode::Prefill);
        }
        return *this;
    }
    Step step() const {
        return Step{
            .mode = modes.at(0),
            .tokens = tokens,
            .start_pos = positions.at(0),
            .logits = ttiom::dense::Logits::None,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

// The synthetic portable GGUF, opened once.
const GgufSet& synthetic() { return synthetic_fixture().gguf; }

// Concrete Qwen4 HashPolicy over the synthetic portable GGUF.
const HashPolicy& synthetic_policy() { return synthetic_fixture().policy; }

// One row's 16 ids of a [rows, kLayers, kColumns] output.
std::vector<std::uint32_t> row_ids(std::span<const std::uint32_t> ids, std::size_t row) {
    const auto r = ids.subspan(row * kLayers * kColumns, std::size_t{kLayers} * kColumns);
    return {r.begin(), r.end()};
}

// The ids of a whole sequence hashed in one pass by a fresh Hasher.
std::vector<std::uint32_t> alone(std::span<const std::int32_t> tokens) {
    Hasher hasher(synthetic_policy());
    return hasher.hash(Step{Mode::Prefill, tokens, 0, ttiom::dense::Logits::None});
}

// Whether calling f throws E whose message names `what`.
template <typename E, typename F>
bool throws_naming(F&& f, const std::string& what) {
    try {
        f();
    } catch (const E& e) {
        INFO(e.what());
        return std::string(e.what()).find(what) != std::string::npos;
    }
    return false;
}

// The synthetic PLE table's raw Q8_0 rows at a 136-B stride.
const std::vector<std::byte>& table_rows(int layer) {
    REQUIRE(layer == kPleLayer);
    return synthetic_fixture().payload;
}

// n row ids of a layer, fixed-seed uniform over the table: with duplicates from n = 48 on.
std::vector<std::uint32_t> random_ids(int layer, std::size_t n, unsigned seed) {
    REQUIRE(layer == kPleLayer);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::uint32_t> pick(0, static_cast<std::uint32_t>(kTableRows - 1));
    std::vector<std::uint32_t> ids(n);
    for (auto& id : ids) {
        id = pick(rng);
    }
    return ids;
}

std::size_t distinct(std::span<const std::uint32_t> ids) { return std::set(ids.begin(), ids.end()).size(); }

// n token ids below Qwen4's vocabulary (kVocab), fixed seed.
std::vector<std::int32_t> random_tokens(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::int32_t> pick(0, kVocab - 1);
    std::vector<std::int32_t> tokens(n);
    for (auto& t : tokens) {
        t = pick(rng);
    }
    return tokens;
}

// Layer index t's ids of a Hasher output [rows, kLayers, kColumns], in token order.
std::vector<std::uint32_t> layer_ids(std::span<const std::uint32_t> ids, int t) {
    std::vector<std::uint32_t> out;
    for (std::size_t r = 0; r < ids.size() / (std::size_t{kLayers} * kColumns); ++r) {
        const auto row = ids.subspan((r * kLayers + t) * kColumns, kColumns);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

// The expected wait() output of a layer: q8_0 dequantize of the plain-pread rows at the ids, [rows, kTokenValues].
std::vector<bfloat16> expected_rows(int layer, std::span<const std::uint32_t> ids) {
    const auto& table = table_rows(layer);
    std::vector<bfloat16> out(ids.size() * kRowValues);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        dequantize_q8_0(
            std::span<const std::byte>(table.data() + std::size_t{ids[i]} * kRowBytes, kRowBytes),
            std::span<bfloat16>(out.data() + i * kRowValues, kRowValues));
    }
    return out;
}

// Bitwise: random synthetic bytes can produce NaN scales, so float == would fail on equal bits.
bool same_bits(std::span<const bfloat16> a, std::span<const bfloat16> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

}  // namespace

TEST_CASE("LOOKUP: hash ids in any step shape") {
    const auto tokens = random_tokens(300, 31);
    const auto expected = alone(tokens);
    for (const auto& [rows, score] : std::vector<std::pair<std::size_t, bool>>{
             {tokens.size(), false}, {128, false}, {32, false}, {7, false}, {1, false}, {16, true}}) {
        INFO("steps of " << rows << (score ? " (score)" : ""));
        Hasher hasher(synthetic_policy());
        CHECK(hash_in_steps(hasher, tokens, rows, score) == expected);
    }
}

TEST_CASE("LOOKUP: hash start_pos 0 starts over") {
    Hasher hasher(synthetic_policy());
    for (const unsigned seed : {32U, 33U}) {
        INFO("seed " << seed);
        const auto tokens = random_tokens(200, seed);
        CHECK(hash_in_steps(hasher, tokens, 64) == alone(tokens));
    }
}

TEST_CASE("LOOKUP: hash refuses a gap and an unknown token") {
    Hasher hasher(synthetic_policy());
    const std::vector<std::int32_t> tokens{0, 1, 2};
    CHECK(hasher.hash(Step{Mode::Prefill, tokens, 0, ttiom::dense::Logits::None}).size() == 3 * kLayers * kColumns);
    CHECK_THROWS_AS(
        hasher.hash(Step{Mode::Decode, std::span(tokens).first(1), 4, ttiom::dense::Logits::None}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        hasher.hash(Step{Mode::Decode, std::span(tokens).first(1), 2, ttiom::dense::Logits::None}),
        std::invalid_argument);
    const std::vector<std::int32_t> bad{kVocab};
    CHECK_THROWS_AS(hasher.hash(Step{Mode::Decode, bad, 3, ttiom::dense::Logits::None}), std::out_of_range);
    // Neither refusal changed the history: position 3 hashes as after the first step.
    const std::vector<std::int32_t> next{5};
    Hasher fresh(synthetic_policy());
    const std::vector<std::int32_t> all{0, 1, 2, 5};
    const auto whole = fresh.hash(Step{Mode::Prefill, all, 0, ttiom::dense::Logits::None});
    const auto last = hasher.hash(Step{Mode::Decode, next, 3, ttiom::dense::Logits::None});
    CHECK(std::vector(whole.end() - (std::ptrdiff_t{kLayers} * kColumns), whole.end()) == last);
}

TEST_CASE("LOOKUP: sessions in one step hash as each alone") {
    // Sessions 0 and 1 run distinct sequences; session 2 runs session 0's sequence, joining 5 steps later.
    const std::array<int, 3> joins{0, 0, 5};
    std::array<std::vector<std::int32_t>, 3> tokens{
        random_tokens(120, 34),
        random_tokens(120, 35),
        random_tokens(120, 34),
    };
    std::array<std::vector<std::uint32_t>, 3> expected;
    for (int s = 0; s < 3; ++s) {
        expected[s] = alone(tokens[s]);
        REQUIRE(tokens[s].size() > 64);
    }
    SessionHashers hashers(synthetic_policy());
    std::array<std::int64_t, 3> next{};
    const auto check_step = [&](const Rows& rows) {
        const auto ids = hashers.hash(rows.step());
        REQUIRE(ids.size() == rows.tokens.size() * kLayers * kColumns);
        for (std::size_t r = 0; r < rows.tokens.size(); ++r) {
            const int s = rows.sessions[r];
            const auto p = static_cast<std::size_t>(rows.positions[r]);
            INFO("row " << r << ": session " << s << " at " << p);
            CHECK(row_ids(ids, r) == row_ids(expected[s], p));
        }
    };
    // A prefill chunk of 64 rows of session 0.
    check_step(Rows{}.run(0, std::span(tokens[0]).first(64), 0));
    next[0] = 64;
    const std::array<std::array<int, 3>, 3> orders{{{2, 0, 1}, {0, 1, 2}, {1, 2, 0}}};
    bool out_of_order = false;
    for (int k = 0;; ++k) {
        Rows rows;
        std::vector<int> order;
        for (const int s : orders[k % 3]) {
            const auto left = static_cast<std::int64_t>(tokens[s].size()) - next[s];
            if (k < joins[s] || left == 0) {
                continue;
            }
            const auto n = std::min<std::int64_t>(1 + (k * 3 + s * 5) % 7, left);
            rows.run(
                s,
                std::span(tokens[s]).subspan(static_cast<std::size_t>(next[s]), static_cast<std::size_t>(n)),
                next[s]);
            next[s] += n;
            order.push_back(s);
        }
        if (rows.tokens.empty()) {
            break;
        }
        REQUIRE(rows.tokens.size() <= 32);
        out_of_order = out_of_order || !std::is_sorted(order.begin(), order.end());
        INFO("step " << k);
        check_step(rows);
    }
    CHECK(out_of_order);
}

TEST_CASE("LOOKUP: a session's gap or unknown token changes no session") {
    std::array<std::vector<std::int32_t>, 3> tokens;
    std::array<std::vector<std::uint32_t>, 3> expected;  // each session's 4 tokens alone
    for (int s = 0; s < 3; ++s) {
        tokens[s] = random_tokens(4, 41 + static_cast<unsigned>(s));
        expected[s] = alone(tokens[s]);
    }
    const auto first = [&] {
        Rows rows;
        for (const int s : {0, 1, 2}) {
            rows.run(s, std::span(tokens[s]).first(3), 0);
        }
        return rows;
    }();
    const std::vector<std::int32_t> unknown{kVocab};
    const auto t = [&](int s) { return std::span(tokens[s]).subspan(3, 1); };
    struct Refused {
        const char* name;
        Rows rows;
        bool out_of_range;  // else invalid_argument
        std::string named;
    };
    std::vector<Refused> refused{
        {"session 2's first row skips a position",
         Rows{}.run(0, t(0), 3).run(1, t(1), 3).run(2, t(2), 4),
         false,
         "session 2"},
        {"session 1's rows not contiguous",
         Rows{}.run(1, t(1), 3).run(0, t(0), 3).run(1, std::span(tokens[1]).first(1), 4),
         false,
         "session 1"},
        {"an unknown token", Rows{}.run(0, t(0), 3).run(1, unknown, 3).run(2, t(2), 3), true, ""},
        {"session 32", Rows{}.run(0, t(0), 3).run(32, t(1), 0), true, ""},
    };
    // Per-row spans of another size than tokens.
    Rows short_sessions = Rows{}.run(0, t(0), 3).run(1, t(1), 3);
    short_sessions.sessions.pop_back();
    refused.push_back({"a short sessions span", short_sessions, false, ""});
    for (const auto& [name, rows, out_of_range, named] : refused) {
        INFO(name);
        SessionHashers hashers(synthetic_policy());
        (void)hashers.hash(first.step());
        const auto step = rows.step();
        if (out_of_range) {
            CHECK_THROWS_AS(hashers.hash(step), std::out_of_range);
        } else {
            CHECK(throws_naming<std::invalid_argument>([&] { (void)hashers.hash(step); }, named));
        }
        // The next valid step hashes every session as if the refused one had never run.
        const auto ids = hashers.hash(Rows{}.run(2, t(2), 3).run(0, t(0), 3).run(1, t(1), 3).step());
        CHECK(row_ids(ids, 0) == row_ids(expected[2], 3));
        CHECK(row_ids(ids, 1) == row_ids(expected[0], 3));
        CHECK(row_ids(ids, 2) == row_ids(expected[1], 3));
    }
}

TEST_CASE("LOOKUP: reset(session) starts only that session over") {
    std::array<std::vector<std::int32_t>, 3> tokens;
    for (int s = 0; s < 3; ++s) {
        tokens[s] = random_tokens(5, 51 + static_cast<unsigned>(s));
    }
    const auto fresh = random_tokens(1, 61);
    SessionHashers hashers(synthetic_policy());
    Rows first;
    for (const int s : {0, 1, 2}) {
        first.run(s, std::span(tokens[s]).first(4), 0);
    }
    (void)hashers.hash(first.step());
    hashers.reset(1);
    CHECK_THROWS_AS(hashers.reset(kSessions), std::out_of_range);
    const auto t = [&](int s) { return std::span(tokens[s]).subspan(4, 1); };
    CHECK(throws_naming<std::invalid_argument>(
        [&] { (void)hashers.hash(Rows{}.run(0, t(0), 4).run(1, t(1), 4).run(2, t(2), 4).step()); }, "session 1"));
    const auto ids = hashers.hash(Rows{}.run(0, t(0), 4).run(1, fresh, 0).run(2, t(2), 4).step());
    CHECK(row_ids(ids, 0) == row_ids(alone(tokens[0]), 4));
    CHECK(row_ids(ids, 1) == alone(fresh));
    CHECK(row_ids(ids, 2) == row_ids(alone(tokens[2]), 4));
}

TEST_CASE("LOOKUP: seed(R, tail) continues as one pass") {
    const auto tokens = random_tokens(2000, 81);
    const std::span<const std::int32_t> all(tokens);
    const auto whole = alone(tokens);
    const auto other = random_tokens(40, 82);
    for (const std::int64_t R : {0, 1, 2, 3, 1000}) {
        INFO("R " << R);
        Hasher hasher(synthetic_policy());
        (void)hasher.hash(Step{Mode::Prefill, other, 0, ttiom::dense::Logits::None});  // another history first
        const auto from = static_cast<std::size_t>(std::max<std::int64_t>(0, R - kHistory));
        hasher.seed(R, all.subspan(from, static_cast<std::size_t>(R) - from));
        CHECK(hasher.next_position() == R);
        const auto rest =
            hasher.hash(Step{Mode::Prefill, all.subspan(static_cast<std::size_t>(R)), R, ttiom::dense::Logits::None});
        CHECK(rest == std::vector(whole.begin() + R * kLayers * kColumns, whole.end()));
    }
}

TEST_CASE("LOOKUP: seed refuses before any change") {
    const auto tokens = random_tokens(8, 83);
    const std::span<const std::int32_t> all(tokens);
    Hasher hasher(synthetic_policy());
    (void)hasher.hash(Step{Mode::Prefill, all.first(5), 0, ttiom::dense::Logits::None});
    const std::vector<std::int32_t> bad{tokens[0], kVocab};
    CHECK_THROWS_AS(hasher.seed(100, bad), std::out_of_range);
    CHECK_THROWS_AS(hasher.seed(100, all.first(1)), std::invalid_argument);  // min(2, R) ids
    CHECK_THROWS_AS(hasher.seed(1, all.first(0)), std::invalid_argument);
    CHECK_THROWS_AS(hasher.seed(-1, all.first(0)), std::invalid_argument);
    CHECK(hasher.next_position() == 5);
    const auto last = hasher.hash(Step{Mode::Prefill, all.subspan(5), 5, ttiom::dense::Logits::None});
    const auto whole = alone(tokens);
    CHECK(last == std::vector(whole.begin() + 5 * kLayers * kColumns, whole.end()));
}

TEST_CASE("LOOKUP: SessionHashers::seed seeds only that session") {
    std::array<std::vector<std::int32_t>, 2> tokens{random_tokens(12, 84), random_tokens(12, 85)};
    const auto t = [&](int s, std::size_t first, std::size_t n) { return std::span(tokens[s]).subspan(first, n); };
    SessionHashers hashers(synthetic_policy());
    (void)hashers.hash(Rows{}.run(0, t(0, 0, 6), 0).run(1, random_tokens(3, 86), 0).step());
    hashers.seed(1, 8, t(1, 6, kHistory));
    CHECK_THROWS_AS(hashers.seed(kSessions, 0, {}), std::out_of_range);
    const auto ids = hashers.hash(Rows{}.run(0, t(0, 6, 6), 6).run(1, t(1, 8, 4), 8).step());
    const auto whole0 = alone(tokens[0]);
    const auto whole1 = alone(tokens[1]);
    for (std::size_t r = 0; r < 6; ++r) {
        CHECK(row_ids(ids, r) == row_ids(whole0, 6 + r));
    }
    for (std::size_t r = 0; r < 4; ++r) {
        CHECK(row_ids(ids, 6 + r) == row_ids(whole1, 8 + r));
    }
}

// The Spec's "a step allocates nothing": every row of a step of several Sessions, through the span overload.
TEST_CASE("LOOKUP: a step of several sessions allocates nothing") {
    const auto tokens = random_tokens(2, 71);
    const auto chunk = random_tokens(60, 72);  // session 2's sequence
    SessionHashers hashers(synthetic_policy());
    std::vector<std::uint32_t> ids(std::size_t{32} * kLayers * kColumns);
    // Session 2's 30-row chunk, then a shared step of 1, 1 and 30 rows: every row's checks run, none throws.
    const Rows prefill = Rows{}.run(2, std::span(chunk).first(30), 0);
    const Rows shared = Rows{}
                            .run(0, std::span(tokens).first(1), 0)
                            .run(1, std::span(tokens).subspan(1), 0)
                            .run(2, std::span(chunk).subspan(30), 30);
    hashers.hash(prefill.step(), std::span(ids).first(std::size_t{30} * kLayers * kColumns));
    const Step step = shared.step();
    ttiom::test::host::start_counting_allocations();
    hashers.hash(step, ids);
    const std::size_t allocations = ttiom::test::host::stop_counting_allocations();
    CHECK(allocations == 0);
    CHECK(row_ids(ids, 2) == row_ids(alone(chunk), 30));
}

TEST_CASE("LOOKUP: reads rows on both paths") {
    RowReader reader(synthetic(), Config{});
    for (const int layer : kTestLayers) {
        const auto& rows = table_rows(layer);
        for (const std::size_t n : {std::size_t{1}, std::size_t{48}, std::size_t{98304}}) {
            const auto ids = random_ids(layer, n, 17 + static_cast<unsigned>(n));
            for (const Path path : {Path::Decode, Path::Batch}) {
                INFO("layer " << layer << ", " << n << " ids, " << (path == Path::Decode ? "decode" : "batch"));
                std::vector<std::byte> out(n * kRowBytes);
                CHECK(reader.read(layer, ids, path, out) == distinct(ids));
                for (std::size_t i = 0; i < n; ++i) {
                    if (std::memcmp(
                            out.data() + i * kRowBytes, rows.data() + std::size_t{ids[i]} * kRowBytes, kRowBytes) !=
                        0) {
                        FAIL("slot " << i << " (row " << ids[i] << ") differs");
                    }
                }
            }
        }
    }
}

TEST_CASE("LOOKUP: reads refuse an id outside the table") {
    RowReader reader(synthetic(), Config{});
    const int layer = kPleLayer;
    const std::vector<std::uint32_t> ids{0, static_cast<std::uint32_t>(kTableRows)};
    std::vector<std::byte> out(ids.size() * kRowBytes);
    for (const Path path : {Path::Decode, Path::Batch}) {
        INFO((path == Path::Decode ? "decode" : "batch"));
        CHECK_THROWS_AS(reader.read(layer, ids, path, out), std::out_of_range);
        CHECK(reader.read(layer, std::span(ids).first(1), path, std::span(out).first(kRowBytes)) == 1);
    }
}

TEST_CASE("LOOKUP: Path::Decode multi-row, duplicates, multi-slot, and zero allocations") {
    RowReader reader(synthetic(), Config{});
    reader.reserve(128);
    const int layer = kPleLayer;
    const auto& table = table_rows(layer);

    // Exercise <= 64 distinct (io_uring path) with duplicates and > 64 distinct (pool fallback).
    for (const std::size_t n : {std::size_t{16}, std::size_t{64}, std::size_t{80}}) {
        INFO("n=" << n);
        std::vector<std::uint32_t> ids = random_ids(layer, n, 200 + static_cast<unsigned>(n));
        if (n >= 4) {
            ids[1] = ids[0];
            ids[n - 1] = ids[2];
        }
        const std::size_t want_distinct = distinct(ids);
        std::vector<bfloat16> bf16_out(n * kRowValues);
        std::vector<std::byte> raw_out(n * kRowBytes);

        // Warm once, then verify zero heap allocations in issue + wait.
        CHECK(reader.issue(0, layer, ids, Path::Decode, bf16_out) == want_distinct);
        CHECK(reader.wait(0) == want_distinct);
        CHECK(same_bits(bf16_out, expected_rows(layer, ids)));

        ttiom::test::host::start_counting_allocations();
        const std::size_t d_bf16 = reader.issue(0, layer, ids, Path::Decode, bf16_out);
        const std::size_t w_bf16 = reader.wait(0);
        const std::size_t d_raw = reader.issue(0, layer, ids, Path::Decode, raw_out);
        const std::size_t w_raw = reader.wait(0);
        const std::size_t allocs = ttiom::test::host::stop_counting_allocations();
        CHECK(allocs == 0);
        CHECK(d_bf16 == want_distinct);
        CHECK(w_bf16 == want_distinct);
        CHECK(d_raw == want_distinct);
        CHECK(w_raw == want_distinct);
        CHECK(same_bits(bf16_out, expected_rows(layer, ids)));
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(
                std::memcmp(
                    raw_out.data() + i * kRowBytes, table.data() + std::size_t{ids[i]} * kRowBytes, kRowBytes) == 0);
        }
    }

    // Two Decode slots in flight simultaneously, waited out of order.
    const auto ids0 = random_ids(layer, 16, 301);
    const auto ids1 = random_ids(layer, 16, 302);
    std::vector<bfloat16> out0(ids0.size() * kRowValues);
    std::vector<bfloat16> out1(ids1.size() * kRowValues);
    CHECK(reader.issue(0, layer, ids0, Path::Decode, out0) == distinct(ids0));
    CHECK(reader.issue(1, layer, ids1, Path::Decode, out1) == distinct(ids1));
    CHECK(reader.wait(1) == distinct(ids1));
    CHECK(reader.wait(0) == distinct(ids0));
    CHECK(same_bits(out0, expected_rows(layer, ids0)));
    CHECK(same_bits(out1, expected_rows(layer, ids1)));
}

TEST_CASE("LOOKUP: Path::Decode truncated file reports short read and recovers") {
    TempDir tmp("trunc_decode");
    const auto copy = tmp.path / "model.gguf";
    std::filesystem::copy_file(synthetic_fixture().gguf_path, copy, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::permissions(copy, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    const auto original = std::filesystem::file_size(copy);
    const GgufSet file(copy);
    RowReader reader(file, Config{});
    const int layer = kPleLayer;
    const auto ids = random_ids(layer, 16, 401);
    const std::uint32_t top = *std::max_element(ids.begin(), ids.end());
    const auto found = file.find("per_layer_token_embd.weight");
    REQUIRE(found.has_value());
    // Cut halfway through the highest row so we exercise partial/short read handling on Path::Decode.
    const auto cut = found->info->offset + std::uint64_t{top} * kRowBytes + (kRowBytes / 2);
    std::filesystem::resize_file(copy, cut);

    std::vector<bfloat16> out(ids.size() * kRowValues);
    reader.issue(0, layer, ids, Path::Decode, out);
    CHECK(throws_naming<std::runtime_error>([&] { (void)reader.wait(0); }, "short read"));

    // Restoring the file lets the same reader slot succeed cleanly on the next Decode read.
    std::filesystem::copy_file(synthetic_fixture().gguf_path, copy, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(std::filesystem::file_size(copy) == original);
    CHECK(reader.issue(0, layer, ids, Path::Decode, out) == distinct(ids));
    CHECK(reader.wait(0) == distinct(ids));
    CHECK(same_bits(out, expected_rows(layer, ids)));
}

TEST_CASE("LOOKUP: rows by mode") {
    const auto& file = synthetic();
    Lookup lookup(file, synthetic_policy(), Config{});
    Hasher hasher(synthetic_policy());
    const auto tokens = random_tokens(1 + 2048 + 16 + 1 + 2049 + 1, 7);
    const std::span<const std::int32_t> all(tokens);
    // A step left unwaited is drained by the next begin (before its buffers grow past kChunkRows rows) or by
    // ~Lookup: ASan and TSan runs of this case check those lifetimes.
    struct Checked {
        Step step;
        bool waited;
    };
    const std::vector<Checked> steps{
        {{Mode::Decode, all.subspan(0, 1), 0, ttiom::dense::Logits::None}, true},
        {{Mode::Prefill, all.subspan(1, 2048), 1, ttiom::dense::Logits::None}, true},
        {{Mode::Score, all.subspan(2049, 16), 2049, ttiom::dense::Logits::None}, true},
        {{Mode::Decode, all.subspan(2065, 1), 2065, ttiom::dense::Logits::None}, false},
        {{Mode::Prefill, all.subspan(2066, 2049), 2066, ttiom::dense::Logits::None}, true},
        {{Mode::Decode, all.subspan(4115, 1), 4115, ttiom::dense::Logits::None}, false},
    };
    for (const auto& [step, waited] : steps) {
        INFO("step of " << step.tokens.size() << " rows at " << step.start_pos);
        const auto ids = hasher.hash(step);
        lookup.begin(step);
        if (!waited) {
            continue;
        }
        std::size_t unique = 0;
        for (int t = 0; t < kLayers; ++t) {
            const int layer = kTestLayers[t];
            const auto layer_row_ids = layer_ids(ids, t);
            const auto rows = lookup.wait(layer);
            CHECK(rows.size() == step.tokens.size() * kTokenValues);
            CHECK(same_bits(rows, expected_rows(layer, layer_row_ids)));
            unique += distinct(layer_row_ids);
        }
        CHECK(lookup.timings().rows == step.tokens.size() * kLayers * kColumns);
        CHECK(lookup.timings().unique_rows == unique);
    }
}

// A Prefill Sweep's begin hashes its n rows in one Lookup step (docs/architecture.md § 3.2 ENGRAM over a sweep): its
// rows are those of the same tokens as consecutive chunk steps, bitwise.
TEST_CASE("LOOKUP: one step of a sweep's rows equals its chunks as consecutive steps") {
    const auto& file = synthetic();
    constexpr std::size_t kChunk = 2'048, kRows = (2 * kChunk) + 300;
    const auto tokens = random_tokens(kRows, 29);
    const std::span<const std::int32_t> all(tokens);
    Lookup sweep(file, synthetic_policy(), Config{});
    sweep.reserve(kRows);
    sweep.begin(Step{Mode::Prefill, all, 0, ttiom::dense::Logits::None});
    std::array<std::vector<bfloat16>, kLayers> whole;
    for (int t = 0; t < kLayers; ++t) {
        const auto rows = sweep.wait(kTestLayers[t]);
        REQUIRE(rows.size() == kRows * kTokenValues);
        whole[t].assign(rows.begin(), rows.end());
    }
    Lookup chunks(file, synthetic_policy(), Config{});
    for (std::size_t first = 0; first < kRows; first += kChunk) {
        const std::size_t n = std::min(kChunk, kRows - first);
        INFO("chunk at " << first);
        chunks.begin(
            Step{Mode::Prefill, all.subspan(first, n), static_cast<std::int64_t>(first), ttiom::dense::Logits::None});
        for (int t = 0; t < kLayers; ++t) {
            const auto rows = chunks.wait(kTestLayers[t]);
            CHECK(same_bits(rows, std::span<const bfloat16>(whole[t]).subspan(first * kTokenValues, n * kTokenValues)));
        }
    }
}

TEST_CASE("LOOKUP: rows of mixed sessions equal each session alone") {
    const auto& file = synthetic();
    const int layer = kPleLayer;
    std::array<std::vector<std::int32_t>, 3> tokens;
    for (int s = 0; s < 3; ++s) {
        tokens[s] = random_tokens(40, 71 + static_cast<unsigned>(s));
    }
    // Steps of 1, 7 and 32 rows; each entry is a run (session, rows), at the session's next position.
    const std::vector<std::vector<std::pair<int, std::size_t>>> steps{
        {{1, 1}},
        {{0, 3}, {2, 2}, {1, 2}},
        {{2, 10}, {0, 12}, {1, 10}},
        {{0, 1}},
        {{1, 1}, {0, 4}, {2, 2}},
    };
    // Reference: a fresh Lookup per session, running that session's runs alone.
    std::array<std::vector<std::vector<bfloat16>>, 3> expected;
    for (int s = 0; s < 3; ++s) {
        Lookup lookup(file, synthetic_policy(), Config{});
        std::size_t next = 0;
        for (const auto& step : steps) {
            for (const auto& [session, rows] : step) {
                if (session != s) {
                    continue;
                }
                lookup.begin(Step{
                    rows == 1 ? Mode::Decode : Mode::Prefill,
                    std::span(tokens[s]).subspan(next, rows),
                    static_cast<std::int64_t>(next),
                    ttiom::dense::Logits::None});
                const auto l1 = lookup.wait(layer);
                for (std::size_t r = 0; r < rows; ++r) {
                    const auto a = l1.subspan(r * kTokenValues, kTokenValues);
                    expected[s].emplace_back(a.begin(), a.end());
                }
                next += rows;
            }
        }
    }
    Lookup lookup(file, synthetic_policy(), Config{});
    std::array<std::size_t, 3> next{};
    for (const auto& runs : steps) {
        Rows rows;
        for (const auto& [s, n] : runs) {
            rows.run(s, std::span(tokens[s]).subspan(next[s], n), static_cast<std::int64_t>(next[s]));
            next[s] += n;
        }
        INFO("step of " << rows.tokens.size() << " rows");
        lookup.begin(rows.step());
        const auto l1 = lookup.wait(layer);
        REQUIRE(l1.size() == rows.tokens.size() * kTokenValues);
        for (std::size_t r = 0; r < rows.tokens.size(); ++r) {
            INFO("row " << r << ": session " << rows.sessions[r] << " at " << rows.positions[r]);
            const auto& want = expected[rows.sessions[r]][static_cast<std::size_t>(rows.positions[r])];
            CHECK(same_bits(l1.subspan(r * kTokenValues, kTokenValues), want));
        }
    }
}

TEST_CASE("LOOKUP: reader path by step shape") {
    Lookup lookup(synthetic(), synthetic_policy(), Config{});
    const auto tokens = random_tokens(64, 81);
    const std::span<const std::int32_t> all(tokens);
    const auto path = [&](const Step& step) {
        lookup.begin(step);
        return ttiom::engram::testing::last_path(lookup);
    };
    CHECK(path(Step{Mode::Decode, all.first(1), 0, ttiom::dense::Logits::None}) == Path::Decode);
    CHECK(path(Step{Mode::Prefill, all.subspan(1, 7), 1, ttiom::dense::Logits::None}) == Path::Batch);
    CHECK(path(Step{Mode::Score, all.subspan(8, 16), 8, ttiom::dense::Logits::None}) == Path::Batch);
    CHECK(path(Step{Mode::Decode, all.subspan(24, 1), 24, ttiom::dense::Logits::None}) == Path::Decode);
    // A shared step of 32 rows whose row 0 is a decode row.
    Rows shared;
    shared.run(0, all.subspan(25, 1), 25);
    for (int s = 1; s < 4; ++s) {
        shared.run(s, all.subspan(26 + static_cast<std::size_t>(s - 1) * 10, s == 3 ? 11 : 10), 0);
    }
    REQUIRE(shared.tokens.size() == 32);
    REQUIRE(shared.step().mode == Mode::Decode);
    CHECK(path(shared.step()) == Path::Batch);
    CHECK(path(Rows{}.run(0, all.subspan(26, 1), 26).step()) == Path::Decode);
}

TEST_CASE("LOOKUP: EngramStage::reset reaches its own Lookup") {
    // No device: the stage's begin only hashes and issues the reads, which ~Lookup drains.
    EngramStage stage(synthetic(), synthetic_policy(), Config{});
    const auto tokens = random_tokens(8, 91);
    const std::span<const std::int32_t> all(tokens);
    stage.begin(Rows{}.run(1, all.first(4), 0).step());
    stage.begin(Rows{}.run(0, all.subspan(4, 2), 0).step());
    stage.reset(1);
    CHECK_THROWS_AS(stage.begin(Rows{}.run(1, all.subspan(4, 1), 4).step()), std::invalid_argument);
    stage.begin(Rows{}.run(1, all.subspan(4, 1), 0).step());
    // Session 0's history is untouched: its next position is still 2.
    CHECK_THROWS_AS(stage.begin(Rows{}.run(0, all.subspan(6, 1), 3).step()), std::invalid_argument);
    stage.begin(Rows{}.run(0, all.subspan(6, 1), 2).step());
    CHECK_THROWS_AS(stage.reset(kSessions), std::out_of_range);
}

TEST_CASE("LOOKUP: EngramStage::seed reaches its own Lookup") {
    EngramStage stage(synthetic(), synthetic_policy(), Config{});
    const auto tokens = random_tokens(8, 92);
    const std::span<const std::int32_t> all(tokens);
    stage.begin(Rows{}.run(1, all.first(4), 0).step());
    stage.seed(1, 20, all.first(kHistory));
    CHECK_THROWS_AS(stage.begin(Rows{}.run(1, all.subspan(4, 1), 4).step()), std::invalid_argument);
    CHECK_THROWS_AS(stage.begin(Rows{}.run(1, all.subspan(4, 1), 21).step()), std::invalid_argument);
    stage.begin(Rows{}.run(1, all.subspan(4, 1), 20).step());
    stage.seed(1, 20, all.first(kHistory));
    stage.begin(Rows{}.run(1, all.subspan(4, 1), 0).step());
    CHECK_THROWS_AS(stage.seed(kSessions, 0, {}), std::out_of_range);
}

TEST_CASE("LOOKUP: EngramStage::reset over a plain RowSource does nothing") {
    struct Recorder final : RowSource {
        int begins = 0, waits = 0;
        std::vector<bfloat16> rows;
        void begin(const Step&) override { ++begins; }
        std::span<const bfloat16> wait(int) override {
            ++waits;
            return rows;
        }
    } source;
    EngramStage stage(source, kTokenValues);
    const std::vector<std::int32_t> tokens{1};
    stage.begin(Step{Mode::Decode, tokens, 0, ttiom::dense::Logits::None});
    stage.reset(1);
    stage.seed(1, 1, tokens);  // no hashing state: nothing
    CHECK(source.begins == 1);
    CHECK(source.waits == 0);
}

TEST_CASE("LOOKUP: layer reads issued at begin") {
    const auto& file = synthetic();
    const int layer = kPleLayer;
    Lookup lookup(file, synthetic_policy(), Config{});
    Hasher hasher(synthetic_policy());
    const auto tokens = random_tokens(1 + 2048, 11);
    // A first step, so that a stamp left from it fails the lower bound below.
    const Step first{Mode::Decode, std::span(tokens).first(1), 0, ttiom::dense::Logits::None};
    (void)hasher.hash(first);
    lookup.begin(first);
    lookup.wait(layer);
    const Step step{Mode::Prefill, std::span(tokens).subspan(1), 1, ttiom::dense::Logits::None};
    const auto ids = hasher.hash(step);
    const auto t0 = std::chrono::steady_clock::now();
    lookup.begin(step);
    const auto t = std::chrono::steady_clock::now();
    // Reads were queued inside begin, before wait.
    const auto issued = ttiom::engram::testing::issued(lookup);
    CHECK(t0 <= issued[0]);
    CHECK(issued[0] <= t);
    CHECK(same_bits(lookup.wait(layer), expected_rows(layer, layer_ids(ids, 0))));
}

TEST_CASE("LOOKUP: truncated file") {
    TempDir tmp("trunc");
    const auto copy = tmp.path / "model.gguf";
    std::filesystem::copy_file(synthetic_fixture().gguf_path, copy, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::permissions(copy, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    const auto original = std::filesystem::file_size(copy);
    {
        const GgufSet file(copy);  // checks the size, so truncate after
        const int layer = kPleLayer;
        const HashPolicy policy = HashPolicy::open(file);
        Lookup lookup(file, policy, Config{});
        Hasher hasher(policy);
        const auto tokens = random_tokens(64, 13);
        const Step step{Mode::Prefill, tokens, 0, ttiom::dense::Logits::None};
        const auto ids = hasher.hash(step);
        // Cut layer 1's table at the start of its highest id in the step (unpadded rows).
        const auto l1 = layer_ids(ids, 0);
        const std::uint32_t top = *std::max_element(l1.begin(), l1.end());
        const auto found = file.find("per_layer_token_embd.weight");
        REQUIRE(found.has_value());
        const auto cut = found->info->offset + std::uint64_t{top} * kRowBytes;
        REQUIRE(original - cut <= 1 << 20);
        std::filesystem::resize_file(copy, cut);
        lookup.begin(step);
        try {
            lookup.wait(layer);
            FAIL("wait(" << layer << ") did not throw");
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            INFO(what);
            CHECK(what.find(copy.string()) != std::string::npos);
            const std::string layer_tag = "layer " + std::to_string(layer);
            CHECK(what.find(layer_tag) != std::string::npos);
            // The row named is one of the step's layer 1 ids at or above the cut.
            const std::string key = layer_tag + " row ";
            const auto at = what.find(key);
            REQUIRE(at != std::string::npos);
            const auto row = std::stoul(what.substr(at + key.size()));
            CHECK(row >= top);
            CHECK(std::find(l1.begin(), l1.end(), row) != l1.end());
        }
        std::filesystem::copy_file(
            synthetic_fixture().gguf_path, copy, std::filesystem::copy_options::overwrite_existing);
        REQUIRE(std::filesystem::file_size(copy) == original);
        lookup.begin(step);  // start_pos 0 again
        CHECK(same_bits(lookup.wait(layer), expected_rows(layer, l1)));
    }
}

TEST_CASE("LOOKUP: reader threads pinned") {
    cpu_set_t process;
    REQUIRE(sched_getaffinity(0, sizeof(process), &process) == 0);
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE && cpus.size() < 2; ++c) {
        if (CPU_ISSET(c, &process)) {
            cpus.push_back(c);
        }
    }
    cpu_set_t pinned;
    CPU_ZERO(&pinned);
    for (const int c : cpus) {
        CPU_SET(c, &pinned);
    }
    {
        const Lookup lookup(synthetic(), synthetic_policy(), Config{2, 3, cpus});
        const auto masks = ttiom::engram::testing::reader_masks(lookup);
        CHECK(masks.size() == 5);
        for (const auto& mask : masks) {
            CHECK(CPU_EQUAL(&mask, &pinned));
        }
    }
    const Lookup lookup(synthetic(), synthetic_policy(), Config{2, 3, {}});
    for (const auto& mask : ttiom::engram::testing::reader_masks(lookup)) {
        CHECK(CPU_EQUAL(&mask, &process));
    }
}

TEST_CASE("LOOKUP: dequantize_q8_0 exhaustive fp16 scales and int8 values") {
    // Test all 65,536 fp16 scale patterns with a spread of int8 codes, plus all 256 int8 codes on key scales
    // (subnormals, ±0, normal, max finite, ±inf, NaN).
    std::array<std::byte, 34> block{};
    std::array<bfloat16, 32> out{};
    const std::array<std::int8_t, 32> sample_q{-128, -127, -65, -64, -33, -32, -17, -16, -9,  -8, -5,
                                               -3,   -2,   -1,  0,   1,   2,   3,   5,   7,   8,  9,
                                               15,   16,   17,  31,  32,  33,  63,  64,  126, 127};
    for (std::size_t i = 0; i < 32; ++i) {
        block[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(sample_q[i]));
    }
    for (std::uint32_t h = 0; h < 65536; ++h) {
        block[0] = static_cast<std::byte>(h & 0xFFu);
        block[1] = static_cast<std::byte>((h >> 8) & 0xFFu);
        dequantize_q8_0(block, out);
        const float d = fp16_ref(static_cast<std::uint16_t>(h));
        for (std::size_t i = 0; i < 32; ++i) {
            const float expected = static_cast<float>(sample_q[i]) * d;
            if (std::isnan(expected)) {
                CHECK(std::isnan(static_cast<float>(out[i])));
            } else {
                REQUIRE(bits(out[i]) == fp32_to_bf16_bits_round_to_nearest_even(expected));
            }
        }
    }
    // All 256 int8 values across key fp16 scales (0, -0, smallest/largest subnormal, 1.0, -1.0, max finite, +inf, NaN).
    for (const std::uint16_t h : std::array<std::uint16_t, 9>{
             0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x3C00u, 0xBC00u, 0x7BFFu, 0x7C00u, 0x7E00u}) {
        block[0] = static_cast<std::byte>(h & 0xFFu);
        block[1] = static_cast<std::byte>((h >> 8) & 0xFFu);
        const float d = fp16_ref(h);
        for (int first = -128; first < 128; first += 32) {
            for (int i = 0; i < 32; ++i) {
                block[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(first + i)));
            }
            dequantize_q8_0(block, out);
            for (int i = 0; i < 32; ++i) {
                const float expected = static_cast<float>(first + i) * d;
                if (std::isnan(expected)) {
                    CHECK(std::isnan(static_cast<float>(out[i])));
                } else {
                    REQUIRE(bits(out[i]) == fp32_to_bf16_bits_round_to_nearest_even(expected));
                }
            }
        }
    }
}

TEST_CASE("POLICY: dequantize_q8_0 accepts any multiple of 32 values and refuses other sizes") {
    const int layer = kPleLayer;
    const auto& table = table_rows(layer);
    const std::size_t rows = std::min<std::size_t>(kTableRows, 64);
    for (std::size_t r = 0; r < rows; ++r) {
        INFO("row " << r);
        const std::span<const std::byte> row(table.data() + r * kRowBytes, kRowBytes);
        std::vector<bfloat16> whole(kRowValues);
        dequantize_q8_0(row, whole);
        std::vector<bfloat16> half(64);
        dequantize_q8_0(row.first(68), half);
        CHECK(same_bits(half, std::span<const bfloat16>(whole).first(64)));
    }
    std::vector<bfloat16> out(64);
    std::vector<bfloat16> short_out(60);
    CHECK_THROWS_AS(dequantize_q8_0(std::vector<std::byte>(67), out), std::invalid_argument);
    CHECK_THROWS_AS(dequantize_q8_0(std::vector<std::byte>(68), short_out), std::invalid_argument);
}

TEST_CASE("POLICY: check_engram_policy accepts Qwen4's policy and refuses nullptr") {
    CHECK_THROWS_AS(ttiom::models::qwen4::check_engram_policy(nullptr), std::invalid_argument);
    CHECK_NOTHROW(ttiom::models::qwen4::check_engram_policy(&synthetic_policy()));
}

TEST_CASE("POLICY: a policy's rows and Hasher::hash agree for every token of a step") {
    const auto tokens = random_tokens(128, 99);
    const HashPolicy& policy = synthetic_policy();
    Hasher hasher(policy);
    const auto ids = hasher.hash(Step{Mode::Prefill, tokens, 0, ttiom::dense::Logits::None});
    std::vector<std::uint32_t> got(kColumns);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::size_t from = i < static_cast<std::size_t>(kHistory) ? 0 : i - static_cast<std::size_t>(kHistory);
        for (int t = 0; t < kLayers; ++t) {
            policy.rows(t, std::span(tokens).subspan(from, i - from), tokens[i], got);
            const auto want = std::span(ids).subspan((i * kLayers + t) * kColumns, kColumns);
            if (!std::equal(got.begin(), got.end(), want.begin())) {
                FAIL("token " << i << ", layer index " << t);
            }
        }
    }
}
