// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram HashPolicy on $TTIOM_MODEL against HF's golden s1 ($TTIOM_DATA_DIR/refdata-qwen4):
// engram_policy(gguf), SessionHashers' row ids against engram.ids over s1's calls and after a seed from state/64,
// and Lookup's rows against engram.rows. Reads the GGUF header and 1,536 PLE rows, s1's ids, engram.ids and
// engram.rows; writes nothing. Exits 77 ("skipped: ...") while refdata-qwen4 lists no s1 or $TTIOM_MODEL is absent.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "dense/metrics.hpp"
#include "model/model.hpp"
#include "model/bounds.hpp"
#include "model/ceiling_report.hpp"
#include "model/golden.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

using ttiom::dense::Logits;
using ttiom::dense::Step;
using ttiom::test::qwen4::CeilingReport;
using ttiom::test::qwen4::Golden;
using ttiom::test::qwen4::golden_listed;
using ttiom::test::qwen4::Phase;
using StepMode = ttiom::dense::Mode;

namespace {

constexpr int kColumns = 16;
constexpr std::int64_t kPrompt = 96;  // s1's prompt; then 8 decode ids

const std::filesystem::path& golden_root() {
    static const std::filesystem::path dir = [] {
        const auto p = ttiom::test::require_path("TTIOM_DATA_DIR") / "refdata-qwen4";
        if (!golden_listed(p, "s1")) {
            std::cerr << "skipped: " << p.string() << " lists no model/s1/manifest.json\n";
            std::exit(77);
        }
        return p;
    }();
    return dir;
}

const Golden& s1() {
    static const Golden g = Golden::open("s1", golden_root());
    return g;
}

const ttiom::GgufSet& model_gguf() {
    static const ttiom::GgufSet gguf = [] {
        const auto p = ttiom::test::require_path("TTIOM_MODEL");
        if (!std::filesystem::is_regular_file(p)) {
            std::cerr << "skipped: no regular file at " << p.string() << "\n";
            std::exit(77);
        }
        return ttiom::GgufSet(p);
    }();
    return gguf;
}

const ttiom::engram::HashPolicy& policy() {
    static const std::unique_ptr<ttiom::engram::HashPolicy> p = ttiom::models::qwen4::engram_policy(model_gguf());
    return *p;
}

// s1's calls as steps of Session 0 from `from`: [0, 64), [64, 96), then 8 one-row Decode steps.
std::vector<Step> steps(std::int64_t from) {
    const auto& tokens = s1().tokens();
    std::vector<Step> out;
    for (const auto& [a, b] : s1().calls()) {
        if (a >= from) {
            out.push_back(Step{StepMode::Prefill, std::span(tokens).subspan(a, b - a), a, Logits::None});
        }
    }
    for (std::int64_t p = std::max(from, kPrompt); p < s1().end(); ++p) {
        out.push_back(Step{StepMode::Decode, std::span(tokens).subspan(p, 1), p, Logits::None});
    }
    return out;
}

// The row ids of the steps, by position from the first step's.
std::vector<std::uint32_t> hash(ttiom::engram::SessionHashers& hashers, const std::vector<Step>& run) {
    std::vector<std::uint32_t> ids;
    for (const Step& s : run) {
        const auto step_ids = hashers.hash(s);
        ids.insert(ids.end(), step_ids.begin(), step_ids.end());
    }
    return ids;
}

// Every id of positions [first, end) equal to golden engram.ids; a mismatch names its position and head.
void check_ids(const std::vector<std::uint32_t>& ids, std::int64_t first) {
    const std::int64_t end = s1().end();
    REQUIRE(ids.size() == static_cast<std::size_t>((end - first) * kColumns));
    const auto golden = s1().index_rows(1, "engram.ids", first, end - first);
    REQUIRE(golden.row_size() == kColumns);
    int mismatches = 0;
    for (std::int64_t p = first; p < end; ++p) {
        const auto row = golden.row(p - first);
        for (int h = 0; h < kColumns; ++h) {
            const auto got = ids[static_cast<std::size_t>((p - first) * kColumns + h)];
            if (static_cast<std::int64_t>(got) != row[h] && mismatches++ < 10) {
                FAIL_CHECK("position " << p << " head " << h << ": " << got << ", golden " << row[h]);
            }
        }
    }
    CHECK(mismatches == 0);
}

// Positions named on their own: the start, 63 (248044's own context uncut), 64-65 (the cut across the call).
void check_named(const std::vector<std::uint32_t>& ids) {
    const auto golden = s1().index_rows(1, "engram.ids", 0, s1().end());
    for (const std::int64_t p : {0, 1, 63, 64, 65}) {
        CAPTURE(p);
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            CHECK(static_cast<std::int64_t>(ids[static_cast<std::size_t>(p * kColumns + h)]) == golden.row(p)[h]);
        }
    }
}

}  // namespace

TEST_CASE("engram_policy: Qwen's policy from $TTIOM_MODEL") {
    const auto& p = policy();
    CHECK(p.history() == 2);
    CHECK_NOTHROW(ttiom::models::qwen4::check_engram_policy(&p));
    CHECK(p.layers() == 1);
    CHECK(p.columns() == kColumns);
    CHECK(p.vocab() == 248'320);
    const auto ple = model_gguf().find("per_layer_token_embd.weight");
    REQUIRE(ple.has_value());
    CHECK(ple->info->type == ttiom::gguf::Type::Q8_0);
    CHECK(ttiom::engram::kRowFormat == "q8_0");
}

TEST_CASE("SessionHashers over s1's calls: every row id equals golden engram.ids") {
    REQUIRE(s1().tokens()[63] == 248'044);
    ttiom::engram::SessionHashers hashers(policy());
    const auto ids = hash(hashers, steps(0));
    check_named(ids);
    check_ids(ids, 0);
}

TEST_CASE("SessionHashers seeded from state/64's engram.history: positions 64-103 equal golden") {
    const auto history = s1().state_index(64, 1, "engram.history");
    REQUIRE(history.data.size() == 2);
    const auto& tokens = s1().tokens();
    CHECK(history.data[0] == tokens[62]);
    CHECK(history.data[1] == tokens[63]);
    ttiom::engram::SessionHashers hashers(policy());
    (void)hash(hashers, steps(0));
    hashers.reset(0);
    const std::vector<std::int32_t> tail{
        static_cast<std::int32_t>(history.data[0]), static_cast<std::int32_t>(history.data[1])};
    hashers.seed(0, 64, tail);
    check_ids(hash(hashers, steps(64)), 64);
}

TEST_CASE("Lookup: s1's rows [0, 96) within the bound of golden engram.rows") {
    ttiom::engram::Lookup lookup(model_gguf(), policy(), ttiom::engram::Config{});
    const int width = kColumns * ttiom::engram::kRowValues;
    std::vector<float> rows;
    for (const Step& s : steps(0)) {
        if (s.mode != StepMode::Prefill) {
            continue;
        }
        lookup.begin(s);
        const auto step_rows = lookup.wait(1);
        REQUIRE(step_rows.size() == s.tokens.size() * static_cast<std::size_t>(width));
        for (const bfloat16 v : step_rows) {
            rows.push_back(static_cast<float>(v));
        }
    }
    const auto golden = s1().rows(1, "engram.rows", 0, kPrompt);
    REQUIRE(golden.row_size() == width);
    const auto metrics = ttiom::test::dense::compare(rows, golden.data);
    const auto report = CeilingReport::open("s1", golden_root());
    const auto bound = ttiom::test::qwen4::point_bound(report, Phase::Prefill, 1, "engram.rows");
    REQUIRE(bound.has_value());
    std::cout << ttiom::test::qwen4::report_line(
                     "s1 L01 engram.rows [0, 96)",
                     metrics,
                     report.point(ttiom::test::qwen4::Mode::PerLayer, std::nullopt, 1, "engram.rows"),
                     bound)
              << "\n";
    CHECK(metrics.rel_l2 <= *bound);
}
