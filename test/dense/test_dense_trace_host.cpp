// SPDX-License-Identifier: Apache-2.0

// TRACE on the host: the segment names and order, the replay rule at the shape boundary (R from check_step),
// and TraceStats' sum and print. Expected values come from TRACE's Spec, never from the code under test.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "dense/step_checks.hpp"
#include "dense/trace.hpp"

using ttiom::dense::check_step;
using ttiom::dense::Config;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::replays;
using ttiom::dense::segment_order;
using ttiom::dense::SegmentId;
using ttiom::dense::Step;
using ttiom::dense::TraceStats;

namespace {

constexpr int kLayers = 40;
constexpr int kVocab = 129'280;
const Config kConfig{.context_length = 4'096, .chunk_tokens = 2'048};

// The shape R check_step gives a step of `rows` rows in `mode` from position 0.
int shape_of(Mode mode, int rows) {
    const std::vector<std::int32_t> tokens(rows, 1);
    return check_step(Step{.mode = mode, .tokens = tokens, .start_pos = 0, .logits = Logits::Last}, 0, kConfig, kVocab);
}

}  // namespace

TEST_CASE("segment_order lists A_0, B_0, …, A_39, B_39, H with those names") {
    std::vector<std::string> expected;
    for (int L = 0; L < 40; ++L) {
        expected.push_back("A_" + std::to_string(L));
        expected.push_back("B_" + std::to_string(L));
    }
    expected.emplace_back("H");
    std::vector<std::string> names;
    for (const SegmentId id : segment_order(kLayers)) {
        names.push_back(ttiom::dense::name(id));
    }
    CHECK(names == expected);
    CHECK(segment_order(kLayers).back().kind == SegmentId::Kind::H);
    CHECK(segment_order(kLayers)[2 * 7 + 1].layer == 7);
}

TEST_CASE("segment_order(3) lists A_0, B_0, A_1, B_1, A_2, B_2, H; H's layer is the layer count") {
    const std::vector<SegmentId> order = segment_order(3);
    std::vector<std::string> names;
    for (const SegmentId id : order) {
        names.push_back(ttiom::dense::name(id));
    }
    CHECK(names == std::vector<std::string>{"A_0", "B_0", "A_1", "B_1", "A_2", "B_2", "H"});
    REQUIRE(order.size() == 7);
    CHECK(order.back().kind == SegmentId::Kind::H);
    CHECK(order.back().layer == 3);
    CHECK(order[4].kind == SegmentId::Kind::A);
    CHECK(order[4].layer == 2);
}

TEST_CASE("segment B's variants: B_L is variant 0, the others are named B_Lv<n>; segment_order has variant 0 only") {
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::B, .layer = 3}) == "B_3");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::B, .layer = 3, .variant = 1}) == "B_3v1");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::B, .layer = 39, .variant = 2}) == "B_39v2");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::H, .layer = 40}) == "H");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::H, .layer = 40, .variant = 1}) == "Hv1");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::AB, .layer = 7, .variant = 1}) == "AB_7");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::AB, .layer = 7, .variant = 2}) == "AB_7v2");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::AB, .layer = 7, .variant = 3}) == "AB_7v3");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::U, .layer = 40}) == "U");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::U, .layer = 40, .variant = 1}) == "Uv1");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::U, .layer = 40, .variant = 2}) == "Uv2");
    CHECK(ttiom::dense::name({.kind = SegmentId::Kind::U, .layer = 40, .variant = 9}) == "Uv9");
    CHECK(ttiom::dense::unified_variant(1, 0) == 0);
    CHECK(ttiom::dense::unified_variant(1, 1) == 1);
    CHECK(ttiom::dense::unified_variant(3, 0) == 4);
    CHECK(ttiom::dense::unified_variant(3, 1) == 5);
    CHECK(ttiom::dense::unified_variant(5, 1) == 9);
    CHECK(ttiom::dense::unified_fast_variant(0) == 1);
    CHECK(ttiom::dense::unified_head_variant(0) == 0);
    CHECK(ttiom::dense::unified_fast_variant(5) == 3);
    CHECK(ttiom::dense::unified_head_variant(5) == 1);
    CHECK(ttiom::dense::unified_fast_variant(9) == 5);
    CHECK(ttiom::dense::unified_head_variant(9) == 1);
    for (const SegmentId id : segment_order(kLayers)) {
        CHECK(id.variant == 0);
    }
    TraceStats stats{.bytes = {}, .total_bytes = 0, .region_bytes = 1 << 20};
    stats.add({.kind = SegmentId::Kind::B, .layer = 0}, 100);
    stats.add({.kind = SegmentId::Kind::B, .layer = 0, .variant = 1}, 30);
    CHECK(stats.total_bytes == 130);
    std::ostringstream out;
    stats.print(out);
    CHECK(out.str().find("B_0v1") != std::string::npos);
}

TEST_CASE("replays: exactly at R = 32 with replay on and no eager mode set") {
    CHECK(replays(shape_of(Mode::Decode, 1), true, false));
    for (int rows = 1; rows <= 16; ++rows) {
        CAPTURE(rows);
        CHECK(replays(shape_of(Mode::Score, rows), true, false));
    }
    for (int rows = 1; rows <= 32; ++rows) {
        CAPTURE(rows);
        CHECK(replays(shape_of(Mode::Prefill, rows), true, false));
    }
    CHECK_FALSE(replays(shape_of(Mode::Prefill, 33), true, false));
    CHECK_FALSE(replays(shape_of(Mode::Prefill, kConfig.chunk_tokens), true, false));
    CHECK_FALSE(replays(shape_of(Mode::Decode, 1), false, false));
    CHECK_FALSE(replays(shape_of(Mode::Decode, 1), true, true));
}

TEST_CASE("TraceStats: total_bytes is the sum; print has one line per segment, the total and the region") {
    TraceStats stats{.bytes = {}, .total_bytes = 0, .region_bytes = std::size_t{128} << 20};
    std::size_t sum = 0;
    for (const SegmentId id : segment_order(kLayers)) {
        const std::size_t bytes = 4'096 * (static_cast<std::size_t>(id.layer) + 1) + (id.kind == SegmentId::Kind::B);
        stats.add(id, bytes);
        sum += bytes;
    }
    CHECK(stats.bytes.size() == 81);
    CHECK(stats.total_bytes == sum);
    CHECK(ttiom::dense::name(stats.bytes[3].first) == "B_1");

    std::ostringstream out;
    stats.print(out);
    std::vector<std::string> lines;
    std::istringstream in(out.str());
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    REQUIRE(lines.size() == 81 + 2);
    CHECK(lines[0].find("A_0") != std::string::npos);
    CHECK(lines[0].find(" 4096 B") != std::string::npos);
    CHECK(lines[80].find(" H ") != std::string::npos);
    CHECK(lines[81].find("total") != std::string::npos);
    CHECK(lines[81].find(" " + std::to_string(sum) + " B") != std::string::npos);
    CHECK(lines[82].find("region") != std::string::npos);
    CHECK(lines[82].find(" " + std::to_string(std::size_t{128} << 20) + " B") != std::string::npos);

    std::ostringstream summary;
    stats.print_summary(summary);
    CHECK(summary.str().starts_with("dense traces: 81 segments, total " + std::to_string(sum) + " B"));
    CHECK(summary.str().find("largest H " + std::to_string(4'096 * 41) + " B") != std::string::npos);
}

TEST_CASE("capture_order: preserves A_0, B_0, ..., H, Hv1 when b_variants returns {0} and gates sparse/Drafter") {
    using ttiom::dense::capture_order;
    const auto names = [](const std::vector<SegmentId>& ids) {
        std::vector<std::string> out;
        out.reserve(ids.size());
        for (const SegmentId id : ids) {
            out.push_back(ttiom::dense::name(id));
        }
        return out;
    };

    // Default b_variants (and explicit {0}): identical to segment_order + Hv1.
    CHECK(
        names(capture_order(2, {}, {}, false, 2)) == std::vector<std::string>{"A_0", "B_0", "A_1", "B_1", "H", "Hv1"});
    CHECK(
        names(capture_order(
            2, [](int) { return std::vector<int>{0}; }, {}, false, 1)) ==
        std::vector<std::string>{"A_0", "B_0", "A_1", "B_1", "H"});

    // Gated sessions=1, spec=0 (v1 only, skipping v0) + Drafter (D_Bv1 only) + drafter_fill.
    CHECK(
        names(capture_order(
            2, [](int) { return std::vector<int>{1}; }, {1}, true, 2)) ==
        std::vector<std::string>{"A_0", "A_1", "H", "B_0v1", "B_1v1", "Hv1", "D_A", "D_Bv1", "D_H", "D_F"});

    // Mixed per-layer variants (partial residency: layer 0 has {0, 1}, layer 1 has {1, 2, 3}, layer 2 has {0}).
    CHECK(
        names(capture_order(
            3,
            [](int L) {
                if (L == 0) {
                    return std::vector<int>{0, 1};
                }
                if (L == 1) {
                    return std::vector<int>{1, 2, 3};
                }
                return std::vector<int>{0};
            },
            {0, 1},
            false,
            2)) == std::vector<std::string>{
                       "A_0",
                       "B_0",
                       "A_1",
                       "A_2",
                       "B_2",
                       "H",
                       "B_0v1",
                       "B_1v1",
                       "B_1v2",
                       "B_1v3",
                       "Hv1",
                       "D_A",
                       "D_B",
                       "D_Bv1",
                       "D_H"});

    // Fused captures: AB_L(variant) for the gated layers, then U v0/v1 (v1 only with two H variants).
    CHECK(
        names(capture_order(
            3,
            [](int) { return std::vector<int>{1}; },
            {},
            false,
            2,
            [](int L) { return L != 1 ? std::vector<int>{1} : std::vector<int>{}; },
            true)) == std::vector<std::string>{
                          "A_0", "A_1", "A_2", "H", "B_0v1", "B_1v1", "B_2v1", "Hv1", "AB_0", "AB_2", "U", "Uv1"});
    CHECK(
        names(capture_order(
            2,
            [](int) { return std::vector<int>{1}; },
            {},
            false,
            1,
            [](int L) { return L == 0 ? std::vector<int>{1} : std::vector<int>{}; },
            true)) == std::vector<std::string>{"A_0", "A_1", "H", "B_0v1", "B_1v1", "AB_0", "U"});

    // Multi-variant AB_L: AB_L for v=1, AB_Lv<v> for v>1.
    CHECK(
        names(capture_order(
            3,
            [](int) { return std::vector<int>{1, 3}; },
            {},
            false,
            1,
            [](int L) { return L != 1 ? std::vector<int>{1, 3} : std::vector<int>{}; },
            false)) == std::vector<std::string>{
                           "A_0",
                           "A_1",
                           "A_2",
                           "H",
                           "B_0v1",
                           "B_0v3",
                           "B_1v1",
                           "B_1v3",
                           "B_2v1",
                           "B_2v3",
                           "AB_0",
                           "AB_0v3",
                           "AB_2",
                           "AB_2v3"});

    // Multi-variant unified U: fast_v in {1, 3, 4} with h_variants=2 -> U, Uv1, Uv4, Uv5, Uv6, Uv7.
    CHECK(
        names(capture_order(
            2,
            [](int) { return std::vector<int>{1, 3, 4}; },
            {},
            false,
            2,
            [](int) { return std::vector<int>{1, 3, 4}; },
            std::vector<int>{1, 3, 4})) ==
        std::vector<std::string>{"A_0",   "A_1", "H",    "B_0v1",  "B_0v3",  "B_0v4", "B_1v1",  "B_1v3",
                                 "B_1v4", "Hv1", "AB_0", "AB_0v3", "AB_0v4", "AB_1",  "AB_1v3", "AB_1v4",
                                 "U",     "Uv1", "Uv4",  "Uv5",    "Uv6",    "Uv7"});
    CHECK(
        names(capture_order(
            1,
            [](int) { return std::vector<int>{1, 5}; },
            {},
            false,
            1,
            [](int) { return std::vector<int>{1, 5}; },
            std::vector<int>{1, 5})) ==
        std::vector<std::string>{"A_0", "H", "B_0v1", "B_0v5", "AB_0", "AB_0v5", "U", "Uv8"});

    // Zero layers (H only).
    CHECK(names(capture_order(0)) == std::vector<std::string>{"H"});

    // Invalid inputs throw std::invalid_argument.
    CHECK_THROWS_AS((void)capture_order(-1), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, {}, {}, false, 0), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, {}, {}, false, 3), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, [](int) { return std::vector<int>{-1}; }), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, {}, {-1}), std::invalid_argument);
    CHECK_THROWS_AS(
        (void)capture_order(1, {}, {}, false, 1, [](int) { return std::vector<int>{0}; }), std::invalid_argument);
    CHECK_THROWS_AS(
        (void)capture_order(1, {}, {}, false, 1, [](int) { return std::vector<int>{-1}; }), std::invalid_argument);
    CHECK_THROWS_AS(
        (void)capture_order(1, {}, {}, false, 1, [](int) { return std::vector<int>{1, 1}; }), std::invalid_argument);
    CHECK_THROWS_AS(
        (void)capture_order(1, {}, {}, false, 1, [](int) { return std::vector<int>{3, 3}; }), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, {}, {}, false, 1, {}, std::vector<int>{0}), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, {}, {}, false, 1, {}, std::vector<int>{6}), std::invalid_argument);
    CHECK_THROWS_AS((void)capture_order(1, {}, {}, false, 1, {}, std::vector<int>{2, 2}), std::invalid_argument);
}
