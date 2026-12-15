// SPDX-License-Identifier: Apache-2.0

// 014-QW4-MTP/DRAFTER host tests: validate_catch_up, validate_draft, and fill_drafter_tail_copy_table
// (including arbitrary tail_slots T). No device required.

#include <doctest/doctest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "model/dense/drafter.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace q = ttiom::models::qwen4;
using ttiom::dense::CatchUp;

q::LastStepInfo make_step(const std::vector<int>& sessions, const std::vector<std::int64_t>& pos) {
    return q::LastStepInfo{
        .has_step = true,
        .is_chunk = false,
        .valid_rows = static_cast<int>(sessions.size()),
        .row_session = sessions,
        .row_pos = pos};
}

}  // namespace

TEST_CASE("drafter host: validate_catch_up accepts valid single and multi-session parts") {
    const q::LastStepInfo last = make_step({0, 0, 0, 1, 1}, {10, 11, 12, 20, 21});
    const std::vector<std::int32_t> t0{1, 2, 3};
    const std::vector<std::int32_t> t1{4, 5};
    const std::vector<CatchUp> parts{
        {.session = 0, .first_row = 0, .rows = 3, .next_tokens = t0, .draft = true},
        {.session = 1, .first_row = 3, .rows = 2, .next_tokens = t1, .draft = false}};
    CHECK_NOTHROW(q::validate_catch_up(parts, last, 4));
    // Empty parts is valid.
    CHECK_NOTHROW(q::validate_catch_up({}, last, 4));
    // Partial slice of one session is valid.
    const std::vector<std::int32_t> t_sub{2, 3};
    const CatchUp sub{.session = 0, .first_row = 1, .rows = 2, .next_tokens = t_sub, .draft = true};
    CHECK_NOTHROW(q::validate_catch_up(std::span(&sub, 1), last, 4));
}

TEST_CASE("drafter host: validate_catch_up logic_error without 32-row Step or after chunk Step") {
    const std::vector<std::int32_t> tok{1};
    const CatchUp part{.session = 0, .first_row = 0, .rows = 1, .next_tokens = tok, .draft = false};
    q::LastStepInfo none;
    CHECK_THROWS_AS(q::validate_catch_up(std::span(&part, 1), none, 4), std::logic_error);

    q::LastStepInfo chunk{.has_step = true, .is_chunk = true, .valid_rows = 64};
    CHECK_THROWS_AS(q::validate_catch_up(std::span(&part, 1), chunk, 4), std::logic_error);
}

TEST_CASE("drafter host: validate_catch_up invalid_argument cases") {
    const q::LastStepInfo last = make_step({0, 0, 1, 1}, {0, 1, 5, 6});
    const std::vector<std::int32_t> t1{1};
    const std::vector<std::int32_t> t2{1, 2};

    SUBCASE("row outside last Step's valid rows") {
        const CatchUp p{.session = 1, .first_row = 3, .rows = 2, .next_tokens = t2};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), last, 4), std::invalid_argument);
        const CatchUp neg{.session = 0, .first_row = -1, .rows = 1, .next_tokens = t1};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&neg, 1), last, 4), std::invalid_argument);
        const CatchUp hi{.session = 0, .first_row = std::numeric_limits<int>::max(), .rows = 1, .next_tokens = t1};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&hi, 1), last, 4), std::invalid_argument);
    }
    SUBCASE("row belongs to another session") {
        const CatchUp p{.session = 0, .first_row = 1, .rows = 2, .next_tokens = t2};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), last, 4), std::invalid_argument);
    }
    SUBCASE("session out of range") {
        const CatchUp p{.session = 4, .first_row = 0, .rows = 1, .next_tokens = t1};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), last, 4), std::invalid_argument);
        const CatchUp neg{.session = -1, .first_row = 0, .rows = 1, .next_tokens = t1};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&neg, 1), last, 4), std::invalid_argument);
    }
    SUBCASE("session listed twice") {
        const std::vector<CatchUp> parts{
            {.session = 0, .first_row = 0, .rows = 1, .next_tokens = t1},
            {.session = 0, .first_row = 1, .rows = 1, .next_tokens = t1}};
        CHECK_THROWS_AS(q::validate_catch_up(parts, last, 4), std::invalid_argument);
    }
    SUBCASE("next_tokens size mismatch") {
        const CatchUp p{.session = 0, .first_row = 0, .rows = 2, .next_tokens = t1};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), last, 4), std::invalid_argument);
    }
    SUBCASE("non-positive rows") {
        const CatchUp p{.session = 0, .first_row = 0, .rows = 0, .next_tokens = {}};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), last, 4), std::invalid_argument);
    }
    SUBCASE("total rows > 32") {
        std::vector<int> sess(33, 0);
        sess[32] = 1;
        std::vector<std::int64_t> pos(33, 0);
        const q::LastStepInfo big = make_step(sess, pos);
        const std::vector<std::int32_t> t32(32, 7);
        const std::vector<CatchUp> parts{
            {.session = 0, .first_row = 0, .rows = 32, .next_tokens = t32},
            {.session = 1, .first_row = 32, .rows = 1, .next_tokens = t1}};
        CHECK_THROWS_AS(q::validate_catch_up(parts, big, 4), std::invalid_argument);
    }
}

TEST_CASE("drafter host: validate_draft checks k, out size, duplicates, and pending_draft") {
    std::vector<q::DrafterSessionState> state(4);
    state[0].pending_draft = true;
    state[2].pending_draft = true;

    const std::vector<int> s02{0, 2};
    CHECK_NOTHROW(q::validate_draft(s02, 3, 6, state));
    CHECK_NOTHROW(q::validate_draft({}, 3, 0, state));

    // k out of [1, 31]
    CHECK_THROWS_AS(q::validate_draft(s02, 0, 0, state), std::invalid_argument);
    CHECK_THROWS_AS(q::validate_draft(s02, 32, 64, state), std::invalid_argument);
    // out size mismatch
    CHECK_THROWS_AS(q::validate_draft(s02, 3, 5, state), std::invalid_argument);
    // duplicate session
    const std::vector<int> dup{0, 0};
    CHECK_THROWS_AS(q::validate_draft(dup, 2, 4, state), std::invalid_argument);
    // out of range session
    const std::vector<int> oob{4};
    CHECK_THROWS_AS(q::validate_draft(oob, 1, 1, state), std::invalid_argument);
    // session without pending draft=true catch_up -> logic_error
    const std::vector<int> no_pending{0, 1};
    CHECK_THROWS_AS(q::validate_draft(no_pending, 2, 4, state), std::logic_error);
}

TEST_CASE("drafter host: fill_drafter_tail_copy_table covers full tail_slots T for arbitrary T") {
    for (const int T : {3, 4, 8, 16, 32}) {
        CAPTURE(T);
        const int sets = 4;
        const std::vector<int> active{1, 3};
        std::vector<std::uint32_t> map(static_cast<std::size_t>(sets * T), 0U);
        q::fill_drafter_tail_copy_table(active, sets, T, map);
        for (int u = 0; u < sets; ++u) {
            const bool on = (u == 1 || u == 3);
            for (int j = 0; j < T; ++j) {
                const std::size_t idx = static_cast<std::size_t>(u * T + j);
                CHECK(map[idx] == (on ? static_cast<std::uint32_t>(idx) : ttiom::ops::skip_row));
            }
        }
    }
    std::vector<std::uint32_t> buf32(32, 0U);
    CHECK_THROWS_AS(q::fill_drafter_tail_copy_table(std::vector<int>{4}, 4, 8, buf32), std::invalid_argument);
    CHECK_THROWS_AS(q::fill_drafter_tail_copy_table(std::vector<int>{0}, 4, 0, buf32), std::invalid_argument);
    CHECK_THROWS_AS(
        q::fill_drafter_tail_copy_table(std::vector<int>{0}, 4, 8, std::span(buf32).first(16)), std::invalid_argument);
}
