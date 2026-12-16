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

TEST_CASE("drafter host: validate_catch_up with from_pending") {
    const std::vector<std::int64_t> pos{10, 0, 5, 1};
    const std::vector<std::int32_t> t1{42};
    const std::vector<std::int32_t> t2{42, 43};

    SUBCASE("valid after chunk step or with no last step, ignores first_row") {
        const CatchUp p{
            .session = 0, .first_row = 999, .rows = 1, .next_tokens = t1, .draft = true, .from_pending = true};
        q::LastStepInfo none;
        CHECK_NOTHROW(q::validate_catch_up(std::span(&p, 1), none, 4, pos));
        q::LastStepInfo chunk{.has_step = true, .is_chunk = true, .valid_rows = 64};
        CHECK_NOTHROW(q::validate_catch_up(std::span(&p, 1), chunk, 4, pos));
    }
    SUBCASE("rows != 1 throws invalid_argument") {
        const CatchUp p{
            .session = 0, .first_row = 0, .rows = 2, .next_tokens = t2, .draft = false, .from_pending = true};
        q::LastStepInfo chunk{.has_step = true, .is_chunk = true, .valid_rows = 64};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), chunk, 4, pos), std::invalid_argument);
    }
    SUBCASE("position < 1 throws logic_error") {
        const CatchUp p{
            .session = 1, .first_row = 0, .rows = 1, .next_tokens = t1, .draft = false, .from_pending = true};
        q::LastStepInfo chunk{.has_step = true, .is_chunk = true, .valid_rows = 64};
        CHECK_THROWS_AS(q::validate_catch_up(std::span(&p, 1), chunk, 4, pos), std::logic_error);
    }
    SUBCASE("mixed from_pending and backbone parts on 32-row step") {
        const q::LastStepInfo last = make_step({0, 0}, {9, 10});
        const std::vector<CatchUp> parts{
            {.session = 0, .first_row = 0, .rows = 2, .next_tokens = t2, .draft = true, .from_pending = false},
            {.session = 2, .first_row = -5, .rows = 1, .next_tokens = t1, .draft = true, .from_pending = true}};
        CHECK_NOTHROW(q::validate_catch_up(parts, last, 4, pos));
    }
    SUBCASE("mixed with chunk step still rejects non-from_pending part") {
        q::LastStepInfo chunk{.has_step = true, .is_chunk = true, .valid_rows = 64};
        const std::vector<CatchUp> parts{
            {.session = 2, .first_row = 0, .rows = 1, .next_tokens = t1, .draft = false, .from_pending = true},
            {.session = 0, .first_row = 0, .rows = 1, .next_tokens = t1, .draft = false, .from_pending = false}};
        CHECK_THROWS_AS(q::validate_catch_up(parts, chunk, 4, pos), std::logic_error);
    }
}

TEST_CASE("drafter host: plan_decode_fill handles s=0, s>0, 1-row, mixed decode/score, and multi-session") {
    using ttiom::dense::Logits;
    using ttiom::dense::Mode;
    using ttiom::dense::Step;
    const auto skip = ttiom::ops::skip_row;

    SUBCASE("no prefill rows -> has_prefill false") {
        const std::vector<std::int32_t> toks{1, 2};
        const std::vector<std::int32_t> sess{0, 1};
        const std::vector<std::int64_t> pos{5, 6};
        const std::vector<Mode> modes{Mode::Decode, Mode::Score};
        const Step step{
            .mode = Mode::Decode,
            .tokens = toks,
            .start_pos = 5,
            .logits = Logits::Last,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        const q::DecodeFillPlan p = q::plan_decode_fill(step, 4);
        CHECK_FALSE(p.has_prefill);
        CHECK(p.qsa_rows.empty());
    }
    SUBCASE("v1 prefill from s=0, 4 rows: writes rows 0..2 at dev rows 1..3, saves dev row 3") {
        const std::vector<std::int32_t> toks{10, 11, 12, 13};
        const Step step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 0, .logits = Logits::Last};
        const q::DecodeFillPlan p = q::plan_decode_fill(step, 2);
        REQUIRE(p.has_prefill);
        REQUIRE(p.qsa_rows.size() == 3);
        for (int i = 0; i < 3; ++i) {
            CHECK(p.qsa_rows[static_cast<std::size_t>(i)].row == i + 1);
            CHECK(p.qsa_rows[static_cast<std::size_t>(i)].session == 0);
            CHECK(p.qsa_rows[static_cast<std::size_t>(i)].pos == i);
        }
        CHECK(p.from_session_pending[0] == skip);
        CHECK(p.from_session_pending[1] == skip);
        CHECK(p.fill_from_backbone[0] == 1U);
        CHECK(p.fill_from_backbone[1] == 2U);
        CHECK(p.fill_from_backbone[2] == 3U);
        CHECK(p.fill_from_backbone[3] == skip);
        CHECK(p.save_pending[3] == 0U);
        CHECK(p.save_pending[0] == skip);
    }
    SUBCASE("1-row prefill at s=0: has_prefill true, no qsa_rows, saves pending row 0") {
        const std::vector<std::int32_t> toks{10};
        const Step step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 0, .logits = Logits::Last};
        const q::DecodeFillPlan p = q::plan_decode_fill(step, 2);
        REQUIRE(p.has_prefill);
        CHECK(p.qsa_rows.empty());
        CHECK(p.from_session_pending[0] == skip);
        CHECK(p.save_pending[0] == 0U);
    }
    SUBCASE("1-row prefill at s=5: writes boundary row 4 at dev row 0, saves pending row 0") {
        const std::vector<std::int32_t> toks{10};
        const Step step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 5, .logits = Logits::Last};
        const q::DecodeFillPlan p = q::plan_decode_fill(step, 2);
        REQUIRE(p.has_prefill);
        REQUIRE(p.qsa_rows.size() == 1);
        CHECK(p.qsa_rows[0].row == 0);
        CHECK(p.qsa_rows[0].session == 0);
        CHECK(p.qsa_rows[0].pos == 4);
        CHECK(p.from_session_pending[0] == 0U);
        CHECK(p.fill_from_backbone[0] == skip);
        CHECK(p.save_pending[0] == 0U);
    }
    SUBCASE(
        "mixed step: session 1 decode at row 0, session 0 prefill [7, 10) at rows 1..3, session 2 prefill [0, 2) at "
        "4..5") {
        const std::vector<std::int32_t> toks{1, 2, 3, 4, 5, 6};
        const std::vector<std::int32_t> sess{1, 0, 0, 0, 2, 2};
        const std::vector<std::int64_t> pos{20, 7, 8, 9, 0, 1};
        const std::vector<Mode> modes{
            Mode::Decode, Mode::Prefill, Mode::Prefill, Mode::Prefill, Mode::Prefill, Mode::Prefill};
        const Step step{
            .mode = Mode::Decode,
            .tokens = toks,
            .start_pos = 20,
            .logits = Logits::All,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        const q::DecodeFillPlan p = q::plan_decode_fill(step, 3);
        REQUIRE(p.has_prefill);
        // Session 0: boundary at row 1 (pos 6), interior at rows 2 (pos 7), 3 (pos 8).
        // Session 2: s=0, interior at row 5 (pos 0).
        REQUIRE(p.qsa_rows.size() == 4);
        CHECK(p.qsa_rows[0].row == 1);
        CHECK(p.qsa_rows[0].session == 0);
        CHECK(p.qsa_rows[0].pos == 6);
        CHECK(p.qsa_rows[1].row == 2);
        CHECK(p.qsa_rows[1].pos == 7);
        CHECK(p.qsa_rows[2].row == 3);
        CHECK(p.qsa_rows[2].pos == 8);
        CHECK(p.qsa_rows[3].row == 5);
        CHECK(p.qsa_rows[3].session == 2);
        CHECK(p.qsa_rows[3].pos == 0);
        CHECK(p.from_session_pending[0] == 1U);
        CHECK(p.from_session_pending[1] == skip);
        CHECK(p.from_session_pending[2] == skip);
        CHECK(p.fill_from_backbone[0] == skip);
        CHECK(p.fill_from_backbone[1] == 2U);
        CHECK(p.fill_from_backbone[2] == 3U);
        CHECK(p.fill_from_backbone[3] == skip);
        CHECK(p.fill_from_backbone[4] == 5U);
        CHECK(p.save_pending[0] == skip);
        CHECK(p.save_pending[3] == 0U);
        CHECK(p.save_pending[5] == 2U);
    }
}

TEST_CASE("drafter host: plan_chunk_fill handles s=0, s>0, odd positions, and invalid inputs") {
    SUBCASE("s=0, 64 rows") {
        const q::ChunkFillPlan p = q::plan_chunk_fill(0, 0, 64, 64);
        CHECK_FALSE(p.has_boundary);
        CHECK(p.session == 0);
        CHECK(p.token_offset == 1);
        CHECK(p.fill_rows == 63);
        CHECK(p.save_pending_row == 63);
        REQUIRE(p.qsa_rows.size() == 63);
        CHECK(p.qsa_rows.front().row == 0);
        CHECK(p.qsa_rows.front().pos == 0);
        CHECK(p.qsa_rows.back().row == 62);
        CHECK(p.qsa_rows.back().pos == 62);
    }
    SUBCASE("s=777 (odd), 2048 rows") {
        const q::ChunkFillPlan p = q::plan_chunk_fill(1, 777, 2048, 2048);
        CHECK(p.has_boundary);
        CHECK(p.session == 1);
        CHECK(p.token_offset == 0);
        CHECK(p.fill_rows == 2048);
        CHECK(p.save_pending_row == 2047);
        REQUIRE(p.qsa_rows.size() == 2048);
        CHECK(p.qsa_rows.front().row == 0);
        CHECK(p.qsa_rows.front().session == 1);
        CHECK(p.qsa_rows.front().pos == 776);
        CHECK(p.qsa_rows.back().row == 2047);
        CHECK(p.qsa_rows.back().pos == 2823);
    }
    SUBCASE("s=0, 0 rows") {
        const q::ChunkFillPlan p = q::plan_chunk_fill(0, 0, 0, 64);
        CHECK_FALSE(p.has_boundary);
        CHECK(p.fill_rows == 0);
        CHECK(p.save_pending_row == -1);
        CHECK(p.qsa_rows.empty());
    }
    SUBCASE("invalid arguments") {
        CHECK_THROWS_AS(q::plan_chunk_fill(-1, 0, 64, 64), std::invalid_argument);
        CHECK_THROWS_AS(q::plan_chunk_fill(0, -1, 64, 64), std::invalid_argument);
        CHECK_THROWS_AS(q::plan_chunk_fill(0, 0, -1, 64), std::invalid_argument);
        CHECK_THROWS_AS(q::plan_chunk_fill(0, 0, 65, 64), std::invalid_argument);
    }
}
