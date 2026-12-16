// SPDX-License-Identifier: Apache-2.0

// Host-side speculative decoding (014-QW4-MTP/ENGINE-SPEC) through Engine::run and FakeBackend:
// identity against --spec 0, hand-computed stats.spec, FakeRecord invariants, generate.spec overrides,
// fake.drafter=false (no_drafter), and spec_grammar_spans="plain".

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "support/engine_harness.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/fake_backend.hpp"

using nlohmann::json;
using ttiom::engine::FakeRecord;
using ttiom::engine::PartKind;
using ttiom::test::engine::EngineHarness;
using Lines = std::vector<json>;

namespace {

struct RequestOut {
    std::vector<std::int32_t> token_ids;
    std::vector<std::string> texts;
    std::int64_t completion_tokens = 0;
    std::string finish_reason;
    std::optional<std::string> stop_text;
    json spec_stats;
    bool operator==(const RequestOut& o) const {
        return token_ids == o.token_ids && texts == o.texts && completion_tokens == o.completion_tokens &&
               finish_reason == o.finish_reason && stop_text == o.stop_text;
    }
};

struct RunOut {
    std::map<std::string, RequestOut> by_id;
    Lines out;
    Lines err;
    FakeRecord record;
};

RunOut run_batch(const std::vector<std::string>& sets, const std::vector<json>& requests) {
    EngineHarness h(sets);
    std::string input;
    for (const json& r : requests) {
        input += r.dump() + "\n";
    }
    h.send(input);
    h.close();
    h.start();
    REQUIRE(h.join() == 0);
    RunOut res;
    res.out = h.out().lines();
    res.err = h.err().lines();
    res.record = h.fake().record();
    for (const json& l : res.out) {
        const std::string type = l.at("type");
        if (type == "token") {
            RequestOut& r = res.by_id[l.at("id")];
            r.token_ids.push_back(l.at("token").get<std::int32_t>());
            r.texts.push_back(l.at("text").get<std::string>());
        } else if (type == "final") {
            RequestOut& r = res.by_id[l.at("id")];
            r.completion_tokens = l.at("completion_tokens").get<std::int64_t>();
            r.finish_reason = l.at("finish_reason").get<std::string>();
            if (l.contains("stop_text")) {
                r.stop_text = l.at("stop_text").get<std::string>();
            }
            r.spec_stats = l.at("stats").at("spec");
        }
    }
    return res;
}

std::vector<json> four_requests(const json& base_fields) {
    std::vector<json> out;
    const std::vector<std::string> prompts{"Hello", "World!", "Speculative", "Decoding 123"};
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        json req{{"type", "generate"}, {"id", "r" + std::to_string(i)}, {"text", prompts[i]}};
        req.update(base_fields);
        out.push_back(std::move(req));
    }
    return out;
}

void check_identity(
    const std::vector<std::string>& extra_sets,
    const std::vector<json>& requests,
    const std::vector<std::string>& grammar_span_modes = {"draft"}) {
    for (const int sessions : {1, 4}) {
        std::vector<std::string> base_sets{"sessions=" + std::to_string(sessions), "context_length=128"};
        base_sets.insert(base_sets.end(), extra_sets.begin(), extra_sets.end());
        std::vector<std::string> plain_sets = base_sets;
        plain_sets.emplace_back("spec=0");
        const RunOut plain = run_batch(plain_sets, requests);
        CHECK(plain.record.verifies.empty());
        CHECK(plain.record.commits.empty());
        CHECK(plain.record.drafts.empty());

        for (const std::string& span_mode : grammar_span_modes) {
            for (const char* hits : {"[]", "[0]", "[3]", "[1,0,2,3]"}) {
                std::vector<std::string> spec_sets = base_sets;
                spec_sets.emplace_back("spec=3");
                spec_sets.push_back(std::string("fake.draft_hits=") + hits);
                spec_sets.push_back("spec_grammar_spans=" + span_mode);
                const RunOut spec = run_batch(spec_sets, requests);
                CAPTURE(sessions);
                CAPTURE(span_mode);
                CAPTURE(hits);
                REQUIRE(spec.by_id.size() == plain.by_id.size());
                for (const auto& [id, expected] : plain.by_id) {
                    CAPTURE(id);
                    CHECK(spec.by_id.at(id) == expected);
                }
            }
        }
    }
}

}  // namespace

TEST_SUITE("spec") {
    TEST_CASE("identity: greedy, sampled+penalties, grammar, stop, max_tokens, eos, ignore_eos, kv_logits, repro") {
        // (a) greedy
        check_identity({"fake.eos_after=-1"}, four_requests({{"temperature", 0}, {"max_tokens", 15}}));

        // (b) temperature 1.0, top_p 0.95, presence_penalty 1.5 with seeds 1, 2, 3
        for (const int seed : {1, 2, 3}) {
            CAPTURE(seed);
            check_identity(
                {"fake.eos_after=-1"},
                four_requests(
                    {{"temperature", 1.0},
                     {"top_p", 0.95},
                     {"presence_penalty", 1.5},
                     {"seed", seed},
                     {"max_tokens", 12}}));
        }

        // (c) grammar request (with both spec_grammar_spans "draft" and "plain")
        const std::string grammar = R"(root ::= [a-zA-Z0-9 ]+ "\n")";
        check_identity(
            {"fake.eos_after=10"},
            four_requests({{"temperature", 0}, {"max_tokens", 12}, {"grammar", grammar}}),
            {"draft", "plain"});

        // (d) stop strings: pick a valid UTF-8 piece from the plain output so stop triggers inside a window
        {
            const RunOut probe = run_batch(
                {"fake.eos_after=-1"},
                {json{{"type", "generate"}, {"id", "p"}, {"text", "Hello"}, {"temperature", 0}, {"max_tokens", 12}}});
            std::string stop_str;
            for (std::size_t i = 2; i < probe.by_id.at("p").texts.size(); ++i) {
                if (!probe.by_id.at("p").texts[i].empty()) {
                    stop_str = probe.by_id.at("p").texts[i];
                    break;
                }
            }
            REQUIRE(!stop_str.empty());
            check_identity(
                {"fake.eos_after=-1"},
                four_requests({{"temperature", 0}, {"max_tokens", 15}, {"stop", json::array({stop_str})}}));
        }

        // (e) max_tokens 1, 2, 5
        for (const int mt : {1, 2, 5}) {
            CAPTURE(mt);
            check_identity({"fake.eos_after=-1"}, four_requests({{"temperature", 0}, {"max_tokens", mt}}));
        }

        // (f) fake.eos_after 7
        check_identity({"fake.eos_after=7"}, four_requests({{"temperature", 0}, {"max_tokens", 20}}));

        // (g) ignore_eos
        check_identity(
            {"fake.eos_after=3"}, four_requests({{"temperature", 0}, {"max_tokens", 12}, {"ignore_eos", true}}));

        // (h) fake.kv_logits true
        check_identity(
            {"fake.kv_logits=true", "fake.eos_after=-1"}, four_requests({{"temperature", 0}, {"max_tokens", 14}}));

        // (i) Reproducible Mode
        check_identity(
            {"reproducible=true", "fake.eos_after=-1"},
            four_requests({{"temperature", 0.8}, {"seed", 42}, {"max_tokens", 14}}));
    }

    TEST_CASE("stats.spec: exact hand-computed values, EOS on Draft 1 cut, score and count zeros") {
        // Greedy, --spec 3, fake.draft_hits [1, 0, 2, 3], no EOS, max_tokens 41:
        // First token is plain (n=1). Each 4-window cycle emits 2+1+3+4=10 tokens.
        // 4 full cycles -> W=16, D=48, A=24, drafted_at=[16,16,16], accepted_at=[12,8,4], emitted=40, mean=2.5.
        {
            const RunOut r = run_batch(
                {"spec=3", "fake.draft_hits=[1,0,2,3]", "fake.eos_after=-1", "context_length=128"},
                {json{{"type", "generate"}, {"id", "g41"}, {"text", "Hello"}, {"temperature", 0}, {"max_tokens", 41}}});
            const json& s = r.by_id.at("g41").spec_stats;
            CHECK(r.by_id.at("g41").completion_tokens == 41);
            CHECK(s.at("draft_length") == 3);
            CHECK(s.at("windows") == 16);
            CHECK(s.at("drafted") == 48);
            CHECK(s.at("accepted") == 24);
            CHECK(s.at("drafted_at") == json::array({16, 16, 16}));
            CHECK(s.at("accepted_at") == json::array({12, 8, 4}));
            CHECK(s.at("mean_accepted_length").get<double>() == doctest::Approx(2.5));
        }

        // max_tokens 40 caps window 15 to k'=2 (rem=3 -> k'=min(3,2)=2, accepts 2, emits 3).
        {
            const RunOut r = run_batch(
                {"spec=3", "fake.draft_hits=[1,0,2,3]", "fake.eos_after=-1", "context_length=128"},
                {json{{"type", "generate"}, {"id", "g40"}, {"text", "Hello"}, {"temperature", 0}, {"max_tokens", 40}}});
            const json& s = r.by_id.at("g40").spec_stats;
            CHECK(r.by_id.at("g40").completion_tokens == 40);
            CHECK(s.at("draft_length") == 3);
            CHECK(s.at("windows") == 16);
            CHECK(s.at("drafted") == 47);
            CHECK(s.at("accepted") == 23);
            CHECK(s.at("drafted_at") == json::array({16, 16, 15}));
            CHECK(s.at("accepted_at") == json::array({12, 8, 3}));
            CHECK(s.at("mean_accepted_length").get<double>() == doctest::Approx(39.0 / 16.0));
        }

        // End token is window 0's accepted Draft 1 (fake.eos_after=1): 1 accepted, no token emitted after it.
        {
            const RunOut r = run_batch(
                {"spec=3", "fake.draft_hits=[]", "fake.eos_after=1", "context_length=128"},
                {json{
                    {"type", "generate"}, {"id", "eos1"}, {"text", "Hello"}, {"temperature", 0}, {"max_tokens", 10}}});
            const RequestOut& g = r.by_id.at("eos1");
            CHECK(g.finish_reason == "stop");
            CHECK(g.completion_tokens == 2);  // first plain token + accepted Draft 1 (EOS)
            CHECK(g.token_ids.size() == 2);
            CHECK(g.token_ids[1] == 1);  // <|im_end|>
            CHECK(g.spec_stats.at("windows") == 1);
            CHECK(g.spec_stats.at("drafted") == 3);
            CHECK(g.spec_stats.at("accepted") == 1);
            CHECK(g.spec_stats.at("drafted_at") == json::array({1, 1, 1}));
            CHECK(g.spec_stats.at("accepted_at") == json::array({1, 0, 0}));
            CHECK(g.spec_stats.at("mean_accepted_length").get<double>() == doctest::Approx(1.0));
        }

        // score and count finals carry stats.spec with zeros and [].
        {
            const RunOut r = run_batch(
                {"spec=3", "context_length=128"},
                {json{{"type", "count"}, {"id", "c1"}, {"text", "Hello"}},
                 json{{"type", "score"}, {"id", "s1"}, {"tokens", {10, 11, 12, 13}}}});
            const json zero{
                {"draft_length", 0},
                {"windows", 0},
                {"drafted", 0},
                {"accepted", 0},
                {"drafted_at", json::array()},
                {"accepted_at", json::array()},
                {"mean_accepted_length", 0.0}};
            CHECK(r.by_id.at("c1").spec_stats == zero);
            CHECK(r.by_id.at("s1").spec_stats == zero);
        }
    }

    TEST_CASE("FakeRecord invariants: k' cap, <=32 rows mixed at sessions 8, commit before final, generate.spec") {
        // Mix verify (spec=3, spec=1, spec=7->3), plain decode (spec=0), score, and short-prompt at sessions=8.
        std::vector<json> reqs{
            json{{"type", "generate"}, {"id", "g_def"}, {"text", "Hello"}, {"temperature", 0}, {"max_tokens", 10}},
            json{
                {"type", "generate"},
                {"id", "g_s0"},
                {"text", "Plain"},
                {"temperature", 0},
                {"max_tokens", 10},
                {"spec", 0}},
            json{
                {"type", "generate"},
                {"id", "g_s1"},
                {"text", "One"},
                {"temperature", 0},
                {"max_tokens", 10},
                {"spec", 1}},
            json{
                {"type", "generate"},
                {"id", "g_s7"},
                {"text", "Clamp"},
                {"temperature", 0},
                {"max_tokens", 10},
                {"spec", 7}},
            json{{"type", "score"}, {"id", "sc1"}, {"tokens", {10, 11, 12, 13, 14, 15}}},
            json{{"type", "generate"}, {"id", "g_ctx"}, {"text", "ContextCap"}, {"temperature", 0}, {"max_tokens", 50}},
        };
        const RunOut r = run_batch({"sessions=8", "spec=3", "context_length=16", "fake.eos_after=-1"}, reqs);

        // Sum of rows per step <= 32.
        std::map<std::uint64_t, std::size_t> rows_per_step;
        for (const auto& w : r.record.windows) {
            rows_per_step[w.step] += w.length;
            CHECK(w.start + static_cast<std::int64_t>(w.length) <= 16);
        }
        for (const auto& [step, rows] : rows_per_step) {
            CAPTURE(step);
            CHECK(rows <= 32);
        }

        // Each verify part has exactly one matching verify and one matching commit with 1 <= rows <= accepted + 1.
        std::size_t verify_windows = 0;
        for (const auto& w : r.record.windows) {
            if (w.kind == PartKind::verify) {
                ++verify_windows;
            }
        }
        REQUIRE(r.record.verifies.size() == verify_windows);
        REQUIRE(r.record.commits.size() == verify_windows);
        for (std::size_t i = 0; i < verify_windows; ++i) {
            const auto& v = r.record.verifies[i];
            const auto& c = r.record.commits[i];
            CHECK(v.session == c.session);
            CHECK(v.step == c.step);
            CHECK(c.rows >= 1);
            CHECK(c.rows <= v.accepted + 1);
        }

        // Per-request generate.spec behavior.
        CHECK(r.by_id.at("g_s0").spec_stats.at("draft_length") == 0);
        CHECK(r.by_id.at("g_s0").spec_stats.at("windows") == 0);
        CHECK(r.by_id.at("g_s1").spec_stats.at("draft_length") == 1);
        CHECK(r.by_id.at("g_s1").spec_stats.at("windows") > 0);
        CHECK(r.by_id.at("g_s7").spec_stats.at("draft_length") == 3);  // clamped to run's k=3
        CHECK(r.by_id.at("g_s7").spec_stats.at("windows") > 0);
        // Context-capped request: prompt "ContextCap" is 10 tokens, context_length 16 -> 6 tokens generated.
        CHECK(r.by_id.at("g_ctx").completion_tokens == 6);
        CHECK(r.by_id.at("g_ctx").finish_reason == "length");

        // Verify g_s1 alone only ever emits 2-row verify parts.
        const RunOut solo1 = run_batch(
            {"spec=3", "fake.eos_after=-1", "context_length=64"},
            {json{
                {"type", "generate"},
                {"id", "s1"},
                {"text", "Hi"},
                {"temperature", 0},
                {"max_tokens", 8},
                {"spec", 1}}});
        for (const auto& w : solo1.record.windows) {
            if (w.kind == PartKind::verify) {
                CHECK(w.length == 2);
            }
        }
    }

    TEST_CASE("fake.drafter=false with spec=3: one no_drafter warning, ready.spec 0, no verify part") {
        const RunOut r = run_batch(
            {"spec=3", "fake.drafter=false", "fake.eos_after=-1"},
            {json{{"type", "generate"}, {"id", "g1"}, {"text", "Hello"}, {"temperature", 0}, {"max_tokens", 8}}});
        int warnings = 0;
        std::int64_t ready_spec = -1;
        for (const json& e : r.err) {
            if (e.at("type") == "warning" && e.at("code") == "no_drafter") {
                ++warnings;
            }
            if (e.at("type") == "ready") {
                ready_spec = e.at("spec").get<std::int64_t>();
            }
        }
        CHECK(warnings == 1);
        CHECK(ready_spec == 0);
        CHECK(r.record.verifies.empty());
        CHECK(r.record.commits.empty());
        CHECK(r.record.drafts.empty());
    }

    TEST_CASE("spec_grammar_spans=plain: skips verify on constrained spans, uses verify on free-text spans") {
        // First 4 tokens are forced to "abcd" (constrained: clears non-special ids), then ".*" (free text: allows all
        // non-special bytes).
        const std::string grammar = R"(root ::= "abcd" .*)";
        const RunOut r = run_batch(
            {"spec=3", "spec_grammar_spans=plain", "fake.eos_after=-1", "context_length=64"},
            {json{
                {"type", "generate"},
                {"id", "gp"},
                {"text", "Hi"},
                {"temperature", 0},
                {"max_tokens", 14},
                {"grammar", grammar}}});
        CHECK(r.by_id.at("gp").completion_tokens == 14);
        // The first token 'a' is from the prompt's sample; 'b', 'c', 'd' are constrained -> 3 plain decode parts;
        // once "abcd" is matched, ".*" allows all non-special ids -> verify parts follow.
        std::size_t plain_decodes = 0, verify_parts = 0;
        bool saw_verify = false;
        for (const auto& w : r.record.windows) {
            if (w.kind == PartKind::decode) {
                ++plain_decodes;
                CHECK_FALSE(saw_verify);  // constrained prefix comes before free text
            } else if (w.kind == PartKind::verify) {
                ++verify_parts;
                saw_verify = true;
            }
        }
        CHECK(plain_decodes == 3);
        CHECK(verify_parts > 0);
    }
}
