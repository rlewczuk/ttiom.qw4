// SPDX-License-Identifier: Apache-2.0

// The real vocabulary (host_grammar_tokenizer): a Vocabulary from Qwen4's Tokenizer (qwen4_tokenizer_fixture's GGUF),
// Qwen4's <tool_call> openers, mask = brute force over all 248,320 ids in six states, and the host mask-cost figures.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "grammars.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/tokenizer.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Grammar;
using ttiom::grammar::Matcher;
using ttiom::grammar::Token;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

const std::string qwen4_tool_grammar =
    "root  ::= .* <\"</think>\"> .* calls?\n"
    "calls ::= ( <\"<tool_call>\"> \"\\n<function=\" [a-z_]+ \">\\n\" [^<]* \"</function>\\n\" <\"</tool_call>\"> )+\n";

struct Real {
    ttiom::Tokenizer tok;
    std::vector<Token> tokens;
    double build_ms = 0;
    Vocabulary vocab;
    std::int32_t think_end = -1;
    std::int32_t tool_open = -1;
    std::int32_t tool_close = -1;
};

Real load() {
    const ttiom::gguf::Reader gguf(TTIOM_QWEN4_TOKENIZER_GGUF);
    ttiom::Tokenizer tok(gguf);
    std::vector<Token> tokens;
    tokens.reserve(tok.vocab_size());
    std::int32_t think_end = -1, tool_open = -1, tool_close = -1;
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(tok.vocab_size()); ++id) {
        std::string bytes = tok.token_bytes(id);
        const bool added = tok.is_added(id);
        if (added) {
            if (bytes == "</think>") {
                think_end = id;
            } else if (bytes == "<tool_call>") {
                tool_open = id;
            } else if (bytes == "</tool_call>") {
                tool_close = id;
            }
        }
        tokens.push_back({std::move(bytes), added});
    }
    const auto start = Clock::now();
    Vocabulary vocab(tokens, {tok.eos()});
    const double build_ms = ms_since(start);
    return Real{std::move(tok), std::move(tokens), build_ms, std::move(vocab), think_end, tool_open, tool_close};
}

const Real& real() {
    static const Real r = load();
    return r;
}

bool accept_all(Matcher& m, const std::vector<std::int32_t>& ids) {
    for (const std::int32_t id : ids) {
        if (!m.accept(id)) {
            return false;
        }
    }
    return true;
}

// A named state of a test grammar, for the brute force and the figures.
struct State {
    std::string name;
    Matcher matcher;
};

std::vector<State> states() {
    const Real& r = real();
    const Grammar tool_g = compile(qwen4_tool_grammar, r.vocab);
    const Grammar json_g = compile(tg::json_grammar, r.vocab);
    std::vector<State> out;
    Matcher free(tool_g);
    REQUIRE(free.accept(r.think_end));
    REQUIRE(accept_all(free, r.tok.encode_plain("Hello, the weather")));
    out.push_back({"free text (fast path)", free});
    Matcher str(json_g);
    REQUIRE(accept_all(str, r.tok.encode_plain("{\"city\": \"Par")));
    out.push_back({"inside a JSON string", str});
    Matcher opener(tool_g);
    REQUIRE(opener.accept(r.think_end));
    REQUIRE(accept_all(opener, r.tok.encode_plain("\n\n")));
    REQUIRE(opener.accept(r.tool_open));
    out.push_back({"after <tool_call> (forced `\\n<function=`)", opener});
    Matcher after(opener);
    REQUIRE(accept_all(after, r.tok.encode_plain("\n<function=")));
    out.push_back({"after <tool_call>\\n<function=", after});
    out.push_back({"JSON start", Matcher(json_g)});
    out.push_back({"start of .+ (fast path)", Matcher(compile("root ::= .+", r.vocab))});
    return out;
}

}  // namespace

TEST_SUITE("tokenizer") {
    TEST_CASE("tokenizer: Qwen4's real Vocabulary has 248,320 ids, 276 special") {
        const Real& r = real();
        CHECK(r.vocab.size() == 248'320);
        CHECK(r.vocab.words() == 3'880);
        CHECK(std::ranges::equal(r.vocab.end_ids(), std::vector<std::int32_t>{248'046}));
        std::size_t special = 0;
        for (const Token& t : r.tokens) {
            special += t.special ? 1 : 0;
        }
        CHECK(special == 276);
        REQUIRE(r.think_end >= 0);
        REQUIRE(r.tool_open >= 0);
        REQUIRE(r.tool_close >= 0);
        CHECK(r.tokens[static_cast<std::size_t>(r.think_end)].bytes == "</think>");
        CHECK(r.tokens[static_cast<std::size_t>(r.tool_open)].bytes == "<tool_call>");
        CHECK(r.tokens[static_cast<std::size_t>(r.tool_close)].bytes == "</tool_call>");
    }

    TEST_CASE("tokenizer: Qwen4's <tool_call> openers are accepted id by id, each next id in the mask") {
        const Real& r = real();
        const Grammar g = compile(qwen4_tool_grammar, r.vocab);
        std::vector<std::int32_t> seq = {r.think_end};
        for (const std::int32_t id : r.tok.encode_plain("Done.\n\n")) {
            seq.push_back(id);
        }
        seq.push_back(r.tool_open);
        for (const std::int32_t id : r.tok.encode_plain("\n<function=get_weather>\n{}")) {
            seq.push_back(id);
        }
        Matcher m(g);
        for (std::size_t i = 0; i < seq.size(); ++i) {
            CAPTURE(i);
            CHECK(tg::has(tg::mask_of(m, r.vocab), seq[i]));
            REQUIRE(m.accept(seq[i]));
        }
        CHECK(!m.accepting());  // inside the tool_call block
        for (const std::int32_t id : r.tok.encode_plain("</function>\n")) {
            CHECK(tg::has(tg::mask_of(m, r.vocab), id));
            REQUIRE(m.accept(id));
        }
        CHECK(tg::has(tg::mask_of(m, r.vocab), r.tool_close));
        REQUIRE(m.accept(r.tool_close));
        CHECK(m.accepting());
    }

    TEST_CASE("tokenizer: mask equals brute force over all ids in six states") {
        const Real& r = real();
        for (const State& s : states()) {
            CAPTURE(s.name);
            const auto bits = tg::mask_of(s.matcher, r.vocab);
            CHECK(bits == tg::brute_mask(s.matcher, r.vocab));
            MESSAGE(s.name << ": " << tg::count(bits) << " ids allowed");
        }
    }

    TEST_CASE("tokenizer: host ms per mask, the Vocabulary's build and the largest grammar's compile") {
        const Real& r = real();
        MESSAGE("Vocabulary build: " << r.build_ms << " ms");
        const std::string& largest =
            tg::json_grammar.size() > qwen4_tool_grammar.size() ? tg::json_grammar : qwen4_tool_grammar;
        constexpr int reps = 20;
        auto start = Clock::now();
        for (int i = 0; i < reps; ++i) {
            compile(largest, r.vocab);
        }
        MESSAGE(
            "compile of the largest test grammar (" << largest.size() << " bytes): " << ms_since(start) / reps
                                                    << " ms");
        std::vector<std::uint64_t> bits(r.vocab.words());
        for (const State& s : states()) {
            s.matcher.mask(bits);  // warm
            start = Clock::now();
            for (int i = 0; i < reps; ++i) {
                s.matcher.mask(bits);
            }
            MESSAGE("mask, " << s.name << ": " << ms_since(start) / reps << " ms (mean of " << reps << ")");
        }
    }
}
