// SPDX-License-Identifier: Apache-2.0

// ttiom::Tokenizer: construction, encode and decode, on a tiny vocabulary
// (suite host) and on Qwen4's tokenizer against tiktoken's ids and text (suite qwen4).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "cases.hpp"
#include "tiny_gguf.hpp"
#include "tokenizer/unicode.h"
#include "ttiom/tokenizer.hpp"

namespace {

using ttiom::TokenId;
using ttiom::test::tokenizer::escape;
using ttiom::test::tokenizer::tiny_vocab;
namespace tiny = ttiom::test::tokenizer::tiny;

const std::vector<std::string> invalid_utf8 = {
    "\x80",              // a lone continuation byte
    "abc\xc3",           // truncated
    "\xc0\xaf",          // overlong
    "\xe0\x80\xaf",      // overlong
    "\xed\xa0\x80",      // a surrogate
    "\xf4\x90\x80\x80",  // past U+10FFFF
    "\xf8\x88\x80\x80\x80",
    "ok \xff ok",
};

bool valid_utf8(std::string_view s) {
    try {
        for (std::size_t offset = 0; offset < s.size();) {
            ttiom::tokenizer_detail::unicode_cpt_from_utf8(s, offset);
        }
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Decodes `ids` one at a time with a Decoder. Checks that each piece is valid
// UTF-8 and that what is held back is at most one incomplete character (so at
// most 3 bytes): flushing a copy then gives "" or a single U+FFFD.
std::string stream(const ttiom::Tokenizer& t, const std::vector<TokenId>& ids, bool& ok) {
    ttiom::Tokenizer::Decoder d(t);
    std::string out;
    ok = true;
    for (const TokenId id : ids) {
        const std::string piece = d.push(id);
        auto copy = d;
        const std::string rest = copy.flush();
        ok = ok && valid_utf8(piece) && (rest.empty() || rest == "\xEF\xBF\xBD");
        out += piece;
    }
    const std::string rest = d.flush();
    ok = ok && valid_utf8(rest);
    return out + rest;
}

std::vector<TokenId> bytes(std::string_view s) {
    std::vector<TokenId> ids;
    for (const char c : s) {
        ids.push_back(tiny::byte(static_cast<unsigned char>(c)));
    }
    return ids;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("tokenizer: qwen4 needs no merges and ranks pairs by token id, as tiktoken") {
        namespace q = ttiom::test::tokenizer::tiny_qwen4;
        auto g = ttiom::test::tokenizer::tiny_qwen4_vocab();
        const auto t = g.tokenizer();
        CHECK(t.vocab_size() == q::size);
        CHECK(t.bos() == q::bos);
        CHECK(t.eos() == q::eos);
        // A merges key, even a wrong one, is not read.
        g.values["tokenizer.ggml.merges"] = std::vector<std::string>{"not a merge"};
        CHECK_NOTHROW(g.tokenizer());
        // Expected ids from tiktoken 0.14.0 with the same ranks and Qwen4's pat_str.
        // "aaaa": aa+aa ties, the leftmost merges, then aa+a = "aaa" (rank 256) beats a+a (257): [aaa][a]. A merges
        // list "a a", "aa a" would give [aa][aa].
        CHECK(t.encode_plain("aaaa") == std::vector<TokenId>{q::aaa, 'a'});
        // "aaaaa": of the two splits [aaa][aa] and [aa][aaa], the leftmost tie gives the first.
        CHECK(t.encode_plain("aaaaa") == std::vector<TokenId>{q::aaa, q::aa});
        // A pre-token that is a base token stays whole, though no merge reaches it.
        CHECK(t.encode_plain("xyz") == std::vector<TokenId>{q::xyz});
        CHECK(t.encode_plain("xy") == std::vector<TokenId>{'x', 'y'});
        CHECK(t.encode_plain(" the") == std::vector<TokenId>{q::space_the});
        // A special's text never comes out of BPE: "<|" + "|>" is <||>'s text but not a base token.
        CHECK(t.encode_plain("a<||>b") == std::vector<TokenId>{'a', q::lt_bar, q::bar_gt, 'b'});
        CHECK(t.encode("a<||>b") == std::vector<TokenId>{'a', q::bars, 'b'});
        CHECK(t.encode("x<|im_end|>") == std::vector<TokenId>{'x', q::eos});
        CHECK(t.encode_plain("12345") == std::vector<TokenId>{'1', '2', '3', '4', '5'});
        CHECK(t.decode(t.encode("a<||>b x<|im_end|>")) == "a<||>b x<|im_end|>");
    }

    TEST_CASE("tokenizer: join_start follows the pre-tokenizer") {
        CHECK(ttiom::test::tokenizer::tiny_qwen4_vocab().tokenizer().join_start("12345") == 4);
        CHECK(tiny_vocab().tokenizer().join_start("12345") == 4);
    }

    TEST_CASE("tokenizer: only gpt2 with the qwen4 pre-tokenizer is accepted") {
        auto g = tiny_vocab();
        CHECK_NOTHROW(g.tokenizer());
        for (const char* bad_pre : {"gpt2", "llama3"}) {
            CAPTURE(bad_pre);
            g = tiny_vocab();
            g.values["tokenizer.ggml.pre"] = std::string(bad_pre);
            CHECK_THROWS_WITH_AS(
                g.tokenizer(), doctest::Contains("only gpt2 with qwen4 is supported"), std::runtime_error);
        }
        g = tiny_vocab();
        g.values["tokenizer.ggml.model"] = std::string("llama");
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
    }

    TEST_CASE("tokenizer: inconsistent tables are refused") {
        auto types = std::get<std::vector<std::int32_t>>(tiny_vocab().values["tokenizer.ggml.token_type"]);
        auto g = tiny_vocab();
        types.pop_back();
        g.values["tokenizer.ggml.token_type"] = types;
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        g = tiny_vocab();
        g.values["tokenizer.ggml.bos_token_id"] = std::uint32_t{tiny::size};
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        g = tiny_vocab();
        g.values["tokenizer.ggml.eos_token_id"] = std::uint32_t{tiny::size};
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        g = tiny_vocab();
        types = std::get<std::vector<std::int32_t>>(g.values["tokenizer.ggml.token_type"]);
        types[0] = 99;
        g.values["tokenizer.ggml.token_type"] = types;
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
    }

    TEST_CASE("tokenizer: bos_token_id is optional and defaults to -1") {
        auto g = tiny_vocab();
        g.values.erase("tokenizer.ggml.bos_token_id");
        const auto t = g.tokenizer();
        CHECK(t.bos() == -1);
        CHECK(t.eos() == tiny::eos);
    }

    TEST_CASE("tokenizer: unused tokens (type 5) are accepted, not base, not added, and decodable") {
        using Type = ttiom::Tokenizer::TokenType;
        auto g = tiny_vocab();
        auto tokens = std::get<std::vector<std::string>>(g.values["tokenizer.ggml.tokens"]);
        auto types = std::get<std::vector<std::int32_t>>(g.values["tokenizer.ggml.token_type"]);
        const TokenId pad_id = static_cast<TokenId>(tokens.size());
        tokens.emplace_back("[PAD248077]");
        types.push_back(5);
        const TokenId xy_id = static_cast<TokenId>(tokens.size());
        tokens.emplace_back("xy");
        types.push_back(5);
        g.values["tokenizer.ggml.tokens"] = tokens;
        g.values["tokenizer.ggml.token_type"] = types;

        const auto t = g.tokenizer();
        CHECK(t.token_type(pad_id) == Type::unused);
        CHECK_FALSE(t.is_added(pad_id));
        CHECK(t.token_bytes(pad_id) == "[PAD248077]");
        CHECK(t.decode(std::vector<TokenId>{pad_id}) == "[PAD248077]");
        const auto pad_encoded = t.encode("[PAD248077]");
        CHECK(std::find(pad_encoded.begin(), pad_encoded.end(), pad_id) == pad_encoded.end());
        CHECK(t.encode_plain("[PAD248077]") == pad_encoded);
        CHECK(t.decode(pad_encoded) == "[PAD248077]");

        // An unused token whose text is a single pre-token must not be emitted by BPE either.
        CHECK(t.token_type(xy_id) == Type::unused);
        CHECK_FALSE(t.is_added(xy_id));
        CHECK(t.encode("xy") == std::vector<TokenId>{tiny::byte('x'), tiny::byte('y')});
        CHECK(t.encode_plain("xy") == std::vector<TokenId>{tiny::byte('x'), tiny::byte('y')});
    }

    TEST_CASE("tokenizer: a tiny vocabulary encodes by hand") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(t.vocab_size() == tiny::size);
        CHECK(t.bos() == tiny::bos);
        CHECK(t.eos() == tiny::eos);
        CHECK(t.is_added(tiny::think));
        CHECK(t.is_added(tiny::bos));
        CHECK_FALSE(t.is_added(tiny::abc));
        CHECK(t.find("Ġthe") == tiny::space_the);
        CHECK_FALSE(t.find("the").has_value());
        CHECK(t.token_text(tiny::byte(' ')) == "Ġ");
        CHECK_THROWS_AS(t.token_text(tiny::size), std::out_of_range);

        // Pieces "abc", " ab", "<think>", " the", "x</s>": "abc" merges a+b then ab+c;
        // " ab" keeps Ġ apart (no "Ġ ab" merge); " the" is Ġt + he, then Ġt + he.
        CHECK(
            t.encode("abc ab<think> the x</s>") == std::vector<TokenId>{
                                                       tiny::abc,
                                                       tiny::byte(' '),
                                                       tiny::ab,
                                                       tiny::think,
                                                       tiny::space_the,
                                                       tiny::byte(' '),
                                                       tiny::byte('x'),
                                                       tiny::eos});
        CHECK(t.encode("<s><s>") == std::vector<TokenId>{tiny::bos, tiny::bos});
        CHECK(t.encode("<s") == std::vector<TokenId>{tiny::byte('<'), tiny::byte('s')});
        CHECK(t.encode("").empty());
        CHECK(t.encode("\xc3\xa9") == std::vector<TokenId>{0xc3, 0xa9});
    }

    TEST_CASE("tokenizer: invalid UTF-8 makes encode and encode_plain throw") {
        const auto t = tiny_vocab().tokenizer();
        for (const auto& bad : invalid_utf8) {
            CAPTURE(escape(bad));
            CHECK_THROWS_AS(t.encode(bad), std::invalid_argument);
            CHECK_THROWS_AS(t.encode_plain(bad), std::invalid_argument);
        }
    }

    TEST_CASE("tokenizer: token types of a tiny vocabulary") {
        using Type = ttiom::Tokenizer::TokenType;
        const auto t = tiny_vocab().tokenizer();
        for (TokenId id = 0; id <= tiny::space_the; ++id) {
            CAPTURE(id);
            CHECK(t.token_type(id) == Type::normal);
            CHECK_FALSE(t.is_added(id));
        }
        CHECK(t.token_type(tiny::bos) == Type::control);
        CHECK(t.token_type(tiny::eos) == Type::control);
        CHECK(t.token_type(tiny::think) == Type::user_defined);
        for (const TokenId id : {tiny::bos, tiny::eos, tiny::think}) {
            CHECK(t.is_added(id));
        }
        CHECK_THROWS_AS(t.token_type(tiny::size), std::out_of_range);
        CHECK_THROWS_AS(t.token_type(-1), std::out_of_range);
    }

    TEST_CASE("tokenizer: encode_plain matches no added token") {
        const auto t = tiny_vocab().tokenizer();
        // "abc" merges to abc, " the" to Ġthe; "<think>" and "</s>" stay their bytes
        // (no merge touches them).
        CHECK(
            t.encode_plain("abc<think> the</s>") == std::vector<TokenId>{
                                                        tiny::abc,
                                                        tiny::byte('<'),
                                                        tiny::byte('t'),
                                                        tiny::byte('h'),
                                                        tiny::byte('i'),
                                                        tiny::byte('n'),
                                                        tiny::byte('k'),
                                                        tiny::byte('>'),
                                                        tiny::space_the,
                                                        tiny::byte('<'),
                                                        tiny::byte('/'),
                                                        tiny::byte('s'),
                                                        tiny::byte('>')});
        CHECK(t.encode_plain("<s>") == bytes("<s>"));
        for (const char* text : {"abc ab the x", "", "\xc3\xa9 he", "<s"}) {
            CAPTURE(text);
            CHECK(t.encode_plain(text) == t.encode(text));
        }
    }

    TEST_CASE("decode: byte tokens decode lossily as Python's bytes.decode('utf-8', 'replace')") {
        const auto t = tiny_vocab().tokenizer();
        const std::string fffd = "\xEF\xBF\xBD";
        // Expected values from Python 3.12, which replaces maximal ill-formed subparts as Rust does.
        const std::vector<std::pair<std::string, std::string>> cases = {
            {"a\xe2\x82\xac"
             "b",
             "a\xe2\x82\xac"
             "b"},
            {"\xe2\x82"
             "a",
             fffd + "a"},
            {"\xf0\x9f\x98", fffd},
            {"\xed\xa0\x80", fffd + fffd + fffd},
            {"\xed\x9f\xbf", "\xed\x9f\xbf"},
            {"\xc0\xaf", fffd + fffd},
            {"\xc2", fffd},
            {"\xf4\x90\x80\x80", fffd + fffd + fffd + fffd},
            {"\xf4\x8f\xbf\xbf", "\xf4\x8f\xbf\xbf"},
            {"\x80\x80", fffd + fffd},
            {"\xe0\x80\x80", fffd + fffd + fffd},
            {"\xe0\xa0\x80", "\xe0\xa0\x80"},
            {"\xf0\x80\x80\x80", fffd + fffd + fffd + fffd},
            {"\xf0\x9f\x98\x80", "\xf0\x9f\x98\x80"},
            {"\xf1\x80"
             "x",
             fffd + "x"},
            {"\xff\xfe", fffd + fffd},
            {"\xf5\x80", fffd + fffd},
            {"\xe2\x82\xe2\x82\xac", fffd + "\xe2\x82\xac"},
        };
        for (const auto& [in, expected] : cases) {
            CAPTURE(escape(in));
            CHECK(t.decode(bytes(in)) == expected);
            bool ok = false;
            CHECK(stream(t, bytes(in), ok) == expected);
            CHECK(ok);
        }
    }

    TEST_CASE("decode: added tokens are their text, normal tokens their bytes") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(t.token_bytes(tiny::byte(' ')) == " ");
        CHECK(t.token_bytes(tiny::space_the) == " the");
        CHECK(t.token_bytes(tiny::think) == "<think>");
        const std::vector<TokenId> ids = {tiny::bos, tiny::abc, tiny::space_the, tiny::think, tiny::eos};
        CHECK(t.decode(ids) == "<s>abc the<think></s>");
        CHECK(t.decode(t.encode("x <think>abc the")) == "x <think>abc the");
        CHECK(t.decode(std::vector<TokenId>{}).empty());
    }

    TEST_CASE("decode: the Decoder holds back an incomplete character only") {
        const auto t = tiny_vocab().tokenizer();
        ttiom::Tokenizer::Decoder d(t);
        CHECK(d.push(tiny::byte('a')) == "a");
        CHECK(d.push(0xf0).empty());
        CHECK(d.push(0x9f).empty());
        CHECK(d.push(0x98).empty());
        CHECK(d.push(0x80) == "\xf0\x9f\x98\x80");
        CHECK(d.push(0xe2).empty());
        CHECK(
            d.push(tiny::byte('b')) ==
            "\xEF\xBF\xBD"
            "b");  // the 0xE2 can no longer complete
        CHECK(d.push(0xe2).empty());
        CHECK(d.flush() == "\xEF\xBF\xBD");
        CHECK(d.flush().empty());
    }

    TEST_CASE("decode: an ID outside the vocabulary throws") {
        const auto t = tiny_vocab().tokenizer();
        ttiom::Tokenizer::Decoder d(t);
        for (const TokenId bad : {-1, tiny::size}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(t.decode(std::vector<TokenId>{tiny::abc, bad}), std::out_of_range);
            CHECK_THROWS_AS(d.push(bad), std::out_of_range);
            CHECK_THROWS_AS(t.token_bytes(bad), std::out_of_range);
            CHECK_THROWS_AS(t.is_added(bad), std::out_of_range);
        }
    }
}

TEST_SUITE("qwen4") {
    using ttiom::test::tokenizer::qwen4_cases;
    using ttiom::test::tokenizer::qwen4_tokenizer;

    TEST_CASE("qwen4: the vocabulary, its types, BOS and EOS") {
        using Type = ttiom::Tokenizer::TokenType;
        const auto& t = qwen4_tokenizer();
        CHECK(t.vocab_size() == 248'320);
        CHECK(t.bos() == 248'044);
        CHECK(t.eos() == 248'046);
        CHECK(t.token_text(t.eos()) == "<|im_end|>");
        std::size_t normal = 0;
        std::vector<TokenId> user_defined;
        for (TokenId id = 0; id < static_cast<TokenId>(t.vocab_size()); ++id) {
            switch (t.token_type(id)) {
                case Type::normal: ++normal; break;
                case Type::control: break;
                case Type::user_defined: user_defined.push_back(id); break;
                case Type::unused: break;
            }
        }
        CHECK(normal == 248'044);
        CHECK(user_defined == std::vector<TokenId>{248'060, 248'061, 248'062, 248'063, 248'064, 248'065});
        CHECK(t.token_text(248'319) == "<|reserved_token_248319|>");
    }

    TEST_CASE("qwen4: every case's encode and encode_plain equal tiktoken's ids") {
        const auto& t = qwen4_tokenizer();
        REQUIRE(qwen4_cases().encode.size() >= 5000);
        int failed = 0;
        for (const auto& c : qwen4_cases().encode) {
            const auto ids = t.encode(c.text);
            const auto plain = t.encode_plain(c.text);
            if (ids == c.ids && plain == c.plain) {
                continue;
            }
            const auto& [got, want] = ids != c.ids ? std::pair(ids, c.ids) : std::pair(plain, c.plain);
            std::size_t i = 0;
            while (i < got.size() && i < want.size() && got[i] == want[i]) {
                ++i;
            }
            FAIL_CHECK(
                c.name << (ids != c.ids ? " encode" : " encode_plain") << ": " << got.size() << " ids, tiktoken "
                       << want.size() << "; first difference at " << i << ": "
                       << (i < got.size() ? std::to_string(got[i]) : "none") << " vs "
                       << (i < want.size() ? std::to_string(want[i]) : "none") << " in \"" << escape(c.text, 60)
                       << '"');
            if (++failed == 20) {
                break;
            }
        }
    }

    TEST_CASE("qwen4: every case and decode-only sequence decodes to tiktoken's text, streamed too") {
        const auto& t = qwen4_tokenizer();
        int failed = 0;
        auto check_one = [&](const std::string& name, const std::vector<TokenId>& ids, const std::string& expected) {
            bool ok = false;
            const auto whole = t.decode(ids);
            const auto streamed = stream(t, ids, ok);
            if (whole != expected || streamed != expected || !ok) {
                FAIL_CHECK(
                    name << ": decode " << (whole == expected ? "matches" : "differs") << ", streamed "
                         << (streamed == expected ? "matches" : "differs") << ", pieces "
                         << (ok ? "valid" : "invalid or held back too long"));
                ++failed;
            }
        };
        for (const auto& c : qwen4_cases().encode) {
            if (failed < 20) {
                check_one(c.name, c.ids, c.decoded);
                check_one(c.name + " (plain)", c.plain, c.decoded);
            }
        }
        REQUIRE(qwen4_cases().decode.size() >= 2000);
        for (const auto& c : qwen4_cases().decode) {
            if (failed < 20) {
                check_one(c.name, c.ids, c.decoded);
            }
        }
    }

    TEST_CASE("qwen4: README-tokenizer.md's anchors") {
        // Qwen4-35B-A3B's README-tokenizer.md, the first example's ids.
        const auto& t = qwen4_tokenizer();
        CHECK(
            t.encode_plain("system\nReasoning effort is set to high.") ==
            std::vector<TokenId>{8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13});
        CHECK(t.encode_plain(" <think>") == std::vector<TokenId>{361, 26003, 29});
        CHECK(t.encode(" <think>") == std::vector<TokenId>{220, 248'068});
        CHECK(
            t.encode("<|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think><|im_end|>") ==
            std::vector<TokenId>{
                248'045,
                846,
                198,
                7734,
                264,
                12654,
                709,
                310,
                10562,
                1330,
                10300,
                10278,
                11140,
                13,
                220,
                248'068,
                248'046});
    }

    TEST_CASE("qwen4: each of the 276 specials is its id under encode and plain text under encode_plain") {
        const auto& t = qwen4_tokenizer();
        int checked = 0;
        for (TokenId id = 248'044; id < 248'320; ++id) {
            const std::string text(t.token_text(id));
            CAPTURE(text);
            CHECK(t.is_added(id));
            CHECK(t.encode(text) == std::vector<TokenId>{id});
            const auto plain = t.encode_plain(text);
            CHECK(std::none_of(plain.begin(), plain.end(), [&](TokenId p) { return t.is_added(p); }));
            CHECK(t.decode(plain) == text);
            ++checked;
        }
        CHECK(checked == 276);
    }

    TEST_CASE("qwen4: join_start of the full tokenizer") {
        const auto& t = qwen4_tokenizer();
        CHECK(t.join_start("x 12345") == 6);
        CHECK(t.join_start("Read what it stores.") == 19);
        CHECK(t.join_start("word.\n\n") == 4);
    }

    TEST_CASE("qwen4: concurrency: 8 threads share one Tokenizer and agree with one thread") {
        const auto& t = qwen4_tokenizer();
        const auto& all = qwen4_cases().encode;
        std::vector<std::vector<TokenId>> single;
        single.reserve(all.size());
        for (const auto& c : all) {
            single.push_back(t.encode(c.text));
        }
        std::vector<std::size_t> mismatches(8);
        std::vector<std::thread> threads;
        threads.reserve(mismatches.size());
        for (std::size_t k = 0; k < mismatches.size(); ++k) {
            threads.emplace_back([&, k] {
                for (std::size_t i = 0; i < all.size(); ++i) {
                    mismatches[k] += t.encode(all[i].text) == single[i] ? 0 : 1;
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(mismatches == std::vector<std::size_t>(8, 0));
    }
}
