// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/grammar/grammar.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/tokenizer.hpp"

// Qwen4's real Vocabulary from qwen4_tokenizer_fixture's header-only GGUF (TTIOM_QWEN4_TOKENIZER_GGUF, a compile
// definition of the including target), loaded once per process, and the tool-call grammar of its chat format.
namespace ttiom::test::grammar {

inline const std::string qwen4_tool_grammar =
    "root  ::= .* <\"</think>\"> .* calls?\n"
    "calls ::= ( <\"<tool_call>\"> \"\\n<function=\" [a-z_]+ \">\\n\" [^<]* \"</function>\\n\" <\"</tool_call>\"> )+\n";

struct Real {
    ttiom::Tokenizer tok;
    std::vector<ttiom::grammar::Token> tokens;
    double build_ms = 0;
    ttiom::grammar::Vocabulary vocab;
    std::int32_t think_end = -1;
    std::int32_t tool_open = -1;
    std::int32_t tool_close = -1;
};

inline Real load_real() {
    const ttiom::gguf::Reader gguf(TTIOM_QWEN4_TOKENIZER_GGUF);
    ttiom::Tokenizer tok(gguf);
    std::vector<ttiom::grammar::Token> tokens;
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
    const auto start = std::chrono::steady_clock::now();
    ttiom::grammar::Vocabulary vocab(tokens, {tok.eos()});
    const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return Real{std::move(tok), std::move(tokens), build_ms, std::move(vocab), think_end, tool_open, tool_close};
}

inline const Real& real() {
    static const Real r = load_real();
    return r;
}

}  // namespace ttiom::test::grammar
