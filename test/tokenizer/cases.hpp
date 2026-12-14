// SPDX-License-Identifier: Apache-2.0

#pragma once

// The expected values of test/data/tokenizer/qwen4/cases.jsonl
// (gen_cases_qwen4.py), read once; the Tokenizer of qwen4_tokenizer_fixture's
// GGUF, built once; the timing gate.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::test::tokenizer {

struct EncodeCase {
    std::string name;
    std::string text;
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> plain;  // encode_plain's ids: `ids` unless the line has its own
    std::string decoded;
};

struct DecodeCase {
    std::string name;
    std::vector<std::int32_t> ids;
    std::string decoded;
};

struct Cases {
    std::vector<EncodeCase> encode;
    std::vector<DecodeCase> decode;
};

inline Cases read_cases(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    Cases cases;
    std::string line;
    while (std::getline(in, line)) {
        const auto j = nlohmann::json::parse(line);
        if (j.contains("text")) {
            auto ids = j["ids"].get<std::vector<std::int32_t>>();
            auto plain = j.contains("plain") ? j["plain"].get<std::vector<std::int32_t>>() : ids;
            cases.encode.push_back(
                {j["name"].get<std::string>(),
                 j["text"].get<std::string>(),
                 std::move(ids),
                 std::move(plain),
                 j["decoded"].get<std::string>()});
        } else if (j.contains("ids")) {
            cases.decode.push_back(
                {j["name"].get<std::string>(),
                 j["ids"].get<std::vector<std::int32_t>>(),
                 j["decoded"].get<std::string>()});
        }
    }
    return cases;
}

inline const Cases& qwen4_cases() {
    static const Cases all = read_cases(TTIOM_TOKENIZER_QWEN4_CASES);
    return all;
}

// The Tokenizer of qwen4_tokenizer_fixture's GGUF (ttiom.convert.qwen4_tokenizer).
inline const ttiom::Tokenizer& qwen4_tokenizer() {
    static const ttiom::Tokenizer loaded{ttiom::gguf::Reader(TTIOM_QWEN4_TOKENIZER_GGUF)};
    return loaded;
}

// Time limits hold only in an optimised build without sanitizers or a test
// wrapper (valgrind); elsewhere the tests only print the times.
inline bool timing_enforced() {
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define TTIOM_TOKENIZER_SANITIZED 1
#endif
#endif
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && \
    !defined(TTIOM_TOKENIZER_SANITIZED)
    const char* wrapper = std::getenv("TTIOM_TEST_WRAPPER");
    return wrapper == nullptr || *wrapper == '\0';
#else
    return false;
#endif
}

// `text` with non-printable ASCII and every non-ASCII byte escaped, cut to `limit` bytes.
inline std::string escape(std::string_view text, std::size_t limit = 80) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (std::size_t i = 0; i < text.size() && i < limit; ++i) {
        const auto b = static_cast<unsigned char>(text[i]);
        if (b >= 0x20 && b < 0x7f && b != '\\') {
            out += static_cast<char>(b);
        } else {
            out += "\\x";
            out += hex[b >> 4];
            out += hex[b & 15];
        }
    }
    return text.size() > limit ? out + "..." : out;
}

}  // namespace ttiom::test::tokenizer
