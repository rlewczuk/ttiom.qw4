// SPDX-License-Identifier: MIT
//
// From llama.cpp src/unicode.cpp at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors. Changed: namespace ttiom::tokenizer_detail and string_view
// arguments; unicode_cpt_from_utf8 also rejects surrogates; the flags table no
// longer sets the case and NFD flags; unicode_cpt_to_byte_map has a fixed size. Removed: every custom splitter,
// unicode_regex_split, the UTF-16 helpers, NFD/NFC, unicode_tolower,
// unicode_cpt_is_han, unicode_cpts_from_utf8 and unicode_utf8_to_byte. New:
// split_qwen4 (in the style of unicode_regex_split_custom_qwen35),
// qwen4_join_start, and unicode_byte_encode. See THIRD_PARTY_NOTICES.md.

#include "tokenizer/unicode.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "tokenizer/unicode-data.h"

namespace ttiom::tokenizer_detail {

// NOLINTBEGIN: copied from llama.cpp

size_t unicode_len_utf8(char src) {
    const size_t lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    uint8_t highbits = static_cast<uint8_t>(src) >> 4;
    return lookup[highbits];
}

uint32_t unicode_cpt_from_utf8(std::string_view utf8, size_t& offset) {
    assert(offset < utf8.size());
    if (!(utf8[offset + 0] & 0x80)) {
        auto result = utf8[offset + 0];
        offset += 1;
        return result;
    }
    if (!(utf8[offset + 0] & 0x40)) {
        throw std::invalid_argument("invalid character");
    }
    if (!(utf8[offset + 0] & 0x20)) {
        if (offset + 1 >= utf8.size() || !((utf8[offset + 1] & 0xc0) == 0x80)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x1f) << 6) | (utf8[offset + 1] & 0x3f);
        if (result < 0x80) {
            throw std::invalid_argument("invalid character");
        }
        offset += 2;
        return result;
    }
    if (!(utf8[offset + 0] & 0x10)) {
        if (offset + 2 >= utf8.size() || !((utf8[offset + 1] & 0xc0) == 0x80) || !((utf8[offset + 2] & 0xc0) == 0x80)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x0f) << 12) | ((utf8[offset + 1] & 0x3f) << 6) | (utf8[offset + 2] & 0x3f);
        if (result < 0x800 || (0xd800 <= result && result <= 0xdfff)) {
            throw std::invalid_argument("invalid character");
        }
        offset += 3;
        return result;
    }
    if (!(utf8[offset + 0] & 0x08)) {
        if (offset + 3 >= utf8.size() || !((utf8[offset + 1] & 0xc0) == 0x80) || !((utf8[offset + 2] & 0xc0) == 0x80) ||
            !((utf8[offset + 3] & 0xc0) == 0x80)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x07) << 18) | ((utf8[offset + 1] & 0x3f) << 12) |
                      ((utf8[offset + 2] & 0x3f) << 6) | (utf8[offset + 3] & 0x3f);
        if (result < 0x10000 || result > 0x10ffff) {
            throw std::invalid_argument("invalid character");
        }
        offset += 4;
        return result;
    }
    throw std::invalid_argument("failed to convert utf8 to codepoint");
}

static std::vector<unicode_cpt_flags> unicode_cpt_flags_array() {
    std::vector<unicode_cpt_flags> cpt_flags(MAX_CODEPOINTS, unicode_cpt_flags::UNDEFINED);

    assert(unicode_ranges_flags.begin()[0].first == 0);
    assert(unicode_ranges_flags.begin()[unicode_ranges_flags.size() - 1].first == MAX_CODEPOINTS);
    for (size_t i = 1; i < unicode_ranges_flags.size(); ++i) {
        const auto range_ini = unicode_ranges_flags.begin()[i - 1];  // codepoint_ini, flags
        const auto range_end = unicode_ranges_flags.begin()[i];      // codepoint_end, flags
        for (uint32_t cpt = range_ini.first; cpt < range_end.first; ++cpt) {
            cpt_flags[cpt] = range_ini.second;
        }
    }

    for (auto cpt : unicode_set_whitespace) {
        cpt_flags[cpt].is_whitespace = true;
    }

    return cpt_flags;
}

static std::unordered_map<uint8_t, std::string> unicode_byte_to_utf8_map() {
    std::unordered_map<uint8_t, std::string> map;
    for (int ch = 0x21; ch <= 0x7E; ++ch) {  // u'!' to u'~'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xA1; ch <= 0xAC; ++ch) {  // u'¡' to u'¬'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xAE; ch <= 0xFF; ++ch) {  // u'®' to u'ÿ'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    auto n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        if (map.try_emplace(ch, unicode_cpt_to_utf8(256 + n)).second) {
            ++n;
        }
    }
    return map;
}

static std::vector<int> unicode_cpt_to_byte_map() {
    std::vector<int> map(0x200, -1);  // GPT-2's map uses codepoints below U+0144
    for (int ch = 0; ch < 256; ++ch) {
        size_t offset = 0;
        const uint32_t cpt = unicode_cpt_from_utf8(unicode_byte_to_utf8(ch), offset);
        map.at(cpt) = ch;
    }
    return map;
}

std::string unicode_cpt_to_utf8(uint32_t cpt) {
    std::string result;

    if (/* 0x00 <= cpt && */ cpt <= 0x7f) {
        result.push_back(cpt);
        return result;
    }
    if (0x80 <= cpt && cpt <= 0x7ff) {
        result.push_back(0xc0 | ((cpt >> 6) & 0x1f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x800 <= cpt && cpt <= 0xffff) {
        result.push_back(0xe0 | ((cpt >> 12) & 0x0f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x10000 <= cpt && cpt <= 0x10ffff) {
        result.push_back(0xf0 | ((cpt >> 18) & 0x07));
        result.push_back(0x80 | ((cpt >> 12) & 0x3f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }

    throw std::invalid_argument("invalid codepoint");
}

unicode_cpt_flags unicode_cpt_flags_from_cpt(const uint32_t cpt) {
    static const unicode_cpt_flags undef(unicode_cpt_flags::UNDEFINED);
    static const auto cpt_flags = unicode_cpt_flags_array();
    return cpt < cpt_flags.size() ? cpt_flags[cpt] : undef;
}

std::string unicode_byte_to_utf8(uint8_t byte) {
    static std::unordered_map<uint8_t, std::string> map = unicode_byte_to_utf8_map();
    return map.at(byte);
}

uint8_t unicode_cpt_to_byte(uint32_t cpt) {
    static const std::vector<int> map = unicode_cpt_to_byte_map();
    if (cpt >= map.size() || map[cpt] < 0) {
        throw std::out_of_range("unicode_cpt_to_byte: not a byte token code point");
    }
    return map[cpt];
}

// NOLINTEND

void unicode_byte_encode(std::string_view text, std::string& out) {
    static const auto table = [] {
        std::array<std::string, 256> t;
        for (std::size_t b = 0; b < t.size(); ++b) {
            t[b] = unicode_byte_to_utf8(static_cast<uint8_t>(b));
        }
        return t;
    }();
    for (const char c : text) {
        out += table[static_cast<uint8_t>(c)];
    }
}

namespace {

// The join bound of `text` cut into `pieces` (byte lengths): the start of the last piece, or of the first of the
// whitespace-only pieces that end the text. Only a match that reads to the text's end can change when text is
// appended: the last piece, and every piece of a trailing whitespace run (\s*[\r\n]+ backtracks over it,
// \s+(?!\S) looks past it).
template <class IsSpace>
size_t join_start_of(std::string_view text, const std::vector<size_t>& pieces, IsSpace is_space) {
    size_t start = text.size();
    for (auto piece = pieces.rbegin(); piece != pieces.rend(); ++piece) {
        const size_t begin = start - *piece;
        bool space = true;
        for (size_t offset = begin; space && offset < start;) {
            space = is_space(unicode_cpt_from_utf8(text, offset));
        }
        if (!space && piece != pieces.rbegin()) {
            break;  // the piece before the trailing whitespace pieces
        }
        start = begin;
        if (!space) {
            break;  // the last piece, not whitespace-only
        }
    }
    return start;
}

// The codepoints of `text` and the byte offset of each, then text.size().
void decode_cpts(std::string_view text, std::vector<uint32_t>& cpts, std::vector<size_t>& starts) {
    cpts.reserve(text.size());
    starts.reserve(text.size() + 1);
    for (size_t offset = 0; offset < text.size();) {
        starts.push_back(offset);
        cpts.push_back(unicode_cpt_from_utf8(text, offset));
    }
    starts.push_back(text.size());
}

// What Qwen4's pattern asks of a codepoint, with tiktoken's (fancy-regex's) answers.
enum Qwen4Class : uint8_t {
    Q_NUMBER = 1 << 0,  // \p{N}
    Q_LETTER = 1 << 1,  // \p{L}
    Q_MARK = 1 << 2,    // \p{M}
    Q_SPACE = 1 << 3,   // \s
    Q_CR_LF = 1 << 4,   // [\r\n]
};

struct ClassOverride {
    uint32_t first;
    uint32_t last;
    uint16_t flags;  // unicode_cpt_flags bits
};

struct Fold {
    char letter;
    uint32_t cpt;
};
#include "tokenizer/unicode-overrides-qwen4.inc"

struct Qwen4Tables {
    std::vector<uint8_t> classes;    // Qwen4Class bits per codepoint
    std::array<char, 0x180> fold{};  // the contraction letter a codepoint folds to, or 0 (every fold is below U+0180)
};

const Qwen4Tables& qwen4_tables() {
    static const Qwen4Tables tables = [] {
        Qwen4Tables t;
        t.classes.resize(MAX_CODEPOINTS);
        auto from_flags = [](const unicode_cpt_flags& f) -> uint8_t {
            return (f.is_number ? Q_NUMBER : 0) | (f.is_letter ? Q_LETTER : 0) | (f.is_accent_mark ? Q_MARK : 0) |
                   (f.is_whitespace ? Q_SPACE : 0);
        };
        for (uint32_t cpt = 0; cpt < MAX_CODEPOINTS; ++cpt) {
            t.classes[cpt] = from_flags(unicode_cpt_flags_from_cpt(cpt));
        }
        for (const auto& o : qwen4_class_overrides) {
            for (uint32_t cpt = o.first; cpt <= o.last; ++cpt) {
                t.classes[cpt] = from_flags(unicode_cpt_flags(o.flags));
            }
        }
        t.classes['\r'] |= Q_CR_LF;
        t.classes['\n'] |= Q_CR_LF;
        for (const auto& f : qwen4_folds) {
            t.fold.at(f.cpt) = f.letter;
        }
        return t;
    }();
    return tables;
}

}  // namespace

std::vector<size_t> split_qwen4(std::string_view text) {
    const Qwen4Tables& tables = qwen4_tables();
    std::vector<uint32_t> cpts;
    std::vector<size_t> starts;
    decode_cpts(text, cpts, starts);
    const size_t n = cpts.size();

    auto c = [&](size_t i) -> uint8_t { return i < n ? tables.classes[cpts[i]] : 0; };
    auto fold = [&](size_t i) -> char { return i < n && cpts[i] < tables.fold.size() ? tables.fold[cpts[i]] : 0; };
    auto other = [&](size_t i) {  // [^\s\p{L}\p{M}\p{N}]
        return i < n && !(c(i) & (Q_SPACE | Q_LETTER | Q_MARK | Q_NUMBER));
    };
    auto letters_marks_end = [&](size_t i) {
        while (c(i) & (Q_LETTER | Q_MARK)) {
            ++i;
        }
        return i;
    };

    // The end of the match at pos; every codepoint starts one.
    auto match = [&](size_t pos) -> size_t {
        const uint8_t first = c(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpts[pos] == '\'') {
            switch (fold(pos + 1)) {
                case 's':
                case 't':
                case 'm':
                case 'd': return pos + 2;
                case 'r':
                case 'v':
                    if (fold(pos + 2) == 'e') {
                        return pos + 3;
                    }
                    break;
                case 'l':
                    if (fold(pos + 2) == 'l') {
                        return pos + 3;
                    }
                    break;
                default: break;
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+: a mark as the optional first codepoint ends where the run from it does.
        if (first & (Q_LETTER | Q_MARK)) {
            return letters_marks_end(pos);
        }
        if (!(first & (Q_CR_LF | Q_NUMBER)) && (c(pos + 1) & (Q_LETTER | Q_MARK))) {
            return letters_marks_end(pos + 1);
        }

        // \p{N}
        if (first & Q_NUMBER) {
            return pos + 1;
        }

        //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        size_t i = pos + ((cpts[pos] == ' ' && other(pos + 1)) ? 1 : 0);
        if (other(i)) {
            while (other(i)) {
                ++i;
            }
            while (c(i) & Q_CR_LF) {
                ++i;
            }
            return i;
        }

        // Whitespace (the only class left).
        size_t run_end = pos;
        size_t last_cr_lf_end = 0;
        while (c(run_end) & Q_SPACE) {
            if (c(run_end) & Q_CR_LF) {
                last_cr_lf_end = run_end + 1;
            }
            ++run_end;
        }
        // \s*[\r\n]+: \s* backtracks to the last \r or \n of the run.
        if (last_cr_lf_end > 0) {
            return last_cr_lf_end;
        }
        // \s+(?!\S): the whole run at the text end, else all but its last codepoint; \s+ takes a single space
        // before a non-space.
        if (run_end == n || run_end - pos == 1) {
            return run_end;
        }
        return run_end - 1;
    };

    std::vector<size_t> bytes;
    for (size_t pos = 0; pos < n;) {
        const size_t end = match(pos);
        bytes.push_back(starts[end] - starts[pos]);
        pos = end;
    }
    return bytes;
}

size_t qwen4_join_start(std::string_view text) {
    const Qwen4Tables& tables = qwen4_tables();
    return join_start_of(text, split_qwen4(text), [&](uint32_t cpt) { return (tables.classes[cpt] & Q_SPACE) != 0; });
}

}  // namespace ttiom::tokenizer_detail
