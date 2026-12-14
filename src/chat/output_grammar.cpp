// SPDX-License-Identifier: Apache-2.0

// The output grammar (protocol 3, docs/ENGINE-JSONL.md § Grammars): reasoning before `</think>`, free or JSON content,
// Qwen4's <tool_call> blocks (encoding_qwen4.py's _tool_call_segments, reading back through qwen4_detector.py's
// _CALL_RE and _ARG_RE), constraint checks, and loose fallback.

#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat/grammar_writer.hpp"
#include "chat/json_schema_grammar.hpp"
#include "chat/schema_type.hpp"
#include "ttiom/chat/format.hpp"

namespace ttiom::chat {

namespace {

using detail::Alt;
using detail::GrammarWriter;
using detail::jws;
using detail::literal;
using detail::max_grammar_bytes;
using detail::max_grammar_rules;
using detail::member;
using detail::SchemaConverter;

constexpr const char* free_text = ".*";  // the engine's any-text fast path; never a special

// A value's terminator. The detector's lazy _ARG_RE ends a value at the first `\r?\n</parameter>`, and
// _decode_call turns `\r\n` into `\n` first, so a value text holds no `\n</parameter>` and does not end in `\r`.
constexpr std::string_view end_text = "\n</parameter>";
constexpr const char* value_end = R"("\n</parameter>\n")";

class CallsWriter {
public:
    CallsWriter(GrammarWriter& w, const OutputConstraint& c, bool loose) : w_(w), c_(c), loose_(loose) {}

    std::string block() {
        // Calls: the tools' alternatives after one shared opening; the first one fixed with first_tool.
        std::set<std::string> names;
        std::vector<std::string> tools;
        std::string first;
        for (const ConstraintTool& t : c_.tools) {
            if (!names.insert(t.name).second) {
                continue;  // the first one's parameters win
            }
            const std::string params = parameters(t.name, t.parameters);
            tools.push_back(w_.rule(
                literal(t.name + ">\n") + " " + params + R"( "</function>\n" <"</tool_call>">)", {Alt{{params}}}));
            if (c_.first_tool && *c_.first_tool == t.name) {
                first = tools.back();
            }
        }
        const std::string open = R"(<"<tool_call>"> "\n<function=" )";
        std::string body;
        std::vector<Alt> alts;
        for (const std::string& t : tools) {
            body += (body.empty() ? "" : " | ") + t;
            alts.push_back(Alt{{t}});
        }
        const std::string any_tool = tools.size() == 1 ? tools[0] : w_.rule(body, std::move(alts));
        const std::string call = w_.rule(open + any_tool, {Alt{{any_tool}}});
        const std::string first_call = first.empty() ? call : w_.rule(open + first, {Alt{{first}}});
        return c_.single_invoke ? first_call : w_.rule(first_call + " " + call + "*", {Alt{{first_call}}});
    }

private:
    // A tool's parameters. Declared keys come in the order of `properties`, each at most once, the `required` ones
    // present, right-recursive as SchemaConverter::object: tail[j] is the parameters from member j on, and R_j the
    // rest of one after the shared "<parameter=" opening (grammar_writer.hpp invariant 3), member j's key and value
    // then tail[j+1], or, when member j is optional, R_{j+1}. Without a properties object: free keys, in any order.
    std::string parameters(const std::string& tool, const ordered_json& schema) {
        SchemaConverter conv(w_, schema, loose_);
        const ordered_json* props = member(schema, "properties");
        const ordered_json* add = member(schema, "additionalProperties");
        if (props && props->is_object()) {
            struct Member {
                std::string key, value;
                bool required = false;
            };
            const ordered_json* req = member(schema, "required");
            std::vector<Member> members;
            for (const auto& [key, sub] : props->items()) {
                bool required = false;
                if (req && req->is_array()) {
                    for (const ordered_json& x : *req) {
                        required = required || (x.is_string() && x.get<std::string>() == key);
                    }
                }
                std::optional<std::string> v = value(conv, sub);
                if (!v) {
                    if (required) {
                        throw std::invalid_argument(
                            "output constraint: tool " + tool + ": required parameter " + key +
                            " has no enum value the call format can write");
                    }
                    continue;  // an optional key with no writable literal is left out
                }
                members.push_back({literal(key + ">\n"), std::move(*v), required});
            }
            if (members.empty()) {
                return w_.rule("\"\"");
            }
            const std::size_t n = members.size();
            std::string tail, rest;  // tail[j+1] and R_{j+1}
            bool required_after = false;
            for (std::size_t j = n; j-- > 0;) {
                const Member& m = members[j];
                std::string body = m.key + " " + m.value;
                std::vector<Alt> alts{Alt{{m.value}}};
                if (j + 1 < n) {
                    body += " " + tail;
                    alts[0].needs.push_back(tail);
                    if (!m.required) {
                        body += " | " + rest;
                        alts.push_back(Alt{{rest}});
                    }
                }
                rest = w_.rule(body, std::move(alts));
                required_after = required_after || m.required;
                tail = required_after ? w_.rule(R"("<parameter=" )" + rest, {Alt{{rest}}})
                                      : w_.rule(R"("<parameter=" )" + rest + R"( | "")", {Alt{{rest}}, Alt{}});
            }
            return tail;
        }
        if (add && add->is_boolean() && !add->get<bool>()) {
            return w_.rule("\"\"");
        }
        const std::string v = text_value();
        const std::string key_rule = w_.rule(R"([^>\n]+ ">\n" )" + v, {Alt{{v}}});
        const std::string param = w_.rule(R"("<parameter=" )" + key_rule, {Alt{{key_rule}}});
        return w_.rule(param + "*");
    }

    // A property's value with its terminator, by the detector's _schema_type. A string kind takes the value text,
    // which the detector reads back raw; a string enum (not loose) only its literals that read back as written, and
    // none (nullopt) when no literal does. Any other kind takes its JSON value.
    std::optional<std::string> value(SchemaConverter& conv, const ordered_json& schema) {
        if (schema_type(schema) == "string") {
            const SchemaConverter::Forms f = loose_ ? SchemaConverter::Forms{} : conv.forms(schema);
            if (!(f.strings && f.string_literals)) {
                return text_value();
            }
            std::string lits;
            for (const std::string& s : *f.string_literals) {
                // The value text's refusals, and `\r\n`, which _decode_call reads back as `\n`.
                if (s.find(end_text) == std::string::npos && s.find("\r\n") == std::string::npos &&
                    !s.ends_with('\r')) {
                    lits += (lits.empty() ? "" : " | ") + literal(s);
                }
            }
            if (lits.empty()) {
                return std::nullopt;
            }
            const std::string l = w_.rule(lits);
            return w_.rule(l + " " + value_end, {Alt{{l}}});
        }
        const std::string v = conv.value(schema);
        return w_.rule(v + " " + value_end, {Alt{{v}}});
    }
    std::string text_value() { return w_.rule(text() + " " + value_end, {Alt{{text()}}}); }

    // The value text: no `\n</parameter>`, not ending in `\r`. A right-recursive automaton over the prefixes of
    // end_text (it has no border, so on a mismatch only `\n` restarts a match), plus a state after `\r`. Every
    // alternative starts with a terminal (no left recursion, no `*` over a nullable item), and every state but the
    // one after `\r` may end.
    std::string text() {
        if (!text_.empty()) {
            return text_[0];
        }
        const std::size_t n = end_text.size();  // states 0 .. n-1: that many bytes of end_text matched
        for (std::size_t i = 0; i <= n; ++i) {
            text_.push_back(w_.reserve());  // text_[n]: after `\r`
        }
        const std::string& after_cr = text_[n];
        const std::string restart = R"("\n" )" + text_[1] + R"( | "\r" )" + after_cr;
        w_.define(text_[0], R"([^\n\r] )" + text_[0] + " | " + restart + R"( | "")", {Alt{}});
        for (std::size_t i = 1; i < n; ++i) {
            const std::string c(1, end_text[i]);  // `<`, `/`, letters, `>`: no escape needed
            // The last byte would complete end_text: no transition on it.
            const std::string on_next = i + 1 < n ? "\"" + c + "\" " + text_[i + 1] + " | " : "";
            w_.define(text_[i], on_next + restart + " | [^" + c + "\\n\\r] " + text_[0] + R"( | "")", {Alt{}});
        }
        w_.define(
            after_cr, R"([^\n\r] )" + text_[0] + " | " + restart, {Alt{{text_[0]}}, Alt{{text_[1]}}, Alt{{after_cr}}});
        return text_[0];
    }

    GrammarWriter& w_;
    const OutputConstraint& c_;
    bool loose_;
    std::vector<std::string> text_;
};

class Builder {
public:
    Builder(const OutputConstraint& c, bool loose) : c_(c), loose_(loose) {}

    std::string text() {
        std::string root;
        if (c_.reasoning) {
            root = std::string(free_text) + R"( <"</think>"> )";
        }
        using Calls = OutputConstraint::Calls;
        if (c_.calls == Calls::required) {
            root += wblock();
        } else if (!c_.json) {
            root += free_text;
            if (c_.calls == Calls::optional) {
                root += " " + block() + "?";  // .* already takes the whitespace before the opener
            }
        } else {
            const std::string ws = jws(w_);
            SchemaConverter conv(w_, *c_.json, loose_);
            const std::string v = conv.root_value();
            if (c_.calls == Calls::none) {
                root += ws + " " + v + " " + ws;
            } else {
                // Bounded whitespace and EOS after the value, or any opener whitespace and the block; or no
                // content and the block.
                const std::string wb = wblock();
                const std::string after = w_.rule(ws + " | " + wb, {Alt{{ws}}, Alt{{wb}}});
                const std::string content = w_.rule(ws + " " + v + " " + after, {Alt{{v, after}}});
                root += w_.rule(content + " | " + wb, {Alt{{content}}, Alt{{wb}}});
            }
        }
        return w_.text(root);
    }

    const GrammarWriter& writer() const { return w_; }

private:
    // The output parser's whitespace (output_parser.cpp is_space), any amount, then the calls block.
    std::string wblock() {
        const std::string b = block();
        const std::string name = w_.reserve();
        w_.define(name, "[ \\t\\n\\r] " + name + " | " + b, {Alt{{name}}, Alt{{b}}});
        return name;
    }

    std::string block() {
        if (block_.empty()) {
            block_ = CallsWriter(w_, c_, loose_).block();
        }
        return block_;
    }

    const OutputConstraint& c_;
    bool loose_;
    GrammarWriter w_;
    std::string block_;
};

}  // namespace

std::string output_grammar(const OutputConstraint& c) {
    if (c.calls != OutputConstraint::Calls::none) {
        if (c.tools.empty()) {
            throw std::invalid_argument("output constraint: calls without tools");
        }
        if (c.first_tool) {
            bool found = false;
            for (const ConstraintTool& t : c.tools) {
                found = found || t.name == *c.first_tool;
            }
            if (!found) {
                throw std::invalid_argument("output constraint: first_tool is not one of tools");
            }
        }
    }
    Builder exact(c, false);
    std::string text = exact.text();
    const GrammarWriter& w = exact.writer();
    if (text.size() <= max_grammar_bytes && w.rules() <= max_grammar_rules && !w.unproductive()) {
        return text;
    }
    // Too large, or a schema with no finite instance: every schema becomes any JSON value. Still too large, the
    // text goes as built and the engine refuses it.
    Builder loose(c, true);
    return loose.text();
}

}  // namespace ttiom::chat
