// SPDX-License-Identifier: Apache-2.0

// Qwen4's chat format basics: PartsBuilder's split on special texts, sampling defaults (model card &
// generation_config.json), and tool texts.

#include <doctest/doctest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chat/parts.hpp"
#include "ttiom/chat/format.hpp"

namespace {

using ttiom::chat::detail::PartsBuilder;
using ttiom::protocol::Part;
using ttiom::protocol::Parts;
using ttiom::protocol::Special;

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("chat_format") {
    TEST_CASE("PartsBuilder splits template text on the specials it is given, the longest at a position") {
        const std::vector<std::string_view> specials{"<|a|>", "<|a|>x", "[S]"};
        PartsBuilder out(specials);
        out.tmpl("one<|a|>two<|a|>x[S]");
        out.plain("<|a|>client[S]");  // client text: never split
        out.tmpl("<|im_end|>");       // not one of the given specials: plain
        out.cut();
        out.plain("cut");
        CHECK(
            out.parts() ==
            Parts{std::vector<Part>{
                "one", Special{"<|a|>"}, "two", Special{"<|a|>x"}, Special{"[S]"}, "<|a|>client[S]<|im_end|>", "cut"}});
    }

    TEST_CASE("defaults: the model card's thinking and non-thinking sampling") {
        const ttiom::chat::FormatDefaults& d = ttiom::chat::defaults();
        CHECK(d.thinking.temperature == 1.0);
        CHECK(d.thinking.top_p == 0.95);
        CHECK(d.thinking.top_k == std::optional<std::int32_t>(20));
        CHECK(d.thinking.presence_penalty == 0.0);
        CHECK(d.chat.temperature == 0.7);
        CHECK(d.chat.top_p == 0.8);
        CHECK(d.chat.top_k == std::optional<std::int32_t>(20));
        CHECK(d.chat.presence_penalty == 1.5);
    }

    TEST_CASE("tool: every tool stays as given, custom or not") {
        using ttiom::chat::ordered_json;
        const ordered_json f{{"name", "apply_patch"}, {"description", "d"}, {"parameters", {{"type", "object"}}}};
        CHECK(ttiom::chat::tool(f, true) == f);
        CHECK(ttiom::chat::tool(f, false) == f);
    }
}
