// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/chat.hpp"
#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/chat/output_parser.hpp"
#include "ttiom/protocol/event.hpp"

// Qwen4-35B-A3B's chat format: template rendering (port of encoding_qwen4.py), output grammar, incremental
// output parser, cache-cause classifiers, sampling defaults, and served model identity.
namespace ttiom::chat {

inline constexpr std::string_view kServedModel = "qwen4-35b-a3b";

// A mode's sampling defaults, for the server keys a config leaves unset.
struct Sampling {
    double temperature = 1.0;
    double top_p = 1.0;  // thinking: the floor (sampling.thinking.min_top_p); chat: the default (defaults.top_p)
    std::optional<std::int32_t> top_k;  // sent as generate.top_k by mode; nullopt: none sent
    double presence_penalty = 0;
};
struct FormatDefaults {
    Sampling thinking, chat;
};

Rendered render(const Chat& chat);  // throws RenderError

// The constraint's output grammar (protocol 3, docs/ENGINE-JSONL.md § Grammars) with Qwen's <tool_call> blocks: every
// call reads back through qwen4_detector.py's _CALL_RE and _ARG_RE. Throws std::invalid_argument for an inconsistent
// constraint or a client string that is not valid UTF-8. A grammar over the protocol's limits is loosened (every
// schema becomes any JSON value); one still over them is returned as built, for the engine to refuse.
std::string output_grammar(const OutputConstraint& constraint);

const FormatDefaults& defaults();

// The function object the server built from a client tool ({name, description?, parameters?}); custom: a
// Responses custom tool. Returns the object the template renders (function unchanged for Qwen4).
ordered_json tool(ordered_json function, bool custom);

}  // namespace ttiom::chat
