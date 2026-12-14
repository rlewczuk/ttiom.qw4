// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fake-engine script pieces shared by the server's tests: the --set of an inline script, and Qwen4's <tool_call>
// tool calls as the tokenizer splits them.

#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::test::server {

using nlohmann::json;

inline std::string script(const json& s) { return "fake.script=" + s.dump(); }

// Qwen4's flagged tool-call delimiters and EOS token.
inline const json TOOL_CALL_OPEN = {{"special", "<tool_call>"}};
inline const json TOOL_CALL_CLOSE = {{"special", "</tool_call>"}};
inline const json EOS = {{"special", "<|im_end|>"}};
inline json cat(std::initializer_list<json> parts) {
    json out = json::array();
    for (const json& x : parts) {
        for (const json& t : x) {
            out.push_back(t);
        }
    }
    return out;
}
inline json open_calls() { return json::array(); }
inline json close_calls() { return json::array(); }
// One <tool_call> block with parameters in the given order (a name may repeat).
inline json call(const std::string& name, const std::vector<std::pair<std::string, std::string>>& params) {
    json out = json::array({TOOL_CALL_OPEN, "\n<function=" + name + ">\n"});
    for (const auto& [param, value] : params) {
        out.push_back("<parameter=" + param + ">\n");
        out.push_back(value);
        out.push_back("\n</parameter>\n");
    }
    out.push_back("</function>\n");
    out.push_back(TOOL_CALL_CLOSE);
    return out;
}
inline json call(const std::string& name, const std::string& param, const std::string& value) {
    return call(name, {{param, value}});
}

}  // namespace ttiom::test::server
