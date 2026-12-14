// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>
#include <vector>

// Internal marker reads for the cause classifiers (cache_cause.cpp) on Qwen4's render: the template's special tokens,
// effort turn, <think>, and the <function=…> and <parameter=…> texts of a call body.
namespace ttiom::chat::detail {

// The template's special texts: <|endoftext|> <|im_end|> <|im_start|> <think> </think> <tool_call> </tool_call>.
const std::vector<std::string_view>& special_tokens();

// B is in the effort line: system_edited effort.
bool effort_line(std::string_view before);

// B is inside reasoning on the old side, a "generated" segment.
bool in_reasoning(std::string_view before, std::string_view old_after);

// B is inside one argument value whose two sides parse as equal JSON.
bool args_equal(std::string_view before, std::string_view old_after, std::string_view new_after);

// B is inside one call whose two sides have the same arguments and values (more than one), in another order.
bool args_reordered(std::string_view before, std::string_view old_after, std::string_view new_after);

// The name of the argument whose element holds the end of before; "" when none (RenderSegment::argument).
std::string open_argument(std::string_view before);

}  // namespace ttiom::chat::detail
