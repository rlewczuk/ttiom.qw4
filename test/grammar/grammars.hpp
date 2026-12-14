// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

// Hand-written test grammars (not GRAMMAR-BUILD's output).
namespace ttiom::test::grammar {

// The tool-call block after free text.
inline const std::string call_rules =
    "calls ::= \"\\n\\n<\" <\"｜CALL｜\"> \" calls>\\n\" call+ \"</\" <\"｜CALL｜\"> \" calls>\"\n"
    "call  ::= \"<\" <\"｜CALL｜\"> \"invoke name=\\\"\" [a-z_]+ \"\\\">\" [^<]* \"</\" <\"｜CALL｜\"> "
    "\"invoke>\\n\"\n";

// Free text, then optionally the tool-call block, then the end.
inline const std::string call_grammar = "root ::= .* calls?\n" + call_rules;
// The same after reasoning up to </think>.
inline const std::string reasoning_call_grammar = "root ::= .* <\"</think>\"> .* calls?\n" + call_rules;

// JSON with nested objects, arrays, strings with escapes and numbers.
inline const std::string json_grammar =
    "root   ::= ws? value ws?\n"
    "value  ::= object | array | string | number | \"true\" | \"false\" | \"null\"\n"
    "object ::= \"{\" ws? ( member ( ws? \",\" ws? member )* )? ws? \"}\"\n"
    "member ::= string ws? \":\" ws? value\n"
    "array  ::= \"[\" ws? ( value ( ws? \",\" ws? value )* )? ws? \"]\"\n"
    "string ::= \"\\\"\" ( [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" hex hex hex hex ) )* \"\\\"\"\n"
    "number ::= \"-\"? ( \"0\" | [1-9] [0-9]* ) ( \".\" [0-9]+ )? ( [eE] [-+]? [0-9]+ )?\n"
    "hex    ::= [0-9a-fA-F]\n"
    "ws     ::= [ \\t\\n]+\n";

// Specials between bytes.
inline const std::string specials_grammar = "root ::= ( <\"</think>\"> | \"x\" [0-9]* )+ ( <\"｜CALL｜\"> [a-c]* )?\n";

}  // namespace ttiom::test::grammar
