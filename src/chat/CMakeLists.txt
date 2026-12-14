# SPDX-License-Identifier: Apache-2.0

# The chat side of the OpenAI-compatible server (003-SERVER): Qwen4 template rendering, output grammar, incremental
# output parser, and cache-cause classifiers. Host only, linking nothing but ttiom_protocol and nlohmann json.
add_library(ttiom_chat STATIC
        cache_cause.cpp
        cause_rules.cpp
        cause_rules.hpp
        client_json.cpp
        format.cpp
        grammar_writer.cpp
        grammar_writer.hpp
        json_schema_grammar.cpp
        json_schema_grammar.hpp
        output_grammar.cpp
        output_parser.cpp
        parts.cpp
        parts.hpp
        python_json.cpp
        python_json.hpp
        python_space.cpp
        python_space.hpp
        schema_type.cpp
        schema_type.hpp
        template.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/cache_cause.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/chat.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/client_json.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/format.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/output_constraint.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/output_parser.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/start.hpp
)

target_include_directories(ttiom_chat
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_chat
    PUBLIC
        ttiom_protocol
        nlohmann_json::nlohmann_json
)
