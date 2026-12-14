# SPDX-License-Identifier: Apache-2.0

# The chat tests' helpers (case files, parser streams, grammar checks, cache_break events and render check answers).
add_library(ttiom_chat_test_support STATIC
        break_event.cpp
        break_event.hpp
        case_json.cpp
        case_json.hpp
        cases.cpp
        cases.hpp
        grammar_check.cpp
        grammar_check.hpp
        parser_stream.cpp
        parser_stream.hpp
        render_check.cpp
        render_check.hpp
)

# The internal headers (src/chat/), ttiom_grammar's test vocabulary (test/grammar/vocab.hpp), and these helpers as
# "chat/<name>.hpp".
target_include_directories(ttiom_chat_test_support PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)

target_link_libraries(ttiom_chat_test_support
    PUBLIC
        ttiom_test_main
        ttiom_chat
        ttiom_grammar
)

target_compile_definitions(ttiom_chat_test_support
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

# Qwen4 chat tests (003-SERVER, 007-QWEN4-35B/QWEN-CHAT-FORMAT). They read the oracle cases in test/data/chat/ from
# the source tree and write nothing. ttiom_grammar is linked here only, to compile and match the output grammars.
add_executable(test_chat
        test_cache_cause.cpp
        test_cases.cpp
        test_client_json.cpp
        test_format.cpp
        test_grammar_oracle.cpp
        test_json_schema_grammar.cpp
        test_output_grammar.cpp
        test_output_parser.cpp
        test_parser_oracle.cpp
        test_python_json.cpp
        test_render.cpp
        test_render_cause.cpp
        test_schema_type.cpp
)

# The internal headers (src/chat/parts.hpp, python_json.hpp, cause_rules.hpp, schema_type.hpp) and ttiom_grammar's test
# vocabulary (test/grammar/vocab.hpp).
target_include_directories(test_chat PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)

target_link_libraries(test_chat
    PRIVATE
        ttiom_chat_test_support
        ttiom_test_main
        ttiom_chat
        ttiom_grammar
)

target_compile_definitions(test_chat
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_chat COMMAND test_chat LABEL host)
set_tests_properties(host_chat PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds

# Each encoding case's render through Qwen's codec on the shipped tokenizer (qwen4_tokenizer_fixture's header-only
# GGUF) against the encoder's ids; links libttiom for check_prompt and the codec. Reads only (< 5 s).
add_executable(test_chat_ids
        test_ids.cpp
)
target_include_directories(test_chat_ids PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)
target_link_libraries(test_chat_ids
    PRIVATE
        ttiom_chat_test_support
        ttiom_test_main
        libttiom
        ttiom_chat
)
target_compile_definitions(test_chat_ids
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_QWEN4_TOKENIZER_GGUF="${TTIOM_QWEN4_TOKENIZER_GGUF}"
)
ttiom_add_test(NAME host_chat_ids COMMAND test_chat_ids LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
set_tests_properties(host_chat_ids PROPERTIES FIXTURES_REQUIRED qwen4_tokenizer_fixture)
