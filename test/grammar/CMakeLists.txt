# SPDX-License-Identifier: Apache-2.0

# ttiom_grammar's tests (003-SERVER/CONSTRAINED-DECODING/GRAMMAR). libttiom only for the tokenizer suite's
# Tokenizer and gguf::Reader.
add_executable(test_grammar
        check.hpp
        grammars.hpp
        qwen4_vocab.hpp
        test_ambiguity.cpp
        test_compile.cpp
        test_language.cpp
        test_mask.cpp
        test_threads.cpp
        test_time_bound.cpp
        test_tokenizer.cpp
        test_utf8.cpp
        test_vocabulary.cpp
        vocab.hpp
)

target_link_libraries(test_grammar
    PRIVATE
        ttiom_test_main
        ttiom_grammar
        libttiom
)

target_compile_definitions(test_grammar
    PRIVATE
        TTIOM_QWEN4_TOKENIZER_GGUF="${TTIOM_QWEN4_TOKENIZER_GGUF}"
)

ttiom_add_test(NAME host_grammar COMMAND test_grammar --test-suite-exclude=tokenizer LABEL host)
set_tests_properties(host_grammar PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds
# On Qwen4's vocabulary (qwen4_tokenizer_fixture's GGUF): the real trie and the mask costs.
if(UV_EXECUTABLE)
  ttiom_add_test(NAME host_grammar_tokenizer COMMAND test_grammar --test-suite=tokenizer
                 LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
  set_tests_properties(host_grammar_tokenizer PROPERTIES FIXTURES_REQUIRED qwen4_tokenizer_fixture)
endif()
