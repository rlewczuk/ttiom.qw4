# SPDX-License-Identifier: Apache-2.0

# Engram's host tests.

# engram_ple_gguf_host: direct GGUF PLE HashPolicy, RowReader, Lookup, and EngramStage on synthetic GgufSet fixtures.
add_executable(test_engram_ple_gguf
        test_ple_gguf_host.cpp
        ${PROJECT_SOURCE_DIR}/test/host/alloc_hook.cpp
)

target_link_libraries(test_engram_ple_gguf
    PRIVATE
        ttiom_test_main
        libttiom
)

target_include_directories(test_engram_ple_gguf
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test
)

ttiom_add_test(NAME engram_ple_gguf_host COMMAND test_engram_ple_gguf LABEL host)

# engram_lookup_host: hashing, row reads, Lookup, and dequantization on a synthetic portable GGUF.
# alloc_hook.cpp replaces the global operator new to count allocations (HOSTEXP's hook).
add_executable(test_engram_lookup
        test_lookup_host.cpp
        ${PROJECT_SOURCE_DIR}/test/host/alloc_hook.cpp
)

target_link_libraries(test_engram_lookup
    PRIVATE
        ttiom_test_main
        libttiom
)

target_include_directories(test_engram_lookup
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

ttiom_add_test(NAME engram_lookup_host COMMAND test_engram_lookup LABEL host)
