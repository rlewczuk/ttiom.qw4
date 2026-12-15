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

# test/CMakeLists.txt finds uv only after this directory; the loader fixtures need it.
find_program(UV_EXECUTABLE uv)

# engram_lookup_host: hashing, row reads, Lookup, and dequantization on the loader's synthetic Engram File.
if(UV_EXECUTABLE)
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
  )

  target_compile_definitions(test_engram_lookup
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )

  ttiom_add_test(NAME engram_lookup_host COMMAND test_engram_lookup LABEL host)
  set_tests_properties(engram_lookup_host PROPERTIES FIXTURES_REQUIRED loader_fixtures)
else()
  message(STATUS "uv not found: engram_lookup_host is not registered")
endif()
