# SPDX-License-Identifier: Apache-2.0

# The Expert Cache's tests (002-ENGINE/CACHE). cache_fixtures and cache_fixtures_wide write
# synthetic portable qwen4exp MXFP4 GGUF fixtures (model.gguf) with test/cache/make_fixtures.py.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the cache tests are not registered")
  return()
endif()

# OUTPUT: ~25.5 MiB portable qwen4exp MXFP4 GGUF (4 layers x 32 experts, 69,632 B = 1 kUnit per matrix),
# a generated input in the machine-wide cache (docs/TESTING_MANUAL.md § Test disk writes), written again
# only when the generator or ttiom's Python change.
set(fixtures ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
set(cache_fixture_gen ${CMAKE_CURRENT_SOURCE_DIR}/make_fixtures.py)
ttiom_add_test(NAME cache_fixtures
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/cache/make_fixtures.py ${fixtures}
                       --layers 4 --experts 32 --hidden 512 --intermediate 256
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures} INPUTS ${cache_fixture_gen} ${TTIOM_PYTHON_INPUTS})
set_tests_properties(cache_fixtures PROPERTIES FIXTURES_SETUP cache_fixtures)
# The wide fixture: 3 layers x 4 experts whose matrices are 256 pages (4 Promotion units of 69,632 B), for the
# several-parts cases. OUTPUT: ~9.6 MiB portable qwen4exp MXFP4 GGUF, a generated input like the above.
set(fixtures_wide ${CMAKE_CURRENT_BINARY_DIR}/fixtures-wide)
ttiom_add_test(NAME cache_fixtures_wide
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/cache/make_fixtures.py
                       ${fixtures_wide} --layers 3 --experts 4 --hidden 1024 --intermediate 512
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures_wide} INPUTS ${cache_fixture_gen} ${TTIOM_PYTHON_INPUTS})
set_tests_properties(cache_fixtures_wide PROPERTIES FIXTURES_SETUP cache_fixtures_wide)

add_executable(test_cache
        cache_test.hpp
        test_bfp8_coded.cpp
        test_cache.cpp
        test_cache_card.cpp
        test_cache_copy.cpp
        test_cache_device.cpp
        test_cache_gguf.cpp
        test_cache_parts.cpp
        test_cache_perf.cpp
        test_cache_upload.cpp
        test_mxfp4_coded.cpp
)

target_link_libraries(test_cache
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_placement
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# placement_test.hpp: the Usage Profile writer; src/: cache/pipeline.hpp, for the staging ring's allocated bytes.
target_include_directories(test_cache PRIVATE ${PROJECT_SOURCE_DIR}/test/placement ${PROJECT_SOURCE_DIR}/src)

target_compile_definitions(test_cache
    PRIVATE
        TTIOM_CACHE_FIXTURES="${fixtures}"
        TTIOM_CACHE_FIXTURES_WIDE="${fixtures_wide}"
        TTIOM_LOADER_FIXTURES="${CMAKE_BINARY_DIR}/test/loader/fixtures"
        TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch"
        TTIOM_RTN_DATA_DIR="${PROJECT_SOURCE_DIR}/test/data/rtn"
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
)

ttiom_add_test(NAME host_cache COMMAND test_cache --test-suite=host LABEL host)
set_tests_properties(host_cache PROPERTIES FIXTURES_REQUIRED "cache_fixtures;cache_fixtures_wide;loader_fixtures")
# The 1 ms p99 bound is checked only in a release build without sanitizers, with factor 1.
ttiom_add_test(NAME host_cache_perf COMMAND test_cache --test-suite=perf LABEL host)
set_tests_properties(host_cache_perf PROPERTIES FIXTURES_REQUIRED cache_fixtures RUN_SERIAL TRUE)  # alone under -j
ttiom_add_test(NAME device_cache COMMAND test_cache --test-suite=device LABEL device)
set_tests_properties(device_cache PROPERTIES FIXTURES_REQUIRED cache_fixtures)
ttiom_add_test(NAME device_cache_card COMMAND test_cache --test-suite=card_device LABEL device)
set_tests_properties(device_cache_card PROPERTIES FIXTURES_REQUIRED loader_fixtures)
# Two processes, one after the other, each open the device once (~1 s each).
ttiom_add_test(NAME device_cache_repeat COMMAND test_cache --test-suite=repeat LABEL device)
set_tests_properties(device_cache_repeat PROPERTIES FIXTURES_REQUIRED cache_fixtures)

# Micro-benchmark for Promotion staging converters (built, not registered as a ctest).
add_executable(cache_promote_bench promote_bench.cpp)
target_link_libraries(cache_promote_bench PRIVATE libttiom)
target_include_directories(cache_promote_bench PRIVATE ${PROJECT_SOURCE_DIR}/src)
