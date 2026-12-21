# SPDX-License-Identifier: Apache-2.0

# doctest's main with its per-case times (test_times.hpp), ttiom::test::require_path and the header-only REF dump reader
# (ref_dump.hpp, which needs nlohmann json), for every C++ test executable.
find_package(nlohmann_json 3 CONFIG REQUIRED)

add_library(ttiom_test_main STATIC
        main.cpp
        test_paths.cpp
        test_paths.hpp
        require_dir_listener.hpp
        test_times.hpp
        time_bound.hpp
        ref_dump.hpp
)

target_include_directories(ttiom_test_main
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_test_main
    PUBLIC
        doctest::doctest
        nlohmann_json::nlohmann_json
)

# Independent raw-block Q8_0 matmul oracle (OP-Q8-CODE-MATMUL and sibling fused-op tests). Host code only.
add_library(ttiom_q8_test_support STATIC
        q8_reference.hpp
        q8_reference.cpp
)

target_include_directories(ttiom_q8_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(ttiom_q8_test_support
    PRIVATE
        -ffp-contract=off
)

# The device health probe the test guard runs before a device entry that follows a failed one
# (cmake/ttiom-test-guard.sh, --probe). UMD only, so it needs no tt-metal open.
find_package(fmt CONFIG REQUIRED)  # umd's own dependency, which its package config does not find
find_package(umd CONFIG REQUIRED)
add_executable(ttiom_device_probe device_probe.cpp)
target_link_libraries(ttiom_device_probe PRIVATE umd::tt-umd)
ttiom_add_test(NAME device_probe COMMAND ttiom_device_probe LABEL device)

add_subdirectory(dense)
add_subdirectory(model)
add_subdirectory(devexp)
