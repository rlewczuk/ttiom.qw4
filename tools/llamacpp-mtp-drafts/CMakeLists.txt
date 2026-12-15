# SPDX-License-Identifier: Apache-2.0
# Standalone CMake project for the llama.cpp draft-mtp cross-check harness.
# Built out-of-tree on `beha` against its CUDA llama.cpp build; NOT included in
# ttiom's root CMakeLists.txt, Quickcheck, or CI.

cmake_minimum_required(VERSION 3.20)
project(llamacpp-mtp-drafts LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_SRC_DIR "" CACHE PATH "Path to llama.cpp source tree")
set(LLAMA_BUILD_DIR "" CACHE PATH "Path to llama.cpp CUDA build directory")
set(LLAMA_COMMIT_OVERRIDE "" CACHE STRING "Fallback llama.cpp commit SHA when build-info reports unknown")

if(NOT LLAMA_SRC_DIR OR NOT EXISTS "${LLAMA_SRC_DIR}/include/llama.h")
    message(FATAL_ERROR "Set -DLLAMA_SRC_DIR=<path to llama.cpp source>")
endif()
if(NOT LLAMA_BUILD_DIR OR NOT EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.so")
    message(FATAL_ERROR "Set -DLLAMA_BUILD_DIR=<path to llama.cpp build with bin/libllama.so>")
endif()

add_executable(llamacpp-mtp-drafts main.cpp)

target_include_directories(llamacpp-mtp-drafts PRIVATE
    "${LLAMA_SRC_DIR}/include"
    "${LLAMA_SRC_DIR}/common"
    "${LLAMA_SRC_DIR}/ggml/include"
    "${LLAMA_SRC_DIR}/vendor"
)

target_link_directories(llamacpp-mtp-drafts PRIVATE "${LLAMA_BUILD_DIR}/bin")
target_link_libraries(llamacpp-mtp-drafts PRIVATE
    llama-common
    llama
    ggml
    ggml-base
)

set_target_properties(llamacpp-mtp-drafts PROPERTIES
    BUILD_RPATH "${LLAMA_BUILD_DIR}/bin"
    INSTALL_RPATH "${LLAMA_BUILD_DIR}/bin"
)

if(LLAMA_COMMIT_OVERRIDE)
    target_compile_definitions(llamacpp-mtp-drafts PRIVATE
        LLAMA_COMMIT_OVERRIDE="${LLAMA_COMMIT_OVERRIDE}"
    )
endif()
