# SPDX-License-Identifier: Apache-2.0

# Model-free MOE test kit (002-ENGINE/MOE/DEVICE): a MoeStep from a Model Directory at the caller's MoeShape and Host
# Form kind, the uniform Usage Profile writer, and MoeStep's hook phases called directly at any MoeShape
# (direct_call.hpp: moe_direct, qwen4_moe_mini), with zero DeepSeek dependencies.
add_library(ttiom_moe_direct STATIC
        direct_call.cpp
        direct_call.hpp
        moe_step_kit.cpp
        moe_step_kit.hpp
)

target_include_directories(ttiom_moe_direct
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

# ttiom_dense_test_support: device(), host_pack_map.hpp (via ttiom_test_main), doctest;
# ttiom_devexp_testkit: float_to_bf16 for the direct calls' device x.
target_link_libraries(ttiom_moe_direct
    PUBLIC
        libttiom
        ttiom_dense_test_support
    PRIVATE
        ttiom_devexp_testkit
)

# placement_test.hpp's ProfileFile (write_uniform_profile); its scratch_dir() is not used.
target_compile_definitions(ttiom_moe_direct PRIVATE TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch")

# DeepSeek's MOE test kit: DeepSeek's LayerStack opened on MoeStepKit (moe_stack.hpp), for moe_device and DeepSeek's
# model campaigns. Its headers include public headers only; src/models/deepseek/dense/testing.hpp stays private.
add_library(ttiom_moe_testkit STATIC
        moe_stack.cpp
        moe_stack.hpp
)

target_include_directories(ttiom_moe_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

# ttiom_deepseek_test_support: RefMoeHook (LayerForwardHook), and device(), the alloc and transients checks for users.
target_link_libraries(ttiom_moe_testkit
    PUBLIC
        ttiom_moe_direct
        ttiom_deepseek_test_support
)
