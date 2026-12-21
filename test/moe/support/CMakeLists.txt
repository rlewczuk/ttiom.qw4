# SPDX-License-Identifier: Apache-2.0

# Model-free MOE test kit (002-ENGINE/MOE/DEVICE): a MoeStep from a Model Directory at the caller's MoeShape and Host
# Form kind, the uniform Usage Profile writer, MoeStep's hook phases called directly at any MoeShape
# (direct_call.hpp: qwen4_moe_mini), and the shared mini-GGUF device rig (mini_moe_rig.hpp: moe_slot_map_device,
# moe_fast_path_device).
add_library(ttiom_moe_direct STATIC
        direct_call.cpp
        direct_call.hpp
        mini_moe_rig.cpp
        mini_moe_rig.hpp
        moe_step_kit.cpp
        moe_step_kit.hpp
)

target_include_directories(ttiom_moe_direct
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

# ttiom_dense_test_support: device(), doctest;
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
