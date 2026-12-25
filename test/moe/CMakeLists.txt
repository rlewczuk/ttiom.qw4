# SPDX-License-Identifier: Apache-2.0

add_subdirectory(support)

# MOE's host tests (002-ENGINE/MOE/STEP): MoeStep over fakes of its seams (src/moe/testing.hpp).
add_executable(test_moe_step_host
        fakes.cpp
        fakes.hpp
        test_moe_copies.cpp
        test_moe_drafter.cpp
        test_moe_fast_path.cpp
        test_moe_pick_accounting.cpp
        test_moe_miss.cpp
        test_moe_skip.cpp
        test_moe_skip_step.cpp
        test_moe_slot_map.cpp
        test_moe_step_host.cpp
        test_moe_stream.cpp
        test_moe_sweep.cpp
        test_moe_waves.cpp
)

# src/moe/testing.hpp and its seams.
target_include_directories(test_moe_step_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_step_host
    PRIVATE
        ttiom_test_main
        libttiom
)

# placement_test.hpp's ProfileFile; its scratch_dir() is not used.
target_compile_definitions(test_moe_step_host PRIVATE TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch")

ttiom_add_test(NAME moe_step_host COMMAND test_moe_step_host LABEL host)

# MoeStep's waves over test/host's synthetic records (a Host Cache region of ≤ 8
# slots, lock off; nothing written): all resident, all Offline in waves, lingering hits, 3 arrival orders, bit for bit;
# and PREFILL-STREAM's chunk steps on both forms' kernels (Mxfp4Records' 0.6 GB too: 2.6 GB of RAM in all), bits,
# reads and counts. 2.1 s (load ≈ 13, 2026-11-23). Exits 77 on a CPU without either kernel's instruction sets; a mark
# never set would hang the job.
add_executable(test_moe_waves_kernel
        fakes.cpp
        fakes.hpp
        test_moe_stream_kernel.cpp
        test_moe_waves_kernel.cpp
        waves_kernel_main.cpp
)
target_include_directories(test_moe_waves_kernel
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_moe_waves_kernel
    PRIVATE
        ttiom_host_records
        ttiom_test_main
        libttiom
)
target_compile_definitions(test_moe_waves_kernel PRIVATE TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch")
ttiom_add_test(NAME moe_waves_kernel COMMAND test_moe_waves_kernel LABEL host TIMEOUT 60)

# SLOT-MAP device test: verifies real MoeStep slot_map [41, 256] UINT16 ROW_MAJOR DRAM, eligibility [41] UINT32
# ROW_MAJOR DRAM, single-row Promotion/Eviction updates, Drafter row 40 identity, and fast_layers telemetry on a
# ~1.2 MiB synthetic 2-layer x 16-expert MXFP4 GGUF.
add_executable(test_moe_slot_map_device
        test_moe_slot_map_device.cpp
)
target_include_directories(test_moe_slot_map_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/engine/support
)
target_link_libraries(test_moe_slot_map_device
    PRIVATE
        ttiom_moe_direct
)
ttiom_add_test(NAME moe_slot_map_device COMMAND test_moe_slot_map_device LABEL device)

# FAST-PATH device test: picks_out allocation, fast_path_bindings gating, route_topk parity through the bindings,
# CompactStage invalidation and cold-staging clearing on a ~1.2 MiB synthetic 2-layer x 16-expert MXFP4 GGUF
# (writes < 8 MiB, target <= 10 s).
add_executable(test_moe_fast_path_device
        test_moe_fast_path_device.cpp
)
target_include_directories(test_moe_fast_path_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/engine/support
)
target_link_libraries(test_moe_fast_path_device
    PRIVATE
        ttiom_moe_direct
)
ttiom_add_test(NAME moe_fast_path_device COMMAND test_moe_fast_path_device LABEL device)

# PICK-ACCOUNTING device test: real non-blocking picks_out D2H, unlanded wait_device, counters/Usage Profile/trace
# parity and idempotent drains on the mini-GGUF rig (writes < 8 MiB, target <= 10 s).
add_executable(test_moe_pick_accounting_device
        test_moe_pick_accounting_device.cpp
)
target_include_directories(test_moe_pick_accounting_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/engine/support
)
target_link_libraries(test_moe_pick_accounting_device
    PRIVATE
        ttiom_moe_direct
)
ttiom_add_test(NAME moe_pick_accounting_device COMMAND test_moe_pick_accounting_device LABEL device)

# CARD-MOE-FUSE device test: synthetic TTIOM_BFP4_B Card File (2 Backbone + blk.2 Drafter, 40 experts, ~3.3 MiB)
# running real MoeStep (fused_experts=true, fast_path=true, L1 WIDTH_SHARDED handoff) across Fast-path B_L v1,
# fused AB_L, Verify Window (M_live=4, AB_Lv3), and Drafter D_B v1 (writes < 8 MiB, target <= 10 s).
add_executable(test_moe_card_fuse_device
        test_moe_card_fuse_device.cpp
)
target_include_directories(test_moe_card_fuse_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/engine/support
)
target_link_libraries(test_moe_card_fuse_device
    PRIVATE
        ttiom_moe_direct
)
ttiom_add_test(NAME moe_card_fuse_device COMMAND test_moe_card_fuse_device LABEL device)
