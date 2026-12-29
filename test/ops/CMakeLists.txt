# SPDX-License-Identifier: Apache-2.0

# The tests of ttiom's own device ops.

add_executable(test_ops_row_write
        test_row_write.cpp
)

target_link_libraries(test_ops_row_write
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_row_write_device COMMAND test_ops_row_write LABEL device TIMEOUT 450)

add_executable(test_ops_tile_row_write
        test_tile_row_write.cpp
)

target_link_libraries(test_ops_tile_row_write
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_tile_row_write_device COMMAND test_ops_tile_row_write LABEL device TIMEOUT 450)

add_executable(test_ops_tile_row_read
        test_tile_row_read.cpp
)

target_include_directories(test_ops_tile_row_read
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_tile_row_read
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_tile_row_read_device COMMAND test_ops_tile_row_read LABEL device TIMEOUT 450)

add_executable(test_ops_untilize_row_scatter
        test_untilize_row_scatter.cpp
)

target_include_directories(test_ops_untilize_row_scatter
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_untilize_row_scatter
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_untilize_row_scatter_device COMMAND test_ops_untilize_row_scatter LABEL device TIMEOUT 450)

add_executable(test_ops_hc_post
        test_hc_post.cpp
        hc_reference.cpp
)

target_include_directories(test_ops_hc_post
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_hc_post
    PRIVATE
        ttiom_dense_test_support
)

# scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^dense_op_hc_post_long$'
# Opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time). ~1.8 s quiet with a warm kernel cache
# (load 2.5), ~6 s with the kernels compiled; writes 0.5 MiB (0.1 by the cases, 0.4 tt-metal's logs). TIMEOUT 180 so
# that a hang holds the device for minutes, not the long default's 1.5 hours.
ttiom_add_test(NAME dense_op_hc_post_long COMMAND test_ops_hc_post LABEL long TIMEOUT 180 LOCKS device)

add_executable(test_ops_hc_pre
        test_hc_pre.cpp
        hc_reference.cpp
)

target_include_directories(test_ops_hc_pre
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_hc_pre
    PRIVATE
        ttiom_dense_test_support
)

# scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^dense_op_hc_pre_long$'
# Opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time). 1.6 s quiet with a warm kernel cache
# (load 1.3, io 1.9); writes 0.1 MiB, tt-metal's logs 0.1 MiB. TIMEOUT 180 so that a hang holds the device for
# minutes, not the long default's 1.5 hours. The mock: case (a compile check without the device) is left out.
ttiom_add_test(NAME dense_op_hc_pre_long COMMAND test_ops_hc_pre --test-case-exclude=mock*
               LABEL long TIMEOUT 180 LOCKS device)

add_executable(test_ops_block_norm
        test_block_norm.cpp
)

target_include_directories(test_ops_block_norm
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_block_norm
    PRIVATE
        ttiom_dense_test_support
)

# The W partition and the reducer order on several grids, host only.
ttiom_add_test(NAME dense_op_block_norm_host COMMAND test_ops_block_norm --test-case=partition* LABEL host)
# The default device case: groups, a zero-centred weight, bf16 and fp32 out at R = 32, W = 8192, G = 2048 against
# fp64, on random inputs (no model files). 0.9 s with the kernels compiled (load 19, io 18; 15 s at load 118 just after
# a device reset); writes 0.1 MiB of tt-metal's logs and its kernel cache on a cold compile.
ttiom_add_test(NAME dense_op_block_norm_device COMMAND test_ops_block_norm --test-case=group:* LABEL device TIMEOUT 90)
# The device cases, opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time): synthetic random inputs
# and the groups' cases (among them every finite bf16 zero-centred weight); the largest upload is R = 8,192's 168 MB
# (three launches). The mock: case and the default group: case are left out.
#   scripts/device-run --device --ram --timeout 450 -- ctest --test-dir build -R '^dense_op_block_norm_long$'
ttiom_add_test(NAME dense_op_block_norm_long COMMAND test_ops_block_norm --test-case-exclude=partition*,mock*,group:*
               LABEL long TIMEOUT 180 LOCKS device)

# mxfp4_matmul (004-IQUANTS/OP-MXFP4-MATMUL): the host decode against the fixture oracle (test/ops/mxfp4_fixture.py),
# the host planning, and the op on the device.
if(UV_EXECUTABLE)
    add_executable(test_ops_mxfp4_matmul
            test_mxfp4_matmul.cpp
    )

    set(mxfp4_inputs ${CMAKE_CURRENT_BINARY_DIR}/mxfp4_inputs)  # = TTIOM_MXFP4_INPUTS
    target_compile_definitions(test_ops_mxfp4_matmul
        PRIVATE
            TTIOM_MXFP4_INPUTS="${mxfp4_inputs}"
    )

    target_include_directories(test_ops_mxfp4_matmul
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    target_link_libraries(test_ops_mxfp4_matmul
        PRIVATE
            ttiom_dense_test_support
            ttiom_devexp_testkit
    )

    # OUTPUT: 0.2 MiB in the generated-input cache, < 1 s once per machine.
    ttiom_add_test(NAME mxfp4_fixture
                   COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/ops/mxfp4_fixture.py
                           --output ${mxfp4_inputs}
                   LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                   OUTPUT ${mxfp4_inputs}
                   INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_fixture.py ${TTIOM_PYTHON_INPUTS})
    set_tests_properties(mxfp4_fixture PROPERTIES FIXTURES_SETUP mxfp4_inputs)
    # The oracle uses no BLAS: numpy's import would start one spinning OpenBLAS thread per core, ~2 s of CPU.
    set_property(TEST mxfp4_fixture APPEND PROPERTY ENVIRONMENT_MODIFICATION OPENBLAS_NUM_THREADS=set:1)

    # < 1 s, writes nothing.
    ttiom_add_test(NAME op_mxfp4_matmul_host COMMAND test_ops_mxfp4_matmul --test-suite=host LABEL host)
    set_tests_properties(op_mxfp4_matmul_host PROPERTIES FIXTURES_REQUIRED mxfp4_inputs)
    # ~3 s with a warm kernel cache, each case <= 0.8 s (load 29-32, io full avg60 54-56); writes 0.1 MiB, tt-metal's
    # logs 0.8 MiB. TIMEOUT 180 so that a hang holds the device for minutes.
    ttiom_add_test(NAME op_mxfp4_matmul_device COMMAND test_ops_mxfp4_matmul --test-suite=device LABEL device
                   TIMEOUT 180)
    set_tests_properties(op_mxfp4_matmul_device PROPERTIES FIXTURES_REQUIRED mxfp4_inputs)
else()
    message(STATUS "uv not found: the mxfp4_matmul fixture and its host tests are not registered")
endif()

# gdn_step (007-QWEN4-35B/OP-GDN-STEP): the part table's rules and the fp64 reference (gdn_reference) against HF's
# own functions run in float64 (test/ops/gdn_step_fixture.py).
if(UV_EXECUTABLE)
    add_executable(test_ops_gdn_step
            gdn_reference.cpp
            test_gdn_step.cpp
    )

    set(gdn_inputs ${CMAKE_CURRENT_BINARY_DIR}/gdn_inputs)  # = TTIOM_GDN_INPUTS
    target_compile_definitions(test_ops_gdn_step
        PRIVATE
            TTIOM_GDN_INPUTS="${gdn_inputs}"
    )

    target_include_directories(test_ops_gdn_step
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    target_link_libraries(test_ops_gdn_step
        PRIVATE
            ttiom_dense_test_support
    )

    # OUTPUT: 5.2 MiB in the generated-input cache, ~1 s once per machine.
    ttiom_add_test(NAME gdn_step_fixture
                   COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/ops/gdn_step_fixture.py
                           --output ${gdn_inputs}
                   LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                   OUTPUT ${gdn_inputs}
                   INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/gdn_step_fixture.py ${TTIOM_PYTHON_INPUTS})
    set_tests_properties(gdn_step_fixture PROPERTIES FIXTURES_SETUP gdn_inputs)
    # numpy's import would start one spinning OpenBLAS thread per core.
    set_property(TEST gdn_step_fixture APPEND PROPERTY ENVIRONMENT_MODIFICATION OPENBLAS_NUM_THREADS=set:1)

    # < 1 s, writes nothing.
    ttiom_add_test(NAME op_gdn_step_host COMMAND test_ops_gdn_step --test-suite=host LABEL host)
    set_tests_properties(op_gdn_step_host PROPERTIES FIXTURES_REQUIRED gdn_inputs)
    # 13.3 s warm, each case <= 1.5 s (2026-12-23, ttb1, load 1.31 -> 1.40, io full avg60 0.02 -> 0.01; reduced from
    # 25.9 s by slicing only inspected state sets on device instead of reading 64 MiB, reusing pre-tilized host state
    # tensors, caching FoldFixture, and trimming redundant 32-row fold sweeps on gates-only/norm-only). Writes 0.1 MiB,
    # tt-metal's logs 2.7 MiB. TIMEOUT 180 so that a hang holds the device for minutes.
    ttiom_add_test(NAME op_gdn_step_device COMMAND test_ops_gdn_step --test-suite=device LABEL device TIMEOUT 180)
    set_tests_properties(op_gdn_step_device PROPERTIES FIXTURES_REQUIRED gdn_inputs)
    # Opt-in: 4,096 rows of one Session against gdn_reference (fp64) per decay class, and 32 Sessions of 64 one-row
    # steps bitwise against each Session alone. 12.9 s warm (2026-12-05, load 1.2 -> 1.1, io full avg60 0.0; the
    # fp64 reference of the 4,096 rows dominates; RSS 0.6 GB); writes 0.1 MiB, tt-metal's logs 0.1 MiB. TIMEOUT 90 so
    # that a hang holds the device for minutes, not the long default's 1.5 hours.
    #   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^op_gdn_step_long$'
    ttiom_add_test(NAME op_gdn_step_long COMMAND test_ops_gdn_step --test-suite=long LABEL long TIMEOUT 90
                   LOCKS device)
else()
    message(STATUS "uv not found: the gdn_step fixture and its host tests are not registered")
endif()

# bfp4_slot_matmul (015-QW4-PERF/CARD-FORMAT/OP-BFP4-SLOT-MATMUL): host packer and native Bfp4_b slot matmul.
add_executable(test_ops_bfp4_slot_matmul
        test_bfp4_slot_matmul.cpp
)

target_include_directories(test_ops_bfp4_slot_matmul
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_bfp4_slot_matmul
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_bfp4_slot_matmul_host COMMAND test_ops_bfp4_slot_matmul --test-suite=host LABEL host)
# Native Bfp4_b slot-indexed expert matmul device tests: Qwen4 gate/down accuracy & fidelity, scan/grouped/multi-K,
# cross-mode parity, trace replay, zero-alloc, and validation. TIMEOUT 180 so that a hang holds the device for minutes.
ttiom_add_test(NAME op_bfp4_slot_matmul_device COMMAND test_ops_bfp4_slot_matmul --test-suite=device LABEL device
               TIMEOUT 180)

# bfp8_slot_matmul (007-QWEN4-35B/OP-BFP8-SLOT-MATMUL): the BFP8_b page decode on hand-built bytes, the K block, and
# the op on the device; no Python fixture.
add_executable(test_ops_bfp8_slot_matmul
        test_bfp8_slot_matmul.cpp
)

target_include_directories(test_ops_bfp8_slot_matmul
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_bfp8_slot_matmul
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_bfp8_slot_matmul_host COMMAND test_ops_bfp8_slot_matmul --test-suite=host LABEL host)
# 8.6 s with its kernels compiled in the run, each case <= 2.1 s (2026-12-05, load 5.6-3.5, io full avg60 2.4-2.9);
# writes 0.3 MiB, tt-metal's logs 1.3 MiB, its kernel cache 45 MiB when cold. TIMEOUT 180 so that a hang holds the
# device for minutes.
ttiom_add_test(NAME op_bfp8_slot_matmul_device COMMAND test_ops_bfp8_slot_matmul --test-suite=device LABEL device
               TIMEOUT 180)

# qsa_attention (007-QWEN4-35B/OP-QSA-ATTENTION): its host partition, the fp64 reference and list builder, and the op on
# the device; no Python fixture.
add_executable(test_ops_qsa_attention
        test_qsa_attention.cpp
        qsa_attention_reference.cpp
)

target_include_directories(test_ops_qsa_attention
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_attention
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_attention_host COMMAND test_ops_qsa_attention --test-suite=host LABEL host)
# 3 s with its kernels compiled in the run, each case <= 0.7 s (2026-12-05, load 19-28, io full avg60 1.5-1.1); writes
# 0.2 MiB, tt-metal's logs 0.4 MiB, its kernel cache 5 MiB when cold. TIMEOUT 180 so that a hang holds the device for
# minutes.
ttiom_add_test(NAME op_qsa_attention_device COMMAND test_ops_qsa_attention --test-suite=device LABEL device
               TIMEOUT 180)
# scripts/device-run --device --timeout 450 -- build/test/ops/test_ops_qsa_attention --test-suite=long
# 2026-12-06: 55 s with its kernels compiled in the run (an empty kernel cache), 28-34 s warm, each from load 6-8
# (io full avg60 < 1) rising to 31-41 under its own threaded fp64 references; peak RSS 4.7 GB; writes 1.6 MiB,
# tt-metal's logs 8.2 MiB, its kernel cache 266 MiB when empty (firmware included): under 64 MiB without the kernel
# cache. The prefill case takes 6-14 s (its two fp64 references, ~34 G multiply-adds each), the staged / fallback /
# unstaged case about 4-6 s, the staged repeat and replay, L1 tensors, caller's L1 buffer and L = 45,000 cases about 1-1.7 s each (2026-12-06,
# Round 3: 32 s warm at load 21-32).
ttiom_add_test(NAME op_qsa_attention_long COMMAND test_ops_qsa_attention --test-suite=long LABEL long TIMEOUT 300
               LOCKS device)

# qsa_index_list (007-QWEN4-35B/OP-QSA-INDEX-LIST): the deal and the chunk bounds on several grids and widths, host
# only; the op on the device against the host reference of its formula.
add_executable(test_ops_qsa_index_list
        test_qsa_index_list.cpp
        qsa_index_list_reference.cpp
)

target_include_directories(test_ops_qsa_index_list
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_index_list
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_index_list_host COMMAND test_ops_qsa_index_list --test-suite=host LABEL host)
# 2 s with its kernel compiled in the run, the case 0.9 s (2026-12-05, load 16-58, io full avg60 1.6-1.2); writes
# 0.1 MiB, tt-metal's logs < 0.1 MiB, its kernel cache 0.8 MiB when cold. TIMEOUT 90 so that a hang holds the device for
# minutes.
ttiom_add_test(NAME op_qsa_index_list_device COMMAND test_ops_qsa_index_list --test-suite=device LABEL device
               TIMEOUT 90)
# Opt-in: 5.5 s with its kernels compiled in the run (2026-12-05, load 58-54, io full avg60 1.1); writes 0.4 MiB,
# tt-metal's logs 0.3 MiB, its kernel cache 14 MiB when cold. TIMEOUT 180 so that a hang holds the device for minutes.
#   scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^op_qsa_index_list_long$'
ttiom_add_test(NAME op_qsa_index_list_long COMMAND test_ops_qsa_index_list --test-suite=long
               LABEL long TIMEOUT 180 LOCKS device)

# dense_stream (015-QW4-PERF/OP-DENSE-STREAM): Blackhole bank-order dense weight streaming op.
add_executable(test_ops_dense_stream
        test_dense_stream.cpp
)

target_include_directories(test_ops_dense_stream
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_dense_stream
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_dense_stream_host COMMAND test_ops_dense_stream --test-suite=host LABEL host)
# Fixture-sized device tests for BankLocalNMajor and RotatingBank.
ttiom_add_test(NAME op_dense_stream_device COMMAND test_ops_dense_stream --test-suite=device LABEL device
               TIMEOUT 180)

# q8_code_matmul (015-QW4-PERF/WEIGHTS/OP-Q8-CODE-MATMUL): exact Q8 code matmul with exact binary16 scale widening.
add_executable(test_ops_q8_code_matmul
        test_q8_code_matmul.cpp
)

target_include_directories(test_ops_q8_code_matmul
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_compile_definitions(test_ops_q8_code_matmul
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

target_link_libraries(test_ops_q8_code_matmul
    PRIVATE
        ttiom_dense_test_support
        ttiom_q8_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_q8_code_matmul_host COMMAND test_ops_q8_code_matmul --test-suite=host LABEL host)
# Device tests: all-pattern binary16 widening, rejections, GDN 2048x12288 and GR 256x8192 oracle bounds, live rows
# 1..4/32, nt=9 padding, BF16/FP32 x, L1-sharded I/O, R=64 chunk rows, cache hit/new buffers, trace replay, zero alloc.
ttiom_add_test(NAME op_q8_code_matmul_device COMMAND test_ops_q8_code_matmul --test-suite=device LABEL device
               TIMEOUT 180)
# Opt-in: full LM head 2048x248320 in 7 uneven tile-aligned chunks against the streaming raw-block oracle; CPU oracle
# time (rows x 248320 x 2048 in double) puts it over the default set. No file writes beyond tt-metal's cache/logs.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^op_q8_code_matmul_long$'
ttiom_add_test(NAME op_q8_code_matmul_long COMMAND test_ops_q8_code_matmul --test-suite=long LABEL long TIMEOUT 900
               LOCKS device)

# gr_down (015-QW4-PERF/GR/OP-GR-DOWN): Fused K-sharded split-K GR down projection with SiLU and inject epilogues.
add_executable(test_ops_gr_down
        test_gr_down.cpp
)

target_include_directories(test_ops_gr_down
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gr_down
    PRIVATE
        ttiom_dense_test_support
        ttiom_q8_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gr_down_host COMMAND test_ops_gr_down --test-suite=host LABEL host)
# Device tests for gr_down across formats, L1/DRAM layouts, live_rows_table, trace replay, and negative validation.
ttiom_add_test(NAME op_gr_down_device COMMAND test_ops_gr_down --test-suite=device LABEL device TIMEOUT 180)

# gr_read (015-QW4-PERF/GR-READ-FUSE): Fused single-tile Direct16c GR read (GrDown + GrUpMix).
add_executable(test_ops_gr_read
        test_gr_read.cpp
)

target_include_directories(test_ops_gr_read
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gr_read
    PRIVATE
        ttiom_dense_test_support
        ttiom_q8_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gr_read_host COMMAND test_ops_gr_read --test-suite=host LABEL host)
# Device tests for gr_read bitwise parity vs gr_down + gr_up_mix across dtypes, M_live, L1/DRAM I/O, trace replay.
ttiom_add_test(NAME op_gr_read_device COMMAND test_ops_gr_read --test-suite=device LABEL device TIMEOUT 180)

# gr_up_mix (015-QW4-PERF/GR/OP-GR-UP-MIX): fused bank-order GR up projection, sigmoid, and stream mix.
add_executable(test_ops_gr_up_mix
        test_gr_up_mix.cpp
)

target_include_directories(test_ops_gr_up_mix
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gr_up_mix
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gr_up_mix_host COMMAND test_ops_gr_up_mix --test-suite=host LABEL host)
# Device tests for gr_up_mix (BF16/BFP8/BFP4, L1/DRAM I/O, live_rows_table, trace replay, negative validation).
ttiom_add_test(NAME op_gr_up_mix_device COMMAND test_ops_gr_up_mix --test-suite=device LABEL device
               TIMEOUT 180)

# gr_write_norm (015-QW4-PERF/GR/OP-GR-WRITE-NORM): Fused 64-core GR residual write, FFN combine, and per-stream RMSNorm.
add_executable(test_ops_gr_write_norm
        test_gr_write_norm.cpp
)

target_include_directories(test_ops_gr_write_norm
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gr_write_norm
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gr_write_norm_host COMMAND test_ops_gr_write_norm --test-suite=host LABEL host)
# Device tests for gr_write_norm across all 5 modes, L1/DRAM layouts, live_rows_table, trace replay, and validation.
ttiom_add_test(NAME op_gr_write_norm_device COMMAND test_ops_gr_write_norm --test-suite=device LABEL device TIMEOUT 180)

# engram_add (015-QW4-PERF/OP-ENGRAM-ADD): Fused 64-core Engram gated residual add and dilated conv history update.
add_executable(test_ops_engram_add
        test_engram_add.cpp
)

target_include_directories(test_ops_engram_add
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_engram_add
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_engram_add_host COMMAND test_ops_engram_add --test-suite=host LABEL host)
# Device tests for engram_add across multi-row, decode M_live=1..4, R=2048/4096 parity, edge cases, trace replay, and validation.
ttiom_add_test(NAME op_engram_add_device COMMAND test_ops_engram_add --test-suite=device LABEL device TIMEOUT 180)
# Opt-in latency benchmark for engram_add (R=2048 prefill and R=32 decode M_live=1,4; ~0 MiB disk writes):
#   scripts/device-run --device --timeout 300 -- build/test/ops/test_ops_engram_add --test-suite=bench
ttiom_add_test(NAME op_engram_add_bench COMMAND test_ops_engram_add --test-suite=bench LABEL long TIMEOUT 300)

# gdn_proj (015-QW4-PERF/OP-GDN-PROJ): coordinated GDN input projection (qkv, z, a, b).
add_executable(test_ops_gdn_proj
        test_gdn_proj.cpp
)

target_include_directories(test_ops_gdn_proj
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gdn_proj
    PRIVATE
        ttiom_q8_test_support
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gdn_proj_host COMMAND test_ops_gdn_proj --test-suite=host LABEL host)
# Device tests for gdn_proj: Qwen shapes Exact match vs ds::Linear & merged a||b, bfp8/bfp4, BankLocalNMajor, L1 out,
# trace replay, and validation.
ttiom_add_test(NAME op_gdn_proj_device COMMAND test_ops_gdn_proj --test-suite=device LABEL device TIMEOUT 90)

# gr_site_deferred (015-QW4-PERF/GR/OP-GR-SITE-DEFERRED): One-pass deferred-norm GR site op.
add_executable(test_ops_gr_site_deferred
        test_gr_site_deferred.cpp
)

target_include_directories(test_ops_gr_site_deferred
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gr_site_deferred
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gr_site_deferred_host COMMAND test_ops_gr_site_deferred --test-suite=host LABEL host)
# Device tests for gr_site_deferred across modes, emit_inject, formats, L1/DRAM layouts, live_rows_table, and trace.
ttiom_add_test(NAME op_gr_site_deferred_device COMMAND test_ops_gr_site_deferred --test-suite=device LABEL device
               TIMEOUT 180)

# head_topk (015-QW4-PERF/OP-HEAD-TOPK): fused LM head with local argmax and top-k merge.
add_executable(test_ops_head_topk
        test_head_topk.cpp
)

target_include_directories(test_ops_head_topk
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_head_topk
    PRIVATE
        ttiom_q8_test_support
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_head_topk_host COMMAND test_ops_head_topk --test-suite=host LABEL host)
# Device tests for head_topk: full [2048 x 248320] Exact parity vs ds::Linear + ttnn::argmax, planted edge cases,
# bfp8_b/bfp4_b, BankLocalNMajor, zero-alloc, program count, and trace replay.
ttiom_add_test(NAME dense_op_head_topk_device COMMAND test_ops_head_topk --test-suite=device LABEL device TIMEOUT 90)

# qsa_index_prep (015-QW4-PERF/QSA/OP-QSA-INDEX-PREP): fused QSA indexer Q prep, raw-key ring, and predicated pooling.
add_executable(test_ops_qsa_index_prep
        test_qsa_index_prep.cpp
)

target_include_directories(test_ops_qsa_index_prep
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_index_prep
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_index_prep_host COMMAND test_ops_qsa_index_prep --test-suite=host LABEL host)
# Device tests for qsa_index_prep across all 4 phases, Verify Windows, multi-session, trace replay, cache, validation.
ttiom_add_test(NAME op_qsa_index_prep_device COMMAND test_ops_qsa_index_prep --test-suite=device LABEL device
               TIMEOUT 180)

# qsa_out_gate (015-QW4-PERF/QSA/OP-QSA-OUT-GATE): fused accurate sigmoid output gate into DRAM or Direct16c L1.
add_executable(test_ops_qsa_out_gate
        test_qsa_out_gate.cpp
)

target_include_directories(test_ops_qsa_out_gate
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_out_gate
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_out_gate_host COMMAND test_ops_qsa_out_gate --test-suite=host LABEL host)
# Device tests for qsa_out_gate (FP32/BF16, DRAM/Direct16c L1, edge values, live_rows_table, trace replay, validation).
ttiom_add_test(NAME op_qsa_out_gate_device COMMAND test_ops_qsa_out_gate --test-suite=device LABEL device TIMEOUT 180)

# qsa_prep (015-QW4-PERF/QSA/OP-QSA-PREP): fused QSA Q/K norm, partial RoPE, and BFP8_b K/V row-patch.
add_executable(test_ops_qsa_prep
        test_qsa_prep.cpp
)

target_include_directories(test_ops_qsa_prep
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_prep
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_prep_host COMMAND test_ops_qsa_prep --test-suite=host LABEL host)
# Device tests for qsa_prep: Q/K/V accuracy, BFP8_b parity, poison preservation, trace replay, cache, validation.
ttiom_add_test(NAME op_qsa_prep_device COMMAND test_ops_qsa_prep --test-suite=device LABEL device TIMEOUT 180)

# qsa_proj (015-QW4-PERF/QSA/OP-QSA-PROJ): single-pass coordinated QSA input projection on OP-DENSE-STREAM.
add_executable(test_ops_qsa_proj
        test_qsa_proj.cpp
)

target_include_directories(test_ops_qsa_proj
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_proj
    PRIVATE
        ttiom_q8_test_support
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_proj_host COMMAND test_ops_qsa_proj --test-suite=host LABEL host)
# Device tests for qsa_proj (decode R=32, prefill R=64/512/2048, mixed formats, L1/DRAM x, trace, validation).
ttiom_add_test(NAME op_qsa_proj_device COMMAND test_ops_qsa_proj --test-suite=device LABEL device TIMEOUT 180)

# qsa_scan (015-QW4-PERF/QSA/OP-QSA-SCAN): partitioned populated-group QSA indexer score scan.
add_executable(test_ops_qsa_scan
        test_qsa_scan.cpp
)

target_include_directories(test_ops_qsa_scan
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_scan
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_scan_host COMMAND test_ops_qsa_scan --test-suite=host LABEL host)
# Device tests for qsa_scan (BF16 bitwise vs indexer_score_dsa, FP32 vs host FP64, live_rows, sentinels, trace, validation).
ttiom_add_test(NAME op_qsa_scan_device COMMAND test_ops_qsa_scan --test-suite=device LABEL device TIMEOUT 180)

# qsa_topk (015-QW4-PERF/QSA/OP-QSA-TOPK): exact top-512 MSB-first radix select with all-visible shortcut.
add_executable(test_ops_qsa_topk
        test_qsa_topk.cpp
)

target_include_directories(test_ops_qsa_topk
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_topk
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_topk_host COMMAND test_ops_qsa_topk --test-suite=host LABEL host)
# Device tests for qsa_topk: BF16/FP32 exactness, ties, -inf, Exit 3521, 500K, shortcut, mixed-Session, trace, validation.
ttiom_add_test(NAME op_qsa_topk_device COMMAND test_ops_qsa_topk --test-suite=device LABEL device TIMEOUT 180)

# slot_sum (015-QW4-PERF/OP-SLOT-SUM): exact ascending-order FP32 slot-sum reduction.
add_executable(test_ops_slot_sum
        test_slot_sum.cpp
)

target_include_directories(test_ops_slot_sum
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_slot_sum
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_slot_sum_device COMMAND test_ops_slot_sum LABEL device TIMEOUT 90)

# bfp4_expert_down (015-QW4-PERF/CARD-FORMAT/OP-BFP4-EXPERT-DOWN): column-owning native Bfp4_b expert down with fused
# ascending-order FP32 sum.
add_executable(test_ops_bfp4_expert_down
        test_bfp4_expert_down.cpp
)

target_include_directories(test_ops_bfp4_expert_down
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_bfp4_expert_down
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_bfp4_expert_down_host COMMAND test_ops_bfp4_expert_down --test-suite=host LABEL host)
# Device tests: Qwen4 accuracy/parity, HiFi2==LoFi, cancellation order, G buckets, M_live, Direct16c L1, trace, validation.
ttiom_add_test(NAME op_bfp4_expert_down_device COMMAND test_ops_bfp4_expert_down --test-suite=device LABEL device
               TIMEOUT 180)

# bfp4_expert_gate_up (015-QW4-PERF/CARD-FORMAT/OP-BFP4-EXPERT-GATE-UP): fused native Bfp4_b paired gate+up + SwiGLU.
add_executable(test_ops_bfp4_expert_gate_up
        test_bfp4_expert_gate_up.cpp
)

target_include_directories(test_ops_bfp4_expert_gate_up
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_bfp4_expert_gate_up
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_bfp4_expert_gate_up_host COMMAND test_ops_bfp4_expert_gate_up --test-suite=host LABEL host)
# Device tests for bfp4_expert_gate_up: Qwen4 accuracy, HiFi2==LoFi, G buckets, M_live, Direct16c L1, trace, validation.
ttiom_add_test(NAME op_bfp4_expert_gate_up_device COMMAND test_ops_bfp4_expert_gate_up --test-suite=device LABEL device
               TIMEOUT 180)

# expert_down (015-QW4-PERF/MOE/OP-EXPERT-DOWN): column-owning MXFP4 Coded Form down with bsfp4 SFPU decode and
# ascending-slot FP32 accumulation.
add_executable(test_ops_expert_down
        test_expert_down.cpp
)

target_include_directories(test_ops_expert_down
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_expert_down
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_expert_down_host COMMAND test_ops_expert_down --test-suite=host LABEL host)
# Device tests: Qwen4 shape, M_live, G buckets, mixed/all-pad, Direct16c L1==DRAM bitwise, fresh-L1 trace, validation.
ttiom_add_test(NAME op_expert_down_device COMMAND test_ops_expert_down --test-suite=device LABEL device
               TIMEOUT 180)

# route_topk (015-QW4-PERF/MOE/OP-ROUTE-TOPK): 1-row exact device top-8 routing, slot translation, b_tables, picks_out.
add_executable(test_ops_route_topk
        test_route_topk.cpp
)

target_include_directories(test_ops_route_topk
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_route_topk
    PRIVATE
        ttiom_dense_test_support
        ttiom_qwen4_testkit
)

# Device tests: validation, picks_out, b_tables, refdata s1/l1 parity, trace replay, zero-alloc, program cache.
ttiom_add_test(NAME op_route_topk_device COMMAND test_ops_route_topk LABEL device TIMEOUT 180)

# expert_gate_up (015-QW4-PERF/MOE/OP-EXPERT-GATE-UP): fused Coded Form MXFP4 paired gate+up + FP32 SwiGLU.
add_executable(test_ops_expert_gate_up
        test_expert_gate_up.cpp
)

target_include_directories(test_ops_expert_gate_up
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_expert_gate_up
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_expert_gate_up_host COMMAND test_ops_expert_gate_up --test-suite=host LABEL host)
# Device tests for expert_gate_up: Qwen4 HiFi2 accuracy vs FP64/LoFi, G buckets, M_live, Direct16c L1, trace, validation.
ttiom_add_test(NAME op_expert_gate_up_device COMMAND test_ops_expert_gate_up --test-suite=device LABEL device
               TIMEOUT 180)

# router_proj (015-QW4-PERF/MOE/OP-ROUTER-PROJ): split-K fused router projection with FP32 logits, FP32 softmax, and
# shared-gate column.
add_executable(test_ops_router_proj
        test_router_proj.cpp
)

target_include_directories(test_ops_router_proj
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_router_proj
    PRIVATE
        ttiom_dense_test_support
        ttiom_qwen4_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_router_proj_host COMMAND test_ops_router_proj --test-suite=host LABEL host)
# Device tests: bf16/bfp8_b accuracy vs FP64 and Router, Direct16c L1 == DRAM parity, refdata s1/l1 pick agreement,
# trace replay with dynamic live_rows_table, program cache reuse, and validation.
ttiom_add_test(NAME op_router_proj_device COMMAND test_ops_router_proj --test-suite=device LABEL device TIMEOUT 180)

# expert_shared (015-QW4-PERF/MOE/OP-EXPERT-SHARED): fused 16-core Shared Expert (Layout 1) and disjoint-core
# concurrent expert_down || expert_shared (Layout 2b).
add_executable(test_ops_expert_shared
        test_expert_shared.cpp
)

target_include_directories(test_ops_expert_shared
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_expert_shared
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_expert_shared_host COMMAND test_ops_expert_shared --test-suite=host LABEL host)
# Device tests: bf16/bfp8_b vs FP64 and SharedExpert baseline, M_live in {1, 2, 4}, Direct16c L1 == DRAM == Layout 2b
# bitwise parity, G in {8, 32}, trace replay, program-cache reuse, and validation.
ttiom_add_test(NAME op_expert_shared_device COMMAND test_ops_expert_shared --test-suite=device LABEL device
               TIMEOUT 180)

# bfp4_prefill_ffn (015-QW4-PERF/R4-PREFILL-OPT/OP-BFP4-PREFILL-FFN): fused chunk-mode Bfp4_b routed-expert FFN.
add_executable(test_ops_bfp4_prefill_ffn
        test_bfp4_prefill_ffn.cpp
)

target_include_directories(test_ops_bfp4_prefill_ffn
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_bfp4_prefill_ffn
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_bfp4_prefill_ffn_host COMMAND test_ops_bfp4_prefill_ffn --test-suite=host LABEL host)
# Device tests for bfp4_prefill_ffn: validation, zero-picks, mini/Qwen4 accuracy, skewed slots, cache reuse.
ttiom_add_test(NAME op_bfp4_prefill_ffn_device COMMAND test_ops_bfp4_prefill_ffn --test-suite=device LABEL device
               TIMEOUT 180)
# Opt-in microbenchmark for bfp4_prefill_ffn (AC 4: Qwen4 R=2048 skewed routing, <= 6.0 ms/layer and >= 45% cut).
# Run: scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^op_bfp4_prefill_ffn_bench$'
ttiom_add_test(NAME op_bfp4_prefill_ffn_bench COMMAND test_ops_bfp4_prefill_ffn --test-suite=long LABEL long
               LOCKS device TIMEOUT 450)

# route_prefill (015-QW4-PERF/R4-PREFILL-OPT/OP-ROUTE-PREFILL): chunk-shape (R > 32) exact device top-8 routing and
# expert binning.
add_executable(test_ops_route_prefill
        test_route_prefill.cpp
)

target_include_directories(test_ops_route_prefill
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_route_prefill
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_route_prefill_host COMMAND test_ops_route_prefill --test-suite=host LABEL host)
# Device tests for route_prefill: exactness vs route_rows + reference binning, gating, cache, and trace.
ttiom_add_test(NAME op_route_prefill_device COMMAND test_ops_route_prefill --test-suite=device LABEL device
               TIMEOUT 180)
# Opt-in latency benchmark for route_prefill at R=2048 (40-layer warm trace replay; ~0 MiB disk writes besides
# tt-metal logs).
# Run: scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^op_route_prefill_bench$'
ttiom_add_test(NAME op_route_prefill_bench COMMAND test_ops_route_prefill --test-suite=long LABEL long
               LOCKS device TIMEOUT 450)

# gr_chunk_read (015-QW4-PERF/R4-PREFILL-OPT/OP-GR-CHUNK-READ): fused chunk-shape GR read (BlockNorm+GrDown+GrUpMix).
add_executable(test_ops_gr_chunk_read
        test_gr_chunk_read.cpp
)

target_include_directories(test_ops_gr_chunk_read
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_gr_chunk_read
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_gr_chunk_read_host COMMAND test_ops_gr_chunk_read --test-suite=host LABEL host)
# Device tests for gr_chunk_read: accuracy vs FP64/unfused across R/formats/configs, row invariance, cache/alloc/trace,
# and validation.
ttiom_add_test(NAME op_gr_chunk_read_device COMMAND test_ops_gr_chunk_read --test-suite=device LABEL device
               TIMEOUT 180)
# Opt-in microbenchmark for gr_chunk_read at R=2048 (Bfp8B, HiFi4, emit_inject=true, emit_bf16=true, emit_fp32=true).
# Run: scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^op_gr_chunk_read_bench$'
ttiom_add_test(NAME op_gr_chunk_read_bench COMMAND test_ops_gr_chunk_read --test-suite=long LABEL long
               LOCKS device TIMEOUT 450)
