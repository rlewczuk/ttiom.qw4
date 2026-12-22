# SPDX-License-Identifier: Apache-2.0

# The shared dense Runtime's tests; Qwen4's model tests are in test/model/. Device tests open the device
# through ttiom_dense_test_support's fixture (device_fixture.hpp), except dense_device_threads, which opens its own.

add_subdirectory(support)

add_executable(test_dense_device_host
        test_dense_device_host.cpp
)

# The host tests reach the mask code behind open_device (src/dense/cpu_mask.hpp).
target_include_directories(test_dense_device_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_device_host
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_host COMMAND test_dense_device_host LABEL host)

add_executable(test_dense_device_fixture
        test_dense_device_fixture.cpp
)

target_link_libraries(test_dense_device_fixture
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_fixture COMMAND test_dense_device_fixture LABEL device)

add_executable(test_dense_device_threads
        test_dense_device_threads.cpp
)

target_link_libraries(test_dense_device_threads
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_threads COMMAND test_dense_device_threads LABEL device)

# RUNTIME: the LayerStack with identity stages; the host half on an in-process synthetic GGUF.
add_executable(test_dense_runtime_host
        test_dense_runtime_host.cpp
)

target_include_directories(test_dense_runtime_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test
)

target_link_libraries(test_dense_runtime_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME host_dense_runtime COMMAND test_dense_runtime_host LABEL host)

# FFN: route_rows, the router's host top-k, on synthetic staging rows.
add_executable(test_dense_ffn_route_host
        test_dense_ffn_route_host.cpp
)

target_include_directories(test_dense_ffn_route_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_ffn_route_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_ffn_route_host COMMAND test_dense_ffn_route_host LABEL host)

# HC: the bf16 split.
add_executable(test_dense_hc_host
        test_dense_hc_host.cpp
)

target_include_directories(test_dense_hc_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_hc_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_hc_host COMMAND test_dense_hc_host LABEL host)

# HEAD: host sampling, on small logits and synthetic multi-bin logits (chi-square over 10,000 draws per setting, on
# threads).
add_executable(test_dense_head_sampling_host
        test_dense_head_sampling_host.cpp
)

target_include_directories(test_dense_head_sampling_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_head_sampling_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_head_sampling_host COMMAND test_dense_head_sampling_host LABEL host)

# The device half on the Qwen4 GGUF; exits 77 while $TTIOM_MODEL is not a regular file.
add_executable(test_dense_runtime
        test_dense_runtime.cpp
)

target_include_directories(test_dense_runtime
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_runtime
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME device_dense_runtime COMMAND test_dense_runtime "--test-case-exclude=*every page unchanged" LABEL device
               NEEDS TTIOM_MODEL)
# The readback of every uploaded page after the shared open (opt-in; writes nothing but tt-metal's logs):
#   scripts/device-run --device --timeout 600 -- ctest --test-dir build -R '^device_dense_runtime_pages$'
ttiom_add_test(NAME device_dense_runtime_pages COMMAND test_dense_runtime "--test-case=*every page unchanged" LABEL long
               LOCKS device TIMEOUT 300 NEEDS TTIOM_MODEL)

# TRACE: the Traced Segments; the host half (names, order, the replay rule, TraceStats).
add_executable(test_dense_trace_host
        test_dense_trace_host.cpp
)

target_include_directories(test_dense_trace_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_trace_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_trace_host COMMAND test_dense_trace_host LABEL host)

# A capture past the trace region, on a device opened with a 1 MiB region: Traces' readable error on both of
# tt-metal's overflow paths (banks full while the count fits; the count past the region), and capture after it.
add_executable(test_dense_trace_overflow
        test_dense_trace_overflow.cpp
)

target_include_directories(test_dense_trace_overflow
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_trace_overflow
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_trace_overflow COMMAND test_dense_trace_overflow LABEL device)

# The transients check's overlap rule (test/dense/support/transients.hpp) on synthetic records; opens no device.
add_executable(test_dense_transients_host
        test_dense_transients_host.cpp
)

target_link_libraries(test_dense_transients_host
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_transients_host COMMAND test_dense_transients_host LABEL host)

# DRAM-SHARDED: the weights' host planning and page remap (src/dense/dram_sharded.hpp).
add_executable(test_dense_dram_sharded_host
        test_dense_dram_sharded_host.cpp
)

target_include_directories(test_dense_dram_sharded_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_dram_sharded_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_dram_sharded_host COMMAND test_dense_dram_sharded_host LABEL host)

# ds::Linear with bfp8_b (5 chunks) and bf16 (7 chunks) head chunks against the host product.
add_executable(test_dense_bfp8_upload
        test_dense_bfp8_upload.cpp
)

target_include_directories(test_dense_bfp8_upload
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_bfp8_upload
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME device_dense_bfp8_upload COMMAND test_dense_bfp8_upload LABEL device)

# Portable GGUF EmbeddingTable and host TILED_NFACES tilizer tests.
add_executable(test_dense_gguf_host
        test_dense_gguf_host.cpp
)

target_include_directories(test_dense_gguf_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test
)

target_link_libraries(test_dense_gguf_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME host_dense_gguf COMMAND test_dense_gguf_host LABEL host)

# On-the-fly GGUF dense::Weights and dense::upload_sharded device upload test.
add_executable(test_dense_gguf_upload
        test_dense_gguf_upload.cpp
)

target_include_directories(test_dense_gguf_upload
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test
)

target_link_libraries(test_dense_gguf_upload
    PRIVATE
        ttiom_dense_test_support
        ttiom_q8_test_support
)

ttiom_add_test(NAME device_dense_gguf_upload COMMAND test_dense_gguf_upload LABEL device)
