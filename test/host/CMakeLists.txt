# SPDX-License-Identifier: Apache-2.0

# The synthetic MXFP4 records (Mxfp4Records) with what they need, for test_hostexp and MOE's
# test_moe_waves_kernel / test_moe_stream_kernel.
add_library(ttiom_host_records OBJECT
        mxfp4_fixture.cpp
        mxfp4_fixture.hpp
        ggml/ref_mxfp4.c
        ggml/ref_mxfp4.h
        synthetic.hpp
        sweep_harness.hpp
)
target_include_directories(ttiom_host_records
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(ttiom_host_records
    PUBLIC
        ttiom_devexp_testkit
        libttiom
)

# HOSTEXP's tests: test_hostexp, one ctest entry per suite so ctest can run them in
# parallel. The kernel suites exit 77 on a CPU without the kernels' instruction sets
# (main.cpp).
add_executable(test_hostexp
        main.cpp
        alloc_hook.cpp
        alloc_hook.hpp
        test_block_mxfp4.cpp
        test_card_host_form.cpp
        test_float_kernels.cpp
        test_gguf_host_form.cpp
        test_hostform.cpp
        host_test.hpp
        test_mxfp4.cpp
        quant_test_util.hpp
        test_quant_i.cpp
        test_quant_ista.cpp
        test_quant_k.cpp
        test_quant_legacy.cpp
        test_quant_registry.cpp
        test_thread_pool.cpp
)

# The kernel tests reach the internal seams in src/host/.
target_include_directories(test_hostexp
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_hostexp
    PRIVATE
        ttiom_host_records
        ttiom_test_main
        ttiom_devexp_testkit
        libttiom
)

target_compile_definitions(test_hostexp
    PRIVATE
        TTIOM_LOADER_FIXTURES="${CMAKE_BINARY_DIR}/test/loader/fixtures"
)

# No ISA TU of src/host may have a dynamic initializer (cmake/check-no-static-init.cmake).
get_property(ttiom_host_isa_sources GLOBAL PROPERTY ttiom_host_isa_sources)
list(JOIN ttiom_host_isa_sources "|" ttiom_host_isa_sources)
ttiom_add_test(NAME host_isa_static_init
    COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} "-DOBJECTS=$<TARGET_OBJECTS:libttiom>"
        "-DSOURCES=${ttiom_host_isa_sources}" -P ${PROJECT_SOURCE_DIR}/cmake/check-no-static-init.cmake
    LABEL host)
ttiom_add_test(NAME host_hostexp_pool COMMAND test_hostexp --test-suite=pool LABEL host)
ttiom_add_test(NAME host_hostexp_hostform COMMAND test_hostexp --test-suite=hostform LABEL host TIMEOUT 300)
ttiom_add_test(NAME host_hostexp_mxfp4 COMMAND test_hostexp --test-suite=mxfp4 LABEL host TIMEOUT 300)
ttiom_add_test(NAME host_hostexp_quant_registry COMMAND test_hostexp --test-suite=quant_registry LABEL host)
ttiom_add_test(NAME host_hostexp_block_mxfp4 COMMAND test_hostexp --test-suite=block_mxfp4 LABEL host)
ttiom_add_test(NAME host_hostexp_float_kernels COMMAND test_hostexp --test-suite=float_kernels LABEL host)
ttiom_add_test(NAME host_hostexp_gguf_host_form COMMAND test_hostexp --test-suite=gguf_hostform LABEL host)
ttiom_add_test(NAME host_hostexp_card_host_form COMMAND test_hostexp --test-suite=card_hostform LABEL host)
set_tests_properties(host_hostexp_card_host_form PROPERTIES FIXTURES_REQUIRED loader_fixtures)
ttiom_add_test(NAME host_hostexp_quant_legacy COMMAND test_hostexp --test-suite=quant_legacy LABEL host)
ttiom_add_test(NAME host_hostexp_quant_k COMMAND test_hostexp --test-suite=quant_k LABEL host)
ttiom_add_test(NAME host_hostexp_quant_i COMMAND test_hostexp --test-suite=quant_i LABEL host)
ttiom_add_test(NAME host_hostexp_quant_ista COMMAND test_hostexp --test-suite=quant_ista LABEL host)
# Under the Quickcheck's ctest -j these run alone (RUN_SERIAL). The big pools' many short jobs (each a phase barrier and
# a wake) beside the pytest entries slowed hostform under CPU load; the pool suite has a 10 ms bound on a return
# without tasks.
set_tests_properties(host_hostexp_hostform host_hostexp_mxfp4 host_hostexp_pool
                     PROPERTIES RUN_SERIAL TRUE)

# The throughput benchmark (docs/PERF.md § Host kernels): built, not registered.
add_executable(hostexp_bench
        hostexp_bench.cpp
)
target_include_directories(hostexp_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(hostexp_bench
    PRIVATE
        libttiom
)
