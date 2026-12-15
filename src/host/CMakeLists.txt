# SPDX-License-Identifier: Apache-2.0

# The Host Variant kernels (ttiom::host), part of libttiom: the MXFP4 and BFP8_b kernels, ttiom's thread pool, the
# ordered sweep and the Host Forms.
target_sources(libttiom
    PRIVATE
        bfp8_form.cpp
        bfp8_form.hpp
        bfp8_kernels.cpp
        bfp8_kernels.hpp
        coded_pack_form.cpp
        coded_pack_form.hpp
        cpu_features.cpp
        cpu_features.hpp
        f16_kernels.cpp
        float_kernels.cpp
        float_kernels.hpp
        gguf_host_form.cpp
        gguf_host_form.hpp
        host_form.cpp
        iq_avx512.cpp
        iq_avx512.hpp
        kernels.cpp
        kernels.hpp
        mxfp4_form.cpp
        mxfp4_form.hpp
        mxfp4_kernels.cpp
        mxfp4_kernels.hpp
        quant_i.cpp
        quant_i.hpp
        quant_ista.cpp
        quant_ista.hpp
        quant_k.cpp
        quant_k.hpp
        quant_legacy.cpp
        quant_legacy.hpp
        quant_registry.cpp
        sweep.cpp
        sweep.hpp
        thread_pool.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/host/host_form.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/host/quant_registry.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/host/thread_pool.hpp
        ggml/ggml-common.h
        ggml/ggml-shim.h
        ggml/iq_extra_vec_dot.c
        ggml/iq_extra_vec_dot.h
        ggml/iq_vec_dot.c
        ggml/iq_vec_dot.h
        ggml/k_vec_dot.c
        ggml/k_vec_dot.h
        ggml/legacy_vec_dot.c
        ggml/legacy_vec_dot.h
        ggml/tiled.cpp
        ggml/tiled.h
        ggml/tiled-kernel.cpp
        ggml/tiled-kernel.h
)

# Only the kernel TUs get the ISA flags; the rest of src/host builds at the baseline,
# so the CPU check throws instead of raising SIGILL (and the pool runs under valgrind).
# No FMA contraction: the scalar float code (e.g. quantize_row_q8_K_ref) keeps ggml's
# rounding, whatever the C dialect.
set(ttiom_host_isa -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -ffp-contract=off)
set(ttiom_host_kernel_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/iq_extra_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/iq_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/k_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/legacy_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/tiled.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/tiled-kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cpp
)
set_source_files_properties(${ttiom_host_kernel_sources}
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_isa}"
)

# ttiom's own rows also use AVX512_VPOPCNTDQ (cpu_features.cpp checks it); the copied ggml
# code keeps the flags above.
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/iq_avx512.cpp
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_isa};-mavx512vpopcntdq"
)

# The MXFP4 and BFP8_b kernels (K-BF16) need AVX512_BF16 and no VNNI; cpu_features.cpp checks their set.
set(ttiom_host_mxfp4_isa -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16 -ffp-contract=off)
set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bfp8_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/float_kernels.cpp
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_mxfp4_isa}"
)

# The F16 kernel needs AVX512F + F16C + FMA only (no AVX512_BF16).
set(ttiom_host_f16_isa -mavx512f -mf16c -mfma -ffp-contract=off)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/f16_kernels.cpp
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_f16_isa}"
)

# Every TU above with ISA flags; test host_isa_static_init checks that none has a dynamic
# initializer (it would run that ISA's code before main, ahead of the CPU check).
set_property(GLOBAL APPEND PROPERTY ttiom_host_isa_sources
    ${ttiom_host_kernel_sources}
    ${CMAKE_CURRENT_SOURCE_DIR}/iq_avx512.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bfp8_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/float_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/f16_kernels.cpp
)
