# SPDX-License-Identifier: Apache-2.0

# The Model Directory readers, part of libttiom. Each loader part adds its sources here.
target_sources(libttiom
    PRIVATE
        engram_file.cpp
        gguf.cpp
        gguf_dequant.cpp
        gguf_set.cpp
        io.cpp
        checksum.cpp
        device_pack.cpp
        model_dir.cpp
        coded_pack.cpp
        ttiom_gguf.cpp
        ttiom_gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/coded_pack.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/engram_file.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/error.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf_dequant.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf_set.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/io.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/checksum.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/device_pack.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/model_dir.hpp
)
# xxhash.h and vendored ggml headers; SYSTEM hides their warnings.
target_include_directories(libttiom SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/xxhash
    ${PROJECT_SOURCE_DIR}/third_party/ggml
)
