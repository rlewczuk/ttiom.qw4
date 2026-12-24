# SPDX-License-Identifier: Apache-2.0

# GGUF loader, direct I/O, and checksum utilities, part of libttiom.
target_sources(libttiom
    PRIVATE
        card.cpp
        checksum.cpp
        gguf.cpp
        gguf_dequant.cpp
        gguf_set.cpp
        io.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/card.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/checksum.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/error.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf_dequant.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf_set.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/io.hpp
)
# xxhash.h and vendored ggml headers; SYSTEM hides their warnings.
target_include_directories(libttiom SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/xxhash
    ${PROJECT_SOURCE_DIR}/third_party/ggml
)
