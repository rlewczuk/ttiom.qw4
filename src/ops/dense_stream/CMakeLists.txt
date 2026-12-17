# SPDX-License-Identifier: Apache-2.0

# Blackhole bank-order dense weight streaming matmul op, part of libttiom.
ttiom_embed_kernels(dense_stream
    NAMESPACE ttiom::ops::dense_stream_kernels
    KERNELS
        nmajor_reader
        nmajor_writer
        nmajor_compute
        rotating_reader
        rotating_compute
)

target_sources(libttiom
    PRIVATE
        dense_stream.cpp
        plan.cpp
        plan.hpp
        pack.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/dense_stream.hpp
)
