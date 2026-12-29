# SPDX-License-Identifier: Apache-2.0

# Blackhole bank-order dense weight streaming matmul op, part of libttiom.
ttiom_embed_kernels(dense_stream
    NAMESPACE ttiom::ops::dense_stream_kernels
    KERNELS
        writer_common
        nmajor_reader
        nmajor_writer
        nmajor_compute
        rotating_reader
        rotating_compute
        splitk_reader
        splitk_compute
        splitk_writer
        chunk_in0_reader
        chunk_in1_writer
        chunk_compute
)

target_sources(libttiom
    PRIVATE
        dense_stream.cpp
        plan.cpp
        plan.hpp
        pack.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/dense_stream.hpp
)
