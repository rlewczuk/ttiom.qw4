# SPDX-License-Identifier: Apache-2.0

# Fused chunk-shape GR read (BlockNorm + GrDown + GrUpMix), part of libttiom.
ttiom_embed_kernels(gr_chunk_read
    NAMESPACE ttiom::ops::gr_chunk_read_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        gr_chunk_read.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gr_chunk_read.hpp
)
