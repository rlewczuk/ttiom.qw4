# SPDX-License-Identifier: Apache-2.0

# Fused single-tile Direct16c GR read (GrDown + GrUpMix), part of libttiom.
ttiom_embed_kernels(gr_read
    NAMESPACE ttiom::ops::gr_read_kernels
    KERNELS
        reader
        writer
        compute
        reader_64c
        writer_64c
        compute_64c
)

target_sources(libttiom
    PRIVATE
        gr_read.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gr_read.hpp
)
