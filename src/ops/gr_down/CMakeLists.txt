# SPDX-License-Identifier: Apache-2.0

# Fused K-sharded split-K GR down projection with SiLU and inject epilogues, part of libttiom.
ttiom_embed_kernels(gr_down
    NAMESPACE ttiom::ops::gr_down_kernels
    KERNELS
        reader
        writer
        compute
        q8_partial
        reader_multirow
        writer_multirow
        compute_multirow
)

target_sources(libttiom
    PRIVATE
        gr_down.cpp
        plan.cpp
        plan.hpp
        pack.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gr_down.hpp
)
