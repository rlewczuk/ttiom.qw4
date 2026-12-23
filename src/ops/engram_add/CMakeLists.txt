# SPDX-License-Identifier: Apache-2.0

# Fused 64-core Engram gated residual add and dilated conv history update, part of libttiom.
ttiom_embed_kernels(engram_add
    NAMESPACE ttiom::ops::engram_add_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        engram_add.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/engram_add.hpp
)
