# SPDX-License-Identifier: Apache-2.0

# Column-owning MXFP4 Coded Form expert down projection with bsfp4 SFPU decode and ascending FP32 sum.
ttiom_embed_kernels(expert_down
    NAMESPACE ttiom::ops::expert_down_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        expert_down.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/expert_down.hpp
)
