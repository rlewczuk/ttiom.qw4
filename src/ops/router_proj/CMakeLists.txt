# SPDX-License-Identifier: Apache-2.0

# Fused split-K router projection with FP32 logits, FP32 softmax and shared-gate column, part of libttiom.
ttiom_embed_kernels(router_proj
    NAMESPACE ttiom::ops::router_proj_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        router_proj.cpp
        plan.cpp
        pack.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/router_proj.hpp
)
