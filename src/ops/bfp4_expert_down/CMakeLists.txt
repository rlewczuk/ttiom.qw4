# SPDX-License-Identifier: Apache-2.0

# Column-owning native Bfp4_b expert down matmul with fused FP32 sum, part of libttiom.
ttiom_embed_kernels(bfp4_expert_down
    NAMESPACE ttiom::ops::bfp4_expert_down_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        bfp4_expert_down.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/bfp4_expert_down.hpp
)
