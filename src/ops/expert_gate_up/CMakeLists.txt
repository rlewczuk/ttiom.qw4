# SPDX-License-Identifier: Apache-2.0

# Fused Coded Form MXFP4 paired expert gate+up with local FP32 SwiGLU * routing weight, part of libttiom.
ttiom_embed_kernels(expert_gate_up
    NAMESPACE ttiom::ops::expert_gate_up_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        expert_gate_up.cpp
        plan.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/expert_gate_up.hpp
)
