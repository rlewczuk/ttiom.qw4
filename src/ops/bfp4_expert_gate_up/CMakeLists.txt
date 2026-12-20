# SPDX-License-Identifier: Apache-2.0

# Fused native Bfp4_b paired expert gate+up with local FP32 SwiGLU * routing weight, part of libttiom.
ttiom_embed_kernels(bfp4_expert_gate_up
    NAMESPACE ttiom::ops::bfp4_expert_gate_up_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        bfp4_expert_gate_up.cpp
        plan.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/bfp4_expert_gate_up.hpp
)
