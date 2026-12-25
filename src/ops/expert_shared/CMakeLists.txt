# SPDX-License-Identifier: Apache-2.0

# Fused Shared Expert op (H = 2048, I_shared = 512 on Direct16c), part of libttiom.
ttiom_embed_kernels(
    expert_shared
    NAMESPACE ttiom::ops::expert_shared_kernels
    KERNELS reader compute writer
)

target_sources(libttiom
    PRIVATE
        expert_shared.cpp
        validate.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/expert_shared.hpp
)
