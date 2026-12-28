# SPDX-License-Identifier: Apache-2.0

# Fused chunk-mode native Bfp4_b routed-expert FFN, part of libttiom.
ttiom_embed_kernels(bfp4_prefill_ffn
    NAMESPACE ttiom::ops::bfp4_prefill_ffn_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        bfp4_prefill_ffn.cpp
        plan.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/bfp4_prefill_ffn.hpp
)
