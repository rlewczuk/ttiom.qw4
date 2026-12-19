# SPDX-License-Identifier: Apache-2.0

# Exact top-512 MSB-first radix select op, part of libttiom.
ttiom_embed_kernels(qsa_topk
    NAMESPACE ttiom::ops::qsa_topk_kernels
    KERNELS
        radix_topk_master
        radix_topk_helper
)

target_sources(libttiom
    PRIVATE
        qsa_topk.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_topk.hpp
)
