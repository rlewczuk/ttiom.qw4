# SPDX-License-Identifier: Apache-2.0

# Fused LM head with local argmax and top-k merge, part of libttiom.
ttiom_embed_kernels(head_topk
    NAMESPACE ttiom::ops::head_topk_kernels
    KERNELS
        reader
        compute
        scan_common
        writer
        helper_scan
)

target_sources(libttiom
    PRIVATE
        head_topk.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/head_topk.hpp
)
