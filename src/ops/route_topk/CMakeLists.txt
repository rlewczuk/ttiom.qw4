# SPDX-License-Identifier: Apache-2.0

# Exact 1-row device top-8 routing op, part of libttiom; editing a kernel reconfigures and rebuilds.
ttiom_embed_kernels(
    route_topk
    NAMESPACE ttiom::ops::route_topk_kernels
    KERNELS route_topk
)

target_sources(libttiom
    PRIVATE
        route_topk.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/route_topk.hpp
)
