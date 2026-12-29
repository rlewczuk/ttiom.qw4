# SPDX-License-Identifier: Apache-2.0

# Chunk-shape (R > 32) exact device top-8 routing and expert binning op, part of libttiom;
# editing a kernel reconfigures and rebuilds.
ttiom_embed_kernels(
    route_prefill
    NAMESPACE ttiom::ops::route_prefill_kernels
    KERNELS
        route_prefill_common
        reader
        writer
)

target_sources(libttiom
    PRIVATE
        plan.cpp
        plan.hpp
        route_prefill.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/route_prefill.hpp
)
