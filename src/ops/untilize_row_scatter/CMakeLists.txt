# SPDX-License-Identifier: Apache-2.0

# The fused untilize + row-scatter op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(
    untilize_row_scatter
    NAMESPACE ttiom::ops::untilize_row_scatter_kernels
    KERNELS reader compute writer
)

target_sources(libttiom
    PRIVATE
        untilize_row_scatter.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/untilize_row_scatter.hpp
)
