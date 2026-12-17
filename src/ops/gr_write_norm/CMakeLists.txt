# SPDX-License-Identifier: Apache-2.0

# Fused 64-core GR residual write, optional FFN combine, and per-stream RMSNorm, part of libttiom.
ttiom_embed_kernels(gr_write_norm
    NAMESPACE ttiom::ops::gr_write_norm_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        gr_write_norm.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gr_write_norm.hpp
)
