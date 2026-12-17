# SPDX-License-Identifier: Apache-2.0

# One-pass deferred-norm GR site op, part of libttiom.
ttiom_embed_kernels(gr_site_deferred
    NAMESPACE ttiom::ops::gr_site_deferred_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        gr_site_deferred.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gr_site_deferred.hpp
)
