# SPDX-License-Identifier: Apache-2.0

# Fused bank-order GR up projection, sigmoid, and stream mix op, part of libttiom.
ttiom_embed_kernels(gr_up_mix
    NAMESPACE ttiom::ops::gr_up_mix_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        gr_up_mix.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gr_up_mix.hpp
)
