# SPDX-License-Identifier: Apache-2.0

# Coordinated GDN input projection op, part of libttiom.
ttiom_embed_kernels(gdn_proj
    NAMESPACE ttiom::ops::gdn_proj_kernels
    KERNELS
        writer
        stream_reader
        stream_compute
        ctrl_reader
        ctrl_compute
)

target_sources(libttiom
    PRIVATE
        gdn_proj.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gdn_proj.hpp
)
