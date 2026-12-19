# SPDX-License-Identifier: Apache-2.0

# Partitioned populated-group QSA indexer score scan op, part of libttiom.
ttiom_embed_kernels(qsa_scan
    NAMESPACE ttiom::ops::qsa_scan_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        qsa_scan.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_scan.hpp
)
