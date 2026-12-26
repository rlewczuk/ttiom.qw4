# SPDX-License-Identifier: Apache-2.0

# Fused 5-core QSA indexer Q prep, raw-key ring, and predicated pooling, part of libttiom.
ttiom_embed_kernels(qsa_index_prep
    NAMESPACE ttiom::ops::qsa_index_prep_kernels
    KERNELS
        q_reader
        q_writer
        k_reader
        k_writer
        compute
)

target_sources(libttiom
    PRIVATE
        qsa_index_prep.cpp
        plan.cpp
        plan.hpp
        program_helpers.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_index_prep.hpp
)
