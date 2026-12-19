# SPDX-License-Identifier: Apache-2.0

# Fused 20-core QSA Q/K norm, partial RoPE, and BFP8_b K/V row-patch op, part of libttiom.
ttiom_embed_kernels(qsa_prep
    NAMESPACE ttiom::ops::qsa_prep_kernels
    KERNELS
        qk_reader
        q_writer
        v_reader
        kv_writer
        compute
)

target_sources(libttiom
    PRIVATE
        qsa_prep.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_prep.hpp
)
