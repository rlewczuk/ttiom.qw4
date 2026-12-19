# SPDX-License-Identifier: Apache-2.0

# Fused QSA accurate sigmoid output gate op, part of libttiom.
ttiom_embed_kernels(qsa_out_gate
    NAMESPACE ttiom::ops::qsa_out_gate_kernels
    KERNELS
        reader
        writer
        compute
)

target_sources(libttiom
    PRIVATE
        qsa_out_gate.cpp
        plan.cpp
        plan.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_out_gate.hpp
)
