# SPDX-License-Identifier: Apache-2.0

# Coordinated QSA input projection op (015-QW4-PERF/QSA/OP-QSA-PROJ), part of libttiom.
ttiom_embed_kernels(qsa_proj
    NAMESPACE ttiom::ops::qsa_proj_kernels
    KERNELS
        q8_reader
        q8_compute
        decode_reader
        decode_compute
        decode_writer
        prefill_reader
        prefill_compute
        prefill_writer
)

target_sources(libttiom
    PRIVATE
        plan.cpp
        plan.hpp
        qsa_proj.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_proj.hpp
)
