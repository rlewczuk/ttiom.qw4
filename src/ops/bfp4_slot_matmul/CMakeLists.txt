# SPDX-License-Identifier: Apache-2.0

ttiom_embed_kernels(bfp4_slot_matmul NAMESPACE ttiom::ops::bfp4_slot_matmul_kernels KERNELS reader compute writer)

target_sources(libttiom
    PRIVATE
        bfp4_slot_matmul.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/bfp4_slot_matmul.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/slot_mode.hpp
)
