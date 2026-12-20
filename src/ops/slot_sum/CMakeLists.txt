# SPDX-License-Identifier: Apache-2.0

# Exact ascending-order FP32 slot-sum reduction op, part of libttiom; editing a kernel reconfigures and rebuilds.
ttiom_embed_kernels(
    slot_sum
    NAMESPACE ttiom::ops::slot_sum_kernels
    KERNELS reader compute writer
)

target_sources(libttiom
    PRIVATE
        slot_sum.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/slot_sum.hpp
)
