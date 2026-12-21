# SPDX-License-Identifier: Apache-2.0

# Exact Q8 code matmul, part of libttiom. The scale read/apply helpers are embedded snippets prepended to the
# kernels and reusable by sibling OP-*-Q8 ops via q8_code_matmul_kernel_sources.hpp.
ttiom_embed_kernels(q8_code_matmul
    NAMESPACE ttiom::ops::q8_code_matmul_kernels
    KERNELS
        scale_read_helper
        scale_apply_helper
        nmajor_reader
        nmajor_writer
        nmajor_compute
)

target_sources(libttiom
    PRIVATE
        q8_code_matmul.cpp
        plan.cpp
        plan.hpp
        pack.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/q8_code_matmul.hpp
)
