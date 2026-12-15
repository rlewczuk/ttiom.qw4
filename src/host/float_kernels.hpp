// SPDX-License-Identifier: Apache-2.0

#pragma once

// AVX-512 BF16 and F16 Cold Expert matmul_rows kernels for QuantRegistry.
// float_kernels.cpp is compiled with AVX-512 BF16; f16_kernels.cpp is compiled with AVX512F + F16C + FMA.
// Callers check QuantRegistry::require first.

namespace ttiom::host {
struct QuantMatmulArgs;
}

namespace ttiom::host::detail {

void bf16_matmul_rows(const QuantMatmulArgs& args);
void f16_matmul_rows(const QuantMatmulArgs& args);

}  // namespace ttiom::host::detail
