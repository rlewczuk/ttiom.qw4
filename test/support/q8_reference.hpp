// SPDX-License-Identifier: Apache-2.0
//
// Independent raw-block Q8_0 matmul oracle for OP-Q8-CODE-MATMUL (and sibling fused-op tests). It parses the
// GGML Q8_0 blocks and input samples itself (no packer, no op, no shared binary16 helper) and computes the FP32
// matmul over dequantized file weights and the (gamma_K + HiFi4 lane allowance) * sum |d * q * x| bound.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::test::q8 {

// gamma_K = K * 2^-24 / (1 - K * 2^-24)
double gamma_k(std::uint32_t k);

// Blackhole HiFi4 tensor-core lane allowance (2^-7). MVMUL does not sum an IEEE FP32 dot: each output is two
// lanes of eight products; a lane aligns its products to the lane's largest exponent with 10 fractional bits,
// rounds each product, sums in fixed point, then the two lanes and Dest are aligned and rounded once to FP32
// (tt-isa-documentation TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md). The 2^-7 allowance bounds the
// fixed-point lane loss plus FP32 Dest rounding on top of gamma_K.
inline constexpr double kHiFi4LaneAllowance = 1.0 / 128.0;

struct Reference {
    std::vector<float> y;           // rows * n, fp32 matmul over dequantized weights
    std::vector<double> abs_bound;  // rows * n, (gamma_K + kHiFi4LaneAllowance) * sum_k |d * q * x|
};

// raw_w: GGML Q8_0 blocks of W [n, k] row-major (row m has k/32 34-byte blocks). x: [rows, k] fp32 values.
Reference reference_matmul(
    std::span<const std::byte> raw_w, std::uint32_t k, std::uint32_t n, std::span<const float> x, std::uint32_t rows);

struct BoundCheck {
    std::size_t failures = 0;
    double max_ratio = 0.0;  // max |got - ref.y| / bound over bound > 0
    double max_abs = 0.0;
    std::size_t first_row = 0;
    std::size_t first_col = 0;
};

// Every output must satisfy |got - ref.y| <= bound (NaN and infinite outputs fail); when sum |d * q * x| is zero
// the bound is zero and the output must equal ref.y exactly.
BoundCheck check_bound(std::span<const float> got, const Reference& ref, std::uint32_t rows, std::uint32_t n);

}  // namespace ttiom::test::q8
