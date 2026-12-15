// SPDX-License-Identifier: Apache-2.0

#pragma once

// The mxfp4 suites' synthetic raw block_mxfp4 records and the ggml check (findings § Error bound, float path).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "emulation.hpp"
#include "synthetic.hpp"

namespace ttiom::test::host {

inline constexpr int mxfp4_layers = 2;
inline constexpr int mxfp4_experts = 16;
inline constexpr std::size_t mxfp4_matrix_bytes = 6266880;  // 2304 × 5120 / 32 × 17 B
inline constexpr std::size_t mxfp4_record_bytes = 3 * mxfp4_matrix_bytes;

// layers × experts records at (dim, inter): per layer one raw block_mxfp4 matrix per projection (17 B / 32 weights,
// scales e in [118, 128]); expert e's matrices are rotated by 3e mod (N / 32) whole 32-row blocks
// (devexp::Matrix::shifted by 32 times that), laid out contiguously as [gate | up | down] at a 4 KiB-aligned slot
// stride.
class Mxfp4RecordSet {
public:
    Mxfp4RecordSet(int layers, int experts, int dim, int inter);
    const std::byte* record(int layer, int expert) const;
    // Expert e's fp32 weights (gguf::dequantize_row of the same raw block_mxfp4 rows).
    const ttiom::test::devexp::Expert& expert(int layer, int e) const;
    int dim() const { return dim_; }
    int inter() const { return inter_; }
    std::size_t record_bytes() const { return record_bytes_; }
    std::size_t slot_bytes() const { return slot_bytes_; }

private:
    int experts_per_layer_, dim_, inter_;
    std::size_t record_bytes_;
    std::size_t slot_bytes_;
    std::unique_ptr<AlignedBytes> records_;
    std::vector<ttiom::test::devexp::Expert> experts_;  // layer × experts
};

// 2 layers × 16 experts, real dimensions (5,120 × 2,304), built once per process (≈ 0.9 GB).
class Mxfp4Records : public Mxfp4RecordSet {
public:
    static const Mxfp4Records& get();

private:
    Mxfp4Records();
};

// Seeded bf16-exact rows of K values: normal times scale, times 2^(b mod 13 − 6) per block b of 32.
std::vector<float> mxfp4_rows(int n_rows, int K, double scale, std::uint64_t seed);

struct GgmlCheck {
    double worst = 0;  // max |y − y_ggml| ÷ bound
    long outputs = 0;  // checked
    long over = 0;     // outputs over their bound
};

// The ggml check of one raw block_mxfp4 matrix (mat, weights w [N, K]) on n_rows rows x (bf16-exact):
// mxfp4::block_matmul_rows over all n_rows at once, or with edge_only only its first and last 32-row block,
// against quantize_row_q8_0_ref + ggml_vec_dot_mxfp4_q8_0_generic on the same block_mxfp4 rows, with
// |y − y_ggml| ≤ Σ_b (ε_b + ε′_b) ‖w_b‖₁ + 2 K 2⁻²⁴ Σ_k |w_k x_k|. The reference runs on 16 threads.
GgmlCheck ggml_check(
    const std::byte* mat, const ttiom::test::devexp::Matrix& w, std::span<const float> x, int n_rows, bool edge_only);

}  // namespace ttiom::test::host
