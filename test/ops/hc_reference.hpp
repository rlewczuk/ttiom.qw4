// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

// The TTNN composites that HC ran on before its device ops (hc_pre, hc_post), kept unchanged as the
// references of the ops' bitwise tests and of opbench. Outputs preallocated unless said otherwise.
namespace ttiom::test::hc_reference {

// Mix column c, [1,1,R,1] fp32 TILE: the tile-aligned slice of element columns [32c, 32c + 1).
// std::invalid_argument unless mix's width is a multiple of ttiom::dense::kColumnPitch.
ttnn::Tensor column(const ttnn::Tensor& mix, std::uint32_t c);

// hc::pre: a multiply and 3 addcmuls, s = 0..3 in that order.
void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out);

// hc::post: per output stream j, post[:, j] · x, then addcmuls over i = 0..3; concat, copy into out.
void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out);

}  // namespace ttiom::test::hc_reference
