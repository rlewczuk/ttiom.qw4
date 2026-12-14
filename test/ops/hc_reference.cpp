// SPDX-License-Identifier: Apache-2.0

#include "hc_reference.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/types.hpp>

#include "dense/tensor_helpers.hpp"

namespace ttiom::test::hc_reference {

namespace {

constexpr std::uint32_t kN = 4;  // hc_mult

// Stream s of the [1,1,R,4·W] streams, [1,1,R,W], a slice.
ttnn::Tensor stream(const ttnn::Tensor& streams, std::uint32_t s) {
    const auto R = streams.logical_shape()[-2];
    const auto W = streams.logical_shape()[-1] / kN;
    return ttnn::slice(
        streams,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, s * W},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, (s + 1) * W},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

}  // namespace

ttnn::Tensor column(const ttnn::Tensor& mix, std::uint32_t c) {
    const auto R = mix.logical_shape()[-2];
    if (mix.logical_shape()[-1] % ttiom::dense::kColumnPitch != 0) {
        throw std::invalid_argument("hc_reference::column: the mix's width is not a multiple of the column pitch");
    }
    const std::uint32_t e = c * ttiom::dense::kColumnPitch;
    return ttnn::slice(
        mix,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, e},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, e + 1},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out) {
    ttnn::multiply(stream(streams, 0), column(mix, 0), std::nullopt, std::nullopt, out);
    for (std::uint32_t s = 1; s < kN; ++s) {
        ttnn::addcmul(out, stream(streams, s), column(mix, s), 1.0f, std::nullopt, out);
    }
}

void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out) {
    // The input stream loop is outermost, so each residual stream is sliced once; every y_j still adds its terms in
    // the order post · x, then i = 0..3.
    std::vector<ttnn::Tensor> y;
    y.reserve(kN);
    for (std::uint32_t j = 0; j < kN; ++j) {
        y.push_back(ttnn::multiply(x, column(post, j), ttnn::DataType::FLOAT32));
    }
    for (std::uint32_t i = 0; i < kN; ++i) {
        const ttnn::Tensor r = stream(residual, i);
        for (std::uint32_t j = 0; j < kN; ++j) {
            ttnn::addcmul(y[j], r, column(comb, (kN * i) + j), 1.0f, std::nullopt, y[j]);
        }
    }
    ttnn::copy(ttnn::concat(y, -1), out);
}

}  // namespace ttiom::test::hc_reference
