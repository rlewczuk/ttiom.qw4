// SPDX-License-Identifier: Apache-2.0

#include "q8_reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ttiom::test::q8 {

namespace {

constexpr std::size_t kBlockBytes = 34;

std::uint16_t read_u16_le(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
           static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U);
}

double binary16_to_double(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1F;
    const int frac = h & 0x3FF;
    double mag = 0.0;
    if (exp == 0) {
        mag = std::ldexp(static_cast<double>(frac), -24);
    } else if (exp == 31) {
        mag = frac == 0 ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    } else {
        mag = std::ldexp(static_cast<double>(1024 + frac), exp - 25);
    }
    return sign != 0 ? -mag : mag;
}

}  // namespace

double gamma_k(std::uint32_t k) {
    const double u = std::ldexp(1.0, -24);
    const double ku = static_cast<double>(k) * u;
    return ku / (1.0 - ku);
}

Reference reference_matmul(
    std::span<const std::byte> raw_w, std::uint32_t k, std::uint32_t n, std::span<const float> x, std::uint32_t rows) {
    if (k == 0 || k % 32 != 0 || raw_w.size() != std::size_t{n} * (k / 32) * kBlockBytes) {
        throw std::invalid_argument("q8 reference: raw block span does not match [n, k]");
    }
    if (x.size() != std::size_t{rows} * k) {
        throw std::invalid_argument("q8 reference: x span does not match [rows, k]");
    }
    const std::uint32_t kt = k / 32;
    const double factor = gamma_k(k) + kHiFi4LaneAllowance;
    Reference ref;
    ref.y.resize(std::size_t{rows} * n);
    ref.abs_bound.resize(std::size_t{rows} * n);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t col = 0; col < n; ++col) {
            double acc = 0.0;
            double l1 = 0.0;
            for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
                const std::byte* block = raw_w.data() + (std::size_t{col} * kt + kt_i) * kBlockBytes;
                const double d = binary16_to_double(read_u16_le(block));
                for (std::uint32_t i = 0; i < 32; ++i) {
                    const int q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + i]));
                    const double term =
                        d * static_cast<double>(q) * static_cast<double>(x[std::size_t{r} * k + kt_i * 32 + i]);
                    acc += term;
                    l1 += std::fabs(term);
                }
            }
            const std::size_t idx = std::size_t{r} * n + col;
            ref.y[idx] = static_cast<float>(acc);
            ref.abs_bound[idx] = l1 == 0.0 ? 0.0 : factor * l1;
        }
    }
    return ref;
}

BoundCheck check_bound(std::span<const float> got, const Reference& ref, std::uint32_t rows, std::uint32_t n) {
    if (got.size() != std::size_t{rows} * n || ref.y.size() != got.size() || ref.abs_bound.size() != got.size()) {
        throw std::invalid_argument("q8 check_bound: size mismatch");
    }
    BoundCheck check;
    for (std::size_t idx = 0; idx < got.size(); ++idx) {
        const double diff = std::fabs(static_cast<double>(got[idx]) - static_cast<double>(ref.y[idx]));
        const double bound = ref.abs_bound[idx];
        // !(diff <= bound) fails NaN and infinite diffs as well as diffs above the bound.
        const bool failed = !(diff <= bound) || (bound == 0.0 && got[idx] != ref.y[idx]);
        check.max_abs = std::max(check.max_abs, diff);
        if (bound > 0.0) {
            check.max_ratio = std::max(check.max_ratio, diff / bound);
        }
        if (failed) {
            if (check.failures == 0) {
                check.first_row = idx / n;
                check.first_col = idx % n;
            }
            ++check.failures;
        }
    }
    return check;
}

}  // namespace ttiom::test::q8
