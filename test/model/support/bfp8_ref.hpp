// SPDX-License-Identifier: Apache-2.0

#pragma once

// Independent host BFP8_B tile unpacker and FP64 reference math for device stage tests.
// Unpacks 1,088-byte logical BFP8_B tiles (docs/formats.md) directly from GgufTensorSpec::produce_pages
// and evaluates FP64 matmuls / norms so device stages are verified against their actual packed weights
// within the respective op test bounds (test/ops/).

#include "dense/weights.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ttiom::test::qwen4::bfp8_ref {

inline constexpr std::uint32_t kTileDim = 32U;
inline constexpr std::uint32_t kFaceDim = 16U;
inline constexpr std::size_t kBfp8TileBytes = 1088U;

// Unpacks [K, N] logical BFP8_B tiles (row-major tile order, 4-face TT layout, 1,088 B/tile) to row-major FP32 [K, N].
inline std::vector<float> unpack_bfp8_kn_to_f32(std::span<const std::byte> pages, std::uint32_t K, std::uint32_t N) {
    const std::uint32_t rt = (K + kTileDim - 1U) / kTileDim;
    const std::uint32_t ct = (N + kTileDim - 1U) / kTileDim;
    const std::size_t want_bytes = std::size_t{rt} * ct * kBfp8TileBytes;
    if (pages.size() != want_bytes) {
        throw std::invalid_argument(
            "bfp8_ref::unpack_bfp8_kn_to_f32: byte count " + std::to_string(pages.size()) +
            " != " + std::to_string(want_bytes));
    }
    std::vector<float> out(std::size_t{K} * N, 0.0f);
    const auto* base = reinterpret_cast<const std::uint8_t*>(pages.data());
    for (std::uint32_t tr = 0U; tr < rt; ++tr) {
        for (std::uint32_t tc = 0U; tc < ct; ++tc) {
            const std::uint8_t* page = base + ((std::size_t{tr} * ct + tc) * kBfp8TileBytes);
            for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                const std::uint32_t r0 = tr * kTileDim + fy * kFaceDim;
                for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                    const std::uint32_t c0 = tc * kTileDim + fx * kFaceDim;
                    const std::uint32_t f = 2U * fy + fx;
                    const std::uint8_t* exp_src = page + std::size_t{16U} * f;
                    const std::uint8_t* codes_src = page + 64U + std::size_t{256U} * f;
                    const std::uint32_t rmax = r0 < K ? std::min(kFaceDim, K - r0) : 0U;
                    const std::uint32_t cmax = c0 < N ? std::min(kFaceDim, N - c0) : 0U;
                    for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                        const std::uint8_t exp = exp_src[fr];
                        if (exp == 0U) {
                            continue;
                        }
                        const int shift = static_cast<int>(exp) - 127 - 6;
                        float* dst_row = out.data() + std::size_t{r0 + fr} * N + c0;
                        const std::uint8_t* code_row = codes_src + std::size_t{16U} * fr;
                        for (std::uint32_t fc = 0U; fc < cmax; ++fc) {
                            const std::uint8_t c = code_row[fc];
                            const std::uint8_t mag = c & 0x7FU;
                            if (mag == 0U) {
                                continue;
                            }
                            const float v = std::ldexp(static_cast<float>(mag), shift);
                            dst_row[fc] = (c & 0x80U) != 0U ? -v : v;
                        }
                    }
                }
            }
        }
    }
    return out;
}

inline const ttiom::dense::GgufTensorSpec& find_spec(const ttiom::dense::GgufUploadPlan& plan, std::string_view name) {
    for (const auto& sp : plan.tensors) {
        if (sp.internal_name == name) {
            return sp;
        }
    }
    throw std::invalid_argument("bfp8_ref::find_spec: missing spec " + std::string(name));
}

// Produces logical BFP8_B pages for a single-chunk spec and unpacks to [rows, cols] row-major FP32.
inline std::vector<float> unpack_spec_bfp8(const GgufSet& gguf, const ttiom::dense::GgufTensorSpec& spec) {
    std::vector<std::byte> pages;
    spec.produce_pages(gguf, 0U, spec.cols, pages);
    return unpack_bfp8_kn_to_f32(pages, spec.rows, spec.cols);
}

// Evaluates y[i, c] = sum_k x[row_ids[i], k] * w_kn[k, c] in FP64 for selected rows.
inline std::vector<float> matmul_rows_fp64(
    std::span<const float> x,
    std::span<const float> w_kn,
    std::span<const std::uint32_t> row_ids,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t col_begin = 0U,
    std::uint32_t col_count = 0U) {
    const std::uint32_t out_n = col_count == 0U ? N : col_count;
    std::vector<float> y(row_ids.size() * out_n, 0.0f);
    std::vector<double> acc(out_n, 0.0);
    for (std::size_t ri = 0; ri < row_ids.size(); ++ri) {
        const float* x_row = x.data() + std::size_t{row_ids[ri]} * K;
        float* y_row = y.data() + ri * out_n;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (std::uint32_t k = 0U; k < K; ++k) {
            const double xv = static_cast<double>(x_row[k]);
            const float* w_row = w_kn.data() + std::size_t{k} * N + col_begin;
            for (std::uint32_t c = 0U; c < out_n; ++c) {
                acc[c] += xv * static_cast<double>(w_row[c]);
            }
        }
        for (std::uint32_t c = 0U; c < out_n; ++c) {
            y_row[c] = static_cast<float>(acc[c]);
        }
    }
    return y;
}

// Streams a potentially large chunked BFP8_B spec (e.g. lm_head.weight) and computes x[row_ids] @ W in FP64.
inline std::vector<float> matmul_chunked_bfp8_spec_fp64(
    const GgufSet& gguf,
    const ttiom::dense::GgufTensorSpec& spec,
    std::span<const float> x,
    std::span<const std::uint32_t> row_ids,
    std::uint32_t max_cols = 0U,
    std::uint32_t col_begin = 0U) {
    const std::uint32_t avail_cols = col_begin < spec.cols ? spec.cols - col_begin : 0U;
    const std::uint32_t total_cols = max_cols == 0U ? avail_cols : std::min(max_cols, avail_cols);
    const std::uint32_t step_cols = 32768U;
    std::vector<float> y(row_ids.size() * total_cols, 0.0f);
    std::vector<std::byte> pages;
    for (std::uint32_t c0 = 0U; c0 < total_cols; c0 += step_cols) {
        const std::uint32_t cnt = std::min(step_cols, total_cols - c0);
        const std::uint32_t padded_cnt = ((cnt + kTileDim - 1U) / kTileDim) * kTileDim;
        spec.produce_pages(gguf, col_begin + c0, padded_cnt, pages);
        const std::vector<float> w_chunk = unpack_bfp8_kn_to_f32(pages, spec.rows, padded_cnt);
        std::vector<double> acc(cnt, 0.0);
        for (std::size_t ri = 0; ri < row_ids.size(); ++ri) {
            const float* x_row = x.data() + std::size_t{row_ids[ri]} * spec.rows;
            float* y_row = y.data() + ri * total_cols + c0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (std::uint32_t k = 0U; k < spec.rows; ++k) {
                const double xv = static_cast<double>(x_row[k]);
                const float* w_row = w_chunk.data() + std::size_t{k} * padded_cnt;
                for (std::uint32_t c = 0U; c < cnt; ++c) {
                    acc[c] += xv * static_cast<double>(w_row[c]);
                }
            }
            for (std::uint32_t c = 0U; c < cnt; ++c) {
                y_row[c] = static_cast<float>(acc[c]);
            }
        }
    }
    return y;
}

inline std::vector<float> gather_rows(
    std::span<const float> src, std::span<const std::uint32_t> row_ids, std::uint32_t stride, std::uint32_t cols) {
    std::vector<float> out(row_ids.size() * cols);
    for (std::size_t ri = 0; ri < row_ids.size(); ++ri) {
        std::copy_n(src.data() + std::size_t{row_ids[ri]} * stride, cols, out.data() + ri * cols);
    }
    return out;
}

inline std::vector<float> dequant_gguf_f32(const GgufSet& gguf, std::string_view name) {
    const auto st = gguf.find(name);
    if (!st) {
        throw std::invalid_argument("bfp8_ref::dequant_gguf_f32: missing tensor " + std::string(name));
    }
    std::uint64_t total = 1;
    for (std::uint64_t d : st->info->ne) {
        total *= d;
    }
    const std::uint32_t cols = static_cast<std::uint32_t>(st->info->ne.front());
    const std::uint32_t rows = static_cast<std::uint32_t>(total / cols);
    const gguf::TypeTraits tr = gguf::traits(st->info->type);
    const std::size_t row_bytes = (std::size_t{cols} / tr.block_elems) * tr.block_bytes;
    io::AlignedBuffer buf;
    const std::span<const std::byte> raw = gguf.read(FileRange{st->shard, st->info->offset, row_bytes * rows}, buf);
    std::vector<float> out(total);
    for (std::uint32_t r = 0U; r < rows; ++r) {
        gguf::dequantize_row(
            st->info->type,
            raw.subspan(std::size_t{r} * row_bytes, row_bytes),
            std::span<float>(out.data() + std::size_t{r} * cols, cols),
            cols);
    }
    return out;
}

inline std::vector<float> rmsnorm_groups_fp64(
    std::span<const float> x,
    std::span<const float> weight,
    std::uint32_t rows,
    std::uint32_t groups,
    std::uint32_t group_dim,
    float eps,
    bool weight_per_group = false) {
    const std::uint32_t row_dim = groups * group_dim;
    std::vector<float> out(std::size_t{rows} * row_dim);
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t g = 0U; g < groups; ++g) {
            const std::size_t base = std::size_t{r} * row_dim + std::size_t{g} * group_dim;
            const std::size_t w_base = weight_per_group ? std::size_t{g} * group_dim : 0U;
            double ss = 0.0;
            for (std::uint32_t i = 0U; i < group_dim; ++i) {
                const double v = static_cast<double>(x[base + i]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(group_dim) + static_cast<double>(eps));
            for (std::uint32_t i = 0U; i < group_dim; ++i) {
                out[base + i] = static_cast<float>(
                    static_cast<double>(x[base + i]) * inv * static_cast<double>(weight[w_base + i]));
            }
        }
    }
    return out;
}

inline double rel_l2(std::span<const float> got, std::span<const float> ref) {
    if (got.size() != ref.size()) {
        throw std::invalid_argument("bfp8_ref::rel_l2: size mismatch");
    }
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(err_sq / std::max(ref_sq, 1e-30));
}

inline double cos_sim(std::span<const float> got, std::span<const float> ref) {
    if (got.size() != ref.size()) {
        throw std::invalid_argument("bfp8_ref::cos_sim: size mismatch");
    }
    double dot = 0.0;
    double a2 = 0.0;
    double b2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = static_cast<double>(ref[i]);
        dot += a * b;
        a2 += a * a;
        b2 += b * b;
    }
    return dot / std::max(std::sqrt(a2 * b2), 1e-30);
}

inline double pearson_pcc(std::span<const float> got, std::span<const float> ref) {
    if (got.size() != ref.size() || got.empty()) {
        throw std::invalid_argument("bfp8_ref::pearson_pcc: size mismatch");
    }
    double mg = 0.0;
    double mr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        mg += static_cast<double>(got[i]);
        mr += static_cast<double>(ref[i]);
    }
    mg /= static_cast<double>(got.size());
    mr /= static_cast<double>(ref.size());
    double num = 0.0;
    double dg2 = 0.0;
    double dr2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double dg = static_cast<double>(got[i]) - mg;
        const double dr = static_cast<double>(ref[i]) - mr;
        num += dg * dr;
        dg2 += dg * dg;
        dr2 += dr * dr;
    }
    return num / std::max(std::sqrt(dg2 * dr2), 1e-30);
}

}  // namespace ttiom::test::qwen4::bfp8_ref
