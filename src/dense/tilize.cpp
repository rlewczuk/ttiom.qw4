// SPDX-License-Identifier: Apache-2.0

#include "dense/tilize.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "host/bfp8_face_encode.hpp"
#include "host/cpu_features.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

namespace ttiom::dense {

namespace detail {
void tilize_kn_f32_to_bfp8_avx512(
    const float* src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::uint32_t tr_begin,
    std::uint32_t tr_end,
    std::byte* out);
}  // namespace detail

namespace {

constexpr std::size_t kParallelThresholdBytes = std::size_t{4} << 20;
constexpr std::uint32_t kMaxWorkers = 8;

constexpr std::uint32_t ceil_tiles(std::uint32_t n) { return n == 0U ? 0U : ((n - 1U) / kTileDim) + 1U; }

std::size_t checked_out_bytes(std::uint32_t rt, std::uint32_t ct, std::size_t tile_bytes) {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (std::size_t{rt} > kMax / std::size_t{ct} / tile_bytes) {
        throw std::invalid_argument("tilize: output size overflows size_t");
    }
    return std::size_t{rt} * ct * tile_bytes;
}

template <typename Fn>
void parallel_range(std::uint32_t count, std::size_t work_bytes, Fn&& fn) {
    if (work_bytes < kParallelThresholdBytes || count < 4U) {
        fn(0U, count);
        return;
    }
    const std::uint32_t hw = std::max(1U, std::thread::hardware_concurrency());
    const std::uint32_t workers = std::min({count, kMaxWorkers, hw});
    if (workers <= 1U) {
        fn(0U, count);
        return;
    }
    std::exception_ptr first_error;
    std::mutex err_mu;
    std::atomic<bool> failed{false};
    auto run_slice = [&](std::uint32_t b, std::uint32_t e) {
        try {
            if (!failed.load(std::memory_order_relaxed)) {
                fn(b, e);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (!first_error) {
                first_error = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(workers - 1U);
    const auto begin_of = [&](std::uint32_t w) { return (count * w) / workers; };
    for (std::uint32_t w = 1U; w < workers; ++w) {
        threads.emplace_back(run_slice, begin_of(w), begin_of(w + 1U));
    }
    run_slice(begin_of(0U), begin_of(1U));
    for (std::thread& t : threads) {
        t.join();
    }
    if (first_error) {
        std::rethrow_exception(first_error);
    }
}

std::size_t validate_dequant(gguf::Type type, std::span<const std::byte> src, std::uint32_t rows, std::uint32_t cols) {
    if (rows == 0U || cols == 0U) {
        throw std::invalid_argument("dequantize_rows: dimensions must be non-zero");
    }
    if (type == gguf::Type::I8 || type == gguf::Type::I32 || type == gguf::Type::I64) {
        throw std::invalid_argument("dequantize_rows: unsupported integer gguf::Type");
    }
    const gguf::TypeTraits tr = gguf::traits(type);
    if (cols % tr.block_elems != 0U) {
        throw std::invalid_argument("dequantize_rows: cols is not a multiple of block_elems");
    }
    const std::size_t row_bytes = (std::size_t{cols} / tr.block_elems) * tr.block_bytes;
    if (src.size() != std::size_t{rows} * row_bytes) {
        throw std::invalid_argument("dequantize_rows: source byte size does not match rows * cols");
    }
    return row_bytes;
}

template <typename SrcT, typename DstT, typename Convert>
void tilize_nk_impl(
    const std::byte* src_base,
    std::size_t src_bytes,
    std::uint32_t R,
    std::uint32_t C,
    std::vector<std::byte>& out,
    Convert convert) {
    if (R == 0U || C == 0U) {
        throw std::invalid_argument("tilize_nk: dimensions must be non-zero");
    }
    if (src_bytes != std::size_t{R} * C * sizeof(SrcT)) {
        throw std::invalid_argument("tilize_nk: source byte size does not match R * C");
    }
    const std::uint32_t rt = ceil_tiles(R);
    const std::uint32_t ct = ceil_tiles(C);
    const std::size_t tile_bytes = std::size_t{kTileDim} * kTileDim * sizeof(DstT);
    const std::size_t face_bytes = std::size_t{kFaceDim} * kFaceDim * sizeof(DstT);
    const std::size_t out_bytes = checked_out_bytes(rt, ct, tile_bytes);
    out.resize(out_bytes);
    std::byte* dst_base = out.data();

    parallel_range(rt, out_bytes, [&](std::uint32_t tr_begin, std::uint32_t tr_end) {
        for (std::uint32_t tr = tr_begin; tr < tr_end; ++tr) {
            for (std::uint32_t tc = 0U; tc < ct; ++tc) {
                std::byte* tile_dst = dst_base + (((std::size_t{tr} * ct) + tc) * tile_bytes);
                for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                    const std::uint32_t r0 = (tr * kTileDim) + (fy * kFaceDim);
                    for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                        const std::uint32_t c0 = (tc * kTileDim) + (fx * kFaceDim);
                        const std::uint32_t f = (2U * fy) + fx;
                        std::byte* face_dst = tile_dst + (std::size_t{f} * face_bytes);
                        if (r0 >= R || c0 >= C) {
                            std::memset(face_dst, 0, face_bytes);
                            continue;
                        }
                        const std::uint32_t rmax = std::min(kFaceDim, R - r0);
                        const std::uint32_t cmax = std::min(kFaceDim, C - c0);
                        DstT face[kFaceDim][kFaceDim]{};
                        for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                            const std::byte* row_src = src_base + (((std::size_t{r0 + fr} * C) + c0) * sizeof(SrcT));
                            if constexpr (std::is_same_v<SrcT, DstT>) {
                                std::memcpy(face[fr], row_src, std::size_t{cmax} * sizeof(DstT));
                            } else {
                                SrcT tmp[kFaceDim];
                                std::memcpy(tmp, row_src, std::size_t{cmax} * sizeof(SrcT));
                                for (std::uint32_t fc = 0U; fc < cmax; ++fc) {
                                    face[fr][fc] = convert(tmp[fc]);
                                }
                            }
                        }
                        std::memcpy(face_dst, face, face_bytes);
                    }
                }
            }
        }
    });
}

template <typename SrcT, typename DstT, typename Convert>
void tilize_kn_impl(
    const std::byte* src_base,
    std::size_t src_bytes,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out,
    Convert convert) {
    if (K == 0U || padded_n == 0U || valid_n > padded_n) {
        throw std::invalid_argument("tilize_kn: invalid dimensions");
    }
    if (src_bytes != std::size_t{valid_n} * K * sizeof(SrcT)) {
        throw std::invalid_argument("tilize_kn: source byte size does not match valid_n * K");
    }
    const std::uint32_t rt = ceil_tiles(K);
    const std::uint32_t ct = ceil_tiles(padded_n);
    const std::size_t tile_bytes = std::size_t{kTileDim} * kTileDim * sizeof(DstT);
    const std::size_t face_bytes = std::size_t{kFaceDim} * kFaceDim * sizeof(DstT);
    const std::size_t out_bytes = checked_out_bytes(rt, ct, tile_bytes);
    out.resize(out_bytes);
    std::byte* dst_base = out.data();

    parallel_range(rt, out_bytes, [&](std::uint32_t tr_begin, std::uint32_t tr_end) {
        for (std::uint32_t tr = tr_begin; tr < tr_end; ++tr) {
            for (std::uint32_t tc = 0U; tc < ct; ++tc) {
                std::byte* tile_dst = dst_base + (((std::size_t{tr} * ct) + tc) * tile_bytes);
                for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                    const std::uint32_t r0 = (tr * kTileDim) + (fy * kFaceDim);
                    for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                        const std::uint32_t c0 = (tc * kTileDim) + (fx * kFaceDim);
                        const std::uint32_t f = (2U * fy) + fx;
                        std::byte* face_dst = tile_dst + (std::size_t{f} * face_bytes);
                        if (r0 >= K || c0 >= valid_n) {
                            std::memset(face_dst, 0, face_bytes);
                            continue;
                        }
                        const std::uint32_t rmax = std::min(kFaceDim, K - r0);
                        const std::uint32_t cmax = std::min(kFaceDim, valid_n - c0);
                        DstT face[kFaceDim][kFaceDim]{};
                        for (std::uint32_t fc = 0U; fc < cmax; ++fc) {
                            const std::byte* col_src = src_base + (((std::size_t{c0 + fc} * K) + r0) * sizeof(SrcT));
                            SrcT tmp[kFaceDim];
                            std::memcpy(tmp, col_src, std::size_t{rmax} * sizeof(SrcT));
                            for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                                if constexpr (std::is_same_v<SrcT, DstT>) {
                                    face[fr][fc] = tmp[fr];
                                } else {
                                    face[fr][fc] = convert(tmp[fr]);
                                }
                            }
                        }
                        std::memcpy(face_dst, face, face_bytes);
                    }
                }
            }
        }
    });
}

void pack_bfp8_face_row_scalar(
    const float* src,
    std::uint32_t K,
    std::uint32_t r,
    std::uint32_t c0,
    std::uint32_t cmax,
    std::uint8_t* exp_out,
    std::uint8_t* codes_out) {
    std::uint32_t words[host::detail::kBfp8FaceDim];
    for (std::uint32_t fc = 0; fc < kFaceDim; ++fc) {
        std::uint32_t w = 0;
        if (fc < cmax) {
            std::memcpy(&w, src + (std::size_t{c0 + fc} * K) + r, sizeof(w));
        }
        words[fc] = w;
    }
    const std::uint32_t shared = host::detail::bfp8_face_shared_exponent(words);
    if (shared == 0xFFU) {
        throw std::invalid_argument("dense: non-finite value in weight tensor");
    }
    *exp_out = static_cast<std::uint8_t>(shared);
    host::detail::bfp8_face_codes(words, shared, codes_out);
}

void tilize_kn_f32_to_bfp8_scalar(
    const float* src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::uint32_t tr_begin,
    std::uint32_t tr_end,
    std::byte* out) {
    const std::uint32_t ct = ceil_tiles(padded_n);
    for (std::uint32_t tr = tr_begin; tr < tr_end; ++tr) {
        for (std::uint32_t tc = 0U; tc < ct; ++tc) {
            auto* page = reinterpret_cast<std::uint8_t*>(out + ((std::size_t{tr} * ct + tc) * kBfp8TileBytes));
            for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                const std::uint32_t r0 = (tr * kTileDim) + (fy * kFaceDim);
                for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                    const std::uint32_t c0 = (tc * kTileDim) + (fx * kFaceDim);
                    const std::uint32_t f = (2U * fy) + fx;
                    std::uint8_t* exp_dst = page + (std::size_t{16} * f);
                    std::uint8_t* codes_dst = page + 64U + (std::size_t{256} * f);
                    if (r0 >= K || c0 >= valid_n) {
                        std::memset(exp_dst, 0, 16);
                        std::memset(codes_dst, 0, 256);
                        continue;
                    }
                    const std::uint32_t rmax = std::min(kFaceDim, K - r0);
                    const std::uint32_t cmax = std::min(kFaceDim, valid_n - c0);
                    for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                        pack_bfp8_face_row_scalar(src, K, r0 + fr, c0, cmax, exp_dst + fr, codes_dst + (16U * fr));
                    }
                    if (rmax < kFaceDim) {
                        std::memset(exp_dst + rmax, 0, kFaceDim - rmax);
                        std::memset(codes_dst + (16U * rmax), 0, 256U - (16U * rmax));
                    }
                }
            }
        }
    }
}

}  // namespace

std::uint16_t float_to_bf16_finite(float v) {
    if (!std::isfinite(v)) {
        throw std::invalid_argument("dense: non-finite value in weight tensor");
    }
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t h = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
    if ((h & 0x7F80U) == 0x7F80U) {
        throw std::invalid_argument("dense: weight value overflows bf16");
    }
    return h == 0x8000U ? std::uint16_t{0} : h;
}

float canonicalize_f32_finite(float v) {
    if (!std::isfinite(v)) {
        throw std::invalid_argument("dense: non-finite value in weight tensor");
    }
    return v == 0.0f ? 0.0f : v;
}

void dequantize_rows_to_f32(
    gguf::Type type, std::span<const std::byte> src, std::uint32_t rows, std::uint32_t cols, std::vector<float>& out) {
    const std::size_t row_bytes = validate_dequant(type, src, rows, cols);
    const std::size_t total = std::size_t{rows} * cols;
    out.resize(total);
    parallel_range(rows, total * sizeof(float), [&](std::uint32_t r_begin, std::uint32_t r_end) {
        for (std::uint32_t r = r_begin; r < r_end; ++r) {
            const std::span<const std::byte> row_src = src.subspan(std::size_t{r} * row_bytes, row_bytes);
            const std::span<float> row_dst(out.data() + (std::size_t{r} * cols), cols);
            gguf::dequantize_row(type, row_src, row_dst, cols);
            for (float& v : row_dst) {
                v = canonicalize_f32_finite(v);
            }
        }
    });
}

void dequantize_rows_to_bf16(
    gguf::Type type,
    std::span<const std::byte> src,
    std::uint32_t rows,
    std::uint32_t cols,
    std::vector<std::byte>& out) {
    const std::size_t row_bytes = validate_dequant(type, src, rows, cols);
    const std::size_t dst_row_bytes = std::size_t{cols} * sizeof(std::uint16_t);
    const std::size_t total_bytes = std::size_t{rows} * dst_row_bytes;
    out.resize(total_bytes);

    if (type == gguf::Type::BF16) {
        parallel_range(rows, total_bytes, [&](std::uint32_t r_begin, std::uint32_t r_end) {
            for (std::uint32_t r = r_begin; r < r_end; ++r) {
                const std::byte* s = src.data() + (std::size_t{r} * dst_row_bytes);
                std::byte* d = out.data() + (std::size_t{r} * dst_row_bytes);
                for (std::uint32_t c = 0U; c < cols; ++c) {
                    std::uint16_t h = 0;
                    std::memcpy(&h, s + (std::size_t{c} * sizeof(h)), sizeof(h));
                    if ((h & 0x7F80U) == 0x7F80U) {
                        throw std::invalid_argument("dense: non-finite bf16 value in weight tensor");
                    }
                    if (h == 0x8000U) {
                        h = 0U;
                    }
                    std::memcpy(d + (std::size_t{c} * sizeof(h)), &h, sizeof(h));
                }
            }
        });
        return;
    }

    parallel_range(rows, total_bytes * 2U, [&](std::uint32_t r_begin, std::uint32_t r_end) {
        std::vector<float> tmp(cols);
        for (std::uint32_t r = r_begin; r < r_end; ++r) {
            const std::span<const std::byte> row_src = src.subspan(std::size_t{r} * row_bytes, row_bytes);
            gguf::dequantize_row(type, row_src, tmp, cols);
            std::byte* d = out.data() + (std::size_t{r} * dst_row_bytes);
            for (std::uint32_t c = 0U; c < cols; ++c) {
                const std::uint16_t h = float_to_bf16_finite(tmp[c]);
                std::memcpy(d + (std::size_t{c} * sizeof(h)), &h, sizeof(h));
            }
        }
    });
}

void tilize_nk_bf16(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out) {
    tilize_nk_impl<std::uint16_t, std::uint16_t>(src.data(), src.size(), R, C, out, [](std::uint16_t v) { return v; });
}

void tilize_nk_f32(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out) {
    tilize_nk_impl<float, float>(src.data(), src.size(), R, C, out, [](float v) { return v; });
}

void tilize_nk_f32_to_bf16(std::span<const float> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out) {
    const auto bytes = std::as_bytes(src);
    tilize_nk_impl<float, std::uint16_t>(bytes.data(), bytes.size(), R, C, out, float_to_bf16_finite);
}

void tilize_kn_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out) {
    tilize_kn_impl<std::uint16_t, std::uint16_t>(
        src.data(), src.size(), K, valid_n, padded_n, out, [](std::uint16_t v) { return v; });
}

void tilize_kn_f32_to_bf16(
    std::span<const float> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out) {
    const auto bytes = std::as_bytes(src);
    tilize_kn_impl<float, std::uint16_t>(bytes.data(), bytes.size(), K, valid_n, padded_n, out, float_to_bf16_finite);
}

void tilize_kn_f32(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out) {
    tilize_kn_impl<float, float>(src.data(), src.size(), K, valid_n, padded_n, out, [](float v) { return v; });
}

void tilize_kn_f32_to_bfp8(
    std::span<const float> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out) {
    if (K == 0U || padded_n == 0U || valid_n > padded_n) {
        throw std::invalid_argument("tilize_kn: invalid dimensions");
    }
    if (src.size() != std::size_t{valid_n} * K) {
        throw std::invalid_argument("tilize_kn: source element count does not match valid_n * K");
    }
    const std::uint32_t rt = ceil_tiles(K);
    const std::uint32_t ct = ceil_tiles(padded_n);
    const std::size_t out_bytes = checked_out_bytes(rt, ct, kBfp8TileBytes);
    out.resize(out_bytes);
    std::byte* dst_base = out.data();
    const auto features = host::detail::cpu_features();
    const bool use_avx512 = features.avx512f && features.avx512bw && features.avx512vl &&
                            K <= static_cast<std::uint32_t>(std::numeric_limits<int>::max() / 15);
    parallel_range(rt, out_bytes, [&](std::uint32_t tr_begin, std::uint32_t tr_end) {
        if (use_avx512) {
            detail::tilize_kn_f32_to_bfp8_avx512(src.data(), K, valid_n, padded_n, tr_begin, tr_end, dst_base);
        } else {
            tilize_kn_f32_to_bfp8_scalar(src.data(), K, valid_n, padded_n, tr_begin, tr_end, dst_base);
        }
    });
}

}  // namespace ttiom::dense
