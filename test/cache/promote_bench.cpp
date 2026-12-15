// SPDX-License-Identifier: Apache-2.0

// Throughput micro-benchmark for on-the-fly Promotion staging converters on one full
// Qwen4-35B-A3B Routed Expert (gate [512, 2048], up [512, 2048], down [2048, 512]):
//   - MXFP4 -> bfp4_b Coded Form (1,671,168 B/expert)
//   - Q8_0 / Q4_K / BF16 -> uniform bfp8_b (3,342,336 B/expert)
// Built executable, not registered as a ctest.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "cache/bfp8_coded.hpp"
#include "cache/mxfp4_coded.hpp"
#include "host/cpu_features.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

using namespace ttiom::cache::detail;
using ttiom::gguf::Type;

namespace {

constexpr std::size_t kHidden = 2048;
constexpr std::size_t kInter = 512;

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

void write_valid_fp16(std::byte* dst, std::uint64_t& state) {
    const auto exp = static_cast<std::uint16_t>(7U + (splitmix64(state) % 11U));
    const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x03FFU);
    const std::uint16_t h = static_cast<std::uint16_t>((exp << 10U) | man);
    std::memcpy(dst, &h, 2);
}

void write_valid_bf16(std::byte* dst, std::uint64_t& state) {
    const std::uint16_t sign = (splitmix64(state) & 1U) != 0 ? 0x8000U : 0x0000U;
    const auto exp = static_cast<std::uint16_t>(115U + (splitmix64(state) % 24U));
    const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x7FU);
    const std::uint16_t b = static_cast<std::uint16_t>(sign | (exp << 7U) | man);
    std::memcpy(dst, &b, 2);
}

void fill_matrix(Type type, std::span<std::byte> dst, std::uint64_t seed) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t blocks = dst.size() / tr.block_bytes;
    std::uint64_t state = seed;
    for (std::size_t i = 0; i < dst.size(); ++i) {
        dst[i] = static_cast<std::byte>(splitmix64(state) & 0xFFU);
    }
    for (std::size_t b = 0; b < blocks; ++b) {
        std::byte* blk = dst.data() + b * tr.block_bytes;
        switch (type) {
            case Type::MXFP4:
                blk[0] = static_cast<std::byte>(
                    kMinValidScale + (splitmix64(state) % (kMaxValidScale - kMinValidScale + 1)));
                break;
            case Type::BF16: write_valid_bf16(blk, state); break;
            case Type::Q8_0: write_valid_fp16(blk, state); break;
            case Type::Q4_K:
                write_valid_fp16(blk, state);
                write_valid_fp16(blk + 2, state);
                break;
            default: break;
        }
    }
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

bool bytes_equal(std::span<const std::byte> a, std::span<const std::byte> b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

void bench_mxfp4() {
    constexpr std::size_t kMatBytes = kInter * (kHidden / kMxfp4BlockElems) * kMxfp4BlockBytes;  // 557,056 B
    constexpr std::size_t kExpertBytes = 3 * kMatBytes;                                          // 1,671,168 B

    ttiom::io::AlignedBuffer gate_in(kMatBytes), up_in(kMatBytes), down_in(kMatBytes);
    ttiom::io::AlignedBuffer gate_s(kMatBytes), up_s(kMatBytes), down_s(kMatBytes);
    ttiom::io::AlignedBuffer gate_a(kMatBytes), up_a(kMatBytes), down_a(kMatBytes);

    fill_matrix(Type::MXFP4, gate_in.span().first(kMatBytes), 1);
    fill_matrix(Type::MXFP4, up_in.span().first(kMatBytes), 2);
    fill_matrix(Type::MXFP4, down_in.span().first(kMatBytes), 3);

    auto run_scalar = [&] {
        if (mxfp4_strips_to_coded_scalar(gate_in.span().first(kMatBytes), gate_s.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_scalar(up_in.span().first(kMatBytes), up_s.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_scalar(down_in.span().first(kMatBytes), down_s.span().first(kMatBytes), kInter)) {
            std::fprintf(stderr, "MXFP4 scalar conversion unexpectedly failed\n");
            std::exit(1);
        }
    };

    const double scalar_ms = bench_ms(run_scalar, 5, 40);
    const double scalar_gbs = (static_cast<double>(kExpertBytes) / 1e9) / (scalar_ms / 1e3);
    std::printf("[MXFP4 -> bfp4_b]  scalar: %.3f ms/expert (%.2f GB/s, %zu B)\n", scalar_ms, scalar_gbs, kExpertBytes);

    const auto f = ttiom::host::detail::cpu_features();
    if (!f.avx512f || !f.avx512bw || !f.avx512vl) {
        std::printf("[MXFP4 -> bfp4_b]  avx512: skipped\n");
        return;
    }

    auto run_avx512 = [&] {
        if (mxfp4_strips_to_coded_avx512(gate_in.span().first(kMatBytes), gate_a.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_avx512(up_in.span().first(kMatBytes), up_a.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_avx512(down_in.span().first(kMatBytes), down_a.span().first(kMatBytes), kInter)) {
            std::fprintf(stderr, "MXFP4 avx512 conversion unexpectedly failed\n");
            std::exit(1);
        }
    };

    const double avx_ms = bench_ms(run_avx512, 10, 200);
    const double avx_gbs = (static_cast<double>(kExpertBytes) / 1e9) / (avx_ms / 1e3);
    std::printf(
        "[MXFP4 -> bfp4_b]  avx512: %.3f ms/expert (%.2f GB/s, %.2fx speedup)\n", avx_ms, avx_gbs, scalar_ms / avx_ms);

    if (!bytes_equal(gate_s.span().first(kMatBytes), gate_a.span().first(kMatBytes)) ||
        !bytes_equal(up_s.span().first(kMatBytes), up_a.span().first(kMatBytes)) ||
        !bytes_equal(down_s.span().first(kMatBytes), down_a.span().first(kMatBytes))) {
        std::fprintf(stderr, "ERROR: MXFP4 avx512 output differs from scalar!\n");
        std::exit(1);
    }
}

void bench_bfp8(Type type) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t in_mat_bytes = kInter * (kHidden / tr.block_elems) * tr.block_bytes;
    constexpr std::size_t kOutMatBytes = (kInter / 32) * bfp8_strip_bytes(kHidden);  // 1,114,112 B
    const std::size_t in_expert_bytes = 3 * in_mat_bytes;
    constexpr std::size_t kOutExpertBytes = 3 * kOutMatBytes;  // 3,342,336 B

    ttiom::io::AlignedBuffer gate_in(in_mat_bytes), up_in(in_mat_bytes), down_in(in_mat_bytes);
    ttiom::io::AlignedBuffer gate_s(kOutMatBytes), up_s(kOutMatBytes), down_s(kOutMatBytes);
    ttiom::io::AlignedBuffer gate_a(kOutMatBytes), up_a(kOutMatBytes), down_a(kOutMatBytes);

    fill_matrix(type, gate_in.span().first(in_mat_bytes), 10 + static_cast<std::uint64_t>(type));
    fill_matrix(type, up_in.span().first(in_mat_bytes), 20 + static_cast<std::uint64_t>(type));
    fill_matrix(type, down_in.span().first(in_mat_bytes), 30 + static_cast<std::uint64_t>(type));

    const auto name = ttiom::gguf::type_name(type);

    auto run_scalar = [&] {
        if (bfp8_strips_from_gguf_scalar(
                type, gate_in.span().first(in_mat_bytes), gate_s.span().first(kOutMatBytes), kHidden) ||
            bfp8_strips_from_gguf_scalar(
                type, up_in.span().first(in_mat_bytes), up_s.span().first(kOutMatBytes), kHidden) ||
            bfp8_strips_from_gguf_scalar(
                type, down_in.span().first(in_mat_bytes), down_s.span().first(kOutMatBytes), kInter)) {
            std::fprintf(
                stderr, "%.*s scalar conversion unexpectedly failed\n", static_cast<int>(name.size()), name.data());
            std::exit(1);
        }
    };

    const double scalar_ms = bench_ms(run_scalar, 3, 20);
    const double scalar_out_gbs = (static_cast<double>(kOutExpertBytes) / 1e9) / (scalar_ms / 1e3);
    std::printf(
        "[%-5.*s -> bfp8_b]  scalar: %.3f ms/expert (%.2f GB/s out, in=%zu B, out=%zu B)\n",
        static_cast<int>(name.size()),
        name.data(),
        scalar_ms,
        scalar_out_gbs,
        in_expert_bytes,
        kOutExpertBytes);

    const auto f = ttiom::host::detail::cpu_features();
    if (!f.avx512f || !f.avx512bw || !f.avx512vl || !f.f16c) {
        std::printf("[%-5.*s -> bfp8_b]  avx512: skipped\n", static_cast<int>(name.size()), name.data());
        return;
    }

    auto run_avx512 = [&] {
        if (bfp8_strips_from_gguf_avx512(
                type, gate_in.span().first(in_mat_bytes), gate_a.span().first(kOutMatBytes), kHidden) ||
            bfp8_strips_from_gguf_avx512(
                type, up_in.span().first(in_mat_bytes), up_a.span().first(kOutMatBytes), kHidden) ||
            bfp8_strips_from_gguf_avx512(
                type, down_in.span().first(in_mat_bytes), down_a.span().first(kOutMatBytes), kInter)) {
            std::fprintf(
                stderr, "%.*s avx512 conversion unexpectedly failed\n", static_cast<int>(name.size()), name.data());
            std::exit(1);
        }
    };

    const double avx_ms = bench_ms(run_avx512, 5, 100);
    const double avx_out_gbs = (static_cast<double>(kOutExpertBytes) / 1e9) / (avx_ms / 1e3);
    std::printf(
        "[%-5.*s -> bfp8_b]  avx512: %.3f ms/expert (%.2f GB/s out, %.2fx speedup)\n",
        static_cast<int>(name.size()),
        name.data(),
        avx_ms,
        avx_out_gbs,
        scalar_ms / avx_ms);

    if (!bytes_equal(gate_s.span().first(kOutMatBytes), gate_a.span().first(kOutMatBytes)) ||
        !bytes_equal(up_s.span().first(kOutMatBytes), up_a.span().first(kOutMatBytes)) ||
        !bytes_equal(down_s.span().first(kOutMatBytes), down_a.span().first(kOutMatBytes))) {
        std::fprintf(
            stderr, "ERROR: %.*s avx512 output differs from scalar!\n", static_cast<int>(name.size()), name.data());
        std::exit(1);
    }
}

}  // namespace

int main() {
    bench_mxfp4();
    for (const Type type : {Type::Q8_0, Type::Q4_K, Type::BF16}) {
        bench_bfp8(type);
    }
    std::printf("verify: bitwise identical across all benchmarked formats\n");
    return 0;
}
