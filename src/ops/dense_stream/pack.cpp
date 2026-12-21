// SPDX-License-Identifier: Apache-2.0
// Adapted from src.ref/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model
// (commit c493aefb6a9ebdacf03690d87be5b30199663787), code/models/demos/blackhole/qwen36/tt/packed_matmul.py
// (Apache-2.0): pack_rotating_bank_inplace adapts the worker-major, group-K4 rotating-bank weight layout.

#include "ops/dense_stream/plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ttiom::ops {

namespace {

template <typename DstOfFn>
void permute_tiles_inplace(
    std::span<std::byte> tiles, std::size_t num_tiles, std::size_t tile_bytes, DstOfFn&& dst_of) {
    if (num_tiles <= 1) {
        return;
    }
    std::vector<std::uint8_t> visited((num_tiles + 7) / 8, 0);
    auto is_visited = [&](std::size_t i) -> bool { return (visited[i >> 3] & (1U << (i & 7U))) != 0; };
    auto mark_visited = [&](std::size_t i) { visited[i >> 3] |= static_cast<std::uint8_t>(1U << (i & 7U)); };

    std::vector<std::byte> cur(tile_bytes);
    std::vector<std::byte> next(tile_bytes);

    for (std::size_t start = 0; start < num_tiles; ++start) {
        if (is_visited(start)) {
            continue;
        }
        std::size_t dst = dst_of(start);
        if (dst == start) {
            mark_visited(start);
            continue;
        }
        std::memcpy(cur.data(), tiles.data() + start * tile_bytes, tile_bytes);
        std::size_t idx = start;
        while (!is_visited(idx)) {
            mark_visited(idx);
            dst = dst_of(idx);
            std::memcpy(next.data(), tiles.data() + dst * tile_bytes, tile_bytes);
            std::memcpy(tiles.data() + dst * tile_bytes, cur.data(), tile_bytes);
            cur.swap(next);
            idx = dst;
        }
    }
}

void check_nmajor_args(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    if (tile_bytes == 0 || kt == 0 || nt == 0 || banks == 0) {
        throw std::invalid_argument("dense_stream: pack_bank_local_nmajor requires non-zero dimensions");
    }
    const std::uint32_t nt_per_bank = (nt + banks - 1) / banks;
    const std::size_t expected = std::size_t{kt} * banks * nt_per_bank * tile_bytes;
    if (tiles.size() != expected) {
        throw std::invalid_argument("dense_stream: pack_bank_local_nmajor buffer size mismatch");
    }
}

void check_rotating_args(
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t kt,
    std::uint32_t nt,
    std::uint32_t banks,
    std::uint32_t group_k_tiles,
    std::uint32_t cols_per_worker) {
    if (tile_bytes == 0 || kt == 0 || nt == 0 || banks == 0 || group_k_tiles == 0 || cols_per_worker == 0) {
        throw std::invalid_argument("dense_stream: pack_rotating_bank requires non-zero dimensions");
    }
    if (std::uint64_t{kt} % (std::uint64_t{banks} * group_k_tiles) != 0) {
        throw std::invalid_argument("dense_stream: pack_rotating_bank requires kt % (banks * group_k_tiles) == 0");
    }
    const std::size_t expected = std::size_t{kt} * nt * tile_bytes;
    if (tiles.size() != expected) {
        throw std::invalid_argument("dense_stream: pack_rotating_bank buffer size mismatch");
    }
}

}  // namespace

void pack_bank_local_nmajor_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    check_nmajor_args(tiles, tile_bytes, kt, nt, banks);
    const std::uint32_t nt_per_bank = (nt + banks - 1) / banks;
    const std::size_t total_tiles = std::size_t{kt} * banks * nt_per_bank;
    const std::size_t valid_tiles = std::size_t{kt} * nt;
    if (valid_tiles < total_tiles) {
        std::memset(tiles.data() + valid_tiles * tile_bytes, 0, (total_tiles - valid_tiles) * tile_bytes);
    }

    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t threshold = rem * (base + 1);
    const std::uint32_t pad_cols = banks * nt_per_bank - nt;  // == (rem == 0 ? 0 : banks - rem)
    const std::size_t row_stride = std::size_t{banks} * kt;

    auto dst_of = [&](std::size_t src) -> std::size_t {
        if (src < valid_tiles) {
            const std::uint32_t k = static_cast<std::uint32_t>(src / nt);
            const std::uint32_t n = static_cast<std::uint32_t>(src % nt);
            std::uint32_t b = 0;
            std::uint32_t nl = 0;
            if (n < threshold) {
                b = n / (base + 1);
                nl = n % (base + 1);
            } else {
                const std::uint32_t off = n - threshold;
                b = rem + off / base;
                nl = off % base;
            }
            return std::size_t{nl} * row_stride + std::size_t{b} * kt + k;
        }
        const std::size_t pad_idx = src - valid_tiles;
        const std::uint32_t k = static_cast<std::uint32_t>(pad_idx / pad_cols);
        const std::uint32_t p = static_cast<std::uint32_t>(pad_idx % pad_cols);
        const std::uint32_t b = rem + p;
        const std::uint32_t nl = nt_per_bank - 1;
        return std::size_t{nl} * row_stride + std::size_t{b} * kt + k;
    };

    permute_tiles_inplace(tiles, total_tiles, tile_bytes, dst_of);
}

void unpack_bank_local_nmajor_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    check_nmajor_args(tiles, tile_bytes, kt, nt, banks);
    const std::uint32_t nt_per_bank = (nt + banks - 1) / banks;
    const std::size_t total_tiles = std::size_t{kt} * banks * nt_per_bank;
    const std::size_t valid_tiles = std::size_t{kt} * nt;
    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t pad_cols = banks * nt_per_bank - nt;
    const std::size_t row_stride = std::size_t{banks} * kt;

    auto src_of = [&](std::size_t dst) -> std::size_t {
        const std::uint32_t nl = static_cast<std::uint32_t>(dst / row_stride);
        const std::size_t in_row = dst % row_stride;
        const std::uint32_t b = static_cast<std::uint32_t>(in_row / kt);
        const std::uint32_t k = static_cast<std::uint32_t>(in_row % kt);
        const auto [valid_n, out_base] = detail::bank_n_range(nt, banks, b);
        if (nl < valid_n) {
            const std::uint32_t n = out_base + nl;
            return std::size_t{k} * nt + n;
        }
        const std::uint32_t p = b - rem;
        return valid_tiles + std::size_t{k} * pad_cols + p;
    };

    permute_tiles_inplace(tiles, total_tiles, tile_bytes, src_of);
}

void pack_rotating_bank_inplace(
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t kt,
    std::uint32_t nt,
    std::uint32_t banks,
    std::uint32_t group_k_tiles,
    std::uint32_t cols_per_worker) {
    check_rotating_args(tiles, tile_bytes, kt, nt, banks, group_k_tiles, cols_per_worker);
    const std::size_t total_tiles = std::size_t{kt} * nt;
    const std::uint32_t pages_per_worker_per_bank = (kt / banks) * cols_per_worker;

    auto dst_of = [&](std::size_t src) -> std::size_t {
        const std::uint32_t k = static_cast<std::uint32_t>(src / nt);
        const std::uint32_t n = static_cast<std::uint32_t>(src % nt);
        const std::uint32_t w = n / cols_per_worker;
        const std::uint32_t col = n % cols_per_worker;
        const std::uint32_t valid_cols = std::min(cols_per_worker, nt - w * cols_per_worker);
        const std::uint32_t g = k / group_k_tiles;
        const std::uint32_t h = k % group_k_tiles;
        const std::uint32_t bank = (w + g) % banks;
        const std::uint32_t bank_page =
            w * pages_per_worker_per_bank + (g / banks) * group_k_tiles * valid_cols + h * valid_cols + col;
        return std::size_t{bank} + std::size_t{banks} * bank_page;
    };

    permute_tiles_inplace(tiles, total_tiles, tile_bytes, dst_of);
}

void unpack_rotating_bank_inplace(
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t kt,
    std::uint32_t nt,
    std::uint32_t banks,
    std::uint32_t group_k_tiles,
    std::uint32_t cols_per_worker) {
    check_rotating_args(tiles, tile_bytes, kt, nt, banks, group_k_tiles, cols_per_worker);
    const std::size_t total_tiles = std::size_t{kt} * nt;
    const std::uint32_t pages_per_worker_per_bank = (kt / banks) * cols_per_worker;
    const std::uint32_t workers = (nt + cols_per_worker - 1) / cols_per_worker;

    auto src_of = [&](std::size_t dst) -> std::size_t {
        const std::uint32_t bank = static_cast<std::uint32_t>(dst % banks);
        const std::uint32_t bank_page = static_cast<std::uint32_t>(dst / banks);
        const std::uint32_t w = std::min(workers - 1, bank_page / pages_per_worker_per_bank);
        const std::uint32_t valid_cols = std::min(cols_per_worker, nt - w * cols_per_worker);
        const std::uint32_t rem = bank_page - w * pages_per_worker_per_bank;
        const std::uint32_t group_size = group_k_tiles * valid_cols;
        const std::uint32_t g_div_banks = rem / group_size;
        const std::uint32_t in_group = rem % group_size;
        const std::uint32_t h = in_group / valid_cols;
        const std::uint32_t col = in_group % valid_cols;
        const std::uint32_t g_mod_banks = (bank + banks - (w % banks)) % banks;
        const std::uint32_t g = g_div_banks * banks + g_mod_banks;
        const std::uint32_t k = g * group_k_tiles + h;
        const std::uint32_t n = w * cols_per_worker + col;
        return std::size_t{k} * nt + n;
    };

    permute_tiles_inplace(tiles, total_tiles, tile_bytes, src_of);
}

}  // namespace ttiom::ops
