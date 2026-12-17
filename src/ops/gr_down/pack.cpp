// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_down.hpp"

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

void check_pack_args(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    if (tile_bytes == 0 || kt == 0 || nt == 0 || banks == 0) {
        throw std::invalid_argument("gr_down: pack_gr_down requires non-zero dimensions");
    }
    if (kt % banks != 0) {
        throw std::invalid_argument("gr_down: pack_gr_down requires kt % banks == 0");
    }
    const std::size_t expected = std::size_t{kt} * nt * tile_bytes;
    if (tiles.size() != expected) {
        throw std::invalid_argument("gr_down: pack_gr_down buffer size mismatch");
    }
}

}  // namespace

void pack_gr_down_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    check_pack_args(tiles, tile_bytes, kt, nt, banks);
    const std::size_t total_tiles = std::size_t{kt} * nt;
    auto dst_of = [&](std::size_t src) -> std::size_t {
        const std::uint32_t k = static_cast<std::uint32_t>(src / nt);
        const std::uint32_t n = static_cast<std::uint32_t>(src % nt);
        return std::size_t{n} * kt + k;
    };
    permute_tiles_inplace(tiles, total_tiles, tile_bytes, dst_of);
}

void unpack_gr_down_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    check_pack_args(tiles, tile_bytes, kt, nt, banks);
    const std::size_t total_tiles = std::size_t{kt} * nt;
    auto src_of = [&](std::size_t dst) -> std::size_t {
        const std::uint32_t n = static_cast<std::uint32_t>(dst / kt);
        const std::uint32_t k = static_cast<std::uint32_t>(dst % kt);
        return std::size_t{k} * nt + n;
    };
    permute_tiles_inplace(tiles, total_tiles, tile_bytes, src_of);
}

}  // namespace ttiom::ops
