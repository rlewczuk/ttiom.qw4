// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/router_proj.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ttiom::ops {

namespace {

// In-place cycle-following permutation with strictly 1-tile scratch and a visited bitset.
// For every index dst in [0, num_tiles), moves the tile originally at src_of(dst) into dst.
template <typename SrcOfFn>
void permute_tiles_inplace(
    std::span<std::byte> tiles, std::size_t num_tiles, std::size_t tile_bytes, SrcOfFn&& src_of) {
    if (num_tiles <= 1U) {
        return;
    }
    std::vector<std::uint8_t> visited((num_tiles + 7U) / 8U, 0U);
    auto is_visited = [&](std::size_t i) -> bool { return (visited[i >> 3U] & (1U << (i & 7U))) != 0U; };
    auto mark_visited = [&](std::size_t i) { visited[i >> 3U] |= static_cast<std::uint8_t>(1U << (i & 7U)); };

    std::vector<std::byte> scratch(tile_bytes);
    for (std::size_t start = 0U; start < num_tiles; ++start) {
        if (is_visited(start)) {
            continue;
        }
        const std::size_t first_src = src_of(start);
        if (first_src == start) {
            mark_visited(start);
            continue;
        }
        std::memcpy(scratch.data(), tiles.data() + start * tile_bytes, tile_bytes);
        std::size_t cur = start;
        while (true) {
            mark_visited(cur);
            const std::size_t src = src_of(cur);
            if (src == start) {
                std::memcpy(tiles.data() + cur * tile_bytes, scratch.data(), tile_bytes);
                break;
            }
            std::memcpy(tiles.data() + cur * tile_bytes, tiles.data() + src * tile_bytes, tile_bytes);
            cur = src;
        }
    }
}

void validate_pack_args(std::span<std::byte> tiles, std::size_t tile_bytes, const RouterProjPlan& plan) {
    if (tile_bytes == 0U) {
        throw std::invalid_argument("router_proj: tile_bytes must be non-zero");
    }
    if (plan.kt == 0U || plan.nt != kRouterProjN / kRouterProjTile || plan.banks == 0U || plan.cores_per_bank == 0U ||
        plan.total_cores != plan.banks * plan.cores_per_bank || plan.kt % plan.total_cores != 0U ||
        plan.kt_per_bank != plan.kt / plan.banks || plan.kt_per_worker != plan.kt / plan.total_cores) {
        throw std::invalid_argument("router_proj: invalid RouterProjPlan for weight packing");
    }
    const std::size_t total_tiles = std::size_t{plan.kt} * plan.nt;
    if (total_tiles > std::numeric_limits<std::size_t>::max() / tile_bytes) {
        throw std::invalid_argument("router_proj: weight buffer size overflow");
    }
    if (tiles.size() != total_tiles * tile_bytes) {
        throw std::invalid_argument("router_proj: weight buffer size mismatch");
    }
}

}  // namespace

void pack_router_proj_weight_inplace(std::span<std::byte> tiles, std::size_t tile_bytes, const RouterProjPlan& plan) {
    validate_pack_args(tiles, tile_bytes, plan);
    const std::size_t total_tiles = std::size_t{plan.kt} * plan.nt;
    const std::uint32_t worker_tiles = plan.nt * plan.kt_per_worker;

    // Destination index `dst` in [NT, KT] WIDTH_SHARDED host buffer maps to bank `b`, bank offset `t`,
    // which holds worker `idx`'s tile (n, j) originating from logical [KT, NT] tile `k * nt + n`.
    auto src_of = [&](std::size_t dst) -> std::size_t {
        const auto r_sh = static_cast<std::uint32_t>(dst / plan.kt);
        const auto col = static_cast<std::uint32_t>(dst % plan.kt);
        const std::uint32_t b = col / plan.kt_per_bank;
        const std::uint32_t c_sh = col % plan.kt_per_bank;
        const std::uint32_t t = r_sh * plan.kt_per_bank + c_sh;
        const std::uint32_t idx = t / worker_tiles;
        const std::uint32_t rem = t % worker_tiles;
        const std::uint32_t n = rem / plan.kt_per_worker;
        const std::uint32_t j = rem % plan.kt_per_worker;
        const std::uint32_t cid = b * plan.cores_per_bank + idx;
        const std::uint32_t k = cid * plan.kt_per_worker + j;
        return std::size_t{k} * plan.nt + n;
    };
    permute_tiles_inplace(tiles, total_tiles, tile_bytes, src_of);
}

void unpack_router_proj_weight_inplace(std::span<std::byte> tiles, std::size_t tile_bytes, const RouterProjPlan& plan) {
    validate_pack_args(tiles, tile_bytes, plan);
    const std::size_t total_tiles = std::size_t{plan.kt} * plan.nt;
    const std::uint32_t worker_tiles = plan.nt * plan.kt_per_worker;

    // Logical [KT, NT] index `src = k * nt + n` comes from packed WIDTH_SHARDED [NT, KT] index `dst`.
    auto src_of = [&](std::size_t logical) -> std::size_t {
        const auto k = static_cast<std::uint32_t>(logical / plan.nt);
        const auto n = static_cast<std::uint32_t>(logical % plan.nt);
        const std::uint32_t cid = k / plan.kt_per_worker;
        const std::uint32_t j = k % plan.kt_per_worker;
        const std::uint32_t b = cid / plan.cores_per_bank;
        const std::uint32_t idx = cid % plan.cores_per_bank;
        const std::uint32_t t = idx * worker_tiles + n * plan.kt_per_worker + j;
        const std::uint32_t r_sh = t / plan.kt_per_bank;
        const std::uint32_t c_sh = t % plan.kt_per_bank;
        return std::size_t{r_sh} * plan.kt + b * plan.kt_per_bank + c_sh;
    };
    permute_tiles_inplace(tiles, total_tiles, tile_bytes, src_of);
}

}  // namespace ttiom::ops
