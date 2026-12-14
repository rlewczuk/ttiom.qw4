// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/kv_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4/kv_layout.hpp"

namespace ttiom::engine {

namespace {

namespace L = models::qwen4::kv_layout;

constexpr int kLayers = 40;
constexpr std::int64_t kPooledStride = 4;  // a pooled key per 4 positions, at the last of them
constexpr std::int64_t kPooled = KvPolicy::kRowAlign / kPooledStride;
constexpr int kEngramLayer = 1;

enum class Kind : std::uint64_t { kv = 1, pooled_key = 2, gdn_state = 5, index_tail = 6, engram_conv = 7 };

bool is_qsa(int layer) { return layer % 4 == 3; }  // every fourth layer; the others are Gated DeltaNet

std::uint64_t tag(Kind kind, int layer) {
    return (static_cast<std::uint64_t>(kind) << 32) | static_cast<std::uint64_t>(layer);
}

std::int64_t groups_to(std::int64_t end) { return (end + L::kGroup - 1) / L::kGroup; }

void check_range(const char* what, std::int64_t first, std::int64_t end) {
    if (first < 0 || end < first || first % L::kGroup != 0) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") are not a range from a multiple of 32");
    }
}

}  // namespace

KvPolicy KvPolicy::device(std::uint32_t format) {
    L::check_format(format);
    return KvPolicy(format, false);
}

KvPolicy KvPolicy::fake() { return KvPolicy(2, true); }

std::size_t KvPolicy::rows_bytes(std::int64_t first, std::int64_t end) const {
    check_range("rows_bytes", first, end);
    if (fake_) {
        return kFakeGroupBytes * static_cast<std::size_t>(groups_to(end) - (first / kRowAlign));
    }
    return L::rows_bytes(format_, first, end);
}

std::vector<std::byte> KvPolicy::slice_rows(
    std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const {
    check_range("slice_rows", begin, end);
    check_range("slice_rows", first, end);
    if (first < begin || rows.size() != rows_bytes(begin, end)) {
        throw std::invalid_argument(
            "qwen4 slice_rows: rows [" + std::to_string(first) + ", " + std::to_string(end) + ") of [" +
            std::to_string(begin) + ", " + std::to_string(end) + ") in " + std::to_string(rows.size()) + " bytes");
    }
    if (fake_) {
        const auto skip =
            static_cast<std::ptrdiff_t>(kFakeGroupBytes * static_cast<std::size_t>((first - begin) / kRowAlign));
        return {rows.begin() + skip, rows.end()};
    }
    const auto all = static_cast<std::size_t>(groups_to(end) - (begin / L::kGroup));
    const auto skip = static_cast<std::size_t>((first - begin) / L::kGroup);
    const std::size_t kv = L::kv_group_bytes(format_), pooled = L::pooled_row_bytes(format_);
    std::vector<std::byte> out;
    out.reserve(rows_bytes(first, end));
    const std::byte* p = rows.data();
    const auto take = [&](std::size_t unit, std::size_t count, std::size_t dropped) {
        out.insert(out.end(), p + (dropped * unit), p + (count * unit));
        p += count * unit;
    };
    for (int l = 0; l < L::kQsaLayers; ++l) {
        for (int part = 0; part < 2 * L::kKvHeads; ++part) {
            take(kv, all, skip);
        }
        const auto per = static_cast<std::size_t>(L::kPooledPerGroup);
        take(pooled, all * per, skip * per);
    }
    return out;
}

std::size_t KvPolicy::point_bytes(std::int64_t R) const {
    if (R < 0) {
        throw std::invalid_argument("qwen4 point_bytes: R " + std::to_string(R) + " < 0");
    }
    return fake_ ? kFakePointCells * kFakeCellBytes : L::kPointBytes;
}

std::vector<FakeCell> KvPolicy::fake_row_cells(std::int64_t first, std::int64_t end) {
    check_range("fake_row_cells", first, end);
    std::vector<FakeCell> cells;
    const std::size_t n_bytes = kFakeGroupBytes * static_cast<std::size_t>(groups_to(end) - (first / kRowAlign));
    cells.reserve(n_bytes / kFakeCellBytes);
    const auto at = [&](std::int64_t p) { return p < end ? p : -1; };
    for (std::int64_t g = first / kRowAlign; g < groups_to(end); ++g) {
        for (int layer = 0; layer < kLayers; ++layer) {
            if (!is_qsa(layer)) {
                continue;
            }
            for (std::int64_t j = 0; j < kRowAlign; ++j) {
                cells.push_back({.tag = tag(Kind::kv, layer), .position = at((g * kRowAlign) + j)});
            }
            for (std::int64_t j = 0; j < kPooled; ++j) {
                cells.push_back(
                    {.tag = tag(Kind::pooled_key, layer),
                     .position = at((g * kRowAlign) + (kPooledStride * j) + kPooledStride - 1)});
            }
        }
    }
    return cells;
}

std::vector<FakeCell> KvPolicy::fake_point_cells(std::int64_t R) {
    if (R < 0) {
        throw std::invalid_argument("qwen4 fake_point_cells: R " + std::to_string(R) + " < 0");
    }
    std::vector<FakeCell> cells;
    cells.reserve(kFakePointCells);
    const std::int64_t p = R - 1;  // -1 at R = 0: zeros
    for (int layer = 0; layer < kLayers; ++layer) {
        if (!is_qsa(layer)) {
            cells.push_back({.tag = tag(Kind::gdn_state, layer), .position = p});
        }
    }
    for (int layer = 0; layer < kLayers; ++layer) {
        if (is_qsa(layer)) {
            cells.push_back({.tag = tag(Kind::index_tail, layer), .position = p});
        }
    }
    cells.push_back({.tag = tag(Kind::engram_conv, kEngramLayer), .position = p});
    return cells;
}

}  // namespace ttiom::engine
