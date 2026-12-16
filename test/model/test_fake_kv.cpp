// SPDX-License-Identifier: Apache-2.0

// Qwen's fake Prompt Cache rules and reach (007-QWEN4-35B/QWEN-CODEC spec § Fake Qwen): sizes against the Spec's
// literals (10 QSA layers × (32 + 8) rows × 16 B a group, a 41-row point) and the cells; the reach rule is
// test_kv_policy.cpp's.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "ttiom/engine/kv_policy.hpp"

namespace {

using ttiom::engine::FakeCell;
using ttiom::engine::KvPolicy;

std::uint64_t kind_of(const FakeCell& c) { return c.tag >> 32; }
std::uint64_t layer_of(const FakeCell& c) { return c.tag & 0xFFFFFFFFULL; }

}  // namespace

TEST_CASE("Qwen fake KV: format 2, rows in whole 32-position groups of 6,400 B") {
    const KvPolicy p = KvPolicy::fake();
    CHECK(p.format() == 2);
    CHECK(p.row_align() == 32);
    CHECK(p.rows_bytes(0, 0) == 0);
    CHECK(p.rows_bytes(0, 1) == 6400);
    CHECK(p.rows_bytes(0, 32) == 6400);
    CHECK(p.rows_bytes(0, 33) == 12800);
    CHECK(p.rows_bytes(512, 1024) == 16 * 6400);
    CHECK(p.rows_bytes(512, 1000) == 16 * 6400);  // ⌈1000/32⌉ − 16 = 16
    CHECK_THROWS_AS((void)p.rows_bytes(-32, 0), std::invalid_argument);
    CHECK_THROWS_AS((void)p.rows_bytes(64, 32), std::invalid_argument);
}

TEST_CASE("Qwen fake KV: a point is 41 rows, 656 B, at every R") {
    const KvPolicy p = KvPolicy::fake();
    for (const std::int64_t R : {0, 1, 31, 32, 1000}) {
        CAPTURE(R);
        CHECK(p.point_bytes(R) == 656);
        CHECK(KvPolicy::fake_point_cells(R).size() == 41);
    }
    CHECK_THROWS_AS((void)p.point_bytes(-1), std::invalid_argument);
}

TEST_CASE("Qwen fake KV: readable only at the position") {
    const KvPolicy p = KvPolicy::fake();
    CHECK(p.readable(0, 0));
    CHECK(p.readable(37, 37));
    CHECK(p.readable(64, 64));
    CHECK_FALSE(p.readable(36, 37));
    CHECK_FALSE(p.readable(64, 65));
    CHECK_FALSE(p.readable(38, 37));
}

TEST_CASE("Qwen fake KV: the row cells, zeros past end in the last group") {
    const KvPolicy p = KvPolicy::fake();
    const std::vector<FakeCell> cells = KvPolicy::fake_row_cells(32, 37);
    REQUIRE(cells.size() == 400);
    REQUIRE(cells.size() * 16 == p.rows_bytes(32, 37));
    // Layer 3's 32 KV rows: positions 32 .. 36, then zeros; its 8 pooled keys at 35, then zeros.
    for (std::size_t j = 0; j < 32; ++j) {
        CAPTURE(j);
        CHECK(kind_of(cells[j]) == 1);
        CHECK(layer_of(cells[j]) == 3);
        CHECK(cells[j].position == (j < 5 ? 32 + static_cast<std::int64_t>(j) : -1));
    }
    for (std::size_t j = 0; j < 8; ++j) {
        CAPTURE(j);
        CHECK(kind_of(cells[32 + j]) == 2);
        CHECK(cells[32 + j].position == (j == 0 ? 35 : -1));
    }
    std::set<std::uint64_t> layers;
    for (std::size_t l = 0; l < 10; ++l) {
        layers.insert(layer_of(cells[l * 40]));
    }
    CHECK(layers == std::set<std::uint64_t>{3, 7, 11, 15, 19, 23, 27, 31, 35, 39});
    // Every position of [0, 64) named by the KV rows, none twice per layer.
    const std::vector<FakeCell> full = KvPolicy::fake_row_cells(0, 64);
    std::set<std::int64_t> positions;
    for (const FakeCell& c : full) {
        if (kind_of(c) == 1 && layer_of(c) == 39) {
            CHECK(positions.insert(c.position).second);
        }
    }
    CHECK(positions.size() == 64);
}

TEST_CASE("Qwen fake KV: slice_rows drops leading groups") {
    const KvPolicy p = KvPolicy::fake();
    std::vector<std::byte> rows(p.rows_bytes(0, 70));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = static_cast<std::byte>(i / 6400);  // each group's bytes its index
    }
    const std::vector<std::byte> tail = p.slice_rows(0, 70, 64, rows);
    REQUIRE(tail.size() == p.rows_bytes(64, 70));
    CHECK(tail.front() == std::byte{2});
    CHECK_THROWS_AS((void)p.slice_rows(0, 70, 48, rows), std::invalid_argument);
    CHECK_THROWS_AS((void)p.slice_rows(0, 70, 32, std::span(rows).first(6400)), std::invalid_argument);
}

TEST_CASE("Qwen fake KV: the point's cells, 30 GDN states, 10 index-key tails, the Engram conv history") {
    const std::vector<FakeCell> cells = KvPolicy::fake_point_cells(100);
    std::size_t gdn = 0, tails = 0, conv = 0;
    for (const FakeCell& c : cells) {
        CHECK(c.position == 99);
        const std::uint64_t layer = layer_of(c);
        switch (kind_of(c)) {
            case 5:
                ++gdn;
                CHECK(layer % 4 != 3);
                break;
            case 6:
                ++tails;
                CHECK(layer % 4 == 3);
                break;
            case 7:
                ++conv;
                CHECK(layer == 1);
                break;
            default: FAIL("kind " << kind_of(c));
        }
    }
    CHECK(gdn == 30);
    CHECK(tails == 10);
    CHECK(conv == 1);
    for (const FakeCell& c : KvPolicy::fake_point_cells(0)) {
        CHECK(c.position == -1);
    }
}

TEST_CASE("Qwen fake KV with Drafter: format 4, 7,040 B/group, 43-cell point with layer 40 and pending_row") {
    const KvPolicy p = KvPolicy::fake(true);
    CHECK(p.format() == 4);
    CHECK(p.row_align() == 32);
    CHECK(p.rows_bytes(0, 0) == 0);
    CHECK(p.rows_bytes(0, 1) == 7040);
    CHECK(p.rows_bytes(0, 32) == 7040);
    CHECK(p.rows_bytes(0, 512) == 16 * 7040);
    for (const std::int64_t R : {0, 1, 31, 32, 1000}) {
        CAPTURE(R);
        CHECK(p.point_bytes(R) == 688);
        CHECK(KvPolicy::fake_point_cells(R, true).size() == 43);
    }

    const std::vector<FakeCell> cells = KvPolicy::fake_row_cells(32, 37, true);
    REQUIRE(cells.size() == 440);
    REQUIRE(cells.size() * 16 == p.rows_bytes(32, 37));
    std::set<std::uint64_t> layers;
    for (std::size_t l = 0; l < 11; ++l) {
        layers.insert(layer_of(cells[l * 40]));
    }
    CHECK(layers == std::set<std::uint64_t>{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40});
    // Layer 40's 32 KV rows + 8 pooled keys are at offset 10 * 40 = 400.
    for (std::size_t j = 0; j < 32; ++j) {
        CHECK(kind_of(cells[400 + j]) == 1);
        CHECK(layer_of(cells[400 + j]) == 40);
        CHECK(cells[400 + j].position == (j < 5 ? 32 + static_cast<std::int64_t>(j) : -1));
    }
    for (std::size_t j = 0; j < 8; ++j) {
        CHECK(kind_of(cells[432 + j]) == 2);
        CHECK(layer_of(cells[432 + j]) == 40);
        CHECK(cells[432 + j].position == (j == 0 ? 35 : -1));
    }

    // slice_rows drops leading 7,040-B groups.
    std::vector<std::byte> rows(p.rows_bytes(0, 70));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = static_cast<std::byte>(i / 7040);
    }
    const std::vector<std::byte> tail = p.slice_rows(0, 70, 64, rows);
    REQUIRE(tail.size() == p.rows_bytes(64, 70));
    CHECK(tail.front() == std::byte{2});

    // Point: 30 GDN, 11 index_tail (including layer 40), 1 engram_conv, 1 pending_row (kind 8, layer 40).
    const std::vector<FakeCell> pt = KvPolicy::fake_point_cells(100, true);
    std::size_t gdn = 0, tails = 0, conv = 0, pending = 0;
    bool saw_layer40_tail = false;
    for (const FakeCell& c : pt) {
        CHECK(c.position == 99);
        const std::uint64_t layer = layer_of(c);
        switch (kind_of(c)) {
            case 5:
                ++gdn;
                CHECK(layer % 4 != 3);
                break;
            case 6:
                ++tails;
                if (layer == 40) {
                    saw_layer40_tail = true;
                } else {
                    CHECK(layer % 4 == 3);
                }
                break;
            case 7:
                ++conv;
                CHECK(layer == 1);
                break;
            case 8:
                ++pending;
                CHECK(layer == 40);
                break;
            default: FAIL("kind " << kind_of(c));
        }
    }
    CHECK(gdn == 30);
    CHECK(tails == 11);
    CHECK(saw_layer40_tail);
    CHECK(conv == 1);
    CHECK(pending == 1);
}
