// SPDX-License-Identifier: Apache-2.0

// Pure-host tests for StepTables interleaved slab packing and batched write planning.

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "model/dense/step_tables.hpp"

namespace {

namespace d = ttiom::models::qwen4::detail;

constexpr std::uint64_t kBanks = 8U;
constexpr std::uint64_t kAlign = 64U;
constexpr std::uint64_t kAlignWords = kAlign / sizeof(std::uint32_t);

// Reads a u32 word from a DRAM-interleaved slab staging buffer at (bank, per_bank_byte_offset).
std::uint32_t read_slab_word(
    const std::vector<std::uint32_t>& staging, std::uint64_t bank, std::uint64_t per_bank_byte_offset) {
    const std::uint64_t slab_page = ((per_bank_byte_offset / kAlign) * kBanks) + bank;
    const std::uint64_t word_in_page = (per_bank_byte_offset % kAlign) / sizeof(std::uint32_t);
    return staging[(slab_page * kAlignWords) + word_in_page];
}

}  // namespace

TEST_CASE("StepTables host: interleaved_per_bank_bytes geometry") {
    // 1-page tables: 4 B ({1}) -> 64 B, 128 B ({32}) -> 128 B, 2048 B ({512}) -> 2048 B.
    CHECK(d::interleaved_per_bank_bytes(4U, 1U, kBanks, kAlign) == 64U);
    CHECK(d::interleaved_per_bank_bytes(128U, 1U, kBanks, kAlign) == 128U);
    CHECK(d::interleaved_per_bank_bytes(2048U, 1U, kBanks, kAlign) == 2048U);
    // Multi-page small tables: {32, 2} (32 pages of 8 B) -> 4 pages/bank * 64 B = 256 B.
    CHECK(d::interleaved_per_bank_bytes(8U, 32U, kBanks, kAlign) == 256U);
    // {32, 4} (32 pages of 16 B) -> 4 pages/bank * 64 B = 256 B.
    CHECK(d::interleaved_per_bank_bytes(16U, 32U, kBanks, kAlign) == 256U);
    // Non-multiple-of-banks page count: 9 pages of 8 B -> 2 pages/bank * 64 B = 128 B.
    CHECK(d::interleaved_per_bank_bytes(8U, 9U, kBanks, kAlign) == 128U);
    // Large multi-page table: gdn.mask at R=512 is {1, 1, 16, 1024} (16 pages of 4096 B) -> 2 * 4096 = 8192 B.
    CHECK(d::interleaved_per_bank_bytes(4096U, 16U, kBanks, kAlign) == 8192U);
}

TEST_CASE("StepTables host: pack_interleaved_table 1-page and multi-page layouts") {
    // Table 0: 1 page of 128 B ({32}) at bank_offset 0 (occupies bank 0 offsets [0, 128)).
    std::vector<std::uint32_t> t0(32U);
    for (std::uint32_t i = 0; i < 32U; ++i) {
        t0[i] = 1000U + i;
    }
    // Table 1: 1 page of 4 B ({1}) at bank_offset 128 (occupies bank 0 offsets [128, 192)).
    const std::vector<std::uint32_t> t1{42U};
    // Table 2: {32, 2} (32 pages of 8 B) at bank_offset 192 (occupies banks 0..7 offsets [192, 448)).
    std::vector<std::uint32_t> t2(64U);
    for (std::uint32_t i = 0; i < 64U; ++i) {
        t2[i] = 2000U + i;
    }
    // Table 3: {32, 4} (32 pages of 16 B) at bank_offset 448 (occupies banks 0..7 offsets [448, 704)).
    std::vector<std::uint32_t> t3(128U);
    for (std::uint32_t i = 0; i < 128U; ++i) {
        t3[i] = 3000U + i;
    }
    // Table 4: {1, 1, 16, 1024} (16 pages of 4096 B) at bank_offset 704 (occupies [704, 8896)).
    std::vector<std::uint32_t> t4(16U * 1024U);
    for (std::uint32_t i = 0; i < t4.size(); ++i) {
        t4[i] = 10000U + i;
    }

    const std::uint64_t total_per_bank = 704U + 8192U;
    // Fill staging with sentinel to verify padding words are zeroed.
    std::vector<std::uint32_t> staging((total_per_bank * kBanks) / sizeof(std::uint32_t), 0xDEADBEEFU);

    d::pack_interleaved_table(t0, 128U, 1U, 0U, kBanks, kAlign, staging);
    d::pack_interleaved_table(t1, 4U, 1U, 128U, kBanks, kAlign, staging);
    d::pack_interleaved_table(t2, 8U, 32U, 192U, kBanks, kAlign, staging);
    d::pack_interleaved_table(t3, 16U, 32U, 448U, kBanks, kAlign, staging);
    d::pack_interleaved_table(t4, 4096U, 16U, 704U, kBanks, kAlign, staging);

    // Check t0: bank 0, offsets [0, 128).
    for (std::uint32_t i = 0; i < 32U; ++i) {
        CHECK(read_slab_word(staging, 0U, i * 4U) == 1000U + i);
    }
    // Check t1: bank 0, offset 128, and remaining 15 words of that 64 B slab page zeroed.
    CHECK(read_slab_word(staging, 0U, 128U) == 42U);
    for (std::uint32_t w = 1U; w < kAlignWords; ++w) {
        CHECK(read_slab_word(staging, 0U, 128U + (w * 4U)) == 0U);
    }
    // Check t2: page p -> bank p % 8, offset 192 + (p / 8) * 64.
    for (std::uint64_t p = 0; p < 32U; ++p) {
        const std::uint64_t bo = 192U + ((p / kBanks) * kAlign);
        CHECK(read_slab_word(staging, p % kBanks, bo) == 2000U + (p * 2U));
        CHECK(read_slab_word(staging, p % kBanks, bo + 4U) == 2000U + (p * 2U) + 1U);
        CHECK(read_slab_word(staging, p % kBanks, bo + 8U) == 0U);
    }
    // Check t3: page p -> bank p % 8, offset 448 + (p / 8) * 64.
    for (std::uint64_t p = 0; p < 32U; ++p) {
        const std::uint64_t bo = 448U + ((p / kBanks) * kAlign);
        for (std::uint64_t w = 0; w < 4U; ++w) {
            CHECK(read_slab_word(staging, p % kBanks, bo + (w * 4U)) == 3000U + (p * 4U) + w);
        }
        CHECK(read_slab_word(staging, p % kBanks, bo + 16U) == 0U);
    }
    // Check t4: page p -> bank p % 8, offset 704 + (p / 8) * 4096 + w * 4.
    for (std::uint64_t p : {0ULL, 1ULL, 7ULL, 8ULL, 15ULL}) {
        const std::uint64_t base_bo = 704U + ((p / kBanks) * 4096U);
        for (std::uint64_t w : {0ULL, 15ULL, 16ULL, 511ULL, 1023ULL}) {
            CHECK(read_slab_word(staging, p % kBanks, base_bo + (w * 4U)) == 10000U + (p * 1024U) + w);
        }
    }
}

TEST_CASE("StepTables host: pack_interleaved_table rejects invalid arguments") {
    std::vector<std::uint32_t> src(4U, 1U);
    std::vector<std::uint32_t> staging(256U, 0U);
    CHECK_THROWS_AS(d::pack_interleaved_table(src, 16U, 1U, 32U, kBanks, kAlign, staging), std::invalid_argument);
    CHECK_THROWS_AS(d::pack_interleaved_table(src, 8U, 1U, 0U, kBanks, kAlign, staging), std::invalid_argument);
    std::vector<std::uint32_t> too_small(16U, 0U);
    CHECK_THROWS_AS(d::pack_interleaved_table(src, 16U, 1U, 0U, kBanks, kAlign, too_small), std::invalid_argument);
}

TEST_CASE("StepTables host: plan_batched_writes runs, trimming, skips, single-dirty and unbatched") {
    using Kind = d::PlannedWrite::Kind;
    d::WritePlan plan;
    auto tables_of = [&](const d::PlannedWrite& w) {
        const auto s = plan.write_tables(w);
        return std::vector<std::size_t>(s.begin(), s.end());
    };

    // All clean -> 0 writes.
    {
        const std::vector<d::TableWriteInfo> info{
            {.index = 0, .bank_offset = 0, .bank_end = 128, .batched = true, .skip = false, .dirty = false},
            {.index = 1, .bank_offset = 128, .bank_end = 256, .batched = true, .skip = false, .dirty = false},
        };
        d::plan_batched_writes(info, plan);
        CHECK(plan.writes.empty());
        CHECK(plan.tables.empty());
    }

    // Single dirty table in a run -> SingleTable fast path.
    {
        const std::vector<d::TableWriteInfo> info{
            {.index = 0, .bank_offset = 0, .bank_end = 128, .batched = true, .skip = false, .dirty = false},
            {.index = 1, .bank_offset = 128, .bank_end = 256, .batched = true, .skip = false, .dirty = true},
            {.index = 2, .bank_offset = 256, .bank_end = 384, .batched = true, .skip = false, .dirty = false},
        };
        d::plan_batched_writes(info, plan);
        REQUIRE(plan.writes.size() == 1U);
        CHECK(plan.writes[0].kind == Kind::SingleTable);
        CHECK(plan.writes[0].table_index == 1U);
        CHECK(tables_of(plan.writes[0]) == std::vector<std::size_t>{1U});
    }

    // Multiple dirty tables with clean leading/trailing edges -> 1 trimmed SlabSlice.
    {
        const std::vector<d::TableWriteInfo> info{
            {.index = 0, .bank_offset = 0, .bank_end = 128, .batched = true, .skip = false, .dirty = false},
            {.index = 1, .bank_offset = 128, .bank_end = 256, .batched = true, .skip = false, .dirty = true},
            {.index = 2, .bank_offset = 256, .bank_end = 320, .batched = true, .skip = false, .dirty = false},
            {.index = 3, .bank_offset = 320, .bank_end = 576, .batched = true, .skip = false, .dirty = true},
            {.index = 4, .bank_offset = 576, .bank_end = 640, .batched = true, .skip = false, .dirty = false},
        };
        d::plan_batched_writes(info, plan);
        REQUIRE(plan.writes.size() == 1U);
        CHECK(plan.writes[0].kind == Kind::SlabSlice);
        CHECK(plan.writes[0].bank_begin == 128U);
        CHECK(plan.writes[0].bank_end == 576U);
        CHECK(tables_of(plan.writes[0]) == std::vector<std::size_t>{1U, 3U});
    }

    // Skipped batched table in the middle splits into two runs; never covers the skipped hole.
    {
        const std::vector<d::TableWriteInfo> info{
            {.index = 0, .bank_offset = 0, .bank_end = 128, .batched = true, .skip = false, .dirty = true},
            {.index = 1, .bank_offset = 128, .bank_end = 256, .batched = true, .skip = false, .dirty = true},
            {.index = 2, .bank_offset = 256, .bank_end = 384, .batched = true, .skip = true, .dirty = true},
            {.index = 3, .bank_offset = 384, .bank_end = 512, .batched = true, .skip = false, .dirty = true},
        };
        d::plan_batched_writes(info, plan);
        REQUIRE(plan.writes.size() == 2U);
        CHECK(plan.writes[0].kind == Kind::SlabSlice);
        CHECK(plan.writes[0].bank_begin == 0U);
        CHECK(plan.writes[0].bank_end == 256U);
        CHECK(tables_of(plan.writes[0]) == std::vector<std::size_t>{0U, 1U});
        CHECK(plan.writes[1].kind == Kind::SingleTable);
        CHECK(plan.writes[1].table_index == 3U);
        CHECK(tables_of(plan.writes[1]) == std::vector<std::size_t>{3U});
    }

    // Unbatched table does NOT split a batched run; emits its own SingleTable when dirty and not skipped.
    // Reusing the same WritePlan across calls preserves buffer capacities (no steady-state reallocations).
    {
        const std::vector<d::TableWriteInfo> info{
            {.index = 0, .bank_offset = 0, .bank_end = 128, .batched = true, .skip = true, .dirty = true},
            {.index = 1, .bank_offset = 128, .bank_end = 256, .batched = true, .skip = false, .dirty = true},
            {.index = 2, .bank_offset = 0, .bank_end = 0, .batched = false, .skip = true, .dirty = true},
            {.index = 3, .bank_offset = 256, .bank_end = 384, .batched = true, .skip = false, .dirty = true},
            {.index = 4, .bank_offset = 0, .bank_end = 0, .batched = false, .skip = false, .dirty = true},
        };
        d::plan_batched_writes(info, plan);
        const auto* writes_ptr = plan.writes.data();
        const auto* tables_ptr = plan.tables.data();
        d::plan_batched_writes(info, plan);
        CHECK(plan.writes.data() == writes_ptr);
        CHECK(plan.tables.data() == tables_ptr);
        REQUIRE(plan.writes.size() == 2U);
        CHECK(plan.writes[0].kind == Kind::SlabSlice);
        CHECK(plan.writes[0].bank_begin == 128U);
        CHECK(plan.writes[0].bank_end == 384U);
        CHECK(tables_of(plan.writes[0]) == std::vector<std::size_t>{1U, 3U});
        CHECK(plan.writes[1].kind == Kind::SingleTable);
        CHECK(plan.writes[1].table_index == 4U);
        CHECK(tables_of(plan.writes[1]) == std::vector<std::size_t>{4U});
    }
}
