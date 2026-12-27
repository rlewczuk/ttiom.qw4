// SPDX-License-Identifier: Apache-2.0

// gdn_step's tests. host: gdn_step_table's rules and packing; gdn_reference (test/ops/gdn_reference.hpp) against
// HF's own functions run in float64 (test/ops/gdn_step_fixture.py, written to TTIOM_GDN_INPUTS).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include <random>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/tensor/tensor_apis.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "gdn_reference.hpp"
#include "ops/gdn_step/partition.hpp"
#include "ttiom/ops/gdn_step.hpp"

using ttiom::ops::gdn_step_table;
using ttiom::ops::GdnPart;

namespace {

using Table = std::array<std::uint32_t, ttiom::ops::kGdnTableWords>;
using ttiom::test::GdnCase;

const std::filesystem::path kInputs = TTIOM_GDN_INPUTS;
constexpr std::size_t kHead = 128;
constexpr std::size_t kHeadBlock = kHead * kHead;
constexpr double kSentinel = -1234.5;

// max |got - want| / max |want| over n values at stride 1: a normwise relative difference, meaningful where
// v − Sᵀk̂ cancels.
double rel_diff(const double* got, const double* want, std::size_t n) {
    double diff = 0;
    double scale = 0;
    for (std::size_t i = 0; i < n; ++i) {
        diff = std::max(diff, std::fabs(got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    return diff / scale;
}

bool bitwise_equal(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) {
               return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
           });
}

// The fixture case with one more state set, N, in no part: state and history all kSentinel.
struct Call {
    ttiom::test::GdnDims dims;
    std::vector<double> qkv, state, conv_state, out;
};

Call make_call(const GdnCase& c) {
    const auto n = static_cast<std::size_t>(c.dims.sets);
    const auto hv = static_cast<std::size_t>(c.dims.value_heads);
    const std::size_t channels = c.qkv.size() / 32;
    Call call{{c.dims.key_heads, c.dims.value_heads, c.dims.sets + 1}, c.qkv, {}, {}, {}};
    call.state.assign((n + 1) * hv * kHeadBlock, 0.0);
    for (std::size_t s = 0; s < n; ++s) {
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const double* from = c.state0.data() + (s * c.state_heads.size() + i) * kHeadBlock;
            std::copy_n(from, kHeadBlock, call.state.data() + (s * hv + c.state_heads[i]) * kHeadBlock);
        }
    }
    std::fill(call.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock), call.state.end(), kSentinel);
    call.conv_state = c.history0;
    call.conv_state.resize(3 * (n + 1) * channels, kSentinel);
    call.out.assign(32 * hv * kHead, kSentinel);
    // Rows in no part are never read: NaN there would show in out.
    std::vector<bool> in_part(32, false);
    for (const auto& p : c.parts) {
        std::fill_n(in_part.begin() + p.first_row, p.rows, true);
    }
    for (std::size_t r = 0; r < 32; ++r) {
        if (!in_part[r]) {
            std::fill_n(
                call.qkv.begin() + static_cast<std::ptrdiff_t>(r * channels),
                channels,
                std::numeric_limits<double>::quiet_NaN());
        }
    }
    return call;
}

void run(Call& call, const GdnCase& c, std::span<const ttiom::ops::GdnPart> parts) {
    ttiom::test::gdn_reference(
        call.dims, parts, call.qkv, c.g, c.beta, c.conv_w, call.state, call.conv_state, call.out);
}

// The opbench `mix` table: 8 × 1, 1 × 16, 1 × 8.
std::vector<GdnPart> mix_table() {
    std::vector<GdnPart> mix;
    for (std::uint32_t i = 0; i < 8; ++i) {
        mix.push_back({i, i, 1, 1});
    }
    mix.push_back({8, 8, 16, 16});
    mix.push_back({9, 24, 8, 8});
    return mix;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gdn_step_table packs each part as set, first row, rows, commit, unused entries 0") {
        const std::vector<GdnPart> parts{{2, 0, 1, 1}, {0, 3, 5, 3}, {1, 12, 16, 16}, {5, 28, 4, 0}};
        Table want{};
        const std::uint32_t entries[] = {2, 0, 1, 1, 0, 3, 5, 3, 1, 12, 16, 16, 5, 28, 4, 0};
        for (int i = 0; i < 16; ++i) {
            want[i] = entries[i];
        }
        CHECK(gdn_step_table(parts, 6) == want);
    }

    TEST_CASE("gdn_step_table accepts an empty part list, one 32-row part and 32 one-row parts") {
        CHECK(gdn_step_table({}, 1) == Table{});

        const std::vector<GdnPart> whole{{3, 0, 32, 32}};
        Table want_whole{};
        want_whole[0] = 3;
        want_whole[2] = 32;
        want_whole[3] = 32;
        CHECK(gdn_step_table(whole, 4) == want_whole);

        std::vector<GdnPart> single;
        Table want_single{};
        for (std::uint32_t i = 0; i < 32; ++i) {
            single.push_back({31 - i, i, 1, i % 2});
            want_single[4 * i] = 31 - i;
            want_single[4 * i + 1] = i;
            want_single[4 * i + 2] = 1;
            want_single[4 * i + 3] = i % 2;
        }
        CHECK(gdn_step_table(single, 32) == want_single);
    }

    TEST_CASE("gdn_step_table rejects each broken rule") {
        auto rejects = [](const std::vector<GdnPart>& parts, int sets) {
            CHECK_THROWS_AS(gdn_step_table(parts, sets), std::invalid_argument);
        };
        SUBCASE("33 parts") {
            std::vector<GdnPart> parts;
            for (std::uint32_t i = 0; i < 33; ++i) {
                parts.push_back({i, i % 32, 1, 1});
            }
            rejects(parts, 64);
        }
        SUBCASE("rows 0") { rejects({{0, 0, 0, 0}}, 1); }
        SUBCASE("rows 33") { rejects({{0, 0, 33, 33}}, 1); }
        SUBCASE("a range past row 32") {
            rejects({{0, 30, 3, 3}}, 1);
            rejects({{0, 32, 1, 1}}, 1);
            rejects({{0, 0xFFFFFFFFu, 2, 2}}, 1);  // first_row + rows wraps in u32
        }
        SUBCASE("an overlap") { rejects({{0, 0, 5, 5}, {1, 4, 2, 2}}, 2); }
        SUBCASE("a repeated set") { rejects({{1, 0, 2, 2}, {1, 2, 2, 2}}, 2); }
        SUBCASE("set >= sets") {
            rejects({{2, 0, 1, 1}}, 2);
            rejects({{0, 0, 1, 1}}, 0);
        }
        SUBCASE("commit > rows") { rejects({{0, 0, 4, 5}}, 1); }
    }

    TEST_CASE("gdn_step_table names the offending part") {
        const std::vector<GdnPart> parts{{0, 0, 1, 1}, {1, 1, 1, 1}, {2, 2, 2, 3}};
        CHECK_THROWS_WITH_AS(gdn_step_table(parts, 3), doctest::Contains("part 2"), std::invalid_argument);
    }

    TEST_CASE("gdn_step_table packs State Slots at word 128 + i and validates slot rules") {
        using ttiom::ops::kGdnNoSlot;
        SUBCASE("packs slot + 1 at 128 + i, 0 for no slot, and 32 trailing zeros without slots") {
            const std::vector<GdnPart> no_slots{{2, 0, 1, 1}, {0, 3, 5, 3}};
            const Table plain = gdn_step_table(no_slots, 6);
            for (std::size_t i = 128; i < plain.size(); ++i) {
                CHECK(plain[i] == 0U);
            }

            const std::vector<GdnPart> mixed{
                {3, 0, 4, 0, 4},   // out-of-place slots [4, 8)
                {12, 4, 2, 2},     // no slot
                {10, 6, 4, 0, 8},  // in-place: own set 10 inside [8, 12)
                {0, 10, 3, 0, 0},  // in-place: own set 0 at slot 0, [0, 3) -> word 128+3 = 1
            };
            Table want{};
            const std::uint32_t entries[] = {3, 0, 4, 0, 12, 4, 2, 2, 10, 6, 4, 0, 0, 10, 3, 0};
            for (int i = 0; i < 16; ++i) {
                want[i] = entries[i];
            }
            want[128 + 0] = 5;
            want[128 + 1] = 0;
            want[128 + 2] = 9;
            want[128 + 3] = 1;
            CHECK(gdn_step_table(mixed, 13) == want);
        }
        SUBCASE("rejects slot with commit > 0, naming the part") {
            const std::vector<GdnPart> parts{{0, 0, 1, 1}, {1, 1, 4, 1, 2}};
            CHECK_THROWS_WITH_AS(gdn_step_table(parts, 8), doctest::Contains("part 1"), std::invalid_argument);
        }
        SUBCASE("rejects slot range past sets (including u32 wrap), naming the part") {
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 5}}, 8),
                doctest::Contains("part 0"),
                std::invalid_argument);
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 0}}, 3),
                doctest::Contains("part 0"),
                std::invalid_argument);
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 2, 0, 0xFFFFFFFEU}}, 8),
                doctest::Contains("part 0"),
                std::invalid_argument);
        }
        SUBCASE("rejects slot range holding another part's set in either order, naming the part") {
            // Earlier part's set inside later part's slot range
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{5, 0, 1, 1}, {0, 1, 4, 0, 4}}, 10),
                doctest::Contains("part 1"),
                std::invalid_argument);
            // Later part's set inside earlier part's slot range
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 4}, {6, 4, 1, 1}}, 10),
                doctest::Contains("part 1"),
                std::invalid_argument);
            // Later slot part's set inside earlier slot part's slot range
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 4}, {7, 4, 2, 0, 8}}, 12),
                doctest::Contains("part 1"),
                std::invalid_argument);
        }
        SUBCASE("rejects overlapping slot ranges, naming the part") {
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 2}, {1, 4, 4, 0, 5}}, 12),
                doctest::Contains("part 1"),
                std::invalid_argument);
            CHECK_THROWS_WITH_AS(
                gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 4}, {1, 4, 4, 0, 1}}, 12),
                doctest::Contains("part 1"),
                std::invalid_argument);
            // Adjacent slot ranges are accepted
            CHECK_NOTHROW(gdn_step_table(std::vector<GdnPart>{{0, 0, 4, 0, 2}, {1, 4, 4, 0, 6}}, 12));
        }
        SUBCASE("accepts slot range holding the part's own set") {
            CHECK_NOTHROW(gdn_step_table(std::vector<GdnPart>{{4, 0, 4, 0, 4}}, 8));
            CHECK_NOTHROW(gdn_step_table(std::vector<GdnPart>{{6, 0, 4, 0, 4}}, 8));
            CHECK_NOTHROW(gdn_step_table(std::vector<GdnPart>{{7, 0, 4, 0, 4}}, 8));
            CHECK(GdnPart{0, 0, 1, 1}.slot == kGdnNoSlot);
        }
    }

    TEST_CASE("gdn_reference matches HF's float64 values on the fixture") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        for (const auto& c : cases) {
            CAPTURE(c.name);
            const auto n = static_cast<std::size_t>(c.dims.sets);
            const auto hv = static_cast<std::size_t>(c.dims.value_heads);
            const std::size_t channels = c.qkv.size() / 32;
            Call call = make_call(c);
            const Call before = call;
            run(call, c, c.parts);

            std::vector<bool> in_part(32, false);
            for (const auto& p : c.parts) {
                std::fill_n(in_part.begin() + p.first_row, p.rows, true);
            }
            std::size_t not_plus0 = 0;  // values of rows in no part that are not +0
            for (std::size_t r = 0; r < 32; ++r) {
                for (std::size_t e = 0; !in_part[r] && e < hv * kHead; ++e) {
                    not_plus0 += std::bit_cast<std::uint64_t>(call.out[r * hv * kHead + e]) != 0 ? 1 : 0;
                }
            }
            CHECK(not_plus0 == 0);
            for (const auto& p : c.parts) {  // per part and value head, over the part's rows
                for (std::size_t h = 0; h < hv; ++h) {
                    double worst = 0;
                    for (std::size_t r = p.first_row; r < p.first_row + p.rows; ++r) {
                        const std::size_t at = (r * hv + h) * kHead;
                        worst = std::max(worst, rel_diff(call.out.data() + at, c.out.data() + at, kHead));
                    }
                    CAPTURE(p.set);
                    CAPTURE(h);
                    CHECK(worst <= 1e-12);
                }
            }
            for (std::size_t s = 0; s < n; ++s) {
                CAPTURE(s);
                const std::size_t at = 3 * s * channels;
                CHECK(rel_diff(call.conv_state.data() + at, c.history.data() + at, 3 * channels) <= 1e-12);
                for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
                    CAPTURE(c.state_heads[i]);
                    const double* got = call.state.data() + (s * hv + c.state_heads[i]) * kHeadBlock;
                    const double* want = c.state.data() + (s * c.state_heads.size() + i) * kHeadBlock;
                    CHECK(rel_diff(got, want, kHeadBlock) <= 1e-12);
                }
            }
            // set N, in no part: untouched
            CHECK(std::equal(
                call.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock),
                call.state.end(),
                before.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock)));
            CHECK(std::equal(
                call.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * n * channels),
                call.conv_state.end(),
                before.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * n * channels)));
        }
    }

    TEST_CASE("gdn_reference matches HF's float64 gates and gated RMS norm on the fixture") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        for (const auto& c : cases) {
            CAPTURE(c.name);
            const auto n = static_cast<std::size_t>(c.dims.sets);
            const auto hv = static_cast<std::size_t>(c.dims.value_heads);
            const std::size_t channels = c.qkv.size() / 32;
            std::vector<bool> in_part(32, false);
            for (const auto& p : c.parts) {
                std::fill_n(in_part.begin() + p.first_row, p.rows, true);
            }
            // Norm only (with existing g, beta): matches HF's norm_out and +0 on unused rows
            {
                Call call = make_call(c);
                std::vector<double> z = c.z;
                for (std::size_t r = 0; r < 32; ++r) {
                    if (!in_part[r]) {
                        std::fill_n(
                            z.begin() + static_cast<std::ptrdiff_t>(r * hv * kHead),
                            hv * kHead,
                            std::numeric_limits<double>::quiet_NaN());
                    }
                }
                ttiom::test::gdn_reference(
                    call.dims,
                    c.parts,
                    call.qkv,
                    ttiom::test::GdnRefDecay{c.g, c.beta},
                    c.conv_w,
                    call.state,
                    call.conv_state,
                    call.out,
                    ttiom::test::GdnRefNorm{z, c.norm_w, 1e-6});
                for (std::size_t r = 0; r < 32; ++r) {
                    if (!in_part[r]) {
                        for (std::size_t e = 0; e < hv * kHead; ++e) {
                            CHECK(std::bit_cast<std::uint64_t>(call.out[r * hv * kHead + e]) == 0);
                        }
                    } else {
                        for (std::size_t h = 0; h < hv; ++h) {
                            const std::size_t at = (r * hv + h) * kHead;
                            CHECK(rel_diff(call.out.data() + at, c.norm_out.data() + at, kHead) <= 1e-12);
                        }
                    }
                }
            }
            // Full fold (gates + norm): matches HF's fold_out, fold_history, fold_state
            {
                Call call = make_call(c);
                std::vector<double> a = c.a, b = c.b, z = c.z;
                for (std::size_t r = 0; r < 32; ++r) {
                    if (!in_part[r]) {
                        std::fill_n(
                            a.begin() + static_cast<std::ptrdiff_t>(r * hv),
                            hv,
                            std::numeric_limits<double>::quiet_NaN());
                        std::fill_n(
                            b.begin() + static_cast<std::ptrdiff_t>(r * hv),
                            hv,
                            std::numeric_limits<double>::quiet_NaN());
                        std::fill_n(
                            z.begin() + static_cast<std::ptrdiff_t>(r * hv * kHead),
                            hv * kHead,
                            std::numeric_limits<double>::quiet_NaN());
                    }
                }
                ttiom::test::gdn_reference(
                    call.dims,
                    c.parts,
                    call.qkv,
                    ttiom::test::GdnRefGates{a, b, c.neg_a, c.dt_bias},
                    c.conv_w,
                    call.state,
                    call.conv_state,
                    call.out,
                    ttiom::test::GdnRefNorm{z, c.norm_w, 1e-6});
                for (std::size_t r = 0; r < 32; ++r) {
                    if (!in_part[r]) {
                        for (std::size_t e = 0; e < hv * kHead; ++e) {
                            CHECK(std::bit_cast<std::uint64_t>(call.out[r * hv * kHead + e]) == 0);
                        }
                    } else {
                        for (std::size_t h = 0; h < hv; ++h) {
                            const std::size_t at = (r * hv + h) * kHead;
                            CHECK(rel_diff(call.out.data() + at, c.fold_out.data() + at, kHead) <= 1e-12);
                        }
                    }
                }
                for (std::size_t s = 0; s < n; ++s) {
                    const std::size_t at = 3 * s * channels;
                    CHECK(rel_diff(call.conv_state.data() + at, c.history.data() + at, 3 * channels) <= 1e-12);
                }
            }
        }
    }

    TEST_CASE("gdn planning: strips per table at H_v 32 on 110 cores") {
        using ttiom::ops::detail::gdn_strips;
        const auto strips = [](const std::vector<GdnPart>& parts) {
            const int sets = 64;
            return gdn_strips(gdn_step_table(parts, sets), 32, 110);
        };
        std::vector<GdnPart> singles;
        for (std::uint32_t i = 0; i < 32; ++i) {
            singles.push_back({i, i, 1, 1});
        }
        CHECK(strips({}) == 4);
        CHECK(strips({{0, 0, 1, 1}}) == 4);    // 1 × 1: 128 units of 1 row
        CHECK(strips({{0, 0, 32, 32}}) == 4);  // 1 × 32: 128 units of 32 rows
        CHECK(strips(singles) == 1);           // 32 × 1: 1,024 units of 1 row
        CHECK(strips(mix_table()) == 2);       // 8 × 1, 1 × 16, 1 × 8: 640 units
        // Capped max_strips (Single = 1, SplitCol = 2)
        CHECK(gdn_strips(gdn_step_table(std::vector<GdnPart>{{0, 0, 1, 1}}, 64), 32, 110, 1) == 1);
        CHECK(gdn_strips(gdn_step_table(std::vector<GdnPart>{{0, 0, 1, 1}}, 64), 32, 110, 2) == 2);
        CHECK(gdn_strips(gdn_step_table(singles, 64), 32, 110, 2) == 1);
        CHECK(gdn_strips(gdn_step_table({}, 64), 32, 110, 1) == 1);
        CHECK(gdn_strips(gdn_step_table({}, 64), 32, 110, 2) == 2);
    }

    TEST_CASE("gdn planning: gdn_grid shrinks SplitCol to 8x8 on 11x10 and keeps full grid otherwise") {
        using namespace ttiom::ops::detail;
        const GdnGrid split = gdn_grid(11, 10, 32, 2);
        CHECK(split.x == 8);
        CHECK(split.y == 8);
        CHECK(split.cores() == 64);

        // On 64 cores with max_strips=2, 1-part decode (d1/v4) deals exactly 1 unit to every core (0 idle cores).
        for (const std::uint32_t rows : {1U, 4U}) {
            const auto table = gdn_step_table(std::vector<GdnPart>{{0, 0, rows, rows}}, 64);
            CHECK(gdn_strips(table, 32, split.cores(), 2) == 2);
            for (std::uint32_t c = 0; c < split.cores(); ++c) {
                CHECK(gdn_units(table, 32, split.cores(), c, 2).size() == 1);
            }
        }
        // 4 equal parts (4 sessions): 4 units/core with strips=1 (128 units -> 2/core).
        const auto four =
            gdn_step_table(std::vector<GdnPart>{{0, 0, 1, 1}, {1, 1, 1, 1}, {2, 2, 1, 1}, {3, 3, 1, 1}}, 64);
        CHECK(gdn_strips(four, 32, split.cores(), 2) == 1);
        for (std::uint32_t c = 0; c < split.cores(); ++c) {
            CHECK(gdn_units(four, 32, split.cores(), c, 2).size() == 2);
        }

        // Unfolded / Owner (max_strips=4), Single (max_strips=1), smaller grid, or hv>32 keep full grid.
        CHECK(gdn_grid(11, 10, 32, 4).cores() == 110);
        CHECK(gdn_grid(11, 10, 32, 1).cores() == 110);
        CHECK(gdn_grid(7, 8, 32, 2).cores() == 56);
        CHECK(gdn_grid(11, 10, 64, 2).cores() == 110);
    }

    TEST_CASE("gdn planning: every unit is dealt once, in order, within gdn_max_units and the weight share") {
        using namespace ttiom::ops::detail;
        constexpr std::uint32_t kHv = 32;
        const auto check_deal = [](const std::vector<GdnPart>& parts, std::uint32_t hv, std::uint32_t cores) {
            const auto table = gdn_step_table(parts, 64);
            const std::uint32_t strips = gdn_strips(table, hv, cores);
            std::vector<GdnUnit> all;
            std::uint64_t total = 0;
            std::uint32_t most = 0;
            for (const auto& p : parts) {
                total += std::uint64_t{p.rows} * hv * strips;
                most = std::max(most, p.rows);
            }
            for (std::uint32_t c = 0; c < cores; ++c) {
                const auto units = gdn_units(table, hv, cores, c);
                CHECK(units.size() <= gdn_max_units(hv, cores));
                std::uint64_t weight = 0;
                for (const auto& u : units) {
                    weight += parts[u.part].rows;
                }
                CHECK(weight <= (total + cores - 1) / cores + most);
                all.insert(all.end(), units.begin(), units.end());
            }
            std::size_t i = 0;  // the cores' units, in core order, are every unit in (part, head, strip) order
            bool in_order = all.size() == parts.size() * hv * strips;
            for (std::uint32_t p = 0; in_order && p < parts.size(); ++p) {
                for (std::uint32_t h = 0; h < hv; ++h) {
                    for (std::uint32_t s = 0; s < strips; ++s, ++i) {
                        in_order = in_order && all[i].part == p && all[i].head == h && all[i].strip == s;
                    }
                }
            }
            CHECK(in_order);
        };
        std::vector<GdnPart> singles;
        for (std::uint32_t i = 0; i < 32; ++i) {
            singles.push_back({i, i, 1, 1});
        }
        check_deal({{0, 0, 1, 1}}, kHv, 110);
        check_deal({{0, 0, 32, 32}}, kHv, 110);
        check_deal(singles, kHv, 110);
        check_deal(mix_table(), kHv, 110);
        CHECK(gdn_units(gdn_step_table({}, 1), kHv, 110, 0).empty());

        std::mt19937 gen(17);
        for (int n = 0; n < 200; ++n) {
            std::vector<GdnPart> parts;
            std::uint32_t row = gen() % 4;
            while (row < 32) {
                const std::uint32_t rows = 1 + gen() % std::min<std::uint32_t>(32 - row, gen() % 2 == 0 ? 3 : 32);
                parts.push_back({static_cast<std::uint32_t>(parts.size()), row, rows, rows});
                row += rows + gen() % 3;
            }
            std::shuffle(parts.begin(), parts.end(), gen);
            for (std::size_t i = 0; i < parts.size(); ++i) {
                parts[i].set = static_cast<std::uint32_t>(i);
            }
            const std::uint32_t hv = std::array<std::uint32_t, 3>{32, 4, 1}[n % 3];
            const std::uint32_t cores = std::array<std::uint32_t, 4>{110, 1, 7, 130}[n % 4];
            CAPTURE(n);
            check_deal(parts, hv, cores);
        }
    }

    TEST_CASE("gdn_reference with commit 0 writes no state or history and gives the same out") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const GdnCase& c = cases.front();
        Call committed = make_call(c);
        run(committed, c, c.parts);

        auto parts = c.parts;
        for (auto& p : parts) {
            p.commit = 0;
        }
        Call none = make_call(c);
        const Call before = none;
        run(none, c, parts);
        CHECK(bitwise_equal(none.state, before.state));
        CHECK(bitwise_equal(none.conv_state, before.conv_state));
        CHECK(bitwise_equal(none.out, committed.out));
    }

    TEST_CASE("gdn_reference slots match r + 1 one-row commit-1 calls bit for bit in fp64") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const GdnCase& c = cases.front();
        const auto hv = static_cast<std::size_t>(c.dims.value_heads);
        const std::size_t channels = c.qkv.size() / 32;
        // Pick the first part with >= 4 rows (or the longest part in the fixture).
        const GdnPart base_part = *std::max_element(
            c.parts.begin(), c.parts.end(), [](const GdnPart& a, const GdnPart& b) { return a.rows < b.rows; });
        const std::uint32_t rows = std::min<std::uint32_t>(base_part.rows, 4);
        const int total_sets = c.dims.sets + static_cast<int>(rows) + 2;

        const auto init_call = [&] {
            Call call = make_call(c);
            call.dims.sets = total_sets;
            call.state.resize(static_cast<std::size_t>(total_sets) * hv * kHeadBlock, kSentinel);
            call.conv_state.resize(3 * static_cast<std::size_t>(total_sets) * channels, kSentinel);
            return call;
        };

        // Reference: r + 1 one-row commit-1 calls from base_part.set.
        std::vector<std::vector<double>> step_states(rows), step_histories(rows);
        Call unrolled = init_call();
        for (std::uint32_t r = 0; r < rows; ++r) {
            const GdnPart one{base_part.set, base_part.first_row + r, 1, 1};
            run(unrolled, c, std::span<const GdnPart>(&one, 1));
            step_states[r].assign(
                unrolled.state.begin() + static_cast<std::ptrdiff_t>(base_part.set * hv * kHeadBlock),
                unrolled.state.begin() + static_cast<std::ptrdiff_t>((base_part.set + 1) * hv * kHeadBlock));
            step_histories[r].assign(
                unrolled.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * base_part.set * channels),
                unrolled.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * (base_part.set + 1) * channels));
        }

        // No-slot call for out comparison.
        Call noslot = init_call();
        const GdnPart noslot_part{base_part.set, base_part.first_row, rows, rows};
        run(noslot, c, std::span<const GdnPart>(&noslot_part, 1));

        for (const std::uint32_t slot : {static_cast<std::uint32_t>(c.dims.sets), base_part.set}) {
            CAPTURE(slot);
            Call slotted = init_call();
            const Call before = slotted;
            const GdnPart slot_part{base_part.set, base_part.first_row, rows, 0, slot};
            run(slotted, c, std::span<const GdnPart>(&slot_part, 1));
            CHECK(bitwise_equal(slotted.out, noslot.out));
            for (std::uint32_t r = 0; r < rows; ++r) {
                CAPTURE(r);
                const std::size_t dst = slot + r;
                const std::vector<double> got_s(
                    slotted.state.begin() + static_cast<std::ptrdiff_t>(dst * hv * kHeadBlock),
                    slotted.state.begin() + static_cast<std::ptrdiff_t>((dst + 1) * hv * kHeadBlock));
                const std::vector<double> got_h(
                    slotted.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * dst * channels),
                    slotted.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * (dst + 1) * channels));
                CHECK(bitwise_equal(got_s, step_states[r]));
                CHECK(bitwise_equal(got_h, step_histories[r]));
            }
            // Untouched set at the end stays bit-identical.
            const std::size_t last = static_cast<std::size_t>(total_sets - 1);
            CHECK(std::equal(
                slotted.state.begin() + static_cast<std::ptrdiff_t>(last * hv * kHeadBlock),
                slotted.state.end(),
                before.state.begin() + static_cast<std::ptrdiff_t>(last * hv * kHeadBlock)));
            CHECK(std::equal(
                slotted.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * last * channels),
                slotted.conv_state.end(),
                before.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * last * channels)));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device: ttiom::ops::gdn_step through its header, against gdn_reference and the HF fixture, and against itself.

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::test::dense::device;
using Layout = ttnn::Layout;

constexpr int kHk = 16, kHv = 32, kSets = 32;
constexpr std::size_t kChannels = (2 * kHk + kHv) * kHead;
constexpr std::size_t kOutWidth = kHv * kHead;
constexpr std::size_t kStateSet = kHv * kHeadBlock;
const float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kSentinelF = -1234.5F;

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

std::uint64_t fnv1a64(std::span<const float> v) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const float f : v) {
        const std::uint32_t b = bits(f);
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= (b >> shift) & 0xFFU;
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

float bf16_round(float x) { return std::bit_cast<float>(bits(x) & 0xFFFF0000U); }

// One call's host inputs, fp32, in the tensors' logical layouts (N = 32 sets, Qwen's dims).
struct Inputs {
    std::vector<GdnPart> parts;
    std::vector<float> qkv, g, beta, conv_w, state, conv_state;
};

std::vector<bool> rows_in_parts(std::span<const GdnPart> parts) {
    std::vector<bool> in(32, false);
    for (const auto& p : parts) {
        std::fill_n(in.begin() + p.first_row, p.rows, true);
    }
    return in;
}

// Seeded inputs: qkv and conv_w bf16-exact, β in (0, 1), g by decay class of the head (h % 3: 0, [−1e-3, 0),
// [−5, −1e-3)), NaN in the rows of no part; the named sets' state and history random, the others a sentinel.
Inputs make_inputs(std::vector<GdnPart> parts, std::uint32_t seed, int sets = kSets) {
    Inputs in{std::move(parts), {}, {}, {}, {}, {}, {}};
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::uniform_real_distribution<float> uni(0.0F, 1.0F);
    const auto named = rows_in_parts(in.parts);
    in.qkv.resize(32 * kChannels);
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            in.qkv[r * kChannels + c] = named[r] ? bf16_round(nd(gen)) : kNaN;
        }
    }
    in.g.resize(32 * kHv);
    in.beta.resize(32 * kHv);
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t h = 0; h < kHv; ++h) {
            const float u = uni(gen);
            const float g =
                h % 3 == 0 ? 0.0F : (h % 3 == 1 ? -1e-3F * (0.01F + 0.99F * u) : -1e-3F - (5.0F - 1e-3F) * u);
            in.g[r * kHv + h] = named[r] ? g : kNaN;
            in.beta[r * kHv + h] = named[r] ? 0.02F + 0.96F * uni(gen) : kNaN;
        }
    }
    in.conv_w.resize(4 * kChannels);
    for (auto& w : in.conv_w) {
        w = bf16_round(0.5F * nd(gen));
    }
    const auto n_sets = static_cast<std::size_t>(sets);
    in.state.assign(n_sets * kStateSet, kSentinelF);
    in.conv_state.assign(3 * n_sets * kChannels, kSentinelF);
    for (const auto& p : in.parts) {
        for (std::size_t i = 0; i < kStateSet; ++i) {
            in.state[p.set * kStateSet + i] = 0.1F * nd(gen);
        }
        for (std::size_t i = 0; i < 3 * kChannels; ++i) {
            in.conv_state[3 * p.set * kChannels + i] = nd(gen);
        }
    }
    return in;
}

// gdn_reference on the inputs: out, state and history in fp64.
struct Expected {
    std::vector<double> out, state, conv_state;
};

Expected reference(const Inputs& in) {
    const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
    Expected e{std::vector<double>(32 * kOutWidth), wide(in.state), wide(in.conv_state)};
    ttiom::test::gdn_reference(
        {kHk, kHv, kSets},
        in.parts,
        wide(in.qkv),
        wide(in.g),
        wide(in.beta),
        wide(in.conv_w),
        e.state,
        e.conv_state,
        e.out);
    return e;
}

tt::tt_metal::TensorSpec spec(DataType dtype, Layout layout, std::vector<std::uint32_t> shape, bool l1 = false) {
    const MemoryConfig mem = l1 ? MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1} : MemoryConfig{};
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), mem));
}

// The dtype combination of a call: qkv's and out's (conv_w follows qkv); fp32/fp32 puts qkv, g, beta, conv_w, parts and
// out in L1.
struct Combo {
    DataType qkv, out;
    bool l1() const { return qkv == DataType::FLOAT32 && out == DataType::FLOAT32; }
};
constexpr Combo kBitwise{DataType::BFLOAT16, DataType::FLOAT32};

// One call's device tensors.
struct DeviceCall {
    Combo combo;
    int sets;
    ttnn::Tensor qkv, g, beta, conv_w, parts, state, conv_state, out;

    explicit DeviceCall(Combo c, int n_sets = kSets) : combo(c), sets(n_sets) {
        const bool l1 = c.l1();
        const auto s = static_cast<std::uint32_t>(n_sets);
        qkv = filled(spec(c.qkv, Layout::TILE, {1, 1, 32, kChannels}, l1));
        g = filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}, l1));
        beta = filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}, l1));
        conv_w = filled(spec(c.qkv, Layout::ROW_MAJOR, {1, 1, 4, kChannels}, l1));
        parts = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(ttiom::ops::kGdnTableWords, 0),
            spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, 1, ttiom::ops::kGdnTableWords}, l1),
            &device());
        state = filled(spec(DataType::FLOAT32, Layout::TILE, {s, kHv, 128, 128}));
        conv_state = filled(spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1, 1, 3 * s, kChannels}));
        out = filled(spec(c.out, Layout::TILE, {1, 1, 32, kOutWidth}, l1));
    }

    static ttnn::Tensor filled(const tt::tt_metal::TensorSpec& s) {
        const std::size_t n = s.logical_shape().volume();
        return ttnn::Tensor::from_vector(std::vector<float>(n, 7.0F), s, &device());
    }

    static void write(const std::vector<float>& v, ttnn::Tensor& t) {
        ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
    }

    // A step's inputs only: qkv, g, β and the part table (state, history, conv_w and out as the last call left them).
    void load_step(const Inputs& in) {
        write(in.qkv, qkv);
        write(in.g, g);
        write(in.beta, beta);
        const auto table = gdn_step_table(in.parts, sets);
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>(table.begin(), table.end()), parts.tensor_spec()),
            parts,
            ttnn::QueueId(0));
    }

    // Every input written again (state and history in place), out filled with a sentinel.
    void load(const Inputs& in) {
        load_step(in);
        write(in.conv_w, conv_w);
        write(in.state, state);
        write(in.conv_state, conv_state);
        write(std::vector<float>(32 * kOutWidth, kSentinelF), out);
    }

    // Same as load(), reusing pre-tilized host tensors for state and conv_state (avoids repeated 64 MiB CPU tilize).
    void load_cached(const Inputs& in, const ttnn::Tensor& host_state, const ttnn::Tensor& host_conv_state) {
        load_step(in);
        write(in.conv_w, conv_w);
        ttnn::copy_to_device(host_state, state, ttnn::QueueId(0));
        ttnn::copy_to_device(host_conv_state, conv_state, ttnn::QueueId(0));
        write(std::vector<float>(32 * kOutWidth, kSentinelF), out);
    }

    // Same as load(), copying pre-uploaded device tensors for state and conv_state on-device (~0.1 ms vs ~60 ms H2D).
    void load_from_device(const Inputs& in, const ttnn::Tensor& dev_state, const ttnn::Tensor& dev_conv_state) {
        load_step(in);
        write(in.conv_w, conv_w);
        ttnn::copy(dev_state, state);
        ttnn::copy(dev_conv_state, conv_state);
        write(std::vector<float>(32 * kOutWidth, kSentinelF), out);
    }

    void run() const { ttiom::ops::gdn_step(qkv, g, beta, conv_w, parts, state, conv_state, out, kHk); }
};

struct DevState {
    ttnn::Tensor state;
    ttnn::Tensor conv_state;
};

DevState upload_state(const DeviceCall& spec_call, const Inputs& in) {
    return DevState{
        ttnn::Tensor::from_vector(in.state, spec_call.state.tensor_spec(), &device()),
        ttnn::Tensor::from_vector(in.conv_state, spec_call.conv_state.tensor_spec(), &device()),
    };
}

struct HostState {
    ttnn::Tensor state;
    ttnn::Tensor conv_state;
};

HostState tilize_state(const DeviceCall& spec_call, const Inputs& in) {
    return HostState{
        ttnn::Tensor::from_vector(in.state, spec_call.state.tensor_spec()),
        ttnn::Tensor::from_vector(in.conv_state, spec_call.conv_state.tensor_spec()),
    };
}

struct Got {
    std::vector<float> out, state, conv_state;
};

Got run_call(DeviceCall& call, const Inputs& in) {
    call.load(in);
    call.run();
    return {call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
}

std::vector<float> run_call_out(DeviceCall& call, const Inputs& in) {
    call.load(in);
    call.run();
    return call.out.to_vector<float>();
}

// Reads back only sets [first_set, first_set + count) of `state` via device slice (count * 2 MiB instead of 64+ MiB).
std::vector<float> read_state_sets(const ttnn::Tensor& state, std::uint32_t first_set, std::uint32_t count) {
    return ttnn::slice(
               state,
               ttsl::SmallVector<std::uint32_t>{first_set, 0U, 0U, 0U},
               ttsl::SmallVector<std::uint32_t>{first_set + count, static_cast<std::uint32_t>(kHv), 128U, 128U},
               ttsl::SmallVector<std::uint32_t>{1U, 1U, 1U, 1U})
        .to_vector<float>();
}

double rel_l2(std::span<const float> got, std::span<const double> want) {
    double d = 0, w = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        d += (got[i] - want[i]) * (got[i] - want[i]);
        w += want[i] * want[i];
    }
    return std::sqrt(d / w);
}

// acceptance.md § Accuracy on one call: out over the parts' rows (rel L2, max |Δ| per value head), the named sets'
// state (rel L2), history bitwise; plus the rows in no part +0 and the other sets bitwise untouched.
void check_accuracy(const Got& got, const Expected& want, const Inputs& in, DataType out_dtype) {
    std::vector<float> o;
    std::vector<double> ow;
    const auto named = rows_in_parts(in.parts);
    std::size_t not_zero = 0;
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t e = 0; e < kOutWidth; ++e) {
            if (named[r]) {
                o.push_back(got.out[r * kOutWidth + e]);
                ow.push_back(want.out[r * kOutWidth + e]);
            } else {
                not_zero += bits(got.out[r * kOutWidth + e]) != 0 ? 1 : 0;
            }
        }
    }
    CHECK(not_zero == 0);
    const double out_l2 = rel_l2(o, ow);
    MESSAGE("out rel L2 " << out_l2);
    CHECK(out_l2 <= (out_dtype == DataType::FLOAT32 ? 2e-3 : 4e-3));
    double worst_head = 0;
    for (std::size_t h = 0; h < kHv; ++h) {
        double diff = 0, scale = 0;
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t c = 0; named[r] && c < kHead; ++c) {
                const std::size_t at = r * kOutWidth + h * kHead + c;
                diff = std::max(diff, std::fabs(got.out[at] - want.out[at]));
                scale = std::max(scale, std::fabs(want.out[at]));
            }
        }
        worst_head = std::max(worst_head, diff / scale);
    }
    MESSAGE("out max |Δ| / max |ref| over the heads " << worst_head);
    CHECK(worst_head <= 1e-2);
    std::vector<bool> named_set(kSets, false);
    for (const auto& p : in.parts) {
        named_set[p.set] = true;
    }
    std::vector<float> s;
    std::vector<double> sw;
    std::size_t history_bits = 0, untouched = 0;
    for (std::size_t n = 0; n < kSets; ++n) {
        if (named_set[n]) {
            s.insert(s.end(), got.state.begin() + n * kStateSet, got.state.begin() + (n + 1) * kStateSet);
            sw.insert(sw.end(), want.state.begin() + n * kStateSet, want.state.begin() + (n + 1) * kStateSet);
            for (std::size_t i = 3 * n * kChannels; i < 3 * (n + 1) * kChannels; ++i) {
                history_bits += bits(got.conv_state[i]) != bits(static_cast<float>(want.conv_state[i])) ? 1 : 0;
            }
        } else {
            for (std::size_t i = n * kStateSet; i < (n + 1) * kStateSet; ++i) {
                untouched += bits(got.state[i]) != bits(in.state[i]) ? 1 : 0;
            }
            for (std::size_t i = 3 * n * kChannels; i < 3 * (n + 1) * kChannels; ++i) {
                untouched += bits(got.conv_state[i]) != bits(in.conv_state[i]) ? 1 : 0;
            }
        }
    }
    const double state_l2 = rel_l2(s, sw);
    MESSAGE("state rel L2 " << state_l2);
    CHECK(state_l2 <= 1e-3);
    CHECK(history_bits == 0);
    CHECK(untouched == 0);
}

}  // namespace

namespace {

// The fixture case as device inputs: its sets 0-2 inside N = 32 (stored heads from state0, the others 0; sets 3-31
// a sentinel), NaN in the rows of no part.
Inputs fixture_inputs(const GdnCase& c) {
    Inputs in{c.parts, {}, {}, {}, {}, {}, {}};
    const auto named = rows_in_parts(c.parts);
    const auto narrow = [](const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); };
    in.qkv = narrow(c.qkv);
    in.g = narrow(c.g);
    in.beta = narrow(c.beta);
    for (std::size_t r = 0; r < 32; ++r) {
        if (!named[r]) {
            std::fill_n(in.qkv.begin() + static_cast<std::ptrdiff_t>(r * kChannels), kChannels, kNaN);
            std::fill_n(in.g.begin() + static_cast<std::ptrdiff_t>(r * kHv), kHv, kNaN);
            std::fill_n(in.beta.begin() + static_cast<std::ptrdiff_t>(r * kHv), kHv, kNaN);
        }
    }
    in.conv_w = narrow(c.conv_w);
    in.state.assign(kSets * kStateSet, kSentinelF);
    in.conv_state.assign(3 * kSets * kChannels, kSentinelF);
    const auto n = static_cast<std::size_t>(c.dims.sets);
    for (std::size_t set = 0; set < n; ++set) {
        std::fill_n(in.state.begin() + static_cast<std::ptrdiff_t>(set * kStateSet), kStateSet, 0.0F);
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const double* from = c.state0.data() + (set * c.state_heads.size() + i) * kHeadBlock;
            std::copy_n(
                from,
                kHeadBlock,
                in.state.begin() + static_cast<std::ptrdiff_t>(set * kStateSet + c.state_heads[i] * kHeadBlock));
        }
    }
    std::copy(c.history0.begin(), c.history0.end(), in.conv_state.begin());
    return in;
}

// HF's own values on the fixture: out over the parts' rows, the stored heads' state, history bitwise.
void check_against_hf(const Got& got, const GdnCase& c, DataType out_dtype) {
    const auto named = rows_in_parts(c.parts);
    std::vector<float> o;
    std::vector<double> ow;
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t e = 0; named[r] && e < kOutWidth; ++e) {
            o.push_back(got.out[r * kOutWidth + e]);
            ow.push_back(c.out[r * kOutWidth + e]);
        }
    }
    const double out_l2 = rel_l2(o, ow);
    MESSAGE("HF: out rel L2 " << out_l2);
    CHECK(out_l2 <= (out_dtype == DataType::FLOAT32 ? 2e-3 : 4e-3));
    std::vector<float> s;
    std::vector<double> sw;
    std::size_t history_bits = 0;
    for (std::size_t set = 0; set < static_cast<std::size_t>(c.dims.sets); ++set) {
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const std::size_t at = set * kStateSet + c.state_heads[i] * kHeadBlock;
            s.insert(s.end(), got.state.begin() + at, got.state.begin() + at + kHeadBlock);
            const double* want = c.state.data() + (set * c.state_heads.size() + i) * kHeadBlock;
            sw.insert(sw.end(), want, want + kHeadBlock);
        }
        for (std::size_t i = 3 * set * kChannels; i < 3 * (set + 1) * kChannels; ++i) {
            history_bits += bits(got.conv_state[i]) != bits(static_cast<float>(c.history[i])) ? 1 : 0;
        }
    }
    const double state_l2 = rel_l2(s, sw);
    MESSAGE("HF: state rel L2 " << state_l2);
    CHECK(state_l2 <= 1e-3);
    CHECK(history_bits == 0);
}

// A part's bits: its out rows, its set's state block and history rows.
struct PartBits {
    std::vector<float> out, state, history;
};

PartBits part_bits(const Got& got, const GdnPart& p) {
    PartBits b;
    if (!got.out.empty()) {  // none for the inputs
        b.out.assign(
            got.out.begin() + static_cast<std::ptrdiff_t>(p.first_row * kOutWidth),
            got.out.begin() + static_cast<std::ptrdiff_t>((p.first_row + p.rows) * kOutWidth));
    }
    b.state.assign(
        got.state.begin() + static_cast<std::ptrdiff_t>(p.set * kStateSet),
        got.state.begin() + static_cast<std::ptrdiff_t>((p.set + 1) * kStateSet));
    b.history.assign(
        got.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * p.set * kChannels),
        got.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * (p.set + 1) * kChannels));
    return b;
}

std::size_t differing_bits(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d += bits(a[i]) != bits(b[i]) ? 1 : 0;
    }
    return d;
}

void check_same(const PartBits& a, const PartBits& b) {
    CHECK(differing_bits(a.out, b.out) == 0);
    CHECK(differing_bits(a.state, b.state) == 0);
    CHECK(differing_bits(a.history, b.history) == 0);
}

// `to` with part `p` of `from` moved to (set, first_row): its qkv, g and β rows, its state block and history.
void place(const Inputs& from, const GdnPart& p, Inputs& to, std::uint32_t set, std::uint32_t first_row) {
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        std::copy_n(
            from.qkv.begin() + static_cast<std::ptrdiff_t>((p.first_row + r) * kChannels),
            kChannels,
            to.qkv.begin() + static_cast<std::ptrdiff_t>((first_row + r) * kChannels));
        std::copy_n(
            from.g.begin() + static_cast<std::ptrdiff_t>((p.first_row + r) * kHv),
            kHv,
            to.g.begin() + static_cast<std::ptrdiff_t>((first_row + r) * kHv));
        std::copy_n(
            from.beta.begin() + static_cast<std::ptrdiff_t>((p.first_row + r) * kHv),
            kHv,
            to.beta.begin() + static_cast<std::ptrdiff_t>((first_row + r) * kHv));
    }
    std::copy_n(
        from.state.begin() + static_cast<std::ptrdiff_t>(p.set * kStateSet),
        kStateSet,
        to.state.begin() + static_cast<std::ptrdiff_t>(set * kStateSet));
    std::copy_n(
        from.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * p.set * kChannels),
        3 * kChannels,
        to.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * set * kChannels));
    to.conv_w = from.conv_w;
}

// The combos' calls, made once per binary (one program each).
DeviceCall& call_of(Combo c) {
    static std::vector<std::unique_ptr<DeviceCall>> calls;
    for (auto& call : calls) {
        if (call->combo.qkv == c.qkv && call->combo.out == c.out) {
            return *call;
        }
    }
    calls.push_back(std::make_unique<DeviceCall>(c));
    if (calls.size() == 1) {
        ttiom::test::dense::before_device_close([] { calls.clear(); });
    }
    return *calls.back();
}

constexpr Combo kCombos[] = {
    {DataType::BFLOAT16, DataType::FLOAT32},
    {DataType::BFLOAT16, DataType::BFLOAT16},
    {DataType::FLOAT32, DataType::BFLOAT16},
    {DataType::FLOAT32, DataType::FLOAT32},
};

// The seeded 3-part step: every head of every named set starts with a non-zero state.
const std::vector<GdnPart> kThreeParts{{7, 2, 1, 1}, {19, 4, 9, 9}, {0, 14, 16, 16}};

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device: one row of one part, set 5, against gdn_reference") {
        const Inputs in = make_inputs({{5, 0, 1, 1}}, 3);
        DeviceCall call(kBitwise);
        const Got got = run_call(call, in);
        check_accuracy(got, reference(in), in, kBitwise.out);
    }

    TEST_CASE("device: no-slot main digests") {
        // Bit-exact FNV-1a 64-bit digests recorded from unmodified main on kThreeParts (seed 11) and s32 (seed 13).
        DeviceCall& call = call_of(kBitwise);
        const Got three = run_call(call, make_inputs(kThreeParts, 11));
        std::vector<GdnPart> s32;
        for (std::uint32_t i = 0; i < 32; ++i) {
            s32.push_back({i, i, 1, 1});
        }
        const Got s32_got = run_call(call, make_inputs(s32, 13));
        CHECK(fnv1a64(three.out) == 10631405285896926176ULL);
        CHECK(fnv1a64(three.state) == 16960097157688810183ULL);
        CHECK(fnv1a64(three.conv_state) == 15964659400701490476ULL);
        CHECK(fnv1a64(s32_got.out) == 16964562902221619880ULL);
        CHECK(fnv1a64(s32_got.state) == 11870721477857533734ULL);
        CHECK(fnv1a64(s32_got.conv_state) == 1606561766473660293ULL);
    }

    TEST_CASE("device: accuracy on the fixture and a seeded 3-part step, each dtype combination") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const Inputs fixture = fixture_inputs(cases.front());
        const Expected fixture_want = reference(fixture);
        const Inputs three = make_inputs(kThreeParts, 11);
        const Expected three_want = reference(three);
        const DevState fx_dev = upload_state(call_of(kBitwise), fixture);
        const DevState three_dev = upload_state(call_of(kBitwise), three);
        for (const Combo& combo : kCombos) {
            CAPTURE(combo.qkv == DataType::FLOAT32);
            CAPTURE(combo.out == DataType::FLOAT32);
            DeviceCall& call = call_of(combo);
            call.load_from_device(fixture, fx_dev.state, fx_dev.conv_state);
            call.run();
            const Got got{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            check_accuracy(got, fixture_want, fixture, combo.out);
            check_against_hf(got, cases.front(), combo.out);
            call.load_from_device(three, three_dev.state, three_dev.conv_state);
            call.run();
            const Got got_three{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            check_accuracy(got_three, three_want, three, combo.out);
        }
    }

    TEST_CASE("device: row independence") {
        // A 5-row part alone at row 0, set 0 (4 strips); at row 13, set 31, among 5 other parts (1 strip, other
        // cores); and there with the other parts' inputs changed.
        const GdnPart alone{0, 0, 5, 5};
        const Inputs base = make_inputs({alone}, 21);
        CHECK(ttiom::ops::detail::gdn_strips(gdn_step_table(base.parts, kSets), kHv, 110) == 4);
        DeviceCall& call = call_of(kBitwise);
        const PartBits want = part_bits(run_call(call, base), alone);
        const GdnPart moved{31, 13, 5, 5};
        for (const std::uint32_t seed : {22U, 23U}) {
            CAPTURE(seed);
            Inputs among =
                make_inputs({{1, 0, 5, 5}, {2, 5, 5, 5}, moved, {3, 18, 5, 5}, {4, 23, 5, 5}, {5, 28, 4, 4}}, seed);
            place(base, alone, among, moved.set, moved.first_row);
            CHECK(ttiom::ops::detail::gdn_strips(gdn_step_table(among.parts, kSets), kHv, 110) == 1);
            check_same(part_bits(run_call(call, among), moved), want);
        }
    }

    TEST_CASE("device: rows unrolled into one-row calls") {
        // A part of 16 rows (commit 16) against 16 one-row parts in 16 calls: out rows, final state, history. The
        // same for 5 rows from a non-zero history (make_inputs' named sets all have one).
        DeviceCall& call = call_of(kBitwise);
        for (const std::uint32_t rows : {16U, 5U}) {
            CAPTURE(rows);
            const GdnPart whole{9, 3, rows, rows};
            Inputs in = make_inputs({whole}, 31 + rows);
            const PartBits want = part_bits(run_call(call, in), whole);
            PartBits got;
            Inputs one = in;
            for (std::uint32_t r = 0; r < rows; ++r) {
                one.parts = {{whole.set, whole.first_row + r, 1, 1}};
                const auto table = gdn_step_table(one.parts, kSets);
                if (r == 0) {
                    call.load(one);
                } else {
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<std::uint32_t>(table.begin(), table.end()), call.parts.tensor_spec()),
                        call.parts,
                        ttnn::QueueId(0));
                }
                call.run();
                const auto out = call.out.to_vector<float>();
                got.out.insert(
                    got.out.end(),
                    out.begin() + static_cast<std::ptrdiff_t>((whole.first_row + r) * kOutWidth),
                    out.begin() + static_cast<std::ptrdiff_t>((whole.first_row + r + 1) * kOutWidth));
            }
            const PartBits tail =
                part_bits({{}, call.state.to_vector<float>(), call.conv_state.to_vector<float>()}, whole);
            got.state = tail.state;
            got.history = tail.history;
            check_same(got, want);
        }
    }

    TEST_CASE("device: commit") {
        DeviceCall& call = call_of(kBitwise);
        const GdnPart full{4, 6, 7, 7};
        const Inputs in = make_inputs({full, {12, 20, 3, 3}}, 41);
        const Got all = run_call(call, in);
        SUBCASE("commit 0 writes no state or history, and the same out") {
            Inputs none = in;
            none.parts[0].commit = 0;
            const Got got = run_call(call, none);
            const PartBits g = part_bits(got, full);
            CHECK(differing_bits(g.out, part_bits(all, full).out) == 0);
            CHECK(differing_bits(g.state, part_bits({{}, in.state, in.conv_state}, full).state) == 0);
            CHECK(differing_bits(g.history, part_bits({{}, in.state, in.conv_state}, full).history) == 0);
        }
        SUBCASE("commit 3 of 7: the state and history of 3 rows, the out of 7") {
            Inputs three = in;
            three.parts[0].commit = 3;
            const PartBits g = part_bits(run_call(call, three), full);
            Inputs short_part = in;
            short_part.parts[0].rows = 3;
            short_part.parts[0].commit = 3;
            const PartBits s = part_bits(run_call(call, short_part), short_part.parts[0]);
            CHECK(differing_bits(g.out, part_bits(all, full).out) == 0);
            CHECK(differing_bits(g.state, s.state) == 0);
            CHECK(differing_bits(g.history, s.history) == 0);
        }
    }

    TEST_CASE("device: trace replay with 3 tables, program cache, no allocation") {
        DeviceCall& call = call_of(kBitwise);
        ttnn::MeshDevice* mesh = &device();
        auto& cache = device().get_program_cache();
        const Inputs first = make_inputs({{3, 0, 2, 2}}, 51);
        call.load(first);
        call.run();
        const std::size_t entries = cache.num_entries();
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        call.run();
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        // 32 rows; commit 0 and 11 of 20; 6 parts of 1 strip (the capture has 4)
        const std::vector<std::vector<GdnPart>> tables{
            {{0, 0, 32, 32}},
            {{5, 1, 1, 1}, {6, 2, 1, 0}, {7, 8, 20, 11}},
            {{1, 0, 5, 5}, {2, 5, 5, 5}, {31, 13, 5, 5}, {3, 18, 5, 5}, {4, 23, 5, 5}, {5, 28, 4, 4}}};
        CHECK(ttiom::ops::detail::gdn_strips(gdn_step_table(tables[2], kSets), kHv, 110) == 1);
        for (std::size_t t = 0; t < tables.size(); ++t) {
            CAPTURE(t);
            const Inputs in = make_inputs(tables[t], 52 + static_cast<std::uint32_t>(t));
            const HostState hs = tilize_state(call, in);
            call.load_cached(in, hs.state, hs.conv_state);
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            const Got replayed{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            call.load_cached(in, hs.state, hs.conv_state);
            call.run();
            const Got eager{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            check_accuracy(eager, reference(in), in, kBitwise.out);
            CHECK(differing_bits(replayed.out, eager.out) == 0);
            CHECK(differing_bits(replayed.state, eager.state) == 0);
            CHECK(differing_bits(replayed.conv_state, eager.conv_state) == 0);
        }
        ttnn::operations::trace::release_trace(mesh, id);
        // another layer's tensors: the same program, run on its own buffers; then 3 calls of each allocate nothing
        DeviceCall other(kBitwise);
        other.load(first);
        other.run();
        CHECK(cache.num_entries() == entries);
        const Got hit{
            other.out.to_vector<float>(), other.state.to_vector<float>(), other.conv_state.to_vector<float>()};
        const Got eager = run_call(call, first);
        CHECK(differing_bits(hit.out, eager.out) == 0);
        CHECK(differing_bits(hit.state, eager.state) == 0);
        CHECK(differing_bits(hit.conv_state, eager.conv_state) == 0);
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            call.run();
            other.run();
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1);
    }

    TEST_CASE("device: State Slots for n in {1, 2, 4, 5, 8, 32} across dtype combos") {
        const auto state_of = [](const std::vector<float>& s, std::uint32_t set) {
            return std::span<const float>(s).subspan(set * kStateSet, kStateSet);
        };
        const auto hist_of = [](const std::vector<float>& h, std::uint32_t set) {
            return std::span<const float>(h).subspan(3 * set * kChannels, 3 * kChannels);
        };
        const Inputs base = make_inputs({{0, 0, 32, 32}}, 71);
        // base.qkv and base.conv_w are bf16-exact and state/history are fp32 in every combo, so the 32 one-row
        // commit-1 reference states and histories are bit-identical across all 4 combos.
        std::vector<std::vector<float>> ref_state(32), ref_hist(32);
        {
            DeviceCall& ref_call = call_of(kBitwise);
            Inputs one = base;
            for (std::uint32_t r = 0; r < 32; ++r) {
                one.parts = {{0, r, 1, 1}};
                if (r == 0) {
                    ref_call.load(one);
                } else {
                    const auto table = gdn_step_table(one.parts, ref_call.sets);
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<std::uint32_t>(table.begin(), table.end()), ref_call.parts.tensor_spec()),
                        ref_call.parts,
                        ttnn::QueueId(0));
                }
                ref_call.run();
                ref_state[r] = read_state_sets(ref_call.state, 0U, 1U);
                const auto h = ref_call.conv_state.to_vector<float>();
                ref_hist[r].assign(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(3 * kChannels));
            }
        }
        // Pre-upload the two state/conv_state variants (set 0 for n == 32, set 3 for n < 32) once on device.
        Inputs base_set3 = base;
        std::copy_n(base_set3.state.begin(), kStateSet, base_set3.state.begin() + 3 * kStateSet);
        std::copy_n(base_set3.conv_state.begin(), 3 * kChannels, base_set3.conv_state.begin() + 3 * 3 * kChannels);
        const DeviceCall& spec_call = call_of(kBitwise);
        const DevState dev_0 = upload_state(spec_call, base);
        const DevState dev_3 = upload_state(spec_call, base_set3);

        for (const Combo& combo : kCombos) {
            CAPTURE(combo.qkv == DataType::FLOAT32);
            CAPTURE(combo.out == DataType::FLOAT32);
            DeviceCall& call = call_of(combo);
            for (const std::uint32_t n : {1U, 2U, 4U, 5U, 8U, 32U}) {
                CAPTURE(n);
                // n == 32 is in-place (set 0, slot 0); smaller n use out-of-place (set 3, slot 10).
                const std::uint32_t set = n == 32 ? 0U : 3U;
                const std::uint32_t slot = n == 32 ? 0U : 10U;
                const DevState& ds = set == 0 ? dev_0 : dev_3;
                Inputs in = set == 0 ? base : base_set3;
                in.parts = {{set, 0, n, n}};
                call.load_from_device(in, ds.state, ds.conv_state);
                call.run();
                const std::vector<float> noslot_out = call.out.to_vector<float>();
                in.parts = {{set, 0, n, 0, slot}};
                call.load_from_device(in, ds.state, ds.conv_state);
                call.run();
                const auto slotted_out = call.out.to_vector<float>();
                const auto slotted_slots = read_state_sets(call.state, slot, n);
                const auto slotted_conv = call.conv_state.to_vector<float>();
                CHECK(differing_bits(slotted_out, noslot_out) == 0);
                for (std::uint32_t r = 0; r < n; ++r) {
                    CAPTURE(r);
                    CHECK(differing_bits(state_of(slotted_slots, r), ref_state[r]) == 0);
                    CHECK(differing_bits(hist_of(slotted_conv, slot + r), ref_hist[r]) == 0);
                }
                // For out-of-place, the source set itself must be unchanged.
                if (set != slot) {
                    const auto src_state = read_state_sets(call.state, set, 1U);
                    CHECK(differing_bits(src_state, state_of(in.state, set)) == 0);
                    CHECK(differing_bits(hist_of(slotted_conv, set), hist_of(in.conv_state, set)) == 0);
                }
            }
        }
    }

    TEST_CASE("device: chaining from slot + a - 1 (a = 1..4), including in place") {
        const auto state_of = [](const std::vector<float>& s, std::uint32_t set) {
            return std::span<const float>(s).subspan(set * kStateSet, kStateSet);
        };
        const auto hist_of = [](const std::vector<float>& h, std::uint32_t set) {
            return std::span<const float>(h).subspan(3 * set * kChannels, 3 * kChannels);
        };
        DeviceCall& call = call_of(kBitwise);
        const Inputs step1_in = make_inputs({{4, 0, 4, 0, 4}}, 81);
        const Inputs step2_base = make_inputs({{4, 8, 4, 0, 4}}, 82);
        // Step 1: 4-row in-place slot call into [4, 8).
        const Got after1 = run_call(call, step1_in);
        const ttnn::Tensor tiled_step1_state = ttnn::Tensor::from_vector(step1_in.state, call.state.tensor_spec());
        const ttnn::Tensor tiled_step1_conv =
            ttnn::Tensor::from_vector(step1_in.conv_state, call.conv_state.tensor_spec());
        const ttnn::Tensor tiled_after1_state = ttnn::Tensor::from_vector(after1.state, call.state.tensor_spec());
        const ttnn::Tensor tiled_after1_conv =
            ttnn::Tensor::from_vector(after1.conv_state, call.conv_state.tensor_spec());
        for (const std::uint32_t a : {1U, 2U, 3U, 4U}) {
            CAPTURE(a);
            const std::uint32_t read_set = 4U + a - 1U;
            // Reference: a one-row calls from step1_in, followed by 4 one-row calls from step2_base.
            Inputs ref = step1_in;
            for (std::uint32_t r = 0; r < a; ++r) {
                ref.parts = {{4, r, 1, 1}};
                if (r == 0) {
                    call.load_cached(ref, tiled_step1_state, tiled_step1_conv);
                } else {
                    call.load_step(ref);
                }
                call.run();
            }
            std::vector<float> ref_out;
            std::vector<std::vector<float>> ref_s(4), ref_h(4);
            Inputs ref2 = step2_base;
            ref2.conv_w = step1_in.conv_w;
            for (std::uint32_t r = 0; r < 4; ++r) {
                ref2.parts = {{4, 8 + r, 1, 1}};
                call.load_step(ref2);
                call.run();
                const auto o = call.out.to_vector<float>();
                ref_out.insert(
                    ref_out.end(),
                    o.begin() + static_cast<std::ptrdiff_t>((8 + r) * kOutWidth),
                    o.begin() + static_cast<std::ptrdiff_t>((8 + r + 1) * kOutWidth));
                ref_s[r] = read_state_sets(call.state, 4U, 1U);
                const auto h = call.conv_state.to_vector<float>();
                ref_h[r].assign(hist_of(h, 4).begin(), hist_of(h, 4).end());
            }
            // Test both in-place reuse of [4, 8) and out-of-place [16, 20).
            for (const std::uint32_t next_slot : {4U, 16U}) {
                CAPTURE(next_slot);
                Inputs chained = step2_base;
                chained.conv_w = step1_in.conv_w;
                chained.parts = {{read_set, 8, 4, 0, next_slot}};
                call.load_cached(chained, tiled_after1_state, tiled_after1_conv);
                call.run();
                const auto got_out = call.out.to_vector<float>();
                const auto got_state = read_state_sets(call.state, next_slot, 4U);
                const auto got_conv = call.conv_state.to_vector<float>();
                CHECK(
                    differing_bits(std::span<const float>(got_out).subspan(8 * kOutWidth, 4 * kOutWidth), ref_out) ==
                    0);
                for (std::uint32_t r = 0; r < 4; ++r) {
                    CAPTURE(r);
                    CHECK(differing_bits(state_of(got_state, r), ref_s[r]) == 0);
                    CHECK(differing_bits(hist_of(got_conv, next_slot + r), ref_h[r]) == 0);
                }
            }
        }
    }

    TEST_CASE("device: 8 slot parts x 4 rows and mixed slot + no-slot parts keep unnamed sets untouched") {
        constexpr int kBigSets = 40;
        const auto state_of = [](const std::vector<float>& s, std::uint32_t set) {
            return std::span<const float>(s).subspan(set * kStateSet, kStateSet);
        };
        const auto hist_of = [](const std::vector<float>& h, std::uint32_t set) {
            return std::span<const float>(h).subspan(3 * set * kChannels, 3 * kChannels);
        };
        DeviceCall call(kBitwise, kBigSets);

        SUBCASE("8 slot parts x 4 rows on 40 sets") {
            std::vector<GdnPart> parts;
            for (std::uint32_t i = 0; i < 8; ++i) {
                parts.push_back({4 * i, 4 * i, 4, 0, 4 * i});
            }
            const Inputs in = make_inputs(parts, 91, kBigSets);
            const DevState dev_in = upload_state(call, in);
            call.load_from_device(in, dev_in.state, dev_in.conv_state);
            call.run();
            const Got got{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            // Check each part against running that part alone, and sets 32..39 untouched.
            for (const GdnPart& p : parts) {
                CAPTURE(p.set);
                Inputs alone = in;
                alone.parts = {p};
                call.load_from_device(alone, dev_in.state, dev_in.conv_state);
                call.run();
                const auto want_out = call.out.to_vector<float>();
                const auto want_state = read_state_sets(call.state, p.slot, p.rows);
                const auto want_conv = call.conv_state.to_vector<float>();
                CHECK(
                    differing_bits(
                        std::span<const float>(got.out).subspan(p.first_row * kOutWidth, p.rows * kOutWidth),
                        std::span<const float>(want_out).subspan(p.first_row * kOutWidth, p.rows * kOutWidth)) == 0);
                for (std::uint32_t r = 0; r < p.rows; ++r) {
                    CHECK(differing_bits(state_of(got.state, p.slot + r), state_of(want_state, r)) == 0);
                    CHECK(differing_bits(hist_of(got.conv_state, p.slot + r), hist_of(want_conv, p.slot + r)) == 0);
                }
            }
            for (std::uint32_t s = 32; s < kBigSets; ++s) {
                CHECK(differing_bits(state_of(got.state, s), state_of(in.state, s)) == 0);
                CHECK(differing_bits(hist_of(got.conv_state, s), hist_of(in.conv_state, s)) == 0);
            }
        }

        SUBCASE("6 slot parts x 4 rows beside commit-0 and commit=rows no-slot parts") {
            std::vector<GdnPart> parts;
            for (std::uint32_t i = 0; i < 6; ++i) {
                parts.push_back({4 * i + (i % 4), 4 * i, 4, 0, 4 * i});
            }
            parts.push_back({28, 24, 4, 0});  // no-slot, commit 0
            parts.push_back({29, 28, 4, 4});  // no-slot, commit = rows
            const Inputs in = make_inputs(parts, 92, kBigSets);
            const DevState dev_in = upload_state(call, in);
            call.load_from_device(in, dev_in.state, dev_in.conv_state);
            call.run();
            const Got got{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            for (const GdnPart& p : parts) {
                CAPTURE(p.set);
                Inputs alone = in;
                alone.parts = {p};
                call.load_from_device(alone, dev_in.state, dev_in.conv_state);
                call.run();
                const auto want_out = call.out.to_vector<float>();
                const auto want_conv = call.conv_state.to_vector<float>();
                CHECK(
                    differing_bits(
                        std::span<const float>(got.out).subspan(p.first_row * kOutWidth, p.rows * kOutWidth),
                        std::span<const float>(want_out).subspan(p.first_row * kOutWidth, p.rows * kOutWidth)) == 0);
                if (p.slot != ttiom::ops::kGdnNoSlot) {
                    const auto want_state = read_state_sets(call.state, p.slot, p.rows);
                    for (std::uint32_t r = 0; r < p.rows; ++r) {
                        CHECK(differing_bits(state_of(got.state, p.slot + r), state_of(want_state, r)) == 0);
                        CHECK(differing_bits(hist_of(got.conv_state, p.slot + r), hist_of(want_conv, p.slot + r)) == 0);
                    }
                } else {
                    const auto want_state = read_state_sets(call.state, p.set, 1U);
                    CHECK(differing_bits(state_of(got.state, p.set), want_state) == 0);
                    CHECK(differing_bits(hist_of(got.conv_state, p.set), hist_of(want_conv, p.set)) == 0);
                }
            }
            // Unnamed sets: 24..27 and 30..39 must be bit-identical to initial input.
            for (const std::uint32_t s : {24U, 25U, 26U, 27U, 30U, 31U, 35U, 39U}) {
                CHECK(differing_bits(state_of(got.state, s), state_of(in.state, s)) == 0);
                CHECK(differing_bits(hist_of(got.conv_state, s), hist_of(in.conv_state, s)) == 0);
            }
        }
    }

    TEST_CASE("device: trace replay alternating slot and no-slot tables, one program, zero allocation") {
        DeviceCall& call = call_of(kBitwise);
        ttnn::MeshDevice* mesh = &device();
        auto& cache = device().get_program_cache();
        const Inputs warmup = make_inputs({{0, 0, 4, 0, 0}}, 101);
        call.load(warmup);
        call.run();
        const std::size_t entries = cache.num_entries();

        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        call.run();
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));

        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes;

        std::vector<GdnPart> v4x8;
        for (std::uint32_t i = 0; i < 8; ++i) {
            v4x8.push_back({4 * i, 4 * i, 4, 0, 4 * i});
        }
        const std::vector<std::vector<GdnPart>> tables{
            {{4, 0, 4, 0, 4}, {10, 4, 4, 0, 12}},
            kThreeParts,
            v4x8,
            {{2, 0, 4, 0, 0}, {20, 4, 4, 0}, {21, 8, 4, 4}},
        };
        for (std::size_t t = 0; t < tables.size(); ++t) {
            CAPTURE(t);
            const Inputs in = make_inputs(tables[t], 102 + static_cast<std::uint32_t>(t));
            const HostState hs = tilize_state(call, in);
            call.load_cached(in, hs.state, hs.conv_state);
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            const Got replayed{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            call.load_cached(in, hs.state, hs.conv_state);
            call.run();
            const Got eager{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            CHECK(differing_bits(replayed.out, eager.out) == 0);
            CHECK(differing_bits(replayed.state, eager.state) == 0);
            CHECK(differing_bits(replayed.conv_state, eager.conv_state) == 0);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(cache.num_entries() == entries);
        CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1);
        ttnn::operations::trace::release_trace(mesh, id);
    }

    TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
        using Has = doctest::Contains;
        DeviceCall& c = call_of(kBitwise);
        c.load(make_inputs({{0, 0, 1, 1}}, 61));
        const auto call = [&](const ttnn::Tensor& qkv,
                              const ttnn::Tensor& g,
                              const ttnn::Tensor& conv_w,
                              const ttnn::Tensor& state,
                              const ttnn::Tensor& out,
                              int hk) {
            ttiom::ops::gdn_step(qkv, g, c.beta, conv_w, c.parts, state, c.conv_state, out, hk);
        };
        call(c.qkv, c.g, c.conv_w, c.state, c.out, kHk);
        CHECK_THROWS_WITH_AS(
            call(
                DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kChannels - 128})),
                c.g,
                c.conv_w,
                c.state,
                c.out,
                kHk),
            Has("gdn_step: qkv [1, 1, 32, 8064] is not [1, 1, 32, 8192]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.qkv, c.g, c.conv_w, c.state, c.out, 3),
            Has("is not a multiple of key_heads 3"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(
                c.qkv,
                DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kHv})),
                c.conv_w,
                c.state,
                c.out,
                kHk),
            Has("gdn_step: g is not FLOAT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(
                c.qkv,
                c.g,
                DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 4, kChannels})),
                c.state,
                c.out,
                kHk),
            Has("gdn_step: conv_w is not in ROW_MAJOR layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(
                c.qkv,
                c.g,
                c.conv_w,
                DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, kHv, 128, 128}, true)),
                c.out,
                kHk),
            Has("gdn_step: state is not in DRAM"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.qkv, c.g, c.conv_w, c.state, c.qkv, kHk),
            Has("gdn_step: out and qkv are the same buffer"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.qkv.cpu(), c.g, c.conv_w, c.state, c.out, kHk),
            Has("gdn_step: qkv is not on the device"),
            std::invalid_argument);
    }

    TEST_CASE("device: gates fold is bitwise equal to ttnn gate ops + gdn_step") {
        // Compute g, beta via today's composite (gdn.cpp:184-193) and compare bitwise against GdnGates fold
        // across all 4 dtype combos, no-slot / slot / mixed tables, page views, and edge values.
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const auto& fx = cases[0];

        auto run_gates_check = [&](Combo combo,
                                   const Inputs& in,
                                   const DevState& dev_in,
                                   const std::vector<float>& a_v,
                                   const std::vector<float>& b_v,
                                   const std::vector<float>& neg_a_v,
                                   const std::vector<float>& dt_bias_v,
                                   bool use_page_view) {
            const bool l1 = combo.l1();
            DeviceCall& call = call_of(combo);
            ttnn::Tensor ab_merged;
            ttnn::Tensor a_t, b_t;
            if (use_page_view) {
                const std::uint32_t banks = device().allocator()->get_num_banks(l1 ? BufferType::L1 : BufferType::DRAM);
                const std::uint32_t width = (banks + 1) * kHv;
                std::vector<float> ab(32 * width, 0.0F);
                for (std::size_t r = 0; r < 32; ++r) {
                    std::copy_n(a_v.data() + (r * kHv), kHv, ab.data() + (r * width));
                    std::copy_n(b_v.data() + (r * kHv), kHv, ab.data() + (r * width) + (banks * kHv));
                }
                ab_merged = ttnn::Tensor::from_vector(
                    ab, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, width}, l1), &device());
                a_t = ttiom::dense::page_view(ab_merged, ttnn::Shape({1, 1, 32, kHv}), 0);
                b_t = ttiom::dense::page_view(ab_merged, ttnn::Shape({1, 1, 32, kHv}), banks);
            } else {
                a_t = ttnn::Tensor::from_vector(
                    a_v, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}, l1), &device());
                b_t = ttnn::Tensor::from_vector(
                    b_v, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}, l1), &device());
            }
            const ttnn::Tensor neg_a_t = ttnn::Tensor::from_vector(
                neg_a_v, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 1, kHv}, l1), &device());
            const ttnn::Tensor dt_bias_t = ttnn::Tensor::from_vector(
                dt_bias_v, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 1, kHv}, l1), &device());

            // 1. Composite chain: ttnn::add -> softplus -> multiply, sigmoid(ACCURATE) -> gdn_step
            call.load_from_device(in, dev_in.state, dev_in.conv_state);
            ttnn::add(a_t, dt_bias_t, std::nullopt, std::nullopt, call.g);
            ttnn::softplus(call.g, 1.0F, 20.0F, std::nullopt, call.g);
            ttnn::multiply(call.g, neg_a_t, std::nullopt, std::nullopt, call.g);
            ttnn::sigmoid(
                b_t,
                static_cast<int>(ttnn::operations::unary::VecMode::RC),
                ttnn::operations::unary::SigmoidMode::ACCURATE,
                std::nullopt,
                call.beta);
            call.run();
            const Got want{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};

            // 2. Folded gates overload
            call.load_from_device(in, dev_in.state, dev_in.conv_state);
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{a_t, b_t, neg_a_t, dt_bias_t},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk);
            const Got got{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};

            CHECK(differing_bits(got.out, want.out) == 0);
            CHECK(differing_bits(got.state, want.state) == 0);
            CHECK(differing_bits(got.conv_state, want.conv_state) == 0);
            return got;
        };

        // Fixture inputs across all 4 combos (with page views on the first combo)
        const auto narrow = [](const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); };
        const std::vector<float> fx_a = narrow(fx.a), fx_b = narrow(fx.b), fx_neg_a = narrow(fx.neg_a),
                                 fx_dt_bias = narrow(fx.dt_bias);
        const Inputs fx_in = fixture_inputs(fx);
        const DevState fx_dev = upload_state(call_of(kBitwise), fx_in);
        for (std::size_t ci = 0; ci < 4; ++ci) {
            CAPTURE(ci);
            const Got got = run_gates_check(kCombos[ci], fx_in, fx_dev, fx_a, fx_b, fx_neg_a, fx_dt_bias, ci == 0);
            if (ci == 0) {
                const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
                std::vector<double> ref_out(32 * kOutWidth), ref_state = wide(fx_in.state),
                                                             ref_hist = wide(fx_in.conv_state);
                ttiom::test::gdn_reference(
                    {kHk, kHv, kSets},
                    fx_in.parts,
                    wide(fx_in.qkv),
                    ttiom::test::GdnRefGates{fx.a, fx.b, fx.neg_a, fx.dt_bias},
                    wide(fx_in.conv_w),
                    ref_state,
                    ref_hist,
                    ref_out);
                check_accuracy(got, {ref_out, ref_state, ref_hist}, fx_in, kCombos[ci].out);
            }
        }

        // Seeded edge cases: a + dt_bias > 20, < -20, +0, -0, |b| >= 30, across no-slot, slot, and mixed tables
        std::mt19937 rng(7011);
        std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
        std::vector<float> edge_a(32 * kHv), edge_b(32 * kHv), edge_neg_a(kHv), edge_dt(kHv);
        for (float& v : edge_a) {
            v = dist(rng);
        }
        for (float& v : edge_b) {
            v = dist(rng);
        }
        for (float& v : edge_neg_a) {
            v = -std::exp(dist(rng));
        }
        for (float& v : edge_dt) {
            v = dist(rng);
        }
        edge_dt[0] = 0.0F;
        edge_dt[1] = -0.0F;
        for (std::size_t r = 0; r < 32; ++r) {
            edge_a[r * kHv + 0] = 0.0F;    // +0
            edge_a[r * kHv + 1] = -0.0F;   // -0
            edge_a[r * kHv + 2] = 25.0F;   // a + dt_bias > 20
            edge_a[r * kHv + 3] = -25.0F;  // a + dt_bias < -20
            edge_b[r * kHv + 0] = 0.0F;
            edge_b[r * kHv + 1] = -0.0F;
            edge_b[r * kHv + 2] = 35.0F;   // |b| >= 30
            edge_b[r * kHv + 3] = -35.0F;  // |b| >= 30
        }
        const std::vector<std::vector<GdnPart>> tables{
            kThreeParts,
            {{4, 0, 4, 0, 4}, {10, 4, 4, 0, 12}},
            {{2, 0, 4, 0, 0}, {20, 4, 4, 0}, {21, 8, 4, 4}},
        };
        for (std::size_t ti = 0; ti < tables.size(); ++ti) {
            CAPTURE(ti);
            const Inputs in = make_inputs(tables[ti], 200 + static_cast<std::uint32_t>(ti));
            const DevState dev_in = upload_state(call_of(kBitwise), in);
            run_gates_check(kBitwise, in, dev_in, edge_a, edge_b, edge_neg_a, edge_dt, ti == 1);
        }
    }

    namespace {

    struct CachedDevInput {
        Inputs in;
        DevState dev;
    };

    struct CachedHostInput {
        Inputs in;
        HostState host;
    };

    struct FoldFixture {
        const ttiom::test::GdnCase& fx;
        Inputs fx_in;
        DevState fx_dev;
        std::vector<bool> named;
        std::vector<float> fx_a, fx_b, fx_neg_a, fx_dt_bias, fx_z, fx_nw;
        ttnn::Tensor a_t, b_t, neg_a_t, dt_bias_t, z_t, z_fin_t, nw_t;
        ttnn::Tensor ind_a_t, ind_b_t, ind_z_t, asym_a_t, asym_b_t, asym_z_t;
        // Pre-uploaded / pre-tilized inputs shared across gates-only, norm-only, and gates+norm invariant suites.
        CachedDevInput ind_base, ind_moved, ind_among_22, ind_among_23;
        CachedDevInput asym_base, asym_pair;
        CachedDevInput unroll_in, c0_in, slot_base, mix_in, trace_w;
        std::vector<CachedHostInput> trace_inputs;

        static FoldFixture make() {
            static const std::vector<ttiom::test::GdnCase> cases = ttiom::test::read_gdn_cases(kInputs);
            REQUIRE(!cases.empty());
            const auto& fx = cases[0];
            const auto narrow = [](const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); };
            const Inputs fx_in = fixture_inputs(fx);
            const DeviceCall& spec_call = call_of(kBitwise);
            DevState fx_dev = upload_state(spec_call, fx_in);
            const std::vector<float> fx_a = narrow(fx.a), fx_b = narrow(fx.b), fx_neg_a = narrow(fx.neg_a),
                                     fx_dt_bias = narrow(fx.dt_bias), fx_z = narrow(fx.z), fx_nw = narrow(fx.norm_w);
            const auto named = rows_in_parts(fx.parts);
            // Put NaN in unused rows of z to prove unused rows are never read and produce +0.
            std::vector<float> z_nan = fx_z;
            for (std::size_t r = 0; r < 32; ++r) {
                if (!named[r]) {
                    std::fill_n(z_nan.begin() + static_cast<std::ptrdiff_t>(r * kOutWidth), kOutWidth, kNaN);
                }
            }
            std::vector<float> ind_a = fx_a, ind_b = fx_b, ind_z = fx_z;
            std::copy_n(ind_a.begin(), 5 * kHv, ind_a.begin() + static_cast<std::ptrdiff_t>(13 * kHv));
            std::copy_n(ind_b.begin(), 5 * kHv, ind_b.begin() + static_cast<std::ptrdiff_t>(13 * kHv));
            std::copy_n(ind_z.begin(), 5 * kOutWidth, ind_z.begin() + static_cast<std::ptrdiff_t>(13 * kOutWidth));
            std::vector<float> asym_a = fx_a, asym_b = fx_b, asym_z = fx_z;
            std::copy_n(asym_a.begin(), 12 * kHv, asym_a.begin() + static_cast<std::ptrdiff_t>(20 * kHv));
            std::copy_n(asym_b.begin(), 12 * kHv, asym_b.begin() + static_cast<std::ptrdiff_t>(20 * kHv));
            std::copy_n(asym_z.begin(), 12 * kOutWidth, asym_z.begin() + static_cast<std::ptrdiff_t>(20 * kOutWidth));

            auto make_dev = [&](Inputs in) {
                DevState d = upload_state(spec_call, in);
                return CachedDevInput{std::move(in), std::move(d)};
            };
            const GdnPart alone{0, 0, 5, 5};
            const GdnPart moved{31, 13, 5, 5};
            const Inputs ind_base_in = make_inputs({alone}, 21);
            Inputs ind_moved_in = make_inputs({moved}, 22);
            place(ind_base_in, alone, ind_moved_in, moved.set, moved.first_row);
            Inputs ind_among_22_in =
                make_inputs({{1, 0, 5, 5}, {2, 5, 5, 5}, moved, {3, 18, 5, 5}, {4, 23, 5, 5}, {5, 28, 4, 4}}, 22U);
            place(ind_base_in, alone, ind_among_22_in, moved.set, moved.first_row);
            Inputs ind_among_23_in =
                make_inputs({{1, 0, 5, 5}, {2, 5, 5, 5}, moved, {3, 18, 5, 5}, {4, 23, 5, 5}, {5, 28, 4, 4}}, 23U);
            place(ind_base_in, alone, ind_among_23_in, moved.set, moved.first_row);
            const GdnPart s1_alone{1, 0, 12, 12};
            const GdnPart s1_pair{1, 20, 12, 12};
            const Inputs asym_base_in = make_inputs({s1_alone}, 24);
            Inputs asym_pair_in = make_inputs({{0, 0, 20, 20}, s1_pair}, 25);
            place(asym_base_in, s1_alone, asym_pair_in, s1_pair.set, s1_pair.first_row);

            const std::vector<std::vector<GdnPart>> trace_tables{
                {{0, 0, 1, 1}},
                {{4, 0, 4, 0, 4}, {10, 4, 4, 0, 12}},
                kThreeParts,
            };
            std::vector<CachedHostInput> trace_inputs;
            trace_inputs.reserve(trace_tables.size());
            for (std::size_t ti = 0; ti < trace_tables.size(); ++ti) {
                Inputs in = make_inputs(trace_tables[ti], 360 + static_cast<std::uint32_t>(ti));
                HostState hs = tilize_state(spec_call, in);
                trace_inputs.push_back(CachedHostInput{std::move(in), std::move(hs)});
            }

            return FoldFixture{
                fx,
                fx_in,
                std::move(fx_dev),
                named,
                fx_a,
                fx_b,
                fx_neg_a,
                fx_dt_bias,
                fx_z,
                fx_nw,
                ttnn::Tensor::from_vector(fx_a, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}), &device()),
                ttnn::Tensor::from_vector(fx_b, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}), &device()),
                ttnn::Tensor::from_vector(fx_neg_a, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 1, kHv}), &device()),
                ttnn::Tensor::from_vector(fx_dt_bias, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 1, kHv}), &device()),
                ttnn::Tensor::from_vector(
                    z_nan, spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kOutWidth}), &device()),
                ttnn::Tensor::from_vector(
                    fx_z, spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kOutWidth}), &device()),
                ttnn::Tensor::from_vector(fx_nw, spec(DataType::BFLOAT16, Layout::TILE, {kHead}), &device()),
                ttnn::Tensor::from_vector(ind_a, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}), &device()),
                ttnn::Tensor::from_vector(ind_b, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}), &device()),
                ttnn::Tensor::from_vector(
                    ind_z, spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kOutWidth}), &device()),
                ttnn::Tensor::from_vector(asym_a, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}), &device()),
                ttnn::Tensor::from_vector(asym_b, spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}), &device()),
                ttnn::Tensor::from_vector(
                    asym_z, spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kOutWidth}), &device()),
                make_dev(ind_base_in),
                make_dev(std::move(ind_moved_in)),
                make_dev(std::move(ind_among_22_in)),
                make_dev(std::move(ind_among_23_in)),
                make_dev(asym_base_in),
                make_dev(std::move(asym_pair_in)),
                make_dev(make_inputs({{9, 3, 5, 5}}, 36)),
                make_dev(make_inputs({{3, 0, 4, 0}}, 301)),
                make_dev(make_inputs({{0, 0, 32, 32}}, 310)),
                make_dev(make_inputs({{0, 0, 4, 0, 4}, {10, 8, 3, 3}}, 340)),
                make_dev(make_inputs({{0, 0, 1, 1}}, 350)),
                std::move(trace_inputs),
            };
        }
    };

    const FoldFixture& fold_fixture() {
        static std::unique_ptr<FoldFixture> cached;
        if (!cached) {
            cached = std::make_unique<FoldFixture>(FoldFixture::make());
            ttiom::test::dense::before_device_close([] { cached.reset(); });
        }
        return *cached;
    }

    void check_fold_invariants(const char* name, bool use_gates, bool use_norm) {
        CAPTURE(name);
        const FoldFixture& f = fold_fixture();
        const ttiom::ops::GdnNorm norm_fin{f.z_fin_t, f.nw_t, 1e-6F};
        const ttiom::ops::GdnNorm norm_ind{f.ind_z_t, f.nw_t, 1e-6F};
        const ttiom::ops::GdnNorm norm_asym{f.asym_z_t, f.nw_t, 1e-6F};

        const auto state_of = [](const std::vector<float>& s, std::uint32_t set) {
            return std::span<const float>(s).subspan(set * kStateSet, kStateSet);
        };
        const auto hist_of = [](const std::vector<float>& h, std::uint32_t set) {
            return std::span<const float>(h).subspan(3 * set * kChannels, 3 * kChannels);
        };

        DeviceCall& fc_call = use_norm ? call_of({DataType::BFLOAT16, DataType::BFLOAT16}) : call_of(kBitwise);
        const auto invoke =
            [&](const ttnn::Tensor& a_in, const ttnn::Tensor& b_in, const ttiom::ops::GdnNorm& norm_in) {
                const std::optional<ttiom::ops::GdnNorm> opt_norm =
                    use_norm ? std::optional<ttiom::ops::GdnNorm>{norm_in} : std::nullopt;
                if (use_gates) {
                    ttiom::ops::gdn_step(
                        fc_call.qkv,
                        ttiom::ops::GdnGates{a_in, b_in, f.neg_a_t, f.dt_bias_t},
                        fc_call.conv_w,
                        fc_call.parts,
                        fc_call.state,
                        fc_call.conv_state,
                        fc_call.out,
                        kHk,
                        opt_norm);
                } else {
                    ttiom::ops::gdn_step(
                        fc_call.qkv,
                        ttiom::ops::GdnDecay{fc_call.g, fc_call.beta},
                        fc_call.conv_w,
                        fc_call.parts,
                        fc_call.state,
                        fc_call.conv_state,
                        fc_call.out,
                        kHk,
                        opt_norm);
                }
            };
        const auto run_combo = [&](const Inputs& in,
                                   const DevState& dev,
                                   const ttnn::Tensor& a_in,
                                   const ttnn::Tensor& b_in,
                                   const ttiom::ops::GdnNorm& norm_in) {
            fc_call.load_from_device(in, dev.state, dev.conv_state);
            invoke(a_in, b_in, norm_in);
            return Got{
                fc_call.out.to_vector<float>(),
                fc_call.state.to_vector<float>(),
                fc_call.conv_state.to_vector<float>()};
        };
        const auto run_combo_out = [&](const Inputs& in,
                                       const DevState& dev,
                                       const ttnn::Tensor& a_in,
                                       const ttnn::Tensor& b_in,
                                       const ttiom::ops::GdnNorm& norm_in) {
            fc_call.load_from_device(in, dev.state, dev.conv_state);
            invoke(a_in, b_in, norm_in);
            return fc_call.out.to_vector<float>();
        };

        const auto run_combo_part = [&](const CachedDevInput& ci,
                                        const GdnPart& p,
                                        const ttnn::Tensor& a_in,
                                        const ttnn::Tensor& b_in,
                                        const ttiom::ops::GdnNorm& norm_in) {
            fc_call.load_from_device(ci.in, ci.dev.state, ci.dev.conv_state);
            invoke(a_in, b_in, norm_in);
            const auto o = fc_call.out.to_vector<float>();
            const auto h = fc_call.conv_state.to_vector<float>();
            PartBits b;
            b.out.assign(
                o.begin() + static_cast<std::ptrdiff_t>(p.first_row * kOutWidth),
                o.begin() + static_cast<std::ptrdiff_t>((p.first_row + p.rows) * kOutWidth));
            b.state = read_state_sets(fc_call.state, p.set, 1U);
            b.history.assign(
                h.begin() + static_cast<std::ptrdiff_t>(3 * p.set * kChannels),
                h.begin() + static_cast<std::ptrdiff_t>(3 * (p.set + 1) * kChannels));
            return b;
        };

        // (a) Row independence: moving a 5-row part from (set 0, row 0) to (set 31, row 13), and among 5 other
        // parts whose inputs change across seeds.
        {
            const GdnPart alone{0, 0, 5, 5};
            const GdnPart moved{31, 13, 5, 5};
            const PartBits want_alone = run_combo_part(f.ind_base, alone, f.ind_a_t, f.ind_b_t, norm_ind);
            check_same(run_combo_part(f.ind_moved, moved, f.ind_a_t, f.ind_b_t, norm_ind), want_alone);

            for (const CachedDevInput* among : {&f.ind_among_22, &f.ind_among_23}) {
                const PartBits got = run_combo_part(*among, moved, f.ind_a_t, f.ind_b_t, norm_ind);
                check_same(got, want_alone);
            }

            // Asymmetric 2-part table (mirroring case1 M1): 12 rows at [20, 32) alongside a 20-row part mixes
            // c0 == c1 (Owner) and c0 < c1 (SplitCol) within S = 2, vs 12 rows alone at [0, 12).
            const GdnPart s1_alone{1, 0, 12, 12};
            const GdnPart s1_pair{1, 20, 12, 12};
            const PartBits want_s1 = run_combo_part(f.asym_base, s1_alone, f.asym_a_t, f.asym_b_t, norm_asym);
            check_same(run_combo_part(f.asym_pair, s1_pair, f.asym_a_t, f.asym_b_t, norm_asym), want_s1);
        }

        // (b) n rows = n one-row calls (non-slot commit n)
        {
            const GdnPart whole{9, 3, 5, 5};
            const PartBits want = run_combo_part(f.unroll_in, whole, f.a_t, f.b_t, norm_fin);
            PartBits got;
            Inputs one = f.unroll_in.in;
            for (std::uint32_t r = 0; r < whole.rows; ++r) {
                one.parts = {{whole.set, whole.first_row + r, 1, 1}};
                if (r == 0) {
                    fc_call.load_from_device(one, f.unroll_in.dev.state, f.unroll_in.dev.conv_state);
                } else {
                    const auto table = gdn_step_table(one.parts, kSets);
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<std::uint32_t>(table.begin(), table.end()), fc_call.parts.tensor_spec()),
                        fc_call.parts,
                        ttnn::QueueId(0));
                }
                invoke(f.a_t, f.b_t, norm_fin);
                const auto o = fc_call.out.to_vector<float>();
                got.out.insert(
                    got.out.end(),
                    o.begin() + static_cast<std::ptrdiff_t>((whole.first_row + r) * kOutWidth),
                    o.begin() + static_cast<std::ptrdiff_t>((whole.first_row + r + 1) * kOutWidth));
            }
            got.state = read_state_sets(fc_call.state, whole.set, 1U);
            const auto h = fc_call.conv_state.to_vector<float>();
            got.history.assign(hist_of(h, whole.set).begin(), hist_of(h, whole.set).end());
            check_same(got, want);
        }

        // (c) commit 0 writes nothing to state or conv_state, and matches commit n out
        {
            const Got c0_got = run_combo(f.c0_in.in, f.c0_in.dev, f.a_t, f.b_t, norm_fin);
            CHECK(differing_bits(c0_got.state, f.c0_in.in.state) == 0);
            CHECK(differing_bits(c0_got.conv_state, f.c0_in.in.conv_state) == 0);
            Inputs c4_in = f.c0_in.in;
            c4_in.parts[0].commit = 4;
            const std::vector<float> c4_out = run_combo_out(c4_in, f.c0_in.dev, f.a_t, f.b_t, norm_fin);
            CHECK(differing_bits(c0_got.out, c4_out) == 0);
        }

        // (d) State Slots bitwise equal to one-row commit-1 calls: full {1, 2, 4, 5, 8, 32} sweep on gates+norm;
        // {1, 4, 8} on gates-only and norm-only to avoid redundant 32-step 64 MiB state readbacks.
        {
            const bool full_sweep = use_gates && use_norm;
            const std::uint32_t max_rows = full_sweep ? 32U : 8U;
            const std::vector<std::uint32_t> full_rows{1U, 2U, 4U, 5U, 8U, 32U};
            const std::vector<std::uint32_t> short_rows{1U, 4U, 8U};
            const auto& n_rows_list = full_sweep ? full_rows : short_rows;
            std::vector<float> ref_out(max_rows * kOutWidth, 0.0F);
            std::vector<std::vector<float>> ref_state(max_rows), ref_hist(max_rows);
            Inputs one = f.slot_base.in;
            for (std::uint32_t r = 0; r < max_rows; ++r) {
                one.parts = {{0, r, 1, 1}};
                if (r == 0) {
                    fc_call.load_from_device(one, f.slot_base.dev.state, f.slot_base.dev.conv_state);
                } else {
                    const auto table = gdn_step_table(one.parts, kSets);
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<std::uint32_t>(table.begin(), table.end()), fc_call.parts.tensor_spec()),
                        fc_call.parts,
                        ttnn::QueueId(0));
                }
                invoke(f.a_t, f.b_t, norm_fin);
                const auto o = fc_call.out.to_vector<float>();
                ref_state[r] = read_state_sets(fc_call.state, 0U, 1U);
                const auto h = fc_call.conv_state.to_vector<float>();
                std::copy_n(
                    o.begin() + static_cast<std::ptrdiff_t>(r * kOutWidth),
                    kOutWidth,
                    ref_out.begin() + static_cast<std::ptrdiff_t>(r * kOutWidth));
                ref_hist[r].assign(hist_of(h, 0).begin(), hist_of(h, 0).end());
            }
            for (const std::uint32_t n_rows : n_rows_list) {
                CAPTURE(n_rows);
                Inputs slot_in = f.slot_base.in;
                slot_in.parts = {{0, 0, n_rows, 0, 0}};
                fc_call.load_from_device(slot_in, f.slot_base.dev.state, f.slot_base.dev.conv_state);
                invoke(f.a_t, f.b_t, norm_fin);
                const auto slot_out = fc_call.out.to_vector<float>();
                const auto slot_state = read_state_sets(fc_call.state, 0U, n_rows);
                const auto slot_conv = fc_call.conv_state.to_vector<float>();
                std::vector<float> want_out(32 * kOutWidth, 0.0F);
                std::copy_n(ref_out.begin(), n_rows * kOutWidth, want_out.begin());
                CHECK(differing_bits(slot_out, want_out) == 0);
                for (std::uint32_t r = 0; r < n_rows; ++r) {
                    CAPTURE(r);
                    CHECK(differing_bits(state_of(slot_state, r), ref_state[r]) == 0);
                    CHECK(differing_bits(hist_of(slot_conv, r), ref_hist[r]) == 0);
                }
            }
        }

        // (e) Unnamed sets untouched (mixed slot + no-slot table)
        {
            const Got mix_got = run_combo(f.mix_in.in, f.mix_in.dev, f.a_t, f.b_t, norm_fin);
            for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(kSets); ++s) {
                if ((s >= 4 && s < 8) || s == 10) {
                    continue;
                }
                CAPTURE(s);
                CHECK(differing_bits(state_of(mix_got.state, s), state_of(f.mix_in.in.state, s)) == 0);
                CHECK(differing_bits(hist_of(mix_got.conv_state, s), hist_of(f.mix_in.in.conv_state, s)) == 0);
            }
        }

        // (f) Trace replay alternating 3 tables with 1 program and zero allocation
        {
            auto& mesh = device();
            auto& cache = mesh.get_program_cache();
            fc_call.load_from_device(f.trace_w.in, f.trace_w.dev.state, f.trace_w.dev.conv_state);
            invoke(f.a_t, f.b_t, norm_fin);
            const std::size_t entries = cache.num_entries();
            const auto tid = ttnn::operations::trace::begin_trace_capture(&mesh, ttnn::QueueId(0));
            invoke(f.a_t, f.b_t, norm_fin);
            ttnn::operations::trace::end_trace_capture(&mesh, tid, ttnn::QueueId(0));
            tt::tt_metal::distributed::Synchronize(mesh, std::nullopt);
            const auto& alloc = mesh.allocator();
            const std::size_t dram = alloc->get_statistics(BufferType::DRAM).total_allocated_bytes;
            const std::size_t l1 = alloc->get_statistics(BufferType::L1).total_allocated_bytes;
            for (std::size_t ti = 0; ti < f.trace_inputs.size(); ++ti) {
                CAPTURE(ti);
                const CachedHostInput& ci = f.trace_inputs[ti];
                fc_call.load_cached(ci.in, ci.host.state, ci.host.conv_state);
                ttnn::operations::trace::execute_trace(&mesh, tid, ttnn::QueueId(0), true);
                const Got replayed{
                    fc_call.out.to_vector<float>(),
                    fc_call.state.to_vector<float>(),
                    fc_call.conv_state.to_vector<float>()};
                fc_call.load_cached(ci.in, ci.host.state, ci.host.conv_state);
                invoke(f.a_t, f.b_t, norm_fin);
                const Got eager{
                    fc_call.out.to_vector<float>(),
                    fc_call.state.to_vector<float>(),
                    fc_call.conv_state.to_vector<float>()};
                CHECK(differing_bits(replayed.out, eager.out) == 0);
                CHECK(differing_bits(replayed.state, eager.state) == 0);
                CHECK(differing_bits(replayed.conv_state, eager.conv_state) == 0);
            }
            tt::tt_metal::distributed::Synchronize(mesh, std::nullopt);
            CHECK(cache.num_entries() == entries);
            CHECK(alloc->get_statistics(BufferType::DRAM).total_allocated_bytes == dram);
            CHECK(alloc->get_statistics(BufferType::L1).total_allocated_bytes == l1);
            ttnn::operations::trace::release_trace(&mesh, tid);
        }
    }

    }  // namespace

    TEST_CASE("device: norm fold (owner, single, split-col) and L1 handoff with ds::Linear") {
        using ttiom::ops::detail::gdn_step_with_layout;
        using ttiom::ops::detail::GdnNormLayout;
        const FoldFixture& f = fold_fixture();
        const ttiom::ops::GdnNorm norm{f.z_t, f.nw_t, 1e-6F};

        // 1. All 3 layouts x {norm-only, gates+norm} on the fixture against HF / gdn_reference, bitwise equal
        // across Owner, Single, and SplitCol.
        DeviceCall& call = call_of({DataType::BFLOAT16, DataType::BFLOAT16});
        for (const bool with_gates : {false, true}) {
            CAPTURE(with_gates);
            std::optional<Got> ref_layout;
            for (const GdnNormLayout layout : {GdnNormLayout::Owner, GdnNormLayout::Single, GdnNormLayout::SplitCol}) {
                CAPTURE(static_cast<int>(layout));
                call.load_from_device(f.fx_in, f.fx_dev.state, f.fx_dev.conv_state);
                if (with_gates) {
                    gdn_step_with_layout(
                        call.qkv,
                        ttiom::ops::GdnGates{f.a_t, f.b_t, f.neg_a_t, f.dt_bias_t},
                        call.conv_w,
                        call.parts,
                        call.state,
                        call.conv_state,
                        call.out,
                        kHk,
                        norm,
                        layout);
                } else {
                    gdn_step_with_layout(
                        call.qkv,
                        ttiom::ops::GdnDecay{call.g, call.beta},
                        call.conv_w,
                        call.parts,
                        call.state,
                        call.conv_state,
                        call.out,
                        kHk,
                        norm,
                        layout);
                }
                const Got got{
                    call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
                if (!ref_layout) {
                    ref_layout = got;
                } else {
                    CHECK(differing_bits(got.out, ref_layout->out) == 0);
                    CHECK(differing_bits(got.state, ref_layout->state) == 0);
                    CHECK(differing_bits(got.conv_state, ref_layout->conv_state) == 0);
                }
                std::vector<float> o_got;
                std::vector<double> o_want;
                const auto& want_out = with_gates ? f.fx.fold_out : f.fx.norm_out;
                std::size_t not_zero = 0;
                for (std::size_t r = 0; r < 32; ++r) {
                    for (std::size_t e = 0; e < kOutWidth; ++e) {
                        if (f.named[r]) {
                            o_got.push_back(got.out[r * kOutWidth + e]);
                            o_want.push_back(want_out[r * kOutWidth + e]);
                        } else {
                            not_zero += bits(got.out[r * kOutWidth + e]) != 0 ? 1 : 0;
                        }
                    }
                }
                CHECK(not_zero == 0);
                const double l2 = rel_l2(o_got, o_want);
                MESSAGE("norm layout " << static_cast<int>(layout) << " gates=" << with_gates << " rel L2 " << l2);
                CHECK(l2 <= 4e-3);
            }
        }

        // 2. L1 WIDTH_SHARDED out handoff with ds::Linear::run_sharded (bitwise equal to run() reshard path)
        {
            namespace ds = ttiom::dense::ds;
            const ds::Device df = ds::device_facts(device());
            const ds::Plan plan = ds::plan(kOutWidth, 2048, 1, 1, df, DataType::FLOAT32, DataType::BFLOAT16);
            const ds::Linear lin(device(), plan, 32, tt::tt_metal::MathFidelity::HiFi4, DataType::FLOAT32);
            std::mt19937 rng(7022);
            std::uniform_real_distribution<float> wd(-0.1F, 0.1F);
            std::vector<float> w_host(std::size_t{kOutWidth} * 2048);
            for (float& v : w_host) {
                v = wd(rng);
            }
            const ttnn::Tensor w_ds = ttnn::Tensor::from_vector(
                w_host,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({kOutWidth, 2048}),
                    tt::tt_metal::TensorLayout(
                        DataType::BFLOAT16,
                        tt::tt_metal::PageConfig(Layout::TILE),
                        ds::weight_memory_config(plan, device()))),
                &device());
            const ttnn::Tensor out_l1 = DeviceCall::filled(tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, 32, kOutWidth}),
                tt::tt_metal::TensorLayout(
                    DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), lin.x_memory_config())));
            const ttnn::Tensor y_reshard = DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, 2048}));
            const ttnn::Tensor y_sharded = DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, 2048}));

            // DRAM interleaved out -> lin.run()
            call.load_from_device(f.fx_in, f.fx_dev.state, f.fx_dev.conv_state);
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{f.a_t, f.b_t, f.neg_a_t, f.dt_bias_t},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk,
                norm);
            lin.run(call.out, w_ds, y_reshard);

            // L1 WIDTH_SHARDED out -> lin.run_sharded()
            call.load_from_device(f.fx_in, f.fx_dev.state, f.fx_dev.conv_state);
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{f.a_t, f.b_t, f.neg_a_t, f.dt_bias_t},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                out_l1,
                kHk,
                norm);
            lin.run_sharded(out_l1, w_ds, y_sharded);
            CHECK(differing_bits(y_sharded.to_vector<float>(), y_reshard.to_vector<float>()) == 0);

            // ds::Linear::run_sharded validation
            CHECK_THROWS_AS(lin.run_sharded(call.out, w_ds, y_sharded), std::invalid_argument);
            const ds::Linear lin64(device(), plan, 64, tt::tt_metal::MathFidelity::HiFi4, DataType::FLOAT32);
            CHECK_THROWS_AS(lin64.run_sharded(out_l1, w_ds, y_sharded), std::invalid_argument);
        }
    }

    TEST_CASE("device: fold invariants (gates-only)") { check_fold_invariants("gates-only", true, false); }

    TEST_CASE("device: fold invariants (norm-only)") { check_fold_invariants("norm-only", false, true); }

    TEST_CASE("device: fold invariants (gates+norm)") { check_fold_invariants("gates+norm", true, true); }

    TEST_CASE("device: fold invalid calls") {
        const FoldFixture& f = fold_fixture();
        const ttiom::ops::GdnNorm norm{f.z_t, f.nw_t, 1e-6F};
        DeviceCall& call = call_of({DataType::BFLOAT16, DataType::BFLOAT16});
        using Has = doctest::Contains;
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{
                    DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kHv})),
                    f.b_t,
                    f.neg_a_t,
                    f.dt_bias_t},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk),
            Has("a is not FLOAT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{
                    f.a_t,
                    DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv * 2})),
                    f.neg_a_t,
                    f.dt_bias_t},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk),
            Has("b "),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{
                    f.a_t,
                    f.b_t,
                    DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 1, kHv})),
                    f.dt_bias_t},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk),
            Has("neg_a is not FLOAT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnGates{
                    f.a_t,
                    f.b_t,
                    f.neg_a_t,
                    DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}))},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk),
            Has("dt_bias "),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnDecay{call.g, call.beta},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk,
                ttiom::ops::GdnNorm{
                    DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kOutWidth})), f.nw_t, 1e-6F}),
            Has("z is not BFLOAT16"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnDecay{call.g, call.beta},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk,
                ttiom::ops::GdnNorm{
                    f.z_t, DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {kHead * 2})), 1e-6F}),
            Has("norm weight "),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnDecay{call.g, call.beta},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call_of(kBitwise).out,
                kHk,
                norm),
            Has("out is not BFLOAT16"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::gdn_step(
                call.qkv,
                ttiom::ops::GdnDecay{call.g, call.beta},
                call.conv_w,
                call.parts,
                call.state,
                call.conv_state,
                call.out,
                kHk,
                ttiom::ops::GdnNorm{f.z_t, f.nw_t, -1.0F}),
            Has("norm eps"),
            std::invalid_argument);
        {
            namespace ds = ttiom::dense::ds;
            const ds::Device df = ds::device_facts(device());
            const ds::Plan plan = ds::plan(kOutWidth, 2048, 1, 1, df, DataType::FLOAT32, DataType::BFLOAT16);
            const ds::Linear lin(device(), plan, 32, tt::tt_metal::MathFidelity::HiFi4, DataType::FLOAT32);
            const ttnn::Tensor out_l1 = DeviceCall::filled(tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, 32, kOutWidth}),
                tt::tt_metal::TensorLayout(
                    DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), lin.x_memory_config())));
            CHECK_THROWS_WITH_AS(
                ttiom::ops::gdn_step(
                    call.qkv,
                    ttiom::ops::GdnGates{f.a_t, f.b_t, f.neg_a_t, f.dt_bias_t},
                    call.conv_w,
                    call.parts,
                    call.state,
                    call.conv_state,
                    out_l1,
                    kHk),
                Has("out is not interleaved"),
                std::invalid_argument);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// long (opt-in, op_gdn_step_long): a 4,096-row Session against gdn_reference, and 32 Sessions at full occupancy.

namespace {

// Rel L2 per decay class (value head h % 3) of set 0's state and of out's 32 rows.
struct ClassErrors {
    std::array<double, 3> state{}, out{};
};

ClassErrors class_errors(
    std::span<const float> state,
    std::span<const double> state_want,
    std::span<const float> out,
    std::span<const double> out_want) {
    ClassErrors e;
    for (std::size_t k = 0; k < 3; ++k) {
        std::vector<float> s, o;
        std::vector<double> sw, ow;
        for (std::size_t h = k; h < kHv; h += 3) {
            s.insert(s.end(), state.begin() + h * kHeadBlock, state.begin() + (h + 1) * kHeadBlock);
            sw.insert(sw.end(), state_want.begin() + h * kHeadBlock, state_want.begin() + (h + 1) * kHeadBlock);
            for (std::size_t r = 0; r < 32; ++r) {
                const std::size_t at = r * kOutWidth + h * kHead;
                o.insert(o.end(), out.begin() + at, out.begin() + at + kHead);
                ow.insert(ow.end(), out_want.begin() + at, out_want.begin() + at + kHead);
            }
        }
        e.state[k] = rel_l2(s, sw);
        e.out[k] = rel_l2(o, ow);
    }
    return e;
}

std::vector<float> row_of(const std::vector<float>& v, std::size_t row, std::size_t width) {
    return {
        v.begin() + static_cast<std::ptrdiff_t>(row * width),
        v.begin() + static_cast<std::ptrdiff_t>((row + 1) * width)};
}

void set_row(std::vector<float>& v, std::size_t row, std::span<const float> r) {
    std::copy(r.begin(), r.end(), v.begin() + static_cast<std::ptrdiff_t>(row * r.size()));
}

}  // namespace

TEST_SUITE("long") {
    TEST_CASE("long: 4,096 rows in 128 calls of a 32-row part, against gdn_reference") {
        const GdnPart part{0, 0, 32, 32};
        const Inputs first = make_inputs({part}, 1000);
        const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
        const std::vector<double> conv_w = wide(first.conv_w);
        std::vector<double> state = wide(first.state), conv_state = wide(first.conv_state);
        std::vector<double> out(32 * kOutWidth);
        DeviceCall call(kBitwise);
        std::array<ClassErrors, 3> at{};
        int checkpoint = 0;
        for (int c = 0; c < 128; ++c) {
            const Inputs in = c == 0 ? first : make_inputs({part}, 1000 + static_cast<std::uint32_t>(c));
            if (c == 0) {
                call.load(in);
            } else {
                call.load_step(in);
            }
            call.run();
            ttiom::test::gdn_reference(
                {kHk, kHv, kSets}, in.parts, wide(in.qkv), wide(in.g), wide(in.beta), conv_w, state, conv_state, out);
            const int rows = 32 * (c + 1);
            if (rows == 256 || rows == 1024 || rows == 4096) {
                const auto got_state = call.state.to_vector<float>();
                const auto got_out = call.out.to_vector<float>();
                at[checkpoint] = class_errors(
                    std::span(got_state).first(kStateSet), std::span(state).first(kStateSet), got_out, out);
                for (std::size_t k = 0; k < 3; ++k) {
                    MESSAGE(
                        "rows " << rows << " class " << k << ": state rel L2 " << at[checkpoint].state[k]
                                << ", out rel L2 " << at[checkpoint].out[k]);
                    CHECK(at[checkpoint].state[k] <= 1e-3);
                    CHECK(at[checkpoint].out[k] <= 2e-3);
                }
                ++checkpoint;
            }
        }
        REQUIRE(checkpoint == 3);
        for (std::size_t k = 0; k < 3; ++k) {
            CAPTURE(k);
            CHECK((at[2].state[k] <= 1.5 * at[1].state[k] || at[2].state[k] <= 1e-5));
            CHECK((at[2].out[k] <= 1.5 * at[1].out[k] || at[2].out[k] <= 1e-5));
        }
    }

    TEST_CASE("long: 32 Sessions of 64 one-row steps match each Session alone") {
        // Session i starts from set 0 of make_inputs(seed 2000 + i); its step s row is row i of make_inputs(seed
        // 10000 + s, 32 rows); conv_w is Session 0's. The 32-set run puts Session i in set i at a row that a seeded
        // permutation per step picks.
        constexpr std::size_t kSessions = 32, kSteps = 64;
        const GdnPart at0{0, 0, 1, 1};
        Inputs base;                   // Session 0's, for conv_w
        std::vector<PartBits> starts;  // set 0's state and history only: make_inputs holds all 32 sets
        for (std::size_t i = 0; i < kSessions; ++i) {
            Inputs in = make_inputs({at0}, 2000 + static_cast<std::uint32_t>(i));
            starts.push_back(part_bits({{}, in.state, in.conv_state}, at0));
            if (i == 0) {
                base = std::move(in);
            }
        }
        std::vector<Inputs> steps;
        for (std::size_t s = 0; s < kSteps; ++s) {
            Inputs in = make_inputs({{0, 0, 32, 32}}, 10000 + static_cast<std::uint32_t>(s));
            in.state = {};
            in.conv_state = {};
            steps.push_back(std::move(in));
        }
        // Session i's step-s row, written at `row` of `to`.
        const auto put_row = [&](Inputs& to, std::size_t i, std::size_t s, std::size_t row) {
            set_row(to.qkv, row, row_of(steps[s].qkv, i, kChannels));
            set_row(to.g, row, row_of(steps[s].g, i, kHv));
            set_row(to.beta, row, row_of(steps[s].beta, i, kHv));
        };
        const auto blank = [&] {
            Inputs in = base;
            std::fill(in.qkv.begin(), in.qkv.end(), kNaN);
            std::fill(in.g.begin(), in.g.end(), kNaN);
            std::fill(in.beta.begin(), in.beta.end(), kNaN);
            std::fill(in.state.begin(), in.state.end(), kSentinelF);
            std::fill(in.conv_state.begin(), in.conv_state.end(), kSentinelF);
            return in;
        };
        DeviceCall call(kBitwise);

        // Each Session alone: set 0, first row 0.
        std::vector<std::vector<float>> alone_out(kSessions * kSteps);
        std::vector<PartBits> alone_end(kSessions);
        for (std::size_t i = 0; i < kSessions; ++i) {
            Inputs in = blank();
            in.parts = {at0};
            const PartBits& start = starts[i];
            std::copy(start.state.begin(), start.state.end(), in.state.begin());
            std::copy(start.history.begin(), start.history.end(), in.conv_state.begin());
            for (std::size_t s = 0; s < kSteps; ++s) {
                put_row(in, i, s, 0);
                if (s == 0) {
                    call.load(in);
                } else {
                    call.load_step(in);
                }
                call.run();
                alone_out[i * kSteps + s] = row_of(call.out.to_vector<float>(), 0, kOutWidth);
            }
            alone_end[i] = part_bits({{}, call.state.to_vector<float>(), call.conv_state.to_vector<float>()}, at0);
        }

        // All 32 Sessions in one call per step, set i at row row_s(i).
        Inputs in = blank();
        for (std::size_t i = 0; i < kSessions; ++i) {
            const PartBits& start = starts[i];
            std::copy(start.state.begin(), start.state.end(), in.state.begin() + i * kStateSet);
            std::copy(start.history.begin(), start.history.end(), in.conv_state.begin() + 3 * i * kChannels);
        }
        std::size_t out_bits = 0;
        for (std::size_t s = 0; s < kSteps; ++s) {
            std::vector<std::uint32_t> row(kSessions);
            std::iota(row.begin(), row.end(), 0U);
            std::shuffle(row.begin(), row.end(), std::mt19937(static_cast<std::uint32_t>(s)));
            in.parts.clear();
            for (std::size_t i = 0; i < kSessions; ++i) {
                in.parts.push_back({static_cast<std::uint32_t>(i), row[i], 1, 1});
                put_row(in, i, s, row[i]);
            }
            if (s == 0) {
                call.load(in);
            } else {
                call.load_step(in);
            }
            call.run();
            const auto out = call.out.to_vector<float>();
            for (std::size_t i = 0; i < kSessions; ++i) {
                out_bits += differing_bits(row_of(out, row[i], kOutWidth), alone_out[i * kSteps + s]);
            }
        }
        CHECK(out_bits == 0);
        const Got end{{}, call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
        for (std::size_t i = 0; i < kSessions; ++i) {
            CAPTURE(i);
            const PartBits got = part_bits(end, {static_cast<std::uint32_t>(i), 0, 1, 1});
            CHECK(differing_bits(got.state, alone_end[i].state) == 0);
            CHECK(differing_bits(got.history, alone_end[i].history) == 0);
        }
    }
}
