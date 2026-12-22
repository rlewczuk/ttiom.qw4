// SPDX-License-Identifier: Apache-2.0

// QSA/STATE's device half: QsaState (src/model/dense/qsa_state.hpp) built directly on the real config
// (real_config.hpp) at a small C, no Model Directory: its forms and refusals, golden and synthetic state loaded
// through the device's write path and read back (support/qsa_state_io.hpp), and topk_large_indices' tie order as
// QSA's stage calls it.
// QSA/BREADTH: tile_row_bytes (support/qsa_state_io.hpp) against tt-metal's own TILE pages (packed and unpacked by
// ttnn's host tensors, which open the device context; hence here and not in the host suite).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "model/dense/args.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "qsa_state_io.hpp"
#include "qsa_topk_ref.hpp"
#include "model/golden.hpp"
#include "real_config.hpp"
#include "rope_permutation.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/qsa_topk.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttnn_compat/indexer_ops.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttiom::test::dense::device;

constexpr q::KvFormat kBfp8{ttnn::DataType::BFLOAT8_B, 2}, kBf16{ttnn::DataType::BFLOAT16, 3};

const q::Qwen4Args& args() {
    static const q::Qwen4Args a = q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

TensorSpec spec(ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
    return {std::move(shape), TensorLayout(dtype, PageConfig(layout), MemoryConfig{})};
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (std::bit_cast<std::uint32_t>(a[j]) != std::bit_cast<std::uint32_t>(b[j])) {
            MESSAGE("first difference at " << j << ": " << a[j] << " vs " << b[j]);
            return false;
        }
    }
    return true;
}

float bf16(float x) {  // nearest even
    const auto b = std::bit_cast<std::uint32_t>(x);
    return std::bit_cast<float>(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16);
}

// What the state holds of HF-order rows [rows, width] whose heads of width `d` are RoPE-permuted on the device (d 0:
// not permuted), in HF order: permuted, rounded to bf16, for bfp8_b packed by tt-metal's host packer and unpacked,
// then unpermuted. One rule for K, V and pooled keys.
std::vector<float> stored(std::vector<float> v, int width, int d, ttnn::DataType dtype) {
    if (d != 0) {
        t::permute_rows(v, d, 64);
    }
    for (float& x : v) {
        x = bf16(x);
    }
    if (dtype == ttnn::DataType::BFLOAT8_B && !v.empty()) {
        const auto rows = static_cast<std::uint32_t>(v.size() / static_cast<std::size_t>(width));
        const std::uint32_t padded = (rows + 31) / 32 * 32;
        std::vector<float> tiles(std::size_t{padded} * static_cast<std::size_t>(width), 0.0F);
        std::copy(v.begin(), v.end(), tiles.begin());
        const ttnn::Tensor host = ttnn::Tensor::from_vector(
            tiles,
            spec(
                ttnn::DataType::BFLOAT8_B,
                ttnn::Layout::TILE,
                ttnn::Shape({1, 1, padded, static_cast<std::uint32_t>(width)})));
        const std::vector<float> back = host.to_vector<float>();
        std::copy_n(back.begin(), v.size(), v.begin());
    }
    if (d != 0) {
        t::unpermute_rows(v, d, 64);
    }
    return v;
}

void check_stored(const t::QsaRows& got, const t::QsaRows& in, ttnn::DataType dtype) {
    CHECK(bitwise(got.k, stored(in.k, 256, 256, dtype)));
    CHECK(bitwise(got.v, stored(in.v, 256, 0, dtype)));
    CHECK(bitwise(got.pooled, stored(in.pooled, 128, 128, dtype)));
}

std::vector<float> seeded(std::size_t n, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-3, 3);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(gen);
    }
    return v;
}

void check_tensor(const ttnn::Tensor& x, const ttnn::Shape& shape, ttnn::DataType dtype, ttnn::Layout layout) {
    CHECK(x.logical_shape() == shape);
    CHECK(x.dtype() == dtype);
    CHECK(x.layout() == layout);
    CHECK(x.memory_config() == MemoryConfig{});
}

// One [32, 32] row-major page through ttnn's host tensors in a TILE dtype, as bytes; and back.
std::vector<std::byte> tile_page(ttnn::DataType dtype, const std::vector<float>& values) {
    const ttnn::Tensor host =
        ttnn::Tensor::from_vector(values, spec(dtype, ttnn::Layout::TILE, ttnn::Shape({1, 1, 32, 32})));
    std::vector<std::byte> out;
    if (dtype == ttnn::DataType::BFLOAT16) {
        const auto v = tt::tt_metal::host_buffer::get_as<bfloat16>(host);
        out.resize(v.size() * sizeof(bfloat16));
        std::memcpy(out.data(), v.data(), out.size());
    } else {
        const auto v = tt::tt_metal::host_buffer::get_as<std::uint32_t>(host);
        out.resize(v.size() * sizeof(std::uint32_t));
        std::memcpy(out.data(), v.data(), out.size());
    }
    return out;
}

std::vector<float> tile_values(ttnn::DataType dtype, const std::vector<std::byte>& bytes) {
    const TensorSpec s = spec(dtype, ttnn::Layout::TILE, ttnn::Shape({1, 1, 32, 32}));
    if (dtype == ttnn::DataType::BFLOAT16) {
        std::vector<bfloat16> v(bytes.size() / sizeof(bfloat16));
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(v)), s).to_vector<float>();
    }
    std::vector<std::uint32_t> v(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(v)), s).to_vector<float>();
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("QsaState: forms at N 2, C 200 (S 256), both formats; refusals; make_qsa_state") {
        for (const q::KvFormat& f : {kBfp8, kBf16}) {
            CAPTURE(static_cast<int>(f.dtype));
            const q::QsaShape shape{200, f};
            q::QsaState s(args(), device(), shape, 2);
            CHECK(s.S() == 256);
            CHECK(s.sets() == 2);
            CHECK(s.format() == f);
            CHECK(s.bytes_per_session() == q::QsaState::bytes_for(shape));
            for (int i = 0; i < q::kQsaLayers; ++i) {
                CAPTURE(i);
                check_tensor(s.k(i), ttnn::Shape({2, 2, 256, 256}), f.dtype, ttnn::Layout::TILE);
                check_tensor(s.v(i), ttnn::Shape({2, 2, 256, 256}), f.dtype, ttnn::Layout::TILE);
                check_tensor(s.pooled(i), ttnn::Shape({1, 1, 2 * 64 + 32, 128}), f.dtype, ttnn::Layout::TILE);
                check_tensor(s.tail(i), ttnn::Shape({1, 1, 8, 128}), ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR);
            }
            CHECK(s.tail_slots() == 4);
            CHECK(s.layers() == q::kQsaLayers);
            CHECK_NOTHROW(s.reset(1));
            CHECK_THROWS_AS(s.reset(2), std::invalid_argument);
            CHECK_THROWS_AS(s.reset(-1), std::invalid_argument);
            CHECK_THROWS_AS((void)s.k(10), std::invalid_argument);
            CHECK_THROWS_AS((void)s.tail(-1), std::invalid_argument);
        }
        const q::QsaShape shape{200, kBfp8};
        CHECK_THROWS_AS(q::QsaState(args(), device(), shape, 0), std::invalid_argument);
        CHECK_THROWS_AS(q::QsaState(args(), device(), {200, {ttnn::DataType::FLOAT32, 2}}, 1), std::invalid_argument);
        CHECK_THROWS_AS(q::QsaState(args(), device(), {0, kBfp8}, 1), std::invalid_argument);
        q::Qwen4Args narrow = args();
        narrow.head_dim = 128;
        CHECK_THROWS_AS(q::QsaState(narrow, device(), shape, 1), std::invalid_argument);
        CHECK(q::make_qsa_state(args(), device(), shape, 1, std::vector<int>{0}) == nullptr);
        CHECK(q::make_qsa_state(args(), device(), shape, 1, std::vector<int>{0, 3}) != nullptr);
        CHECK(q::make_qsa_state(args(), device(), shape, 1, std::nullopt) != nullptr);
    }

    // Golden s1's state at 64 (layers 3 and 39), then a synthetic state at P = 67, into set 1 of 2; set 0 untouched.
    // Compared in HF order: expected = unpermute(the format's rounding of permute(input)) (stored()).
    TEST_CASE("QsaState: round trip of golden and synthetic state into set 1, both formats") {
        const t::Golden g = t::Golden::open("s1");
        for (const q::KvFormat& f : {kBfp8, kBf16}) {
            CAPTURE(static_cast<int>(f.dtype));
            q::QsaState s(args(), device(), {200, f}, 2);
            const std::vector<int> layers{3, 39};
            std::vector<t::QsaBytes> before;
            for (const int L : layers) {
                before.push_back(t::read_qsa_bytes(s, q::qsa_index(args(), L), 0, s.S()));
            }
            for (const int L : layers) {
                CAPTURE(L);
                const int i = q::qsa_index(args(), L);
                const t::QsaRows in = t::golden_qsa_rows(g, L, 64);
                REQUIRE(in.k.size() == std::size_t{64} * 2 * 256);
                REQUIRE(in.pooled.size() == std::size_t{16} * 128);
                REQUIRE(in.tail.empty());
                t::load_qsa_rows(s, i, 1, in);
                check_stored(t::read_qsa_rows(s, i, 1, 64), in, f.dtype);
            }
            // P = 67: K/V rows 0 … 66, pooled blocks 0 … 15, tail slots 0 … 2 of distinct values.
            t::QsaRows syn{.R = 67};
            syn.k = seeded(std::size_t{67} * 512, 1);
            syn.v = seeded(syn.k.size(), 2);
            syn.pooled = seeded(std::size_t{16} * 128, 3);
            syn.tail = seeded(std::size_t{3} * 128, 4);
            const int i = q::qsa_index(args(), 39);
            t::load_qsa_rows(s, i, 1, syn);
            const t::QsaRows got = t::read_qsa_rows(s, i, 1, 67);
            check_stored(got, syn, f.dtype);
            CHECK(bitwise(got.tail, syn.tail));
            for (std::size_t j = 0; j < layers.size(); ++j) {
                CAPTURE(layers[j]);
                CHECK(t::read_qsa_bytes(s, q::qsa_index(args(), layers[j]), 0, s.S()) == before[j]);
            }
        }
    }

    // Stage step 8's call: k 512 over bf16 ROW_MAJOR scores [1, 1, 32, N·S/4 + 32] at N 4, S 16,384, windows from
    // qsa_tables (a decode row of set u at p = 4w − 1: window (u·S/4, w)), equal values spread over each window and a
    // higher value outside. Asserted: picks score-descending (the top-k values the host's), distinct, inside the
    // window, sentinels after min(k, w); equal on two calls; minus the start, identical for every start. The order
    // among tied scores is not asserted (user 2026-12-09): measured, it is a fixed interleave, not by lower id (width
    // 7, 2 at even offsets: 6, 4, 2, 0, 5, 3, 1; width 512, all equal: 511, 495, …, 271, 510, 494, …), and at width
    // 4,096 the 448 picks of the 2-group straddling pick 512 are not its lowest ids (largest 2,556).
    TEST_CASE("topk_large_indices: tie order inside QSA's windows") {
        constexpr int kSets = 4;
        constexpr std::int64_t kS = 16384;
        constexpr std::uint32_t kRows = 32, kT = (kSets * kS / 4) + 32, kK = 512;
        std::vector<std::uint32_t> windows(2 * kRows, 0);
        std::uint32_t r = 0;
        for (const std::uint32_t w : {7U, 512U, 513U, 4096U}) {
            for (const int u : {0, 1, 3}) {
                const std::vector<std::int32_t> tokens{7}, sessions{u};
                const std::vector<std::int64_t> positions{(4 * std::int64_t{w}) - 1};
                const std::vector<ttiom::dense::Mode> modes{ttiom::dense::Mode::Decode};
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = tokens,
                    .start_pos = positions[0],
                    .logits = ttiom::dense::Logits::None,
                    .sessions = sessions,
                    .positions = positions,
                    .modes = modes};
                const q::QsaTables tables = q::qsa_tables(step, 32, kSets, kS);
                REQUIRE(tables.windows[0] == static_cast<std::uint32_t>(u * kS / 4));
                REQUIRE(tables.windows[1] == w);
                windows[2 * r] = tables.windows[0];
                windows[(2 * r) + 1] = tables.windows[1];
                ++r;
            }
        }
        REQUIRE(r == 12);
        const std::vector<float> scores = t::tie_scores(windows, kT);
        std::vector<bfloat16> bf(scores.size());
        for (std::size_t j = 0; j < scores.size(); ++j) {
            bf[j] = bfloat16(scores[j]);  // small integers: exact
        }
        const ttnn::Tensor x = ttnn::Tensor::from_vector(
            bf, spec(ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, kRows, kT})), &device());
        const ttnn::Tensor ranges = ttnn::Tensor::from_vector(
            windows, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kRows, 2})), &device());
        const auto top512 = [&] {
            return ttnn::experimental::topk_large_indices(
                       x,
                       kK,
                       std::nullopt,
                       std::nullopt,
                       0,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       ranges)
                .to_vector<std::uint32_t>();
        };
        const std::vector<std::uint32_t> got = top512();
        CHECK(top512() == got);
        const std::vector<std::vector<float>> want = t::expected_top_values(scores, windows, kT, kK);
        REQUIRE(got.size() == std::size_t{kRows} * kK);
        for (std::uint32_t row = 0; row < kRows; ++row) {
            CAPTURE(row);
            CAPTURE(windows[2 * row]);
            CAPTURE(windows[(2 * row) + 1]);
            const std::uint32_t start = windows[2 * row], len = windows[(2 * row) + 1];
            const auto first = got.begin() + static_cast<std::ptrdiff_t>(std::size_t{row} * kK);
            const std::vector<std::uint32_t> picks(first, first + kK);
            const std::size_t n = std::min<std::size_t>(kK, len);
            CHECK(std::all_of(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(n), [&](std::uint32_t id) {
                return id >= start && id < start + len;
            }));
            CHECK(std::all_of(picks.begin() + static_cast<std::ptrdiff_t>(n), picks.end(), [](std::uint32_t id) {
                return id == ttiom::ops::skip_row;
            }));
            std::vector<std::uint32_t> ids(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(n));
            std::sort(ids.begin(), ids.end());
            CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
            if (n == 0 || !std::all_of(ids.begin(), ids.end(), [&](std::uint32_t id) { return id < kT; })) {
                continue;
            }
            std::vector<float> values;
            for (std::size_t j = 0; j < n; ++j) {
                values.push_back(scores[(std::size_t{row} * kT) + picks[j]]);
            }
            CHECK(values == want[row]);  // descending, and the window's top values
        }
        // Minus the start, each width's rows are identical; width 7: 7 picks then 505 sentinels.
        for (std::uint32_t wi = 0; wi < 4; ++wi) {
            for (std::uint32_t k = 1; k < 3; ++k) {
                const std::uint32_t a = 3 * wi, b = (3 * wi) + k;
                for (std::uint32_t j = 0; j < kK; ++j) {
                    const std::uint32_t pa = got[(std::size_t{a} * kK) + j], pb = got[(std::size_t{b} * kK) + j];
                    if (pa == ttiom::ops::skip_row || pb == ttiom::ops::skip_row) {
                        CHECK(pa == pb);
                    } else if (pa - windows[2 * a] != pb - windows[2 * b]) {
                        CHECK(pa - windows[2 * a] == pb - windows[2 * b]);
                        break;
                    }
                }
            }
        }
        CHECK(std::count(got.begin(), got.begin() + kK, ttiom::ops::skip_row) == 505);
        CHECK(std::count(got.begin() + (std::size_t{12} * kK), got.end(), ttiom::ops::skip_row) == 20 * kK);
    }
    TEST_CASE("tile_row_bytes: the 32 rows partition a page; changing row r's bytes changes only row r") {
        for (const ttnn::DataType dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT8_B}) {
            CAPTURE(static_cast<int>(dtype));
            const std::size_t page = t::tile_page_bytes(dtype);
            std::vector<int> owner(page, -1);
            for (int r = 0; r < 32; ++r) {
                for (const auto& [at, n] : t::tile_row_bytes(dtype, r)) {
                    REQUIRE(at + n <= page);
                    for (std::size_t j = at; j < at + n; ++j) {
                        CHECK(owner[j] == -1);
                        owner[j] = r;
                    }
                }
            }
            CHECK(std::count(owner.begin(), owner.end(), -1) == 0);
            // Known values, distinct per row (row r: (r + 1)·(1 + c/64)), packed by ttnn's host tensor.
            std::vector<float> values(32 * 32);
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = static_cast<float>((i / 32) + 1) * (1.0F + (static_cast<float>(i % 32) / 64.0F));
            }
            const std::vector<std::byte> bytes = tile_page(dtype, values);
            REQUIRE(bytes.size() == page);
            const std::vector<float> base = tile_values(dtype, bytes);
            REQUIRE(base.size() == values.size());
            for (int r = 0; r < 32; ++r) {
                CAPTURE(r);
                std::vector<std::byte> flipped = bytes;
                for (const auto& [at, n] : t::tile_row_bytes(dtype, r)) {
                    for (std::size_t j = at; j < at + n; ++j) {
                        flipped[j] ^= std::byte{1};
                    }
                }
                const std::vector<float> got = tile_values(dtype, flipped);
                int changed_rows = 0;
                bool own_changed = false;
                for (int row = 0; row < 32; ++row) {
                    const auto first = static_cast<std::size_t>(row) * 32;
                    const bool same = std::memcmp(&base[first], &got[first], 32 * sizeof(float)) == 0;
                    changed_rows += same ? 0 : 1;
                    own_changed = own_changed || (row == r && !same);
                }
                CHECK(own_changed);
                CHECK(changed_rows == 1);
            }
        }
        CHECK_THROWS_AS((void)t::tile_row_bytes(ttnn::DataType::BFLOAT16, 32), std::invalid_argument);
        CHECK_THROWS_AS((void)t::tile_row_bytes(ttnn::DataType::FLOAT32, 0), std::invalid_argument);
    }

    TEST_CASE("qsa_topk_ref: topk_large_indices passes synthetic ties, masked/sentinels, Exit 3,521, and threshold") {
        const auto run_device_topk = [](const t::TopkCase& tc) -> std::vector<std::uint32_t> {
            std::vector<bfloat16> bf(tc.scores.size());
            for (std::size_t j = 0; j < tc.scores.size(); ++j) {
                bf[j] = bfloat16(t::round_to_bf16(tc.scores[j]));
            }
            const ttnn::Tensor x = ttnn::Tensor::from_vector(
                bf,
                spec(ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, tc.rows, tc.T})),
                &device());
            const ttnn::Tensor ranges = ttnn::Tensor::from_vector(
                tc.windows,
                spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({tc.rows, 2})),
                &device());
            return ttnn::experimental::topk_large_indices(
                       x,
                       tc.k,
                       std::nullopt,
                       std::nullopt,
                       0,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       ranges)
                .to_vector<std::uint32_t>();
        };

        for (const t::TopkCase& tc :
             {t::make_topk_tie_case(), t::make_topk_masked_and_sentinel_case(), t::make_topk_exit_3521_case()}) {
            CAPTURE(tc.name);
            const std::vector<std::uint32_t> picks = run_device_topk(tc);
            const t::TopkCheckResult any_r = t::verify_topk_exact_set(tc, picks, true, t::TopkOrder::Any);
            INFO(any_r.error);
            CHECK(any_r.ok);
            const t::TopkCheckResult desc_r = t::verify_topk_exact_set(tc, picks, true, t::TopkOrder::DescendingScore);
            INFO(desc_r.error);
            CHECK(desc_r.ok);
        }

        // Dispatch-threshold smoke check at T = 513 (512 vs 513 complete groups = 2,051 vs 2,052 tokens).
        const t::TopkCheckResult thr = t::check_dispatch_threshold(
            513U,
            32U,
            1024U,
            "topk_large_indices:le512",
            "topk_large_indices:gt512",
            [&](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
                return {
                    .picks = run_device_topk(tc),
                    .kernel_tag = tc.windows[1] <= 512U ? "topk_large_indices:le512" : "topk_large_indices:gt512"};
            },
            t::kTopkK,
            true,
            t::TopkOrder::DescendingScore);
        INFO(thr.error);
        CHECK(thr.ok);
    }

    TEST_CASE("qsa_topk_ref: ops::qsa_topk passes synthetic ties, masked/sentinels, Exit 3,521, and threshold") {
        struct QsaTopkRun {
            std::vector<std::uint32_t> picks;
            std::uint32_t shortcut_rows = 0;
            std::uint32_t radix_rows = 0;
        };
        const auto run_fused_topk = [](const t::TopkCase& tc,
                                       bool allow_shortcut,
                                       std::optional<std::uint32_t> live_rows = std::nullopt,
                                       bool fp32_scores = false) -> QsaTopkRun {
            const ttnn::Tensor x = [&] {
                if (fp32_scores) {
                    return ttnn::Tensor::from_vector(
                        tc.scores,
                        spec(ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, tc.rows, tc.T})),
                        &device());
                }
                std::vector<bfloat16> bf(tc.scores.size());
                for (std::size_t j = 0; j < tc.scores.size(); ++j) {
                    bf[j] = bfloat16(t::round_to_bf16(tc.scores[j]));
                }
                return ttnn::Tensor::from_vector(
                    bf,
                    spec(ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, tc.rows, tc.T})),
                    &device());
            }();
            const ttnn::Tensor ranges = ttnn::Tensor::from_vector(
                tc.windows,
                spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({tc.rows, 2})),
                &device());
            const ttnn::Tensor picks_out = ttnn::zeros(
                ttnn::Shape({1, 1, tc.rows, tc.k}),
                ttnn::DataType::UINT32,
                ttnn::Layout::ROW_MAJOR,
                std::ref(device()),
                MemoryConfig{});
            const ttnn::Tensor stats_out = ttnn::zeros(
                ttnn::Shape({2}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, std::ref(device()), MemoryConfig{});
            std::optional<ttnn::Tensor> live_t;
            if (live_rows.has_value()) {
                live_t = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>{*live_rows},
                    spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1})),
                    &device());
            }
            ttiom::ops::qsa_topk(
                x,
                ranges,
                picks_out,
                ttiom::ops::QsaTopkConfig{
                    .order = ttiom::ops::QsaTopkOrder::AscendingId, .allow_all_visible_shortcut = allow_shortcut},
                live_t,
                stats_out);
            const std::vector<std::uint32_t> stats = stats_out.to_vector<std::uint32_t>();
            REQUIRE(stats.size() == 2U);
            return {.picks = picks_out.to_vector<std::uint32_t>(), .shortcut_rows = stats[0], .radix_rows = stats[1]};
        };

        // 1. Tie groups straddling rank 512 (with shortcut enabled for short rows).
        {
            const t::TopkCase tc = t::make_topk_tie_case();
            const QsaTopkRun out = run_fused_topk(tc, true);
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, true, t::TopkOrder::AscendingId);
            INFO(r.error);
            CHECK(r.ok);
            CHECK(out.shortcut_rows + out.radix_rows == tc.rows);
            CHECK(out.radix_rows > 0U);
        }

        // 2. Masked (-inf) and sentinel rows (shortcut disabled so in-window -inf elements are masked out).
        {
            const t::TopkCase tc = t::make_topk_masked_and_sentinel_case();
            const QsaTopkRun out = run_fused_topk(tc, false);
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, true, t::TopkOrder::AscendingId);
            INFO(r.error);
            CHECK(r.ok);
            CHECK(out.shortcut_rows == 0U);
            CHECK(out.radix_rows == tc.rows);
        }

        // 3. Mandatory Exit 3,521-group (14,084-token) case with blocks 0..31 and 3,520 highest.
        {
            const t::TopkCase tc = t::make_topk_exit_3521_case();
            const QsaTopkRun out = run_fused_topk(tc, true);
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, true, t::TopkOrder::AscendingId);
            INFO(r.error);
            CHECK(r.ok);
            CHECK(out.shortcut_rows + out.radix_rows == tc.rows);
            CHECK(out.radix_rows > 0U);
        }

        // 4. Dispatch-threshold check at 512 vs 513 groups using real device stats_out counters (row 0 active).
        const t::TopkCheckResult thr = t::check_dispatch_threshold(
            513U,
            32U,
            1024U,
            "qsa_topk:shortcut",
            "qsa_topk:radix",
            [&](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
                const QsaTopkRun out = run_fused_topk(tc, true, 1U);
                std::string tag = "qsa_topk:mixed";
                if (out.shortcut_rows == 1U && out.radix_rows == 0U) {
                    tag = "qsa_topk:shortcut";
                } else if (out.shortcut_rows == 0U && out.radix_rows == 1U) {
                    tag = "qsa_topk:radix";
                }
                return {.picks = out.picks, .kernel_tag = std::move(tag)};
            },
            t::kTopkK,
            true,
            t::TopkOrder::AscendingId);
        INFO(thr.error);
        CHECK(thr.ok);

        // 5. FP32 scores: ties, masked/sentinels, Exit 3,521, live rows 1..4 and dispatch threshold.
        {
            const t::TopkCase tc = t::make_topk_tie_case();
            const QsaTopkRun out = run_fused_topk(tc, true, std::nullopt, true);
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, false, t::TopkOrder::AscendingId);
            INFO(r.error);
            CHECK(r.ok);
            CHECK(out.shortcut_rows + out.radix_rows == tc.rows);
            CHECK(out.radix_rows > 0U);
        }
        {
            const t::TopkCase tc = t::make_topk_masked_and_sentinel_case();
            const QsaTopkRun out = run_fused_topk(tc, false, std::nullopt, true);
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, false, t::TopkOrder::AscendingId);
            INFO(r.error);
            CHECK(r.ok);
            CHECK(out.shortcut_rows == 0U);
            CHECK(out.radix_rows == tc.rows);
        }
        {
            const t::TopkCase tc = t::make_topk_exit_3521_case();
            const QsaTopkRun out = run_fused_topk(tc, true, std::nullopt, true);
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, false, t::TopkOrder::AscendingId);
            INFO(r.error);
            CHECK(r.ok);
            CHECK(out.shortcut_rows + out.radix_rows == tc.rows);
            CHECK(out.radix_rows > 0U);
        }
        {
            const t::TopkCase base = t::make_topk_tie_case();
            for (std::uint32_t m = 1U; m <= 4U; ++m) {
                CAPTURE(m);
                t::TopkCase tc = base;
                for (std::uint32_t row = m; row < tc.rows; ++row) {
                    tc.windows[2U * row] = 0U;
                    tc.windows[(2U * row) + 1U] = 0U;
                }
                const QsaTopkRun out = run_fused_topk(tc, false, m, true);
                const t::TopkCheckResult r = t::verify_topk_exact_set(tc, out.picks, false, t::TopkOrder::AscendingId);
                INFO(r.error);
                CHECK(r.ok);
                CHECK(out.shortcut_rows == 0U);
                CHECK(out.radix_rows == m);
            }
        }
        const t::TopkCheckResult thr_fp32 = t::check_dispatch_threshold(
            513U,
            32U,
            1024U,
            "qsa_topk:shortcut",
            "qsa_topk:radix",
            [&](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
                const QsaTopkRun out = run_fused_topk(tc, true, 1U, true);
                std::string tag = "qsa_topk:mixed";
                if (out.shortcut_rows == 1U && out.radix_rows == 0U) {
                    tag = "qsa_topk:shortcut";
                } else if (out.shortcut_rows == 0U && out.radix_rows == 1U) {
                    tag = "qsa_topk:radix";
                }
                return {.picks = out.picks, .kernel_tag = std::move(tag)};
            },
            t::kTopkK,
            false,
            t::TopkOrder::AscendingId);
        INFO(thr_fp32.error);
        CHECK(thr_fp32.ok);
    }
}

TEST_SUITE("indexer_long") {
    // 007-QWEN4-35B/QWEN-RUNS/LONG-CONTEXT: Qwen's indexer_score_dsa + topk_large_indices at 1M context
    // (N 1, S 1,048,576, T = S/4 + 32 = 262,176 pooled keys), decode rows at positions 1,048,544..1,048,575
    // and one prefill block at B = qsa_score_rows(2048, T), against a host fp32 reference; checks peak device
    // transient <= cache.reserve_mib (600 MiB).
    TEST_CASE("indexer_score_dsa and topk_large_indices at T=262,176 (1M context)") {
        constexpr std::int64_t kS = 1'048'576;
        constexpr std::uint32_t kKeyPad = 32;
        constexpr std::uint32_t kT = static_cast<std::uint32_t>(kS / 4) + kKeyPad;  // 262,176
        constexpr std::uint32_t kIxHeads = 4, kIxDim = 128, kTop = 512;
        constexpr std::uint32_t kDecodeR = 32;
        const std::uint32_t kPrefillB = q::qsa_score_rows(2048, kT);
        REQUIRE(kPrefillB == 64);

        // Synthetic pooled keys [1, 1, T, 128] bf16: small random background + 520 planted columns across
        // < 2^16, around 2^17, and near 262,143 (including 262,136..262,143 for window-boundary masking).
        std::vector<bfloat16> k_bf(std::size_t{kT} * kIxDim);
        std::mt19937 rng(0x51A1'0001U);
        std::uniform_real_distribution<float> bg(-0.02F, 0.02F);
        for (bfloat16& v : k_bf) {
            v = bfloat16(bg(rng));
        }

        std::vector<std::uint32_t> planted;
        planted.reserve(520);
        // 170 columns < 2^16
        for (std::uint32_t j = 0; j < 170; ++j) {
            planted.push_back(17U + (j * 380U));  // 17 .. 64,237
        }
        // 170 columns around 2^17 (131,072)
        for (std::uint32_t j = 0; j < 170; ++j) {
            planted.push_back(131'000U + j);  // 131,000 .. 131,169
        }
        // 172 columns in [261,964 .. 262,135] (visible to all 32 decode rows)
        for (std::uint32_t j = 0; j < 172; ++j) {
            planted.push_back(261'964U + j);
        }
        // 8 high-priority columns in [262,136 .. 262,143] (progressively enter decode rows' windows)
        for (std::uint32_t j = 0; j < 8; ++j) {
            planted.push_back(262'136U + j);
        }
        REQUIRE(planted.size() == 520);

        // Set planted key amplitudes in dims 0..31 so scores are well separated and unique under bf16 rounding:
        // lowest 8 of the first 512 have amplitudes spaced by 0.25 (scores ~2.0..5.5), next 504 have 0.70..3.22,
        // and the 8 tail columns [262,136..262,143] have 5.0..6.4 (dominate whenever inside the row's window).
        for (std::size_t j = 0; j < planted.size(); ++j) {
            float amp = 0.0F;
            if (j < 8) {
                amp = 0.20F + (0.06F * static_cast<float>(j));
            } else if (j < 512) {
                amp = 0.80F + (0.005F * static_cast<float>(j - 8));
            } else {
                amp = 5.0F + (0.2F * static_cast<float>(j - 512));
            }
            const std::size_t base = std::size_t{planted[j]} * kIxDim;
            for (std::uint32_t d = 0; d < 32; ++d) {
                k_bf[base + d] = bfloat16(amp);
            }
        }

        const ttnn::Tensor keys = ttnn::Tensor::from_vector(
            k_bf, spec(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::Shape({1, 1, kT, kIxDim})), &device());

        const auto make_q = [&](std::uint32_t R) {
            std::vector<bfloat16> q_bf(std::size_t{kIxHeads} * R * kIxDim);
            for (std::uint32_t h = 0; h < kIxHeads; ++h) {
                for (std::uint32_t r = 0; r < R; ++r) {
                    const float scale = 0.9F + (0.005F * static_cast<float>(r % 32)) + (0.02F * static_cast<float>(h));
                    const std::size_t base = ((std::size_t{h} * R) + r) * kIxDim;
                    for (std::uint32_t d = 0; d < 32; ++d) {
                        q_bf[base + d] = bfloat16(scale);
                    }
                    for (std::uint32_t d = 32; d < kIxDim; ++d) {
                        q_bf[base + d] = bfloat16(0.01F * static_cast<float>(static_cast<int>((d + h + r) % 5U) - 2));
                    }
                }
            }
            return q_bf;
        };

        const bfloat16 w_bf(1.0F / std::sqrt(static_cast<float>(kIxDim)));
        const float w_f = static_cast<float>(w_bf);

        const ttnn::WormholeComputeKernelConfig score_cfg{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .math_approx_mode = false,
            .fp32_dest_acc_en = false,
            .packer_l1_acc = false,
            .dst_full_sync_en = false};

        // ---- 1. Decode shape: R = 32 at positions 1,048,544 .. 1,048,575
        std::vector<std::int32_t> tokens(kDecodeR, 7), sessions(kDecodeR, 0);
        std::vector<std::int64_t> positions(kDecodeR);
        std::vector<ttiom::dense::Mode> modes(kDecodeR, ttiom::dense::Mode::Decode);
        for (std::uint32_t r = 0; r < kDecodeR; ++r) {
            positions[r] = kS - kDecodeR + r;
        }
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = tokens,
            .start_pos = positions[0],
            .logits = ttiom::dense::Logits::None,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
        const q::QsaTables tbl = q::qsa_tables(step, static_cast<int>(kDecodeR), 1, kS);
        REQUIRE(tbl.kv_start == 0);
        REQUIRE(tbl.kv_len == static_cast<std::uint32_t>(kS / 4));

        const std::vector<bfloat16> q_dec_bf = make_q(kDecodeR);
        const ttnn::Tensor q_dec = ttnn::Tensor::from_vector(
            q_dec_bf,
            spec(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::Shape({1, kIxHeads, kDecodeR, kIxDim})),
            &device());
        const ttnn::Tensor w_dec = ttnn::Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{kDecodeR} * kIxHeads, w_bf),
            spec(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::Shape({1, 1, kDecodeR, kIxHeads})),
            &device());
        const ttnn::Tensor kv_len_t = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>{tbl.kv_len},
            spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1})),
            &device());
        const ttnn::Tensor kv_start_t = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>{tbl.kv_start},
            spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1})),
            &device());
        const ttnn::Tensor row_kv_len_dec = ttnn::Tensor::from_vector(
            tbl.row_kv_len, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kDecodeR})), &device());
        const ttnn::Tensor win_dec = ttnn::Tensor::from_vector(
            tbl.windows, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kDecodeR, 2})), &device());

        const ttnn::Tensor scores_dec = ttnn::experimental::indexer_score_dsa(
            q_dec,
            keys,
            w_dec,
            kT - kKeyPad,
            1,
            {},
            score_cfg,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            false,
            kv_len_t,
            row_kv_len_dec,
            kv_start_t);
        const std::vector<std::uint32_t> picks_dec = ttnn::experimental::topk_large_indices(
                                                         scores_dec,
                                                         kTop,
                                                         std::nullopt,
                                                         std::nullopt,
                                                         0,
                                                         std::nullopt,
                                                         std::nullopt,
                                                         std::nullopt,
                                                         std::nullopt,
                                                         win_dec)
                                                         .to_vector<std::uint32_t>();
        const std::vector<bfloat16> scores_dec_host = scores_dec.to_vector<bfloat16>();
        REQUIRE(picks_dec.size() == std::size_t{kDecodeR} * kTop);
        REQUIRE(scores_dec_host.size() == std::size_t{kDecodeR} * kT);

        // Host fp32 reference over all T columns for the 32 decode rows, parallelized over threads.
        std::vector<float> k_f(k_bf.size());
        for (std::size_t i = 0; i < k_bf.size(); ++i) {
            k_f[i] = static_cast<float>(k_bf[i]);
        }
        std::vector<float> q_f(q_dec_bf.size());
        for (std::size_t i = 0; i < q_dec_bf.size(); ++i) {
            q_f[i] = static_cast<float>(q_dec_bf[i]);
        }

        std::vector<std::vector<std::uint32_t>> ref_top(kDecodeR);
        std::vector<std::vector<float>> ref_planted(kDecodeR, std::vector<float>(planted.size(), 0.0F));
        const unsigned nthreads = std::min<unsigned>(8U, std::max<unsigned>(1U, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(nthreads);
        for (unsigned tid = 0; tid < nthreads; ++tid) {
            workers.emplace_back([&, tid] {
                for (std::uint32_t r = tid; r < kDecodeR; r += nthreads) {
                    const std::uint32_t w_len = tbl.windows[(2 * r) + 1];
                    std::vector<std::pair<float, std::uint32_t>> row_scores(w_len);
                    const float* qh[kIxHeads];
                    for (std::uint32_t h = 0; h < kIxHeads; ++h) {
                        qh[h] = &q_f[((std::size_t{h} * kDecodeR) + r) * kIxDim];
                    }
                    for (std::uint32_t t = 0; t < w_len; ++t) {
                        const float* kt = &k_f[std::size_t{t} * kIxDim];
                        float s = 0.0F;
                        for (std::uint32_t h = 0; h < kIxHeads; ++h) {
                            float dot = 0.0F;
                            for (std::uint32_t d = 0; d < kIxDim; ++d) {
                                dot += qh[h][d] * kt[d];
                            }
                            if (dot > 0.0F) {
                                s += w_f * dot;
                            }
                        }
                        row_scores[t] = {s, t};
                    }
                    for (std::size_t j = 0; j < planted.size(); ++j) {
                        if (planted[j] < w_len) {
                            ref_planted[r][j] = row_scores[planted[j]].first;
                        }
                    }
                    std::nth_element(
                        row_scores.begin(),
                        row_scores.begin() + kTop,
                        row_scores.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
                    ref_top[r].resize(kTop);
                    for (std::uint32_t i = 0; i < kTop; ++i) {
                        ref_top[r][i] = row_scores[i].second;
                    }
                    std::sort(ref_top[r].begin(), ref_top[r].end());
                }
            });
        }
        for (std::thread& th : workers) {
            th.join();
        }

        for (std::uint32_t r = 0; r < kDecodeR; ++r) {
            CAPTURE(r);
            std::vector<std::uint32_t> got_set(
                picks_dec.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kTop),
                picks_dec.begin() + static_cast<std::ptrdiff_t>(std::size_t{r + 1} * kTop));
            std::sort(got_set.begin(), got_set.end());
            CHECK(got_set == ref_top[r]);

            const std::uint32_t w_len = tbl.windows[(2 * r) + 1];
            for (std::size_t j = 0; j < planted.size(); ++j) {
                const std::uint32_t col = planted[j];
                if (col >= w_len) {
                    continue;
                }
                const float got_s = static_cast<float>(scores_dec_host[(std::size_t{r} * kT) + col]);
                const float want_s = ref_planted[r][j];
                const float tol = std::max(0.05F, 0.025F * std::abs(want_s));
                CHECK(std::abs(got_s - want_s) <= tol);
            }
        }

        // ---- 2. Prefill block shape: B = qsa_score_rows(2048, T) = 64; measure peak device transient
        const std::vector<bfloat16> q_pre_bf = make_q(kPrefillB);
        const ttnn::Tensor q_pre = ttnn::Tensor::from_vector(
            q_pre_bf,
            spec(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::Shape({1, kIxHeads, kPrefillB, kIxDim})),
            &device());
        const ttnn::Tensor w_pre = ttnn::Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{kPrefillB} * kIxHeads, w_bf),
            spec(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::Shape({1, 1, kPrefillB, kIxHeads})),
            &device());
        std::vector<std::uint32_t> pre_row_kv_len(kPrefillB, static_cast<std::uint32_t>(kS / 4));
        std::vector<std::uint32_t> pre_windows(2 * kPrefillB, 0);
        for (std::uint32_t r = 0; r < kPrefillB; ++r) {
            pre_windows[(2 * r) + 1] = static_cast<std::uint32_t>(kS / 4);
        }
        const ttnn::Tensor row_kv_len_pre = ttnn::Tensor::from_vector(
            pre_row_kv_len, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kPrefillB})), &device());
        const ttnn::Tensor win_pre = ttnn::Tensor::from_vector(
            pre_windows, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kPrefillB, 2})), &device());

        const auto run_prefill_block = [&] {
            ttnn::Tensor sc = ttnn::experimental::indexer_score_dsa(
                q_pre,
                keys,
                w_pre,
                kT - kKeyPad,
                1,
                {},
                score_cfg,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                false,
                kv_len_t,
                row_kv_len_pre,
                kv_start_t);
            return ttnn::experimental::topk_large_indices(
                sc,
                kTop,
                std::nullopt,
                std::nullopt,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                win_pre);
        };

        // Warm up once, then capture peak transient DRAM allocation.
        const std::vector<std::uint32_t> picks_pre = run_prefill_block().to_vector<std::uint32_t>();
        const ttiom::test::dense::GraphPeak peak =
            ttiom::test::dense::graph_peak(device(), [&] { (void)run_prefill_block(); });
        std::cout << "qwen4_indexer_long: B=" << kPrefillB << " T=" << kT << " dram_peak_bytes=" << peak.dram_peak_bytes
                  << " (" << (static_cast<double>(peak.dram_peak_bytes) / (1024.0 * 1024.0)) << " MiB)"
                  << " l1_peak_bytes=" << peak.l1_peak_bytes << "\n";
        CHECK(peak.dram_peak_bytes <= static_cast<long long>(ttiom::test::dense::transient_reserve_bytes));

        // Verify prefill block row 31 matches decode row 31 (identical q and full 1M window).
        std::vector<std::uint32_t> got_pre_31(
            picks_pre.begin() + static_cast<std::ptrdiff_t>(std::size_t{31} * kTop),
            picks_pre.begin() + static_cast<std::ptrdiff_t>(std::size_t{32} * kTop));
        std::sort(got_pre_31.begin(), got_pre_31.end());
        CHECK(got_pre_31 == ref_top[31]);
    }
}

TEST_SUITE("drafter") {
    TEST_CASE("QsaState with the Drafter: index 10 has index 9's shapes and dtypes; refused without it") {
        for (const q::KvFormat& f : {kBfp8, kBf16}) {
            CAPTURE(static_cast<int>(f.dtype));
            const q::QsaShape with{.context_length = 200, .format = f, .drafter = true};
            q::QsaState s(args(), device(), with, 2);
            CHECK(s.bytes_per_session() == q::QsaState::bytes_for(with));
            CHECK(q::kDrafterQsa == 10);
            const auto same = [](const ttnn::Tensor& a, const ttnn::Tensor& b) {
                CHECK(a.logical_shape() == b.logical_shape());
                CHECK(a.dtype() == b.dtype());
                CHECK(a.layout() == b.layout());
            };
            same(s.k(q::kDrafterQsa), s.k(9));
            same(s.v(q::kDrafterQsa), s.v(9));
            same(s.pooled(q::kDrafterQsa), s.pooled(9));
            same(s.tail(q::kDrafterQsa), s.tail(9));
            CHECK_THROWS_AS((void)s.k(11), std::invalid_argument);

            q::QsaState plain(args(), device(), {200, f}, 2);
            CHECK_THROWS_AS((void)plain.k(q::kDrafterQsa), std::invalid_argument);
            CHECK_THROWS_AS((void)plain.tail(q::kDrafterQsa), std::invalid_argument);
        }
    }
}
