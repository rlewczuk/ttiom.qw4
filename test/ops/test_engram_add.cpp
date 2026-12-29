// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "model/dense/engram_history.hpp"
#include "ops/engram_add/plan.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/engram_add.hpp"
#include "ttiom/ops/row_write.hpp"

using namespace ttiom::ops;

namespace {

constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kWidth = 2048;
constexpr std::uint32_t kWide = kStreams * kWidth;  // 8192
constexpr std::uint32_t kTaps = 4;
constexpr double kClamp = 1e-6;

DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    return info;
}

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

// Deterministic fast synthetic inputs for large R (avoids slow std::normal_distribution over 33M floats).
std::vector<float> make_fast_floats(std::size_t n, std::uint32_t seed) {
    std::vector<float> v(n);
    std::uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x = (x * 1664525U) + 1013904223U;
        const int s = static_cast<int>((x >> 16U) & 0x7FFU) - 1024;
        v[i] = static_cast<float>(s) * (1.0f / 2048.0f);
    }
    return v;
}

struct HostEngramTables {
    std::array<std::vector<std::uint32_t>, 3> tap;
    std::array<std::vector<std::uint32_t>, 3> hist;
    std::vector<std::uint32_t> write;
};

HostEngramTables from_engram_tables(const ttiom::models::qwen4::EngramTables& et) {
    return HostEngramTables{.tap = et.tap, .hist = et.hist, .write = et.write};
}

// FP64 host reference matching src/model/dense/engram_add.cpp:124-177.
// Updates `streams` ([R, 8192]) and `history` ([H_total, 8192]) in place.
void engram_add_fp64_ref(
    std::uint32_t R,
    std::uint32_t H_total,
    const std::vector<float>& key,
    const std::vector<float>& value,
    std::vector<double>& streams,
    const std::vector<float>& norm_key_w,
    const std::vector<float>& norm_query_w,
    const std::vector<float>& norm_conv_w,
    const std::vector<float>& conv_w,  // [4, 8192]
    std::vector<double>& history,
    const HostEngramTables& tables,
    const EngramAddConfig& cfg = {},
    std::uint32_t active_rows = 0) {
    const std::uint32_t rows = (active_rows == 0) ? R : active_rows;
    const double eps = static_cast<double>(cfg.eps);
    const double inv_w = 1.0 / static_cast<double>(kWidth);
    const double inv_sqrt_w = 1.0 / std::sqrt(static_cast<double>(kWidth));

    // Step 1-6: norms, gate, gated, n (for all active rows).
    std::vector<double> gated(std::size_t{R} * kWide, 0.0);
    std::vector<double> n(std::size_t{R} * kWide, 0.0);

    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t s = 0; s < kStreams; ++s) {
            const std::size_t s_off = std::size_t{s} * kWidth;
            const std::size_t row_off = std::size_t{r} * kWide + s_off;

            double sum_kk = 0.0;
            double sum_qq = 0.0;
            for (std::uint32_t c = 0; c < kWidth; ++c) {
                const double kv = static_cast<double>(key[row_off + c]);
                const double qv = streams[row_off + c];
                sum_kk += kv * kv;
                sum_qq += qv * qv;
            }
            const double r_k = 1.0 / std::sqrt(sum_kk * inv_w + eps);
            const double r_q = 1.0 / std::sqrt(sum_qq * inv_w + eps);

            double dot = 0.0;
            for (std::uint32_t c = 0; c < kWidth; ++c) {
                const double wk = static_cast<double>(norm_key_w[s_off + c]) + (cfg.zero_centred ? 1.0 : 0.0);
                const double wq = static_cast<double>(norm_query_w[s_off + c]) + (cfg.zero_centred ? 1.0 : 0.0);
                const double kn = static_cast<double>(key[row_off + c]) * r_k * wk;
                const double qn = streams[row_off + c] * r_q * wq;
                dot += kn * qn;
            }
            const double d = dot * inv_sqrt_w;
            double gate = 0.5;
            if (d != 0.0) {
                const double mag = std::sqrt(std::max(std::abs(d), kClamp));
                const double x = (d > 0.0) ? mag : -mag;
                gate = 1.0 / (1.0 + std::exp(-x));
            }

            double sum_gg = 0.0;
            for (std::uint32_t c = 0; c < kWidth; ++c) {
                const double gv = static_cast<double>(value[std::size_t{r} * kWidth + c]) * gate;
                gated[row_off + c] = gv;
                sum_gg += gv * gv;
            }
            const double r_c = 1.0 / std::sqrt(sum_gg * inv_w + eps);
            for (std::uint32_t c = 0; c < kWidth; ++c) {
                const double wc = static_cast<double>(norm_conv_w[s_off + c]) + (cfg.zero_centred ? 1.0 : 0.0);
                n[row_off + c] = gated[row_off + c] * r_c * wc;
            }
        }
    }

    // Step 7: invert tap[0..2] and hist[0..2] (reading history BEFORE step 8 writes it).
    std::array<std::vector<double>, 3> tap_buf;
    for (int j = 0; j < 3; ++j) {
        tap_buf[static_cast<std::size_t>(j)].assign(std::size_t{R} * kWide, 0.0);
        for (std::uint32_t src_r = 0; src_r < R; ++src_r) {
            const std::uint32_t dst_r = tables.tap[static_cast<std::size_t>(j)][src_r];
            if (dst_r != skip_row && dst_r < R) {
                std::copy_n(
                    n.begin() + static_cast<std::ptrdiff_t>(std::size_t{src_r} * kWide),
                    kWide,
                    tap_buf[static_cast<std::size_t>(j)].begin() +
                        static_cast<std::ptrdiff_t>(std::size_t{dst_r} * kWide));
            }
        }
        for (std::uint32_t h = 0; h < H_total; ++h) {
            const std::uint32_t dst_r = tables.hist[static_cast<std::size_t>(j)][h];
            if (dst_r != skip_row && dst_r < R) {
                std::copy_n(
                    history.begin() + static_cast<std::ptrdiff_t>(std::size_t{h} * kWide),
                    kWide,
                    tap_buf[static_cast<std::size_t>(j)].begin() +
                        static_cast<std::ptrdiff_t>(std::size_t{dst_r} * kWide));
            }
        }
    }

    // Step 8: write n[r] to history[write[r]] when write[r] != skip_row.
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t dst_h = tables.write[r];
        if (dst_h != skip_row && dst_h < H_total) {
            std::copy_n(
                n.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kWide),
                kWide,
                history.begin() + static_cast<std::ptrdiff_t>(std::size_t{dst_h} * kWide));
        }
    }

    // Step 9: C = w_3*n + sum_{j=1..3} w_{3-j}*tap_j; out = gated + silu(C); streams += out.
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::size_t row_off = std::size_t{r} * kWide;
        for (std::uint32_t col = 0; col < kWide; ++col) {
            double c_val = static_cast<double>(conv_w[3 * kWide + col]) * n[row_off + col];
            for (int j = 1; j <= 3; ++j) {
                const std::size_t w_idx = static_cast<std::size_t>(3 - j) * kWide + col;
                c_val += static_cast<double>(conv_w[w_idx]) * tap_buf[static_cast<std::size_t>(j - 1)][row_off + col];
            }
            const double silu_c = c_val / (1.0 + std::exp(-c_val));
            const double out = gated[row_off + col] + silu_c;
            streams[row_off + col] += out;
        }
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_engram_add: valid configs and topology") {
        const auto dev = p150a_device();
        const auto p32 = detail::plan_engram_add(dev, 32, 9);
        CHECK(p32.R == 32);
        CHECK(p32.num_tile_rows == 1);
        CHECK(p32.H_total == 9);
        CHECK(p32.num_workers == 64);
        CHECK(p32.worker_cores.size() == 64);
        CHECK(p32.cb_bytes <= dev.l1_available_bytes);
        CHECK(p32.cb_n_slots == 1);
        CHECK(p32.stream_cb_slots == 1);
        CHECK(p32.zero_slab_off == 0);
        CHECK((p32.hist_tmp_off % 64) == 0);
        CHECK((p32.tap_src_off % 64) == 0);
        CHECK((p32.write_tbl_off % 64) == 0);
        CHECK((p32.raw_tbl_off % 64) == 0);
        CHECK((p32.hist_write_data_off % 64) == 0);
        CHECK((p32.hist_write_slot_off % 64) == 0);

        for (std::uint32_t s = 0; s < kStreams; ++s) {
            CHECK(p32.reducer_cores[s] == tt::tt_metal::CoreCoord{0, 2 * s});
            CHECK(p32.stream_mcast_boxes[s] == tt::tt_metal::CoreRange({0, 2 * s}, {7, 2 * s + 1}));
        }

        const auto p64 = detail::plan_engram_add(dev, 64, 36);
        CHECK(p64.num_tile_rows == 2);
        CHECK(p64.cb_n_slots == 2);
        CHECK(p64.stream_cb_slots == 2);
        CHECK(p64.dedicated_reducers);
        CHECK(p64.hist_tmp_off == 1024);
        CHECK(p64.cb_bytes <= dev.l1_available_bytes);

        const auto p2048 = detail::plan_engram_add(dev, 2048, 384);
        CHECK(p2048.num_tile_rows == 64);
        CHECK(p2048.cb_bytes <= dev.l1_available_bytes);

        const auto p4096 = detail::plan_engram_add(dev, 4096, 384);
        CHECK(p4096.num_tile_rows == 128);
        CHECK(p4096.cb_bytes <= dev.l1_available_bytes);

        const auto p4096_large_h = detail::plan_engram_add(dev, 4096, 1024);
        CHECK(p4096_large_h.num_tile_rows == 128);
        CHECK(p4096_large_h.cb_bytes <= dev.l1_available_bytes);
    }

    TEST_CASE("plan_engram_add: rejects invalid grid, eps, R, H_total, and L1 overflow") {
        auto small_grid = p150a_device();
        small_grid.grid_x = 7;
        CHECK_THROWS_AS(detail::plan_engram_add(small_grid, 32, 9), std::invalid_argument);

        const auto dev = p150a_device();
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 32, 9, {.eps = 0.0f}), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 32, 9, {.eps = -1e-6f}), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 0, 9), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 33, 9), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 32, 8), std::invalid_argument);

        auto tiny_l1 = p150a_device();
        tiny_l1.l1_available_bytes = 64ULL << 10;
        CHECK_THROWS_AS(detail::plan_engram_add(tiny_l1, 32, 9), std::invalid_argument);

        // Large R / H_total that would wrap 32-bit scratch offset arithmetic must not bypass L1 check.
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 1U << 23, 1U << 23), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 32, 1U << 30), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_engram_add(dev, 1U << 30, 9), std::invalid_argument);
    }

    TEST_CASE("fp64 reference: d=0 gives gate=0.5 and |d|<1e-6 clamps to sqrt(1e-6)") {
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t H = 9;
        // Zero key -> d == 0 -> gate == 0.5 -> gated = 0.5 * value.
        std::vector<float> key(R * kWide, 0.0f);
        std::vector<float> value(R * kWidth, 2.0f);
        std::vector<double> streams(R * kWide, 1.0);
        std::vector<float> norm_w(kWide, 0.0f);          // zero_centred -> 1.0
        std::vector<float> conv_w(kTaps * kWide, 0.0f);  // zero conv -> out = gated
        std::vector<double> history(H * kWide, 0.0);

        HostEngramTables tables;
        for (int j = 0; j < 3; ++j) {
            tables.tap[static_cast<std::size_t>(j)].assign(R, skip_row);
            tables.hist[static_cast<std::size_t>(j)].assign(H, skip_row);
        }
        tables.write.assign(R, skip_row);

        engram_add_fp64_ref(R, H, key, value, streams, norm_w, norm_w, norm_w, conv_w, history, tables);
        // gated = 2.0 * 0.5 = 1.0; silu(0) = 0.0; streams = 1.0 + 1.0 = 2.0.
        CHECK(streams[0] == doctest::Approx(2.0).epsilon(1e-12));
        CHECK(streams[kWidth] == doctest::Approx(2.0).epsilon(1e-12));
        // skip_row: history untouched (all zero).
        CHECK(std::all_of(history.begin(), history.end(), [](double v) { return v == 0.0; }));

        // Tiny positive d (|d| < 1e-6): key[0, 0, 0] = 1e-9, rest 0; streams = 1.0.
        // rms(key) ~ sqrt(eps), k_norm[0] ~ 1e-9 / 1e-3 = 1e-6, q_norm = 1.0, d ~ 1e-6 / sqrt(2048) < 1e-6.
        // Clamped to sqrt(1e-6) = 1e-3 -> gate = sigmoid(+1e-3).
        std::fill(streams.begin(), streams.end(), 1.0);
        key[0] = 1e-9f;
        engram_add_fp64_ref(R, H, key, value, streams, norm_w, norm_w, norm_w, conv_w, history, tables);
        const double expected_gate = 1.0 / (1.0 + std::exp(-1e-3));
        CHECK(streams[0] == doctest::Approx(1.0 + 2.0 * expected_gate).epsilon(1e-12));
        // Negative tiny d -> gate = sigmoid(-1e-3).
        std::fill(streams.begin(), streams.end(), 1.0);
        key[0] = -1e-9f;
        engram_add_fp64_ref(R, H, key, value, streams, norm_w, norm_w, norm_w, conv_w, history, tables);
        const double expected_neg_gate = 1.0 / (1.0 + std::exp(1e-3));
        CHECK(streams[0] == doctest::Approx(1.0 + 2.0 * expected_neg_gate).epsilon(1e-12));
    }

    TEST_CASE("fp64 reference: multi-step ring wrap-around matches unrolled 15-step prefill") {
        constexpr std::uint32_t kSteps = 15;
        constexpr std::uint32_t R = 32;
        constexpr int kSets = 2;
        constexpr int kSlots = 9;
        constexpr std::uint32_t H = kSets * kSlots;

        const auto key_all = make_random_floats(kSteps * kWide, 101);
        const auto val_all = make_random_floats(kSteps * kWidth, 102);
        const auto streams_init = make_random_floats(kSteps * kWide, 103);
        const auto wk = make_random_floats(kWide, 104, 0.1f);
        const auto wq = make_random_floats(kWide, 105, 0.1f);
        const auto wc = make_random_floats(kWide, 106, 0.1f);
        const auto cw = make_random_floats(kTaps * kWide, 107, 0.2f);

        // 1. Single-step prefill of all 15 tokens at once (within-step taps for t >= 3).
        std::vector<float> key_pre(R * kWide, 0.0f);
        std::vector<float> val_pre(R * kWidth, 0.0f);
        std::vector<double> streams_pre(R * kWide, 0.0);
        std::copy(key_all.begin(), key_all.end(), key_pre.begin());
        std::copy(val_all.begin(), val_all.end(), val_pre.begin());
        for (std::size_t i = 0; i < streams_init.size(); ++i) {
            streams_pre[i] = static_cast<double>(streams_init[i]);
        }
        std::vector<double> hist_pre(H * kWide, 0.0);
        // Put sentinel in session 1 (unnamed) to verify it stays untouched.
        for (std::size_t i = std::size_t{kSlots} * kWide; i < hist_pre.size(); ++i) {
            hist_pre[i] = 42.5;
        }
        const std::vector<int> pre_tokens(kSteps, 1);
        ttiom::dense::Step pre_step;
        pre_step.tokens = pre_tokens;
        pre_step.start_pos = 0;
        const auto pre_tables = from_engram_tables(ttiom::models::qwen4::engram_tables(pre_step, R, kSets, kSlots));
        engram_add_fp64_ref(R, H, key_pre, val_pre, streams_pre, wk, wq, wc, cw, hist_pre, pre_tables, {}, kSteps);

        // 2. Step-by-step decode for 15 steps (wrapping 9-slot ring buffer).
        std::vector<double> hist_dec(H * kWide, 0.0);
        for (std::size_t i = std::size_t{kSlots} * kWide; i < hist_dec.size(); ++i) {
            hist_dec[i] = 42.5;
        }
        for (std::uint32_t t = 0; t < kSteps; ++t) {
            std::vector<float> key_d(R * kWide, 0.0f);
            std::vector<float> val_d(R * kWidth, 0.0f);
            std::vector<double> streams_d(R * kWide, 0.0);
            std::copy_n(key_all.begin() + static_cast<std::ptrdiff_t>(std::size_t{t} * kWide), kWide, key_d.begin());
            std::copy_n(val_all.begin() + static_cast<std::ptrdiff_t>(std::size_t{t} * kWidth), kWide, val_d.begin());
            for (std::uint32_t c = 0; c < kWide; ++c) {
                streams_d[c] = static_cast<double>(streams_init[std::size_t{t} * kWide + c]);
            }
            const std::array<int, 1> dec_tokens{1};
            ttiom::dense::Step dec_step;
            dec_step.tokens = dec_tokens;
            dec_step.start_pos = static_cast<std::int64_t>(t);
            const auto dec_tables = from_engram_tables(ttiom::models::qwen4::engram_tables(dec_step, R, kSets, kSlots));
            engram_add_fp64_ref(R, H, key_d, val_d, streams_d, wk, wq, wc, cw, hist_dec, dec_tables, {}, 1);

            for (std::uint32_t c = 0; c < kWide; ++c) {
                CHECK(streams_d[c] == doctest::Approx(streams_pre[std::size_t{t} * kWide + c]).epsilon(1e-12));
            }
        }
        // Final history must match identically, and session 1 sentinel must be untouched.
        for (std::size_t i = 0; i < hist_pre.size(); ++i) {
            CHECK(hist_dec[i] == doctest::Approx(hist_pre[i]).epsilon(1e-12));
        }
        for (std::size_t i = std::size_t{kSlots} * kWide; i < hist_dec.size(); ++i) {
            CHECK(hist_dec[i] == 42.5);
        }
    }
}

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

float round_bf16(float x) { return static_cast<float>(bfloat16(x)); }

std::vector<float> quantize_bf16(const std::vector<float>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = round_bf16(v[i]);
    }
    return out;
}

Tensor upload_tile(
    ttnn::MeshDevice& dev,
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt = DataType::FLOAT32) {
    const TensorSpec spec(
        ttnn::Shape({1, 1, rows, cols}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    return t;
}

Tensor upload_rm_f32(ttnn::MeshDevice& dev, const std::vector<float>& vals, std::uint32_t rows, std::uint32_t cols) {
    const TensorSpec spec(
        ttnn::Shape({1, 1, rows, cols}),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(vals, spec, &dev);
}

Tensor upload_rm_bf16(ttnn::MeshDevice& dev, const std::vector<float>& vals, std::uint32_t rows, std::uint32_t cols) {
    std::vector<bfloat16> bv(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bv[i] = bfloat16(vals[i]);
    }
    const TensorSpec spec(
        ttnn::Shape({1, 1, rows, cols}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(bv, spec, &dev);
}

Tensor upload_u32(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& vals) {
    const TensorSpec spec(
        ttnn::Shape({static_cast<std::uint32_t>(vals.size())}),
        TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(vals, spec, &dev);
}

EngramAddTables upload_tables(ttnn::MeshDevice& dev, const HostEngramTables& ht) {
    return EngramAddTables{
        .tap = {upload_u32(dev, ht.tap[0]), upload_u32(dev, ht.tap[1]), upload_u32(dev, ht.tap[2])},
        .hist = {upload_u32(dev, ht.hist[0]), upload_u32(dev, ht.hist[1]), upload_u32(dev, ht.hist[2])},
        .write = upload_u32(dev, ht.write),
    };
}

std::vector<float> read_tile_f32(const Tensor& t) {
    return ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
}

std::vector<float> read_rm_f32(const Tensor& t) { return t.to_vector<float>(); }

double rel_l2_f64(const std::vector<float>& actual, const std::vector<double>& ref, std::size_t count) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double diff = static_cast<double>(actual[i]) - ref[i];
        err2 += diff * diff;
        ref2 += ref[i] * ref[i];
    }
    if (ref2 == 0.0) {
        return std::sqrt(err2);
    }
    return std::sqrt(err2 / ref2);
}

double rel_l2_f32(const std::vector<float>& a, const std::vector<float>& b, std::size_t count) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        err2 += diff * diff;
        ref2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (ref2 == 0.0) {
        return std::sqrt(err2);
    }
    return std::sqrt(err2 / ref2);
}

void check_bitwise_equal(
    const std::vector<float>& actual, const std::vector<float>& expected, std::size_t count, std::string_view what) {
    if (std::memcmp(actual.data(), expected.data(), count * sizeof(float)) == 0) {
        CHECK(true);
        return;
    }
    std::size_t first_idx = count;
    std::uint32_t a_bits = 0;
    std::uint32_t e_bits = 0;
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto ab = std::bit_cast<std::uint32_t>(actual[i]);
        const auto eb = std::bit_cast<std::uint32_t>(expected[i]);
        if (ab != eb) {
            if (first_idx == count) {
                first_idx = i;
                a_bits = ab;
                e_bits = eb;
            }
            ++mismatches;
        }
    }
    CAPTURE(what);
    CAPTURE(first_idx);
    CAPTURE(mismatches);
    CAPTURE(a_bits);
    CAPTURE(e_bits);
    CHECK(a_bits == e_bits);
}

// Unfused composite device chain matching src/model/dense/engram_add.cpp:124-177.
void run_unfused_engram_add(
    ttnn::MeshDevice& dev,
    std::uint32_t R,
    const Tensor& key,
    const Tensor& value,
    Tensor& streams,
    const Tensor& norm_key_w,
    const Tensor& norm_query_w,
    const Tensor& norm_conv_w,
    const std::vector<float>& conv_w_host,
    Tensor& history,
    const EngramAddTables& tables,
    const EngramAddConfig& cfg) {
    auto zeros_tile = [&](std::uint32_t w) {
        return ttnn::zeros(ttnn::Shape({1, 1, R, w}), DataType::FLOAT32, Layout::TILE, std::ref(dev), MemoryConfig{});
    };
    Tensor X = zeros_tile(kWide);
    Tensor A = zeros_tile(kWide);
    Tensor C = zeros_tile(kWide);
    Tensor tap =
        ttnn::zeros(ttnn::Shape({1, 1, R, kWide}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev), MemoryConfig{});
    Tensor gate = ttnn::zeros(
        ttnn::Shape({R / 32, kStreams, 32, 1}), DataType::FLOAT32, Layout::TILE, std::ref(dev), MemoryConfig{});

    std::array<Tensor, kTaps> cw;
    for (std::size_t k = 0; k < kTaps; ++k) {
        std::vector<float> row(
            conv_w_host.begin() + static_cast<std::ptrdiff_t>(k * kWide),
            conv_w_host.begin() + static_cast<std::ptrdiff_t>((k + 1) * kWide));
        cw[k] = upload_tile(dev, row, 1, kWide, DataType::FLOAT32);
    }

    block_norm(key, norm_key_w, cfg.eps, A, kWidth, cfg.zero_centred);
    block_norm(streams, norm_query_w, cfg.eps, X, kWidth, cfg.zero_centred);

    ttnn::multiply(A, X, std::nullopt, std::nullopt, A);
    const ttnn::Shape four({R / 32, kStreams, 32, kWidth});
    {
        const Tensor d =
            ttnn::transpose(ttnn::sum(ttnn::transpose(ttiom::dense::page_view(A, four), -2, -1), -2, true), -2, -1);
        ttnn::multiply(d, 1.0f / std::sqrt(static_cast<float>(kWidth)), std::nullopt, std::nullopt, gate);
        ttnn::abs(gate, std::nullopt, d);
        ttnn::relu_min(d, 1e-6f, std::nullopt, d);
        ttnn::sqrt(d, false, std::nullopt, d);
        ttnn::sign(gate, std::nullopt, gate);
        ttnn::multiply(gate, d, std::nullopt, std::nullopt, gate);
        ttnn::sigmoid(
            gate,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            gate);
    }
    ttnn::multiply(
        ttiom::dense::page_view(value, ttnn::Shape({R / 32, 1, 32, kWidth})),
        gate,
        std::nullopt,
        std::nullopt,
        ttiom::dense::page_view(X, four));
    block_norm(X, norm_conv_w, cfg.eps, A, kWidth, cfg.zero_centred);

    const Tensor n = ttnn::untilize(A);
    ttnn::multiply(A, cw[kTaps - 1], std::nullopt, std::nullopt, C);
    for (int j = 1; j < static_cast<int>(kTaps); ++j) {
        write_rows(n, tables.tap[static_cast<std::size_t>(j - 1)], tap, 0);
        write_rows(history, tables.hist[static_cast<std::size_t>(j - 1)], tap, 0);
        const Tensor t = ttnn::tilize_with_zero_padding(tap);
        ttnn::multiply(t, cw[static_cast<std::size_t>(kTaps - 1 - j)], std::nullopt, std::nullopt, t);
        ttnn::add(C, t, std::nullopt, std::nullopt, C);
    }
    write_rows(n, tables.write, history, 0);
    ttnn::silu(C, std::nullopt, C);
    ttnn::add(X, C, std::nullopt, std::nullopt, C);
    ttnn::add(streams, C, std::nullopt, std::nullopt, streams);
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("multirow: R=32 batched multi-session and R=64 prefill with within-step taps") {
        auto& dev = ttiom::test::dense::device();

        for (const std::uint32_t R : {32U, 64U}) {
            const int sets = (R == 32U) ? 4 : 2;
            const int slots = 9;
            const std::uint32_t H = static_cast<std::uint32_t>(sets * slots);

            const auto key_h = make_random_floats(R * kWide, 200 + R);
            const auto val_h = make_random_floats(R * kWidth, 300 + R);
            const auto str_h = make_random_floats(R * kWide, 400 + R);
            const auto wk_h = quantize_bf16(make_random_floats(kWide, 500 + R, 0.1f));
            const auto wq_h = quantize_bf16(make_random_floats(kWide, 600 + R, 0.1f));
            const auto wc_h = quantize_bf16(make_random_floats(kWide, 700 + R, 0.1f));
            const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 800 + R, 0.2f));
            const auto hist_h = make_random_floats(H * kWide, 900 + R, 0.3f);

            // Build multi-session step tables:
            // R=32: 4 sessions, 8 tokens each at positions starting at 5, 11, 0, 20.
            // R=64: 1 session of 50 tokens starting at pos 4 (crosses tile-row 0 -> 1 with within-step taps).
            std::vector<int> tokens;
            std::vector<int> sessions;
            std::vector<std::int64_t> positions;
            if (R == 32U) {
                const std::array<std::int64_t, 4> starts{5, 11, 0, 20};
                for (int s = 0; s < 4; ++s) {
                    for (int t = 0; t < 8; ++t) {
                        tokens.push_back(1);
                        sessions.push_back(s);
                        positions.push_back(starts[static_cast<std::size_t>(s)] + t);
                    }
                }
            } else {
                for (int t = 0; t < 50; ++t) {
                    tokens.push_back(1);
                    sessions.push_back(0);
                    positions.push_back(4 + t);
                }
            }
            ttiom::dense::Step step;
            step.tokens = tokens;
            step.sessions = sessions;
            step.positions = positions;
            const auto ht =
                from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R), sets, slots));
            const std::uint32_t active = static_cast<std::uint32_t>(tokens.size());

            // FP64 host reference
            std::vector<double> str_ref(str_h.begin(), str_h.end());
            std::vector<double> hist_ref(hist_h.begin(), hist_h.end());
            engram_add_fp64_ref(R, H, key_h, val_h, str_ref, wk_h, wq_h, wc_h, cw_h, hist_ref, ht, {}, active);

            // Fused device op (test both TILE and ROW_MAJOR conv_w across R=32/64)
            const Tensor key_d = upload_tile(dev, key_h, R, kWide);
            const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
            Tensor str_fused = upload_tile(dev, str_h, R, kWide);
            const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
            const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
            const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
            const Tensor cw_d = (R == 32U) ? upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16)
                                           : upload_rm_bf16(dev, cw_h, kTaps, kWide);
            Tensor hist_fused = upload_rm_f32(dev, hist_h, H, kWide);
            const EngramAddTables tables_d = upload_tables(dev, ht);

            engram_add(key_d, val_d, str_fused, wk_d, wq_d, wc_d, cw_d, hist_fused, tables_d);

            // Unfused composite chain on device
            Tensor str_unfused = upload_tile(dev, str_h, R, kWide);
            Tensor hist_unfused = upload_rm_f32(dev, hist_h, H, kWide);
            run_unfused_engram_add(
                dev, R, key_d, val_d, str_unfused, wk_d, wq_d, wc_d, cw_h, hist_unfused, tables_d, {});

            const auto str_fused_h = read_tile_f32(str_fused);
            const auto hist_fused_h = read_rm_f32(hist_fused);
            const auto str_unfused_h = read_tile_f32(str_unfused);
            const auto hist_unfused_h = read_rm_f32(hist_unfused);

            const std::size_t active_elems = std::size_t{active} * kWide;
            CHECK(rel_l2_f64(str_fused_h, str_ref, active_elems) <= 1e-5);
            CHECK(rel_l2_f64(hist_fused_h, hist_ref, hist_ref.size()) <= 1e-5);
            CHECK(rel_l2_f32(str_fused_h, str_unfused_h, active_elems) <= 1e-5);
            CHECK(rel_l2_f32(hist_fused_h, hist_unfused_h, hist_unfused_h.size()) <= 1e-5);
        }
    }

    TEST_CASE("decode: M_live in {1, 2, 3, 4} via live_rows_table") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr int kSets = 2;
        constexpr int kSlots = 12;
        constexpr std::uint32_t H = kSets * kSlots;

        const auto wk_h = quantize_bf16(make_random_floats(kWide, 1101, 0.1f));
        const auto wq_h = quantize_bf16(make_random_floats(kWide, 1102, 0.1f));
        const auto wc_h = quantize_bf16(make_random_floats(kWide, 1103, 0.1f));
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 1104, 0.2f));

        const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16);

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 6U, 8U, 16U}) {
            const auto key_h = make_random_floats(R * kWide, 1200 + m_live);
            const auto val_h = make_random_floats(R * kWidth, 1300 + m_live);
            const auto str_h = make_random_floats(R * kWide, 1400 + m_live);
            const auto hist_h = make_random_floats(H * kWide, 1500 + m_live, 0.3f);

            const std::vector<int> tokens(m_live, 1);
            ttiom::dense::Step step;
            step.tokens = tokens;
            step.start_pos = 15;
            const auto ht =
                from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R), kSets, kSlots));

            std::vector<double> str_ref(str_h.begin(), str_h.end());
            std::vector<double> hist_ref(hist_h.begin(), hist_h.end());
            engram_add_fp64_ref(R, H, key_h, val_h, str_ref, wk_h, wq_h, wc_h, cw_h, hist_ref, ht, {}, m_live);

            const Tensor key_d = upload_tile(dev, key_h, R, kWide);
            const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
            Tensor str_fused = upload_tile(dev, str_h, R, kWide);
            Tensor hist_fused = upload_rm_f32(dev, hist_h, H, kWide);
            const EngramAddTables tables_d = upload_tables(dev, ht);
            const Tensor live_d = upload_u32(dev, {m_live});

            engram_add(key_d, val_d, str_fused, wk_d, wq_d, wc_d, cw_d, hist_fused, tables_d, {}, live_d);

            Tensor str_unfused = upload_tile(dev, str_h, R, kWide);
            Tensor hist_unfused = upload_rm_f32(dev, hist_h, H, kWide);
            run_unfused_engram_add(
                dev, R, key_d, val_d, str_unfused, wk_d, wq_d, wc_d, cw_h, hist_unfused, tables_d, {});

            const auto str_fused_h = read_tile_f32(str_fused);
            const auto hist_fused_h = read_rm_f32(hist_fused);
            const auto str_unfused_h = read_tile_f32(str_unfused);
            const auto hist_unfused_h = read_rm_f32(hist_unfused);

            const std::size_t active_elems = std::size_t{m_live} * kWide;
            CHECK(rel_l2_f64(str_fused_h, str_ref, active_elems) <= 1e-5);
            CHECK(rel_l2_f64(hist_fused_h, hist_ref, hist_ref.size()) <= 1e-5);
            CHECK(rel_l2_f32(str_fused_h, str_unfused_h, active_elems) <= 1e-5);
            CHECK(rel_l2_f32(hist_fused_h, hist_unfused_h, hist_unfused_h.size()) <= 1e-5);
        }
    }

    TEST_CASE("parity: live_fast vs full-tile bitwise equality") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R32 = 32;
        constexpr std::uint32_t R64 = 64;
        constexpr int kSets = 2;
        constexpr int kSlots = 12;
        constexpr std::uint32_t H = kSets * kSlots;

        struct ParityVariant {
            bool zero_centred;
            bool norm_fp32;
            bool conv_fp32;
            bool conv_rm;
            std::uint32_t seed_base;
            bool all_m;
        };

        const std::array<ParityVariant, 4> variants{{
            {.zero_centred = true,
             .norm_fp32 = false,
             .conv_fp32 = false,
             .conv_rm = false,
             .seed_base = 6000,
             .all_m = true},
            {.zero_centred = false,
             .norm_fp32 = true,
             .conv_fp32 = true,
             .conv_rm = true,
             .seed_base = 7000,
             .all_m = true},
            {.zero_centred = true,
             .norm_fp32 = false,
             .conv_fp32 = false,
             .conv_rm = true,
             .seed_base = 8000,
             .all_m = false},
            {.zero_centred = false,
             .norm_fp32 = false,
             .conv_fp32 = true,
             .conv_rm = false,
             .seed_base = 9000,
             .all_m = false},
        }};

        for (const auto& v : variants) {
            const EngramAddConfig cfg{.eps = 1e-6f, .zero_centred = v.zero_centred};
            auto wk_h = make_random_floats(kWide, v.seed_base + 1, 0.1f);
            auto wq_h = make_random_floats(kWide, v.seed_base + 2, 0.1f);
            auto wc_h = make_random_floats(kWide, v.seed_base + 3, 0.1f);
            auto cw_h = make_random_floats(kTaps * kWide, v.seed_base + 4, 0.2f);
            if (!v.norm_fp32) {
                wk_h = quantize_bf16(wk_h);
                wq_h = quantize_bf16(wq_h);
                wc_h = quantize_bf16(wc_h);
            }
            if (!v.conv_fp32) {
                cw_h = quantize_bf16(cw_h);
            }

            const DataType norm_dt = v.norm_fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
            const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, norm_dt);
            const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, norm_dt);
            const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, norm_dt);
            Tensor cw_d = [&]() {
                if (v.conv_rm) {
                    return v.conv_fp32 ? upload_rm_f32(dev, cw_h, kTaps, kWide)
                                       : upload_rm_bf16(dev, cw_h, kTaps, kWide);
                }
                return upload_tile(dev, cw_h, kTaps, kWide, v.conv_fp32 ? DataType::FLOAT32 : DataType::BFLOAT16);
            }();

            const std::vector<std::uint32_t> m_values =
                v.all_m ? std::vector<std::uint32_t>{1U, 2U, 3U, 4U} : std::vector<std::uint32_t>{2U};
            for (const std::uint32_t m_live : m_values) {
                const auto key_64 = make_random_floats(R64 * kWide, v.seed_base + 100 + m_live);
                const auto val_64 = make_random_floats(R64 * kWidth, v.seed_base + 200 + m_live);
                const auto str_64 = make_random_floats(R64 * kWide, v.seed_base + 300 + m_live);
                const auto hist_h = make_random_floats(H * kWide, v.seed_base + 400 + m_live, 0.3f);

                const std::vector<float> key_32(
                    key_64.begin(), key_64.begin() + static_cast<std::ptrdiff_t>(R32 * kWide));
                const std::vector<float> val_32(
                    val_64.begin(), val_64.begin() + static_cast<std::ptrdiff_t>(R32 * kWidth));
                const std::vector<float> str_32(
                    str_64.begin(), str_64.begin() + static_cast<std::ptrdiff_t>(R32 * kWide));

                const std::vector<int> tokens(m_live, 1);
                ttiom::dense::Step step;
                step.tokens = tokens;
                step.start_pos = 15;
                const auto ht_32 =
                    from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R32), kSets, kSlots));
                const auto ht_64 =
                    from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R64), kSets, kSlots));

                const Tensor key_32_d = upload_tile(dev, key_32, R32, kWide);
                const Tensor val_32_d = upload_tile(dev, val_32, R32, kWidth);
                const EngramAddTables tables_32_d = upload_tables(dev, ht_32);

                // 1. Baseline: live_fast (R == 32, live_rows_table = {m_live})
                Tensor str_fast = upload_tile(dev, str_32, R32, kWide);
                Tensor hist_fast = upload_rm_f32(dev, hist_h, H, kWide);
                const Tensor live_m_d = upload_u32(dev, {m_live});
                engram_add(key_32_d, val_32_d, str_fast, wk_d, wq_d, wc_d, cw_d, hist_fast, tables_32_d, cfg, live_m_d);
                const auto str_fast_h = read_tile_f32(str_fast);
                const auto hist_fast_h = read_rm_f32(hist_fast);

                const std::size_t active_elems = std::size_t{m_live} * kWide;

                // 2. full-tile: R == 32, live_rows_table = std::nullopt
                {
                    Tensor str_full = upload_tile(dev, str_32, R32, kWide);
                    Tensor hist_full = upload_rm_f32(dev, hist_h, H, kWide);
                    engram_add(
                        key_32_d,
                        val_32_d,
                        str_full,
                        wk_d,
                        wq_d,
                        wc_d,
                        cw_d,
                        hist_full,
                        tables_32_d,
                        cfg,
                        std::nullopt);
                    check_bitwise_equal(read_tile_f32(str_full), str_fast_h, active_elems, "streams R=32 nullopt");
                    check_bitwise_equal(
                        read_rm_f32(hist_full), hist_fast_h, hist_fast_h.size(), "history R=32 nullopt");
                }

                // 3. full-tile: R == 32, live_rows_table = {32}
                {
                    Tensor str_full = upload_tile(dev, str_32, R32, kWide);
                    Tensor hist_full = upload_rm_f32(dev, hist_h, H, kWide);
                    const Tensor live_32_d = upload_u32(dev, {R32});
                    engram_add(
                        key_32_d, val_32_d, str_full, wk_d, wq_d, wc_d, cw_d, hist_full, tables_32_d, cfg, live_32_d);
                    check_bitwise_equal(read_tile_f32(str_full), str_fast_h, active_elems, "streams R=32 live={32}");
                    check_bitwise_equal(
                        read_rm_f32(hist_full), hist_fast_h, hist_fast_h.size(), "history R=32 live={32}");
                }

                // 4. full-tile: R == 64 prefill
                {
                    const Tensor key_64_d = upload_tile(dev, key_64, R64, kWide);
                    const Tensor val_64_d = upload_tile(dev, val_64, R64, kWidth);
                    Tensor str_full = upload_tile(dev, str_64, R64, kWide);
                    Tensor hist_full = upload_rm_f32(dev, hist_h, H, kWide);
                    const EngramAddTables tables_64_d = upload_tables(dev, ht_64);
                    engram_add(
                        key_64_d,
                        val_64_d,
                        str_full,
                        wk_d,
                        wq_d,
                        wc_d,
                        cw_d,
                        hist_full,
                        tables_64_d,
                        cfg,
                        std::nullopt);
                    check_bitwise_equal(read_tile_f32(str_full), str_fast_h, active_elems, "streams R=64 prefill");
                    check_bitwise_equal(
                        read_rm_f32(hist_full), hist_fast_h, hist_fast_h.size(), "history R=64 prefill");
                }
            }
        }
    }

    TEST_CASE("edge_cases: d=0, |d|<1e-6 clamp, large +-d, and skip_row") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t H = 9;

        std::vector<float> key_h(R * kWide, 0.0f);
        std::vector<float> val_h(R * kWidth, 1.5f);
        std::vector<float> str_h(R * kWide, 1.0f);
        const std::vector<float> wk_h(kWide, 0.0f);  // zero_centred -> 1.0
        const std::vector<float> wq_h(kWide, 0.0f);
        const std::vector<float> wc_h(kWide, 0.0f);
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 2001, 0.1f));
        const auto hist_h = make_random_floats(H * kWide, 2002, 0.25f);

        // Row 0: stream 0 has key = 0 -> d == 0 (gate = 0.5);
        //        stream 1 has tiny positive d (~1.13e-8 < 1e-6 clamp);
        //        stream 2 has tiny negative d (~-1.13e-8, |d| < 1e-6 clamp);
        //        stream 3 has large +d (key = +100, streams = +1 -> d ~ sqrt(2048) ~ 45.25, x ~ 6.73).
        // Row 1: stream 0 has large -d (key = -100, streams = +1 -> d ~ -45.25, x ~ -6.73);
        //        stream 1 has extreme +d via large weights (|x| > 20 -> clamp path);
        //        stream 2 has extreme -d via large weights (|x| > 20 -> clamp path);
        //        stream 3 has key = 0 -> d == 0 (gate = 0.5).
        key_h[1 * kWidth + 0] = 1e-11f;   // row 0, stream 1: tiny +d (|d| ~ 1.13e-8 < 1e-6)
        key_h[2 * kWidth + 0] = -1e-11f;  // row 0, stream 2: tiny -d (|d| ~ 1.13e-8 < 1e-6)
        for (std::uint32_t c = 0; c < kWidth; ++c) {
            key_h[3 * kWidth + c] = 100.0f;           // row 0, stream 3: large +d
            key_h[kWide + 0 * kWidth + c] = -100.0f;  // row 1, stream 0: large -d
            key_h[kWide + 1 * kWidth + c] = 100.0f;   // row 1, stream 1: extreme +d
            str_h[kWide + 1 * kWidth + c] = 100.0f;
            key_h[kWide + 2 * kWidth + c] = -100.0f;  // row 1, stream 2: extreme -d
            str_h[kWide + 2 * kWidth + c] = 100.0f;
        }
        // Extreme weights on streams 1..2 of wk_h so |d| >> 400 (|x| > 20 -> clamp path):
        std::vector<float> wk_ext = wk_h;
        for (std::uint32_t c = 0; c < kWidth; ++c) {
            wk_ext[1 * kWidth + c] = 50.0f;
            wk_ext[2 * kWidth + c] = 50.0f;
        }

        // All skip_row tables -> history must remain bitwise untouched.
        HostEngramTables ht;
        for (int j = 0; j < 3; ++j) {
            ht.tap[static_cast<std::size_t>(j)].assign(R, skip_row);
            ht.hist[static_cast<std::size_t>(j)].assign(H, skip_row);
        }
        ht.write.assign(R, skip_row);

        std::vector<double> str_ref(str_h.begin(), str_h.end());
        std::vector<double> hist_ref(hist_h.begin(), hist_h.end());
        engram_add_fp64_ref(R, H, key_h, val_h, str_ref, wk_ext, wq_h, wc_h, cw_h, hist_ref, ht, {}, 2);

        const Tensor key_d = upload_tile(dev, key_h, R, kWide);
        const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
        Tensor str_fused = upload_tile(dev, str_h, R, kWide);
        Tensor str_unfused = upload_tile(dev, str_h, R, kWide);
        const Tensor wk_d = upload_tile(dev, wk_ext, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::FLOAT32);
        Tensor hist_fused = upload_rm_f32(dev, hist_h, H, kWide);
        Tensor hist_unfused = upload_rm_f32(dev, hist_h, H, kWide);
        const EngramAddTables tables_d = upload_tables(dev, ht);
        const Tensor live_d = upload_u32(dev, {2U});

        engram_add(key_d, val_d, str_fused, wk_d, wq_d, wc_d, cw_d, hist_fused, tables_d, {}, live_d);
        run_unfused_engram_add(dev, R, key_d, val_d, str_unfused, wk_d, wq_d, wc_d, cw_h, hist_unfused, tables_d, {});

        const auto str_fused_h = read_tile_f32(str_fused);
        const auto str_unfused_h = read_tile_f32(str_unfused);
        const auto hist_fused_h = read_rm_f32(hist_fused);
        const auto hist_unfused_h = read_rm_f32(hist_unfused);

        // Check per (row, stream) slice so row-1's larger norm cannot mask row-0 gate errors.
        for (std::uint32_t row = 0; row < 2U; ++row) {
            for (std::uint32_t s = 0; s < kStreams; ++s) {
                const std::size_t off = std::size_t{row} * kWide + std::size_t{s} * kWidth;
                double err2_ref = 0.0;
                double ref2 = 0.0;
                double err2_unf = 0.0;
                double unf2 = 0.0;
                for (std::size_t c = 0; c < kWidth; ++c) {
                    const double a = static_cast<double>(str_fused_h[off + c]);
                    const double r = str_ref[off + c];
                    const double u = static_cast<double>(str_unfused_h[off + c]);
                    err2_ref += (a - r) * (a - r);
                    ref2 += r * r;
                    err2_unf += (a - u) * (a - u);
                    unf2 += u * u;
                }
                const double rel_ref = ref2 == 0.0 ? std::sqrt(err2_ref) : std::sqrt(err2_ref / ref2);
                const double rel_unf = unf2 == 0.0 ? std::sqrt(err2_unf) : std::sqrt(err2_unf / unf2);
                CAPTURE(row);
                CAPTURE(s);
                CHECK(rel_ref <= 1e-5);
                CHECK(rel_unf <= 1e-5);
            }
        }
        // skip_row: history must be bitwise unchanged.
        CHECK(hist_fused_h == hist_h);
        CHECK(hist_unfused_h == hist_h);
    }

    TEST_CASE("l1_tables: L1-interleaved tables with H_total=9 (non-64B-multiple)") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr int kSets = 1;
        constexpr int kSlots = 9;
        constexpr std::uint32_t H = kSets * kSlots;

        const auto key_h = make_random_floats(R * kWide, 5001);
        const auto val_h = make_random_floats(R * kWidth, 5002);
        const auto str_h = make_random_floats(R * kWide, 5003);
        const auto wk_h = quantize_bf16(make_random_floats(kWide, 5004, 0.1f));
        const auto wq_h = quantize_bf16(make_random_floats(kWide, 5005, 0.1f));
        const auto wc_h = quantize_bf16(make_random_floats(kWide, 5006, 0.1f));
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 5007, 0.2f));
        const auto hist_h = make_random_floats(H * kWide, 5008, 0.3f);

        const std::array<int, 2> tokens{1, 2};
        ttiom::dense::Step step;
        step.tokens = tokens;
        step.start_pos = 10;
        const auto ht =
            from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R), kSets, kSlots));

        std::vector<double> str_ref(str_h.begin(), str_h.end());
        std::vector<double> hist_ref(hist_h.begin(), hist_h.end());
        engram_add_fp64_ref(R, H, key_h, val_h, str_ref, wk_h, wq_h, wc_h, cw_h, hist_ref, ht, {}, 2);

        const MemoryConfig l1_interleaved(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, BufferType::L1);
        auto upload_u32_l1 = [&](const std::vector<std::uint32_t>& vals) {
            const TensorSpec spec(
                ttnn::Shape({static_cast<std::uint32_t>(vals.size())}),
                TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), l1_interleaved));
            return Tensor::from_vector(vals, spec, &dev);
        };

        const EngramAddTables tables_l1{
            .tap = {upload_u32_l1(ht.tap[0]), upload_u32_l1(ht.tap[1]), upload_u32_l1(ht.tap[2])},
            .hist = {upload_u32_l1(ht.hist[0]), upload_u32_l1(ht.hist[1]), upload_u32_l1(ht.hist[2])},
            .write = upload_u32_l1(ht.write),
        };
        const Tensor live_l1 = upload_u32_l1({2U});

        const Tensor key_d = upload_tile(dev, key_h, R, kWide);
        const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
        Tensor str_fused = upload_tile(dev, str_h, R, kWide);
        Tensor str_unfused = upload_tile(dev, str_h, R, kWide);
        const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16);
        Tensor hist_fused = upload_rm_f32(dev, hist_h, H, kWide);
        Tensor hist_unfused = upload_rm_f32(dev, hist_h, H, kWide);
        const EngramAddTables tables_dram = upload_tables(dev, ht);

        engram_add(key_d, val_d, str_fused, wk_d, wq_d, wc_d, cw_d, hist_fused, tables_l1, {}, live_l1);
        run_unfused_engram_add(
            dev, R, key_d, val_d, str_unfused, wk_d, wq_d, wc_d, cw_h, hist_unfused, tables_dram, {});

        const auto str_fused_h = read_tile_f32(str_fused);
        const auto hist_fused_h = read_rm_f32(hist_fused);
        const auto str_unfused_h = read_tile_f32(str_unfused);
        const auto hist_unfused_h = read_rm_f32(hist_unfused);

        CHECK(rel_l2_f64(str_fused_h, str_ref, 2U * kWide) <= 1e-5);
        CHECK(rel_l2_f64(hist_fused_h, hist_ref, hist_ref.size()) <= 1e-5);
        CHECK(rel_l2_f32(str_fused_h, str_unfused_h, 2U * kWide) <= 1e-5);
        CHECK(rel_l2_f32(hist_fused_h, hist_unfused_h, hist_unfused_h.size()) <= 1e-5);
    }

    TEST_CASE("ring_wrap_around: 15 decode steps wrapping 9-slot history with untouched session 1") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr int kSets = 2;
        constexpr int kSlots = 9;
        constexpr std::uint32_t H = kSets * kSlots;
        constexpr std::uint32_t kSteps = 15;

        const auto wk_h = quantize_bf16(make_random_floats(kWide, 3001, 0.1f));
        const auto wq_h = quantize_bf16(make_random_floats(kWide, 3002, 0.1f));
        const auto wc_h = quantize_bf16(make_random_floats(kWide, 3003, 0.1f));
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 3004, 0.2f));

        const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16);

        std::vector<float> hist_init(H * kWide, 0.0f);
        // Session 1 sentinel: must never be modified.
        for (std::size_t i = std::size_t{kSlots} * kWide; i < hist_init.size(); ++i) {
            hist_init[i] = -7.25f;
        }
        std::vector<double> hist_ref(hist_init.begin(), hist_init.end());
        Tensor hist_fused = upload_rm_f32(dev, hist_init, H, kWide);
        Tensor hist_unfused = upload_rm_f32(dev, hist_init, H, kWide);
        const Tensor live_d = upload_u32(dev, {1U});

        for (std::uint32_t t = 0; t < kSteps; ++t) {
            const auto key_h = make_random_floats(R * kWide, 3100 + t);
            const auto val_h = make_random_floats(R * kWidth, 3200 + t);
            const auto str_h = make_random_floats(R * kWide, 3300 + t);

            const std::array<int, 1> tokens{1};
            ttiom::dense::Step step;
            step.tokens = tokens;
            step.start_pos = static_cast<std::int64_t>(t);
            const auto ht =
                from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R), kSets, kSlots));

            std::vector<double> str_ref(str_h.begin(), str_h.end());
            engram_add_fp64_ref(R, H, key_h, val_h, str_ref, wk_h, wq_h, wc_h, cw_h, hist_ref, ht, {}, 1);

            const Tensor key_d = upload_tile(dev, key_h, R, kWide);
            const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
            Tensor str_fused = upload_tile(dev, str_h, R, kWide);
            Tensor str_unfused = upload_tile(dev, str_h, R, kWide);
            const EngramAddTables tables_d = upload_tables(dev, ht);

            engram_add(key_d, val_d, str_fused, wk_d, wq_d, wc_d, cw_d, hist_fused, tables_d, {}, live_d);
            run_unfused_engram_add(
                dev, R, key_d, val_d, str_unfused, wk_d, wq_d, wc_d, cw_h, hist_unfused, tables_d, {});

            const auto str_fused_h = read_tile_f32(str_fused);
            const auto str_unfused_h = read_tile_f32(str_unfused);
            CHECK(rel_l2_f64(str_fused_h, str_ref, kWide) <= 1e-5);
            CHECK(rel_l2_f32(str_fused_h, str_unfused_h, kWide) <= 1e-5);
        }

        const auto hist_fused_h = read_rm_f32(hist_fused);
        const auto hist_unfused_h = read_rm_f32(hist_unfused);
        CHECK(rel_l2_f64(hist_fused_h, hist_ref, hist_ref.size()) <= 1e-5);
        CHECK(rel_l2_f32(hist_fused_h, hist_unfused_h, hist_unfused_h.size()) <= 1e-5);
        // Unnamed session 1 slots must remain bitwise untouched.
        for (std::size_t i = std::size_t{kSlots} * kWide; i < hist_fused_h.size(); ++i) {
            CHECK(hist_fused_h[i] == -7.25f);
        }
    }

    TEST_CASE("trace_replay: alternating 4 step-table sets with 1 cached program and zero allocations") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr int kSets = 1;
        constexpr int kSlots = 9;
        constexpr std::uint32_t H = kSets * kSlots;

        const auto key_h = make_random_floats(R * kWide, 4001);
        const auto val_h = make_random_floats(R * kWidth, 4002);
        const auto str_init = make_random_floats(R * kWide, 4003);
        const auto wk_h = quantize_bf16(make_random_floats(kWide, 4004, 0.1f));
        const auto wq_h = quantize_bf16(make_random_floats(kWide, 4005, 0.1f));
        const auto wc_h = quantize_bf16(make_random_floats(kWide, 4006, 0.1f));
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 4007, 0.2f));
        const auto hist_init = make_random_floats(H * kWide, 4008, 0.3f);

        const Tensor key_d = upload_tile(dev, key_h, R, kWide);
        const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
        Tensor str_d = upload_tile(dev, str_init, R, kWide);
        const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16);
        Tensor hist_d = upload_rm_f32(dev, hist_init, H, kWide);
        Tensor live_d = upload_u32(dev, {1U});

        // Build 4 distinct step-table sets (positions 9, 10, 11, 12).
        std::array<HostEngramTables, 4> host_sets;
        for (int idx = 0; idx < 4; ++idx) {
            const std::array<int, 1> tokens{1};
            ttiom::dense::Step step;
            step.tokens = tokens;
            step.start_pos = 9 + idx;
            host_sets[static_cast<std::size_t>(idx)] =
                from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R), kSets, kSlots));
        }

        EngramAddTables tables_d = upload_tables(dev, host_sets[0]);

        // Warmup compile (populates program cache).
        engram_add(key_d, val_d, str_d, wk_d, wq_d, wc_d, cw_d, hist_d, tables_d, {}, live_d);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const std::size_t cache_entries_before = dev.get_program_cache().num_entries();

        // Reset streams & history to known state before trace capture/replay.
        const TensorSpec str_spec(
            ttnn::Shape({1, 1, R, kWide}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
        const TensorSpec hist_spec(
            ttnn::Shape({1, 1, H, kWide}),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const TensorSpec r_u32_spec(
            ttnn::Shape({R}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const TensorSpec h_u32_spec(
            ttnn::Shape({H}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));

        // Also test cache reuse across distinct table buffer objects (before trace capture).
        {
            const EngramAddTables tables_alt = upload_tables(dev, host_sets[1]);
            engram_add(key_d, val_d, str_d, wk_d, wq_d, wc_d, cw_d, hist_d, tables_alt, {}, live_d);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(dev.get_program_cache().num_entries() == cache_entries_before);
        }

        // Capture trace once.
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        engram_add(key_d, val_d, str_d, wk_d, wq_d, wc_d, cw_d, hist_d, tables_d, {}, live_d);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        // Reset device state and track FP64 reference across 4 replayed steps with alternating table sets.
        ttnn::copy_to_device(Tensor::from_vector(str_init, str_spec), str_d);
        ttnn::copy_to_device(Tensor::from_vector(hist_init, hist_spec), hist_d);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        std::vector<double> str_ref(str_init.begin(), str_init.end());
        std::vector<double> hist_ref(hist_init.begin(), hist_init.end());

        auto* allocator = dev.allocator().get();
        const std::size_t dram_before = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1_before = allocator->get_statistics(BufferType::L1).total_allocated_bytes;

        for (int idx = 0; idx < 4; ++idx) {
            const auto& ht = host_sets[static_cast<std::size_t>(idx)];
            for (int j = 0; j < 3; ++j) {
                ttnn::copy_to_device(
                    Tensor::from_vector(ht.tap[static_cast<std::size_t>(j)], r_u32_spec),
                    tables_d.tap[static_cast<std::size_t>(j)]);
                ttnn::copy_to_device(
                    Tensor::from_vector(ht.hist[static_cast<std::size_t>(j)], h_u32_spec),
                    tables_d.hist[static_cast<std::size_t>(j)]);
            }
            ttnn::copy_to_device(Tensor::from_vector(ht.write, r_u32_spec), tables_d.write);

            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);

            CHECK(dev.get_program_cache().num_entries() == cache_entries_before);
            CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_before);
            CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_before);

            engram_add_fp64_ref(R, H, key_h, val_h, str_ref, wk_h, wq_h, wc_h, cw_h, hist_ref, ht, {}, 1);
        }

        ttnn::operations::trace::release_trace(&dev, tid);

        const auto str_out_h = read_tile_f32(str_d);
        const auto hist_out_h = read_rm_f32(hist_d);
        CHECK(rel_l2_f64(str_out_h, str_ref, kWide) <= 1e-5);
        CHECK(rel_l2_f64(hist_out_h, hist_ref, hist_ref.size()) <= 1e-5);
    }

    TEST_CASE("validation: invalid shapes, dtypes, layouts, and aliasing throw naming the tensor") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t H = 9;

        const Tensor key = upload_tile(dev, std::vector<float>(R * kWide, 0.0f), R, kWide);
        const Tensor val = upload_tile(dev, std::vector<float>(R * kWidth, 0.0f), R, kWidth);
        const Tensor str = upload_tile(dev, std::vector<float>(R * kWide, 0.0f), R, kWide);
        const Tensor nw = upload_tile(dev, std::vector<float>(kWide, 0.0f), 1, kWide, DataType::BFLOAT16);
        const Tensor cw = upload_tile(dev, std::vector<float>(kTaps * kWide, 0.0f), kTaps, kWide, DataType::BFLOAT16);
        const Tensor hist = upload_rm_f32(dev, std::vector<float>(H * kWide, 0.0f), H, kWide);

        HostEngramTables ht;
        for (int j = 0; j < 3; ++j) {
            ht.tap[static_cast<std::size_t>(j)].assign(R, skip_row);
            ht.hist[static_cast<std::size_t>(j)].assign(H, skip_row);
        }
        ht.write.assign(R, skip_row);
        const EngramAddTables tables = upload_tables(dev, ht);

        auto check_throws_naming = [](auto&& fn, const char* substr) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument& e) {
                threw = true;
                CHECK(std::string(e.what()).find(substr) != std::string::npos);
            }
            CHECK(threw);
        };

        // Wrong key dtype
        const Tensor key_bf16 = upload_tile(dev, std::vector<float>(R * kWide, 0.0f), R, kWide, DataType::BFLOAT16);
        check_throws_naming([&] { engram_add(key_bf16, val, str, nw, nw, nw, cw, hist, tables); }, "key");

        // Wrong value width
        const Tensor val_bad = upload_tile(dev, std::vector<float>(R * kWide, 0.0f), R, kWide);
        check_throws_naming([&] { engram_add(key, val_bad, str, nw, nw, nw, cw, hist, tables); }, "value");

        // streams aliasing key
        check_throws_naming([&] { engram_add(key, val, key, nw, nw, nw, cw, hist, tables); }, "streams");

        // Wrong norm_key_w layout (ROW_MAJOR instead of TILE)
        const Tensor nw_rm = upload_rm_f32(dev, std::vector<float>(kWide, 0.0f), 1, kWide);
        check_throws_naming([&] { engram_add(key, val, str, nw_rm, nw, nw, cw, hist, tables); }, "norm_key_w");
        check_throws_naming([&] { engram_add(key, val, str, nw, nw_rm, nw, cw, hist, tables); }, "norm_query_w");
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw_rm, cw, hist, tables); }, "norm_conv_w");

        // Wrong conv_w height (3 instead of 4)
        const Tensor cw_bad = upload_rm_f32(dev, std::vector<float>(3 * kWide, 0.0f), 3, kWide);
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw_bad, hist, tables); }, "conv_w");

        // Wrong history layout (TILE instead of ROW_MAJOR) and height (< 9)
        const Tensor hist_tile = upload_tile(dev, std::vector<float>(R * kWide, 0.0f), R, kWide);
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist_tile, tables); }, "history");
        const Tensor hist_short = upload_rm_f32(dev, std::vector<float>(8 * kWide, 0.0f), 8, kWide);
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist_short, tables); }, "history");

        // Wrong table length
        EngramAddTables bad_tap = tables;
        bad_tap.tap[0] = upload_u32(dev, std::vector<std::uint32_t>(16, skip_row));
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist, bad_tap); }, "tables.tap[0]");

        EngramAddTables bad_hist = tables;
        bad_hist.hist[1] = upload_u32(dev, std::vector<std::uint32_t>(4, skip_row));
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist, bad_hist); }, "tables.hist[1]");

        EngramAddTables bad_write = tables;
        bad_write.write = upload_u32(dev, std::vector<std::uint32_t>(16, skip_row));
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist, bad_write); }, "tables.write");

        // Multi-row ROW_MAJOR table (volume matches, last dim does not)
        auto upload_u32_2d = [&](std::uint32_t rows, std::uint32_t cols) {
            const TensorSpec spec(
                ttnn::Shape({rows, cols}),
                TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            return Tensor::from_vector(std::vector<std::uint32_t>(rows * cols, skip_row), spec, &dev);
        };
        EngramAddTables bad_tap_2d = tables;
        bad_tap_2d.tap[0] = upload_u32_2d(2, R / 2);
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist, bad_tap_2d); }, "tables.tap[0]");

        EngramAddTables bad_hist_2d = tables;
        bad_hist_2d.hist[0] = upload_u32_2d(3, 3);
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist, bad_hist_2d); }, "tables.hist[0]");

        EngramAddTables bad_write_2d = tables;
        bad_write_2d.write = upload_u32_2d(2, R / 2);
        check_throws_naming([&] { engram_add(key, val, str, nw, nw, nw, cw, hist, bad_write_2d); }, "tables.write");

        // Wrong live_rows_table volume
        const Tensor lr_bad = upload_u32(dev, {1U, 2U});
        check_throws_naming(
            [&] { engram_add(key, val, str, nw, nw, nw, cw, hist, tables, {}, lr_bad); }, "live_rows_table");
    }

    TEST_CASE("parity: R=2048 and R=4096 prefill bitwise equality vs live_fast and cross-tile-row accuracy") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R32 = 32;
        constexpr std::uint32_t R2048 = 2048;
        constexpr std::uint32_t R4096 = 4096;
        constexpr int kSets = 2;
        constexpr int kSlots = 12;
        constexpr std::uint32_t H = kSets * kSlots;

        const auto wk_h = quantize_bf16(make_random_floats(kWide, 10001, 0.1f));
        const auto wq_h = quantize_bf16(make_random_floats(kWide, 10002, 0.1f));
        const auto wc_h = quantize_bf16(make_random_floats(kWide, 10003, 0.1f));
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 10004, 0.2f));
        const auto hist_h = make_random_floats(H * kWide, 10005, 0.3f);

        const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16);

        const auto key_4096 = make_fast_floats(std::size_t{R4096} * kWide, 11001U);
        const auto val_4096 = make_fast_floats(std::size_t{R4096} * kWidth, 11002U);
        const auto str_4096 = make_fast_floats(std::size_t{R4096} * kWide, 11003U);

        // 1. Baseline: R=32 live_fast (M_live=4) starting at pos 15.
        const std::vector<float> key_32(key_4096.begin(), key_4096.begin() + static_cast<std::ptrdiff_t>(R32 * kWide));
        const std::vector<float> val_32(val_4096.begin(), val_4096.begin() + static_cast<std::ptrdiff_t>(R32 * kWidth));
        const std::vector<float> str_32(str_4096.begin(), str_4096.begin() + static_cast<std::ptrdiff_t>(R32 * kWide));
        const std::vector<int> tokens_4(4, 1);
        ttiom::dense::Step step_4;
        step_4.tokens = tokens_4;
        step_4.start_pos = 15;
        const auto ht_32 =
            from_engram_tables(ttiom::models::qwen4::engram_tables(step_4, static_cast<int>(R32), kSets, kSlots));
        Tensor str_fast = upload_tile(dev, str_32, R32, kWide);
        Tensor hist_fast = upload_rm_f32(dev, hist_h, H, kWide);
        engram_add(
            upload_tile(dev, key_32, R32, kWide),
            upload_tile(dev, val_32, R32, kWidth),
            str_fast,
            wk_d,
            wq_d,
            wc_d,
            cw_d,
            hist_fast,
            upload_tables(dev, ht_32),
            {},
            upload_u32(dev, {4U}));
        const auto str_fast_h = read_tile_f32(str_fast);

        // 2. R=2048 full chunk (all 2048 tokens active, starting at pos 15).
        const std::vector<float> key_2048(
            key_4096.begin(), key_4096.begin() + static_cast<std::ptrdiff_t>(std::size_t{R2048} * kWide));
        const std::vector<float> val_2048(
            val_4096.begin(), val_4096.begin() + static_cast<std::ptrdiff_t>(std::size_t{R2048} * kWidth));
        const std::vector<float> str_2048(
            str_4096.begin(), str_4096.begin() + static_cast<std::ptrdiff_t>(std::size_t{R2048} * kWide));
        const std::vector<int> tokens_2048(R2048, 1);
        ttiom::dense::Step step_2048;
        step_2048.tokens = tokens_2048;
        step_2048.start_pos = 15;
        const auto ht_2048 =
            from_engram_tables(ttiom::models::qwen4::engram_tables(step_2048, static_cast<int>(R2048), kSets, kSlots));
        Tensor str_2048_d = upload_tile(dev, str_2048, R2048, kWide);
        Tensor hist_2048_d = upload_rm_f32(dev, hist_h, H, kWide);
        engram_add(
            upload_tile(dev, key_2048, R2048, kWide),
            upload_tile(dev, val_2048, R2048, kWidth),
            str_2048_d,
            wk_d,
            wq_d,
            wc_d,
            cw_d,
            hist_2048_d,
            upload_tables(dev, ht_2048),
            {},
            std::nullopt);
        const auto str_2048_h = read_tile_f32(str_2048_d);
        const auto hist_2048_h = read_rm_f32(hist_2048_d);

        // Rows 0..3 must be bitwise identical to R=32 live_fast (M_live=4).
        check_bitwise_equal(str_2048_h, str_fast_h, 4U * kWide, "streams R=2048 rows 0..3 vs live_fast");

        // All 2048 rows + final history must match FP64 reference within 1e-5.
        std::vector<double> str_2048_ref(str_2048.begin(), str_2048.end());
        std::vector<double> hist_2048_ref(hist_h.begin(), hist_h.end());
        engram_add_fp64_ref(
            R2048, H, key_2048, val_2048, str_2048_ref, wk_h, wq_h, wc_h, cw_h, hist_2048_ref, ht_2048, {}, R2048);
        CHECK(rel_l2_f64(str_2048_h, str_2048_ref, str_2048_ref.size()) <= 1e-5);
        CHECK(rel_l2_f64(hist_2048_h, hist_2048_ref, hist_2048_ref.size()) <= 1e-5);

        // 3. R=4096 full chunk (all 4096 tokens active, starting at pos 15).
        const std::vector<int> tokens_4096(R4096, 1);
        ttiom::dense::Step step_4096;
        step_4096.tokens = tokens_4096;
        step_4096.start_pos = 15;
        const auto ht_4096 =
            from_engram_tables(ttiom::models::qwen4::engram_tables(step_4096, static_cast<int>(R4096), kSets, kSlots));
        Tensor str_4096_d = upload_tile(dev, str_4096, R4096, kWide);
        Tensor hist_4096_d = upload_rm_f32(dev, hist_h, H, kWide);
        engram_add(
            upload_tile(dev, key_4096, R4096, kWide),
            upload_tile(dev, val_4096, R4096, kWidth),
            str_4096_d,
            wk_d,
            wq_d,
            wc_d,
            cw_d,
            hist_4096_d,
            upload_tables(dev, ht_4096),
            {},
            std::nullopt);
        const auto str_4096_h = read_tile_f32(str_4096_d);

        // First 2048 rows of R=4096 must be bitwise identical to R=2048 (and rows 0..3 to live_fast).
        check_bitwise_equal(str_4096_h, str_2048_h, std::size_t{R2048} * kWide, "streams R=4096 vs R=2048");
        check_bitwise_equal(str_4096_h, str_fast_h, 4U * kWide, "streams R=4096 rows 0..3 vs live_fast");
    }
}

TEST_SUITE("bench") {
    TEST_CASE("bench: R=2048 prefill and R=32 decode M_live=1,4 steady-state latency") {
        auto& dev = ttiom::test::dense::device();
        constexpr int kSets = 4;
        constexpr int kSlots = 12;
        constexpr std::uint32_t H = kSets * kSlots;

        const auto wk_h = quantize_bf16(make_random_floats(kWide, 12001, 0.1f));
        const auto wq_h = quantize_bf16(make_random_floats(kWide, 12002, 0.1f));
        const auto wc_h = quantize_bf16(make_random_floats(kWide, 12003, 0.1f));
        const auto cw_h = quantize_bf16(make_random_floats(kTaps * kWide, 12004, 0.2f));
        const auto hist_h = make_random_floats(H * kWide, 12005, 0.3f);

        const Tensor wk_d = upload_tile(dev, wk_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wq_d = upload_tile(dev, wq_h, 1, kWide, DataType::BFLOAT16);
        const Tensor wc_d = upload_tile(dev, wc_h, 1, kWide, DataType::BFLOAT16);
        const Tensor cw_d = upload_tile(dev, cw_h, kTaps, kWide, DataType::BFLOAT16);
        Tensor hist_d = upload_rm_f32(dev, hist_h, H, kWide);

        auto bench_case =
            [&](const char* label, std::uint32_t R, std::optional<std::uint32_t> m_live, int warmup, int iters) {
                const std::vector<float> key_h(std::size_t{R} * kWide, 0.125f);
                const std::vector<float> val_h(std::size_t{R} * kWidth, 0.25f);
                const std::vector<float> str_h(std::size_t{R} * kWide, 0.5f);

                const std::uint32_t n_tok = m_live.value_or(R);
                const std::vector<int> tokens(n_tok, 1);
                ttiom::dense::Step step;
                step.tokens = tokens;
                step.start_pos = 15;
                const auto ht =
                    from_engram_tables(ttiom::models::qwen4::engram_tables(step, static_cast<int>(R), kSets, kSlots));

                const Tensor key_d = upload_tile(dev, key_h, R, kWide);
                const Tensor val_d = upload_tile(dev, val_h, R, kWidth);
                Tensor str_d = upload_tile(dev, str_h, R, kWide);
                const EngramAddTables tables_d = upload_tables(dev, ht);
                const std::optional<Tensor> live_d =
                    m_live.has_value() ? std::optional<Tensor>(upload_u32(dev, {*m_live})) : std::nullopt;

                for (int i = 0; i < warmup; ++i) {
                    engram_add(key_d, val_d, str_d, wk_d, wq_d, wc_d, cw_d, hist_d, tables_d, {}, live_d);
                }
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    engram_add(key_d, val_d, str_d, wk_d, wq_d, wc_d, cw_d, hist_d, tables_d, {}, live_d);
                }
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                std::printf("engram_add bench %-20s: %.3f ms/call (%d iters)\n", label, ms, iters);
                std::fflush(stdout);
                CHECK(ms > 0.0);
            };

        bench_case("R=2048 prefill", 2048U, std::nullopt, 3, 20);
        bench_case("R=32 live_fast M=1", 32U, 1U, 10, 100);
        bench_case("R=32 live_fast M=4", 32U, 4U, 10, 100);
    }
}
