// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "ops/gr_write_norm/plan.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_write_norm.hpp"
#include "ttiom/ops/hc_post.hpp"

using namespace ttiom::ops;
using ttnn::DataType;

namespace {

DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    info.optimal_dram_workers = {
        {0, 0},
        {0, 2},
        {0, 4},
        {0, 6},
        {10, 1},
        {10, 3},
        {10, 5},
        {10, 7},
    };
    return info;
}

using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::Tensor;

constexpr std::uint32_t kRows = 32;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kStreamW = 2048;
constexpr std::uint32_t kTotalW = kStreams * kStreamW;

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.5F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

float round_bf16_to_fp32(float x) {
    const bfloat16 b(x);
    return static_cast<float>(b);
}

Tensor upload_tile(
    ttnn::MeshDevice& dev,
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt = DataType::FLOAT32,
    const MemoryConfig& mc = MemoryConfig{}) {
    const TensorSpec spec(
        ttnn::Shape({1, 1, rows, cols}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (mc != MemoryConfig{}) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

Tensor alloc_tile(
    ttnn::MeshDevice& dev,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt = DataType::FLOAT32,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(ttnn::Shape({1, 1, rows, cols}), dt, Layout::TILE, std::ref(dev), mc);
}

std::vector<float> read_fp32(const Tensor& t) {
    Tensor cur = t;
    if (cur.memory_config().buffer_type() == BufferType::L1) {
        cur = ttnn::to_memory_config(cur, MemoryConfig{});
    }
    return ttnn::to_layout(ttnn::typecast(cur, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
}

// Builds hc_post's post_mix [1, 1, 32, 128] (stream s at col 32*s) and identity comb [1, 1, 32, 512]
// from gr_write_norm's compact post [1, 1, 32, 32] (stream s at col s).
std::pair<Tensor, Tensor> make_hc_post_mixes(ttnn::MeshDevice& dev, const std::vector<float>& post_32x32) {
    std::vector<float> post_mix(kRows * 128, 0.0F);
    std::vector<float> comb(kRows * 512, 0.0F);
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t s = 0; s < kStreams; ++s) {
            post_mix[r * 128 + s * 32] = post_32x32[r * 32 + s];
            comb[r * 512 + (4 * s + s) * 32] = 1.0F;
        }
    }
    return {upload_tile(dev, post_mix, kRows, 128), upload_tile(dev, comb, kRows, 512)};
}

// Host FP64 reference for write_norm (and sub-modes).
void host_fp64_reference(
    const std::vector<float>& residual,
    const std::vector<float>& y,
    const std::vector<float>& post_32x32,
    const std::vector<float>& norm_w_row0_bf16_as_fp32,
    bool has_write,
    bool zero_centred,
    float eps,
    std::vector<double>& rprime_out,
    std::vector<double>& xn_out) {
    rprime_out.resize(kRows * kTotalW);
    xn_out.resize(kRows * kTotalW);
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t s = 0; s < kStreams; ++s) {
            const double p = static_cast<double>(post_32x32[r * 32 + s]);
            double sq = 0.0;
            for (std::uint32_t c = 0; c < kStreamW; ++c) {
                const std::size_t idx = r * kTotalW + s * kStreamW + c;
                const double rv =
                    has_write ? (p * static_cast<double>(y[r * kStreamW + c]) + static_cast<double>(residual[idx]))
                              : static_cast<double>(residual[idx]);
                rprime_out[idx] = rv;
                sq += rv * rv;
            }
            const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(kStreamW) + static_cast<double>(eps));
            for (std::uint32_t c = 0; c < kStreamW; ++c) {
                const std::size_t idx = r * kTotalW + s * kStreamW + c;
                const double w = static_cast<double>(norm_w_row0_bf16_as_fp32[s * kStreamW + c]);
                const double w_eff = zero_centred ? (1.0 + w) : w;
                xn_out[idx] = rprime_out[idx] * inv_rms * w_eff;
            }
        }
    }
}

void check_bitwise_rows(
    const std::vector<float>& got, const std::vector<float>& ref, std::uint32_t cols, std::uint32_t live_rows = kRows) {
    REQUIRE(got.size() == kRows * cols);
    REQUIRE(ref.size() == kRows * cols);
    std::size_t mismatches = 0;
    for (std::uint32_t r = 0; r < live_rows; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            const std::size_t idx = r * cols + c;
            if (std::bit_cast<std::uint32_t>(got[idx]) != std::bit_cast<std::uint32_t>(ref[idx])) {
                if (mismatches < 5) {
                    MESSAGE(
                        "row=" << r << " col=" << c << " got=" << got[idx] << " (0x" << std::hex
                               << std::bit_cast<std::uint32_t>(got[idx]) << ") ref=" << ref[idx] << " (0x"
                               << std::bit_cast<std::uint32_t>(ref[idx]) << ")" << std::dec);
                }
                ++mismatches;
            }
        }
    }
    CHECK(mismatches == 0);
}

void check_fp64_rows(
    const std::vector<float>& got,
    const std::vector<double>& ref,
    std::uint32_t cols,
    std::uint32_t live_rows = kRows) {
    double max_abs = 0.0;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::uint32_t r = 0; r < live_rows; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            const std::size_t idx = r * cols + c;
            const double d = static_cast<double>(got[idx]) - ref[idx];
            max_abs = std::max(max_abs, std::abs(d));
            err_sq += d * d;
            ref_sq += ref[idx] * ref[idx];
        }
    }
    const double rel_l2 = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-12);
    CHECK(max_abs <= 1e-5);
    CHECK(rel_l2 < 1e-6);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_gr_write_norm maps 64 workers into 4 contiguous 8x2 stream multicast boxes") {
        const auto dev = p150a_device();
        const auto plan = detail::plan_gr_write_norm(dev);

        REQUIRE(plan.num_workers == 64);
        REQUIRE(plan.worker_cores.size() == 64);
        CHECK(plan.cb_bytes > 0);
        CHECK(plan.cb_bytes <= dev.l1_available_bytes);

        std::set<std::pair<std::size_t, std::size_t>> seen;
        for (std::uint32_t s = 0; s < 4; ++s) {
            CHECK(plan.reducer_cores[s] == tt::tt_metal::CoreCoord{0, 2 * s});
            CHECK(plan.stream_mcast_boxes[s].start_coord == tt::tt_metal::CoreCoord{0, 2 * s});
            CHECK(plan.stream_mcast_boxes[s].end_coord == tt::tt_metal::CoreCoord{7, 2 * s + 1});
            CHECK(plan.post_l1_cores[s] == tt::tt_metal::CoreCoord{0, s});

            for (std::uint32_t c = 0; c < 16; ++c) {
                const auto core = plan.worker_cores[s * 16 + c];
                CHECK(core.x == c % 8);
                CHECK(core.y == 2 * s + c / 8);
                CHECK(plan.stream_mcast_boxes[s].contains(core));
                seen.emplace(core.x, core.y);
            }
        }
        CHECK(seen.size() == 64);
    }

    TEST_CASE("plan_gr_write_norm validates grid size, eps, and L1 CB budget") {
        auto dev = p150a_device();

        auto small_grid = dev;
        small_grid.grid_x = 7;
        CHECK_THROWS_AS(detail::plan_gr_write_norm(small_grid), std::invalid_argument);

        auto short_grid = dev;
        short_grid.grid_y = 7;
        CHECK_THROWS_AS(detail::plan_gr_write_norm(short_grid), std::invalid_argument);

        GrWriteNormConfig bad_eps;
        bad_eps.eps = 0.0f;
        CHECK_THROWS_AS(detail::plan_gr_write_norm(dev, bad_eps), std::invalid_argument);
        bad_eps.eps = -1e-6f;
        CHECK_THROWS_AS(detail::plan_gr_write_norm(dev, bad_eps), std::invalid_argument);
        bad_eps.eps = std::nanf("");
        CHECK_THROWS_AS(detail::plan_gr_write_norm(dev, bad_eps), std::invalid_argument);

        auto tiny_l1 = dev;
        tiny_l1.l1_available_bytes = 32ULL << 10;
        CHECK_THROWS_AS(detail::plan_gr_write_norm(tiny_l1), std::invalid_argument);
    }

    TEST_CASE("memory config helpers match 64c, 16c, and gr_down post L1 geometry") {
        const auto dev = p150a_device();

        const auto xn64 = gr_write_norm_xn_l1_memory_config(dev, GrWriteNormXnLayout::Sharded64c);
        CHECK(xn64.buffer_type() == tt::tt_metal::BufferType::L1);
        CHECK(xn64.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        REQUIRE(xn64.shard_spec().has_value());
        CHECK(xn64.shard_spec()->shape == std::array<std::uint32_t, 2>{32, 128});
        CHECK(xn64.shard_spec()->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        const auto xn64_cores = corerange_to_cores(xn64.shard_spec()->grid, std::nullopt, true);
        CHECK(xn64_cores == detail::plan_gr_write_norm(dev).worker_cores);

        const auto xn16 = gr_write_norm_xn_l1_memory_config(dev, GrWriteNormXnLayout::Sharded16c);
        CHECK(xn16.buffer_type() == tt::tt_metal::BufferType::L1);
        CHECK(xn16.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        REQUIRE(xn16.shard_spec().has_value());
        CHECK(xn16.shard_spec()->shape == std::array<std::uint32_t, 2>{32, 512});
        CHECK(corerange_to_cores(xn16.shard_spec()->grid, std::nullopt, true).size() == 16);

        const auto post_mc = gr_write_norm_post_l1_memory_config(dev);
        CHECK(post_mc == gr_down_post_l1_memory_config(dev));
    }
}

TEST_SUITE("device") {
    TEST_CASE("dram: WriteNorm, NormOnly, and WriteOnly match hc_post + block_norm bitwise and FP64 reference") {
        auto& dev = ttiom::test::dense::device();
        constexpr float eps = 1e-6f;

        const auto res_host = make_random_floats(kRows * kTotalW, 101, 0.5F);
        const auto y_host = make_random_floats(kRows * kStreamW, 102, 0.4F);
        const auto post_host = make_random_floats(kRows * 32, 103, 0.7F);
        auto w_host_raw = make_random_floats(kTotalW, 104, 0.25F);
        for (float& v : w_host_raw) {
            v = round_bf16_to_fp32(v);
        }
        std::vector<float> w_host_32(kRows * kTotalW, 0.0F);
        std::copy(w_host_raw.begin(), w_host_raw.end(), w_host_32.begin());

        const Tensor res = upload_tile(dev, res_host, kRows, kTotalW);
        const Tensor y = upload_tile(dev, y_host, kRows, kStreamW);
        const Tensor post = upload_tile(dev, post_host, kRows, 32);
        const Tensor norm_w_32 = upload_tile(dev, w_host_32, kRows, kTotalW, DataType::BFLOAT16);
        const Tensor norm_w_1 = ttnn::to_layout(
            Tensor::from_vector(
                w_host_raw,
                TensorSpec(
                    ttnn::Shape({1, kTotalW}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev),
            Layout::TILE);
        const Tensor norm_w_1_bf16 = ttnn::typecast(norm_w_1, DataType::BFLOAT16);

        const auto [hc_post_mix, hc_comb] = make_hc_post_mixes(dev, post_host);
        const Tensor ref_rprime = alloc_tile(dev, kRows, kTotalW);
        hc_post(y, res, hc_post_mix, hc_comb, ref_rprime);
        const auto ref_rprime_host = read_fp32(ref_rprime);

        for (const bool zero_centred : {true, false}) {
            // Reference block_norm on ref_rprime (for WriteNorm) and on res (for NormOnly).
            const Tensor ref_xn_wn = alloc_tile(dev, kRows, kTotalW);
            block_norm(ref_rprime, norm_w_1_bf16, eps, ref_xn_wn, kStreamW, zero_centred);
            const auto ref_xn_wn_host = read_fp32(ref_xn_wn);

            const Tensor ref_xn_no = alloc_tile(dev, kRows, kTotalW);
            block_norm(res, norm_w_1_bf16, eps, ref_xn_no, kStreamW, zero_centred);
            const auto ref_xn_no_host = read_fp32(ref_xn_no);

            // WriteNorm (using [1, 1, 32, 8192] norm_w).
            {
                const Tensor ro = alloc_tile(dev, kRows, kTotalW);
                const Tensor xn = alloc_tile(dev, kRows, kTotalW);
                gr_write_norm(
                    res,
                    y,
                    std::nullopt,
                    post,
                    norm_w_32,
                    ro,
                    xn,
                    GrWriteNormConfig{.mode = GrWriteNormMode::WriteNorm, .eps = eps, .zero_centred = zero_centred});
                const auto ro_host = read_fp32(ro);
                const auto xn_host = read_fp32(xn);

                check_bitwise_rows(ro_host, ref_rprime_host, kTotalW);
                check_bitwise_rows(xn_host, ref_xn_wn_host, kTotalW);

                std::vector<double> fp64_rp, fp64_xn;
                host_fp64_reference(res_host, y_host, post_host, w_host_raw, true, zero_centred, eps, fp64_rp, fp64_xn);
                check_fp64_rows(ro_host, fp64_rp, kTotalW);
                check_fp64_rows(xn_host, fp64_xn, kTotalW);
            }

            // NormOnly (using [1, 8192] norm_w).
            {
                const Tensor xn = alloc_tile(dev, kRows, kTotalW);
                gr_write_norm(
                    res,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    norm_w_1_bf16,
                    std::nullopt,
                    xn,
                    GrWriteNormConfig{.mode = GrWriteNormMode::NormOnly, .eps = eps, .zero_centred = zero_centred});
                const auto xn_host = read_fp32(xn);

                check_bitwise_rows(xn_host, ref_xn_no_host, kTotalW);

                std::vector<double> fp64_rp, fp64_xn;
                host_fp64_reference(
                    res_host, y_host, post_host, w_host_raw, false, zero_centred, eps, fp64_rp, fp64_xn);
                check_fp64_rows(xn_host, fp64_xn, kTotalW);
            }
        }

        // WriteOnly.
        {
            const Tensor ro = alloc_tile(dev, kRows, kTotalW);
            gr_write_norm(
                res,
                y,
                std::nullopt,
                post,
                std::nullopt,
                ro,
                std::nullopt,
                GrWriteNormConfig{.mode = GrWriteNormMode::WriteOnly, .eps = eps, .zero_centred = true});
            const auto ro_host = read_fp32(ro);
            check_bitwise_rows(ro_host, ref_rprime_host, kTotalW);
        }
    }

    TEST_CASE("ffn_combine: WriteNormFfnCombine and WriteOnlyFfnCombine match FfnCombine + hc_post + block_norm") {
        auto& dev = ttiom::test::dense::device();
        constexpr float eps = 1e-6f;

        const auto res_host = make_random_floats(kRows * kTotalW, 201, 0.5F);
        const auto routed_host = make_random_floats(kRows * kStreamW, 202, 0.4F);
        const auto shared_host = make_random_floats(kRows * kStreamW, 203, 0.35F);
        const auto post_host = make_random_floats(kRows * 32, 204, 0.7F);
        auto w_host_raw = make_random_floats(kTotalW, 205, 0.25F);
        for (float& v : w_host_raw) {
            v = round_bf16_to_fp32(v);
        }
        std::vector<float> w_host_32(kRows * kTotalW, 0.0F);
        std::copy(w_host_raw.begin(), w_host_raw.end(), w_host_32.begin());

        const Tensor res = upload_tile(dev, res_host, kRows, kTotalW);
        const Tensor post = upload_tile(dev, post_host, kRows, 32);
        const Tensor norm_w = upload_tile(dev, w_host_32, kRows, kTotalW, DataType::BFLOAT16);
        const Tensor norm_w_1 = ttnn::typecast(
            ttnn::to_layout(
                Tensor::from_vector(
                    w_host_raw,
                    TensorSpec(
                        ttnn::Shape({1, kTotalW}),
                        TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev),
                Layout::TILE),
            DataType::BFLOAT16);
        const auto [hc_post_mix, hc_comb] = make_hc_post_mixes(dev, post_host);

        const std::array<std::pair<DataType, DataType>, 4> dtype_pairs = {{
            {DataType::FLOAT32, DataType::FLOAT32},
            {DataType::BFLOAT16, DataType::BFLOAT16},
            {DataType::FLOAT32, DataType::BFLOAT16},
            {DataType::BFLOAT16, DataType::FLOAT32},
        }};

        for (const auto& [y_dt, sh_dt] : dtype_pairs) {
            const Tensor routed = upload_tile(dev, routed_host, kRows, kStreamW, y_dt);
            const Tensor shared = upload_tile(dev, shared_host, kRows, kStreamW, sh_dt);

            // Reference FfnCombine (src/model/dense/ffn_combine.cpp):
            //   sum = ttnn::add(routed, shared, BFLOAT16, ..., fast_and_approximate_mode=false)
            //   ffn_y = ttnn::typecast(sum, FLOAT32)
            // Widening BF16 operands to FP32 is lossless and avoids binary_ng's mixed-dtype (BF16, FP32)
            // quirk where input_dtype = dtype_a leaves fp32_dest_acc_en disabled.
            const Tensor routed_ref = y_dt == DataType::FLOAT32 ? routed : ttnn::typecast(routed, DataType::FLOAT32);
            const Tensor shared_ref = sh_dt == DataType::FLOAT32 ? shared : ttnn::typecast(shared, DataType::FLOAT32);
            const Tensor sum_bf16 = ttnn::add(
                routed_ref,
                shared_ref,
                DataType::BFLOAT16,
                std::nullopt,
                std::nullopt,
                {},
                {},
                {},
                /*fast_and_approximate_mode=*/false);
            const Tensor ffn_y = ttnn::typecast(sum_bf16, DataType::FLOAT32);

            const Tensor ref_rprime = alloc_tile(dev, kRows, kTotalW);
            hc_post(ffn_y, res, hc_post_mix, hc_comb, ref_rprime);
            const auto ref_rprime_host = read_fp32(ref_rprime);

            const Tensor ref_xn = alloc_tile(dev, kRows, kTotalW);
            block_norm(ref_rprime, norm_w_1, eps, ref_xn, kStreamW, true);
            const auto ref_xn_host = read_fp32(ref_xn);

            // WriteNormFfnCombine.
            {
                const Tensor ro = alloc_tile(dev, kRows, kTotalW);
                const Tensor xn = alloc_tile(dev, kRows, kTotalW);
                gr_write_norm(
                    res,
                    routed,
                    shared,
                    post,
                    norm_w,
                    ro,
                    xn,
                    GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine, .eps = eps, .zero_centred = true});
                check_bitwise_rows(read_fp32(ro), ref_rprime_host, kTotalW);
                check_bitwise_rows(read_fp32(xn), ref_xn_host, kTotalW);
            }

            // WriteOnlyFfnCombine.
            {
                const Tensor ro = alloc_tile(dev, kRows, kTotalW);
                gr_write_norm(
                    res,
                    routed,
                    shared,
                    post,
                    std::nullopt,
                    ro,
                    std::nullopt,
                    GrWriteNormConfig{.mode = GrWriteNormMode::WriteOnlyFfnCombine, .eps = eps, .zero_centred = true});
                check_bitwise_rows(read_fp32(ro), ref_rprime_host, kTotalW);
            }
        }
    }

    TEST_CASE("l1: Direct16c y/shared_y, 4c replicated post, 64c/16c xn_out, and gr_down interop") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(dev);
        constexpr float eps = 1e-6f;

        const auto res_host = make_random_floats(kRows * kTotalW, 301, 0.5F);
        const auto y_host = make_random_floats(kRows * kStreamW, 302, 0.4F);
        const auto sh_host = make_random_floats(kRows * kStreamW, 303, 0.3F);
        const auto post_host = make_random_floats(kRows * 32, 304, 0.7F);
        auto w_host_raw = make_random_floats(kTotalW, 305, 0.25F);
        for (float& v : w_host_raw) {
            v = round_bf16_to_fp32(v);
        }
        std::vector<float> w_host_32(kRows * kTotalW, 0.0F);
        std::copy(w_host_raw.begin(), w_host_raw.end(), w_host_32.begin());

        // Direct16c L1 memory config for [1, 1, 32, 2048] (4 tiles/core across 16 cores).
        const DenseStreamPlan ds_plan = plan_dense_stream(kStreamW, kStreamW, info);
        const MemoryConfig y_l1_mc = output_l1_memory_config(ds_plan);
        const MemoryConfig post_l1_mc = gr_write_norm_post_l1_memory_config(info);
        const MemoryConfig xn64_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c);
        const MemoryConfig xn16_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c);

        // Replicate post_host 4x vertically into [1, 1, 128, 32] for 4-core L1 post.
        std::vector<float> post_rep_host(4 * kRows * 32);
        for (std::uint32_t rep = 0; rep < 4; ++rep) {
            std::copy(post_host.begin(), post_host.end(), post_rep_host.begin() + rep * kRows * 32);
        }

        const Tensor res = upload_tile(dev, res_host, kRows, kTotalW);
        const Tensor y_dram = upload_tile(dev, y_host, kRows, kStreamW);
        const Tensor y_l1 = upload_tile(dev, y_host, kRows, kStreamW, DataType::FLOAT32, y_l1_mc);
        const Tensor sh_l1 = upload_tile(dev, sh_host, kRows, kStreamW, DataType::BFLOAT16, y_l1_mc);
        const Tensor post_dram = upload_tile(dev, post_host, kRows, 32);
        const Tensor post_l1 = upload_tile(dev, post_rep_host, 4 * kRows, 32, DataType::FLOAT32, post_l1_mc);
        const Tensor norm_w = upload_tile(dev, w_host_32, kRows, kTotalW, DataType::BFLOAT16);

        // DRAM reference from gr_write_norm (already verified bitwise vs hc_post + block_norm).
        const Tensor ref_ro = alloc_tile(dev, kRows, kTotalW);
        const Tensor ref_xn = alloc_tile(dev, kRows, kTotalW);
        gr_write_norm(res, y_dram, std::nullopt, post_dram, norm_w, ref_ro, ref_xn);
        const auto ref_ro_host = read_fp32(ref_ro);
        const auto ref_xn_host = read_fp32(ref_xn);

        // L1 y + L1 post + L1 64c zero-copy xn_out.
        {
            const Tensor ro = alloc_tile(dev, kRows, kTotalW);
            const Tensor xn64 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn64_mc);
            gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro, xn64);
            check_bitwise_rows(read_fp32(ro), ref_ro_host, kTotalW);
            check_bitwise_rows(read_fp32(xn64), ref_xn_host, kTotalW);
        }

        // L1 y + L1 post + L1 16c xn_out.
        {
            const Tensor ro = alloc_tile(dev, kRows, kTotalW);
            const Tensor xn16 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn16_mc);
            gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro, xn16);
            check_bitwise_rows(read_fp32(ro), ref_ro_host, kTotalW);
            check_bitwise_rows(read_fp32(xn16), ref_xn_host, kTotalW);
        }

        // L1 WriteNormFfnCombine (Direct16c y FP32 + Direct16c shared_y BF16 + L1 post + 64c xn_out).
        {
            const Tensor sh_dram = upload_tile(dev, sh_host, kRows, kStreamW, DataType::BFLOAT16);
            const Tensor ref_ro_c = alloc_tile(dev, kRows, kTotalW);
            const Tensor ref_xn_c = alloc_tile(dev, kRows, kTotalW);
            gr_write_norm(
                res,
                y_dram,
                sh_dram,
                post_dram,
                norm_w,
                ref_ro_c,
                ref_xn_c,
                GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine, .eps = eps, .zero_centred = true});

            const Tensor ro_c = alloc_tile(dev, kRows, kTotalW);
            const Tensor xn64_c = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn64_mc);
            gr_write_norm(
                res,
                y_l1,
                sh_l1,
                post_l1,
                norm_w,
                ro_c,
                xn64_c,
                GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine, .eps = eps, .zero_centred = true});
            check_bitwise_rows(read_fp32(ro_c), read_fp32(ref_ro_c), kTotalW);
            check_bitwise_rows(read_fp32(xn64_c), read_fp32(ref_xn_c), kTotalW);
        }

        // Cross-op interop with gr_down: gr_write_norm (16c & 64c xn) -> gr_down -> L1 post -> gr_write_norm.
        {
            const Tensor xn16 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn16_mc);
            const Tensor ro1 = alloc_tile(dev, kRows, kTotalW);
            gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro1, xn16);

            const MemoryConfig w_mc = gr_down_weight_memory_config(kTotalW, 288, DataType::BFLOAT16, dev);
            const Tensor w_down =
                ttnn::zeros(ttnn::Shape({1, 1, 288, kTotalW}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), w_mc);
            const Tensor act_out = alloc_tile(dev, kRows, 256, DataType::FLOAT32, gr_down_act_l1_memory_config(info));
            const Tensor post_from_down =
                alloc_tile(dev, 4 * kRows, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
            gr_down(xn16, w_down, act_out, post_from_down);

            // Zero weights -> post_from_down = 2 * sigmoid(0) = 1.0f everywhere; feed directly into gr_write_norm.
            const Tensor ro2 = alloc_tile(dev, kRows, kTotalW);
            const Tensor xn64 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn64_mc);
            gr_write_norm(ro1, y_l1, std::nullopt, post_from_down, norm_w, ro2, xn64);
            const auto ro1_host = read_fp32(ro1);
            const auto ro2_host = read_fp32(ro2);
            // Verify ro2 = 1.0 * y + ro1 on row 0.
            for (std::uint32_t s = 0; s < kStreams; ++s) {
                for (std::uint32_t c = 0; c < kStreamW; ++c) {
                    const float expected = y_host[c] + ro1_host[s * kStreamW + c];
                    CHECK(ro2_host[s * kStreamW + c] == doctest::Approx(expected).epsilon(1e-6));
                }
            }
        }
    }

    TEST_CASE("live_rows_table: M_live = 1, 2, 3, 4, 5, 16, 32 and trace replay without re-capture") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(dev);

        const auto res_host = make_random_floats(kRows * kTotalW, 401, 0.5F);
        const auto y_host = make_random_floats(kRows * kStreamW, 402, 0.4F);
        const auto post_host = make_random_floats(kRows * 32, 403, 0.7F);
        auto w_host_raw = make_random_floats(kTotalW, 404, 0.25F);
        for (float& v : w_host_raw) {
            v = round_bf16_to_fp32(v);
        }
        std::vector<float> w_host_32(kRows * kTotalW, 0.0F);
        std::copy(w_host_raw.begin(), w_host_raw.end(), w_host_32.begin());

        const DenseStreamPlan ds_plan = plan_dense_stream(kStreamW, kStreamW, info);
        const MemoryConfig y_l1_mc = output_l1_memory_config(ds_plan);
        const MemoryConfig post_l1_mc = gr_write_norm_post_l1_memory_config(info);
        const MemoryConfig xn64_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c);
        const MemoryConfig xn16_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c);

        std::vector<float> post_rep_host(4 * kRows * 32);
        for (std::uint32_t rep = 0; rep < 4; ++rep) {
            std::copy(post_host.begin(), post_host.end(), post_rep_host.begin() + rep * kRows * 32);
        }

        const Tensor res = upload_tile(dev, res_host, kRows, kTotalW);
        const Tensor y_l1 = upload_tile(dev, y_host, kRows, kStreamW, DataType::FLOAT32, y_l1_mc);
        const Tensor post_l1 = upload_tile(dev, post_rep_host, 4 * kRows, 32, DataType::FLOAT32, post_l1_mc);
        const Tensor norm_w = upload_tile(dev, w_host_32, kRows, kTotalW, DataType::BFLOAT16);

        // Full 32-row reference (live_rows_table omitted).
        const Tensor ref_ro = alloc_tile(dev, kRows, kTotalW);
        const Tensor ref_xn = alloc_tile(dev, kRows, kTotalW);
        gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ref_ro, ref_xn);
        const auto ref_ro_host = read_fp32(ref_ro);
        const auto ref_xn_host = read_fp32(ref_xn);

        const TensorSpec lr_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        auto make_lr = [&](std::uint32_t m_live) {
            return Tensor::from_vector(std::vector<std::uint32_t>{m_live}, lr_spec, &dev);
        };

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 5U, 16U, 32U}) {
            const Tensor lr = make_lr(m_live);
            const Tensor ro = alloc_tile(dev, kRows, kTotalW);
            const Tensor xn64 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn64_mc);
            gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro, xn64, {}, lr);
            check_bitwise_rows(read_fp32(ro), ref_ro_host, kTotalW, m_live);
            check_bitwise_rows(read_fp32(xn64), ref_xn_host, kTotalW, m_live);

            // Also check 16c L1 and DRAM xn_out at boundary M_live = 1 and 5.
            if (m_live == 1U || m_live == 5U) {
                const Tensor ro_d = alloc_tile(dev, kRows, kTotalW);
                const Tensor xn_d = alloc_tile(dev, kRows, kTotalW);
                gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro_d, xn_d, {}, lr);
                check_bitwise_rows(read_fp32(ro_d), ref_ro_host, kTotalW, m_live);
                check_bitwise_rows(read_fp32(xn_d), ref_xn_host, kTotalW, m_live);

                const Tensor ro_16 = alloc_tile(dev, kRows, kTotalW);
                const Tensor xn_16 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn16_mc);
                gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro_16, xn_16, {}, lr);
                check_bitwise_rows(read_fp32(ro_16), ref_ro_host, kTotalW, m_live);
                check_bitwise_rows(read_fp32(xn_16), ref_xn_host, kTotalW, m_live);
            }
        }

        // FFN-combine modes (WriteNormFfnCombine and WriteOnlyFfnCombine) with live_rows_table
        // across L1 and DRAM BF16/FP32 inputs at M_live = 1, 4 (fast path) and 5 (32-row fallback).
        {
            const auto sh_host = make_random_floats(kRows * kStreamW, 405, 0.35F);
            const Tensor post_dram = upload_tile(dev, post_host, kRows, 32);

            struct FfnLiveCase {
                DataType y_dt;
                DataType sh_dt;
                bool use_l1;
            };
            const std::array<FfnLiveCase, 5> ffn_cases = {{
                {DataType::BFLOAT16, DataType::BFLOAT16, true},
                {DataType::BFLOAT16, DataType::BFLOAT16, false},
                {DataType::FLOAT32, DataType::FLOAT32, true},
                {DataType::FLOAT32, DataType::FLOAT32, false},
                {DataType::BFLOAT16, DataType::FLOAT32, true},
            }};

            for (const auto& fc : ffn_cases) {
                const MemoryConfig in_mc = fc.use_l1 ? y_l1_mc : MemoryConfig{};
                const Tensor y_in = upload_tile(dev, y_host, kRows, kStreamW, fc.y_dt, in_mc);
                const Tensor sh_in = upload_tile(dev, sh_host, kRows, kStreamW, fc.sh_dt, in_mc);
                const Tensor& post_in = fc.use_l1 ? post_l1 : post_dram;
                const MemoryConfig xn_mc = fc.use_l1 ? xn64_mc : MemoryConfig{};

                const GrWriteNormConfig wn_cfg{.mode = GrWriteNormMode::WriteNormFfnCombine};
                const GrWriteNormConfig wo_cfg{.mode = GrWriteNormMode::WriteOnlyFfnCombine};

                // 32-row reference (live_rows_table omitted).
                const Tensor ref_ro_c = alloc_tile(dev, kRows, kTotalW);
                const Tensor ref_xn_c = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn_mc);
                gr_write_norm(res, y_in, sh_in, post_in, norm_w, ref_ro_c, ref_xn_c, wn_cfg);
                const auto ref_ro_c_host = read_fp32(ref_ro_c);
                const auto ref_xn_c_host = read_fp32(ref_xn_c);

                for (const std::uint32_t m_live : {1U, 4U, 5U}) {
                    const Tensor lr = make_lr(m_live);

                    const Tensor ro_wn = alloc_tile(dev, kRows, kTotalW);
                    const Tensor xn_wn = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn_mc);
                    gr_write_norm(res, y_in, sh_in, post_in, norm_w, ro_wn, xn_wn, wn_cfg, lr);
                    check_bitwise_rows(read_fp32(ro_wn), ref_ro_c_host, kTotalW, m_live);
                    check_bitwise_rows(read_fp32(xn_wn), ref_xn_c_host, kTotalW, m_live);

                    const Tensor ro_wo = alloc_tile(dev, kRows, kTotalW);
                    gr_write_norm(res, y_in, sh_in, post_in, std::nullopt, ro_wo, std::nullopt, wo_cfg, lr);
                    check_bitwise_rows(read_fp32(ro_wo), ref_ro_c_host, kTotalW, m_live);
                }
            }
        }

        // Metal trace replay: mutate live_rows_table without re-capturing trace.
        {
            Tensor lr = make_lr(1U);
            const Tensor ro = alloc_tile(dev, kRows, kTotalW);
            const Tensor xn64 = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, xn64_mc);

            // Warmup compile before trace capture.
            gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro, xn64, {}, lr);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            gr_write_norm(res, y_l1, std::nullopt, post_l1, norm_w, ro, xn64, {}, lr);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            for (const std::uint32_t m_live : {1U, 2U, 4U, 5U, 1U}) {
                const Tensor lr_host = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, lr_spec);
                ttnn::copy_to_device(lr_host, lr);
                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
                check_bitwise_rows(read_fp32(ro), ref_ro_host, kTotalW, m_live);
                check_bitwise_rows(read_fp32(xn64), ref_xn_host, kTotalW, m_live);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }
    }

    TEST_CASE("validation: invalid tensors throw std::invalid_argument naming the tensor") {
        auto& dev = ttiom::test::dense::device();

        const Tensor res = alloc_tile(dev, kRows, kTotalW);
        const Tensor y = alloc_tile(dev, kRows, kStreamW);
        const Tensor sh = alloc_tile(dev, kRows, kStreamW, DataType::BFLOAT16);
        const Tensor post = alloc_tile(dev, kRows, 32);
        const Tensor norm_w = alloc_tile(dev, kRows, kTotalW, DataType::BFLOAT16);
        const Tensor ro = alloc_tile(dev, kRows, kTotalW);
        const Tensor xn = alloc_tile(dev, kRows, kTotalW);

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

        // Missing required optional tensors.
        check_throws_naming([&] { gr_write_norm(res, std::nullopt, std::nullopt, post, norm_w, ro, xn); }, "y");
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, std::nullopt, norm_w, ro, xn); }, "post");
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, std::nullopt, ro, xn); }, "norm_w");
        check_throws_naming(
            [&] { gr_write_norm(res, y, std::nullopt, post, norm_w, std::nullopt, xn); }, "residual_out");
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, std::nullopt); }, "xn_out");
        check_throws_naming(
            [&] {
                gr_write_norm(
                    res,
                    y,
                    std::nullopt,
                    post,
                    norm_w,
                    ro,
                    xn,
                    GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine});
            },
            "shared_y");

        // Aliasing residual / residual_out and xn_out.
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, res, xn); }, "residual_out");
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, res); }, "xn_out");
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, ro); }, "xn_out");

        // Bad shapes.
        const Tensor bad_res = alloc_tile(dev, 64, kTotalW);
        check_throws_naming([&] { gr_write_norm(bad_res, y, std::nullopt, post, norm_w, ro, xn); }, "residual");
        const Tensor bad_y = alloc_tile(dev, kRows, 1024);
        check_throws_naming([&] { gr_write_norm(res, bad_y, std::nullopt, post, norm_w, ro, xn); }, "y");
        const Tensor bad_post = alloc_tile(dev, kRows, 64);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, bad_post, norm_w, ro, xn); }, "post");
        const Tensor bad_w = alloc_tile(dev, kRows, kStreamW, DataType::BFLOAT16);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, bad_w, ro, xn); }, "norm_w");

        // Bad dtypes.
        const Tensor bf16_res = alloc_tile(dev, kRows, kTotalW, DataType::BFLOAT16);
        check_throws_naming([&] { gr_write_norm(bf16_res, y, std::nullopt, post, norm_w, ro, xn); }, "residual");
        const Tensor bf16_y = alloc_tile(dev, kRows, kStreamW, DataType::BFLOAT16);
        check_throws_naming([&] { gr_write_norm(res, bf16_y, std::nullopt, post, norm_w, ro, xn); }, "y");
        const Tensor fp32_w = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, fp32_w, ro, xn); }, "norm_w");
        const Tensor bf16_xn = alloc_tile(dev, kRows, kTotalW, DataType::BFLOAT16);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, bf16_xn); }, "xn_out");

        // Bad layout.
        const Tensor rm_y =
            ttnn::zeros(ttnn::Shape({1, 1, kRows, kStreamW}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        check_throws_naming([&] { gr_write_norm(res, rm_y, std::nullopt, post, norm_w, ro, xn); }, "y");

        // Bad memory configs.
        const MemoryConfig l1_interleaved(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, BufferType::L1);
        const Tensor l1_res = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, l1_interleaved);
        check_throws_naming([&] { gr_write_norm(l1_res, y, std::nullopt, post, norm_w, ro, xn); }, "residual");
        const Tensor l1_ro = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, l1_interleaved);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, l1_ro, xn); }, "residual_out");
        const Tensor l1_post = alloc_tile(dev, kRows, 32, DataType::FLOAT32, l1_interleaved);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, l1_post, norm_w, ro, xn); }, "post");
        const Tensor l1_xn = alloc_tile(dev, kRows, kTotalW, DataType::FLOAT32, l1_interleaved);
        check_throws_naming([&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, l1_xn); }, "xn_out");

        // Bad live_rows_table.
        const Tensor bad_lr_dtype = ttnn::zeros(ttnn::Shape({1}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        check_throws_naming(
            [&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, xn, {}, bad_lr_dtype); }, "live_rows_table");
        const Tensor bad_lr_vol = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        check_throws_naming(
            [&] { gr_write_norm(res, y, std::nullopt, post, norm_w, ro, xn, {}, bad_lr_vol); }, "live_rows_table");
    }
}
