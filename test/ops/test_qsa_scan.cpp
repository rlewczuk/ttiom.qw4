// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/qsa_scan/plan.hpp"
#include "ttiom/ops/qsa_scan.hpp"
#include "ttnn_compat/indexer_ops.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

namespace {

DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    return info;
}

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float stddev = 1.0F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, stddev);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

Tensor upload_tile(ttnn::MeshDevice& dev, const std::vector<float>& vals, const ttnn::Shape& shape, DataType dt) {
    const TensorSpec fp32_spec(shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, fp32_spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    return t;
}

Tensor upload_u32_rm(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& vals, const ttnn::Shape& shape) {
    const TensorSpec spec(shape, TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(vals, spec, &dev);
}

Tensor alloc_scores_sentinel_bf16(ttnn::MeshDevice& dev, std::uint32_t T, std::uint16_t sentinel_bits) {
    const TensorSpec spec(
        ttnn::Shape({1, 1, kQsaScanRows, T}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    const bfloat16 sv = std::bit_cast<bfloat16>(sentinel_bits);
    return Tensor::from_vector(std::vector<bfloat16>(std::size_t{kQsaScanRows} * T, sv), spec, &dev);
}

Tensor alloc_scores_sentinel_fp32(ttnn::MeshDevice& dev, std::uint32_t T, float sentinel) {
    const TensorSpec spec(
        ttnn::Shape({1, 1, kQsaScanRows, T}),
        TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(std::vector<float>(std::size_t{kQsaScanRows} * T, sentinel), spec, &dev);
}

std::vector<float> read_tile_as_fp32(const Tensor& t) {
    Tensor f32 = (t.dtype() == DataType::FLOAT32) ? t : ttnn::typecast(t, DataType::FLOAT32);
    Tensor rm = ttnn::to_layout(f32, Layout::ROW_MAJOR);
    return rm.to_vector<float>();
}

std::vector<std::uint16_t> read_rm_bf16_bits(const Tensor& t) {
    const auto vals = t.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
}

Tensor run_indexer_score_dsa_ref(
    ttnn::MeshDevice& dev,
    const Tensor& ix_q,
    const Tensor& pooled_keys,
    const Tensor& kv_start,
    const Tensor& kv_len,
    const Tensor& row_kv_len,
    std::uint32_t T,
    float head_weight) {
    const TensorSpec w_spec(
        ttnn::Shape({1, 1, kQsaScanRows, kQsaScanHeads}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig{}));
    const Tensor weights = Tensor::from_vector(
        std::vector<bfloat16>(std::size_t{kQsaScanRows} * kQsaScanHeads, bfloat16(head_weight)), w_spec, &dev);
    const ttnn::WormholeComputeKernelConfig score_cfg{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
        .math_approx_mode = false,
        .fp32_dest_acc_en = false,
        .packer_l1_acc = false,
        .dst_full_sync_en = false};
    return ttnn::experimental::indexer_score_dsa(
        ix_q,
        pooled_keys,
        weights,
        T - 32U,
        1U,
        {},
        score_cfg,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        false,
        kv_len,
        row_kv_len,
        kv_start);
}

// Independent host FP64 reference for qsa_scan over columns [col_begin, col_end).
// `ix_q`: [4, 32, 128] row-major floats; `pooled_keys`: [T, 128] row-major floats.
// Returns [32, T] doubles initialized to `sentinel`, updating active rows [0, write_rows) on [col_begin, col_end).
std::vector<double> host_fp64_qsa_scan(
    const std::vector<float>& ix_q,
    const std::vector<float>& pooled_keys,
    std::uint32_t T,
    std::uint32_t col_begin,
    std::uint32_t col_end,
    const std::vector<std::uint32_t>& row_kv_len,
    std::uint32_t write_rows,
    float head_weight,
    double sentinel) {
    std::vector<double> out(std::size_t{kQsaScanRows} * T, sentinel);
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const double w = static_cast<double>(head_weight);
    for (std::uint32_t r = 0; r < write_rows; ++r) {
        const std::uint32_t rlen = row_kv_len[r];
        for (std::uint32_t c = col_begin; c < col_end; ++c) {
            const std::size_t out_idx = std::size_t{r} * T + c;
            if (c >= rlen) {
                out[out_idx] = neg_inf;
                continue;
            }
            double sum = 0.0;
            for (std::uint32_t h = 0; h < kQsaScanHeads; ++h) {
                const std::size_t q_off = (std::size_t{h} * kQsaScanRows + r) * kQsaScanDim;
                const std::size_t k_off = std::size_t{c} * kQsaScanDim;
                double dot = 0.0;
                for (std::uint32_t d = 0; d < kQsaScanDim; ++d) {
                    dot += static_cast<double>(ix_q[q_off + d]) * static_cast<double>(pooled_keys[k_off + d]);
                }
                if (dot > 0.0) {
                    sum += dot;
                }
            }
            out[out_idx] = sum * w;
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_qsa_scan computes full grid and L1 CB budget for all 4 format variants") {
        const DenseStreamDeviceInfo dev = p150a_device();
        for (const DataType kdt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            for (const bool fp32 : {false, true}) {
                CAPTURE(kdt);
                CAPTURE(fp32);
                const QsaScanPlan p = plan_qsa_scan(dev, kdt, fp32);
                CHECK(p.grid_x == 11U);
                CHECK(p.grid_y == 10U);
                CHECK(p.total_cores == 110U);
                CHECK(p.batch_tiles == (fp32 ? kQsaScanBatchTilesFp32 : kQsaScanBatchTilesBf16));
                CHECK(p.keys_dtype == kdt);
                CHECK(p.fp32_scores == fp32);
                CHECK(p.worker_grid.num_cores() == 110U);
                CHECK(p.worker_grid.ranges().size() == 1U);
                CHECK(p.cb.bf16_tile_bytes == 2048U);
                CHECK(p.cb.k_tile_bytes == (kdt == DataType::BFLOAT8_B ? 1088U : 2048U));
                CHECK(p.cb.out_tile_bytes == (fp32 ? 4096U : 2048U));
                CHECK(p.cb.q_bytes == kQsaScanQTiles * p.cb.bf16_tile_bytes);
                CHECK(p.cb.k_bytes == 2U * p.batch_tiles * kQsaScanDimTiles * p.cb.k_tile_bytes);
                CHECK(p.cb.acc_bytes == 2U * p.batch_tiles * p.cb.out_tile_bytes);
                CHECK(p.cb.qk_bytes == (fp32 ? 0U : kQsaScanHeads * p.batch_tiles * p.cb.bf16_tile_bytes));
                CHECK(p.cb.w_bytes == (fp32 ? 0U : p.cb.bf16_tile_bytes));
                CHECK(p.cb.meta_trisc_bytes == kQsaScanMetaMailboxBytes);
                CHECK(p.cb.meta_brisc_bytes == kQsaScanMetaMailboxBytes);
                CHECK(p.cb.meta_scratch_bytes == kQsaScanMetaMcastBytes);
                CHECK(p.cb.meta_mcast_bytes == kQsaScanMetaMcastBytes);
                CHECK(p.cb.stage_bytes == 2U * kQsaScanRows * p.batch_tiles * kQsaScanTile * (fp32 ? 4U : 2U));
                const std::uint64_t expected_total = std::uint64_t{p.cb.q_bytes} + p.cb.k_bytes + p.cb.acc_bytes +
                                                     p.cb.qk_bytes + p.cb.w_bytes + p.cb.meta_trisc_bytes +
                                                     p.cb.meta_brisc_bytes + p.cb.meta_scratch_bytes +
                                                     p.cb.meta_mcast_bytes + p.cb.stage_bytes;
                CHECK(p.cb.total_bytes == expected_total);
                CHECK(p.cb.total_bytes <= 280ULL * 1024ULL);
                CHECK(p.cb.total_bytes <= dev.l1_available_bytes);
            }
        }
    }

    TEST_CASE("plan_qsa_scan rejects unsupported keys dtype, empty grid, and tight L1 budget") {
        const DenseStreamDeviceInfo dev = p150a_device();
        CHECK_THROWS_AS(plan_qsa_scan(dev, DataType::FLOAT32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan_qsa_scan(dev, DataType::UINT32, true), std::invalid_argument);

        DenseStreamDeviceInfo bad_grid = dev;
        bad_grid.grid_x = 0;
        CHECK_THROWS_AS(plan_qsa_scan(bad_grid, DataType::BFLOAT8_B, false), std::invalid_argument);

        DenseStreamDeviceInfo tiny_l1 = dev;
        tiny_l1.l1_available_bytes = 64ULL << 10;
        CHECK_THROWS_AS(plan_qsa_scan(tiny_l1, DataType::BFLOAT16, false), std::invalid_argument);
    }

    TEST_CASE("host FP64 reference matches hand-worked ReLU head sum and masking") {
        constexpr std::uint32_t T = 64;
        std::vector<float> q(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 0.0F);
        std::vector<float> k(std::size_t{T} * kQsaScanDim, 0.0F);

        q[(0U * kQsaScanRows + 0U) * kQsaScanDim + 0U] = 2.0F;
        q[(1U * kQsaScanRows + 0U) * kQsaScanDim + 0U] = -2.0F;
        q[(2U * kQsaScanRows + 0U) * kQsaScanDim + 1U] = 4.0F;
        q[(3U * kQsaScanRows + 0U) * kQsaScanDim + 2U] = 1.0F;
        k[5U * kQsaScanDim + 0U] = 3.0F;
        k[5U * kQsaScanDim + 1U] = 1.5F;
        k[5U * kQsaScanDim + 2U] = 0.5F;

        std::vector<std::uint32_t> row_kv_len(kQsaScanRows, 0U);
        row_kv_len[0] = 6U;
        const auto got = host_fp64_qsa_scan(q, k, T, 0U, 32U, row_kv_len, 1U, 0.5F, -77.0);
        CHECK(got[0U * T + 5U] == doctest::Approx(6.25));
        CHECK(std::isinf(got[0U * T + 6U]));
        CHECK(got[0U * T + 6U] < 0.0);
        CHECK(got[0U * T + 32U] == -77.0);
        CHECK(got[1U * T + 5U] == -77.0);
    }
}

TEST_SUITE("device") {
    TEST_CASE("qsa_scan bf16 default matches indexer_score_dsa bitwise on BFP8_B and BF16 keys") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t T = 2048U;
        constexpr std::uint16_t kSentinel = 0xC29A;  // -77.0 in BF16

        const auto q_host = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 101U, 1.2F);
        const auto k_host = make_random_floats(std::size_t{T} * kQsaScanDim, 202U, 1.2F);
        const Tensor ix_q =
            upload_tile(dev, q_host, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);

        struct SpanCase {
            std::uint32_t kv_start;
            std::uint32_t kv_len;
            float weight;
            bool pass_live32;
        };
        const std::vector<SpanCase> cases = {
            {0U, 1024U, QsaScanConfig{}.head_weight, false},   // aligned span, omitted live_rows
            {128U, 1773U, QsaScanConfig{}.head_weight, true},  // non-zero kv_start, partial kv_len, M_live=32
            {37U, 505U, 0.125F, false},                        // partial-tile kv_start & kv_len, custom weight
            {0U, 2016U, QsaScanConfig{}.head_weight, false},   // max valid <= T - 32 (63 tiles)
        };

        for (const DataType kdt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            const Tensor keys = upload_tile(dev, k_host, ttnn::Shape({1, 1, T, kQsaScanDim}), kdt);

            for (const auto& sc : cases) {
                CAPTURE(kdt);
                CAPTURE(sc.kv_start);
                CAPTURE(sc.kv_len);
                CAPTURE(sc.weight);
                CAPTURE(sc.pass_live32);

                // Distinct per-row kv_len including 0, partial-tile, mid-span, and exact kv_len.
                std::vector<std::uint32_t> rlen(kQsaScanRows, 0U);
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    if (r % 7U == 0U) {
                        rlen[r] = 0U;
                    } else if (r % 5U == 0U) {
                        rlen[r] = sc.kv_len;
                    } else {
                        const std::uint32_t span = sc.kv_len - sc.kv_start;
                        rlen[r] = sc.kv_start + ((r * 97U + 13U) % (span + 1U));
                    }
                }

                const Tensor kv_start_t = upload_u32_rm(dev, {sc.kv_start}, ttnn::Shape({1, 1}));
                const Tensor kv_len_t = upload_u32_rm(dev, {sc.kv_len}, ttnn::Shape({1, 1}));
                const Tensor row_len_t = upload_u32_rm(dev, rlen, ttnn::Shape({kQsaScanRows}));
                const std::optional<Tensor> live_t =
                    sc.pass_live32 ? std::optional<Tensor>(upload_u32_rm(dev, {32U}, ttnn::Shape({1}))) : std::nullopt;

                const Tensor ref =
                    run_indexer_score_dsa_ref(dev, ix_q, keys, kv_start_t, kv_len_t, row_len_t, T, sc.weight);
                Tensor got_t = alloc_scores_sentinel_bf16(dev, T, kSentinel);

                QsaScanConfig cfg;
                cfg.fp32_scores = false;
                cfg.head_weight = sc.weight;
                qsa_scan(ix_q, keys, kv_start_t, kv_len_t, row_len_t, got_t, cfg, live_t);

                const auto got = read_rm_bf16_bits(got_t);
                const auto want = read_rm_bf16_bits(ref);
                REQUIRE(got.size() == std::size_t{kQsaScanRows} * T);
                REQUIRE(want.size() == got.size());

                const std::uint32_t col_begin = (sc.kv_start / 32U) * 32U;
                const std::uint32_t col_end = std::min(((sc.kv_len + 31U) / 32U) * 32U, T);

                std::size_t differing_active = 0;
                std::size_t corrupted_sentinel = 0;
                std::size_t wrong_neginf = 0;
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    for (std::uint32_t c = 0; c < T; ++c) {
                        const std::size_t idx = std::size_t{r} * T + c;
                        if (c >= col_begin && c < col_end) {
                            if (got[idx] != want[idx]) {
                                ++differing_active;
                            }
                            if (c >= rlen[r] && got[idx] != 0xFF80U) {
                                ++wrong_neginf;
                            }
                        } else {
                            if (got[idx] != kSentinel) {
                                ++corrupted_sentinel;
                            }
                        }
                    }
                }
                CHECK(differing_active == 0);
                CHECK(wrong_neginf == 0);
                CHECK(corrupted_sentinel == 0);
            }
        }
    }

    TEST_CASE("qsa_scan bf16 multi-batch streaming matches indexer_score_dsa bitwise on BFP8_B and BF16 keys") {
        auto& dev = ttiom::test::dense::device();
        // T = 65536 (2048 tiles), span [floor32(37)=1, ceil32(65493)=2047) -> 2046 tiles across 110 cores:
        // cores 0..65 get 19 tiles (8 + 8 + 3) and cores 66..109 get 18 tiles (8 + 8 + 2), exercising
        // multi-batch reader streaming, CB_K/CB_ACC/CB_QK wrap-around, batch 2+ compute reconfig, and
        // multi-tile coalesced staging + mid-batch per-row masking.
        constexpr std::uint32_t T = 65536U;
        constexpr std::uint32_t kKvStart = 37U;
        constexpr std::uint32_t kKvLen = 65493U;  // <= T - 32 = 65504
        constexpr std::uint16_t kSentinel = 0xC29A;

        auto q_host = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 1101U, 1.2F);
        // Amplify head 0 vs heads 1..3 on rows 2..3 (active in both M_live=4 and all-32) to stress
        // BF16 head-sum rounding parity against indexer_score_dsa.
        for (const std::uint32_t r : {2U, 3U}) {
            for (std::uint32_t d = 0; d < kQsaScanDim; ++d) {
                q_host[(0U * kQsaScanRows + r) * kQsaScanDim + d] *= 32.0F;
                q_host[(1U * kQsaScanRows + r) * kQsaScanDim + d] *= 0.25F;
                q_host[(2U * kQsaScanRows + r) * kQsaScanDim + d] *= 0.25F;
                q_host[(3U * kQsaScanRows + r) * kQsaScanDim + d] *= 0.25F;
            }
        }
        const auto k_host = make_random_floats(std::size_t{T} * kQsaScanDim, 1202U, 1.2F);
        const Tensor ix_q =
            upload_tile(dev, q_host, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);

        // Poisoned Q for M_live = 4 (rows 4..31 contain NaN / 1e30).
        std::vector<float> q_poison_host = q_host;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (std::uint32_t h = 0; h < kQsaScanHeads; ++h) {
            for (std::uint32_t r = 4U; r < kQsaScanRows; ++r) {
                for (std::uint32_t d = 0; d < kQsaScanDim; ++d) {
                    q_poison_host[(std::size_t{h} * kQsaScanRows + r) * kQsaScanDim + d] =
                        ((r + d) % 2U == 0U) ? qnan : 1e30F;
                }
            }
        }
        const Tensor ix_q_poison4 = upload_tile(
            dev, q_poison_host, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);

        // Per-row lengths hitting mid-batch masking (t=0 unmasked, t=1 partial, t>=2 full -inf) in
        // batch 0, batch 1, and tail batch 2 across core 0, core 50, and core 109.
        std::vector<std::uint32_t> rlen(kQsaScanRows, 0U);
        rlen[0] = kKvLen;  // full span + partial last tile
        rlen[1] = 77U;     // core 0 batch 0 [32, 288): t=0 unmasked, t=1 partial, t=2..7 full -inf
        rlen[2] = 371U;    // core 0 batch 1 [288, 544): t=0..1 unmasked, t=2 partial, t=3..7 full -inf
        rlen[3] = 583U;    // core 0 tail batch 2 [544, 640): t=0 unmasked, t=1 partial, t=2 full -inf
        rlen[4] = 0U;      // all batches masked
        rlen[5] = 30475U;  // core 50 batch 0 [30432, 30688) mid-batch
        rlen[6] = 30813U;  // core 50 batch 1 [30688, 30944) mid-batch
        rlen[7] = 64965U;  // core 109 batch 0 [64928, 65184) mid-batch
        rlen[8] = 65343U;  // core 109 batch 1 [65184, 65440) mid-batch
        for (std::uint32_t r = 9U; r < kQsaScanRows; ++r) {
            if (r % 6U == 0U) {
                rlen[r] = 0U;
            } else if (r % 5U == 0U) {
                rlen[r] = kKvLen;
            } else {
                rlen[r] = kKvStart + ((r * 3571U + 19U) % (kKvLen - kKvStart + 1U));
            }
        }

        const Tensor kv_start_t = upload_u32_rm(dev, {kKvStart}, ttnn::Shape({1, 1}));
        const Tensor kv_len_t = upload_u32_rm(dev, {kKvLen}, ttnn::Shape({1, 1}));
        const Tensor row_len_t = upload_u32_rm(dev, rlen, ttnn::Shape({kQsaScanRows}));
        const Tensor live4_t = upload_u32_rm(dev, {4U}, ttnn::Shape({1}));

        const std::uint32_t col_begin = (kKvStart / 32U) * 32U;
        const std::uint32_t col_end = std::min(((kKvLen + 31U) / 32U) * 32U, T);

        for (const DataType kdt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            const Tensor keys = upload_tile(dev, k_host, ttnn::Shape({1, 1, T, kQsaScanDim}), kdt);
            const Tensor ref = run_indexer_score_dsa_ref(
                dev, ix_q, keys, kv_start_t, kv_len_t, row_len_t, T, QsaScanConfig{}.head_weight);
            const auto want = read_rm_bf16_bits(ref);
            REQUIRE(want.size() == std::size_t{kQsaScanRows} * T);

            for (const bool live4 : {false, true}) {
                CAPTURE(kdt);
                CAPTURE(live4);
                const std::uint32_t write_rows = live4 ? 4U : kQsaScanRows;
                Tensor got_t = alloc_scores_sentinel_bf16(dev, T, kSentinel);
                qsa_scan(
                    live4 ? ix_q_poison4 : ix_q,
                    keys,
                    kv_start_t,
                    kv_len_t,
                    row_len_t,
                    got_t,
                    {},
                    live4 ? std::optional<Tensor>(live4_t) : std::nullopt);
                const auto got = read_rm_bf16_bits(got_t);
                REQUIRE(got.size() == want.size());

                std::size_t differing_active = 0;
                std::size_t wrong_neginf = 0;
                std::size_t corrupted_sentinel = 0;
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    for (std::uint32_t c = 0; c < T; ++c) {
                        const std::size_t idx = std::size_t{r} * T + c;
                        if (r < write_rows && c >= col_begin && c < col_end) {
                            if (got[idx] != want[idx]) {
                                ++differing_active;
                            }
                            if (c >= rlen[r] && got[idx] != 0xFF80U) {
                                ++wrong_neginf;
                            }
                        } else if (got[idx] != kSentinel) {
                            ++corrupted_sentinel;
                        }
                    }
                }
                CHECK(differing_active == 0);
                CHECK(wrong_neginf == 0);
                CHECK(corrupted_sentinel == 0);
            }
        }
    }

    TEST_CASE("qsa_scan fp32 mode matches host FP64 reference on BFP8_B and BF16 keys") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t T = 1024U;
        constexpr float kSentinel = -77.25F;
        const std::uint32_t kSentinelBits = std::bit_cast<std::uint32_t>(kSentinel);

        const auto q_host = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 303U, 1.0F);
        const auto k_host = make_random_floats(std::size_t{T} * kQsaScanDim, 404U, 1.0F);
        const Tensor ix_q =
            upload_tile(dev, q_host, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        const std::vector<float> q_dequant = read_tile_as_fp32(ix_q);

        struct Fp32Case {
            std::uint32_t kv_start;
            std::uint32_t kv_len;
            float weight;
            std::optional<std::uint32_t> m_live;
        };
        const std::vector<Fp32Case> cases = {
            {0U, 512U, QsaScanConfig{}.head_weight, std::nullopt},
            {64U, 913U, 0.1372941F, 4U},  // non-BF16-exact float weight + live4 fast SFPI path
            {33U, 400U, 0.0883883476F, 1U},
        };

        for (const DataType kdt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            const Tensor keys = upload_tile(dev, k_host, ttnn::Shape({1, 1, T, kQsaScanDim}), kdt);
            const std::vector<float> k_dequant = read_tile_as_fp32(keys);

            // Stock ttnn::matmul (HiFi4, fp32_dest_acc_en=true, math_approx_mode=false) reference for Q @ K^T.
            const ttnn::WormholeComputeKernelConfig hifi4_cfg{
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .math_approx_mode = false,
                .fp32_dest_acc_en = true,
                .packer_l1_acc = false,
                .dst_full_sync_en = false};
            const Tensor mm_out = ttnn::matmul(
                ix_q, keys, false, true, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, hifi4_cfg);
            const std::vector<float> mm_dots = read_tile_as_fp32(mm_out);

            for (const auto& fc : cases) {
                CAPTURE(kdt);
                CAPTURE(fc.kv_start);
                CAPTURE(fc.kv_len);
                CAPTURE(fc.weight);

                std::vector<std::uint32_t> rlen(kQsaScanRows, 0U);
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    if (r % 6U == 5U) {
                        rlen[r] = 0U;
                    } else {
                        const std::uint32_t span = fc.kv_len - fc.kv_start;
                        rlen[r] = fc.kv_start + ((r * 73U + 19U) % (span + 1U));
                    }
                }
                rlen[0] = fc.kv_len;  // ensure row 0 has many finite scores

                const Tensor kv_start_t = upload_u32_rm(dev, {fc.kv_start}, ttnn::Shape({1, 1}));
                const Tensor kv_len_t = upload_u32_rm(dev, {fc.kv_len}, ttnn::Shape({1, 1}));
                const Tensor row_len_t = upload_u32_rm(dev, rlen, ttnn::Shape({kQsaScanRows}));
                const std::optional<Tensor> live_t =
                    fc.m_live.has_value() ? std::optional<Tensor>(upload_u32_rm(dev, {*fc.m_live}, ttnn::Shape({1})))
                                          : std::nullopt;
                const std::uint32_t write_rows =
                    (fc.m_live.has_value() && *fc.m_live >= 1U && *fc.m_live <= 4U) ? *fc.m_live : kQsaScanRows;

                Tensor got_t = alloc_scores_sentinel_fp32(dev, T, kSentinel);
                QsaScanConfig cfg;
                cfg.fp32_scores = true;
                cfg.head_weight = fc.weight;
                qsa_scan(ix_q, keys, kv_start_t, kv_len_t, row_len_t, got_t, cfg, live_t);

                const std::vector<float> got = got_t.to_vector<float>();
                REQUIRE(got.size() == std::size_t{kQsaScanRows} * T);

                const std::uint32_t col_begin = (fc.kv_start / 32U) * 32U;
                const std::uint32_t col_end = std::min(((fc.kv_len + 31U) / 32U) * 32U, T);
                const std::vector<double> ref = host_fp64_qsa_scan(
                    q_dequant, k_dequant, T, col_begin, col_end, rlen, write_rows, fc.weight, kSentinel);

                double max_abs_fp64 = 0.0;
                double diff_sq_fp64 = 0.0;
                double ref_sq_fp64 = 0.0;
                double max_abs_mm = 0.0;
                double diff_sq_mm = 0.0;
                double ref_sq_mm = 0.0;
                std::size_t wrong_neginf = 0;
                std::size_t corrupted_sentinel = 0;
                std::size_t non_finite = 0;
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    for (std::uint32_t c = 0; c < T; ++c) {
                        const std::size_t idx = std::size_t{r} * T + c;
                        const std::uint32_t bits = std::bit_cast<std::uint32_t>(got[idx]);
                        if (r < write_rows && c >= col_begin && c < col_end) {
                            if (c >= rlen[r]) {
                                if (bits != 0xFF800000U) {
                                    ++wrong_neginf;
                                }
                            } else {
                                if (!std::isfinite(got[idx])) {
                                    ++non_finite;
                                } else {
                                    const double gv = static_cast<double>(got[idx]);
                                    const double d64 = gv - ref[idx];
                                    max_abs_fp64 = std::max(max_abs_fp64, std::abs(d64));
                                    diff_sq_fp64 += d64 * d64;
                                    ref_sq_fp64 += ref[idx] * ref[idx];

                                    double mm_sum = 0.0;
                                    for (std::uint32_t h = 0; h < kQsaScanHeads; ++h) {
                                        const double hdot =
                                            static_cast<double>(mm_dots[(std::size_t{h} * kQsaScanRows + r) * T + c]);
                                        if (hdot > 0.0) {
                                            mm_sum += hdot;
                                        }
                                    }
                                    const double mm_ref = mm_sum * static_cast<double>(fc.weight);
                                    const double dmm = gv - mm_ref;
                                    max_abs_mm = std::max(max_abs_mm, std::abs(dmm));
                                    diff_sq_mm += dmm * dmm;
                                    ref_sq_mm += mm_ref * mm_ref;
                                }
                            }
                        } else {
                            if (bits != kSentinelBits) {
                                ++corrupted_sentinel;
                            }
                        }
                    }
                }
                const double rel_l2_fp64 = (ref_sq_fp64 > 0.0) ? std::sqrt(diff_sq_fp64 / ref_sq_fp64) : 0.0;
                const double rel_l2_mm = (ref_sq_mm > 0.0) ? std::sqrt(diff_sq_mm / ref_sq_mm) : 0.0;
                CHECK(non_finite == 0);
                CHECK(wrong_neginf == 0);
                CHECK(corrupted_sentinel == 0);
                CHECK(max_abs_fp64 <= 5e-3);
                CHECK(rel_l2_fp64 < 5e-4);
                CHECK(max_abs_mm <= 1e-5);
                CHECK(rel_l2_mm < 1e-6);
            }
        }
    }

    TEST_CASE("qsa_scan fp32 multi-batch streaming matches host FP64 and matmul reference on BFP8_B and BF16 keys") {
        auto& dev = ttiom::test::dense::device();
        // T = 36864 (1152 tiles), span [floor32(37)=1, ceil32(36813)=1151) -> 1150 tiles across 110 cores:
        // cores 0..49 get 11 tiles (4 + 4 + 3) and cores 50..109 get 10 tiles (4 + 4 + 2), exercising
        // FP32 B = 4 multi-batch streaming, CB_K/CB_ACC double-buffer wrap-around, and mid-batch masking.
        constexpr std::uint32_t T = 36864U;
        constexpr std::uint32_t kKvStart = 37U;
        constexpr std::uint32_t kKvLen = 36813U;
        constexpr float kSentinel = -77.25F;
        const std::uint32_t kSentinelBits = std::bit_cast<std::uint32_t>(kSentinel);

        const auto q_host = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 1303U, 1.0F);
        const auto k_host = make_random_floats(std::size_t{T} * kQsaScanDim, 1404U, 1.0F);
        const Tensor ix_q =
            upload_tile(dev, q_host, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        const std::vector<float> q_dequant = read_tile_as_fp32(ix_q);

        // Per-row lengths hitting mid-batch masking (t=0 unmasked, t=1 partial, t>=2 full -inf) in
        // batch 0 [32, 160), batch 1 [160, 288), and tail batch 2 [288, 384) on core 0 plus later cores.
        std::vector<std::uint32_t> rlen(kQsaScanRows, 0U);
        rlen[0] = kKvLen;  // full span + partial last tile
        rlen[1] = 77U;     // core 0 batch 0: t=0 unmasked, t=1 partial, t=2..3 full -inf
        rlen[2] = 209U;    // core 0 batch 1: t=0 unmasked, t=1 partial, t=2..3 full -inf
        rlen[3] = 329U;    // core 0 tail batch 2 (n=3): t=0 unmasked, t=1 partial, t=2 full -inf
        rlen[4] = 0U;      // all batches masked
        for (std::uint32_t r = 5U; r < kQsaScanRows; ++r) {
            if (r % 6U == 0U) {
                rlen[r] = 0U;
            } else if (r % 5U == 0U) {
                rlen[r] = kKvLen;
            } else {
                rlen[r] = kKvStart + ((r * 2111U + 23U) % (kKvLen - kKvStart + 1U));
            }
        }

        const Tensor kv_start_t = upload_u32_rm(dev, {kKvStart}, ttnn::Shape({1, 1}));
        const Tensor kv_len_t = upload_u32_rm(dev, {kKvLen}, ttnn::Shape({1, 1}));
        const Tensor row_len_t = upload_u32_rm(dev, rlen, ttnn::Shape({kQsaScanRows}));
        const Tensor live4_t = upload_u32_rm(dev, {4U}, ttnn::Shape({1}));

        const std::uint32_t col_begin = (kKvStart / 32U) * 32U;
        const std::uint32_t col_end = std::min(((kKvLen + 31U) / 32U) * 32U, T);

        const ttnn::WormholeComputeKernelConfig hifi4_cfg{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .math_approx_mode = false,
            .fp32_dest_acc_en = true,
            .packer_l1_acc = false,
            .dst_full_sync_en = false};

        struct MultiFp32Mode {
            bool live4;
            float weight;
        };
        const std::vector<MultiFp32Mode> modes = {
            {true, 0.1372941F},                    // relu_sum4_live4 + non-BF16-exact float weight
            {false, QsaScanConfig{}.head_weight},  // relu_sum4_all (all 32 rows)
        };

        for (const DataType kdt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            const Tensor keys = upload_tile(dev, k_host, ttnn::Shape({1, 1, T, kQsaScanDim}), kdt);
            const std::vector<float> k_dequant = read_tile_as_fp32(keys);

            const Tensor mm_out = ttnn::matmul(
                ix_q, keys, false, true, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, hifi4_cfg);
            const std::vector<float> mm_dots = read_tile_as_fp32(mm_out);

            for (const auto& md : modes) {
                CAPTURE(kdt);
                CAPTURE(md.live4);
                CAPTURE(md.weight);
                const std::uint32_t write_rows = md.live4 ? 4U : kQsaScanRows;

                Tensor got_t = alloc_scores_sentinel_fp32(dev, T, kSentinel);
                QsaScanConfig cfg;
                cfg.fp32_scores = true;
                cfg.head_weight = md.weight;
                qsa_scan(
                    ix_q,
                    keys,
                    kv_start_t,
                    kv_len_t,
                    row_len_t,
                    got_t,
                    cfg,
                    md.live4 ? std::optional<Tensor>(live4_t) : std::nullopt);
                const std::vector<float> got = got_t.to_vector<float>();
                REQUIRE(got.size() == std::size_t{kQsaScanRows} * T);

                const std::vector<double> ref = host_fp64_qsa_scan(
                    q_dequant, k_dequant, T, col_begin, col_end, rlen, write_rows, md.weight, kSentinel);

                double max_abs_fp64 = 0.0;
                double diff_sq_fp64 = 0.0;
                double ref_sq_fp64 = 0.0;
                double max_abs_mm = 0.0;
                double diff_sq_mm = 0.0;
                double ref_sq_mm = 0.0;
                std::size_t wrong_neginf = 0;
                std::size_t corrupted_sentinel = 0;
                std::size_t non_finite = 0;
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    for (std::uint32_t c = 0; c < T; ++c) {
                        const std::size_t idx = std::size_t{r} * T + c;
                        const std::uint32_t bits = std::bit_cast<std::uint32_t>(got[idx]);
                        if (r < write_rows && c >= col_begin && c < col_end) {
                            if (c >= rlen[r]) {
                                if (bits != 0xFF800000U) {
                                    ++wrong_neginf;
                                }
                            } else if (!std::isfinite(got[idx])) {
                                ++non_finite;
                            } else {
                                const double gv = static_cast<double>(got[idx]);
                                const double d64 = gv - ref[idx];
                                max_abs_fp64 = std::max(max_abs_fp64, std::abs(d64));
                                diff_sq_fp64 += d64 * d64;
                                ref_sq_fp64 += ref[idx] * ref[idx];

                                double mm_sum = 0.0;
                                for (std::uint32_t h = 0; h < kQsaScanHeads; ++h) {
                                    const double hdot =
                                        static_cast<double>(mm_dots[(std::size_t{h} * kQsaScanRows + r) * T + c]);
                                    if (hdot > 0.0) {
                                        mm_sum += hdot;
                                    }
                                }
                                const double mm_ref = mm_sum * static_cast<double>(md.weight);
                                const double dmm = gv - mm_ref;
                                max_abs_mm = std::max(max_abs_mm, std::abs(dmm));
                                diff_sq_mm += dmm * dmm;
                                ref_sq_mm += mm_ref * mm_ref;
                            }
                        } else if (bits != kSentinelBits) {
                            ++corrupted_sentinel;
                        }
                    }
                }
                const double rel_l2_fp64 = (ref_sq_fp64 > 0.0) ? std::sqrt(diff_sq_fp64 / ref_sq_fp64) : 0.0;
                const double rel_l2_mm = (ref_sq_mm > 0.0) ? std::sqrt(diff_sq_mm / ref_sq_mm) : 0.0;
                CHECK(non_finite == 0);
                CHECK(wrong_neginf == 0);
                CHECK(corrupted_sentinel == 0);
                CHECK(max_abs_fp64 <= 5e-3);
                CHECK(rel_l2_fp64 < 5e-4);
                CHECK(max_abs_mm <= 1e-5);
                CHECK(rel_l2_mm < 1e-6);
            }
        }
    }

    TEST_CASE("qsa_scan live_rows_table, early exits, clamping, multi-Session, and Verify Windows") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t T = 1024U;
        constexpr std::uint16_t kSentinelBf16 = 0xC29A;  // -77.0 BF16
        constexpr float kSentinelFp32 = -77.25F;
        const std::uint32_t kSentinelFp32Bits = std::bit_cast<std::uint32_t>(kSentinelFp32);

        const auto q_clean = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 505U, 1.0F);
        const auto k_host = make_random_floats(std::size_t{T} * kQsaScanDim, 606U, 1.0F);
        const Tensor ix_q_clean =
            upload_tile(dev, q_clean, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        const Tensor keys_bfp8 = upload_tile(dev, k_host, ttnn::Shape({1, 1, T, kQsaScanDim}), DataType::BFLOAT8_B);

        auto poison_q_rows = [&](std::uint32_t from_row) {
            std::vector<float> v = q_clean;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            for (std::uint32_t h = 0; h < kQsaScanHeads; ++h) {
                for (std::uint32_t r = from_row; r < kQsaScanRows; ++r) {
                    for (std::uint32_t d = 0; d < kQsaScanDim; ++d) {
                        v[(std::size_t{h} * kQsaScanRows + r) * kQsaScanDim + d] = ((r + d) % 2U == 0U) ? qnan : 1e30F;
                    }
                }
            }
            return upload_tile(dev, v, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        };

        // 1. Multi-Session batch (4 distinct sessions with non-zero kv_start and padded row_kv_len == 0)
        //    + Verify Window rows 0..3 with contiguous positions crossing a 32-key tile boundary.
        constexpr std::uint32_t kKvStart = 96U;
        constexpr std::uint32_t kKvLen = 789U;
        std::vector<std::uint32_t> rlen(kQsaScanRows, 0U);
        rlen[0] = 254U;  // Verify Window rows 0..3 straddling tile boundary 256
        rlen[1] = 255U;
        rlen[2] = 256U;
        rlen[3] = 257U;
        rlen[4] = 0U;    // padded row
        rlen[5] = 412U;  // Session 1
        rlen[6] = 413U;
        rlen[7] = 0U;
        rlen[8] = 631U;   // Session 2
        rlen[12] = 789U;  // Session 3 (max)
        rlen[15] = 100U;  // partially inside first active tile
        rlen[20] = 0U;
        rlen[31] = 512U;

        const Tensor kv_start_t = upload_u32_rm(dev, {kKvStart}, ttnn::Shape({1, 1}));
        const Tensor kv_len_t = upload_u32_rm(dev, {kKvLen}, ttnn::Shape({1, 1}));
        const Tensor row_len_t = upload_u32_rm(dev, rlen, ttnn::Shape({kQsaScanRows}));
        const Tensor ref_t = run_indexer_score_dsa_ref(
            dev, ix_q_clean, keys_bfp8, kv_start_t, kv_len_t, row_len_t, T, QsaScanConfig{}.head_weight);
        const auto want_bf16 = read_rm_bf16_bits(ref_t);

        const std::uint32_t col_begin = (kKvStart / 32U) * 32U;
        const std::uint32_t col_end = std::min(((kKvLen + 31U) / 32U) * 32U, T);

        // 1a. M_live = 1, 2, 3, 4: writes ONLY rows 0..M_live-1 (bitwise equal to indexer_score_dsa),
        //     leaves rows M_live..31 and out-of-span columns untouched, and ignores poisoned padded Q rows.
        for (const std::uint32_t m : {1U, 2U, 3U, 4U}) {
            CAPTURE(m);
            const Tensor q_poisoned = poison_q_rows(m);
            const Tensor live_t = upload_u32_rm(dev, {m}, ttnn::Shape({1}));
            Tensor got_t = alloc_scores_sentinel_bf16(dev, T, kSentinelBf16);
            qsa_scan(q_poisoned, keys_bfp8, kv_start_t, kv_len_t, row_len_t, got_t, {}, live_t);
            const auto got = read_rm_bf16_bits(got_t);
            std::size_t diff_active = 0;
            std::size_t corrupted_sentinel = 0;
            for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                for (std::uint32_t c = 0; c < T; ++c) {
                    const std::size_t idx = std::size_t{r} * T + c;
                    if (r < m && c >= col_begin && c < col_end) {
                        if (got[idx] != want_bf16[idx]) {
                            ++diff_active;
                        }
                    } else if (got[idx] != kSentinelBf16) {
                        ++corrupted_sentinel;
                    }
                }
            }
            CHECK(diff_active == 0);
            CHECK(corrupted_sentinel == 0);
        }

        // 1b. M_live = 5, 16, 32 and std::nullopt: writes ALL 32 rows bitwise equal to indexer_score_dsa
        //     (including 0xFF80 for row_kv_len[r] == 0), leaving out-of-span columns untouched.
        for (const std::optional<std::uint32_t> m_opt :
             {std::optional<std::uint32_t>{5U},
              std::optional<std::uint32_t>{16U},
              std::optional<std::uint32_t>{32U},
              std::optional<std::uint32_t>{std::nullopt}}) {
            CAPTURE(m_opt.value_or(999U));
            const std::optional<Tensor> live_t =
                m_opt.has_value() ? std::optional<Tensor>(upload_u32_rm(dev, {*m_opt}, ttnn::Shape({1})))
                                  : std::nullopt;
            Tensor got_t = alloc_scores_sentinel_bf16(dev, T, kSentinelBf16);
            qsa_scan(ix_q_clean, keys_bfp8, kv_start_t, kv_len_t, row_len_t, got_t, {}, live_t);
            const auto got = read_rm_bf16_bits(got_t);
            std::size_t diff_active = 0;
            std::size_t corrupted_sentinel = 0;
            std::size_t zero_row_not_neginf = 0;
            for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                for (std::uint32_t c = 0; c < T; ++c) {
                    const std::size_t idx = std::size_t{r} * T + c;
                    if (c >= col_begin && c < col_end) {
                        if (got[idx] != want_bf16[idx]) {
                            ++diff_active;
                        }
                        if (rlen[r] == 0U && got[idx] != 0xFF80U) {
                            ++zero_row_not_neginf;
                        }
                    } else if (got[idx] != kSentinelBf16) {
                        ++corrupted_sentinel;
                    }
                }
            }
            CHECK(diff_active == 0);
            CHECK(zero_row_not_neginf == 0);
            CHECK(corrupted_sentinel == 0);
        }

        // 2. Early-exit contract: M_live == 0, kv_len == 0, kv_len == kv_start, kv_len < kv_start, kv_start >= T
        //    leave scores_out completely untouched (both BF16 and FP32).
        struct EarlyCase {
            std::uint32_t ks;
            std::uint32_t kl;
            std::optional<std::uint32_t> m_live;
        };
        const std::vector<EarlyCase> early_cases = {
            {0U, 512U, 0U},              // M_live == 0
            {0U, 0U, 4U},                // kv_len == 0 (all-visible shortcut)
            {256U, 256U, std::nullopt},  // kv_len == kv_start
            {512U, 128U, 1U},            // kv_len < kv_start
            {T, T + 64U, 2U},            // kv_start >= T
        };
        for (const bool fp32 : {false, true}) {
            for (const auto& ec : early_cases) {
                CAPTURE(fp32);
                CAPTURE(ec.ks);
                CAPTURE(ec.kl);
                const Tensor ks_t = upload_u32_rm(dev, {ec.ks}, ttnn::Shape({1, 1}));
                const Tensor kl_t = upload_u32_rm(dev, {ec.kl}, ttnn::Shape({1, 1}));
                const std::optional<Tensor> live_t =
                    ec.m_live.has_value() ? std::optional<Tensor>(upload_u32_rm(dev, {*ec.m_live}, ttnn::Shape({1, 1})))
                                          : std::nullopt;
                QsaScanConfig cfg;
                cfg.fp32_scores = fp32;
                if (fp32) {
                    Tensor out_t = alloc_scores_sentinel_fp32(dev, T, kSentinelFp32);
                    qsa_scan(ix_q_clean, keys_bfp8, ks_t, kl_t, row_len_t, out_t, cfg, live_t);
                    const auto got = out_t.to_vector<float>();
                    std::size_t touched = 0;
                    for (const float v : got) {
                        if (std::bit_cast<std::uint32_t>(v) != kSentinelFp32Bits) {
                            ++touched;
                        }
                    }
                    CHECK(touched == 0);
                } else {
                    Tensor out_t = alloc_scores_sentinel_bf16(dev, T, kSentinelBf16);
                    qsa_scan(ix_q_clean, keys_bfp8, ks_t, kl_t, row_len_t, out_t, cfg, live_t);
                    const auto got = read_rm_bf16_bits(out_t);
                    std::size_t touched = 0;
                    for (const std::uint16_t v : got) {
                        if (v != kSentinelBf16) {
                            ++touched;
                        }
                    }
                    CHECK(touched == 0);
                }
            }
        }

        // 3. kv_len > T (including UINT32_MAX) clamps safely to T without NoC OOB and matches host FP64.
        {
            constexpr std::uint32_t kSmallT = 256U;  // also tests program cache reuse across distinct T!
            const auto k_small = make_random_floats(std::size_t{kSmallT} * kQsaScanDim, 707U, 1.0F);
            const Tensor keys_small =
                upload_tile(dev, k_small, ttnn::Shape({1, 1, kSmallT, kQsaScanDim}), DataType::BFLOAT8_B);
            const std::vector<float> q_deq = read_tile_as_fp32(ix_q_clean);
            const std::vector<float> k_deq = read_tile_as_fp32(keys_small);

            std::vector<std::uint32_t> rlen_small(kQsaScanRows, kSmallT);
            rlen_small[0] = kSmallT + 100U;
            rlen_small[1] = 200U;
            const Tensor ks_t = upload_u32_rm(dev, {64U}, ttnn::Shape({1, 1}));
            const Tensor kl_t = upload_u32_rm(dev, {std::numeric_limits<std::uint32_t>::max()}, ttnn::Shape({1, 1}));
            const Tensor rl_t = upload_u32_rm(dev, rlen_small, ttnn::Shape({kQsaScanRows}));
            const Tensor live_t = upload_u32_rm(dev, {2U}, ttnn::Shape({1}));

            Tensor out_t = alloc_scores_sentinel_fp32(dev, kSmallT, kSentinelFp32);
            qsa_scan(ix_q_clean, keys_small, ks_t, kl_t, rl_t, out_t, QsaScanConfig{.fp32_scores = true}, live_t);
            const auto got = out_t.to_vector<float>();
            const auto ref = host_fp64_qsa_scan(
                q_deq, k_deq, kSmallT, 64U, kSmallT, rlen_small, 2U, QsaScanConfig{}.head_weight, kSentinelFp32);

            double max_abs = 0.0;
            std::size_t wrong_neginf = 0;
            std::size_t corrupted = 0;
            for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                for (std::uint32_t c = 0; c < kSmallT; ++c) {
                    const std::size_t idx = std::size_t{r} * kSmallT + c;
                    const std::uint32_t bits = std::bit_cast<std::uint32_t>(got[idx]);
                    if (r < 2U && c >= 64U) {
                        if (c >= rlen_small[r]) {
                            if (bits != 0xFF800000U) {
                                ++wrong_neginf;
                            }
                        } else {
                            max_abs = std::max(max_abs, std::abs(static_cast<double>(got[idx]) - ref[idx]));
                        }
                    } else if (bits != kSentinelFp32Bits) {
                        ++corrupted;
                    }
                }
            }
            CHECK(wrong_neginf == 0);
            CHECK(corrupted == 0);
            CHECK(max_abs <= 5e-3);
        }
    }

    TEST_CASE("qsa_scan trace replay mutates all inputs accurately with zero DRAM allocation") {
        auto& dev = ttiom::test::dense::device();
        // T = 32768 (1024 tiles) lets trace replays transition across single-tile (idle cores),
        // multi-batch streaming (> 8 * 110 tiles), and zero-work early-exit steps in one captured trace.
        constexpr std::uint32_t T = 32768U;
        constexpr std::uint16_t kSentinelBf16 = 0xC29A;

        const auto q_a = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 801U, 1.0F);
        const auto q_b = make_random_floats(std::size_t{kQsaScanHeads} * kQsaScanRows * kQsaScanDim, 802U, 1.0F);
        const auto k_a = make_random_floats(std::size_t{T} * kQsaScanDim, 803U, 1.0F);
        const auto k_b = make_random_floats(std::size_t{T} * kQsaScanDim, 804U, 1.0F);

        const Tensor q_src_a =
            upload_tile(dev, q_a, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        const Tensor q_src_b =
            upload_tile(dev, q_b, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        const Tensor k_src_a = upload_tile(dev, k_a, ttnn::Shape({1, 1, T, kQsaScanDim}), DataType::BFLOAT8_B);
        const Tensor k_src_b = upload_tile(dev, k_b, ttnn::Shape({1, 1, T, kQsaScanDim}), DataType::BFLOAT8_B);

        // Live trace-bound buffers.
        Tensor tr_q =
            upload_tile(dev, q_a, ttnn::Shape({1, kQsaScanHeads, kQsaScanRows, kQsaScanDim}), DataType::BFLOAT16);
        Tensor tr_k = upload_tile(dev, k_a, ttnn::Shape({1, 1, T, kQsaScanDim}), DataType::BFLOAT8_B);
        Tensor tr_ks = upload_u32_rm(dev, {0U}, ttnn::Shape({1, 1}));
        Tensor tr_kl = upload_u32_rm(dev, {256U}, ttnn::Shape({1, 1}));
        Tensor tr_rl = upload_u32_rm(dev, std::vector<std::uint32_t>(kQsaScanRows, 256U), ttnn::Shape({kQsaScanRows}));
        Tensor tr_live = upload_u32_rm(dev, {4U}, ttnn::Shape({1}));
        Tensor tr_out = alloc_scores_sentinel_bf16(dev, T, kSentinelBf16);
        const Tensor sentinel_src = alloc_scores_sentinel_bf16(dev, T, kSentinelBf16);

        // Warm up program cache and verify zero dynamic allocation on eager launch.
        qsa_scan(tr_q, tr_k, tr_ks, tr_kl, tr_rl, tr_out, {}, tr_live);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        ttiom::test::dense::expect_no_allocation(
            dev, [&]() { qsa_scan(tr_q, tr_k, tr_ks, tr_kl, tr_rl, tr_out, {}, tr_live); });
        const auto eager_peak = ttiom::test::dense::graph_peak(
            dev, [&]() { qsa_scan(tr_q, tr_k, tr_ks, tr_kl, tr_rl, tr_out, {}, tr_live); });
        CHECK(eager_peak.buffer_allocations == 0);

        struct ReplayStep {
            bool use_b;
            std::uint32_t kv_start;
            std::uint32_t kv_len;
            std::uint32_t m_live;
        };
        const std::vector<ReplayStep> steps = {
            {false, 0U, 256U, 1U},     // small 1-row, mostly idle cores
            {true, 37U, 32736U, 4U},   // multi-batch streaming (1022 tiles -> 9..10/core), Verify Window 4
            {false, 0U, 0U, 2U},       // kv_len == 0 early exit
            {true, 128U, 900U, 0U},    // M_live == 0 early exit
            {true, 64U, 32700U, 16U},  // multi-batch streaming, all 32 rows, partial tail
            {false, 192U, 405U, 3U},   // shrunk span back to single-tile, M_live = 3
        };

        // Pre-allocate all per-step staging tensors and references before trace capture.
        std::vector<Tensor> ks_srcs, kl_srcs, rl_srcs, lv_srcs;
        std::vector<std::vector<std::uint16_t>> refs;
        ks_srcs.reserve(steps.size());
        kl_srcs.reserve(steps.size());
        rl_srcs.reserve(steps.size());
        lv_srcs.reserve(steps.size());
        refs.reserve(steps.size());
        for (std::size_t si = 0; si < steps.size(); ++si) {
            const auto& st = steps[si];
            std::vector<std::uint32_t> rlen(kQsaScanRows, 0U);
            if (st.kv_len > st.kv_start) {
                const std::uint32_t span = st.kv_len - st.kv_start;
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    rlen[r] = (r % 5U == 4U)
                                  ? 0U
                                  : (st.kv_start + ((r * 41U + static_cast<std::uint32_t>(si) * 17U) % (span + 1U)));
                }
                rlen[0] = st.kv_len;
            }
            ks_srcs.push_back(upload_u32_rm(dev, {st.kv_start}, ttnn::Shape({1, 1})));
            kl_srcs.push_back(upload_u32_rm(dev, {st.kv_len}, ttnn::Shape({1, 1})));
            rl_srcs.push_back(upload_u32_rm(dev, rlen, ttnn::Shape({kQsaScanRows})));
            lv_srcs.push_back(upload_u32_rm(dev, {st.m_live}, ttnn::Shape({1})));
            if (st.m_live == 0U || st.kv_len <= st.kv_start) {
                refs.emplace_back();
            } else {
                const Tensor ref_t = run_indexer_score_dsa_ref(
                    dev,
                    st.use_b ? q_src_b : q_src_a,
                    st.use_b ? k_src_b : k_src_a,
                    ks_srcs.back(),
                    kl_srcs.back(),
                    rl_srcs.back(),
                    T,
                    QsaScanConfig{}.head_weight);
                refs.push_back(read_rm_bf16_bits(ref_t));
            }
        }

        // Capture trace ONCE.
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        qsa_scan(tr_q, tr_k, tr_ks, tr_kl, tr_rl, tr_out, {}, tr_live);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        for (std::size_t si = 0; si < steps.size(); ++si) {
            const auto& st = steps[si];
            CAPTURE(si);
            CAPTURE(st.use_b);
            CAPTURE(st.kv_start);
            CAPTURE(st.kv_len);
            CAPTURE(st.m_live);

            ttnn::copy(st.use_b ? q_src_b : q_src_a, tr_q);
            ttnn::copy(st.use_b ? k_src_b : k_src_a, tr_k);
            ttnn::copy(ks_srcs[si], tr_ks);
            ttnn::copy(kl_srcs[si], tr_kl);
            ttnn::copy(rl_srcs[si], tr_rl);
            ttnn::copy(lv_srcs[si], tr_live);
            ttnn::copy(sentinel_src, tr_out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            ttiom::test::dense::expect_no_allocation(
                dev, [&]() { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true); });

            const auto got = read_rm_bf16_bits(tr_out);
            const bool early = (st.m_live == 0U || st.kv_len <= st.kv_start);
            if (early) {
                std::size_t touched = 0;
                for (const std::uint16_t v : got) {
                    if (v != kSentinelBf16) {
                        ++touched;
                    }
                }
                CHECK(touched == 0);
            } else {
                const auto& want = refs[si];
                const std::uint32_t write_rows = (st.m_live <= 4U) ? st.m_live : kQsaScanRows;
                const std::uint32_t col_begin = (st.kv_start / 32U) * 32U;
                const std::uint32_t col_end = std::min(((st.kv_len + 31U) / 32U) * 32U, T);
                std::size_t diff_active = 0;
                std::size_t corrupted = 0;
                for (std::uint32_t r = 0; r < kQsaScanRows; ++r) {
                    for (std::uint32_t c = 0; c < T; ++c) {
                        const std::size_t idx = std::size_t{r} * T + c;
                        if (r < write_rows && c >= col_begin && c < col_end) {
                            if (got[idx] != want[idx]) {
                                ++diff_active;
                            }
                        } else if (got[idx] != kSentinelBf16) {
                            ++corrupted;
                        }
                    }
                }
                CHECK(diff_active == 0);
                CHECK(corrupted == 0);
            }
        }

        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE("qsa_scan negative validation throws invalid_argument naming the bad tensor") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t T = 256U;
        const MemoryConfig l1_mc(TensorMemoryLayout::INTERLEAVED, BufferType::L1);

        const Tensor ix_q = ttnn::zeros(ttnn::Shape({1, 4, 32, 128}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor keys = ttnn::zeros(ttnn::Shape({1, 1, T, 128}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const Tensor kv_start = upload_u32_rm(dev, {0U}, ttnn::Shape({1, 1}));
        const Tensor kv_len = upload_u32_rm(dev, {128U}, ttnn::Shape({1, 1}));
        const Tensor row_len = upload_u32_rm(dev, std::vector<std::uint32_t>(32U, 128U), ttnn::Shape({32}));
        const Tensor scores_bf16 =
            ttnn::zeros(ttnn::Shape({1, 1, 32, T}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor scores_fp32 =
            ttnn::zeros(ttnn::Shape({1, 1, 32, T}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor live_tbl = upload_u32_rm(dev, {1U}, ttnn::Shape({1}));

        auto expect_bad = [](const auto& fn, const char* expected_name) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument& e) {
                threw = true;
                CAPTURE(e.what());
                CAPTURE(expected_name);
                CHECK(std::string(e.what()).find(expected_name) != std::string::npos);
            }
            CHECK(threw);
        };

        // Invalid rank/shape and T % 32 != 0.
        const Tensor q_bad_shape =
            ttnn::zeros(ttnn::Shape({1, 2, 32, 128}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor k_bad_t =
            ttnn::zeros(ttnn::Shape({1, 1, 48, 128}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const Tensor k_bad_d =
            ttnn::zeros(ttnn::Shape({1, 1, T, 64}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const Tensor scalar_bad_vol = upload_u32_rm(dev, {0U, 1U}, ttnn::Shape({2}));
        const Tensor row_len_bad_shape = upload_u32_rm(dev, std::vector<std::uint32_t>(16U, 0U), ttnn::Shape({16}));
        const Tensor row_len_bad_rank = upload_u32_rm(dev, std::vector<std::uint32_t>(32U, 0U), ttnn::Shape({1, 32}));
        const Tensor out_bad_t =
            ttnn::zeros(ttnn::Shape({1, 1, 32, T + 32U}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        expect_bad([&]() { qsa_scan(q_bad_shape, keys, kv_start, kv_len, row_len, scores_bf16); }, "ix_q");
        expect_bad([&]() { qsa_scan(ix_q, k_bad_t, kv_start, kv_len, row_len, scores_bf16); }, "pooled_keys");
        expect_bad([&]() { qsa_scan(ix_q, k_bad_d, kv_start, kv_len, row_len, scores_bf16); }, "pooled_keys");
        expect_bad([&]() { qsa_scan(ix_q, keys, scalar_bad_vol, kv_len, row_len, scores_bf16); }, "kv_start");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, scalar_bad_vol, row_len, scores_bf16); }, "kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len_bad_shape, scores_bf16); }, "row_kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len_bad_rank, scores_bf16); }, "row_kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, out_bad_t); }, "scores_out");
        expect_bad(
            [&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16, {}, scalar_bad_vol); },
            "live_rows_table");

        // Dtype mismatches (including scores_out vs cfg.fp32_scores).
        const Tensor q_fp32 = ttnn::zeros(ttnn::Shape({1, 4, 32, 128}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor k_fp32 = ttnn::zeros(ttnn::Shape({1, 1, T, 128}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor scalar_bf16 =
            ttnn::zeros(ttnn::Shape({1, 1}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor row_bf16 = ttnn::zeros(ttnn::Shape({32}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        expect_bad([&]() { qsa_scan(q_fp32, keys, kv_start, kv_len, row_len, scores_bf16); }, "ix_q");
        expect_bad([&]() { qsa_scan(ix_q, k_fp32, kv_start, kv_len, row_len, scores_bf16); }, "pooled_keys");
        expect_bad([&]() { qsa_scan(ix_q, keys, scalar_bf16, kv_len, row_len, scores_bf16); }, "kv_start");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, scalar_bf16, row_len, scores_bf16); }, "kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_bf16, scores_bf16); }, "row_kv_len");
        expect_bad(
            [&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16, {}, scalar_bf16); },
            "live_rows_table");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_fp32); }, "scores_out");
        expect_bad(
            [&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16, QsaScanConfig{.fp32_scores = true}); },
            "scores_out");

        // Wrong layouts.
        const Tensor q_rm =
            ttnn::zeros(ttnn::Shape({1, 4, 32, 128}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor k_rm =
            ttnn::zeros(ttnn::Shape({1, 1, T, 128}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor u32_tile = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::UINT32, Layout::TILE, std::ref(dev));
        const Tensor out_tile =
            ttnn::zeros(ttnn::Shape({1, 1, 32, T}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        expect_bad([&]() { qsa_scan(q_rm, keys, kv_start, kv_len, row_len, scores_bf16); }, "ix_q");
        expect_bad([&]() { qsa_scan(ix_q, k_rm, kv_start, kv_len, row_len, scores_bf16); }, "pooled_keys");
        expect_bad([&]() { qsa_scan(ix_q, keys, u32_tile, kv_len, row_len, scores_bf16); }, "kv_start");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, u32_tile, row_len, scores_bf16); }, "kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, u32_tile, scores_bf16); }, "row_kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, out_tile); }, "scores_out");
        expect_bad(
            [&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16, {}, u32_tile); }, "live_rows_table");

        // Wrong memory configs (L1 instead of DRAM interleaved).
        const Tensor q_l1 =
            ttnn::zeros(ttnn::Shape({1, 4, 32, 128}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), l1_mc);
        const Tensor k_l1 =
            ttnn::zeros(ttnn::Shape({1, 1, T, 128}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev), l1_mc);
        const Tensor scalar_l1 =
            ttnn::zeros(ttnn::Shape({1, 1}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        const Tensor row_l1 = ttnn::zeros(ttnn::Shape({32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        const Tensor out_l1 =
            ttnn::zeros(ttnn::Shape({1, 1, 32, T}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        expect_bad([&]() { qsa_scan(q_l1, keys, kv_start, kv_len, row_len, scores_bf16); }, "ix_q");
        expect_bad([&]() { qsa_scan(ix_q, k_l1, kv_start, kv_len, row_len, scores_bf16); }, "pooled_keys");
        expect_bad([&]() { qsa_scan(ix_q, keys, scalar_l1, kv_len, row_len, scores_bf16); }, "kv_start");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, scalar_l1, row_len, scores_bf16); }, "kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_l1, scores_bf16); }, "row_kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, out_l1); }, "scores_out");
        expect_bad(
            [&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16, {}, scalar_l1); }, "live_rows_table");

        // Host (non-device / cross-device) tensors.
        expect_bad([&]() { qsa_scan(ix_q.cpu(), keys, kv_start, kv_len, row_len, scores_bf16); }, "ix_q");
        expect_bad([&]() { qsa_scan(ix_q, keys.cpu(), kv_start, kv_len, row_len, scores_bf16); }, "pooled_keys");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start.cpu(), kv_len, row_len, scores_bf16); }, "kv_start");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len.cpu(), row_len, scores_bf16); }, "kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len.cpu(), scores_bf16); }, "row_kv_len");
        expect_bad([&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16.cpu()); }, "scores_out");
        expect_bad(
            [&]() { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores_bf16, {}, live_tbl.cpu()); },
            "live_rows_table");

        // Aliasing scores_out with each input tensor via non-owning view at the same DRAM address.
        auto make_alias_with_spec = [](const Tensor& backing, const TensorSpec& spec) {
            const auto& buf = backing.device_storage().get_mesh_buffer();
            const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = buf.size()};
            auto view = tt::tt_metal::distributed::MeshBuffer::create(
                global, buf.device_local_config(), buf.device(), buf.address());
            return Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec));
        };
        expect_bad(
            [&]() {
                qsa_scan(ix_q, keys, kv_start, kv_len, row_len, make_alias_with_spec(ix_q, scores_bf16.tensor_spec()));
            },
            "ix_q");
        expect_bad(
            [&]() {
                qsa_scan(ix_q, keys, kv_start, kv_len, row_len, make_alias_with_spec(keys, scores_bf16.tensor_spec()));
            },
            "pooled_keys");
        expect_bad(
            [&]() {
                qsa_scan(
                    ix_q,
                    keys,
                    make_alias_with_spec(scores_bf16, kv_start.tensor_spec()),
                    kv_len,
                    row_len,
                    scores_bf16);
            },
            "kv_start");
        expect_bad(
            [&]() {
                qsa_scan(
                    ix_q,
                    keys,
                    kv_start,
                    make_alias_with_spec(scores_bf16, kv_len.tensor_spec()),
                    row_len,
                    scores_bf16);
            },
            "kv_len");
        expect_bad(
            [&]() {
                qsa_scan(
                    ix_q,
                    keys,
                    kv_start,
                    kv_len,
                    make_alias_with_spec(scores_bf16, row_len.tensor_spec()),
                    scores_bf16);
            },
            "row_kv_len");
        expect_bad(
            [&]() {
                qsa_scan(
                    ix_q,
                    keys,
                    kv_start,
                    kv_len,
                    row_len,
                    scores_bf16,
                    {},
                    make_alias_with_spec(scores_bf16, live_tbl.tensor_spec()));
            },
            "live_rows_table");
    }
}
