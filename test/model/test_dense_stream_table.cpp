// SPDX-License-Identifier: Apache-2.0

// Host tests for the Qwen4 dense-stream tuning table and lookup (015-QW4-PERF/WEIGHTS/STREAM-TUNE).

#include <doctest/doctest.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "model/dense/dense_stream_table.hpp"
#include "ttiom/ops/dense_stream.hpp"

using namespace ttiom::models::qwen4;
using namespace ttiom::ops;

namespace {

// Representative Blackhole P150a 11x10 compute grid, 8 DRAM banks and 8 DRAM-optimal NOC_0 workers.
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

constexpr DenseStreamTopology kTopology{8, 11, 10};

ttnn::DataType weight_dtype(WeightFormat format) {
    switch (format) {
        case WeightFormat::Bf16: return ttnn::DataType::BFLOAT16;
        case WeightFormat::Bfp8B: return ttnn::DataType::BFLOAT8_B;
        case WeightFormat::Bfp4B: return ttnn::DataType::BFLOAT4_B;
        case WeightFormat::Q8Code: return ttnn::DataType::BFLOAT8_B;
    }
    return ttnn::DataType::BFLOAT16;
}

DenseStreamKey key(
    std::uint32_t k,
    std::uint32_t n,
    ttnn::DataType x_dt,
    ttnn::DataType out_dt,
    WeightFormat format = WeightFormat::Bf16,
    std::uint32_t legacy_k_block = 2,
    bool l1_input = false,
    bool l1_output = false,
    DenseStreamRowRegime regime = DenseStreamRowRegime::Decode,
    std::uint32_t rows = 1) {
    DenseStreamKey key;
    key.topology = kTopology;
    key.k = k;
    key.n = n;
    key.row_regime = regime;
    key.rows = rows;
    key.io = DenseStreamIo{.l1_input = l1_input, .l1_output = l1_output};
    key.weight_format = format;
    key.x_dtype = x_dt;
    key.out_dtype = out_dt;
    key.fidelity = tt::tt_metal::MathFidelity::HiFi4;
    key.legacy_k_block = legacy_k_block;
    return key;
}

std::vector<DenseStreamKey> decode_keys() {
    constexpr auto bf16 = ttnn::DataType::BFLOAT16;
    constexpr auto fp32 = ttnn::DataType::FLOAT32;
    return {
        // Wide sites: GR up, QSA q DRAM/L1, GDN qkv BFP8_b L1, PLE key.
        key(256, 8192, fp32, fp32, WeightFormat::Bf16, 2, false),
        key(256, 8192, fp32, fp32, WeightFormat::Bfp8B, 2, false),
        key(2048, 8192, fp32, fp32, WeightFormat::Bf16, 2, false),
        key(2048, 8192, fp32, fp32, WeightFormat::Bf16, 2, true),
        key(2048, 8192, bf16, bf16, WeightFormat::Bfp8B, 2, true),
        key(2048, 8192, bf16, fp32, WeightFormat::Bf16, 2, false),
        // Narrower 2048x2048 sites: PLE value (bf16 -> fp32) and Drafter (fp32 -> fp32), DRAM/L1, BF16/BFP8_b.
        key(2048, 2048, bf16, fp32, WeightFormat::Bf16, 2, false),
        key(2048, 2048, bf16, fp32, WeightFormat::Bf16, 2, true),
        key(2048, 2048, bf16, fp32, WeightFormat::Bfp8B, 2, false),
        key(2048, 2048, bf16, fp32, WeightFormat::Bfp8B, 2, true),
        key(2048, 2048, fp32, fp32, WeightFormat::Bf16, 2, false),
        key(2048, 2048, fp32, fp32, WeightFormat::Bf16, 2, true),
        key(2048, 2048, fp32, fp32, WeightFormat::Bfp8B, 2, false),
        key(2048, 2048, fp32, fp32, WeightFormat::Bfp8B, 2, true),
    };
}

void check_choice(
    const DenseStreamDeviceInfo& dev,
    const DenseStreamKey& key,
    const DenseStreamChoice& choice,
    std::uint32_t plan_rows) {
    const auto w_dt = weight_dtype(key.weight_format);
    CHECK(choice.config.weight_format == key.weight_format);
    CHECK(dense_stream_supported(choice.config, key.x_dtype, w_dt, key.out_dtype, plan_rows));
    const DenseStreamPlan replanned =
        plan_dense_stream(key.k, key.n, dev, choice.config, key.x_dtype, w_dt, key.out_dtype, plan_rows);
    CHECK(choice.plan.k == replanned.k);
    CHECK(choice.plan.n == replanned.n);
    CHECK(choice.plan.kt == replanned.kt);
    CHECK(choice.plan.nt == replanned.nt);
    CHECK(choice.plan.banks == replanned.banks);
    CHECK(choice.plan.nt_per_bank == replanned.nt_per_bank);
    CHECK(choice.plan.n_padded == replanned.n_padded);
    CHECK(choice.plan.total_cores == replanned.total_cores);
    CHECK(choice.plan.m_live == replanned.m_live);
    CHECK(choice.plan.rows == replanned.rows);
    CHECK(choice.plan.row_mode == replanned.row_mode);
    CHECK(choice.plan.scratch_bytes == replanned.scratch_bytes);
    CHECK(choice.plan.weight_format == key.weight_format);
    if (plan_rows <= 32U) {
        CHECK(choice.config.m_live == plan_rows);
        CHECK(choice.plan.m_live == plan_rows);
        CHECK(choice.config.accum_k_block == choice.plan.accum_k_block);
        // Published reader settings are pinned in the table (blk_k 32, or 8 for K = 256; ring_depth 4).
        CHECK(choice.config.blk_k == (key.k == 256U ? 8U : 32U));
        CHECK(choice.config.ring_depth == 4U);
        CHECK(choice.plan.blk_k == choice.config.blk_k);
        CHECK(choice.plan.ring_depth == choice.config.ring_depth);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("lookup validates every representative wide and narrow entry and its paired prefill route") {
        const auto dev = p150a_device();
        const auto keys = decode_keys();
        REQUIRE(keys.size() >= 14);
        for (const DenseStreamKey& k : keys) {
            CAPTURE(k.k);
            CAPTURE(k.n);
            CAPTURE(k.io.l1_input);
            CAPTURE(static_cast<int>(k.weight_format));
            CAPTURE(static_cast<int>(k.x_dtype));
            CAPTURE(static_cast<int>(k.out_dtype));
            const auto res = dense_stream_lookup(dev, k);
            REQUIRE(res.has_value());
            REQUIRE((res->exact.has_value() || res->reordered.has_value()));

            const DenseStreamChoice& decode = res->exact ? *res->exact : *res->reordered;
            check_choice(dev, k, decode, k.rows);
            if (res->exact) {
                CHECK(res->exact->k_order == ttiom::dense::KOrder::Standard);
                CHECK(res->exact->config.accum_k_block == k.legacy_k_block);
            }
            if (res->reordered) {
                CHECK(res->reordered->k_order == ttiom::dense::KOrder::Reordered);
                check_choice(dev, k, *res->reordered, k.rows);
                CHECK(res->reordered->plan.kt == decode.plan.kt);
                CHECK(res->reordered->plan.nt == decode.plan.nt);
                CHECK(res->reordered->plan.banks == decode.plan.banks);
                CHECK(res->reordered->plan.nt_per_bank == decode.plan.nt_per_bank);
                CHECK(res->reordered->plan.n_padded == decode.plan.n_padded);
            }

            // Paired prefill route: Chunk rows, DRAM I/O, same packed layout and transient size.
            const DenseStreamPlan& prefill = res->prefill.plan;
            CHECK(res->prefill.k_order == ttiom::dense::KOrder::Standard);
            CHECK(prefill.row_mode == DenseStreamRowMode::Chunk);
            CHECK(prefill.rows == 2048U);
            CHECK(prefill.kt == decode.plan.kt);
            CHECK(prefill.nt == decode.plan.nt);
            CHECK(prefill.banks == decode.plan.banks);
            CHECK(prefill.nt_per_bank == decode.plan.nt_per_bank);
            CHECK(prefill.n_padded == decode.plan.n_padded);
            CHECK(res->prefill.config.accum_k_block == 0U);
            CHECK(res->prefill.config.split_k == 1U);
            CHECK(res->prefill.config.layout == DenseStreamLayout::BankLocalNMajor);
            const std::uint64_t w_tile = k.weight_format == WeightFormat::Bfp8B ? 1088ULL : 2048ULL;
            CHECK(prefill.scratch_bytes == std::uint64_t{prefill.kt} * prefill.nt * w_tile);

            DenseStreamKey pkey = k;
            pkey.row_regime = DenseStreamRowRegime::Prefill;
            pkey.rows = 2048;
            pkey.io = DenseStreamIo{};
            const auto pres = dense_stream_lookup(dev, pkey);
            REQUIRE(pres.has_value());
            REQUIRE(pres->exact.has_value());
            CHECK_FALSE(pres->reordered.has_value());
            CHECK(pres->exact->k_order == ttiom::dense::KOrder::Standard);
            CHECK(pres->exact->plan.row_mode == DenseStreamRowMode::Chunk);
            CHECK(pres->exact->plan.kt == prefill.kt);
            CHECK(pres->exact->plan.nt == prefill.nt);
            CHECK(pres->exact->plan.nt_per_bank == prefill.nt_per_bank);
            CHECK(pres->exact->plan.n_padded == prefill.n_padded);
            CHECK(pres->prefill.plan.row_mode == DenseStreamRowMode::Chunk);
        }
    }

    TEST_CASE("Exact-only, Exact-with-Reordered and Reordered-only selection") {
        const auto dev = p150a_device();
        // GR up BF16: Exact (old K block 2) plus a measured whole-K Reordered alternative.
        {
            const auto k =
                key(256, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false);
            const auto res = dense_stream_lookup(dev, k);
            REQUIRE(res.has_value());
            REQUIRE(res->exact.has_value());
            REQUIRE(res->reordered.has_value());
            CHECK(res->exact->k_order == ttiom::dense::KOrder::Standard);
            CHECK(res->exact->config.accum_k_block == 2U);
            CHECK(res->reordered->k_order == ttiom::dense::KOrder::Reordered);
            CHECK(res->reordered->config.accum_k_block == 0U);
            CHECK(res->prefill.plan.row_mode == DenseStreamRowMode::Chunk);
        }
        // QSA q FP32 DRAM: Exact-only (whole-K DRAM was not a win over the original call).
        {
            const auto k =
                key(2048, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false);
            const auto res = dense_stream_lookup(dev, k);
            REQUIRE(res.has_value());
            REQUIRE(res->exact.has_value());
            CHECK_FALSE(res->reordered.has_value());
            CHECK(res->exact->k_order == ttiom::dense::KOrder::Standard);
            CHECK(res->exact->config.accum_k_block == 2U);
        }
        // GDN qkv BFP8_b L1: old ds::Linear readers-2 cyclic K start means no bitwise Exact; whole-K L1 route is
        // Reordered-only.
        {
            const auto k =
                key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bfp8B, 2, true);
            const auto res = dense_stream_lookup(dev, k);
            REQUIRE(res.has_value());
            CHECK_FALSE(res->exact.has_value());
            REQUIRE(res->reordered.has_value());
            CHECK(res->reordered->k_order == ttiom::dense::KOrder::Reordered);
            CHECK(res->reordered->config.accum_k_block == 0U);
            CHECK(res->prefill.plan.row_mode == DenseStreamRowMode::Chunk);
        }
        // QSA q FP32 L1: direct interleaved site; exact control plus the faster Reordered whole-K recommendation.
        {
            const auto l1_key =
                key(2048, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true);
            const auto l1 = dense_stream_lookup(dev, l1_key);
            REQUIRE(l1.has_value());
            REQUIRE(l1->exact.has_value());
            REQUIRE(l1->reordered.has_value());
            CHECK(l1->exact->k_order == ttiom::dense::KOrder::Standard);
            CHECK(l1->exact->config.accum_k_block == 2U);
            CHECK(l1->reordered->k_order == ttiom::dense::KOrder::Reordered);
        }
        // Other direct interleaved sites also keep their bitwise Exact control alongside the Reordered win.
        for (const DenseStreamKey& k :
             {key(256, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bfp8B, 2, false),
              key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false),
              key(2048, 2048, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false),
              key(2048, 2048, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true),
              key(2048, 2048, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bfp8B, 2, false),
              key(2048, 2048, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bfp8B, 2, true),
              key(2048, 2048, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false),
              key(2048, 2048, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true),
              key(2048, 2048, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bfp8B, 2, false),
              key(2048, 2048, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bfp8B, 2, true)}) {
            const auto res = dense_stream_lookup(dev, k);
            REQUIRE(res.has_value());
            REQUIRE(res->exact.has_value());
            REQUIRE(res->reordered.has_value());
            CHECK(res->exact->config.accum_k_block == 2U);
            CHECK(res->exact->k_order == ttiom::dense::KOrder::Standard);
            CHECK(res->reordered->k_order == ttiom::dense::KOrder::Reordered);
        }
    }

    TEST_CASE("Decode live rows 1 to 4, 16 and 32 share the choice and the paired prefill packing") {
        const auto dev = p150a_device();
        for (const DenseStreamKey& base :
             {key(256, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false),
              key(2048, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true)}) {
            std::uint32_t ref_kt = 0, ref_nt = 0, ref_npb = 0, ref_np = 0;
            for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 8U, 16U, 32U}) {
                DenseStreamKey k = base;
                k.rows = rows;
                const auto res = dense_stream_lookup(dev, k);
                REQUIRE(res.has_value());
                const DenseStreamChoice& choice = res->exact ? *res->exact : *res->reordered;
                check_choice(dev, k, choice, rows);
                CHECK(choice.config.m_live == rows);
                CHECK(choice.plan.m_live == rows);
                CHECK(choice.plan.row_mode == DenseStreamRowMode::Decode);
                if (rows == 1U) {
                    ref_kt = choice.plan.kt;
                    ref_nt = choice.plan.nt;
                    ref_npb = choice.plan.nt_per_bank;
                    ref_np = choice.plan.n_padded;
                } else {
                    CHECK(choice.plan.kt == ref_kt);
                    CHECK(choice.plan.nt == ref_nt);
                    CHECK(choice.plan.nt_per_bank == ref_npb);
                    CHECK(choice.plan.n_padded == ref_np);
                }
                CHECK(res->prefill.plan.nt_per_bank == ref_npb);
            }
            for (const std::uint32_t bad_rows : {0U, 5U, 15U, 33U}) {
                DenseStreamKey k = base;
                k.rows = bad_rows;
                CHECK_FALSE(dense_stream_lookup(dev, k).has_value());
            }
        }
    }

    TEST_CASE("lookup rejects unsupported keys, topologies, small L1 and unmeasured L1 output") {
        const auto dev = p150a_device();
        const auto good =
            key(256, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false);

        // Unsupported shape, K block, dtypes, format and fidelity.
        CHECK_FALSE(
            dense_stream_lookup(
                dev, key(1024, 1024, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bf16, 2, true))
                .has_value());
        CHECK_FALSE(
            dense_stream_lookup(
                dev, key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bf16, 0, true))
                .has_value());
        CHECK_FALSE(
            dense_stream_lookup(
                dev, key(2048, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::BFLOAT16, WeightFormat::Bf16, 2, true))
                .has_value());
        CHECK_FALSE(
            dense_stream_lookup(
                dev, key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true))
                .has_value());
        CHECK_FALSE(
            dense_stream_lookup(
                dev, key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bfp4B, 2, true))
                .has_value());
        CHECK_FALSE(
            dense_stream_lookup(
                dev, key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Q8Code, 2, true))
                .has_value());
        {
            DenseStreamKey k = good;
            k.fidelity = tt::tt_metal::MathFidelity::HiFi2;
            CHECK_FALSE(dense_stream_lookup(dev, k).has_value());
        }

        // Sites whose full-boundary (L1 x conversion included) candidates were slower than their original calls are
        // omitted: the caller keeps its original route.
        for (const DenseStreamKey& omitted :
             {key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bf16, 2, true),
              key(2048, 4096, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bf16, 2, true),
              key(2048, 512, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true),
              key(8192, 384, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 8, true),
              key(2048, 512, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bf16, 2, true),
              key(2048, 8192, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, WeightFormat::Bfp8B, 2, false)}) {
            CHECK_FALSE(dense_stream_lookup(dev, omitted).has_value());
        }

        // Topology mismatch with the key and with the device.
        {
            DenseStreamKey k = good;
            k.topology = DenseStreamTopology{4, 8, 8};
            CHECK_FALSE(dense_stream_lookup(dev, k).has_value());
            DenseStreamDeviceInfo other = dev;
            other.grid_x = 10;
            CHECK_FALSE(dense_stream_lookup(other, good).has_value());
            other = dev;
            other.banks = 4;
            CHECK_FALSE(dense_stream_lookup(other, good).has_value());
        }

        // Insufficient L1: planner rejects every configuration.
        {
            DenseStreamDeviceInfo small = dev;
            small.l1_available_bytes = 4ULL << 10;
            CHECK_FALSE(dense_stream_lookup(small, good).has_value());
        }

        // No measured site recommends an L1-output entry (all table entries use DRAM or L1 input with DRAM output),
        // so l1_output keys return no match and callers keep their original route; the device op owns the L1-sharded
        // output ownership contract.
        for (const DenseStreamKey& base :
             {key(256, 8192, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, false),
              key(2048, 2048, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32, WeightFormat::Bfp8B, 2, false),
              key(2048, 2048, ttnn::DataType::FLOAT32, ttnn::DataType::FLOAT32, WeightFormat::Bf16, 2, true),
              good}) {
            DenseStreamKey k = base;
            k.io.l1_output = true;
            CHECK_FALSE(dense_stream_lookup(dev, k).has_value());
        }

        // Prefill requires DRAM I/O and exactly 2048 rows.
        {
            DenseStreamKey k = good;
            k.row_regime = DenseStreamRowRegime::Prefill;
            k.rows = 2048;
            k.io = DenseStreamIo{};
            CHECK(dense_stream_lookup(dev, k).has_value());
            k.io.l1_input = true;
            CHECK_FALSE(dense_stream_lookup(dev, k).has_value());
            k.io = DenseStreamIo{};
            k.rows = 1024;
            CHECK_FALSE(dense_stream_lookup(dev, k).has_value());
        }
    }

    TEST_CASE("Exact BF16 mixer choices require the legacy schedule and stage input") {
        const auto dev = p150a_device();
        constexpr auto bf = ttnn::DataType::BFLOAT16;
        constexpr auto fp = ttnn::DataType::FLOAT32;
        for (auto k :
             {key(2048, 8192, bf, bf),
              key(2048, 4096, bf, bf),
              key(4096, 2048, bf, fp, WeightFormat::Bf16, 4, true),
              key(4096, 2048, fp, fp, WeightFormat::Bf16, 4)}) {
            const auto cyclic = k.n != 8192;
            k.schedule = cyclic ? DenseStreamSchedule::Ascending : DenseStreamSchedule::TwoReaders;
            CHECK_FALSE(dense_stream_lookup(dev, k));
            k.schedule = cyclic ? DenseStreamSchedule::TwoReaders : DenseStreamSchedule::Ascending;
            for (auto rows : {1U, 2U, 3U, 4U, 8U, 16U, 32U}) {
                k.rows = rows;
                if (rows > 4) {
                    k.io = {};
                }
                const auto r = dense_stream_lookup(dev, k);
                REQUIRE(r);
                REQUIRE(r->exact);
                if (k.k == 4096U) {
                    REQUIRE(r->reordered);
                    CHECK(r->reordered->k_order == ttiom::dense::KOrder::Reordered);
                    CHECK(r->reordered->config.schedule == DenseStreamSchedule::Default);
                    CHECK(r->reordered->config.accum_k_block == 0U);
                    CHECK(r->reordered->config.cores_per_bank == 2U);
                    CHECK(r->reordered->config.blk_k == 32U);
                    CHECK(r->reordered->config.use_trid_ring);
                } else {
                    CHECK_FALSE(r->reordered);
                }
                CHECK(r->exact->config.schedule == k.schedule);
                CHECK(r->exact->config.accum_k_block == k.legacy_k_block);
                CHECK(r->exact->config.m_live == rows);
                CHECK(r->exact->plan.stream_x == (k.k == 4096 && rows <= 4));
                CHECK(r->prefill.config.schedule == DenseStreamSchedule::Default);
                CHECK(r->prefill.config.accum_k_block == 0);
                CHECK_FALSE(r->prefill.config.use_trid_ring);
                k.io.l1_input = !k.io.l1_input;
                CHECK_FALSE(dense_stream_lookup(dev, k));
                k.io.l1_input = !k.io.l1_input;
            }
            k.rows = 2048;
            k.row_regime = DenseStreamRowRegime::Prefill;
            REQUIRE(dense_stream_lookup(dev, k));
            ++k.legacy_k_block;
            CHECK_FALSE(dense_stream_lookup(dev, k));
        }
    }

    TEST_CASE("standalone_dense_stream_site maps mixers and STREAM-REST families with fusion and precision gates") {
        const auto dev = p150a_device();
        const Precision all_fp32{.hc = true, .qsa = true, .indexer = true, .router = true};
        const Precision no_fp32{};

        // Mixers keep reordered_only == false and respect gdn_proj / gdn_norm / precision.qsa.
        {
            const auto qkv =
                standalone_dense_stream_site("linear_attn.in_proj_qkv.weight", false, true, false, false, all_fp32);
            REQUIRE(qkv);
            CHECK_FALSE(qkv->reordered_only);
            CHECK(qkv->schedule == DenseStreamSchedule::Ascending);
            CHECK_FALSE(
                standalone_dense_stream_site("linear_attn.in_proj_qkv.weight", true, true, false, false, all_fp32));
        }
        {
            const auto out =
                standalone_dense_stream_site("linear_attn.out_proj.weight", false, true, false, false, all_fp32);
            REQUIRE(out);
            CHECK_FALSE(out->reordered_only);
            CHECK(out->io.l1_input);
            CHECK_FALSE(
                standalone_dense_stream_site("linear_attn.out_proj.weight", false, false, false, false, all_fp32));
        }
        {
            const auto o = standalone_dense_stream_site("self_attn.o_proj.weight", false, true, false, false, all_fp32);
            REQUIRE(o);
            CHECK_FALSE(o->reordered_only);
            CHECK_FALSE(standalone_dense_stream_site("self_attn.o_proj.weight", false, true, false, false, no_fp32));
        }

        // Engram PLE key/value and paired kv_proj: DRAM BF16 -> FP32, reordered_only, ungated by fusion/precision.
        for (const auto& [name, n] : std::vector<std::pair<std::string_view, std::uint32_t>>{
                 {"ple.key_proj.weight", 8192U}, {"ple.value_proj.weight", 2048U}, {"ple.kv_proj.weight", 10240U}}) {
            const auto site = standalone_dense_stream_site(name, true, true, true, true, no_fp32);
            REQUIRE(site);
            CHECK(site->reordered_only);
            CHECK_FALSE(site->io.l1_input);
            CHECK(site->x_dtype == ttnn::DataType::BFLOAT16);
            CHECK(site->out_dtype == ttnn::DataType::FLOAT32);
            CHECK(site->schedule == DenseStreamSchedule::Default);
            for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 8U, 16U, 32U}) {
                const auto choice = select_dense_stream_choice(
                    dev,
                    2048U,
                    n,
                    WeightFormat::Bf16,
                    site->x_dtype,
                    site->out_dtype,
                    tt::tt_metal::MathFidelity::HiFi4,
                    *site,
                    rows,
                    DenseStreamRowRegime::Decode,
                    /*allow_reordered=*/true);
                REQUIRE(choice);
                CHECK(choice->k_order == ttiom::dense::KOrder::Reordered);
                CHECK(choice->config.accum_k_block == 0U);
            }
        }

        // QSA q_proj: L1 FP32 -> FP32, reordered_only, gated on !qsa_fused && precision.qsa.
        {
            const auto site =
                standalone_dense_stream_site("self_attn.q_proj.weight", false, true, true, false, all_fp32);
            REQUIRE(site);
            CHECK(site->reordered_only);
            CHECK(site->io.l1_input);
            CHECK(site->x_dtype == ttnn::DataType::FLOAT32);
            CHECK(site->out_dtype == ttnn::DataType::FLOAT32);
            CHECK_FALSE(standalone_dense_stream_site("self_attn.q_proj.weight", false, true, true, true, all_fp32));
            CHECK_FALSE(standalone_dense_stream_site("self_attn.q_proj.weight", false, true, true, false, no_fp32));
            for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 8U, 16U, 32U}) {
                const auto choice = select_dense_stream_choice(
                    dev,
                    2048U,
                    8192U,
                    WeightFormat::Bf16,
                    site->x_dtype,
                    site->out_dtype,
                    tt::tt_metal::MathFidelity::HiFi4,
                    *site,
                    rows,
                    DenseStreamRowRegime::Decode,
                    /*allow_reordered=*/true);
                REQUIRE(choice);
                CHECK(choice->k_order == ttiom::dense::KOrder::Reordered);
                CHECK(choice->config.accum_k_block == 0U);
                CHECK_FALSE(choice->plan.stream_x);
            }
            const auto prefill = select_dense_stream_choice(
                dev,
                2048U,
                8192U,
                WeightFormat::Bf16,
                site->x_dtype,
                site->out_dtype,
                tt::tt_metal::MathFidelity::HiFi4,
                *site,
                2048U,
                DenseStreamRowRegime::Prefill,
                /*allow_reordered=*/false);
            REQUIRE(prefill);
            CHECK(prefill->plan.row_mode == DenseStreamRowMode::Chunk);
        }

        // Unfused GR up projections: DRAM FP32 -> FP32, reordered_only, gated on !gr_fused && precision.hc.
        for (const std::string_view name :
             {"attn_hyper_connection.input_mix_weight_up.weight",
              "mlp_hyper_connection.input_mix_weight_up.weight",
              "hyper_connection_mixer.input_mix_weight_up.weight",
              "mtp.hyper_connection_mixer.input_mix_weight_up.weight"}) {
            const auto site = standalone_dense_stream_site(name, false, true, false, false, all_fp32);
            REQUIRE(site);
            CHECK(site->reordered_only);
            CHECK_FALSE(site->io.l1_input);
            CHECK_FALSE(standalone_dense_stream_site(name, false, true, true, false, all_fp32));
            CHECK_FALSE(standalone_dense_stream_site(name, false, true, false, false, no_fp32));
            const auto choice = select_dense_stream_choice(
                dev,
                256U,
                8192U,
                WeightFormat::Bf16,
                site->x_dtype,
                site->out_dtype,
                tt::tt_metal::MathFidelity::HiFi4,
                *site,
                32U,
                DenseStreamRowRegime::Decode,
                /*allow_reordered=*/true);
            REQUIRE(choice);
            CHECK(choice->k_order == ttiom::dense::KOrder::Reordered);
        }

        // Drafter mtp.fc_embedding / mtp.fc_hidden: L1 FP32 -> FP32, reordered_only, gated on precision.hc only.
        for (const std::string_view name : {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
            const auto site = standalone_dense_stream_site(name, false, true, true, true, all_fp32);
            REQUIRE(site);
            CHECK(site->reordered_only);
            CHECK(site->io.l1_input);
            CHECK_FALSE(standalone_dense_stream_site(name, false, true, false, false, no_fp32));
            const auto choice = select_dense_stream_choice(
                dev,
                2048U,
                2048U,
                WeightFormat::Bf16,
                site->x_dtype,
                site->out_dtype,
                tt::tt_metal::MathFidelity::HiFi4,
                *site,
                16U,
                DenseStreamRowRegime::Decode,
                /*allow_reordered=*/true);
            REQUIRE(choice);
            CHECK(choice->k_order == ttiom::dense::KOrder::Reordered);
        }

        // Omitted narrow sites return std::nullopt.
        for (const std::string_view omitted :
             {"self_attn.k_proj.weight",
              "self_attn.v_proj.weight",
              "self_attn.indexer.index_qk_proj.weight",
              "attn_hyper_connection.down_inject.weight",
              "mlp.shared_expert.gate_proj.weight",
              "mlp.gate.weight",
              "linear_attn.in_proj_a.weight"}) {
            CHECK_FALSE(standalone_dense_stream_site(omitted, false, true, false, false, all_fp32));
        }
    }

    TEST_CASE("Bfp8B mixer and standalone gr_hc/qsa_q entries support HiFi4, HiFi2 and LoFi") {
        const auto dev = p150a_device();
        constexpr auto bf = ttnn::DataType::BFLOAT16;
        constexpr auto fp = ttnn::DataType::FLOAT32;
        using tt::tt_metal::MathFidelity;
        const std::vector<MathFidelity> fidelities{MathFidelity::HiFi4, MathFidelity::HiFi2, MathFidelity::LoFi};

        // 4 mixer sites in Bfp8B across HiFi4/HiFi2/LoFi, including paired prefill.
        for (auto base :
             {key(2048, 8192, bf, bf, WeightFormat::Bfp8B, 2, false),
              key(2048, 4096, bf, bf, WeightFormat::Bfp8B, 2, false),
              key(4096, 2048, bf, fp, WeightFormat::Bfp8B, 4, true),
              key(4096, 2048, fp, fp, WeightFormat::Bfp8B, 4, false)}) {
            base.schedule = base.n == 8192 ? DenseStreamSchedule::Ascending : DenseStreamSchedule::TwoReaders;
            for (const MathFidelity fid : fidelities) {
                DenseStreamKey k = base;
                k.fidelity = fid;
                const auto res = dense_stream_lookup(dev, k);
                REQUIRE(res.has_value());
                REQUIRE(res->exact.has_value());
                CHECK_FALSE(res->reordered.has_value());
                CHECK(res->exact->config.weight_format == WeightFormat::Bfp8B);
                CHECK(res->exact->config.fidelity == fid);
                CHECK(res->exact->plan.weight_format == WeightFormat::Bfp8B);
                CHECK(res->prefill.config.fidelity == fid);
                CHECK(res->prefill.plan.row_mode == DenseStreamRowMode::Chunk);
            }
        }

        // Standalone gr_hc (256x8192 DRAM) and qsa_q (2048x8192 L1) in Bfp8B across HiFi4/HiFi2/LoFi.
        for (auto base :
             {key(256, 8192, fp, fp, WeightFormat::Bfp8B, 2, false),
              key(2048, 8192, fp, fp, WeightFormat::Bfp8B, 2, true)}) {
            for (const MathFidelity fid : fidelities) {
                DenseStreamKey k = base;
                k.fidelity = fid;
                const auto res = dense_stream_lookup(dev, k);
                REQUIRE(res.has_value());
                REQUIRE(res->exact.has_value());
                REQUIRE(res->reordered.has_value());
                CHECK(res->exact->config.fidelity == fid);
                CHECK(res->reordered->config.fidelity == fid);
                CHECK(res->prefill.config.fidelity == fid);
            }
        }
    }
}
