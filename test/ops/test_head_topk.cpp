// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/head_topk/plan.hpp"
#include "q8_reference.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/head_topk.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_read.hpp"

namespace {

using namespace ttiom::ops;
using namespace ttiom::ops::detail;

DenseStreamDeviceInfo blackhole_p150a_info() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1200ULL << 10;
    info.optimal_dram_workers = {
        {0, 0},
        {0, 1},
        {0, 2},
        {0, 3},
        {10, 0},
        {10, 1},
        {10, 2},
        {10, 3},
    };
    return info;
}

std::uint32_t f32_bits(float v) { return std::bit_cast<std::uint32_t>(v); }

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_head_topk: Qwen BF16 7-chunk DsKMajor layout, k_start, and vocab clipping") {
        const auto dev = blackhole_p150a_info();
        HeadTopkPlanSpec spec;
        spec.k_dim = 2048;
        spec.num_chunks = 7;
        spec.chunk_tiles = 1120;
        spec.shard_n_tiles = 140;
        spec.vocab = 248320;
        spec.topk = 64;
        spec.m_live = 32;
        spec.layout = HeadTopkWeightLayout::DsKMajor;
        spec.w_dtype = ttnn::DataType::BFLOAT16;
        spec.has_logits = false;

        const HeadTopkPlan plan = plan_head_topk(spec, dev);
        CHECK(plan.kt == 64);
        CHECK(plan.vocab_tiles == 7760);
        CHECK(plan.cores.size() == 16);
        CHECK(plan.in0_block_w == 2);
        CHECK(plan.ds_pass_w == 8);
        CHECK(plan.ds_blk_k == 4);
        CHECK(plan.ring_depth == 3);
        CHECK(plan.total_cb_bytes <= dev.l1_available_bytes);
        CHECK(plan.local_rec_stride % 64 == 0);
        CHECK(plan.out_rec_stride % 64 == 0);

        // Every worker has cyclic k_start matching ds::Linear (rot = cid * 32 / 16 = cid * 2, k_start = (cid * 4) %
        // 64).
        std::uint32_t total_cols = 0;
        for (std::uint32_t cid = 0; cid < 16; ++cid) {
            CHECK(plan.core_k_start[cid] == (cid * 4U) % 64U);
            std::uint32_t prev_end = 0;
            bool has_prev = false;
            for (const auto& ch : plan.core_chunks[cid]) {
                CHECK(ch.col_count > 0);
                if (has_prev) {
                    CHECK(ch.global_tile_base >= prev_end);
                }
                CHECK(ch.global_tile_base + ch.col_count <= plan.vocab_tiles);
                prev_end = ch.global_tile_base + ch.col_count;
                has_prev = true;
                total_cols += ch.col_count;
            }
        }
        // 7 * 1120 = 7840 total tiles, clipped to 7760 valid vocab tiles when has_logits == false.
        CHECK(total_cols == 7760);

        // With has_logits == true, all 7840 tiles are computed so logits_ is completely filled.
        spec.has_logits = true;
        const HeadTopkPlan plan_logits = plan_head_topk(spec, dev);
        std::uint32_t total_cols_logits = 0;
        for (std::uint32_t cid = 0; cid < 16; ++cid) {
            for (const auto& ch : plan_logits.core_chunks[cid]) {
                total_cols_logits += ch.col_count;
            }
        }
        CHECK(total_cols_logits == 7840);
    }

    TEST_CASE("plan_head_topk: BankLocalNMajor and vocabulary prefix clipping") {
        const auto dev = blackhole_p150a_info();
        HeadTopkPlanSpec spec;
        spec.k_dim = 2048;
        spec.num_chunks = 5;
        spec.chunk_tiles = 1552;
        spec.shard_n_tiles = 194;
        spec.vocab = 1000;  // 32 tiles (31 full + 1 partial of 8 cols)
        spec.topk = 20;
        spec.m_live = 1;
        spec.layout = HeadTopkWeightLayout::BankLocalNMajor;
        spec.w_dtype = ttnn::DataType::BFLOAT8_B;
        spec.has_logits = false;

        const HeadTopkPlan plan = plan_head_topk(spec, dev);
        CHECK(plan.vocab_tiles == 32);
        CHECK(plan.nm_blk_k == 32);
        std::uint32_t total_cols = 0;
        for (std::uint32_t cid = 0; cid < 16; ++cid) {
            CHECK(plan.core_k_start[cid] == 0);
            for (const auto& ch : plan.core_chunks[cid]) {
                CHECK(ch.chunk_idx == 0);
                CHECK(ch.global_tile_base + ch.col_count <= 32);
                total_cols += ch.col_count;
            }
        }
        CHECK(total_cols == 32);

        spec.scale_count = spec.num_chunks;
        CHECK_THROWS_AS(plan_head_topk(spec, dev), std::invalid_argument);
        spec.weight_format = WeightFormat::Q8Code;
        const auto scaled = plan_head_topk(spec, dev);
        CHECK(scaled.total_cb_bytes == plan.total_cb_bytes + 3 * 32 * 4096);
        auto limited = dev;
        limited.l1_available_bytes = plan.total_cb_bytes;
        CHECK(plan_head_topk(spec, limited).nm_blk_k < 16);
        limited.l1_available_bytes = 32ULL << 10;
        CHECK_THROWS_AS(plan_head_topk(spec, limited), std::invalid_argument);
        --spec.scale_count;
        CHECK_THROWS_AS(plan_head_topk(spec, dev), std::invalid_argument);
        ++spec.scale_count;
        spec.layout = HeadTopkWeightLayout::DsKMajor;
        CHECK_THROWS_AS(plan_head_topk(spec, dev), std::invalid_argument);
        spec.layout = HeadTopkWeightLayout::BankLocalNMajor;
        spec.fidelity = tt::tt_metal::MathFidelity::HiFi2;
        CHECK_THROWS_AS(plan_head_topk(spec, dev), std::invalid_argument);
    }

    TEST_CASE("plan_head_topk: validation rejects invalid specs") {
        const auto dev = blackhole_p150a_info();
        HeadTopkPlanSpec base;
        base.k_dim = 2048;
        base.num_chunks = 5;
        base.chunk_tiles = 1552;
        base.shard_n_tiles = 194;
        base.vocab = 248320;
        base.topk = 64;
        base.m_live = 32;
        base.layout = HeadTopkWeightLayout::DsKMajor;
        base.w_dtype = ttnn::DataType::BFLOAT8_B;

        CHECK_NOTHROW(plan_head_topk(base, dev));

        auto bad = base;
        bad.k_dim = 100;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.num_chunks = 0;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.num_chunks = kMaxHeadTopkChunks + 1;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.vocab = 0;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.vocab = base.num_chunks * base.chunk_tiles * 32 + 1;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.topk = 0;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.topk = kMaxHeadTopkK + 1;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.vocab = 10;
        bad.topk = 11;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.m_live = 0;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.m_live = 33;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.weight_format = WeightFormat::Q8Code;
        bad.scale_count = 0;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        bad = base;
        bad.w_dtype = ttnn::DataType::BFLOAT16;
        bad.weight_format = WeightFormat::Q8Code;
        bad.scale_count = base.num_chunks;
        CHECK_THROWS_AS(plan_head_topk(bad, dev), std::invalid_argument);

        auto tiny_dev = dev;
        tiny_dev.l1_available_bytes = 32ULL << 10;
        CHECK_THROWS_AS(plan_head_topk(base, tiny_dev), std::invalid_argument);
    }

    TEST_CASE("ordered key, argmax, scan, and merge: ties, +/-0, +/-inf, NaN, and extremes") {
        const std::uint32_t neg_inf = 0xFF80'0000u;
        const std::uint32_t neg_max = 0xFF7F'FFFFu;
        const std::uint32_t neg_zero = 0x8000'0000u;
        const std::uint32_t pos_zero = 0x0000'0000u;
        const std::uint32_t pos_max = 0x7F7F'FFFFu;
        const std::uint32_t pos_inf = 0x7F80'0000u;
        const std::uint32_t pos_nan = 0x7FC0'0000u;
        const std::uint32_t neg_nan = 0xFFC0'0001u;

        // Finite floats map to [0x00000000, 0xFEFFFFFF] after subtracting 0x00800000; non-finites to >= 0xFF000000.
        CHECK(ordered_f32_key(neg_max) - 0x0080'0000u == 0x0000'0000u);
        CHECK(ordered_f32_key(pos_max) - 0x0080'0000u == 0xFEFF'FFFFu);
        CHECK(ordered_f32_key(pos_inf) - 0x0080'0000u >= 0xFF00'0000u);
        CHECK(ordered_f32_key(neg_inf) - 0x0080'0000u >= 0xFF00'0000u);
        CHECK(ordered_f32_key(pos_nan) - 0x0080'0000u >= 0xFF00'0000u);
        CHECK(ordered_f32_key(neg_nan) - 0x0080'0000u >= 0xFF00'0000u);
        CHECK(canonical_f32_key(neg_zero) == canonical_f32_key(pos_zero));

        // argmax_f32_greater matches tt-metal's argmax_common.hpp:120-128.
        CHECK(argmax_f32_greater(pos_nan, pos_inf));
        CHECK(argmax_f32_greater(neg_nan, pos_inf));
        CHECK_FALSE(argmax_f32_greater(pos_nan, neg_nan));
        CHECK_FALSE(argmax_f32_greater(pos_zero, neg_zero));
        CHECK_FALSE(argmax_f32_greater(neg_zero, pos_zero));
        CHECK(argmax_f32_greater(pos_inf, pos_max));
        CHECK(argmax_f32_greater(neg_max, neg_inf));

        // Planted -0.0 / +0.0 tie: -0.0 at id 5 beats +0.0 at id 9, preserving raw bits 0x80000000.
        {
            const std::vector<std::uint32_t> bits = {f32_bits(-1.0f), neg_zero, pos_zero, f32_bits(-2.0f), neg_max};
            const std::vector<std::uint32_t> ids = {2, 5, 9, 12, 15};
            const auto rec = scan_head_topk_local(bits, ids, 3);
            const auto merged = merge_head_topk_records(std::span(&rec, 1), 3);
            CHECK(merged.top1_id == 5);
            CHECK(merged.nonfinite_count == 0);
            REQUIRE(merged.cands.size() == 3);
            CHECK(merged.cands[0] == HeadTopkCandidate{neg_zero, 5});
            CHECK(merged.cands[1] == HeadTopkCandidate{pos_zero, 9});
            CHECK(merged.cands[2] == HeadTopkCandidate{f32_bits(-1.0f), 2});
        }

        // Planted NaN + +inf + -inf across two workers: first NaN (lowest global id) wins top1_id.
        {
            const auto r0 = scan_head_topk_local(
                std::vector<std::uint32_t>{pos_inf, pos_nan, f32_bits(5.0f)},
                std::vector<std::uint32_t>{10, 40, 50},
                2);
            const auto r1 = scan_head_topk_local(
                std::vector<std::uint32_t>{neg_inf, neg_nan, pos_max}, std::vector<std::uint32_t>{1, 20, 30}, 2);
            const std::vector<HeadTopkLocalRecord> locals = {r0, r1};
            const auto merged = merge_head_topk_records(locals, 2);
            CHECK(merged.top1_id == 20);  // neg_nan at id 20 < pos_nan at id 40
            CHECK(merged.nonfinite_count == 4);
        }

        // All -inf row: top1_id is lowest id (0), nonfinite_count == 3.
        {
            const auto r0 = scan_head_topk_local(
                std::vector<std::uint32_t>{neg_inf, neg_inf}, std::vector<std::uint32_t>{0, 10}, 2);
            const auto r1 = scan_head_topk_local(std::vector<std::uint32_t>{neg_inf}, std::vector<std::uint32_t>{5}, 2);
            const std::vector<HeadTopkLocalRecord> locals = {r0, r1};
            const auto merged = merge_head_topk_records(locals, 2);
            CHECK(merged.top1_id == 0);
            CHECK(merged.nonfinite_count == 3);
        }

        // Random 16-worker merge vs independent brute-force sort (including duplicates and extremes).
        {
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
            constexpr std::uint32_t N = 2048;
            constexpr std::uint32_t K = 64;
            std::vector<std::uint32_t> vals(N);
            for (std::uint32_t i = 0; i < N; ++i) {
                vals[i] = f32_bits(dist(rng));
            }
            // Plant duplicates and extremes.
            vals[100] = f32_bits(9.5f);
            vals[500] = f32_bits(9.5f);
            vals[1999] = pos_max;
            vals[7] = neg_max;

            std::vector<HeadTopkLocalRecord> locals(16);
            for (std::uint32_t cid = 0; cid < 16; ++cid) {
                std::vector<std::uint32_t> b;
                std::vector<std::uint32_t> ids;
                for (std::uint32_t i = cid; i < N; i += 16) {
                    b.push_back(vals[i]);
                    ids.push_back(i);
                }
                locals[cid] = scan_head_topk_local(b, ids, K);
            }
            const auto merged = merge_head_topk_records(locals, K);

            std::vector<HeadTopkCandidate> ref;
            ref.reserve(N);
            for (std::uint32_t i = 0; i < N; ++i) {
                ref.push_back({vals[i], i});
            }
            std::sort(ref.begin(), ref.end(), [](const HeadTopkCandidate& a, const HeadTopkCandidate& b) {
                const float fa = std::bit_cast<float>(a.bits);
                const float fb = std::bit_cast<float>(b.bits);
                if (fa != fb) {
                    return fa > fb;
                }
                return a.id < b.id;
            });

            CHECK(merged.nonfinite_count == 0);
            CHECK(merged.top1_id == ref[0].id);
            REQUIRE(merged.cands.size() == K);
            for (std::uint32_t i = 0; i < K; ++i) {
                CHECK(merged.cands[i] == ref[i]);
            }
        }
    }

}  // TEST_SUITE("host")

namespace {

using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

Tensor make_bf16_tile_tensor(
    ttnn::MeshDevice& dev, const std::vector<bfloat16>& data, const ttnn::Shape& shape, const MemoryConfig& mc = {}) {
    const TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
    return Tensor::from_vector(data, spec, &dev);
}

Tensor make_ds_chunk_tensor(
    ttnn::MeshDevice& dev,
    const std::vector<float>& data,
    std::uint32_t K,
    std::uint32_t chunk_cols,
    DataType dtype,
    const ttiom::dense::ds::Plan& p) {
    const TensorSpec spec(
        ttnn::Shape({1, 1, K, chunk_cols}),
        TensorLayout(dtype, PageConfig(Layout::TILE), ttiom::dense::ds::weight_memory_config(p, dev)));
    return Tensor::from_vector(data, spec, &dev);
}

Tensor make_rows_tensor(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& rows) {
    const TensorSpec spec(
        ttnn::Shape({32}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(rows, spec, &dev);
}

Tensor make_records_tensor(ttnn::MeshDevice& dev, std::uint32_t k, std::uint32_t sentinel = 0xDEAD'BEEFu) {
    const std::uint32_t width = 2U + 2U * k;
    std::vector<std::uint32_t> init(32U * width, sentinel);
    const TensorSpec spec(
        ttnn::Shape({1, 1, 32, width}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(std::move(init), spec, &dev);
}

Tensor make_fp32_logits_tensor(ttnn::MeshDevice& dev, std::uint32_t total_cols) {
    std::vector<float> init(32U * total_cols, 0.0f);
    const TensorSpec spec(
        ttnn::Shape({1, 1, 32, total_cols}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    return Tensor::from_vector(std::move(init), spec, &dev);
}

void verify_records_against_ref(
    const std::vector<std::uint32_t>& rec_vec,
    const std::vector<float>& ref_logits_rm,
    const std::vector<std::uint32_t>& rows_vec,
    std::uint32_t total_cols,
    std::uint32_t vocab,
    std::uint32_t k,
    ttnn::MeshDevice& dev,
    std::uint32_t sentinel = 0xDEAD'BEEFu) {
    const std::uint32_t rec_w = 2U + 2U * k;

    // Collect active rows and run one batched ttnn::argmax over [1, 1, num_active, vocab].
    std::vector<std::uint32_t> active_rows;
    for (std::uint32_t r = 0; r < 32; ++r) {
        if (rows_vec[r] != ttiom::ops::skip_row) {
            active_rows.push_back(r);
        }
    }
    std::vector<std::uint32_t> ref_argmax;
    if (!active_rows.empty()) {
        std::vector<float> active_buf;
        active_buf.reserve(active_rows.size() * vocab);
        for (const std::uint32_t r : active_rows) {
            const float* row_ptr = ref_logits_rm.data() + std::size_t{r} * total_cols;
            active_buf.insert(active_buf.end(), row_ptr, row_ptr + vocab);
        }
        const TensorSpec batch_spec(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(active_rows.size()), vocab}),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor batch_t = Tensor::from_vector(std::move(active_buf), batch_spec, &dev);
        const Tensor am_t = ttnn::argmax(batch_t, -1, true);
        ref_argmax = am_t.to_vector<std::uint32_t>();
        REQUIRE(ref_argmax.size() == active_rows.size());
    }

    std::size_t active_idx = 0;
    for (std::uint32_t r = 0; r < 32; ++r) {
        const std::uint32_t* rec = rec_vec.data() + std::size_t{r} * rec_w;
        if (rows_vec[r] == ttiom::ops::skip_row) {
            for (std::uint32_t j = 0; j < rec_w; ++j) {
                CHECK(rec[j] == sentinel);
            }
            continue;
        }

        const float* row_ptr = ref_logits_rm.data() + std::size_t{r} * total_cols;
        std::uint32_t ref_nf = 0;
        std::vector<HeadTopkCandidate> ref_cands;
        ref_cands.reserve(vocab);
        for (std::uint32_t c = 0; c < vocab; ++c) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(row_ptr[c]);
            if (is_nonfinite_f32(bits)) {
                ++ref_nf;
            } else {
                ref_cands.push_back({bits, c});
            }
        }

        CAPTURE(r);
        CHECK(rec[0] == ref_argmax[active_idx++]);
        CHECK(rec[1] == ref_nf);
        if (ref_nf == 0) {
            std::partial_sort(
                ref_cands.begin(),
                ref_cands.begin() + k,
                ref_cands.end(),
                [](const HeadTopkCandidate& a, const HeadTopkCandidate& b) {
                    const float fa = std::bit_cast<float>(a.bits);
                    const float fb = std::bit_cast<float>(b.bits);
                    if (fa != fb) {
                        return fa > fb;
                    }
                    return a.id < b.id;
                });
            for (std::uint32_t i = 0; i < k; ++i) {
                CAPTURE(i);
                CHECK(rec[2 + 2 * i] == ref_cands[i].bits);
                CHECK(rec[2 + 2 * i + 1] == ref_cands[i].id);
            }
        }
    }
}

// Fast deterministic PRNG for filling full-vocab [2048 x 248320] weight chunks on host quickly.
inline float fast_unit_float(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (static_cast<float>(state & 0xFFFFu) * (1.0f / 32768.0f)) - 1.0f;
}

// Builds a random TILE-layout DRAM WIDTH_SHARDED chunk directly from raw tile bytes (skips slow CPU tilize/BFP8 pack).
Tensor make_fast_random_ds_chunk(
    ttnn::MeshDevice& dev,
    std::uint32_t K,
    std::uint32_t chunk_cols,
    DataType dtype,
    const ttiom::dense::ds::Plan& p,
    std::uint32_t& seed) {
    const std::size_t num_tiles = std::size_t{K / 32U} * (chunk_cols / 32U);
    const TensorSpec spec(
        ttnn::Shape({1, 1, K, chunk_cols}),
        TensorLayout(dtype, PageConfig(Layout::TILE), ttiom::dense::ds::weight_memory_config(p, dev)));
    if (dtype == DataType::BFLOAT16) {
        std::vector<std::uint16_t> raw(num_tiles * 1024U);
        for (std::size_t i = 0; i < raw.size(); ++i) {
            seed = seed * 1664525U + 1013904223U;
            // Random bf16 in [-1, 1): sign bit from bit 31, exponent 120..126, random 7-bit mantissa.
            const std::uint16_t sign = static_cast<std::uint16_t>((seed >> 16) & 0x8000u);
            const std::uint16_t exp = static_cast<std::uint16_t>((120U + ((seed >> 24) & 7U)) << 7);
            const std::uint16_t mant = static_cast<std::uint16_t>((seed >> 16) & 0x7Fu);
            raw[i] = static_cast<std::uint16_t>(sign | exp | mant);
        }
        std::vector<std::uint8_t> bytes(raw.size() * 2U);
        std::memcpy(bytes.data(), raw.data(), bytes.size());
        return Tensor(tt::tt_metal::HostBuffer(std::move(bytes)), spec).to_device(&dev);
    }
    // BFP8_B: 64 shared exponent bytes (120..126) + 1024 signed-magnitude mantissa bytes per tile.
    std::vector<std::uint8_t> bytes(num_tiles * 1088U);
    for (std::size_t t = 0; t < num_tiles; ++t) {
        std::uint8_t* dst = bytes.data() + t * 1088U;
        for (std::size_t e = 0; e < 64; ++e) {
            seed = seed * 1664525U + 1013904223U;
            dst[e] = static_cast<std::uint8_t>(120U + ((seed >> 24) & 7U));
        }
        std::uint32_t* m32 = reinterpret_cast<std::uint32_t*>(dst + 64);
        for (std::size_t w = 0; w < 256; ++w) {
            seed = seed * 1664525U + 1013904223U;
            m32[w] = seed;
        }
    }
    return Tensor(tt::tt_metal::HostBuffer(std::move(bytes)), spec).to_device(&dev);
}

struct PrecomputedRef {
    std::vector<std::uint32_t> argmax_ids;
    std::vector<std::uint32_t> nonfinite_counts;
    std::vector<std::vector<HeadTopkCandidate>> top64;
};

PrecomputedRef precompute_ref(
    const std::vector<float>& ref_logits_rm, std::uint32_t total_cols, std::uint32_t vocab, ttnn::MeshDevice& dev) {
    PrecomputedRef out;
    out.nonfinite_counts.assign(32, 0U);
    out.top64.resize(32);

    std::vector<float> vocab_buf;
    vocab_buf.reserve(std::size_t{32} * vocab);
    for (std::uint32_t r = 0; r < 32; ++r) {
        const float* row_ptr = ref_logits_rm.data() + std::size_t{r} * total_cols;
        vocab_buf.insert(vocab_buf.end(), row_ptr, row_ptr + vocab);
    }
    const TensorSpec spec(
        ttnn::Shape({1, 1, 32, vocab}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    const Tensor vocab_t = Tensor::from_vector(std::move(vocab_buf), spec, &dev);
    out.argmax_ids = ttnn::argmax(vocab_t, -1, true).to_vector<std::uint32_t>();
    REQUIRE(out.argmax_ids.size() == 32);

    std::vector<HeadTopkCandidate> cands(vocab);
    for (std::uint32_t r = 0; r < 32; ++r) {
        const float* row_ptr = ref_logits_rm.data() + std::size_t{r} * total_cols;
        std::uint32_t nf = 0;
        std::size_t n_fin = 0;
        for (std::uint32_t c = 0; c < vocab; ++c) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(row_ptr[c]);
            if (is_nonfinite_f32(bits)) {
                ++nf;
            } else {
                cands[n_fin++] = {bits, c};
            }
        }
        out.nonfinite_counts[r] = nf;
        if (nf == 0) {
            const std::size_t take = std::min<std::size_t>(64U, n_fin);
            std::partial_sort(
                cands.begin(),
                cands.begin() + static_cast<std::ptrdiff_t>(take),
                cands.begin() + static_cast<std::ptrdiff_t>(n_fin),
                [](const HeadTopkCandidate& a, const HeadTopkCandidate& b) {
                    const float fa = std::bit_cast<float>(a.bits);
                    const float fb = std::bit_cast<float>(b.bits);
                    if (fa != fb) {
                        return fa > fb;
                    }
                    return a.id < b.id;
                });
            out.top64[r].assign(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take));
        }
    }
    return out;
}

void check_records_against_precomputed(
    const std::vector<std::uint32_t>& rec_vec,
    const PrecomputedRef& ref,
    const std::vector<std::uint32_t>& rows_vec,
    std::uint32_t k,
    std::uint32_t sentinel = 0xDEAD'BEEFu) {
    const std::uint32_t rec_w = 2U + 2U * k;
    for (std::uint32_t r = 0; r < 32; ++r) {
        const std::uint32_t* rec = rec_vec.data() + std::size_t{r} * rec_w;
        if (rows_vec[r] == ttiom::ops::skip_row) {
            for (std::uint32_t j = 0; j < rec_w; ++j) {
                CHECK(rec[j] == sentinel);
            }
            continue;
        }
        CAPTURE(r);
        CHECK(rec[0] == ref.argmax_ids[r]);
        CHECK(rec[1] == ref.nonfinite_counts[r]);
        if (ref.nonfinite_counts[r] == 0) {
            for (std::uint32_t i = 0; i < k; ++i) {
                CAPTURE(i);
                CHECK(rec[2 + 2 * i] == ref.top64[r][i].bits);
                CHECK(rec[2 + 2 * i + 1] == ref.top64[r][i].id);
            }
        }
    }
}

Tensor make_nmajor_chunk_tensor(
    ttnn::MeshDevice& dev,
    const std::vector<float>& rm_data,
    std::uint32_t K,
    std::uint32_t chunk_cols,
    DataType dtype) {
    const auto info = dense_stream_device_info(dev);
    const DenseStreamConfig cfg{
        .layout = DenseStreamLayout::BankLocalNMajor,
        .placement = DenseStreamPlacement::Direct16c,
        .fidelity = MathFidelity::HiFi4,
        .m_live = 32,
    };
    const auto ds_plan = plan_dense_stream(K, chunk_cols, info, cfg, DataType::BFLOAT16, dtype, DataType::FLOAT32);

    // Tilize on host via TTNN, then permute tiles in-place into BankLocalNMajor order.
    const TensorSpec tiled_spec(
        ttnn::Shape({1, 1, K, chunk_cols}), TensorLayout(dtype, PageConfig(Layout::TILE), MemoryConfig{}));
    const Tensor tiled_host = Tensor::from_vector(rm_data, tiled_spec);
    auto host_buf = tt::tt_metal::host_buffer::get_host_buffer(tiled_host);
    auto raw = host_buf.view_bytes();
    const std::size_t tb = dense_stream_tile_bytes(dtype);
    const std::size_t padded_bytes = std::size_t{ds_plan.kt} * ds_plan.banks * ds_plan.nt_per_bank * tb;
    std::vector<std::byte> packed(padded_bytes, std::byte{0});
    std::memcpy(packed.data(), raw.data(), raw.size());
    pack_bank_local_nmajor_inplace(packed, tb, ds_plan.kt, ds_plan.nt, ds_plan.banks);

    const TensorSpec nm_spec(
        ttnn::Shape({1, 1, ds_plan.nt_per_bank * 32U, ds_plan.banks * K}),
        TensorLayout(dtype, PageConfig(Layout::TILE), weight_memory_config(ds_plan, dev)));
    std::vector<std::uint8_t> u8(packed.size());
    std::memcpy(u8.data(), packed.data(), packed.size());
    return Tensor(tt::tt_metal::HostBuffer(std::move(u8)), nm_spec).to_device(&dev);
}

}  // namespace

namespace {
struct HeadQ8 {
    std::vector<Tensor> codes, scales;

    void append(ttnn::MeshDevice& dev, std::uint32_t k, std::uint32_t n, std::span<const std::byte> raw) {
        const auto plan = plan_q8_code_matmul(k, n, dense_stream_device_info(dev));
        const auto& g = plan.geometry;
        std::vector<std::uint32_t> code(g.padded_code_bytes / 4);
        std::vector<std::uint16_t> scale(g.padded_scale_bytes / 2);
        REQUIRE_FALSE(
            pack_q8_0_bank_local(
                raw, k, n, g.banks, std::as_writable_bytes(std::span(code)), std::as_writable_bytes(std::span(scale)))
                .has_value());
        const auto wm = q8_code_weight_memory_config(plan, dev);
        const auto sm = q8_code_scale_memory_config(plan, dev);
        const TensorSpec ws(
            ttnn::Shape({1, 1, g.nt_per_bank * 32, g.banks * k}),
            TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), wm));
        const TensorSpec ss(
            ttnn::Shape({1, 1, g.nt_per_bank, g.banks * k}),
            TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), sm));
        codes.push_back(Tensor(tt::tt_metal::HostBuffer(std::move(code)), ws).to_device(&dev, wm));
        scales.push_back(Tensor(tt::tt_metal::HostBuffer(std::move(scale)), ss).to_device(&dev, sm));
    }
    HeadTopkConfig config(std::uint32_t live = 1) const {
        return {
            .weight_layout = HeadTopkWeightLayout::BankLocalNMajor,
            .m_live = live,
            .weight_format = WeightFormat::Q8Code,
            .scales = scales};
    }
};

HeadQ8 constant_head(ttnn::MeshDevice& dev, int code, float d) {
    HeadQ8 w;
    for (float scale : {d, 2 * d}) {
        std::vector<std::byte> raw(512 * 8 * kQ8BlockBytes, static_cast<std::byte>(code));
        const auto bits = q8_narrow_binary16_rne(scale);
        for (std::size_t i = 0; i < raw.size(); i += kQ8BlockBytes) {
            std::memcpy(raw.data() + i, &bits, 2);
        }
        w.append(dev, 256, 512, raw);
    }
    return w;
}
}  // namespace

TEST_SUITE("device") {
    TEST_CASE("Q8Code rejects nonstandard code tiles in the second chunk") {
        auto& dev = ttiom::test::dense::device();
        auto w = constant_head(dev, 1, 0.5f);
        const auto x =
            make_bf16_tile_tensor(dev, std::vector<bfloat16>(32 * 256, bfloat16(1.f)), ttnn::Shape({1, 1, 32, 256}));
        const auto rows = make_rows_tensor(dev, std::vector<std::uint32_t>(32));
        const auto rec = make_records_tensor(dev, 1);
        const auto shape = w.codes.back().logical_shape();
        const auto mc = w.codes.back().memory_config();
        using tt::tt_metal::Tile;
        for (const auto& tile : {Tile({32, 32}, true), Tile({16, 32})}) {
            CAPTURE(tile);
            const TensorSpec spec(shape, TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE, tile), mc));
            w.codes.back() = ttnn::create_device_tensor(spec, &dev);
            CHECK_THROWS_AS(head_topk(x, w.codes, rows, 1000, 1, rec, std::nullopt, w.config()), std::invalid_argument);
        }
    }

    TEST_CASE("Q8Code pairs each chunk with one validated scale tensor") {
        auto& dev = ttiom::test::dense::device();
        auto w = constant_head(dev, 1, 0.5f);
        auto x =
            make_bf16_tile_tensor(dev, std::vector<bfloat16>(32 * 256, bfloat16(1.f)), ttnn::Shape({1, 1, 32, 256}));
        auto rows = make_rows_tensor(dev, std::vector<std::uint32_t>(32));
        auto rec = make_records_tensor(dev, 1);
        auto logits = make_fp32_logits_tensor(dev, 1024);
        auto run = [&](HeadTopkConfig cfg) { head_topk(x, w.codes, rows, 1000, 1, rec, logits, cfg); };
        auto cfg = w.config();
        cfg.scales = {};
        CHECK_THROWS_AS(run(cfg), std::invalid_argument);
        cfg.scales = std::span(w.scales).first(1);
        CHECK_THROWS_AS(run(cfg), std::invalid_argument);
        cfg = w.config();
        cfg.weight_format.reset();
        CHECK_THROWS_AS(run(cfg), std::invalid_argument);
        cfg = w.config();
        cfg.fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(run(cfg), std::invalid_argument);
        std::vector<Tensor> malformed{w.scales.front(), w.codes.back()};
        cfg = w.config();
        cfg.scales = malformed;
        CHECK_THROWS_AS(run(cfg), std::invalid_argument);
        malformed.back() = Tensor::from_vector(
            std::vector<std::uint16_t>(4096),
            TensorSpec(
                ttnn::Shape({1, 1, 2, 2048}),
                TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
            &dev);
        CHECK_THROWS_AS(run(cfg), std::invalid_argument);
        run(w.config());
        const auto out = ttnn::untilize(logits).to_vector<float>();
        CHECK(out[511] == 128.f);
        CHECK(out[512] == 256.f);
        CHECK(rec.to_vector<std::uint32_t>()[0] == 512);

        // Infinite second-chunk scales count only in the valid prefix.
        const auto inf = constant_head(dev, 1, std::numeric_limits<float>::infinity());
        w.scales.back() = inf.scales.back();
        run(w.config());
        CHECK(rec.to_vector<std::uint32_t>()[1] == 1000 - 512);
    }

    // Full resident head, independent raw-block oracle and both output modes across the decode row shapes.
    TEST_CASE("Q8Code Qwen head matches raw blocks and selects from emitted FP32 bits") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048, width = 35584, total = 7 * width, vocab = 248320, prefix = width + 98;
        HeadQ8 w;
        std::vector<float> sample(K);
        std::vector<bfloat16> input;
        for (std::uint32_t i = 0; i < K; ++i) {
            sample[i] = float(1 + (i * 17) % 19) / 16;
        }
        // Exact powers of two let the independent oracle and its absolute bound scale across rows.
        for (int r = 0; r < 32; ++r) {
            for (float x : sample) {
                input.emplace_back(std::ldexp(x, r % 8));
            }
        }
        const auto x = make_bf16_tile_tensor(dev, input, ttnn::Shape({1, 1, 32, K}));
        std::vector<ttiom::test::q8::Reference> refs;
        std::uint32_t seed = 123;
        for (std::uint32_t c = 0; c < 7; ++c) {
            std::vector<std::byte> raw(width * (K / 32) * kQ8BlockBytes);
            for (std::uint32_t n = 0; n < width; ++n) {
                const auto id = c * width + n;
                const int planted = id >= vocab                        ? 120
                                    : id == vocab - 1                  ? 100
                                    : id == prefix                     ? 90
                                    : (id == width - 1 || id == width) ? 80
                                                                       : 0;
                for (std::uint32_t b = 0; b < K / 32; ++b) {
                    auto* block = raw.data() + (n * (K / 32) + b) * kQ8BlockBytes;
                    const std::uint16_t bits =
                        planted  ? 0x3c00
                        : n == 0 ? 1
                                 : (0x2000U + (c * 431 + n * 13 + b * 7) % 2048U) | ((n + b) % 2 << 15);
                    std::memcpy(block, &bits, 2);
                    for (int i = 0; i < 32; ++i) {
                        seed = 1664525U * seed + 1013904223U;
                        block[2 + i] = static_cast<std::byte>(planted ? planted : int((seed >> 24) % 255) - 127);
                    }
                }
            }
            w.append(dev, K, width, raw);
            refs.push_back(ttiom::test::q8::reference_matmul(raw, K, width, sample, 1));
        }
        auto logits = make_fp32_logits_tensor(dev, total);
        // Compute full emitted logits once at live = 32 (row 12 skipped) and precompute top-64 refs for both
        // valid = vocab and valid = prefix so live in {1, 2, 3, 4} avoid repeated 32 MiB untilize/D2H + CPU sorts.
        std::vector<std::uint32_t> mask32(32, 0U);
        mask32[12] = skip_row;
        const auto rows32 = make_rows_tensor(dev, mask32);
        const auto rec32_vocab = make_records_tensor(dev, 64);
        head_topk(x, w.codes, rows32, vocab, 64, rec32_vocab, logits, w.config(32U));
        const auto out32 = ttnn::untilize(logits).to_vector<float>();
        const PrecomputedRef ref_vocab = precompute_ref(out32, total, vocab, dev);
        const PrecomputedRef ref_prefix = precompute_ref(out32, total, prefix, dev);

        for (std::uint32_t r = 0; r < 32U; ++r) {
            if (mask32[r] == skip_row) {
                continue;
            }
            const auto factor = std::ldexp(1.0, r % 8);
            for (std::uint32_t n = 0; n < vocab; ++n) {
                const auto& ref = refs[n / width];
                const double err = std::abs(out32[r * total + n] / factor - ref.y[n % width]);
                if (!(err <= ref.abs_bound[n % width])) {
                    CAPTURE(r);
                    CAPTURE(n);
                    REQUIRE(err <= ref.abs_bound[n % width]);
                }
            }
        }

        for (auto live : {1U, 2U, 3U, 4U, 32U}) {
            const auto cfg = w.config(live);
            std::vector<std::uint32_t> mask(32, skip_row);
            std::fill_n(mask.begin(), live, 0U);
            if (live == 32) {
                mask[12] = skip_row;
            }
            const auto rows = make_rows_tensor(dev, mask);
            for (auto valid : {prefix, vocab}) {
                const std::uint32_t k = valid == prefix ? 1 : 64;
                CAPTURE(live);
                CAPTURE(valid);
                CAPTURE(k);
                const auto rec = make_records_tensor(dev, k);
                head_topk(x, w.codes, rows, valid, k, rec, logits, cfg);
                const auto records = rec.to_vector<std::uint32_t>();
                check_records_against_precomputed(records, valid == prefix ? ref_prefix : ref_vocab, mask, k);
                CHECK(records.front() == (valid == prefix ? width - 1 : vocab - 1));
                const auto only = make_records_tensor(dev, k);
                head_topk(x, w.codes, rows, valid, k, only, std::nullopt, cfg);
                CHECK(only.to_vector<std::uint32_t>() == records);
            }
        }
    }

    TEST_CASE("smoke: multi-chunk DsKMajor bf16 matches ds::Linear + ttnn::argmax + host top-k") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t num_chunks = 2;
        constexpr std::uint32_t vocab = 1000;  // 2 chunks * 16 tiles * 32 = 1024 cols (24 padding cols)
        constexpr std::uint32_t topk = 20;

        const auto ds_plan = ttiom::dense::ds::plan(
            K, 1024, 2, num_chunks, ttiom::dense::ds::device_facts(dev), DataType::FLOAT32, DataType::BFLOAT16);
        const std::uint32_t chunk_cols = ds_plan.chunk_tiles * 32;
        const std::uint32_t total_cols = num_chunks * chunk_cols;

        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<bfloat16> x_host(32U * K);
        for (auto& v : x_host) {
            v = bfloat16(dist(rng));
        }
        const Tensor x = make_bf16_tile_tensor(dev, x_host, ttnn::Shape({1, 1, 32, K}));

        std::vector<Tensor> chunks;
        chunks.reserve(num_chunks);
        for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
            std::vector<float> w_host(std::size_t{K} * chunk_cols);
            for (auto& v : w_host) {
                v = dist(rng);
            }
            chunks.push_back(make_ds_chunk_tensor(dev, w_host, K, chunk_cols, DataType::BFLOAT16, ds_plan));
        }

        // Reference: ds::Linear over the same chunks and x.
        ttiom::dense::ds::Linear ref_lin(dev, ds_plan, 32, MathFidelity::HiFi4, DataType::FLOAT32);
        const Tensor ref_logits = make_fp32_logits_tensor(dev, total_cols);
        std::vector<Tensor> ref_outs;
        ref_outs.reserve(num_chunks);
        for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
            ref_outs.push_back(ttiom::dense::page_view(
                ref_logits, ttnn::Shape({1, 1, 32, chunk_cols}), std::uint64_t{ch} * ds_plan.chunk_tiles));
        }
        ref_lin.run(x, chunks, ref_outs);
        const auto ref_rm = ttnn::untilize(ref_logits).to_vector<float>();

        // Activate rows 0, 5, 17, 31; skip all others.
        std::vector<std::uint32_t> rows_vec(32, ttiom::ops::skip_row);
        for (const std::uint32_t r : {0U, 5U, 17U, 31U}) {
            rows_vec[r] = r;
        }
        const Tensor rows = make_rows_tensor(dev, rows_vec);

        // 1) Without logits.
        {
            const Tensor records = make_records_tensor(dev, topk);
            head_topk(x, chunks, rows, vocab, topk, records);
            const auto rec_vec = records.to_vector<std::uint32_t>();
            verify_records_against_ref(rec_vec, ref_rm, rows_vec, total_cols, vocab, topk, dev);
        }

        // 2) With logits: bitwise equal to ds::Linear.
        {
            const Tensor records = make_records_tensor(dev, topk);
            const Tensor got_logits = make_fp32_logits_tensor(dev, total_cols);
            head_topk(x, chunks, rows, vocab, topk, records, got_logits);
            const auto rec_vec = records.to_vector<std::uint32_t>();
            verify_records_against_ref(rec_vec, ref_rm, rows_vec, total_cols, vocab, topk, dev);

            const auto got_rm = ttnn::untilize(got_logits).to_vector<float>();
            REQUIRE(got_rm.size() == ref_rm.size());
            std::size_t diff_bits = 0;
            for (std::size_t i = 0; i < ref_rm.size(); ++i) {
                if (std::bit_cast<std::uint32_t>(got_rm[i]) != std::bit_cast<std::uint32_t>(ref_rm[i])) {
                    ++diff_bits;
                }
            }
            CHECK(diff_bits == 0);
        }
    }

    TEST_CASE("full vocab [2048 x 248320] bf16 and bfp8_b: 1 & 32 rows, k in {1, 20, 64}, Exact logits") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048;
        constexpr std::uint32_t vocab = 248320;

        std::uint32_t seed = 0x1234'5678u;
        std::vector<bfloat16> x_host(32U * K);
        for (auto& v : x_host) {
            v = bfloat16(fast_unit_float(seed) * 0.25f);
        }
        const Tensor x = make_bf16_tile_tensor(dev, x_host, ttnn::Shape({1, 1, 32, K}));

        std::vector<std::uint32_t> rows_1_vec(32, ttiom::ops::skip_row);
        rows_1_vec[13] = 13;
        const Tensor rows_1 = make_rows_tensor(dev, rows_1_vec);

        std::vector<std::uint32_t> rows_32_vec(32);
        for (std::uint32_t r = 0; r < 32; ++r) {
            rows_32_vec[r] = r;
        }
        const Tensor rows_32 = make_rows_tensor(dev, rows_32_vec);

        for (const auto [w_dtype, num_chunks] :
             std::vector<std::pair<DataType, std::uint32_t>>{{DataType::BFLOAT16, 7U}, {DataType::BFLOAT8_B, 5U}}) {
            CAPTURE(w_dtype);
            CAPTURE(num_chunks);
            const auto ds_plan = ttiom::dense::ds::plan(
                K, vocab, 2, num_chunks, ttiom::dense::ds::device_facts(dev), DataType::FLOAT32, w_dtype);
            const std::uint32_t chunk_cols = ds_plan.chunk_tiles * 32U;
            const std::uint32_t total_cols = num_chunks * chunk_cols;

            std::vector<Tensor> chunks;
            chunks.reserve(num_chunks);
            for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
                chunks.push_back(make_fast_random_ds_chunk(dev, K, chunk_cols, w_dtype, ds_plan, seed));
            }

            // Reference: ds::Linear over the same chunks and x.
            ttiom::dense::ds::Linear ref_lin(dev, ds_plan, 32, MathFidelity::HiFi4, DataType::FLOAT32);
            const Tensor ref_logits = make_fp32_logits_tensor(dev, total_cols);
            std::vector<Tensor> ref_outs;
            ref_outs.reserve(num_chunks);
            for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
                ref_outs.push_back(ttiom::dense::page_view(
                    ref_logits, ttnn::Shape({1, 1, 32, chunk_cols}), std::uint64_t{ch} * ds_plan.chunk_tiles));
            }
            ref_lin.run(x, chunks, ref_outs);
            const auto ref_rm = ttnn::untilize(ref_logits).to_vector<float>();
            const PrecomputedRef ref = precompute_ref(ref_rm, total_cols, vocab, dev);

            for (const std::uint32_t k : {1U, 20U, 64U}) {
                CAPTURE(k);
                // 1 reduced row.
                {
                    const Tensor rec = make_records_tensor(dev, k);
                    head_topk(x, chunks, rows_1, vocab, k, rec);
                    check_records_against_precomputed(rec.to_vector<std::uint32_t>(), ref, rows_1_vec, k);
                }
                // 32 reduced rows (also verify bitwise logits equality at k = 64).
                {
                    const Tensor rec = make_records_tensor(dev, k);
                    if (k == 64U) {
                        const Tensor got_logits = make_fp32_logits_tensor(dev, total_cols);
                        head_topk(x, chunks, rows_32, vocab, k, rec, got_logits);
                        check_records_against_precomputed(rec.to_vector<std::uint32_t>(), ref, rows_32_vec, k);
                        const auto got_rm = ttnn::untilize(got_logits).to_vector<float>();
                        REQUIRE(got_rm.size() == ref_rm.size());
                        std::size_t diff_bits = 0;
                        for (std::size_t i = 0; i < ref_rm.size(); ++i) {
                            if (std::bit_cast<std::uint32_t>(got_rm[i]) != std::bit_cast<std::uint32_t>(ref_rm[i])) {
                                ++diff_bits;
                            }
                        }
                        CHECK(diff_bits == 0);
                    } else {
                        head_topk(x, chunks, rows_32, vocab, k, rec);
                        check_records_against_precomputed(rec.to_vector<std::uint32_t>(), ref, rows_32_vec, k);
                    }
                }
            }
        }
    }

    TEST_CASE("planted edge cases: ties, +/-0, +/-inf, NaN, last valid col, decoy past vocab, prefix") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t num_chunks = 2;
        constexpr std::uint32_t full_cols = 1024;
        constexpr std::uint32_t vocab = 997;  // non-multiple-of-32 vocab with 27 padding cols
        constexpr std::uint32_t topk = 8;

        const auto ds_plan = ttiom::dense::ds::plan(
            K, full_cols, 2, num_chunks, ttiom::dense::ds::device_facts(dev), DataType::FLOAT32, DataType::BFLOAT16);
        const std::uint32_t chunk_cols = ds_plan.chunk_tiles * 32U;

        // Craft x so each active row selects one of the 6 planted K rows of W (one-hot in k = pat):
        // logits[r, c] = x[r, pat] * W[pat, c].
        // Plant 3 copies of the 6 edge cases across 18 active rows (0..5, 7..12, 16..21) with cyclic pattern shifts
        // so that when > 8 rows are active (3-way helper split), every edge pattern lands on all three roles
        // (ROLE = 0 worker BRISC, ROLE = 1 helper BRISC, ROLE = 2 helper NCRISC), while 14 rows remain skipped.
        struct PlantedRow {
            std::uint32_t row;
            std::uint32_t pat;
        };
        const std::vector<PlantedRow> planted_18 = {
            // Copy 0 (ai = 0..5): pat 0..5 -> roles 0,1,2,0,1,2
            {0, 0},
            {1, 1},
            {2, 2},
            {3, 3},
            {4, 4},
            {5, 5},
            // Copy 1 (ai = 6..11): pat 5,0,1,2,3,4 -> each pat shifted by +1 role
            {7, 5},
            {8, 0},
            {9, 1},
            {10, 2},
            {11, 3},
            {12, 4},
            // Copy 2 (ai = 12..17): pat 4,5,0,1,2,3 -> each pat shifted by +2 roles (also exercises rows >= 16)
            {16, 4},
            {17, 5},
            {18, 0},
            {19, 1},
            {20, 2},
            {21, 3},
        };
        std::vector<bfloat16> x_host(32U * K, bfloat16(0.0f));
        for (const auto& pr : planted_18) {
            x_host[pr.row * K + pr.pat] = bfloat16(1.0f);
        }
        const Tensor x = make_bf16_tile_tensor(dev, x_host, ttnn::Shape({1, 1, 32, K}));

        std::vector<float> w_full(std::size_t{K} * full_cols, -10.0f);
        // Row 0: duplicate ties (exact equal values at cols 17, 513, 900 -> 17 must win) + decoy at col vocab (997).
        w_full[0 * full_cols + 17] = 7.5f;
        w_full[0 * full_cols + 513] = 7.5f;
        w_full[0 * full_cols + 900] = 7.5f;
        w_full[0 * full_cols + vocab] = 100.0f;  // decoy past vocab!
        w_full[0 * full_cols + full_cols - 1] = 200.0f;

        // Row 1: maximum in the exact last valid column (vocab - 1 = 996), plus decoy at vocab (997).
        w_full[1 * full_cols + (vocab - 1)] = 42.0f;
        w_full[1 * full_cols + vocab] = 99.0f;

        // Row 2: +0.0 and -0.0 ties (all others negative): lower id must win.
        w_full[2 * full_cols + 35] = -0.0f;
        w_full[2 * full_cols + 70] = +0.0f;
        w_full[2 * full_cols + 600] = -0.0f;

        // Row 3: +inf at cols 40 and 800 -> top1_id == 40, nonfinite_count == 2.
        w_full[3 * full_cols + 40] = std::numeric_limits<float>::infinity();
        w_full[3 * full_cols + 800] = std::numeric_limits<float>::infinity();
        w_full[3 * full_cols + vocab] = std::numeric_limits<float>::quiet_NaN();  // past vocab: must NOT be counted!

        // Row 4: -inf everywhere in [0, vocab) -> top1_id == 0, nonfinite_count == vocab.
        for (std::uint32_t c = 0; c < vocab; ++c) {
            w_full[4 * full_cols + c] = -std::numeric_limits<float>::infinity();
        }

        // Row 5: +inf at col 10, quiet_NaN in W at cols 200 and 600 (verifies exact parity with ds::Linear +
        // ttnn::argmax and nonfinite_count == 3; IEEE NaN ordering is also verified directly in op_head_topk_host).
        w_full[5 * full_cols + 10] = std::numeric_limits<float>::infinity();
        w_full[5 * full_cols + 200] = std::numeric_limits<float>::quiet_NaN();
        w_full[5 * full_cols + 600] = std::numeric_limits<float>::quiet_NaN();

        std::vector<Tensor> chunks;
        chunks.reserve(num_chunks);
        for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
            std::vector<float> w_ch(std::size_t{K} * chunk_cols);
            for (std::uint32_t r = 0; r < K; ++r) {
                std::copy_n(
                    w_full.data() + std::size_t{r} * full_cols + ch * chunk_cols,
                    chunk_cols,
                    w_ch.data() + std::size_t{r} * chunk_cols);
            }
            chunks.push_back(make_ds_chunk_tensor(dev, w_ch, K, chunk_cols, DataType::BFLOAT16, ds_plan));
        }

        ttiom::dense::ds::Linear ref_lin(dev, ds_plan, 32, MathFidelity::HiFi4, DataType::FLOAT32);
        const Tensor ref_logits = make_fp32_logits_tensor(dev, full_cols);
        std::vector<Tensor> ref_outs;
        for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
            ref_outs.push_back(ttiom::dense::page_view(
                ref_logits, ttnn::Shape({1, 1, 32, chunk_cols}), std::uint64_t{ch} * ds_plan.chunk_tiles));
        }
        ref_lin.run(x, chunks, ref_outs);
        const auto ref_rm = ttnn::untilize(ref_logits).to_vector<float>();

        std::vector<std::uint32_t> rows_6_vec(32, ttiom::ops::skip_row);
        for (std::uint32_t r = 0; r < 6; ++r) {
            rows_6_vec[r] = r;
        }
        const Tensor rows_6 = make_rows_tensor(dev, rows_6_vec);

        std::vector<std::uint32_t> rows_18_vec(32, ttiom::ops::skip_row);
        for (const auto& pr : planted_18) {
            rows_18_vec[pr.row] = pr.row;
        }
        const Tensor rows_18 = make_rows_tensor(dev, rows_18_vec);

        auto check_planted_expected = [&](const std::vector<std::uint32_t>& rec_vec,
                                          const std::vector<PlantedRow>& active_rows) {
            const std::uint32_t w = 2U + 2U * topk;
            for (const auto& pr : active_rows) {
                CAPTURE(pr.row);
                CAPTURE(pr.pat);
                switch (pr.pat) {
                    case 0: CHECK(rec_vec[pr.row * w + 0] == 17U); break;         // tie -> lowest id
                    case 1: CHECK(rec_vec[pr.row * w + 0] == vocab - 1U); break;  // last valid col, decoy ignored
                    case 2: CHECK(rec_vec[pr.row * w + 0] == 35U); break;         // -0/+0 tie -> lowest id
                    case 3:
                        CHECK(rec_vec[pr.row * w + 0] == 40U);  // +inf tie
                        CHECK(rec_vec[pr.row * w + 1] == 2U);   // NaN past vocab not counted
                        break;
                    case 4:
                        CHECK(rec_vec[pr.row * w + 0] == 0U);     // all -inf -> col 0
                        CHECK(rec_vec[pr.row * w + 1] == vocab);  // all -inf count == vocab
                        break;
                    case 5: CHECK(rec_vec[pr.row * w + 1] == 3U); break;  // 3 non-finite scores (+inf / NaN)
                }
            }
        };

        // 1) Non-helper path (6 active rows <= 8) and 3-way helper path (18 active rows > 8) at vocab 997.
        {
            const Tensor rec6 = make_records_tensor(dev, topk);
            head_topk(x, chunks, rows_6, vocab, topk, rec6);
            const auto rec6_vec = rec6.to_vector<std::uint32_t>();
            verify_records_against_ref(rec6_vec, ref_rm, rows_6_vec, full_cols, vocab, topk, dev);
            check_planted_expected(rec6_vec, std::vector<PlantedRow>(planted_18.begin(), planted_18.begin() + 6));

            const Tensor rec18 = make_records_tensor(dev, topk);
            head_topk(x, chunks, rows_18, vocab, topk, rec18);
            const auto rec18_vec = rec18.to_vector<std::uint32_t>();
            verify_records_against_ref(rec18_vec, ref_rm, rows_18_vec, full_cols, vocab, topk, dev);
            check_planted_expected(rec18_vec, planted_18);
        }

        // 2) Vocabulary prefix (vocab = 300, partial tile strictly inside chunk 0; chunk 1 skipped) on both paths.
        {
            constexpr std::uint32_t prefix_vocab = 300;
            const Tensor rec6 = make_records_tensor(dev, topk);
            head_topk(x, chunks, rows_6, prefix_vocab, topk, rec6);
            verify_records_against_ref(
                rec6.to_vector<std::uint32_t>(), ref_rm, rows_6_vec, full_cols, prefix_vocab, topk, dev);

            const Tensor rec18 = make_records_tensor(dev, topk);
            head_topk(x, chunks, rows_18, prefix_vocab, topk, rec18);
            verify_records_against_ref(
                rec18.to_vector<std::uint32_t>(), ref_rm, rows_18_vec, full_cols, prefix_vocab, topk, dev);
        }
    }

    TEST_CASE("BankLocalNMajor, bfp4_b LoFi, bfp8_b HiFi2, m_live=1..4, and invalid Q8Code scales") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t num_chunks = 2;
        constexpr std::uint32_t chunk_cols = 512;
        constexpr std::uint32_t total_cols = num_chunks * chunk_cols;
        constexpr std::uint32_t vocab = 900;
        constexpr std::uint32_t topk = 16;

        std::uint32_t seed = 0xCAFE'BABEu;
        std::vector<bfloat16> x_host(32U * K);
        for (auto& v : x_host) {
            v = bfloat16(fast_unit_float(seed) * 0.25f);
        }
        const Tensor x = make_bf16_tile_tensor(dev, x_host, ttnn::Shape({1, 1, 32, K}));

        std::vector<std::vector<float>> w_chunks_rm(num_chunks, std::vector<float>(std::size_t{K} * chunk_cols));
        for (auto& w : w_chunks_rm) {
            for (auto& v : w) {
                v = fast_unit_float(seed) * 0.25f;
            }
        }

        // Independent FP32 host matmul reference: host_ref_rm[r, ch * chunk_cols + c] = x[r, :] . W_ch[:, c].
        std::vector<float> host_ref_rm(std::size_t{32} * total_cols, 0.0f);
        for (std::uint32_t r = 0; r < 4; ++r) {
            for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
                const float* w_ch = w_chunks_rm[ch].data();
                for (std::uint32_t c = 0; c < chunk_cols; ++c) {
                    float acc = 0.0f;
                    for (std::uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<float>(x_host[r * K + k]) * w_ch[std::size_t{k} * chunk_cols + c];
                    }
                    host_ref_rm[std::size_t{r} * total_cols + ch * chunk_cols + c] = acc;
                }
            }
        }

        auto check_logits_against_host = [&](const std::vector<float>& got_rm,
                                             const std::vector<std::uint32_t>& rows_vec,
                                             float max_abs_tol,
                                             double min_cos_sim) {
            REQUIRE(got_rm.size() == host_ref_rm.size());
            for (std::uint32_t r = 0; r < 32; ++r) {
                if (rows_vec[r] == ttiom::ops::skip_row) {
                    continue;
                }
                CAPTURE(r);
                double dot = 0.0;
                double norm_g = 0.0;
                double norm_r = 0.0;
                float max_abs = 0.0f;
                for (std::uint32_t c = 0; c < total_cols; ++c) {
                    const float g = got_rm[std::size_t{r} * total_cols + c];
                    const float h = host_ref_rm[std::size_t{r} * total_cols + c];
                    dot += static_cast<double>(g) * static_cast<double>(h);
                    norm_g += static_cast<double>(g) * static_cast<double>(g);
                    norm_r += static_cast<double>(h) * static_cast<double>(h);
                    max_abs = std::max(max_abs, std::fabs(g - h));
                }
                REQUIRE(norm_g > 0.0);
                REQUIRE(norm_r > 0.0);
                const double cos_sim = dot / (std::sqrt(norm_g) * std::sqrt(norm_r));
                CHECK(cos_sim >= min_cos_sim);
                CHECK(max_abs <= max_abs_tol);
            }
        };

        // 1. BankLocalNMajor at bf16 with m_live = 1 and m_live = 4, verified against dense_stream and host matmul.
        {
            std::vector<Tensor> nm_chunks;
            for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
                nm_chunks.push_back(make_nmajor_chunk_tensor(dev, w_chunks_rm[ch], K, chunk_cols, DataType::BFLOAT16));
            }
            const Tensor got_logits = make_fp32_logits_tensor(dev, total_cols);
            const Tensor ds_ref_logits = make_fp32_logits_tensor(dev, total_cols);
            for (const std::uint32_t m_live : {1U, 4U}) {
                CAPTURE(m_live);
                std::vector<std::uint32_t> rows_vec(32, ttiom::ops::skip_row);
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    rows_vec[r] = r;
                }
                const Tensor rows = make_rows_tensor(dev, rows_vec);
                const Tensor rec = make_records_tensor(dev, topk);
                HeadTopkConfig cfg;
                cfg.weight_layout = HeadTopkWeightLayout::BankLocalNMajor;
                cfg.fidelity = MathFidelity::HiFi4;
                cfg.m_live = m_live;
                head_topk(x, nm_chunks, rows, vocab, topk, rec, got_logits, cfg);
                const auto logits_rm = ttnn::untilize(got_logits).to_vector<float>();

                // Independent reference 1: ttiom::ops::dense_stream per chunk.
                DenseStreamConfig ds_cfg;
                ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
                ds_cfg.placement = DenseStreamPlacement::Direct16c;
                ds_cfg.fidelity = MathFidelity::HiFi4;
                ds_cfg.m_live = m_live;
                for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
                    const Tensor out_view = ttiom::dense::page_view(
                        ds_ref_logits, ttnn::Shape({1, 1, 32, chunk_cols}), std::uint64_t{ch} * (chunk_cols / 32U));
                    dense_stream(x, nm_chunks[ch], out_view, ds_cfg);
                }
                const auto ds_ref_rm = ttnn::untilize(ds_ref_logits).to_vector<float>();
                REQUIRE(logits_rm.size() == ds_ref_rm.size());
                std::size_t ds_diff_bits = 0;
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    for (std::uint32_t c = 0; c < total_cols; ++c) {
                        const std::size_t idx = std::size_t{r} * total_cols + c;
                        if (std::bit_cast<std::uint32_t>(logits_rm[idx]) !=
                            std::bit_cast<std::uint32_t>(ds_ref_rm[idx])) {
                            ++ds_diff_bits;
                        }
                    }
                }
                CHECK(ds_diff_bits == 0);

                // Independent reference 2: host FP32 matmul.
                check_logits_against_host(logits_rm, rows_vec, 0.05f, 0.9995);
                verify_records_against_ref(
                    rec.to_vector<std::uint32_t>(), ds_ref_rm, rows_vec, total_cols, vocab, topk, dev);
            }
        }

        // 2. bfp4_b + LoFi and bfp8_b + HiFi2 on DsKMajor, verified against host FP32 matmul before checking records.
        const auto bf16_ds_plan = ttiom::dense::ds::plan(
            K, total_cols, 2, num_chunks, ttiom::dense::ds::device_facts(dev), DataType::FLOAT32, DataType::BFLOAT16);
        for (const auto [dt, fid, max_abs_tol, min_cos_sim] :
             std::vector<std::tuple<DataType, MathFidelity, float, double>>{
                 {DataType::BFLOAT4_B, MathFidelity::LoFi, 0.6f, 0.90},
                 {DataType::BFLOAT8_B, MathFidelity::HiFi2, 0.1f, 0.99}}) {
            CAPTURE(dt);
            CAPTURE(fid);
            std::vector<Tensor> chunks;
            for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
                chunks.push_back(make_ds_chunk_tensor(dev, w_chunks_rm[ch], K, chunk_cols, dt, bf16_ds_plan));
            }
            std::vector<std::uint32_t> rows_vec(32, ttiom::ops::skip_row);
            rows_vec[0] = 0;
            rows_vec[3] = 3;
            const Tensor rows = make_rows_tensor(dev, rows_vec);
            const Tensor rec = make_records_tensor(dev, topk);
            const Tensor got_logits = make_fp32_logits_tensor(dev, total_cols);
            HeadTopkConfig cfg;
            cfg.fidelity = fid;
            cfg.m_live = 4;
            head_topk(x, chunks, rows, vocab, topk, rec, got_logits, cfg);
            const auto logits_rm = ttnn::untilize(got_logits).to_vector<float>();
            check_logits_against_host(logits_rm, rows_vec, max_abs_tol, min_cos_sim);
            verify_records_against_ref(
                rec.to_vector<std::uint32_t>(), logits_rm, rows_vec, total_cols, vocab, topk, dev);

            // Code tiles cannot double as scale strips.
            if (dt == DataType::BFLOAT8_B) {
                HeadTopkConfig q8_cfg;
                q8_cfg.weight_format = WeightFormat::Q8Code;
                q8_cfg.scales = chunks;
                CHECK_THROWS_AS(
                    head_topk(x, chunks, rows, vocab, topk, rec, std::nullopt, q8_cfg), std::invalid_argument);
            }
        }
    }

    TEST_CASE("Q8Code cache hits rebind all chunks and trace reads updated inputs") {
        auto& dev = ttiom::test::dense::device();
        auto input = [&](float v) {
            return make_bf16_tile_tensor(
                dev, std::vector<bfloat16>(32 * 256, bfloat16(v)), ttnn::Shape({1, 1, 32, 256}));
        };
        const auto a = constant_head(dev, 1, 0.5f);
        const auto b = constant_head(dev, 3, 2.f);
        const auto xa = input(1.f), xb = input(2.f);
        const auto ra = make_records_tensor(dev, 1), rb = make_records_tensor(dev, 1);
        const auto la = make_fp32_logits_tensor(dev, 1024), lb = make_fp32_logits_tensor(dev, 1024);
        std::vector<std::uint32_t> mask(32, skip_row);
        mask[0] = 0;
        const auto rows_a = make_rows_tensor(dev, mask);
        mask[0] = skip_row;
        mask[1] = 1;
        const auto rows_b = make_rows_tensor(dev, mask);
        head_topk(xa, a.codes, rows_a, 1000, 1, ra, la, a.config(2));
        const auto before = ra.to_vector<std::uint32_t>();
        const auto before_logits = ttnn::untilize(la).to_vector<float>();
        const auto entries = dev.num_program_cache_entries();
        auto launch = [&] { head_topk(xb, b.codes, rows_b, 1000, 1, rb, lb, b.config(2)); };
        ttiom::test::dense::expect_no_allocation(dev, launch);
        CHECK(dev.num_program_cache_entries() == entries);
        const auto result = rb.to_vector<std::uint32_t>();
        CHECK(result[0] == 0xdeadbeefU);
        CHECK(result[4] == 512);
        CHECK(result[6] == f32_bits(6144.f));
        const auto got = ttnn::untilize(lb).to_vector<float>();
        CHECK(got[1024] == 3072.f);
        CHECK(got[1536] == 6144.f);
        namespace trace = ttnn::operations::trace;
        const auto tid = trace::begin_trace_capture(&dev, std::nullopt);
        launch();
        trace::end_trace_capture(&dev, tid, std::nullopt);
        CHECK(dev.num_program_cache_entries() == entries);
        ttnn::copy(xa, xb);
        for (std::size_t i = 0; i < 2; ++i) {
            ttnn::copy(a.codes[i], b.codes[i]);
            ttnn::copy(a.scales[1 - i], b.scales[i]);
        }
        ttiom::test::dense::expect_no_allocation(dev, [&] { trace::execute_trace(&dev, tid, std::nullopt, true); });
        trace::release_trace(&dev, tid);
        const auto replay = rb.to_vector<std::uint32_t>();
        CHECK(replay[4] == 0);
        CHECK(replay[6] == f32_bits(256.f));
        const auto changed = ttnn::untilize(lb).to_vector<float>();
        CHECK(changed[1024] == 256.f);
        CHECK(changed[1536] == 128.f);
        CHECK(ra.to_vector<std::uint32_t>() == before);
        const auto after_logits = ttnn::untilize(la).to_vector<float>();
        CHECK(std::equal(before_logits.begin(), before_logits.begin() + 2048, after_logits.begin()));
    }

    TEST_CASE("runtime invariants: zero allocation, single program, cache hit with mutated rows, trace replay") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t num_chunks = 2;
        constexpr std::uint32_t full_cols = 1024;
        constexpr std::uint32_t vocab = 1000;
        constexpr std::uint32_t topk = 16;

        const auto ds_plan = ttiom::dense::ds::plan(
            K, full_cols, 2, num_chunks, ttiom::dense::ds::device_facts(dev), DataType::FLOAT32, DataType::BFLOAT16);
        const std::uint32_t chunk_cols = ds_plan.chunk_tiles * 32U;

        std::uint32_t seed = 0x55AA'1234u;
        std::vector<bfloat16> x_host(32U * K);
        for (auto& v : x_host) {
            v = bfloat16(fast_unit_float(seed) * 0.25f);
        }
        const Tensor x = make_bf16_tile_tensor(dev, x_host, ttnn::Shape({1, 1, 32, K}));

        std::vector<Tensor> chunks;
        for (std::uint32_t ch = 0; ch < num_chunks; ++ch) {
            std::vector<float> w_host(std::size_t{K} * chunk_cols);
            for (auto& v : w_host) {
                v = fast_unit_float(seed) * 0.25f;
            }
            chunks.push_back(make_ds_chunk_tensor(dev, w_host, K, chunk_cols, DataType::BFLOAT16, ds_plan));
        }

        std::vector<std::uint32_t> rows_a_vec(32, ttiom::ops::skip_row);
        rows_a_vec[2] = 2;
        const Tensor rows_a = make_rows_tensor(dev, rows_a_vec);

        std::vector<std::uint32_t> rows_b_vec(32, ttiom::ops::skip_row);
        rows_b_vec[19] = 19;
        const Tensor rows_b = make_rows_tensor(dev, rows_b_vec);

        const Tensor rec_a = make_records_tensor(dev, topk);
        const Tensor rec_b = make_records_tensor(dev, topk);
        const Tensor logits = make_fp32_logits_tensor(dev, full_cols);

        // 1. Single device program (program cache grows by at most 1; 0 on cache hit with mutated rows/records).
        const std::size_t before = dev.num_program_cache_entries();
        head_topk(x, chunks, rows_a, vocab, topk, rec_a);
        const std::size_t after_first = dev.num_program_cache_entries();
        CHECK(after_first - before <= 1);

        head_topk(x, chunks, rows_b, vocab, topk, rec_b);
        const std::size_t after_second = dev.num_program_cache_entries();
        CHECK(after_second == after_first);

        // 2. Zero allocations on steady-state calls (both without and with logits).
        ttiom::test::dense::expect_no_allocation(dev, [&] { head_topk(x, chunks, rows_a, vocab, topk, rec_a); });
        head_topk(x, chunks, rows_a, vocab, topk, rec_a, logits);
        ttiom::test::dense::expect_no_allocation(
            dev, [&] { head_topk(x, chunks, rows_a, vocab, topk, rec_a, logits); });

        // 3. Trace replay matches eager output bit for bit (both <= 8 active rows and > 8 helper-core path).
        const auto eager_rec = rec_a.to_vector<std::uint32_t>();
        const Tensor trace_rec = make_records_tensor(dev, topk);
        head_topk(x, chunks, rows_a, vocab, topk, trace_rec);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, std::nullopt);
        head_topk(x, chunks, rows_a, vocab, topk, trace_rec);
        ttnn::operations::trace::end_trace_capture(&dev, tid, std::nullopt);
        ttnn::operations::trace::execute_trace(&dev, tid, std::nullopt, true);
        ttnn::operations::trace::release_trace(&dev, tid);

        CHECK(trace_rec.to_vector<std::uint32_t>() == eager_rec);

        // Helper-core (> 8 active rows) cache hit, zero allocation, and repeated trace replay (semaphore resets).
        std::vector<std::uint32_t> rows_many_vec(32, ttiom::ops::skip_row);
        for (std::uint32_t r = 0; r < 32; r += 2) {
            rows_many_vec[r] = r;  // 16 active rows (> kHelperThreshold = 8)
        }
        const Tensor rows_many = make_rows_tensor(dev, rows_many_vec);
        const Tensor eager_many = make_records_tensor(dev, topk);
        const std::size_t before_many = dev.num_program_cache_entries();
        head_topk(x, chunks, rows_many, vocab, topk, eager_many);
        CHECK(dev.num_program_cache_entries() == before_many);
        ttiom::test::dense::expect_no_allocation(
            dev, [&] { head_topk(x, chunks, rows_many, vocab, topk, eager_many); });
        const auto eager_many_vec = eager_many.to_vector<std::uint32_t>();

        const Tensor trace_many = make_records_tensor(dev, topk);
        head_topk(x, chunks, rows_many, vocab, topk, trace_many);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

        const auto tid_many = ttnn::operations::trace::begin_trace_capture(&dev, std::nullopt);
        head_topk(x, chunks, rows_many, vocab, topk, trace_many);
        ttnn::operations::trace::end_trace_capture(&dev, tid_many, std::nullopt);
        for (int replay = 0; replay < 3; ++replay) {
            ttnn::operations::trace::execute_trace(&dev, tid_many, std::nullopt, true);
        }
        ttnn::operations::trace::release_trace(&dev, tid_many);

        CHECK(trace_many.to_vector<std::uint32_t>() == eager_many_vec);

        // 4. Chunk shard-shape mismatch on chunk[1] is rejected.
        {
            const auto& mc0 = chunks[0].memory_config();
            auto bad_ss = *mc0.shard_spec();
            bad_ss.shape[1] += 32U;
            const MemoryConfig bad_mc(
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::DRAM, bad_ss);
            const TensorSpec bad_spec(
                chunks[0].logical_shape(), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), bad_mc));
            const std::size_t n_elems = chunks[0].logical_volume();
            const Tensor bad_chunk = Tensor::from_vector(std::vector<float>(n_elems, 0.0f), bad_spec, &dev);
            const std::vector<Tensor> bad_chunks = {chunks[0], bad_chunk};
            CHECK_THROWS_AS(head_topk(x, bad_chunks, rows_a, vocab, topk, rec_a), std::invalid_argument);
        }
    }

}  // TEST_SUITE("device")
