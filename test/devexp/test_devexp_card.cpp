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
#include <span>
#include <stdexcept>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "devexp/tables.hpp"
#include "device_fixture.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/ops/bfp4_expert_down.hpp"
#include "ttiom/ops/bfp4_expert_gate_up.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/ops/slot_sum.hpp"

namespace {

using namespace ttiom;

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

// Generate deterministic 576 B N-major kn Bfp4_b slot pages and simultaneously decode them to [N, K] fp32.
struct Bfp4SlotData {
    std::vector<std::uint32_t> words;        // [slots, kt*nt, 144]
    std::vector<std::vector<float>> ref_nk;  // per slot [N, K]
};

Bfp4SlotData make_bfp4_slots(int slots, int rows_n, int cols_k, std::uint64_t seed, std::uint8_t base_exp = 124U) {
    const int nt = rows_n / 32;
    const int kt = cols_k / 32;
    const std::size_t pages = static_cast<std::size_t>(nt) * kt;
    Bfp4SlotData out;
    out.words.resize(static_cast<std::size_t>(slots) * pages * ops::kBfp4PageWords, 0U);
    out.ref_nk.resize(static_cast<std::size_t>(slots));
    std::uint64_t rng = seed;

    for (int s = 0; s < slots; ++s) {
        auto& w = out.ref_nk[static_cast<std::size_t>(s)];
        w.assign(static_cast<std::size_t>(rows_n) * cols_k, 0.0F);
        std::vector<std::uint8_t> raw(pages * ops::kBfp4PageBytes, 0U);
        for (int nt_i = 0; nt_i < nt; ++nt_i) {
            for (int kt_i = 0; kt_i < kt; ++kt_i) {
                std::uint8_t* tile = raw.data() + (static_cast<std::size_t>(nt_i) * kt + kt_i) * ops::kBfp4PageBytes;
                for (int f = 0; f < 4; ++f) {
                    const int k_face = (f / 2) * 16;
                    const int n_face = (f % 2) * 16;
                    for (int fr = 0; fr < 16; ++fr) {
                        const auto e = static_cast<std::uint8_t>(base_exp + (splitmix64(rng) % 2));
                        tile[16 * f + fr] = e;
                        const float scale = std::ldexp(1.0F, static_cast<int>(e) - 129);
                        for (int p = 0; p < 8; ++p) {
                            auto rand_nib = [&]() -> std::uint8_t {
                                const auto mag = static_cast<std::uint8_t>(splitmix64(rng) % 8);
                                const auto sign = (mag != 0 && (splitmix64(rng) & 1U) != 0) ? 8U : 0U;
                                return static_cast<std::uint8_t>(mag | sign);
                            };
                            const std::uint8_t lo = rand_nib();
                            const std::uint8_t hi = rand_nib();
                            tile[64 + 128 * f + 8 * fr + p] = static_cast<std::uint8_t>(lo | (hi << 4U));
                            const int col_k = 32 * kt_i + k_face + fr;
                            const int n0 = 32 * nt_i + n_face + 2 * p;
                            const int n1 = n0 + 1;
                            const float v0 =
                                ((lo & 8U) != 0 ? -static_cast<float>(lo & 7U) : static_cast<float>(lo & 7U)) * scale;
                            const float v1 =
                                ((hi & 8U) != 0 ? -static_cast<float>(hi & 7U) : static_cast<float>(hi & 7U)) * scale;
                            w[static_cast<std::size_t>(n0) * cols_k + col_k] = v0;
                            w[static_cast<std::size_t>(n1) * cols_k + col_k] = v1;
                        }
                    }
                }
            }
        }
        std::memcpy(
            out.words.data() + static_cast<std::size_t>(s) * pages * ops::kBfp4PageWords, raw.data(), raw.size());
    }
    return out;
}

// Fast tiled Bfp4_b slots with decoded FP32 templates (slot s uses template s % n_tpl) for FP64 oracle checks.
struct TiledBfp4Slots {
    std::vector<std::uint32_t> words;        // [slots, pages, 144]
    std::vector<std::vector<float>> ref_nk;  // [n_tpl][N * K]
};

TiledBfp4Slots make_bfp4_tiled_slots(
    int slots, int rows_n, int cols_k, std::uint64_t seed, std::uint8_t base_exp = 120U, int n_tpl = 4) {
    const int actual_tpl = std::min(slots, n_tpl);
    Bfp4SlotData base = make_bfp4_slots(actual_tpl, rows_n, cols_k, seed, base_exp);
    const std::size_t pages = static_cast<std::size_t>(rows_n / 32) * static_cast<std::size_t>(cols_k / 32);
    const std::size_t slot_words = pages * ops::kBfp4PageWords;
    TiledBfp4Slots out;
    out.words.resize(static_cast<std::size_t>(slots) * slot_words, 0U);
    out.ref_nk = std::move(base.ref_nk);
    for (int s = 0; s < slots; ++s) {
        const int t = s % actual_tpl;
        std::memcpy(
            out.words.data() + static_cast<std::size_t>(s) * slot_words,
            base.words.data() + static_cast<std::size_t>(t) * slot_words,
            slot_words * sizeof(std::uint32_t));
    }
    return out;
}

std::vector<float> ref_ffn_rows(
    const std::vector<float>& x,
    std::span<const int> sample_rows,
    int dim,
    int inter,
    const std::vector<HotPick>& picks,
    const TiledBfp4Slots& gate,
    const TiledBfp4Slots& up,
    const TiledBfp4Slots& down,
    float swiglu_limit = 0.0F) {
    std::vector<float> y(sample_rows.size() * static_cast<std::size_t>(dim), 0.0F);
    const std::size_t n_tpl = gate.ref_nk.size();
    std::vector<float> h(static_cast<std::size_t>(inter), 0.0F);
    for (std::size_t si = 0; si < sample_rows.size(); ++si) {
        const int row = sample_rows[si];
        const float* xr = x.data() + static_cast<std::size_t>(row) * dim;
        float* yr = y.data() + si * static_cast<std::size_t>(dim);
        for (const HotPick& p : picks) {
            if (p.row != row) {
                continue;
            }
            const std::size_t tpl = static_cast<std::size_t>(p.slot) % n_tpl;
            const auto& wg = gate.ref_nk[tpl];
            const auto& wu = up.ref_nk[tpl];
            const auto& wd = down.ref_nk[tpl];
            for (int j = 0; j < inter; ++j) {
                double g = 0.0;
                double u = 0.0;
                for (int i = 0; i < dim; ++i) {
                    g += static_cast<double>(xr[i]) * static_cast<double>(wg[static_cast<std::size_t>(j) * dim + i]);
                    u += static_cast<double>(xr[i]) * static_cast<double>(wu[static_cast<std::size_t>(j) * dim + i]);
                }
                if (swiglu_limit > 0.0F) {
                    const double lim = static_cast<double>(swiglu_limit);
                    g = std::min(g, lim);
                    u = std::clamp(u, -lim, lim);
                }
                const double silu = g / (1.0 + std::exp(-g));
                h[static_cast<std::size_t>(j)] = static_cast<float>(static_cast<double>(p.weight) * silu * u);
            }
            for (int o = 0; o < dim; ++o) {
                double acc = 0.0;
                for (int j = 0; j < inter; ++j) {
                    acc += static_cast<double>(h[static_cast<std::size_t>(j)]) *
                           static_cast<double>(wd[static_cast<std::size_t>(o) * inter + j]);
                }
                yr[o] += static_cast<float>(acc);
            }
        }
    }
    return y;
}

std::vector<float> gather_sample_rows(const std::vector<float>& full, std::span<const int> sample_rows, int dim) {
    std::vector<float> out(sample_rows.size() * static_cast<std::size_t>(dim));
    for (std::size_t si = 0; si < sample_rows.size(); ++si) {
        std::memcpy(
            out.data() + si * static_cast<std::size_t>(dim),
            full.data() + static_cast<std::size_t>(sample_rows[si]) * dim,
            static_cast<std::size_t>(dim) * sizeof(float));
    }
    return out;
}

ttnn::Tensor upload_slot_tensor(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& words, int slots, int pages) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, static_cast<std::uint32_t>(slots), static_cast<std::uint32_t>(pages), ops::kBfp4PageWords}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::UINT32,
            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
            tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(words, spec, &dev);
}

ttnn::Tensor make_x_tile(ttnn::MeshDevice& dev, const std::vector<float>& vals, int rows, int cols) {
    std::vector<bfloat16> bf(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bf[i] = bfloat16(vals[i]);
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    auto host = ttnn::Tensor::from_vector(std::move(bf), spec);
    return tt::tt_metal::to_layout(host, ttnn::Layout::TILE).to_device(&dev);
}

std::vector<float> ref_ffn(
    const std::vector<float>& x,
    int n_rows,
    int dim,
    int inter,
    const std::vector<HotPick>& picks,
    const Bfp4SlotData& gate,
    const Bfp4SlotData& up,
    const Bfp4SlotData& down) {
    std::vector<float> y(static_cast<std::size_t>(n_rows) * dim, 0.0F);
    for (const HotPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * dim;
        const auto& wg = gate.ref_nk[static_cast<std::size_t>(p.slot)];
        const auto& wu = up.ref_nk[static_cast<std::size_t>(p.slot)];
        const auto& wd = down.ref_nk[static_cast<std::size_t>(p.slot)];
        std::vector<float> h(static_cast<std::size_t>(inter), 0.0F);
        for (int j = 0; j < inter; ++j) {
            double g = 0.0;
            double u = 0.0;
            for (int i = 0; i < dim; ++i) {
                g += static_cast<double>(xr[i]) * static_cast<double>(wg[static_cast<std::size_t>(j) * dim + i]);
                u += static_cast<double>(xr[i]) * static_cast<double>(wu[static_cast<std::size_t>(j) * dim + i]);
            }
            const double silu = g / (1.0 + std::exp(-g));
            h[static_cast<std::size_t>(j)] = static_cast<float>(static_cast<double>(p.weight) * silu * u);
        }
        float* yr = y.data() + static_cast<std::size_t>(p.row) * dim;
        for (int o = 0; o < dim; ++o) {
            double acc = 0.0;
            for (int j = 0; j < inter; ++j) {
                acc += static_cast<double>(h[static_cast<std::size_t>(j)]) *
                       static_cast<double>(wd[static_cast<std::size_t>(o) * inter + j]);
            }
            yr[o] += static_cast<float>(acc);
        }
    }
    return y;
}

double rel_l2(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

double cosine_sim(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return (na == 0.0 && nb == 0.0) ? 1.0 : dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("devexp card: HotExpertFfn native bfp4_b scan, compact grouped (0xFFFF pad), and prefill parity") {
        ttnn::MeshDevice& dev = test::dense::device();
        constexpr int kDim = 256;  // dim / 32 = 8 == DRAM banks -> enables compact buckets when slots > 8
        constexpr int kInter = 128;
        constexpr int kSlots = 12;  // > 8 -> variant 0 (scan) and variant 1 (compact G=8 with 0xFFFF pad)
        constexpr int kPrefillRows = 64;

        moe::MoeShape shape{};
        shape.backbone_layers = 1;
        shape.experts = kSlots;
        shape.k = 4;
        shape.dim = kDim;
        shape.inter = kInter;
        shape.swiglu_limit = 0.0F;

        const auto hot = static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul);
        // Verify shared-x memory savings: bfp4_slot_matmul scan_bytes matches mxfp4_matmul (no group_x buffer).
        CHECK(
            HotExpertFfn::scan_bytes(shape, kSlots, hot) ==
            HotExpertFfn::scan_bytes(shape, kSlots, &ops::mxfp4_matmul));

        const Bfp4SlotData gate = make_bfp4_slots(kSlots, kInter, kDim, 101);
        const Bfp4SlotData up = make_bfp4_slots(kSlots, kInter, kDim, 202);
        const Bfp4SlotData down = make_bfp4_slots(kSlots, kDim, kInter, 303);

        const int gu_pages = (kInter / 32) * (kDim / 32);
        const int dn_pages = (kDim / 32) * (kInter / 32);
        SlotTensors slots;
        slots.count = kSlots;
        slots.gate = upload_slot_tensor(dev, gate.words, kSlots, gu_pages);
        slots.up = upload_slot_tensor(dev, up.words, kSlots, gu_pages);
        slots.down = upload_slot_tensor(dev, down.words, kSlots, dn_pages);

        HotExpertFfn ffn(dev, shape, hot, kPrefillRows, /*fused_experts=*/false);
        const std::array<std::uint16_t, 1> layer_slots{kSlots};
        ffn.allocate_scan(layer_slots, /*sets=*/1);
        REQUIRE(ffn.variants(0) >= 2);
        const auto ct = ffn.compact_table(0, 1);
        CHECK_FALSE(ct.pad_with_last);  // uses kCompactPad = 0xFFFF

        HotExpertFfn ffn_scan(dev, shape, hot, 32, /*fused_experts=*/false);
        ffn_scan.allocate_scan(layer_slots, /*sets=*/1, /*max_compact_buckets=*/0);
        REQUIRE(ffn_scan.variants(0) == 1);

        // 1. Decode (32 rows, 4 unique slots -> compact bucket with 0xFFFF padding).
        {
            std::vector<float> x_vals(32U * kDim, 0.0F);
            for (int i = 0; i < kDim; ++i) {
                // Quantize x to 1/16 grid (5-bit mantissa, exact under LoFi) so LoFi SrcB truncation stays bounded.
                const float raw = std::sin(static_cast<float>(i + 1) * 0.17F) * 0.5F;
                x_vals[static_cast<std::size_t>(i)] = std::round(raw * 16.0F) / 16.0F;
            }
            const ttnn::Tensor x = make_x_tile(dev, x_vals, 32, kDim);
            const std::vector<HotPick> picks{
                HotPick{.row = 0, .slot = 1, .weight = 0.40F},
                HotPick{.row = 0, .slot = 4, .weight = 0.30F},
                HotPick{.row = 0, .slot = 7, .weight = 0.20F},
                HotPick{.row = 0, .slot = 11, .weight = 0.10F},
            };

            (void)ffn.write_picks(0, 32, picks, 0);
            const int chosen = ffn.variant(0);
            CHECK(chosen == 1);  // compact G=8 selected
            (void)ffn_scan.write_picks(0, 32, picks, 0);
            CHECK(ffn_scan.variant(0) == 0);

            ttnn::Tensor out_compact =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ffn.enqueue(0, slots, x, out_compact, 0, chosen);
            ttnn::Tensor out_scan =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ffn_scan.enqueue(0, slots, x, out_scan, 0, /*variant=*/0);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const std::vector<float> got_compact = out_compact.to_vector<float>();
            const std::vector<float> got_scan = out_scan.to_vector<float>();
            // Scan == compact grouped bit-identical!
            CHECK(std::memcmp(got_compact.data(), got_scan.data(), got_compact.size() * sizeof(float)) == 0);

            const std::vector<float> ref = ref_ffn(x_vals, 32, kDim, kInter, picks, gate, up, down);
            const double err =
                rel_l2(std::span<const float>(got_compact.data(), kDim), std::span<const float>(ref.data(), kDim));
            CAPTURE(err);
            CHECK(err <= 5e-3);
        }

        // 2. Prefill (R = 64 rows).
        {
            std::vector<float> x_vals(static_cast<std::size_t>(kPrefillRows) * kDim);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                const float raw = std::cos(static_cast<float>(i + 1) * 0.09F) * 0.5F;
                x_vals[i] = std::round(raw * 16.0F) / 16.0F;
            }
            const ttnn::Tensor x = make_x_tile(dev, x_vals, kPrefillRows, kDim);
            std::vector<HotPick> picks;
            for (int r = 0; r < kPrefillRows; ++r) {
                for (int j = 0; j < shape.k; ++j) {
                    picks.push_back(HotPick{
                        .row = r,
                        .slot = static_cast<std::int16_t>((r + j * 3) % kSlots),
                        .weight = 0.25F,
                    });
                }
            }
            (void)ffn.write_picks(0, kPrefillRows, picks, 0);
            ttnn::Tensor out_pre = ttnn::zeros(
                ttnn::Shape({1, 1, kPrefillRows, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ffn.enqueue(0, slots, x, out_pre, 0, /*variant=*/0);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const std::vector<float> got = out_pre.to_vector<float>();
            const std::vector<float> ref = ref_ffn(x_vals, kPrefillRows, kDim, kInter, picks, gate, up, down);
            const double err = rel_l2(got, ref);
            CAPTURE(err);
            CHECK(err <= 5e-3);
        }
    }

    TEST_CASE("devexp card: fused bfp4_b compact G in {8..128} x M_live in {1..4}, scan/prefill parity, shared guard") {
        ttnn::MeshDevice& dev = test::dense::device();
        constexpr int kDim = 256;
        constexpr int kInter = 128;
        constexpr int kSlots = 130;  // > 128 -> all 5 compact buckets G in {8, 16, 32, 64, 128} + scan
        constexpr int kPrefillRows = 64;

        moe::MoeShape shape{};
        shape.backbone_layers = 1;
        shape.experts = kSlots;
        shape.k = 4;
        shape.dim = kDim;
        shape.inter = kInter;
        shape.swiglu_limit = 7.0F;

        const auto hot = static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul);
        const Bfp4SlotData gate = make_bfp4_slots(kSlots, kInter, kDim, 1001);
        const Bfp4SlotData up = make_bfp4_slots(kSlots, kInter, kDim, 2002);
        const Bfp4SlotData down = make_bfp4_slots(kSlots, kDim, kInter, 3003);

        const int gu_pages = (kInter / 32) * (kDim / 32);
        const int dn_pages = (kDim / 32) * (kInter / 32);
        SlotTensors slots;
        slots.count = kSlots;
        slots.gate = upload_slot_tensor(dev, gate.words, kSlots, gu_pages);
        slots.up = upload_slot_tensor(dev, up.words, kSlots, gu_pages);
        slots.down = upload_slot_tensor(dev, down.words, kSlots, dn_pages);

        HotExpertFfn fused(dev, shape, hot, kPrefillRows, /*fused_experts=*/true);
        HotExpertFfn unfused(dev, shape, hot, kPrefillRows, /*fused_experts=*/false);
        const std::array<std::uint16_t, 1> layer_slots{kSlots};
        fused.allocate_scan(layer_slots, /*sets=*/1);
        unfused.allocate_scan(layer_slots, /*sets=*/1);
        REQUIRE(fused.variants(0) == 6);  // scan + 5 compact buckets

        std::vector<float> x_vals(32U * kDim, 0.0F);
        std::mt19937 rng_fix(1234U);
        std::normal_distribution<float> norm_fix(0.0F, 1.0F);
        for (float& v : x_vals) {
            v = static_cast<float>(bfloat16(norm_fix(rng_fix)));
        }
        const ttnn::Tensor x = make_x_tile(dev, x_vals, 32, kDim);

        const tt::tt_metal::TensorSpec live_spec(
            ttnn::Shape({1}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        ttnn::Tensor live_rows = ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);
        const auto set_live = [&](std::uint32_t m) {
            const std::uint32_t v = m;
            ttnn::copy_to_device(dev.mesh_command_queue(0), reinterpret_cast<const std::byte*>(&v), live_rows);
        };

        ttnn::Tensor out_fused =
            ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
        ttnn::Tensor out_unfused =
            ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));

        // All 5 compact buckets G in {8, 16, 32, 64, 128} with 0xFFFF padding groups and 0-pick rows,
        // across M_live in {1, 2, 3, 4}.
        constexpr std::array<int, 5> kDistinctPerBucket = {5, 11, 21, 45, 90};
        for (std::size_t bi = 0; bi < kDistinctPerBucket.size(); ++bi) {
            const int expected_variant = static_cast<int>(bi) + 1;
            const int n_distinct = kDistinctPerBucket[bi];
            for (const int m_live : {1, 2, 3, 4}) {
                CAPTURE(bi);
                CAPTURE(n_distinct);
                CAPTURE(m_live);
                set_live(static_cast<std::uint32_t>(m_live));
                std::vector<HotPick> picks;
                // Leave row 1 as a 0-pick row when m_live >= 3 to exercise 0-pick active rows.
                for (int d = 0; d < n_distinct; ++d) {
                    int row = d % m_live;
                    if (m_live >= 3 && row == 1) {
                        row = 0;
                    }
                    const auto slot = static_cast<std::int16_t>((d * 7 + bi * 3) % kSlots);
                    // Avoid duplicate (row, slot).
                    bool dup = false;
                    for (const HotPick& p : picks) {
                        if (p.row == row && p.slot == slot) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        picks.push_back(HotPick{
                            .row = row,
                            .expert = slot,
                            .slot = slot,
                            .weight = 0.05F + 0.01F * static_cast<float>(d % 7)});
                    }
                }
                fused.run(0, slots, x, picks, out_fused, &live_rows);
                unfused.run(0, slots, x, picks, out_unfused, &live_rows);
                REQUIRE(fused.variant(0) == expected_variant);
                REQUIRE(unfused.variant(0) == expected_variant);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const std::vector<float> got_f = out_fused.to_vector<float>();
                const std::vector<float> got_u = out_unfused.to_vector<float>();
                const double err = rel_l2(
                    std::span<const float>(got_f.data(), static_cast<std::size_t>(m_live) * kDim),
                    std::span<const float>(got_u.data(), static_cast<std::size_t>(m_live) * kDim));
                CAPTURE(err);
                // Unfused HotExpertFfn rounds v.gate/v.up to BF16 (~3.4e-3 RMS) and uses fast TTNN SILU (~2.5e-3 RMS)
                // before FP32 SwiGLU, giving an irreducible ~4.4e-3 floor vs fused FP32-Dst accurate SwiGLU.
                CHECK(err <= 6e-3);

                // Rows >= m_live (and 0-pick row 1 when m_live >= 3) must be exact +0.0f.
                for (int r = m_live; r < 32; ++r) {
                    for (int c = 0; c < kDim; ++c) {
                        CHECK(std::bit_cast<std::uint32_t>(got_f[static_cast<std::size_t>(r) * kDim + c]) == 0U);
                    }
                }
                if (m_live >= 3) {
                    for (int c = 0; c < kDim; ++c) {
                        CHECK(std::bit_cast<std::uint32_t>(got_f[static_cast<std::size_t>(kDim) + c]) == 0U);
                    }
                }
            }
        }

        // live_rows == nullptr processes all 32 rows (m_live defaults to kTile = 32, not 1).
        {
            const std::vector<HotPick> picks{
                HotPick{.row = 0, .expert = 2, .slot = 2, .weight = 0.35F},
                HotPick{.row = 31, .expert = 9, .slot = 9, .weight = 0.45F},
            };
            fused.run(0, slots, x, picks, out_fused, nullptr);
            unfused.run(0, slots, x, picks, out_unfused, nullptr);
            REQUIRE(fused.variant(0) == 1);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> got_f = out_fused.to_vector<float>();
            const std::vector<float> got_u = out_unfused.to_vector<float>();
            const double err31 = rel_l2(
                std::span<const float>(got_f.data() + 31U * kDim, kDim),
                std::span<const float>(got_u.data() + 31U * kDim, kDim));
            CAPTURE(err31);
            CHECK(err31 <= 6e-3);
        }

        // Scan v == 0 is bitwise identical between fused_experts=true and false.
        {
            std::vector<HotPick> scan_picks;
            for (int s = 0; s < kSlots; ++s) {
                scan_picks.push_back(HotPick{
                    .row = s % 4,
                    .expert = static_cast<std::int16_t>(s),
                    .slot = static_cast<std::int16_t>(s),
                    .weight = 0.02F});
            }
            fused.run(0, slots, x, scan_picks, out_fused, &live_rows);
            unfused.run(0, slots, x, scan_picks, out_unfused, &live_rows);
            REQUIRE(fused.variant(0) == 0);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> got_f = out_fused.to_vector<float>();
            const std::vector<float> got_u = out_unfused.to_vector<float>();
            CHECK(std::memcmp(got_f.data(), got_u.data(), got_f.size() * sizeof(float)) == 0);
        }

        // Prefill R = 64 dispatches to fused bfp4_prefill_ffn (Reordered parity vs unfused bfp4_slot_matmul).
        {
            std::vector<float> x_pre_vals(static_cast<std::size_t>(kPrefillRows) * kDim);
            for (std::size_t i = 0; i < x_pre_vals.size(); ++i) {
                const float raw = std::cos(static_cast<float>(i + 1) * 0.07F) * 0.5F;
                x_pre_vals[i] = std::round(raw * 16.0F) / 16.0F;
            }
            const ttnn::Tensor x_pre = make_x_tile(dev, x_pre_vals, kPrefillRows, kDim);
            std::vector<HotPick> picks;
            for (int r = 0; r < kPrefillRows; ++r) {
                for (int j = 0; j < shape.k; ++j) {
                    const auto s = static_cast<std::int16_t>((r * 3 + j * 11) % kSlots);
                    picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.25F});
                }
            }
            ttnn::Tensor pre_f = ttnn::zeros(
                ttnn::Shape({1, 1, kPrefillRows, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor pre_u = ttnn::zeros(
                ttnn::Shape({1, 1, kPrefillRows, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            fused.run(0, slots, x_pre, picks, pre_f);
            unfused.run(0, slots, x_pre, picks, pre_u);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> got_f = pre_f.to_vector<float>();
            const std::vector<float> got_u = pre_u.to_vector<float>();
            const double cos = cosine_sim(got_f, got_u);
            const float max_abs = max_abs_diff(got_f, got_u);
            const double rl2 = rel_l2(got_f, got_u);
            CAPTURE(cos);
            CAPTURE(max_abs);
            CAPTURE(rl2);
            // Same ~4.4-5.0e-3 BF16-intermediate + fast-SILU floor vs FP32-Dst fused SwiGLU as R = 32 above.
            CHECK(rl2 <= 6e-3);
            CHECK(cos >= 0.99998);
            const std::vector<float> ref = ref_ffn(x_pre_vals, kPrefillRows, kDim, kInter, picks, gate, up, down);
            const double cos_f_ref = cosine_sim(got_f, ref);
            CAPTURE(cos_f_ref);
            CHECK(cos_f_ref >= 0.99999);
        }

        // Concurrent Shared Expert guards: scan variant (v == 0) and !fused_experts reject shared != nullptr.
        {
            HotExpertFfn::SharedExpertInput sh{};
            sh.x = &x;
            sh.out = &out_fused;
            CHECK_THROWS_AS(fused.enqueue(0, slots, x, out_fused, 0, 0, &live_rows, &sh), std::logic_error);
            CHECK_THROWS_AS(unfused.enqueue(0, slots, x, out_fused, 0, 1, &live_rows, &sh), std::logic_error);
        }
    }

    TEST_CASE("devexp card: fused bfp4_b Qwen4 dims parity, bitwise down, Direct16c L1, and trace == eager") {
        ttnn::MeshDevice& dev = test::dense::device();
        constexpr int kDim = 2048;
        constexpr int kInter = 512;
        constexpr int kSlots = 12;

        moe::MoeShape shape{};
        shape.backbone_layers = 1;
        shape.experts = kSlots;
        shape.k = 8;
        shape.dim = kDim;
        shape.inter = kInter;
        shape.swiglu_limit = 0.0F;

        const auto hot = static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul);
        const Bfp4SlotData gate = make_bfp4_slots(kSlots, kInter, kDim, 4001);
        const Bfp4SlotData up = make_bfp4_slots(kSlots, kInter, kDim, 5002);
        const Bfp4SlotData down = make_bfp4_slots(kSlots, kDim, kInter, 6003);

        const int gu_pages = (kInter / 32) * (kDim / 32);
        const int dn_pages = (kDim / 32) * (kInter / 32);
        SlotTensors slots;
        slots.count = kSlots;
        slots.gate = upload_slot_tensor(dev, gate.words, kSlots, gu_pages);
        slots.up = upload_slot_tensor(dev, up.words, kSlots, gu_pages);
        slots.down = upload_slot_tensor(dev, down.words, kSlots, dn_pages);

        HotExpertFfn fused(dev, shape, hot, 32, /*fused_experts=*/true);
        HotExpertFfn unfused(dev, shape, hot, 32, /*fused_experts=*/false);
        const std::array<std::uint16_t, 1> layer_slots{kSlots};
        fused.allocate_scan(layer_slots, /*sets=*/1);
        unfused.allocate_scan(layer_slots, /*sets=*/1);
        REQUIRE(fused.variants(0) == 2);

        std::vector<float> x_vals(32U * kDim, 0.0F);
        std::mt19937 rng_qw(5678U);
        std::normal_distribution<float> norm_qw(0.0F, 1.0F);
        for (int r = 0; r < 4; ++r) {
            for (int i = 0; i < kDim; ++i) {
                x_vals[static_cast<std::size_t>(r) * kDim + i] = static_cast<float>(bfloat16(norm_qw(rng_qw)));
            }
        }
        const ttnn::Tensor x_dram = make_x_tile(dev, x_vals, 32, kDim);

        const tt::tt_metal::TensorSpec live_spec(
            ttnn::Shape({1}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        ttnn::Tensor live_rows = ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);
        const auto set_live = [&](std::uint32_t m) {
            const std::uint32_t v = m;
            ttnn::copy_to_device(dev.mesh_command_queue(0), reinterpret_cast<const std::byte*>(&v), live_rows);
        };

        ttnn::Tensor out_fused =
            ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
        ttnn::Tensor out_unfused =
            ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));

        // 1. Direct16c L1 x and out setup.
        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
        const tt::tt_metal::TensorSpec x_l1_spec(
            ttnn::Shape({1, 1, 32U, static_cast<std::uint32_t>(kDim)}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ops::gr_up_mix_output_l1_memory_config(info, ttnn::DataType::BFLOAT16)));
        const tt::tt_metal::TensorSpec out_l1_spec(
            ttnn::Shape({1, 1, 32U, static_cast<std::uint32_t>(kDim)}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ops::gr_up_mix_output_l1_memory_config(info, ttnn::DataType::FLOAT32)));
        ttnn::Tensor x_l1 = ttnn::create_device_tensor(x_l1_spec, &dev);
        ttnn::Tensor out_l1 = ttnn::create_device_tensor(out_l1_spec, &dev);
        ttnn::to_memory_config(x_dram, x_l1.memory_config(), std::nullopt, x_l1);

        // 2. Parity vs unfused + Direct16c L1 vs DRAM across M_live in {1, 2, 4}.
        for (const int m_live : {1, 2, 4}) {
            CAPTURE(m_live);
            set_live(static_cast<std::uint32_t>(m_live));
            std::vector<HotPick> picks;
            for (int r = 0; r < m_live; ++r) {
                for (int j = 0; j < 2; ++j) {
                    const auto s = static_cast<std::int16_t>((r * 2 + j) % 8);
                    picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.25F + 0.05F * j});
                }
            }
            fused.run(0, slots, x_dram, picks, out_fused, &live_rows);
            unfused.run(0, slots, x_dram, picks, out_unfused, &live_rows);
            fused.run(0, slots, x_l1, picks, out_l1, &live_rows);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const std::vector<float> got_f = out_fused.to_vector<float>();
            const std::vector<float> got_u = out_unfused.to_vector<float>();
            const std::vector<float> got_l1 =
                ttnn::to_memory_config(out_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();

            const std::vector<float> ref = ref_ffn(x_vals, 32, kDim, kInter, picks, gate, up, down);
            const double err = rel_l2(
                std::span<const float>(got_f.data(), static_cast<std::size_t>(m_live) * kDim),
                std::span<const float>(got_u.data(), static_cast<std::size_t>(m_live) * kDim));
            const double err_f_ref = rel_l2(
                std::span<const float>(got_f.data(), static_cast<std::size_t>(m_live) * kDim),
                std::span<const float>(ref.data(), static_cast<std::size_t>(m_live) * kDim));
            const double err_u_ref = rel_l2(
                std::span<const float>(got_u.data(), static_cast<std::size_t>(m_live) * kDim),
                std::span<const float>(ref.data(), static_cast<std::size_t>(m_live) * kDim));
            CAPTURE(err);
            CAPTURE(err_f_ref);
            CAPTURE(err_u_ref);
            CHECK(err <= 6e-3);
            CHECK(err_f_ref < err_u_ref);  // FP32 Dst SwiGLU is strictly closer to FP64 oracle than BF16 unfused
            CHECK(std::memcmp(got_f.data(), got_l1.data(), got_f.size() * sizeof(float)) == 0);
        }

        // 3. Standalone down stage: ops::bfp4_expert_down matches ops::bfp4_slot_matmul(FP32) + ops::slot_sum bitwise.
        {
            constexpr std::uint32_t kG = 8U;
            std::vector<bfloat16> h_vals(kG * 32U * kInter, bfloat16(0.0F));
            for (std::uint32_t g = 0; g < kG; ++g) {
                for (std::uint32_t r = 0; r < 4U; ++r) {
                    for (std::uint32_t k = 0; k < static_cast<std::uint32_t>(kInter); ++k) {
                        const float v = std::sin(static_cast<float>(g * 97 + r * 31 + k + 1) * 0.11F) * 0.25F;
                        h_vals[(g * 32U + r) * kInter + k] = bfloat16(v);
                    }
                }
            }
            const tt::tt_metal::TensorSpec h_spec(
                ttnn::Shape({1, kG, 32U, static_cast<std::uint32_t>(kInter)}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                    tt::tt_metal::MemoryConfig{}));
            const ttnn::Tensor h_dev =
                tt::tt_metal::to_layout(ttnn::Tensor::from_vector(std::move(h_vals), h_spec), ttnn::Layout::TILE)
                    .to_device(&dev);
            const std::vector<std::uint16_t> idx_vals{0, 2, 5, 7, 9, 11, ops::kBfp4Pad, ops::kBfp4Pad};
            const ttnn::Tensor idx = ttnn::Tensor::from_vector(
                idx_vals,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, 1, kG}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::UINT16,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        tt::tt_metal::MemoryConfig{})),
                &dev);

            ttnn::Tensor y_slots = ttnn::zeros(
                ttnn::Shape({1, kG, 32U, static_cast<std::uint32_t>(kDim)}),
                ttnn::DataType::FLOAT32,
                ttnn::Layout::TILE,
                std::ref(dev));
            ttnn::Tensor down_ref =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor down_fused =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));

            ops::bfp4_slot_matmul(ops::SlotMode::grouped, h_dev, slots.down, idx, y_slots);
            ops::slot_sum(y_slots, down_ref);
            ops::bfp4_expert_down(
                h_dev,
                slots.down,
                idx,
                down_fused,
                ops::Bfp4ExpertDownConfig{.fidelity = tt::tt_metal::MathFidelity::LoFi, .m_live = 4U});
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const std::vector<float> got_ref = down_ref.to_vector<float>();
            const std::vector<float> got_dn = down_fused.to_vector<float>();
            CHECK(std::memcmp(got_ref.data(), got_dn.data(), 4U * kDim * sizeof(float)) == 0);

            // Also verify full FFN against FP32-intermediate bfp4_slot_matmul + FP32 SwiGLU + slot_sum (<= 4e-3).
            ttnn::Tensor gate32 = ttnn::zeros(
                ttnn::Shape({1, kG, 32U, static_cast<std::uint32_t>(kInter)}),
                ttnn::DataType::FLOAT32,
                ttnn::Layout::TILE,
                std::ref(dev));
            ttnn::Tensor up32 = ttnn::zeros(
                ttnn::Shape({1, kG, 32U, static_cast<std::uint32_t>(kInter)}),
                ttnn::DataType::FLOAT32,
                ttnn::Layout::TILE,
                std::ref(dev));
            ops::bfp4_slot_matmul(ops::SlotMode::grouped, x_dram, slots.gate, idx, gate32);
            ops::bfp4_slot_matmul(ops::SlotMode::grouped, x_dram, slots.up, idx, up32);
            const ttnn::operations::unary::EltwiseUnaryWithParam silu_act[] = {
                {ttnn::operations::unary::UnaryOpType::SILU}};
            ttnn::multiply(gate32, up32, ttnn::DataType::FLOAT32, std::nullopt, gate32, {}, silu_act, {});
            std::vector<HotPick> fp32_picks;
            for (std::uint32_t g = 0; g < 6U; ++g) {
                const auto s = static_cast<std::int16_t>(idx_vals[g]);
                fp32_picks.push_back(HotPick{.row = static_cast<int>(g % 4U), .expert = s, .slot = s, .weight = 0.25F});
            }
            devexp::CompactStage stage(kSlots, static_cast<int>(kG), /*pad_index=*/true);
            stage.update(fp32_picks);
            ttnn::Tensor gw =
                ttnn::zeros(ttnn::Shape({1, kG, 32U, 1U}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::copy_to_device(
                dev.mesh_command_queue(0), reinterpret_cast<const std::byte*>(stage.weight_tiles().data()), gw);
            ttnn::multiply(gate32, gw, ttnn::DataType::FLOAT32, std::nullopt, gate32);
            ttnn::Tensor h_fp32 = ttnn::typecast(gate32, ttnn::DataType::BFLOAT16);
            ops::bfp4_slot_matmul(ops::SlotMode::grouped, h_fp32, slots.down, idx, y_slots);
            ops::slot_sum(y_slots, down_ref);
            set_live(4U);
            fused.run(0, slots, x_dram, fp32_picks, out_fused, &live_rows);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> got_fp32_ref = down_ref.to_vector<float>();
            const std::vector<float> got_fp32_fused = out_fused.to_vector<float>();
            const double err_fp32 = rel_l2(
                std::span<const float>(got_fp32_fused.data(), 4U * kDim),
                std::span<const float>(got_fp32_ref.data(), 4U * kDim));
            CAPTURE(err_fp32);
            CHECK(err_fp32 <= 4e-3);
        }

        // 4. Trace capture (live_rows = 0 at capture) == eager bitwise across M_live in {1, 4}.
        {
            ttnn::Tensor trace_out =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            // Warm up before trace capture.
            set_live(1U);
            fused.enqueue(0, slots, x_dram, trace_out, 0, 1, &live_rows);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            set_live(0U);
            const auto trace = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            fused.enqueue(0, slots, x_dram, trace_out, 0, 1, &live_rows);
            ttnn::operations::trace::end_trace_capture(&dev, trace, ttnn::QueueId(0));

            for (const int m_live : {1, 4}) {
                CAPTURE(m_live);
                set_live(static_cast<std::uint32_t>(m_live));
                std::vector<HotPick> picks;
                for (int r = 0; r < m_live; ++r) {
                    picks.push_back(HotPick{
                        .row = r,
                        .expert = static_cast<std::int16_t>(r * 2),
                        .slot = static_cast<std::int16_t>(r * 2),
                        .weight = 0.30F});
                    picks.push_back(HotPick{
                        .row = r,
                        .expert = static_cast<std::int16_t>(r * 2 + 1),
                        .slot = static_cast<std::int16_t>(r * 2 + 1),
                        .weight = 0.20F});
                }
                (void)fused.write_picks(0, 32, picks, 0);
                REQUIRE(fused.variant(0) == 1);
                fused.enqueue(0, slots, x_dram, out_fused, 0, 1, &live_rows);
                ttnn::operations::trace::execute_trace(&dev, trace, ttnn::QueueId(0), /*blocking=*/false);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const std::vector<float> got_eager = out_fused.to_vector<float>();
                const std::vector<float> got_trace = trace_out.to_vector<float>();
                CHECK(std::memcmp(got_eager.data(), got_trace.data(), got_eager.size() * sizeof(float)) == 0);
            }
            ttnn::operations::trace::release_trace(&dev, trace);
        }

        // 5. Concurrent BF16 Shared Expert on bfp4_native: bitwise parity vs standalone fused.enqueue + expert_shared,
        //    plus guard checks (v == 0, !fused_experts).
        {
            const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
            const auto make_bank_weight = [&](std::uint32_t K, std::uint32_t N, unsigned seed) {
                ops::DenseStreamConfig ds_cfg;
                ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
                ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
                const ops::DenseStreamPlan ds_plan = ops::plan_dense_stream(
                    K,
                    N,
                    info,
                    ds_cfg,
                    ttnn::DataType::BFLOAT16,
                    ttnn::DataType::BFLOAT16,
                    ttnn::DataType::BFLOAT16,
                    1U);
                std::mt19937 wrng(seed);
                std::normal_distribution<float> dist(0.0F, 0.05F);
                std::vector<bfloat16> vals(std::size_t{ds_plan.nt_per_bank * 32U} * ds_plan.banks * ds_plan.k);
                for (bfloat16& v : vals) {
                    v = bfloat16(dist(wrng));
                }
                const tt::tt_metal::TensorSpec w_spec(
                    ttnn::Shape({1, 1, ds_plan.nt_per_bank * 32U, ds_plan.banks * ds_plan.k}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::BFLOAT16,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        ops::weight_memory_config(ds_plan, dev)));
                return ttnn::Tensor::from_vector(vals, w_spec, &dev);
            };
            const ttnn::Tensor w_sh_gate = make_bank_weight(2048U, 512U, 701U);
            const ttnn::Tensor w_sh_up = make_bank_weight(2048U, 512U, 702U);
            const ttnn::Tensor w_sh_down = make_bank_weight(512U, 2048U, 703U);
            const ttnn::Tensor shared_gate = ttnn::Tensor::from_vector(
                std::vector<float>(32U, 0.25F),
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, 32U, 1U}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        tt::tt_metal::MemoryConfig{})),
                &dev);
            ttnn::Tensor routed_ref =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor routed_conc =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor shared_ref =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor shared_conc =
                ttnn::zeros(ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));

            set_live(2U);
            std::vector<HotPick> picks;
            for (int r = 0; r < 2; ++r) {
                for (int j = 0; j < 2; ++j) {
                    const auto s = static_cast<std::int16_t>((r * 2 + j) % 8);
                    picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.25F + 0.05F * j});
                }
            }
            (void)fused.write_picks(0, 32, picks, 0);
            REQUIRE(fused.variant(0) == 1);

            fused.enqueue(0, slots, x_dram, routed_ref, 0, 1, &live_rows);
            ops::expert_shared(
                x_dram,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                shared_gate,
                shared_ref,
                ops::ExpertSharedConfig{.m_live = 1U},
                live_rows);

            const HotExpertFfn::SharedExpertInput sh{
                .x = &x_dram,
                .w_gate = &w_sh_gate,
                .w_up = &w_sh_up,
                .w_down = &w_sh_down,
                .shared_gate = &shared_gate,
                .out = &shared_conc,
                .m_live = 1U,
                .fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .weight_format = ops::WeightFormat::Bf16};
            fused.enqueue(0, slots, x_dram, routed_conc, 0, 1, &live_rows, &sh);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const std::vector<float> r_ref = routed_ref.to_vector<float>();
            const std::vector<float> r_conc = routed_conc.to_vector<float>();
            const std::vector<float> s_ref = shared_ref.to_vector<float>();
            const std::vector<float> s_conc = shared_conc.to_vector<float>();
            CHECK(std::memcmp(r_ref.data(), r_conc.data(), r_ref.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(s_ref.data(), s_conc.data(), s_ref.size() * sizeof(float)) == 0);

            CHECK_THROWS_AS(fused.enqueue(0, slots, x_dram, routed_conc, 0, 0, &live_rows, &sh), std::logic_error);
            CHECK_THROWS_AS(unfused.enqueue(0, slots, x_dram, routed_conc, 0, 1, &live_rows, &sh), std::logic_error);
        }

        // 6. Bitwise parity of HotExpertFfn L1-h fused path vs DRAM-h bfp4_expert_gate_up + bfp4_expert_down
        //    across G in {8, 16, 32} (variants 1..3) and M_live in {1, 2, 4}.
        {
            const std::array<std::pair<int, std::uint32_t>, 3> cases = {{{1, 1U}, {2, 2U}, {3, 4U}}};
            for (const auto& [variant, m_live] : cases) {
                if (variant >= fused.variants(0)) {
                    continue;
                }
                set_live(m_live);
                std::vector<HotPick> picks;
                const int per_row = (variant == 1) ? 4 : 8;
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    for (int j = 0; j < per_row; ++j) {
                        const auto s = static_cast<std::int16_t>(
                            (r * static_cast<std::uint32_t>(per_row) + static_cast<std::uint32_t>(j)) % kSlots);
                        picks.push_back(
                            HotPick{.row = static_cast<int>(r), .expert = s, .slot = s, .weight = 0.2F + 0.03F * j});
                    }
                }
                (void)fused.write_picks(0, 32, picks, 0);
                const int chosen_v = fused.variant(0);
                const ops::RouteTopkBTable chosen_bt = fused.compact_table(0, chosen_v);
                const std::uint32_t chosen_g = static_cast<std::uint32_t>(8 << (chosen_v - 1));
                ttnn::Tensor h_ref = ttnn::zeros(
                    ttnn::Shape({1, chosen_g, 32, kInter}),
                    ttnn::DataType::BFLOAT16,
                    ttnn::Layout::TILE,
                    std::ref(dev));
                ttnn::Tensor out_dram_h = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor out_l1_h = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));

                ops::bfp4_expert_gate_up(
                    x_dram,
                    slots.gate,
                    slots.up,
                    chosen_bt.idx,
                    chosen_bt.group_weights,
                    h_ref,
                    ops::Bfp4ExpertGateUpConfig{
                        .swiglu_limit = shape.swiglu_limit, .fidelity = tt::tt_metal::MathFidelity::LoFi, .m_live = 1U},
                    live_rows);
                ops::bfp4_expert_down(
                    h_ref,
                    slots.down,
                    chosen_bt.idx,
                    out_dram_h,
                    ops::Bfp4ExpertDownConfig{.fidelity = tt::tt_metal::MathFidelity::LoFi, .m_live = 1U},
                    live_rows);

                fused.enqueue(0, slots, x_dram, out_l1_h, 0, chosen_v, &live_rows);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                const std::vector<float> ref_v = out_dram_h.to_vector<float>();
                const std::vector<float> got_v = out_l1_h.to_vector<float>();
                CHECK(std::memcmp(ref_v.data(), got_v.data(), ref_v.size() * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("devexp card: fused bfp4_prefill_ffn Chunk Step R=2048,4096 parity, !every_plane, skewed, DRAM savings") {
        ttnn::MeshDevice& dev = test::dense::device();
        constexpr int kDim = 2048;
        constexpr int kInter = 512;
        constexpr int kSlots = 32;
        constexpr int kSmallSlots = 12;
        constexpr int kK = 8;

        moe::MoeShape shape{};
        shape.backbone_layers = 3;
        shape.experts = kSlots;
        shape.k = kK;
        shape.dim = kDim;
        shape.inter = kInter;
        shape.swiglu_limit = 0.0F;

        const auto hot = static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul);
        const int gu_pages = (kInter / 32) * (kDim / 32);
        const int dn_pages = (kDim / 32) * (kInter / 32);

        const TiledBfp4Slots gate_data = make_bfp4_tiled_slots(kSlots, kInter, kDim, 9001U, 120U);
        const TiledBfp4Slots up_data = make_bfp4_tiled_slots(kSlots, kInter, kDim, 9002U, 120U);
        const TiledBfp4Slots down_data = make_bfp4_tiled_slots(kSlots, kDim, kInter, 9003U, 120U);

        SlotTensors slots_full;
        slots_full.count = kSlots;
        slots_full.gate = upload_slot_tensor(dev, gate_data.words, kSlots, gu_pages);
        slots_full.up = upload_slot_tensor(dev, up_data.words, kSlots, gu_pages);
        slots_full.down = upload_slot_tensor(dev, down_data.words, kSlots, dn_pages);

        const std::size_t small_gu_words =
            static_cast<std::size_t>(kSmallSlots) * static_cast<std::size_t>(gu_pages) * ops::kBfp4PageWords;
        const std::size_t small_dn_words =
            static_cast<std::size_t>(kSmallSlots) * static_cast<std::size_t>(dn_pages) * ops::kBfp4PageWords;
        SlotTensors slots_small;
        slots_small.count = kSmallSlots;
        slots_small.gate = upload_slot_tensor(
            dev,
            std::vector<std::uint32_t>(gate_data.words.begin(), gate_data.words.begin() + small_gu_words),
            kSmallSlots,
            gu_pages);
        slots_small.up = upload_slot_tensor(
            dev,
            std::vector<std::uint32_t>(up_data.words.begin(), up_data.words.begin() + small_gu_words),
            kSmallSlots,
            gu_pages);
        slots_small.down = upload_slot_tensor(
            dev,
            std::vector<std::uint32_t>(down_data.words.begin(), down_data.words.begin() + small_dn_words),
            kSmallSlots,
            dn_pages);

        SlotTensors slots_zero;
        slots_zero.count = 0;

        const std::array<std::uint16_t, 3> layer_slots{kSlots, kSmallSlots, 0};

        const auto dram_used = [&]() {
            return dev.allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
        };
        const auto make_poisoned_out = [&](int R) {
            std::vector<float> poison(static_cast<std::size_t>(R) * kDim, -42.5F);
            poison[0] = -0.0F;
            return ttnn::Tensor::from_vector(
                poison,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U, 1U, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(kDim)}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        tt::tt_metal::MemoryConfig{})),
                &dev);
        };
        const auto check_all_pos_zero = [](std::span<const float> vals) {
            for (const float v : vals) {
                if (std::bit_cast<std::uint32_t>(v) != 0U) {
                    return false;
                }
            }
            return true;
        };
        // Check fused vs FP64 SwiGLU oracle on sampled rows: enforces cosine >= 0.99999 and max_abs <= 1e-2.
        const auto check_fp64_oracle = [&](const std::vector<float>& x_vals,
                                           const std::vector<HotPick>& picks,
                                           const std::vector<float>& got_f,
                                           const std::vector<float>& got_u,
                                           std::span<const int> sample_rows,
                                           float swiglu_limit = 0.0F) {
            const std::vector<float> ref =
                ref_ffn_rows(x_vals, sample_rows, kDim, kInter, picks, gate_data, up_data, down_data, swiglu_limit);
            const std::vector<float> sub_f = gather_sample_rows(got_f, sample_rows, kDim);
            const std::vector<float> sub_u = gather_sample_rows(got_u, sample_rows, kDim);
            const double cos_f_ref = cosine_sim(sub_f, ref);
            const float max_f_ref = max_abs_diff(sub_f, ref);
            const double rl2_f_ref = rel_l2(sub_f, ref);
            const double rl2_u_ref = rel_l2(sub_u, ref);
            CAPTURE(cos_f_ref);
            CAPTURE(max_f_ref);
            CAPTURE(rl2_f_ref);
            CAPTURE(rl2_u_ref);
            CHECK(cos_f_ref >= 0.99999);
            CHECK(max_f_ref <= 1e-2F);
            CHECK(rl2_f_ref <= 0.015);
        };

        for (const int R : {2048, 4096}) {
            CAPTURE(R);
            const std::size_t before_f = dram_used();
            HotExpertFfn fused(dev, shape, hot, R, /*fused_experts=*/true);
            fused.allocate_scan(layer_slots, /*prefill_sets=*/1);
            const std::size_t delta_f = dram_used() - before_f;

            const std::size_t before_u = dram_used();
            HotExpertFfn unfused(dev, shape, hot, R, /*fused_experts=*/false);
            unfused.allocate_scan(layer_slots, /*prefill_sets=*/1);
            const std::size_t delta_u = dram_used() - before_u;

            // Fused prefill skips ~188+ MiB of unfused pre_* + yall buffers and uses compact CSR tables.
            // allocator()->get_statistics(DRAM).total_allocated_bytes is per-bank (8 DRAM banks on p150a).
            const std::uint32_t dram_banks = dev.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
            CHECK(fused.prefill_table_bytes(256) < unfused.prefill_table_bytes(256));
            CHECK(delta_f < delta_u);
            if (R == 2048 && delta_f < delta_u) {
                CHECK((delta_u - delta_f) * dram_banks >= 150ULL * 1024ULL * 1024ULL);
            }

            std::vector<float> x_vals(static_cast<std::size_t>(R) * kDim);
            std::mt19937 rng(static_cast<unsigned>(7700 + R));
            std::normal_distribution<float> dist(0.0F, 0.25F);
            for (float& v : x_vals) {
                v = std::round(dist(rng) * 16.0F) / 16.0F;
            }
            const ttnn::Tensor x = make_x_tile(dev, x_vals, R, kDim);

            // 1. Normal full-plane picks with skewed slot counts:
            //    slot 0 = empty (0), slot 1 = 17 (<32), slots 2..3 = R picks (>128, multi-pass/multi-wave),
            //    slots 4..31 = distributed.
            {
                std::vector<HotPick> picks;
                picks.reserve(static_cast<std::size_t>(R) * kK);
                for (int r = 0; r < R; ++r) {
                    std::array<std::int16_t, kK> chosen{};
                    chosen[0] = 2;
                    chosen[1] = 3;
                    int idx = 2;
                    if (r < 17) {
                        chosen[static_cast<std::size_t>(idx++)] = 1;
                    }
                    int cand = 4 + ((r * 7) % (kSlots - 4));
                    while (idx < kK) {
                        const auto s = static_cast<std::int16_t>(cand);
                        chosen[static_cast<std::size_t>(idx++)] = s;
                        cand = 4 + ((cand - 4 + 3) % (kSlots - 4));
                    }
                    for (int j = 0; j < kK; ++j) {
                        picks.push_back(HotPick{
                            .row = r,
                            .expert = chosen[static_cast<std::size_t>(j)],
                            .slot = chosen[static_cast<std::size_t>(j)],
                            .weight = 0.08F + 0.02F * static_cast<float>(j)});
                    }
                }

                ttnn::Tensor out_f = make_poisoned_out(R);
                ttnn::Tensor out_u = make_poisoned_out(R);
                ttnn::Tensor out_u2 = make_poisoned_out(R);
                CHECK(fused.write_picks(0, R, picks, 0) == 5);
                fused.enqueue(0, slots_full, x, out_f, 0, 0);
                CHECK(unfused.write_picks(0, R, picks, 0) == 4);
                unfused.enqueue(0, slots_full, x, out_u, 0, 0);
                unfused.enqueue(0, slots_full, x, out_u2, 0, 0);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const std::vector<float> got_f = out_f.to_vector<float>();
                const std::vector<float> got_u = out_u.to_vector<float>();
                const std::vector<float> got_u2 = out_u2.to_vector<float>();
                // Unfused fallback is bitwise deterministic.
                CHECK(std::memcmp(got_u.data(), got_u2.data(), got_u.size() * sizeof(float)) == 0);

                const double cos = cosine_sim(got_f, got_u);
                const float max_abs = max_abs_diff(got_f, got_u);
                const double rl2 = rel_l2(got_f, got_u);
                CAPTURE(cos);
                CAPTURE(max_abs);
                CAPTURE(rl2);
                // Unfused rounds gate/up to BF16 and uses fast TTNN SILU (~4.6e-3 RMS floor -> cos ~0.999989).
                CHECK(cos >= 0.99998);
                CHECK(max_abs <= 1e-2F);
                CHECK(rl2 <= 6e-3);
                const std::array<int, 8> sample{0, 1, 16, 31, 32, R / 2, R - 2, R - 1};
                check_fp64_oracle(x_vals, picks, got_f, got_u, sample);
            }

            // 2. Partial planes (!every_plane): rows 0..31 have 0 picks, remaining rows have 1..(k-1) picks.
            {
                std::vector<HotPick> partial;
                for (int r = 32; r < R; ++r) {
                    const int n_p = 1 + (r % (kK - 1));
                    for (int j = 0; j < n_p; ++j) {
                        const auto s = static_cast<std::int16_t>(1 + ((r * 5 + j * 3) % (kSlots - 1)));
                        partial.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.12F});
                    }
                }
                ttnn::Tensor out_f = make_poisoned_out(R);
                ttnn::Tensor out_u = make_poisoned_out(R);
                CHECK(fused.write_picks(0, R, partial, 0) == 5);
                fused.enqueue(0, slots_full, x, out_f, 0, 0);
                CHECK(unfused.write_picks(0, R, partial, 0) == 4);
                unfused.enqueue(0, slots_full, x, out_u, 0, 0);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const std::vector<float> got_f = out_f.to_vector<float>();
                const std::vector<float> got_u = out_u.to_vector<float>();
                CHECK(check_all_pos_zero(std::span<const float>(got_f.data(), 32U * kDim)));
                const double cos = cosine_sim(got_f, got_u);
                const float max_abs = max_abs_diff(got_f, got_u);
                const double rl2 = rel_l2(got_f, got_u);
                CAPTURE(cos);
                CAPTURE(max_abs);
                CAPTURE(rl2);
                // Unfused rounds gate/up to BF16 and uses fast TTNN SILU (~4.6e-3 RMS floor -> cos ~0.999989).
                CHECK(cos >= 0.99998);
                CHECK(max_abs <= 1e-2F);
                CHECK(rl2 <= 6e-3);
                const std::array<int, 8> sample{32, 33, 63, 64, 500, R / 2, R - 2, R - 1};
                check_fp64_oracle(x_vals, partial, got_f, got_u, sample);
            }

            // 3. Empty picks: 0 H2D writes and exact +0.0f over poisoned out.
            {
                ttnn::Tensor out_f = make_poisoned_out(R);
                std::uint64_t bytes = 123U;
                CHECK(fused.write_picks(0, R, {}, 0, &bytes) == 0);
                CHECK(bytes == 0U);
                fused.enqueue(0, slots_full, x, out_f, 0, 0);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                const std::vector<float> got_f = out_f.to_vector<float>();
                CHECK(check_all_pos_zero(got_f));
            }

            // 4. Multi-layer differing slot counts (layer 1: t.slots=12 < largest=32, layer 2: t.slots=0).
            {
                std::vector<HotPick> sub_picks;
                for (int r = 0; r < R; r += 2) {
                    for (int j = 0; j < 4; ++j) {
                        const auto s = static_cast<std::int16_t>((r + j * 3) % kSmallSlots);
                        sub_picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.20F});
                    }
                }
                ttnn::Tensor out_f = make_poisoned_out(R);
                ttnn::Tensor out_u = make_poisoned_out(R);
                CHECK(fused.write_picks(1, R, sub_picks, 0) == 5);
                fused.enqueue(1, slots_small, x, out_f, 0, 0);
                CHECK(unfused.write_picks(1, R, sub_picks, 0) == 4);
                unfused.enqueue(1, slots_small, x, out_u, 0, 0);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const std::vector<float> got_f = out_f.to_vector<float>();
                const std::vector<float> got_u = out_u.to_vector<float>();
                const double cos = cosine_sim(got_f, got_u);
                const float max_abs = max_abs_diff(got_f, got_u);
                CAPTURE(cos);
                CAPTURE(max_abs);
                // Unfused rounds gate/up to BF16 and uses fast TTNN SILU (~4.6e-3 RMS floor -> cos ~0.999989).
                CHECK(cos >= 0.99998);
                CHECK(max_abs <= 1e-2F);
                const std::array<int, 8> sample{0, 2, 32, 64, 512, R / 2, R - 4, R - 2};
                check_fp64_oracle(x_vals, sub_picks, got_f, got_u, sample);

                // Layer 2 (0 slots): empty picks succeed and zero out.
                ttnn::Tensor out_z = make_poisoned_out(R);
                CHECK(fused.write_picks(2, R, {}, 0) == 0);
                fused.enqueue(2, slots_zero, x, out_z, 0, 0);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(check_all_pos_zero(out_z.to_vector<float>()));
            }

            // 4b. Full-chunk -> partial-chunk (1,468 active rows, rows 1468..2047 empty) reuse on the same set 0:
            //     verifies stale tail entries in csr_gather_rows/weights/planes are never read and inactive rows
            //     are exact +0.0f.
            if (R == 2048) {
                constexpr int kActiveRows = 1468;
                std::vector<HotPick> full_picks;
                full_picks.reserve(static_cast<std::size_t>(R) * kK);
                for (int r = 0; r < R; ++r) {
                    for (int j = 0; j < kK; ++j) {
                        const auto s = static_cast<std::int16_t>((r * 3 + j * 4) % kSlots);
                        full_picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.125F});
                    }
                }
                ttnn::Tensor out_full = make_poisoned_out(R);
                CHECK(fused.write_picks(0, R, full_picks, 0) == 5);
                fused.enqueue(0, slots_full, x, out_full, 0, 0);

                std::vector<HotPick> tail_picks;
                tail_picks.reserve(static_cast<std::size_t>(kActiveRows) * kK);
                for (int r = 0; r < kActiveRows; ++r) {
                    for (int j = 0; j < kK; ++j) {
                        const auto s = static_cast<std::int16_t>((r * 5 + j * 3) % kSlots);
                        tail_picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.125F});
                    }
                }
                ttnn::Tensor out_f = make_poisoned_out(R);
                ttnn::Tensor out_u = make_poisoned_out(R);
                CHECK(fused.write_picks(0, R, tail_picks, 0) == 5);
                fused.enqueue(0, slots_full, x, out_f, 0, 0);
                CHECK(unfused.write_picks(0, R, tail_picks, 0) == 4);
                unfused.enqueue(0, slots_full, x, out_u, 0, 0);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                const std::vector<float> got_f = out_f.to_vector<float>();
                const std::vector<float> got_u = out_u.to_vector<float>();
                CHECK(check_all_pos_zero(std::span<const float>(
                    got_f.data() + static_cast<std::size_t>(kActiveRows) * kDim,
                    static_cast<std::size_t>(R - kActiveRows) * kDim)));
                const double cos = cosine_sim(got_f, got_u);
                const float max_abs = max_abs_diff(got_f, got_u);
                CAPTURE(cos);
                CAPTURE(max_abs);
                CHECK(cos >= 0.99998);
                CHECK(max_abs <= 1e-2F);
                const std::array<int, 8> sample{0, 1, 31, 32, 700, 1466, 1467, 1468};
                check_fp64_oracle(x_vals, tail_picks, got_f, got_u, sample);
            }
        }

        // 5. Clamped SwiGLU (swiglu_limit > 0) at R = 2048.
        {
            moe::MoeShape clamped = shape;
            clamped.swiglu_limit = 0.5F;
            HotExpertFfn fused_c(dev, clamped, hot, 2048, /*fused_experts=*/true);
            HotExpertFfn unfused_c(dev, clamped, hot, 2048, /*fused_experts=*/false);
            fused_c.allocate_scan(layer_slots, /*prefill_sets=*/1);
            unfused_c.allocate_scan(layer_slots, /*prefill_sets=*/1);

            std::vector<float> x_vals(2048U * kDim);
            std::mt19937 rng(8801U);
            std::normal_distribution<float> dist(0.0F, 0.25F);
            for (float& v : x_vals) {
                v = std::round(dist(rng) * 16.0F) / 16.0F;
            }
            const ttnn::Tensor x = make_x_tile(dev, x_vals, 2048, kDim);
            std::vector<HotPick> picks;
            for (int r = 0; r < 2048; ++r) {
                for (int j = 0; j < 4; ++j) {
                    const auto s = static_cast<std::int16_t>((r * 3 + j * 5) % kSlots);
                    picks.push_back(HotPick{.row = r, .expert = s, .slot = s, .weight = 0.25F});
                }
            }
            ttnn::Tensor out_f = make_poisoned_out(2048);
            ttnn::Tensor out_u = make_poisoned_out(2048);
            fused_c.run(0, slots_full, x, picks, out_f);
            unfused_c.run(0, slots_full, x, picks, out_u);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const std::vector<float> got_f = out_f.to_vector<float>();
            const std::vector<float> got_u = out_u.to_vector<float>();
            const double cos = cosine_sim(got_f, got_u);
            const float max_abs = max_abs_diff(got_f, got_u);
            CAPTURE(cos);
            CAPTURE(max_abs);
            // Unfused rounds gate/up to BF16 and uses fast TTNN SILU (~4.6e-3 RMS floor -> cos ~0.999989).
            CHECK(cos >= 0.99998);
            CHECK(max_abs <= 1e-2F);
            const std::array<int, 8> sample{0, 1, 31, 32, 512, 1024, 2046, 2047};
            check_fp64_oracle(x_vals, picks, got_f, got_u, sample, clamped.swiglu_limit);
        }
    }
}
