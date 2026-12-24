// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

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

Bfp4SlotData make_bfp4_slots(int slots, int rows_n, int cols_k, std::uint64_t seed) {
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
                        const auto e = static_cast<std::uint8_t>(124 + (splitmix64(rng) % 2));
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
}
