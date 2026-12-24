// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <vector>

#include "devexp/bfp8.hpp"
#include "devexp/coded.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;

std::filesystem::path loader_fixture(const std::string& rel) {
    return std::filesystem::path(TTIOM_LOADER_FIXTURES) / rel;
}

std::string card_fixture_rel(const char* key) {
    std::ifstream f(loader_fixture("record.json"));
    REQUIRE(f.good());
    const auto rec = nlohmann::json::parse(f);
    return rec.at("card").at(key).get<std::string>();
}

// Independent FP32 decoder for TTIOM_BFP4_B [nt, kt, 576] kn tiles -> [N, K] row-major floats.
std::vector<float> decode_bfp4_kn_to_nk(std::span<const std::byte> raw, int n, int k) {
    const int nt = n / 32;
    const int kt = k / 32;
    REQUIRE(raw.size() == static_cast<std::size_t>(nt) * kt * 576U);
    std::vector<float> w(static_cast<std::size_t>(n) * k, 0.0F);
    for (int nt_i = 0; nt_i < nt; ++nt_i) {
        for (int kt_i = 0; kt_i < kt; ++kt_i) {
            const std::byte* tile = raw.data() + (static_cast<std::size_t>(nt_i) * kt + kt_i) * 576U;
            for (int f = 0; f < 4; ++f) {
                const int k_face = (f / 2) * 16;
                const int n_face = (f % 2) * 16;
                for (int fr = 0; fr < 16; ++fr) {
                    const int e = std::to_integer<int>(tile[16 * f + fr]);
                    const float scale = e == 0 ? 0.0F : std::ldexp(1.0F, e - 129);
                    for (int fc = 0; fc < 16; ++fc) {
                        const unsigned b = std::to_integer<unsigned>(tile[64 + 128 * f + 8 * fr + fc / 2]);
                        const unsigned nib = (fc % 2 != 0) ? ((b >> 4U) & 0x0FU) : (b & 0x0FU);
                        const float mag = static_cast<float>(nib & 7U);
                        const float val = ((nib & 8U) != 0 ? -mag : mag) * scale;
                        const int row_n = 32 * nt_i + n_face + fc;
                        const int col_k = 32 * kt_i + k_face + fr;
                        w[static_cast<std::size_t>(row_n) * k + col_k] = val;
                    }
                }
            }
        }
    }
    return w;
}

std::vector<float> decode_card_matrix(gguf::Type type, std::span<const std::byte> raw, int rows, int cols) {
    if (type == gguf::Type::TTIOM_BFP4_B) {
        return decode_bfp4_kn_to_nk(raw, rows, cols);
    }
    if (type == gguf::Type::TTIOM_MXFP4_CODED) {
        const auto m = test::devexp::decode_coded(raw, rows, cols);
        return *m.data;
    }
    REQUIRE(type == gguf::Type::TTIOM_BFP8_B);
    const auto m = test::devexp::decode_bfp8_pages(raw, rows, cols);
    return *m.data;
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

void verify_card_host_form(const char* fixture_key, gguf::Type expected_type) {
    const GgufSet set(loader_fixture(card_fixture_rel(fixture_key)));
    REQUIRE(set.is_card_file());
    REQUIRE(set.expert_type(0, Matrix::gate) == expected_type);

    moe::MoeShape shape{};
    shape.backbone_layers = set.layers();
    shape.experts = set.experts();
    shape.k = 2;
    shape.dim = static_cast<int>(set.hidden_size());
    shape.inter = static_cast<int>(set.intermediate_size());
    shape.swiglu_limit = 0.0F;

    auto form = make_host_form(set, shape);
    REQUIRE(form != nullptr);
    CHECK(form->copies_feed_promotions());

    const int layer = 0;
    const int n_rows = 3;
    const int hidden = shape.dim;
    const int inter = shape.inter;

    // Assemble packed expert records (gate || up || down) in memory just like Host Cache slots.
    std::vector<std::vector<std::byte>> records(static_cast<std::size_t>(shape.experts));
    std::vector<std::array<std::vector<float>, 3>> ref_w(static_cast<std::size_t>(shape.experts));
    io::AlignedBuffer tmp;
    constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
    for (int e = 0; e < shape.experts; ++e) {
        auto& rec = records[static_cast<std::size_t>(e)];
        rec.reserve(form->slot_bytes(layer, e));
        for (std::size_t m = 0; m < 3; ++m) {
            const FileRange r = set.expert_slice(layer, kMats[m], e);
            const auto bytes = set.read(r, tmp);
            rec.insert(rec.end(), bytes.begin(), bytes.end());
            const int out_n = (m == 2) ? hidden : inter;
            const int in_k = (m == 2) ? inter : hidden;
            ref_w[static_cast<std::size_t>(e)][m] = decode_card_matrix(expected_type, bytes, out_n, in_k);
        }
        CHECK(rec.size() <= form->slot_bytes(layer, e));
    }

    // Deterministic input activations.
    std::vector<float> x(static_cast<std::size_t>(n_rows) * hidden);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(static_cast<float>(i + 1) * 0.13F) * 0.5F;
    }

    // Two picks per row across different experts.
    std::vector<ColdPick> picks;
    for (int r = 0; r < n_rows; ++r) {
        const int e0 = r % shape.experts;
        const int e1 = (r + 2) % shape.experts;
        picks.push_back(ColdPick{r, e0, 0.65F, 0, records[static_cast<std::size_t>(e0)].data(), nullptr});
        picks.push_back(ColdPick{r, e1, 0.35F, 0, records[static_cast<std::size_t>(e1)].data(), nullptr});
    }

    // Independent FP32 reference.
    std::vector<float> y_ref(static_cast<std::size_t>(n_rows) * hidden, 0.0F);
    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * hidden;
        const auto& w = ref_w[static_cast<std::size_t>(p.expert)];
        std::vector<float> h(static_cast<std::size_t>(inter), 0.0F);
        for (int j = 0; j < inter; ++j) {
            double g = 0.0;
            double u = 0.0;
            for (int i = 0; i < hidden; ++i) {
                g += static_cast<double>(xr[i]) * static_cast<double>(w[0][static_cast<std::size_t>(j) * hidden + i]);
                u += static_cast<double>(xr[i]) * static_cast<double>(w[1][static_cast<std::size_t>(j) * hidden + i]);
            }
            const double silu = g / (1.0 + std::exp(-g));
            h[static_cast<std::size_t>(j)] = static_cast<float>(static_cast<double>(p.weight) * silu * u);
        }
        float* yr = y_ref.data() + static_cast<std::size_t>(p.row) * hidden;
        for (int o = 0; o < hidden; ++o) {
            double acc = 0.0;
            for (int j = 0; j < inter; ++j) {
                acc += static_cast<double>(h[static_cast<std::size_t>(j)]) *
                       static_cast<double>(w[2][static_cast<std::size_t>(o) * inter + j]);
            }
            yr[o] += static_cast<float>(acc);
        }
    }

    ThreadPool pool(ThreadPoolOptions{.cpus = {0, 1}, .unpinned = 2});
    auto kernel = form->make_kernel(pool, n_rows);
    std::vector<float> y_got(static_cast<std::size_t>(n_rows) * hidden, -1.0F);
    kernel->start(layer, x, n_rows, picks, y_got, -1, WaveReads{});
    (void)kernel->wait();

    const double err = rel_l2(y_got, y_ref);
    CAPTURE(fixture_key);
    CAPTURE(err);
    CHECK(err <= 1e-4);
}

}  // namespace

TEST_SUITE("card_hostform") {
    TEST_CASE("card host form evaluates TTIOM_BFP4_B slices within 1e-4 of FP32 reference") {
        verify_card_host_form("bfp4_single", gguf::Type::TTIOM_BFP4_B);
    }

    TEST_CASE("card host form evaluates TTIOM_MXFP4_CODED slices within 1e-4 of FP32 reference") {
        verify_card_host_form("mxfp4_single", gguf::Type::TTIOM_MXFP4_CODED);
    }

    TEST_CASE("card host form evaluates TTIOM_BFP8_B slices within 1e-4 of FP32 reference") {
        verify_card_host_form("bfp8_single", gguf::Type::TTIOM_BFP8_B);
    }
}
