// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <vector>

#include "alloc_hook.hpp"
#include "devexp/bfp8.hpp"
#include "devexp/coded.hpp"
#include "host/cpu_features.hpp"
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

float round_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u = (u + 0x7FFFU + lsb) & 0xFFFF0000U;
    float out = 0.0F;
    std::memcpy(&out, &u, sizeof(out));
    return out;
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

struct CardFixtureData {
    GgufSet set;
    moe::MoeShape shape{};
    std::unique_ptr<HostForm> form;
    std::vector<std::vector<std::byte>> records;
    std::vector<std::array<std::vector<float>, 3>> ref_w;

    CardFixtureData(const char* fixture_key, gguf::Type expected_type, float swiglu_limit = 0.0F) :
        set(loader_fixture(card_fixture_rel(fixture_key))) {
        REQUIRE(set.is_card_file());
        REQUIRE(set.expert_type(0, Matrix::gate) == expected_type);

        shape.backbone_layers = set.layers();
        shape.experts = set.experts();
        shape.k = 2;
        shape.dim = static_cast<int>(set.hidden_size());
        shape.inter = static_cast<int>(set.intermediate_size());
        shape.swiglu_limit = swiglu_limit;

        form = make_host_form(set, shape);
        REQUIRE(form != nullptr);
        CHECK(form->copies_feed_promotions());

        records.resize(static_cast<std::size_t>(shape.experts));
        ref_w.resize(static_cast<std::size_t>(shape.experts));
        io::AlignedBuffer tmp;
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (int e = 0; e < shape.experts; ++e) {
            auto& rec = records[static_cast<std::size_t>(e)];
            rec.reserve(form->slot_bytes(0, e));
            for (std::size_t m = 0; m < 3; ++m) {
                const FileRange r = set.expert_slice(0, kMats[m], e);
                const auto bytes = set.read(r, tmp);
                rec.insert(rec.end(), bytes.begin(), bytes.end());
                const int out_n = (m == 2) ? shape.dim : shape.inter;
                const int in_k = (m == 2) ? shape.inter : shape.dim;
                ref_w[static_cast<std::size_t>(e)][m] = decode_card_matrix(expected_type, bytes, out_n, in_k);
            }
            CHECK(rec.size() <= form->slot_bytes(0, e));
        }
    }
};

std::vector<float> make_inputs(int n_rows, int hidden) {
    std::vector<float> x(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden));
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(static_cast<float>(i + 1) * 0.13F) * 0.5F;
    }
    return x;
}

std::vector<float> eval_reference(
    const CardFixtureData& fix,
    std::span<const float> x,
    int n_rows,
    std::span<const ColdPick> picks,
    bool bf16_activations) {
    const int hidden = fix.shape.dim;
    const int inter = fix.shape.inter;
    const float limit = fix.shape.swiglu_limit;

    std::vector<float> y_ref(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden), 0.0F);
    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(hidden);
        const auto& w = fix.ref_w[static_cast<std::size_t>(p.expert)];
        std::vector<float> h(static_cast<std::size_t>(inter), 0.0F);
        for (int j = 0; j < inter; ++j) {
            double g = 0.0;
            double u = 0.0;
            for (int i = 0; i < hidden; ++i) {
                const float xi = bf16_activations ? round_bf16(xr[i]) : xr[i];
                g += static_cast<double>(xi) * static_cast<double>(w[0][static_cast<std::size_t>(j) * hidden + i]);
                u += static_cast<double>(xi) * static_cast<double>(w[1][static_cast<std::size_t>(j) * hidden + i]);
            }
            double gv = bf16_activations ? static_cast<double>(round_bf16(static_cast<float>(g))) : g;
            double uv = bf16_activations ? static_cast<double>(round_bf16(static_cast<float>(u))) : u;
            if (limit > 0.0F) {
                gv = std::min(gv, static_cast<double>(limit));
                uv = std::clamp(uv, -static_cast<double>(limit), static_cast<double>(limit));
            }
            const double silu = gv / (1.0 + std::exp(-gv));
            const float hv = static_cast<float>(static_cast<double>(p.weight) * silu * uv);
            h[static_cast<std::size_t>(j)] = bf16_activations ? round_bf16(hv) : hv;
        }
        float* yr = y_ref.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(hidden);
        for (int o = 0; o < hidden; ++o) {
            double acc = 0.0;
            for (int j = 0; j < inter; ++j) {
                acc += static_cast<double>(h[static_cast<std::size_t>(j)]) *
                       static_cast<double>(w[2][static_cast<std::size_t>(o) * inter + j]);
            }
            yr[o] += static_cast<float>(acc);
        }
    }
    return y_ref;
}

void verify_card_host_form_accuracy(const char* fixture_key, gguf::Type expected_type) {
    const CardFixtureData fix(fixture_key, expected_type);
    const int n_rows = 3;
    const int hidden = fix.shape.dim;
    const auto x = make_inputs(n_rows, hidden);

    std::vector<ColdPick> picks;
    for (int r = 0; r < n_rows; ++r) {
        const int e0 = r % fix.shape.experts;
        const int e1 = (r + 2) % fix.shape.experts;
        picks.push_back(ColdPick{r, e0, 0.65F, 0, fix.records[static_cast<std::size_t>(e0)].data(), nullptr});
        picks.push_back(ColdPick{r, e1, 0.35F, 0, fix.records[static_cast<std::size_t>(e1)].data(), nullptr});
    }

    const auto y_ref_fp32 = eval_reference(fix, x, n_rows, picks, /*bf16_activations=*/false);

    ThreadPool pool(ThreadPoolOptions{.cpus = {0, 1}, .unpinned = 2});
    auto kernel = fix.form->make_kernel(pool, n_rows);
    std::vector<float> y_got(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden), -1.0F);
    kernel->start(0, x, n_rows, picks, y_got, -1, WaveReads{});
    (void)kernel->wait();

    const bool avx512_active = detail::missing_mxfp4_cpu_feature(detail::cpu_features()) == nullptr;
    const bool uses_bf16_act = avx512_active && (expected_type == gguf::Type::TTIOM_MXFP4_CODED);
    const double err_fp32 = rel_l2(y_got, y_ref_fp32);
    CAPTURE(fixture_key);
    CAPTURE(err_fp32);
    CHECK(err_fp32 <= (uses_bf16_act ? 1e-2 : 1e-4));

    if (uses_bf16_act) {
        const auto y_ref_bf16 = eval_reference(fix, x, n_rows, picks, /*bf16_activations=*/true);
        const double err_bf16 = rel_l2(y_got, y_ref_bf16);
        CAPTURE(err_bf16);
        CHECK(err_bf16 <= 1e-4);
    }
}

void verify_multirow_invariance(const char* fixture_key, gguf::Type expected_type, float swiglu_limit) {
    const CardFixtureData fix(fixture_key, expected_type, swiglu_limit);
    constexpr int kRows = 19;  // > kChunk (16), covers full chunk + tail
    const int hidden = fix.shape.dim;
    const auto x = make_inputs(kRows, hidden);

    // Route all 19 rows through the same two experts so every expert receives 19 slots (16 + 3).
    std::vector<ColdPick> picks;
    for (int r = 0; r < kRows; ++r) {
        const int e0 = 0;
        const int e1 = 1 % fix.shape.experts;
        const float w0 = 0.55F + 0.01F * static_cast<float>(r % 5);
        const float w1 = 1.0F - w0;
        picks.push_back(ColdPick{r, e0, w0, 0, fix.records[static_cast<std::size_t>(e0)].data(), nullptr});
        picks.push_back(ColdPick{r, e1, w1, 0, fix.records[static_cast<std::size_t>(e1)].data(), nullptr});
    }

    ThreadPool pool(ThreadPoolOptions{.cpus = {0, 1}, .unpinned = 2});
    auto kernel_multi = fix.form->make_kernel(pool, kRows);
    std::vector<float> y_multi(static_cast<std::size_t>(kRows) * static_cast<std::size_t>(hidden), -1.0F);
    kernel_multi->start(0, x, kRows, picks, y_multi, -1, WaveReads{});
    (void)kernel_multi->wait();

    auto kernel_single = fix.form->make_kernel(pool, 1);
    std::vector<float> y_single(static_cast<std::size_t>(hidden), -1.0F);
    for (int r = 0; r < kRows; ++r) {
        std::vector<ColdPick> row_picks;
        for (const ColdPick& p : picks) {
            if (p.row == r) {
                ColdPick single = p;
                single.row = 0;
                row_picks.push_back(single);
            }
        }
        const std::span<const float> x_row(
            x.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden),
            static_cast<std::size_t>(hidden));
        kernel_single->start(0, x_row, 1, row_picks, y_single, -1, WaveReads{});
        (void)kernel_single->wait();

        const float* got_row = y_multi.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden);
        CAPTURE(fixture_key);
        CAPTURE(swiglu_limit);
        CAPTURE(r);
        CHECK(std::memcmp(got_row, y_single.data(), static_cast<std::size_t>(hidden) * sizeof(float)) == 0);
    }
}

void verify_scalar_fallback(const char* fixture_key, gguf::Type expected_type) {
    detail::CpuFeatures no_bf16 = detail::detect_cpu_features();
    no_bf16.avx512bf16 = false;
    detail::ScopedCpuFeatures guard(no_bf16);
    REQUIRE(detail::missing_mxfp4_cpu_feature(detail::cpu_features()) != nullptr);

    const CardFixtureData fix(fixture_key, expected_type);
    const int n_rows = 3;
    const int hidden = fix.shape.dim;
    const auto x = make_inputs(n_rows, hidden);

    std::vector<ColdPick> picks;
    for (int r = 0; r < n_rows; ++r) {
        const int e0 = r % fix.shape.experts;
        const int e1 = (r + 1) % fix.shape.experts;
        picks.push_back(ColdPick{r, e0, 0.6F, 0, fix.records[static_cast<std::size_t>(e0)].data(), nullptr});
        picks.push_back(ColdPick{r, e1, 0.4F, 0, fix.records[static_cast<std::size_t>(e1)].data(), nullptr});
    }

    const auto y_ref = eval_reference(fix, x, n_rows, picks, /*bf16_activations=*/false);

    ThreadPool pool(ThreadPoolOptions{.cpus = {0, 1}, .unpinned = 2});
    auto kernel = fix.form->make_kernel(pool, n_rows);
    std::vector<float> y_got(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden), -1.0F);
    kernel->start(0, x, n_rows, picks, y_got, -1, WaveReads{});
    (void)kernel->wait();

    const double err = rel_l2(y_got, y_ref);
    CAPTURE(fixture_key);
    CAPTURE(err);
    CHECK(err <= 1e-4);
}

void verify_scratch_bounds(const char* fixture_key, gguf::Type expected_type) {
    const CardFixtureData fix(fixture_key, expected_type);
    constexpr int kMaxRows = 19;
    const int hidden = fix.shape.dim;
    const int inter = fix.shape.inter;

    const std::uint64_t expected_row_scratch =
        (expected_type == gguf::Type::TTIOM_MXFP4_CODED ? static_cast<std::uint64_t>(hidden) * 2ULL : 0ULL) +
        static_cast<std::uint64_t>(fix.shape.k) * static_cast<std::uint64_t>(inter) * sizeof(float);
    CHECK(fix.form->sweep_row_scratch() == expected_row_scratch);
    CHECK(fix.form->scratch_bytes(kMaxRows + 1) - fix.form->scratch_bytes(kMaxRows) >= fix.form->sweep_row_scratch());

    ThreadPool pool(ThreadPoolOptions{.cpus = {0, 1}, .unpinned = 2});

    test::host::start_counting_allocations();
    auto kernel = fix.form->make_kernel(pool, kMaxRows);
    (void)test::host::stop_counting_allocations();
    const std::size_t kernel_alloc = test::host::allocated_bytes();
    CAPTURE(fixture_key);
    CAPTURE(kernel_alloc);
    CAPTURE(fix.form->scratch_bytes(kMaxRows));
    CHECK(kernel_alloc <= fix.form->scratch_bytes(kMaxRows));

    const auto x = make_inputs(kMaxRows, hidden);
    std::vector<ColdPick> picks;
    for (int r = 0; r < kMaxRows; ++r) {
        picks.push_back(ColdPick{r, 0, 1.0F, 0, fix.records[0].data(), nullptr});
    }
    std::vector<float> y(static_cast<std::size_t>(kMaxRows) * static_cast<std::size_t>(hidden), 0.0F);

    test::host::start_counting_allocations();
    kernel->start(0, x, kMaxRows, picks, y, -1, WaveReads{});
    (void)kernel->wait();
    const std::size_t run_allocs = test::host::stop_counting_allocations();
    CHECK(run_allocs == 0);
}

void verify_subnormal_and_zero_exponents(const char* fixture_key, gguf::Type expected_type) {
    const CardFixtureData fix(fixture_key, expected_type);
    const int hidden = fix.shape.dim;
    const int inter = fix.shape.inter;

    // Build a synthetic expert record with e = 0, subnormal exponents (1..6), and normal exponents (127..136).
    std::vector<std::byte> synth = fix.records[0];
    const std::size_t tile_bytes = (expected_type == gguf::Type::TTIOM_BFP4_B) ? 576U : 1088U;
    constexpr std::array<std::uint8_t, 16> kExps = {0, 1, 2, 3, 4, 5, 6, 7, 127, 128, 129, 130, 132, 133, 134, 0};
    for (std::size_t off = 0; off + tile_bytes <= synth.size(); off += tile_bytes) {
        for (int f = 0; f < 4; ++f) {
            for (int fr = 0; fr < 16; ++fr) {
                synth[off + static_cast<std::size_t>(f) * 16U + static_cast<std::size_t>(fr)] =
                    static_cast<std::byte>(kExps[static_cast<std::size_t>(fr)]);
            }
        }
    }

    const std::size_t gate_sz = fix.set.expert_slice(0, Matrix::gate, 0).size;
    const std::size_t up_sz = fix.set.expert_slice(0, Matrix::up, 0).size;
    const std::size_t down_sz = fix.set.expert_slice(0, Matrix::down, 0).size;

    const auto w_gate = decode_card_matrix(expected_type, std::span(synth).subspan(0, gate_sz), inter, hidden);
    const auto w_up = decode_card_matrix(expected_type, std::span(synth).subspan(gate_sz, up_sz), inter, hidden);
    const auto w_down =
        decode_card_matrix(expected_type, std::span(synth).subspan(gate_sz + up_sz, down_sz), hidden, inter);

    const int n_rows = 2;
    const auto x = make_inputs(n_rows, hidden);
    std::vector<ColdPick> picks = {
        ColdPick{0, 0, 0.75F, 0, synth.data(), nullptr},
        ColdPick{1, 0, 0.25F, 0, synth.data(), nullptr},
    };

    std::vector<float> y_ref(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden), 0.0F);
    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(hidden);
        std::vector<float> h(static_cast<std::size_t>(inter), 0.0F);
        for (int j = 0; j < inter; ++j) {
            double g = 0.0;
            double u = 0.0;
            for (int i = 0; i < hidden; ++i) {
                g += static_cast<double>(xr[i]) * static_cast<double>(w_gate[static_cast<std::size_t>(j) * hidden + i]);
                u += static_cast<double>(xr[i]) * static_cast<double>(w_up[static_cast<std::size_t>(j) * hidden + i]);
            }
            const double silu = g / (1.0 + std::exp(-g));
            h[static_cast<std::size_t>(j)] = static_cast<float>(static_cast<double>(p.weight) * silu * u);
        }
        float* yr = y_ref.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(hidden);
        for (int o = 0; o < hidden; ++o) {
            double acc = 0.0;
            for (int j = 0; j < inter; ++j) {
                acc += static_cast<double>(h[static_cast<std::size_t>(j)]) *
                       static_cast<double>(w_down[static_cast<std::size_t>(o) * inter + j]);
            }
            yr[o] += static_cast<float>(acc);
        }
    }

    ThreadPool pool(ThreadPoolOptions{.cpus = {0, 1}, .unpinned = 2});
    auto kernel = fix.form->make_kernel(pool, n_rows);
    std::vector<float> y_got(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden), -1.0F);
    kernel->start(0, x, n_rows, picks, y_got, -1, WaveReads{});
    (void)kernel->wait();

    const double err = rel_l2(y_got, y_ref);
    CAPTURE(fixture_key);
    CAPTURE(err);
    CHECK(err <= 1e-4);
}

}  // namespace

TEST_SUITE("card_hostform") {
    TEST_CASE("card host form evaluates TTIOM_BFP4_B slices within 1e-4 of FP32 reference") {
        verify_card_host_form_accuracy("bfp4_single", gguf::Type::TTIOM_BFP4_B);
    }

    TEST_CASE("card host form evaluates TTIOM_MXFP4_CODED slices within BF16 and FP32 bounds") {
        verify_card_host_form_accuracy("mxfp4_single", gguf::Type::TTIOM_MXFP4_CODED);
    }

    TEST_CASE("card host form evaluates TTIOM_BFP8_B slices within 1e-4 of FP32 reference") {
        verify_card_host_form_accuracy("bfp8_single", gguf::Type::TTIOM_BFP8_B);
    }

    TEST_CASE("card host form multi-row evaluation matches single-row evaluation bitwise") {
        for (const float limit : {0.0F, 2.0F}) {
            verify_multirow_invariance("bfp4_single", gguf::Type::TTIOM_BFP4_B, limit);
            verify_multirow_invariance("mxfp4_single", gguf::Type::TTIOM_MXFP4_CODED, limit);
            verify_multirow_invariance("bfp8_single", gguf::Type::TTIOM_BFP8_B, limit);
        }
    }

    TEST_CASE("card host form falls back to scalar without AVX512_BF16") {
        verify_scalar_fallback("bfp4_single", gguf::Type::TTIOM_BFP4_B);
        verify_scalar_fallback("mxfp4_single", gguf::Type::TTIOM_MXFP4_CODED);
        verify_scalar_fallback("bfp8_single", gguf::Type::TTIOM_BFP8_B);
    }

    TEST_CASE("card host form scratch_bytes and sweep_row_scratch bound kernel allocations") {
        verify_scratch_bounds("bfp4_single", gguf::Type::TTIOM_BFP4_B);
        verify_scratch_bounds("mxfp4_single", gguf::Type::TTIOM_MXFP4_CODED);
        verify_scratch_bounds("bfp8_single", gguf::Type::TTIOM_BFP8_B);
    }

    TEST_CASE("card host form handles zero and subnormal exponents accurately") {
        verify_subnormal_and_zero_exponents("bfp4_single", gguf::Type::TTIOM_BFP4_B);
        verify_subnormal_and_zero_exponents("bfp8_single", gguf::Type::TTIOM_BFP8_B);
    }
}
