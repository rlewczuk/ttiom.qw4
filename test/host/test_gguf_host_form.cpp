// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "coded.hpp"
#include "gguf_writer.hpp"
#include "host/gguf_host_form.hpp"
#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;
using ttiom::test::GgufWriter;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        static std::atomic<int> seq{0};
        path = fs::temp_directory_path() /
               ("ttiom-gguf-hostform-" + std::string(name) + "-" + std::to_string(seq.fetch_add(1)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

std::uint16_t fp32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
}

std::uint16_t fp32_to_fp16(float f) {
    constexpr float scale_to_inf = 0x1.0p+112F;
    constexpr float scale_to_zero = 0x1.0p-110F;
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;

    std::uint32_t w = 0;
    std::memcpy(&w, &f, sizeof(w));
    const std::uint32_t shl1_w = w + w;
    const std::uint32_t sign = w & 0x80000000U;
    std::uint32_t bias = shl1_w & 0xFF000000U;
    if (bias < 0x71000000U) {
        bias = 0x71000000U;
    }

    const std::uint32_t shifted = (bias >> 1U) + 0x07800000U;
    float shifted_f = 0.0F;
    std::memcpy(&shifted_f, &shifted, sizeof(shifted_f));
    base = shifted_f + base;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &base, sizeof(bits));
    const std::uint32_t exp_bits = (bits >> 13U) & 0x00007C00U;
    const std::uint32_t mantissa_bits = bits & 0x00000FFFU;
    const std::uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<std::uint16_t>((sign >> 16U) | (shl1_w > 0xFF000000U ? 0x7E00U : nonsign));
}

std::vector<std::byte> make_tensor_bytes(gguf::Type type, int experts, int n, int k, std::uint64_t seed) {
    th::Rng rng(seed);
    const auto tr = gguf::traits(type);
    const std::size_t row_bytes = static_cast<std::size_t>(k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
    std::vector<std::byte> buf(static_cast<std::size_t>(experts) * static_cast<std::size_t>(n) * row_bytes);
    if (type == gguf::Type::MXFP4) {
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < n; ++r) {
                for (int b = 0; b < k / 32; ++b) {
                    auto* blk = reinterpret_cast<std::uint8_t*>(
                        buf.data() + (static_cast<std::size_t>(e) * static_cast<std::size_t>(n) + r) * row_bytes +
                        static_cast<std::size_t>(b) * 17);
                    blk[0] = static_cast<std::uint8_t>(118 + rng.below(5));
                    for (int j = 0; j < 16; ++j) {
                        blk[1 + j] = static_cast<std::uint8_t>(rng.below(256));
                    }
                }
            }
        }
    } else if (type == gguf::Type::BF16 || type == gguf::Type::F16) {
        auto* dst = reinterpret_cast<std::uint16_t*>(buf.data());
        const std::size_t total =
            static_cast<std::size_t>(experts) * static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        for (std::size_t i = 0; i < total; ++i) {
            const auto v = static_cast<float>(rng.uniform(-0.25, 0.25));
            dst[i] = (type == gguf::Type::BF16) ? fp32_to_bf16(v) : fp32_to_fp16(v);
        }
    } else {
        for (std::byte& b : buf) {
            b = static_cast<std::byte>(rng.below(256));
        }
    }
    return buf;
}

float ref_dequant_dot(gguf::Type type, const std::byte* row_ptr, std::size_t row_bytes, int k, const float* x) {
    std::vector<float> w(static_cast<std::size_t>(k));
    gguf::dequantize_row(type, {row_ptr, row_bytes}, w, static_cast<std::size_t>(k));
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
        acc += static_cast<double>(w[static_cast<std::size_t>(i)]) * static_cast<double>(x[i]);
    }
    return static_cast<float>(acc);
}

std::vector<float> ref_moe_ffn(
    const moe::MoeShape& shape,
    std::array<gguf::Type, 3> types,
    std::span<const float> x,
    int n_rows,
    std::span<const ColdPick> picks) {
    const auto row_bytes = [&](gguf::Type t, int k) {
        const auto tr = gguf::traits(t);
        return static_cast<std::size_t>(k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
    };
    const std::size_t rb_g = row_bytes(types[0], shape.dim);
    const std::size_t rb_u = row_bytes(types[1], shape.dim);
    const std::size_t rb_d = row_bytes(types[2], shape.inter);
    const std::size_t sz_g = static_cast<std::size_t>(shape.inter) * rb_g;
    const std::size_t sz_u = static_cast<std::size_t>(shape.inter) * rb_u;

    std::vector<float> y(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(shape.dim), 0.0F);
    std::vector<float> h(static_cast<std::size_t>(shape.inter));
    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        const std::byte* gate = p.record;
        const std::byte* up = gate + sz_g;
        const std::byte* down = up + sz_u;
        for (int j = 0; j < shape.inter; ++j) {
            float g = ref_dequant_dot(types[0], gate + static_cast<std::size_t>(j) * rb_g, rb_g, shape.dim, xr);
            float u = ref_dequant_dot(types[1], up + static_cast<std::size_t>(j) * rb_u, rb_u, shape.dim, xr);
            if (shape.swiglu_limit > 0.0F) {
                g = std::min(g, shape.swiglu_limit);
                u = std::clamp(u, -shape.swiglu_limit, shape.swiglu_limit);
            }
            const float silu = g / (1.0F + std::exp(-g));
            h[static_cast<std::size_t>(j)] = p.weight * (silu * u);
        }
        float* yr = y.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        for (int c = 0; c < shape.dim; ++c) {
            yr[c] += ref_dequant_dot(types[2], down + static_cast<std::size_t>(c) * rb_d, rb_d, shape.inter, h.data());
        }
    }
    return y;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

std::vector<std::byte> load_record(const GgufSet& gs, int layer, int expert) {
    std::vector<std::byte> rec;
    io::AlignedBuffer tmp(4096);
    for (Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
        const FileRange r = gs.expert_slice(layer, m, expert);
        const auto bytes = gs.read(r, tmp);
        rec.insert(rec.end(), bytes.begin(), bytes.end());
    }
    return rec;
}

void add_qwen4_meta(GgufWriter& w, int layers, int experts, int dim, int inter) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", static_cast<std::uint32_t>(layers));
    w.add_u32("qwen4exp.expert_count", static_cast<std::uint32_t>(experts));
    w.add_u32("qwen4exp.embedding_length", static_cast<std::uint32_t>(dim));
    w.add_u32("qwen4exp.expert_feed_forward_length", static_cast<std::uint32_t>(inter));
}

TEST_SUITE("gguf_hostform") {
    TEST_CASE("single-file split and fused GGUFs: metadata, copies_feed_promotions, and accuracy") {
        for (const bool fused : {false, true}) {
            TempDir dir(fused ? "fused" : "split");
            constexpr int layers = 2;
            constexpr int experts = 3;
            constexpr int dim = 128;
            constexpr int inter = 64;
            const moe::MoeShape shape{
                .backbone_layers = layers,
                .experts = experts,
                .k = 2,
                .dim = dim,
                .inter = inter,
                .swiglu_limit = 0.0F};

            const fs::path gguf_path = dir.path / "model.gguf";
            GgufWriter w;
            add_qwen4_meta(w, layers, experts, dim, inter);
            for (int l = 0; l < layers; ++l) {
                const std::string pfx = "blk." + std::to_string(l) + ".";
                if (fused) {
                    w.add_tensor(
                        pfx + "ffn_gate_up_exps.weight",
                        gguf::Type::MXFP4,
                        {dim, 2 * inter, experts},
                        make_tensor_bytes(gguf::Type::MXFP4, experts, 2 * inter, dim, 100 + 3 * l));
                } else {
                    w.add_tensor(
                        pfx + "ffn_gate_exps.weight",
                        gguf::Type::MXFP4,
                        {dim, inter, experts},
                        make_tensor_bytes(gguf::Type::MXFP4, experts, inter, dim, 100 + 3 * l));
                    w.add_tensor(
                        pfx + "ffn_up_exps.weight",
                        gguf::Type::MXFP4,
                        {dim, inter, experts},
                        make_tensor_bytes(gguf::Type::MXFP4, experts, inter, dim, 101 + 3 * l));
                }
                w.add_tensor(
                    pfx + "ffn_down_exps.weight",
                    gguf::Type::MXFP4,
                    {inter, dim, experts},
                    make_tensor_bytes(gguf::Type::MXFP4, experts, dim, inter, 102 + 3 * l));
            }
            w.write(gguf_path);

            GgufSet gs(gguf_path);
            auto form = make_host_form(gs, shape);
            CHECK(form->copies_feed_promotions() == true);
            CHECK(form->scratch_bytes(8) > 0);
            CHECK(form->sweep_row_scratch() > 0);

            const std::uint64_t expected_payload = static_cast<std::uint64_t>(inter) * (dim / 32) * 17 * 2 +
                                                   static_cast<std::uint64_t>(dim) * (inter / 32) * 17;
            const std::uint64_t expected_slot = (expected_payload + 4095) / 4096 * 4096;
            CHECK(form->slot_bytes(0, 0) == expected_slot);
            CHECK(form->slot_bytes(1, 2) == expected_slot);

            const auto slices = form->locate_slices(0, 1);
            for (int m = 0; m < 3; ++m) {
                CHECK(reader::file_pack(slices[static_cast<std::size_t>(m)].file) == reader::Pack::coded);
                CHECK(reader::file_shard(slices[static_cast<std::size_t>(m)].file) == 0);
            }

            std::vector<std::vector<std::byte>> recs;
            for (int e = 0; e < experts; ++e) {
                recs.push_back(load_record(gs, 0, e));
            }
            constexpr int n_rows = 4;
            th::Rng rng(77);
            std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
            for (float& v : x) {
                v = static_cast<float>(rng.uniform(-0.3, 0.3));
            }
            std::vector<ColdPick> picks;
            for (int r = 0; r < n_rows; ++r) {
                picks.push_back({r, r % experts, 0.4F, 0, recs[static_cast<std::size_t>(r % experts)].data(), nullptr});
                picks.push_back(
                    {r, (r + 1) % experts, 0.6F, 0, recs[static_cast<std::size_t>((r + 1) % experts)].data(), nullptr});
            }

            ThreadPool pool1(th::pool_options(1));
            ThreadPool pool4(th::pool_options(4));
            auto k1 = form->make_kernel(pool1, n_rows);
            auto k4 = form->make_kernel(pool4, n_rows);

            std::vector<float> y1(static_cast<std::size_t>(n_rows) * dim, 99.0F);
            std::vector<float> y4(static_cast<std::size_t>(n_rows) * dim, 99.0F);
            k1->start(0, x, n_rows, picks, y1, -1, {});
            k1->wait();
            k4->start(0, x, n_rows, picks, y4, -1, {});
            k4->wait();

            CHECK(std::memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0);

            const auto ref =
                ref_moe_ffn(shape, {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}, x, n_rows, picks);
            CHECK(rel_l2(y1, ref) <= 2e-2);

            const std::array<int, 2> ids = {0, 2};
            const auto decoded = ttiom::test::devexp::decode_coded_experts(gs, 1, ids);
            REQUIRE(decoded.size() == 2);
            io::AlignedBuffer tmp(4096);
            for (const int e : ids) {
                const auto& ex = decoded.at(e);
                CHECK(ex.gate.rows == inter);
                CHECK(ex.gate.cols == dim);
                CHECK(ex.up.rows == inter);
                CHECK(ex.up.cols == dim);
                CHECK(ex.down.rows == dim);
                CHECK(ex.down.cols == inter);
                const auto g_raw = gs.read(gs.expert_slice(1, Matrix::gate, e), tmp);
                std::vector<float> row_ref(dim);
                const std::size_t rb = static_cast<std::size_t>(dim / 32) * 17;
                gguf::dequantize_row(gguf::Type::MXFP4, g_raw.subspan(0, rb), row_ref, dim);
                CHECK(std::memcmp(ex.gate.row(0), row_ref.data(), row_ref.size() * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("multi-shard mixed-type GGUF: copies_feed_promotions, shard IDs, and fail-fast checks") {
        TempDir dir("multi-shard");
        constexpr int layers = 2;
        constexpr int experts = 2;
        constexpr int dim = 128;
        constexpr int inter = 64;
        const moe::MoeShape shape{
            .backbone_layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 0.0F};

        const fs::path s0 = dir.path / "model-00001-of-00002.gguf";
        const fs::path s1 = dir.path / "model-00002-of-00002.gguf";

        GgufWriter w0;
        add_qwen4_meta(w0, layers, experts, dim, inter);
        w0.add_u16("split.no", 0);
        w0.add_u16("split.count", 2);
        w0.add_i32("split.tensors.count", 6);
        w0.add_tensor(
            "blk.0.ffn_gate_exps.weight",
            gguf::Type::MXFP4,
            {dim, inter, experts},
            make_tensor_bytes(gguf::Type::MXFP4, experts, inter, dim, 1));
        w0.add_tensor(
            "blk.0.ffn_up_exps.weight",
            gguf::Type::F16,
            {dim, inter, experts},
            make_tensor_bytes(gguf::Type::F16, experts, inter, dim, 2));
        w0.add_tensor(
            "blk.0.ffn_down_exps.weight",
            gguf::Type::BF16,
            {inter, dim, experts},
            make_tensor_bytes(gguf::Type::BF16, experts, dim, inter, 3));
        w0.write(s0);

        GgufWriter w1;
        w1.set_alignment(4096);
        w1.add_u16("split.no", 1);
        w1.add_u16("split.count", 2);
        w1.add_i32("split.tensors.count", 6);
        w1.add_tensor(
            "blk.1.ffn_gate_exps.weight",
            gguf::Type::BF16,
            {dim, inter, experts},
            make_tensor_bytes(gguf::Type::BF16, experts, inter, dim, 4));
        w1.add_tensor(
            "blk.1.ffn_up_exps.weight",
            gguf::Type::BF16,
            {dim, inter, experts},
            make_tensor_bytes(gguf::Type::BF16, experts, inter, dim, 5));
        w1.add_tensor(
            "blk.1.ffn_down_exps.weight",
            gguf::Type::F16,
            {inter, dim, experts},
            make_tensor_bytes(gguf::Type::F16, experts, dim, inter, 6));
        w1.write(s1);

        GgufSet gs(s0);
        auto form = make_host_form(gs, shape);
        CHECK(form->copies_feed_promotions() == true);

        for (int m = 0; m < 3; ++m) {
            const auto s0_file = form->locate_slices(0, 0)[static_cast<std::size_t>(m)].file;
            const auto s1_file = form->locate_slices(1, 1)[static_cast<std::size_t>(m)].file;
            CHECK(reader::file_pack(s0_file) == reader::Pack::coded);
            CHECK(reader::file_shard(s0_file) == 0);
            CHECK(reader::file_pack(s1_file) == reader::Pack::coded);
            CHECK(reader::file_shard(s1_file) == 1);
        }

        // decode_coded_experts(GgufSet, ...) on mixed-quant multi-shard layers
        {
            const std::array<int, 2> ids = {0, 1};
            io::AlignedBuffer tmp(4096);
            for (int l = 0; l < layers; ++l) {
                const auto decoded = ttiom::test::devexp::decode_coded_experts(gs, l, ids);
                REQUIRE(decoded.size() == 2);
                const std::array<Matrix, 3> mats = {Matrix::gate, Matrix::up, Matrix::down};
                for (const int e : ids) {
                    const auto& ex = decoded.at(e);
                    const std::array<const ttiom::test::devexp::Matrix*, 3> ptrs = {&ex.gate, &ex.up, &ex.down};
                    for (std::size_t m = 0; m < 3; ++m) {
                        const int rows = (m == 2) ? dim : inter;
                        const int cols = (m == 2) ? inter : dim;
                        REQUIRE(ptrs[m]->rows == rows);
                        REQUIRE(ptrs[m]->cols == cols);
                        const gguf::Type t = gs.expert_type(l, mats[m]);
                        const auto tr = gguf::traits(t);
                        const std::size_t rb = (static_cast<std::size_t>(cols) / tr.block_elems) * tr.block_bytes;
                        const auto raw = gs.read(gs.expert_slice(l, mats[m], e), tmp);
                        std::vector<float> row_ref(static_cast<std::size_t>(cols));
                        for (int r : {0, rows - 1}) {
                            gguf::dequantize_row(
                                t,
                                raw.subspan(static_cast<std::size_t>(r) * rb, rb),
                                row_ref,
                                static_cast<std::size_t>(cols));
                            CHECK(std::memcmp(ptrs[m]->row(r), row_ref.data(), row_ref.size() * sizeof(float)) == 0);
                        }
                    }
                }
            }
        }

        // Shape mismatch fails fast
        moe::MoeShape bad_dim = shape;
        bad_dim.dim = 256;
        CHECK_THROWS_AS(make_host_form(gs, bad_dim), std::invalid_argument);

        moe::MoeShape bad_limit = shape;
        bad_limit.swiglu_limit = -1.0F;
        CHECK_THROWS_AS(make_host_form(gs, bad_limit), std::invalid_argument);

        // Unregistered quant type fails fast
        TempDir bad_dir("unregistered");
        const fs::path bad_path = bad_dir.path / "bad.gguf";
        GgufWriter wb;
        add_qwen4_meta(wb, 1, 1, dim, inter);
        wb.add_tensor(
            "blk.0.ffn_gate_exps.weight",
            gguf::Type::F32,
            {dim, inter, 1},
            make_tensor_bytes(gguf::Type::F32, 1, inter, dim, 9));
        wb.add_tensor(
            "blk.0.ffn_up_exps.weight",
            gguf::Type::MXFP4,
            {dim, inter, 1},
            make_tensor_bytes(gguf::Type::MXFP4, 1, inter, dim, 10));
        wb.add_tensor(
            "blk.0.ffn_down_exps.weight",
            gguf::Type::MXFP4,
            {inter, dim, 1},
            make_tensor_bytes(gguf::Type::MXFP4, 1, dim, inter, 11));
        wb.write(bad_path);
        GgufSet bad_gs(bad_path);
        const moe::MoeShape one_shape{
            .backbone_layers = 1, .experts = 1, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 0.0F};
        CHECK_THROWS_AS(make_host_form(bad_gs, one_shape), std::runtime_error);
    }

    TEST_CASE("uniform and mixed-type layers with swiglu_limit == 0 and > 0, WaveReads, and bit determinism") {
        constexpr int dim = 128;
        constexpr int inter = 64;
        constexpr int experts = 4;
        constexpr int n_rows = 4;

        const std::array<std::array<gguf::Type, 3>, 5> type_configs = {{
            {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
            {gguf::Type::BF16, gguf::Type::BF16, gguf::Type::BF16},
            {gguf::Type::F16, gguf::Type::F16, gguf::Type::F16},
            {gguf::Type::MXFP4, gguf::Type::F16, gguf::Type::BF16},
            {gguf::Type::BF16, gguf::Type::MXFP4, gguf::Type::F16},
        }};

        for (const float limit : {0.0F, 1.5F}) {
            const moe::MoeShape shape{
                .backbone_layers = 1, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = limit};

            th::Rng rng(555 + static_cast<std::uint64_t>(limit * 10));
            std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
            for (float& v : x) {
                // Large enough that swiglu_limit = 1.5 actually clamps some gate/up values
                v = static_cast<float>(rng.uniform(-1.5, 1.5));
            }

            for (std::size_t ci = 0; ci < type_configs.size(); ++ci) {
                const auto& types = type_configs[ci];
                const std::array<std::array<gguf::Type, 3>, 1> layer_types = {types};
                ThreadPool pool(th::pool_options(4));
                auto kern = detail::make_gguf_kernel(layer_types, shape, pool, n_rows);

                // Assemble contiguous [gate | up | down] records for each expert
                std::vector<std::vector<std::byte>> recs(experts);
                for (int e = 0; e < experts; ++e) {
                    const auto g = make_tensor_bytes(types[0], 1, inter, dim, 1000 + ci * 30 + e * 3);
                    const auto u = make_tensor_bytes(types[1], 1, inter, dim, 1001 + ci * 30 + e * 3);
                    const auto d = make_tensor_bytes(types[2], 1, dim, inter, 1002 + ci * 30 + e * 3);
                    auto& rec = recs[static_cast<std::size_t>(e)];
                    rec.insert(rec.end(), g.begin(), g.end());
                    rec.insert(rec.end(), u.begin(), u.end());
                    rec.insert(rec.end(), d.begin(), d.end());
                }

                // Resident picks in ascending and reversed order
                std::vector<ColdPick> picks_asc;
                std::vector<ColdPick> picks_rev;
                for (int r = 0; r < n_rows; ++r) {
                    const int e0 = r % experts;
                    const int e1 = (r + 2) % experts;
                    const int lo = std::min(e0, e1);
                    const int hi = std::max(e0, e1);
                    picks_asc.push_back({r, lo, 0.45F, 0, recs[static_cast<std::size_t>(lo)].data(), nullptr});
                    picks_asc.push_back({r, hi, 0.55F, 0, recs[static_cast<std::size_t>(hi)].data(), nullptr});
                    picks_rev.push_back({r, hi, 0.55F, 0, recs[static_cast<std::size_t>(hi)].data(), nullptr});
                    picks_rev.push_back({r, lo, 0.45F, 0, recs[static_cast<std::size_t>(lo)].data(), nullptr});
                }

                std::vector<float> y_asc(static_cast<std::size_t>(n_rows) * dim, 0.0F);
                std::vector<float> y_rev(static_cast<std::size_t>(n_rows) * dim, 0.0F);
                kern->start(0, x, n_rows, picks_asc, y_asc, -1, {});
                kern->wait();
                kern->start(0, x, n_rows, picks_rev, y_rev, -1, {});
                kern->wait();

                // Bit-for-bit determinism regardless of pick order
                CHECK(std::memcmp(y_asc.data(), y_rev.data(), y_asc.size() * sizeof(float)) == 0);

                // Accuracy against independent FP32 SwiGLU reference
                const auto ref = ref_moe_ffn(shape, types, x, n_rows, picks_asc);
                const bool all_f16 =
                    (types[0] == gguf::Type::F16 && types[1] == gguf::Type::F16 && types[2] == gguf::Type::F16);
                CHECK(rel_l2(y_asc, ref) <= (all_f16 ? 1e-4 : 2e-2));

                // WaveReads slot reuse: expert 2 reuses expert 0's slot buffer after expert 0 finishes
                if (ci == 3) {
                    std::vector<std::byte> shared_slot = recs[0];
                    std::atomic<bool> mark{true};
                    std::atomic<int> submit_calls{0};
                    struct WaveCtx {
                        std::vector<std::byte>* slot;
                        const std::vector<std::byte>* next_rec;
                        std::atomic<int>* calls;
                    };
                    WaveCtx wctx{&shared_slot, &recs[2], &submit_calls};
                    auto submit_fn = [](void* ctx, const WaveRead& wr) {
                        auto& c = *static_cast<WaveCtx*>(ctx);
                        std::memcpy(c.slot->data(), c.next_rec->data(), c.next_rec->size());
                        c.calls->fetch_add(1, std::memory_order_relaxed);
                        wr.mark->store(true, std::memory_order_release);
                    };

                    std::vector<ColdPick> wave_picks = picks_asc;
                    for (ColdPick& p : wave_picks) {
                        if (p.expert == 0) {
                            p.record = shared_slot.data();
                            p.landed = nullptr;
                        } else if (p.expert == 2) {
                            p.record = shared_slot.data();
                            p.landed = &mark;
                        }
                    }
                    const std::array<WaveRead, 1> wr = {{
                        {.after = 0, .expert = 2, .mark = &mark, .token = 42},
                    }};
                    WaveReads waves{.reads = wr, .submit = submit_fn, .ctx = &wctx, .downs_first = true};
                    std::vector<float> y_wave(static_cast<std::size_t>(n_rows) * dim, 0.0F);
                    kern->start(0, x, n_rows, wave_picks, y_wave, -1, waves);
                    kern->wait();

                    CHECK(submit_calls.load() == 1);
                    CHECK(std::memcmp(y_wave.data(), y_asc.data(), y_asc.size() * sizeof(float)) == 0);
                }
            }
        }
    }
}

}  // namespace
