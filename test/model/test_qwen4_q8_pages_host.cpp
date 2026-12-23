// SPDX-License-Identifier: Apache-2.0

// Host tests for Q8 code+scale page production (015-QW4-PERF/WEIGHTS/Q8-PAGES): independent raw-page decode of
// split/fused GDN, QSA, GR, Shared Expert and uneven head chunks, multi-shard inputs, fallbacks, BF16 carrier RNE,
// -128 handling and plan/digest identity.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "dense/weights.hpp"
#include "model/dense/args.hpp"
#include "model/dense/gguf_weights.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace fs = std::filesystem;
using ttiom::GgufSet;
using ttiom::dense::GgufTensorSpec;
using ttiom::dense::GgufUploadPlan;
using ttiom::dense::MatrixPlan;
using ttiom::gguf::Type;
using ttiom::models::qwen4::GgufPlanOptions;
using ttiom::models::qwen4::qwen4_drafter_plan;
using ttiom::models::qwen4::qwen4_gguf_plan;
using ttiom::models::qwen4::Qwen4Args;
using ttiom::test::GgufWriter;

fs::path temp_dir() {
    if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
        return fs::path(d);
    }
    return fs::temp_directory_path();
}

struct ScopedPath {
    fs::path path;
    ~ScopedPath() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::uint16_t rd_u16(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
           (static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1])) << 8U);
}

void wr_u16(std::byte* p, std::uint16_t v) {
    p[0] = static_cast<std::byte>(v & 0xFFU);
    p[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

// Independent binary16 RNE conversion and widening (not the OP-Q8-CODE-MATMUL helpers).
std::uint16_t half_rne(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exp = (bits >> 23U) & 0xFFU;
    const std::uint32_t frac = bits & 0x7FFFFFU;
    if (exp == 0xFFU) {
        return static_cast<std::uint16_t>(sign | ((frac == 0U) ? 0x7C00U : 0x7E00U));
    }
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (e >= -14) {
        std::uint32_t sig = (0x800000U | frac) >> 13U;
        const std::uint32_t rem = (0x800000U | frac) & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (sig & 1U) != 0U)) {
            ++sig;
        }
        int he = e;
        if (sig == 0x800U) {
            sig = 0x400U;
            ++he;
            if (he > 15) {
                return static_cast<std::uint16_t>(sign | 0x7C00U);
            }
        }
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(he + 15) << 10U) | (sig & 0x3FFU));
    }
    if (e < -25) {
        return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t sig = 0x800000U | frac;
    const int shift = -(e + 1);
    if (shift > 24) {
        return static_cast<std::uint16_t>(sign);
    }
    std::uint32_t q = sig >> shift;
    const std::uint32_t mask = (1U << shift) - 1U;
    const std::uint32_t rem = sig & mask;
    const std::uint32_t half = 1U << (shift - 1);
    if (rem > half || (rem == half && (q & 1U) != 0U)) {
        ++q;
    }
    return static_cast<std::uint16_t>(sign | q);
}

float half_to_f32(std::uint16_t bits) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000U) << 16U;
    const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 10U) & 0x1FU;
    const std::uint32_t frac = static_cast<std::uint32_t>(bits) & 0x3FFU;
    std::uint32_t out = 0;
    if (exp == 0U) {
        if (frac != 0U) {
            const int msb = 31 - std::countl_zero(frac);
            out = sign | (static_cast<std::uint32_t>(msb + 103) << 23U) | (((frac << (10 - msb)) & 0x3FFU) << 13U);
        } else {
            out = sign;
        }
    } else if (exp == 31U) {
        out = sign | (0xFFU << 23U) | (frac << 13U);
    } else {
        out = sign | ((exp + 112U) << 23U) | (frac << 13U);
    }
    return std::bit_cast<float>(out);
}

float bf16_to_f32(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U); }

std::uint16_t f32_to_bf16(float value) {
    const std::uint32_t b = std::bit_cast<std::uint32_t>(value);
    const std::uint16_t h = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16U) & 1U)) >> 16U);
    return h == 0x8000U ? std::uint16_t{0} : h;
}

int rne_int(float x) {
    if (x >= 127.0F) {
        return 127;
    }
    if (x <= -127.0F) {
        return -127;
    }
    const float f = std::floor(x);
    const float diff = x - f;
    const int fi = static_cast<int>(f);
    if (diff > 0.5F) {
        return fi + 1;
    }
    if (diff < 0.5F) {
        return fi;
    }
    return (fi % 2 == 0) ? fi : fi + 1;
}

std::vector<std::byte> make_q8_payload(std::uint32_t K, std::uint32_t N, std::uint32_t seed) {
    REQUIRE(K % 32U == 0U);
    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> out(std::size_t{N} * kt * 34U, std::byte{0});
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t b = 0; b < kt; ++b) {
            const std::size_t idx = std::size_t{n} * kt + b;
            std::byte* block = out.data() + idx * 34U;
            std::uint16_t d_bits;
            if ((idx + seed) % 131U == 7U) {
                d_bits = static_cast<std::uint16_t>(0x0001U + ((idx + seed) % 5U));
            } else {
                d_bits = static_cast<std::uint16_t>(0x3400U + ((idx * 131U + seed * 17U) % 0x500U));
            }
            wr_u16(block, d_bits);
            for (std::uint32_t i = 0; i < 32; ++i) {
                const int q = static_cast<int>((idx * 19U + i * 7U + seed * 3U) % 255U) - 127;
                block[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    return out;
}

// GGUF BF16 rows [N][K] deliberately containing RNE tie values and all-zero groups.
std::vector<std::byte> make_bf16_payload(std::uint32_t K, std::uint32_t N, std::uint32_t seed) {
    REQUIRE(K % 32U == 0U);
    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> out(std::size_t{N} * K * 2U, std::byte{0});
    const std::array<float, 12> ties{63.5F, 0.25F, -0.25F, 0.75F, -0.75F, 1.25F, -1.25F, 2.5F, -2.5F, 0.0F, 0.0F, 0.5F};
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t b = 0; b < kt; ++b) {
            const std::size_t idx = std::size_t{n} * kt + b;
            const bool zero_group = ((idx + seed) % 5U) == 2U;
            for (std::uint32_t i = 0; i < 32; ++i) {
                float v = 0.0F;
                if (!zero_group) {
                    if (i < ties.size()) {
                        v = ties[(i + idx + seed) % ties.size()];
                    } else {
                        v = static_cast<float>((static_cast<int>((idx * 13U + i * 7U + seed) % 65U) - 32)) * 0.0625F;
                    }
                    if (i == 0U) {
                        v = 63.5F;
                    }
                }
                const std::uint16_t h = f32_to_bf16(v);
                std::memcpy(out.data() + ((std::size_t{n} * K + b * 32U + i) * 2U), &h, 2U);
            }
        }
    }
    return out;
}

std::vector<std::byte> make_f32_payload(std::size_t count) {
    std::vector<std::byte> out(count * 4U);
    for (std::size_t i = 0; i < count; ++i) {
        const float v = static_cast<float>((i % 17U) + 1U) * 0.25F;
        std::memcpy(out.data() + i * 4U, &v, 4U);
    }
    return out;
}

struct FixtureTensor {
    std::string name;
    Type type = Type::BF16;
    std::vector<std::uint64_t> dims;
    std::vector<std::byte> payload;
    bool sparse = false;
};

struct FixtureOptions {
    bool fused_sources = true;
    bool shared_bf16 = false;
    bool add_nextn = false;
    std::uint32_t vd = 32;
    std::map<std::string, std::vector<std::byte>, std::less<>> overrides;
};

struct Q8Fixture {
    static constexpr std::uint32_t hidden = 256;
    static constexpr std::uint32_t hc_count = 2;
    static constexpr std::uint32_t hc_lowrank = 32;
    static constexpr std::uint32_t K_hc = hidden * hc_count;
    static constexpr std::uint32_t vocab = 560;
    static constexpr std::uint32_t experts = 4;
    static constexpr std::uint32_t moe_inter = 256;
    static constexpr std::uint32_t shared_inter = 64;
    static constexpr std::uint32_t nk = 2;
    static constexpr std::uint32_t nv = 4;
    static constexpr std::uint32_t kd = 32;
    static constexpr std::uint32_t conv_t = 4;
    static constexpr std::uint32_t nh = 2;
    static constexpr std::uint32_t nkv = 1;
    static constexpr std::uint32_t hd = 32;
    static constexpr std::uint32_t rope_r = 8;
    static constexpr std::uint32_t ix_nh = 2;
    static constexpr std::uint32_t ix_nkv = 1;
    static constexpr std::uint32_t ix_hd = 32;

    FixtureOptions opt;
    std::uint32_t k_dim = nk * kd;
    std::uint32_t v_dim = nv * opt.vd;
    std::uint32_t qkv_dim = 2U * k_dim + v_dim;
    std::vector<FixtureTensor> tensors;
    std::vector<std::size_t> layer_indices;

    explicit Q8Fixture(FixtureOptions options = {}) : opt(std::move(options)) { build(); }

    const FixtureTensor& tensor(std::string_view name) const {
        for (const FixtureTensor& t : tensors) {
            if (t.name == name) {
                return t;
            }
        }
        throw std::out_of_range("fixture: no tensor " + std::string(name));
    }

    const std::vector<std::byte>& payload(std::string_view name) const { return tensor(name).payload; }

    void add_tensor(
        std::string name,
        Type type,
        std::vector<std::uint64_t> dims,
        std::vector<std::byte> payload = {},
        bool sparse = false) {
        auto it = opt.overrides.find(name);
        if (it != opt.overrides.end()) {
            payload = it->second;
        }
        tensors.push_back(FixtureTensor{
            .name = std::move(name),
            .type = type,
            .dims = std::move(dims),
            .payload = std::move(payload),
            .sparse = sparse});
    }

    void add_dense(std::string name, std::uint32_t K, std::uint32_t N, std::uint32_t seed, bool q8) {
        if (q8) {
            add_tensor(std::move(name), Type::Q8_0, {K, N}, make_q8_payload(K, N, seed));
        } else {
            add_tensor(std::move(name), Type::BF16, {K, N}, make_bf16_payload(K, N, seed));
        }
    }

    void add_header_metadata(GgufWriter& w) const {
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.embedding_length", hidden);
        w.add_u32("qwen4exp.hyper_connection.count", hc_count);
        w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lowrank);
        w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        w.add_u32("qwen4exp.vocab_size", vocab);
        const std::uint32_t nextn = opt.add_nextn ? 1U : 0U;
        w.add_u32("qwen4exp.block_count", 2U + nextn);
        if (nextn > 0U) {
            w.add_u32("qwen4exp.nextn_predict_layers", nextn);
        }
        std::vector<bool> rec{true, false};
        std::vector<std::int32_t> comp{0, 4};
        if (nextn > 0U) {
            rec.push_back(true);
            comp.push_back(0);
        }
        w.add_array_bool("qwen4exp.attention.recurrent_layers", rec);
        w.add_u32("qwen4exp.ssm.group_count", nk);
        w.add_u32("qwen4exp.ssm.time_step_rank", nv);
        w.add_u32("qwen4exp.ssm.state_size", kd);
        w.add_u32("qwen4exp.ssm.inner_size", v_dim);
        w.add_u32("qwen4exp.ssm.conv_kernel", conv_t);
        w.add_u32("qwen4exp.attention.head_count", nh);
        w.add_u32("qwen4exp.attention.head_count_kv", nkv);
        w.add_u32("qwen4exp.attention.key_length", hd);
        w.add_f32("qwen4exp.rope.freq_base", 1e7f);
        w.add_u32("qwen4exp.rope.dimension_count", rope_r);
        w.add_u32("qwen4exp.attention.indexer.head_count", ix_nh);
        w.add_u32("qwen4exp.attention.indexer.key_length", ix_hd);
        w.add_array_i32("qwen4exp.attention.compress_ratios", comp);
        w.add_u32("qwen4exp.attention.indexer.top_k", 32);
        w.add_u32("qwen4exp.expert_count", experts);
        w.add_u32("qwen4exp.expert_used_count", 2);
        w.add_u32("qwen4exp.expert_feed_forward_length", moe_inter);
        w.add_u32("qwen4exp.expert_shared_feed_forward_length", shared_inter);
    }

    void add_tensor_to(GgufWriter& w, const FixtureTensor& t) const {
        if (t.sparse) {
            w.add_sparse_tensor(t.name, t.type, t.dims);
        } else {
            w.add_tensor(t.name, t.type, t.dims, t.payload);
        }
    }

    void write_single(const fs::path& path) const {
        GgufWriter w;
        add_header_metadata(w);
        for (const FixtureTensor& t : tensors) {
            add_tensor_to(w, t);
        }
        w.write(path);
    }

    std::vector<fs::path> write_split(const fs::path& dir, const std::string& prefix) const {
        constexpr std::uint16_t kShards = 2;
        std::vector<fs::path> paths;
        for (std::uint16_t s = 0; s < kShards; ++s) {
            paths.push_back(dir / std::format("{}-{:05d}-of-{:05d}.gguf", prefix, s + 1, kShards));
        }
        {
            GgufWriter w;
            add_header_metadata(w);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", kShards);
            w.add_i32("split.tensors.count", static_cast<std::int32_t>(tensors.size()));
            for (std::size_t i = 0; i < tensors.size(); i += 2U) {
                add_tensor_to(w, tensors[i]);
            }
            w.write(paths[0]);
        }
        {
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", kShards);
            w.add_i32("split.tensors.count", static_cast<std::int32_t>(tensors.size()));
            for (std::size_t i = 1; i < tensors.size(); i += 2U) {
                add_tensor_to(w, tensors[i]);
            }
            w.write(paths[1]);
        }
        return paths;
    }

    void write_drafter_only(const fs::path& path) const {
        GgufWriter w;
        add_header_metadata(w);
        for (const FixtureTensor& t : tensors) {
            const bool keep =
                t.name == "token_embd.weight" || t.name == "output.weight" || t.name.starts_with("blk.2.");
            if (keep) {
                add_tensor_to(w, t);
            }
        }
        w.write(path);
    }

    void build() {
        add_tensor("token_embd.weight", Type::BF16, {hidden, vocab}, {}, /*sparse=*/true);
        add_dense("output.weight", hidden, vocab, 1U, true);
        add_tensor("output_hc_norm.weight", Type::F32, {hidden, hc_count}, make_f32_payload(hidden * hc_count));
        add_dense("output_hc_down.weight", K_hc, hc_lowrank, 2U, true);
        add_dense("output_hc_up.weight", hc_lowrank, K_hc, 3U, true);

        const std::uint32_t q_rows = 2U * nh * hd;
        const std::uint32_t kv_rows = nkv * hd;
        const std::uint32_t ix_q_rows = ix_nh * ix_hd;
        const std::uint32_t ix_k_rows = ix_nkv * ix_hd;
        const std::uint32_t layers = opt.add_nextn ? 3U : 2U;
        for (std::uint32_t L = 0; L < layers; ++L) {
            layer_indices.push_back(tensors.size());
            const std::string blk = "blk." + std::to_string(L) + ".";
            add_tensor(blk + "ffn_gate_exps.weight", Type::MXFP4, {hidden, moe_inter, experts}, {}, true);
            add_tensor(blk + "ffn_up_exps.weight", Type::MXFP4, {hidden, moe_inter, experts}, {}, true);
            add_tensor(blk + "ffn_down_exps.weight", Type::MXFP4, {moe_inter, hidden, experts}, {}, true);
            for (const char* tag : {"hc_attn", "hc_ffn"}) {
                add_tensor(blk + tag + "_norm.weight", Type::F32, {K_hc}, make_f32_payload(K_hc));
                if (opt.fused_sources) {
                    add_dense(
                        blk + tag + "_down_inject.weight",
                        K_hc,
                        hc_lowrank + hc_count,
                        10U + L + (tag[3] == 'f'),
                        true);
                } else {
                    add_dense(blk + tag + "_down.weight", K_hc, hc_lowrank, 20U + L + (tag[3] == 'f'), true);
                    add_dense(blk + tag + "_inject.weight", K_hc, hc_count, 30U + L + (tag[3] == 'f'), true);
                }
                add_dense(blk + tag + "_up.weight", hc_lowrank, K_hc, 40U + L + (tag[3] == 'f'), true);
            }
            add_tensor(
                blk + "ffn_gate_inp.weight", Type::BF16, {hidden, experts}, make_bf16_payload(hidden, experts, 5U));
            add_tensor(blk + "ffn_gate_inp_shexp.weight", Type::F32, {hidden}, make_f32_payload(hidden));
            if (opt.shared_bf16) {
                add_tensor(
                    blk + "ffn_gate_shexp.weight",
                    Type::BF16,
                    {hidden, shared_inter},
                    make_bf16_payload(hidden, shared_inter, 50U + L));
                add_tensor(
                    blk + "ffn_up_shexp.weight",
                    Type::BF16,
                    {hidden, shared_inter},
                    make_bf16_payload(hidden, shared_inter, 60U + L));
                add_tensor(
                    blk + "ffn_down_shexp.weight",
                    Type::BF16,
                    {shared_inter, hidden},
                    make_bf16_payload(shared_inter, hidden, 70U + L));
            } else {
                add_dense(blk + "ffn_gate_shexp.weight", hidden, shared_inter, 50U + L, true);
                add_dense(blk + "ffn_up_shexp.weight", hidden, shared_inter, 60U + L, true);
                add_dense(blk + "ffn_down_shexp.weight", shared_inter, hidden, 70U + L, true);
            }
            if (L == 0U) {
                if (opt.fused_sources) {
                    add_dense(blk + "attn_qkv_gate.weight", hidden, qkv_dim + v_dim, 80U, true);
                } else {
                    add_dense(blk + "attn_qkv.weight", hidden, qkv_dim, 81U, true);
                    add_dense(blk + "attn_gate.weight", hidden, v_dim, 82U, true);
                }
                add_tensor(
                    blk + "ssm_conv1d.weight",
                    Type::F32,
                    {conv_t, qkv_dim},
                    make_f32_payload(std::size_t{conv_t} * qkv_dim));
                add_tensor(blk + "ssm_dt.bias", Type::F32, {nv}, make_f32_payload(nv));
                add_tensor(blk + "ssm_a", Type::F32, {nv}, make_f32_payload(nv));
                if (opt.fused_sources) {
                    add_tensor(
                        blk + "ssm_beta_alpha.weight",
                        Type::BF16,
                        {hidden, 2U * nv},
                        make_bf16_payload(hidden, 2U * nv, 83U));
                } else {
                    add_tensor(blk + "ssm_beta.weight", Type::BF16, {hidden, nv}, make_bf16_payload(hidden, nv, 84U));
                    add_tensor(blk + "ssm_alpha.weight", Type::BF16, {hidden, nv}, make_bf16_payload(hidden, nv, 85U));
                }
                add_tensor(blk + "ssm_norm.weight", Type::F32, {opt.vd}, make_f32_payload(opt.vd));
                add_dense(blk + "ssm_out.weight", v_dim, hidden, 86U, true);
            } else {
                if (opt.fused_sources) {
                    add_dense(blk + "attn_qkv.weight", hidden, q_rows + 2U * kv_rows, 90U + L, true);
                } else {
                    add_dense(blk + "attn_q.weight", hidden, q_rows, 91U + L, true);
                    add_dense(blk + "attn_k.weight", hidden, kv_rows, 92U + L, true);
                    add_dense(blk + "attn_v.weight", hidden, kv_rows, 93U + L, true);
                }
                add_dense(blk + "attn_output.weight", nh * hd, hidden, 94U + L, true);
                add_tensor(blk + "attn_q_norm.weight", Type::F32, {hd}, make_f32_payload(hd));
                add_tensor(blk + "attn_k_norm.weight", Type::F32, {hd}, make_f32_payload(hd));
                add_tensor(
                    blk + "indexer.q_proj.weight",
                    Type::BF16,
                    {hidden, ix_q_rows},
                    make_bf16_payload(hidden, ix_q_rows, 95U + L));
                add_tensor(
                    blk + "indexer.k_proj.weight",
                    Type::BF16,
                    {hidden, ix_k_rows},
                    make_bf16_payload(hidden, ix_k_rows, 96U + L));
                add_tensor(blk + "indexer.q_norm.weight", Type::F32, {ix_hd}, make_f32_payload(ix_hd));
                add_tensor(blk + "indexer.k_norm.weight", Type::F32, {ix_hd}, make_f32_payload(ix_hd));
            }
        }
        if (opt.add_nextn) {
            const std::string nextn = "blk.2.nextn.";
            add_tensor(
                nextn + "eh_proj.weight",
                Type::BF16,
                {2U * hidden, hidden},
                make_bf16_payload(2U * hidden, hidden, 101U));
            add_tensor(nextn + "enorm.weight", Type::F32, {hidden}, make_f32_payload(hidden));
            add_tensor(nextn + "hnorm.weight", Type::F32, {K_hc}, make_f32_payload(K_hc));
            add_tensor(nextn + "hc_head_norm.weight", Type::F32, {K_hc}, make_f32_payload(K_hc));
            add_tensor(
                nextn + "hc_head_down.weight",
                Type::BF16,
                {K_hc, hc_lowrank},
                make_bf16_payload(K_hc, hc_lowrank, 102U));
            add_tensor(
                nextn + "hc_head_up.weight", Type::BF16, {hc_lowrank, K_hc}, make_bf16_payload(hc_lowrank, K_hc, 103U));
        }
    }
};

const GgufTensorSpec& find_spec(const GgufUploadPlan& plan, std::string_view name) {
    for (const GgufTensorSpec& s : plan.tensors) {
        if (s.internal_name == name) {
            return s;
        }
    }
    throw std::out_of_range("missing spec: " + std::string(name));
}

struct RowSegment {
    const std::vector<std::byte>* bytes = nullptr;
    std::uint32_t row_offset = 0;
    std::uint32_t rows = 0;
};

std::vector<std::byte> expected_rows(
    std::span<const RowSegment> segments,
    std::uint32_t K,
    std::uint32_t padded_rows,
    const std::vector<std::int32_t>& map) {
    const std::size_t row_bytes = std::size_t{K / 32U} * 34U;
    std::vector<std::byte> out(std::size_t{padded_rows} * row_bytes, std::byte{0});
    std::vector<std::size_t> offsets(segments.size() + 1U, 0U);
    for (std::size_t i = 0; i < segments.size(); ++i) {
        offsets[i + 1U] = offsets[i] + segments[i].rows;
    }
    for (std::size_t n = 0; n < map.size(); ++n) {
        const std::int32_t src = map[n];
        if (src < 0) {
            continue;
        }
        const std::size_t idx = static_cast<std::size_t>(src);
        std::size_t seg = 0;
        while (seg + 1U < segments.size() && idx >= offsets[seg + 1U]) {
            ++seg;
        }
        const std::size_t local = idx - offsets[seg];
        std::memcpy(
            out.data() + n * row_bytes,
            segments[seg].bytes->data() + (std::size_t{segments[seg].row_offset} + local) * row_bytes,
            row_bytes);
    }
    return out;
}

std::vector<std::int32_t> identity_map(std::uint32_t rows, std::uint32_t padded = 0) {
    std::vector<std::int32_t> map(padded == 0U ? rows : padded, -1);
    for (std::uint32_t i = 0; i < rows; ++i) {
        map[i] = static_cast<std::int32_t>(i);
    }
    return map;
}

std::uint32_t vhead_src(std::uint32_t h, std::uint32_t nk, std::uint32_t nv) {
    const std::uint32_t r = nv / nk;
    return (h % r) * nk + (h / r);
}

std::vector<std::int32_t> vhead_map(std::uint32_t nk, std::uint32_t nv, std::uint32_t rows_per_head) {
    std::vector<std::int32_t> map(std::size_t{nv} * rows_per_head);
    for (std::uint32_t h = 0; h < nv; ++h) {
        const std::uint32_t g = vhead_src(h, nk, nv);
        for (std::uint32_t i = 0; i < rows_per_head; ++i) {
            map[std::size_t{h} * rows_per_head + i] = static_cast<std::int32_t>(g * rows_per_head + i);
        }
    }
    return map;
}

std::uint32_t rope_src(std::uint32_t head_dim, std::uint32_t r, std::uint32_t lr) {
    if (lr >= head_dim) {
        return lr;
    }
    const std::uint32_t non_rot = head_dim - r;
    if (lr < non_rot) {
        return r + lr;
    }
    const std::uint32_t k = lr - non_rot;
    const std::uint32_t i = k / 2U;
    return (k % 2U == 0U) ? i : i + (r / 2U);
}

struct DecodeDiff {
    std::size_t mismatches = 0;
    std::uint32_t n = 0;
    std::uint32_t k = 0;
    std::uint16_t got_scale = 0;
    std::uint16_t want_scale = 0;
    int got_code = 0;
    int want_code = 0;
};

std::uint64_t page_tile_index(
    std::uint32_t kt_i, std::uint32_t nt_i, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks, bool k_sharded) {
    if (k_sharded) {
        return std::uint64_t{nt_i} * kt + kt_i;
    }
    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t threshold = rem * (base + 1U);
    std::uint32_t bank = 0;
    std::uint32_t nl = 0;
    if (nt_i < threshold) {
        bank = nt_i / (base + 1U);
        nl = nt_i % (base + 1U);
    } else {
        const std::uint32_t off = nt_i - threshold;
        bank = rem + off / base;
        nl = off % base;
    }
    return std::uint64_t{nl} * banks * kt + std::uint64_t{bank} * kt + kt_i;
}

// Independent decode of packed code/scale pages against expected GGUF-row Q8_0 blocks [padded_rows][kt] (34 B each).
DecodeDiff check_decoded_pages(
    std::span<const std::byte> code,
    std::span<const std::byte> scale,
    std::uint32_t K,
    std::uint32_t chunk_cols,
    std::uint32_t banks,
    bool k_sharded,
    std::span<const std::byte> expected_blocks) {
    DecodeDiff diff;
    const std::uint32_t kt = K / 32U;
    const std::uint32_t nt = chunk_cols / 32U;
    if (chunk_cols % 32U != 0U) {
        diff.mismatches = 1;
        return diff;
    }
    const std::uint32_t padded_nt_per_bank = k_sharded ? nt : ((nt + banks - 1U) / banks);
    const std::uint32_t padded_nt = k_sharded ? nt : banks * padded_nt_per_bank;
    const std::uint64_t tiles = std::uint64_t{kt} * padded_nt;
    if (code.size() != tiles * 1088U || scale.size() != tiles * 64U ||
        expected_blocks.size() != std::size_t{chunk_cols} * kt * 34U) {
        diff.mismatches = 1;
        return diff;
    }
    std::vector<bool> valid_tile(tiles, false);
    for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < nt; ++nt_i) {
            const std::uint64_t tile_idx = page_tile_index(kt_i, nt_i, kt, nt, banks, k_sharded);
            valid_tile[tile_idx] = true;
            const std::byte* tile = code.data() + tile_idx * 1088U;
            const std::byte* strip = scale.data() + tile_idx * 64U;
            for (std::uint32_t j = 0; j < 32U; ++j) {
                const std::uint32_t n = nt_i * 32U + j;
                const std::uint16_t got_scale = rd_u16(strip + j * 2U);
                const std::byte* block = expected_blocks.data() + (std::size_t{n} * kt + kt_i) * 34U;
                const std::uint16_t want_scale = rd_u16(block);
                for (std::uint32_t i = 0; i < 32U; ++i) {
                    const std::uint32_t f = 2U * (i / 16U) + (j / 16U);
                    const std::uint32_t fr = i % 16U;
                    const std::uint32_t fc = j % 16U;
                    const std::uint8_t exp = std::to_integer<std::uint8_t>(tile[16U * f + fr]);
                    const std::uint8_t byte = std::to_integer<std::uint8_t>(tile[64U + 256U * f + 16U * fr + fc]);
                    int got_code = 0;
                    bool bad = false;
                    if (exp == 0U) {
                        bad = byte != 0U;
                    } else if (exp == 133U) {
                        got_code = byte & 0x7F;
                    } else if (exp == 134U) {
                        const int mag = byte & 0x7F;
                        if (mag > 64) {
                            bad = true;
                        }
                        got_code = mag * 2;
                    } else {
                        bad = true;
                    }
                    if ((byte & 0x80U) != 0U) {
                        got_code = -got_code;
                    }
                    const int want_code = static_cast<int>(std::bit_cast<std::int8_t>(block[2U + i]));
                    if (bad || got_scale != want_scale || got_code != want_code) {
                        if (diff.mismatches == 0U) {
                            diff.n = n;
                            diff.k = kt_i * 32U + i;
                            diff.got_scale = got_scale;
                            diff.want_scale = want_scale;
                            diff.got_code = got_code;
                            diff.want_code = want_code;
                        }
                        ++diff.mismatches;
                    }
                }
            }
        }
    }
    for (std::uint64_t t = 0; t < tiles; ++t) {
        if (valid_tile[t]) {
            continue;
        }
        for (std::size_t b = 0; b < 1088U; ++b) {
            if (code[t * 1088U + b] != std::byte{0}) {
                ++diff.mismatches;
                break;
            }
        }
        for (std::size_t b = 0; b < 64U; ++b) {
            if (scale[t * 64U + b] != std::byte{0}) {
                ++diff.mismatches;
                break;
            }
        }
    }
    return diff;
}

struct ProducedPages {
    std::vector<std::byte> code;
    std::vector<std::byte> scale;
};

ProducedPages produce_chunk(
    const GgufTensorSpec& spec, const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols) {
    REQUIRE(spec.q8.has_value());
    ProducedPages out;
    const auto err = spec.q8->produce(set, first_col, padded_cols, out.code, out.scale);
    REQUIRE_FALSE(err.has_value());
    return out;
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> spec_chunks(const GgufTensorSpec& spec) {
    const MatrixPlan& plan = spec.plan;
    if (plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown) {
        return {{0U, spec.cols}};
    }
    if (plan.layout.chunks > 1U) {
        const std::uint32_t chunk_cols = plan.layout.chunk_tiles * 32U;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> out;
        for (std::uint32_t c = 0; c < plan.layout.chunks; ++c) {
            out.emplace_back(c * chunk_cols, chunk_cols);
        }
        return out;
    }
    return {{0U, spec.cols}};
}

void check_spec_size_and_useful(const GgufTensorSpec& spec) {
    CAPTURE(spec.internal_name);
    REQUIRE(spec.q8.has_value());
    REQUIRE(spec.plan.resolved);
    CHECK(spec.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
    CHECK(spec.plan.storage == ttnn::DataType::BFLOAT8_B);
    CHECK(spec.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
    CHECK(spec.plan.useful_bytes * 8U == 9U * spec.plan.rows * spec.plan.cols);
    CHECK_FALSE(static_cast<bool>(spec.produce_pages));
    CHECK_FALSE(static_cast<bool>(spec.device_spec));
    const std::uint64_t tiles =
        spec.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown
            ? std::uint64_t{spec.plan.layout.k_tiles} * spec.plan.layout.n_tiles
            : std::uint64_t{spec.plan.layout.k_tiles} * spec.plan.layout.banks * spec.plan.layout.nt_per_bank;
    const std::uint64_t chunks =
        spec.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown ? 1U : spec.plan.layout.chunks;
    CHECK((tiles * 1088U * chunks) + (tiles * 64U * chunks) == spec.plan.padded_bytes);
}

DecodeDiff check_spec_pages_against_expected(
    const GgufTensorSpec& spec,
    const GgufSet& set,
    const std::function<std::vector<std::byte>(std::uint32_t first_col, std::uint32_t padded_cols)>& expected_chunk) {
    DecodeDiff total;
    for (const auto [first_col, padded_cols] : spec_chunks(spec)) {
        const ProducedPages pages = produce_chunk(spec, set, first_col, padded_cols);
        const std::uint32_t banks = spec.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown
                                        ? spec.plan.layout.banks
                                        : spec.plan.layout.banks;
        const bool k_sharded = spec.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown;
        const std::vector<std::byte> expected = expected_chunk(first_col, padded_cols);
        const DecodeDiff d =
            check_decoded_pages(pages.code, pages.scale, spec.plan.rows, padded_cols, banks, k_sharded, expected);
        CAPTURE(spec.internal_name);
        CAPTURE(first_col);
        CAPTURE(d.mismatches);
        CAPTURE(d.n);
        CAPTURE(d.k);
        CAPTURE(d.got_scale);
        CAPTURE(d.want_scale);
        CAPTURE(d.got_code);
        CAPTURE(d.want_code);
        CHECK(d.mismatches == 0U);
        total.mismatches += d.mismatches;
    }
    return total;
}

// ---- Independent expected-matrix builders from the fixture's GGUF row payloads. ----

std::vector<std::byte> expected_plain(
    const std::vector<std::byte>& src,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t row_offset,
    std::uint32_t first_col,
    std::uint32_t padded_cols) {
    const std::uint32_t valid = first_col < N ? std::min(N - first_col, padded_cols) : 0U;
    std::vector<RowSegment> segs{{&src, row_offset + first_col, valid}};
    return expected_rows(segs, K, padded_cols, identity_map(valid, padded_cols));
}

std::vector<std::byte> expected_rope_rows(
    const std::vector<std::byte>& src,
    std::uint32_t K,
    std::uint32_t row_offset,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t head_stride,
    std::uint32_t r) {
    const std::uint32_t rows = n_heads * head_stride;
    std::vector<std::int32_t> map(rows);
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        for (std::uint32_t lr = 0; lr < head_stride; ++lr) {
            const std::uint32_t src_row = lr < head_dim ? rope_src(head_dim, r, lr) : lr;
            map[h * head_stride + lr] = static_cast<std::int32_t>(row_offset + h * head_stride + src_row);
        }
    }
    std::vector<RowSegment> segs{{&src, 0U, static_cast<std::uint32_t>(src.size() / (std::size_t{K / 32U} * 34U))}};
    return expected_rows(segs, K, rows, map);
}

std::vector<std::byte> expected_vhead_n_rows(
    const std::vector<std::byte>& src,
    std::uint32_t K,
    std::uint32_t total_rows,
    std::uint32_t region_offset,
    std::uint32_t fixed_rows,
    std::uint32_t nk,
    std::uint32_t nv,
    std::uint32_t vd) {
    const std::uint32_t v_dim = nv * vd;
    const std::uint32_t out_rows = fixed_rows + v_dim;
    std::vector<std::int32_t> map(out_rows, -1);
    for (std::uint32_t r = 0; r < fixed_rows; ++r) {
        map[r] = static_cast<std::int32_t>(r);
    }
    const std::vector<std::int32_t> v_map = vhead_map(nk, nv, vd);
    for (std::uint32_t r = 0; r < v_dim; ++r) {
        map[fixed_rows + r] = static_cast<std::int32_t>(region_offset + fixed_rows + v_map[r]);
    }
    std::vector<RowSegment> segs{{&src, 0U, total_rows}};
    return expected_rows(segs, K, out_rows, map);
}

std::vector<std::byte> expected_gdn_out(
    const std::vector<std::byte>& src,
    std::uint32_t v_dim,
    std::uint32_t hidden,
    std::uint32_t nk,
    std::uint32_t nv,
    std::uint32_t vd) {
    const std::uint32_t kt = v_dim / 32U;
    const std::vector<std::int32_t> block_map = vhead_map(nk, nv, vd / 32U);
    const std::size_t row_bytes = std::size_t{kt} * 34U;
    std::vector<std::byte> out(std::size_t{hidden} * row_bytes, std::byte{0});
    for (std::uint32_t n = 0; n < hidden; ++n) {
        const std::byte* src_row = src.data() + (std::size_t{n} * row_bytes);
        std::byte* dst_row = out.data() + (std::size_t{n} * row_bytes);
        for (std::uint32_t b = 0; b < kt; ++b) {
            std::memcpy(dst_row + (std::size_t{b} * 34U), src_row + (std::size_t{block_map[b]} * 34U), 34U);
        }
    }
    return out;
}

std::vector<std::byte> expected_down_inject_unfused(
    const Q8Fixture& f, const std::string& prefix, std::uint32_t L, std::uint32_t S) {
    const std::uint32_t N_out = L + 32U * S;
    std::vector<RowSegment> segs;
    if (f.opt.fused_sources) {
        const auto& src = f.payload(prefix + "_down_inject.weight");
        segs.push_back({&src, 0U, L + S});
    } else {
        const auto& down = f.payload(prefix + "_down.weight");
        const auto& inject = f.payload(prefix + "_inject.weight");
        segs.push_back({&down, 0U, L});
        segs.push_back({&inject, 0U, S});
    }
    std::vector<std::int32_t> map(N_out, -1);
    for (std::uint32_t r = 0; r < L; ++r) {
        map[r] = static_cast<std::int32_t>(r);
    }
    for (std::uint32_t idx = 0; idx < S; ++idx) {
        map[L + 32U * idx] = static_cast<std::int32_t>(L + idx);
    }
    return expected_rows(segs, Q8Fixture::K_hc, N_out, map);
}

std::vector<std::byte> expected_gr_down_fused(
    const Q8Fixture& f, const std::string& prefix, std::uint32_t L, std::uint32_t S, std::uint32_t n_packed) {
    const std::uint32_t n_raw = L + S;
    std::vector<RowSegment> segs;
    if (f.opt.fused_sources) {
        const auto& src = f.payload(prefix + "_down_inject.weight");
        segs.push_back({&src, 0U, n_raw});
    } else {
        const auto& down = f.payload(prefix + "_down.weight");
        const auto& inject = f.payload(prefix + "_inject.weight");
        segs.push_back({&down, 0U, L});
        segs.push_back({&inject, 0U, S});
    }
    return expected_rows(segs, Q8Fixture::K_hc, n_packed, identity_map(n_raw, n_packed));
}

std::vector<std::byte> expected_final_down(
    const Q8Fixture& f, const std::string& src_name, std::uint32_t L, std::uint32_t n_packed) {
    const auto& src = f.payload(src_name);
    std::vector<RowSegment> segs{{&src, 0U, L}};
    return expected_rows(segs, Q8Fixture::K_hc, n_packed, identity_map(L, n_packed));
}

std::vector<std::byte> expected_bf16_carrier(
    const std::vector<std::byte>& bf16_payload, std::uint32_t K, std::uint32_t N) {
    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> out(std::size_t{N} * kt * 34U, std::byte{0});
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t b = 0; b < kt; ++b) {
            float amax = 0.0F;
            std::array<float, 32> vals{};
            for (std::uint32_t i = 0; i < 32; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, bf16_payload.data() + ((std::size_t{n} * K + b * 32U + i) * 2U), 2U);
                vals[i] = bf16_to_f32(bits);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            std::byte* block = out.data() + (std::size_t{n} * kt + b) * 34U;
            if (amax == 0.0F) {
                continue;
            }
            const float d = amax / 127.0F;
            const std::uint16_t d_bits = half_rne(d);
            wr_u16(block, d_bits);
            const float d_val = half_to_f32(d_bits);
            for (std::uint32_t i = 0; i < 32; ++i) {
                const int q = rne_int(vals[i] / d_val);
                block[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    return out;
}

void mutate_group(
    std::vector<std::byte>& payload,
    std::uint32_t K,
    std::uint32_t n_base,
    std::uint32_t k_index,
    const std::array<std::int8_t, 16>& codes) {
    const std::uint32_t kt = K / 32U;
    for (std::uint32_t fc = 0; fc < 16U; ++fc) {
        const std::uint32_t n = n_base + fc;
        std::byte* block = payload.data() + (std::size_t{n} * kt) * 34U;
        block[2U + k_index] = static_cast<std::byte>(static_cast<std::uint8_t>(codes[fc]));
    }
}

GgufPlanOptions q8_options(bool qsa_fused = false, bool lossy_shared = false) {
    GgufPlanOptions opts;
    opts.dram_banks = 8;
    opts.dram_cores = 110;
    opts.qsa_fused = qsa_fused;
    opts.q8_include_unwired_pages = true;
    opts.policy = lossy_shared ? ttiom::dense::parse_dense_policy(false, false, false, false, "shared", "")
                               : ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
    return opts;
}

void check_q8_plan_set(const GgufUploadPlan& plan, const Q8Fixture& f, const GgufSet& set, bool qsa_fused) {
    const std::uint32_t q_rows = 2U * Q8Fixture::nh * Q8Fixture::hd;
    const std::uint32_t kv_rows = Q8Fixture::nkv * Q8Fixture::hd;
    const std::set<std::string> eligible{
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.0.linear_attn.in_proj_z.weight",
        "layers.0.linear_attn.out_proj.weight",
        "layers.1.self_attn.q_proj.weight",
        "layers.1.self_attn.k_proj.weight",
        "layers.1.self_attn.v_proj.weight",
        "layers.1.self_attn.o_proj.weight",
        "layers.0.attn_hyper_connection.down_inject.weight",
        "layers.1.attn_hyper_connection.down_inject.weight",
        "layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "layers.1.mlp_hyper_connection.input_mix_weight_up.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight",
        "layers.0.mlp.shared_expert.gate_proj.weight",
        "layers.0.mlp.shared_expert.up_proj.weight",
        "layers.0.mlp.shared_expert.down_proj.weight",
        "lm_head.weight"};
    std::set<std::string> names;
    for (const GgufTensorSpec& spec : plan.tensors) {
        CHECK(names.insert(spec.internal_name).second);
    }
    for (const std::string& name : eligible) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(plan, name);
        check_spec_size_and_useful(spec);
        CHECK(spec.layer >= -1);
    }
    // Protected families stay legacy without a Q8 descriptor.
    for (const char* name :
         {"layers.0.mlp.gate.weight",
          "layers.0.attn_hyper_connection.hc_norm.weight",
          "layers.0.linear_attn.A_log",
          "layers.1.self_attn.indexer.index_qk_proj.weight"}) {
        CAPTURE(name);
        CHECK_FALSE(find_spec(plan, name).q8.has_value());
    }

    // GDN qkv/z/out: independent row/block transforms.
    {
        const std::uint32_t v_dim = f.v_dim;
        const std::uint32_t qkv_dim = f.qkv_dim;
        const std::string qkv_src = f.opt.fused_sources ? "blk.0.attn_qkv_gate.weight" : "blk.0.attn_qkv.weight";
        const std::string z_src = f.opt.fused_sources ? "blk.0.attn_qkv_gate.weight" : "blk.0.attn_gate.weight";
        const std::uint32_t qkv_rows_src = f.opt.fused_sources ? qkv_dim + v_dim : qkv_dim;
        const auto& qkv_payload = f.payload(qkv_src);
        const std::vector<std::byte> expected_qkv = expected_vhead_n_rows(
            qkv_payload, Q8Fixture::hidden, qkv_rows_src, 0U, 2U * f.k_dim, Q8Fixture::nk, Q8Fixture::nv, f.opt.vd);
        check_spec_pages_against_expected(
            find_spec(plan, "layers.0.linear_attn.in_proj_qkv.weight"),
            set,
            [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                REQUIRE(padded_cols == qkv_dim);
                return expected_qkv;
            });

        const auto& z_payload = f.payload(z_src);
        const std::uint32_t z_rows_src = f.opt.fused_sources ? qkv_dim + v_dim : v_dim;
        const std::uint32_t z_off = f.opt.fused_sources ? qkv_dim : 0U;
        std::vector<std::int32_t> z_map(v_dim);
        const std::vector<std::int32_t> v_map = vhead_map(Q8Fixture::nk, Q8Fixture::nv, f.opt.vd);
        for (std::uint32_t r = 0; r < v_dim; ++r) {
            z_map[r] = static_cast<std::int32_t>(z_off + v_map[r]);
        }
        std::vector<RowSegment> z_segs{{&z_payload, 0U, z_rows_src}};
        const std::vector<std::byte> expected_z = expected_rows(z_segs, Q8Fixture::hidden, v_dim, z_map);
        check_spec_pages_against_expected(
            find_spec(plan, "layers.0.linear_attn.in_proj_z.weight"),
            set,
            [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                REQUIRE(padded_cols == v_dim);
                return expected_z;
            });

        const std::vector<std::byte> expected_out = expected_gdn_out(
            f.payload("blk.0.ssm_out.weight"), v_dim, Q8Fixture::hidden, Q8Fixture::nk, Q8Fixture::nv, f.opt.vd);
        check_spec_pages_against_expected(
            find_spec(plan, "layers.0.linear_attn.out_proj.weight"),
            set,
            [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                REQUIRE(padded_cols == Q8Fixture::hidden);
                return expected_out;
            });
    }

    // QSA q/k/v/o (split or fused sources; fused QSA shares the same logical pages).
    {
        const std::string q_src = f.opt.fused_sources ? "blk.1.attn_qkv.weight" : "blk.1.attn_q.weight";
        const std::string k_src = f.opt.fused_sources ? "blk.1.attn_qkv.weight" : "blk.1.attn_k.weight";
        const std::string v_src = f.opt.fused_sources ? "blk.1.attn_qkv.weight" : "blk.1.attn_v.weight";
        const std::uint32_t k_off = f.opt.fused_sources ? q_rows : 0U;
        const std::uint32_t v_off = f.opt.fused_sources ? q_rows + kv_rows : 0U;
        const auto& q_payload = f.payload(q_src);
        const auto& k_payload = f.payload(k_src);
        const auto& v_payload = f.payload(v_src);
        const std::vector<std::byte> expected_q = expected_rope_rows(
            q_payload, Q8Fixture::hidden, 0U, Q8Fixture::nh, Q8Fixture::hd, 2U * Q8Fixture::hd, Q8Fixture::rope_r);
        const std::vector<std::byte> expected_k = expected_rope_rows(
            k_payload, Q8Fixture::hidden, k_off, Q8Fixture::nkv, Q8Fixture::hd, Q8Fixture::hd, Q8Fixture::rope_r);
        const std::vector<std::byte> expected_v =
            expected_plain(v_payload, Q8Fixture::hidden, kv_rows, v_off, 0U, kv_rows);
        const std::vector<std::byte> expected_o = expected_plain(
            f.payload("blk.1.attn_output.weight"),
            Q8Fixture::nh * Q8Fixture::hd,
            Q8Fixture::hidden,
            0U,
            0U,
            Q8Fixture::hidden);
        for (const auto& [name, expected, rows_n] :
             {std::tuple{"layers.1.self_attn.q_proj.weight", expected_q, q_rows},
              std::tuple{"layers.1.self_attn.k_proj.weight", expected_k, kv_rows},
              std::tuple{"layers.1.self_attn.v_proj.weight", expected_v, kv_rows},
              std::tuple{"layers.1.self_attn.o_proj.weight", expected_o, Q8Fixture::hidden}}) {
            CAPTURE(name);
            (void)qsa_fused;
            check_spec_pages_against_expected(
                find_spec(plan, name),
                set,
                [&, expected = expected, rows_n = rows_n](std::uint32_t first_col, std::uint32_t padded_cols) {
                    REQUIRE(first_col == 0U);
                    REQUIRE(padded_cols == rows_n);
                    return expected;
                });
        }
    }

    // GR down/inject, up, final down (fused or unfused layouts).
    {
        const std::uint32_t L = Q8Fixture::hc_lowrank;
        const std::uint32_t S = Q8Fixture::hc_count;
        const std::array down_names{
            std::pair{"layers.0.attn_hyper_connection.down_inject.weight", "blk.0.hc_attn"},
            std::pair{"layers.1.attn_hyper_connection.down_inject.weight", "blk.1.hc_attn"},
            std::pair{"layers.0.mlp_hyper_connection.down_inject.weight", "blk.0.hc_ffn"},
            std::pair{"layers.1.mlp_hyper_connection.down_inject.weight", "blk.1.hc_ffn"}};
        for (const auto& [name, prefix] : down_names) {
            CAPTURE(name);
            const GgufTensorSpec& spec = find_spec(plan, name);
            if (spec.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown) {
                const std::vector<std::byte> expected =
                    expected_gr_down_fused(f, prefix, L, S, spec.plan.layout.padded_cols);
                check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                    REQUIRE(first_col == 0U);
                    REQUIRE(padded_cols == spec.plan.layout.padded_cols);
                    return expected;
                });
            } else {
                const std::vector<std::byte> expected = expected_down_inject_unfused(f, prefix, L, S);
                check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                    REQUIRE(first_col == 0U);
                    REQUIRE(padded_cols == L + 32U * S);
                    return expected;
                });
            }
        }
        {
            const GgufTensorSpec& spec = find_spec(plan, "hyper_connection_mixer.input_mix_weight_down.weight");
            const bool fused_down = spec.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown;
            const std::vector<std::byte> expected =
                fused_down
                    ? expected_final_down(f, "output_hc_down.weight", L, spec.plan.layout.padded_cols)
                    : expected_plain(
                          f.payload("output_hc_down.weight"), spec.plan.rows, spec.plan.cols, 0U, 0U, spec.plan.cols);
            check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                return expected;
            });
        }
        const std::array up_names{
            std::pair{"layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "blk.0.hc_ffn_up.weight"},
            std::pair{"layers.1.mlp_hyper_connection.input_mix_weight_up.weight", "blk.1.hc_ffn_up.weight"},
            std::pair{"hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight"}};
        for (const auto& [name, src] : up_names) {
            CAPTURE(name);
            const GgufTensorSpec& spec = find_spec(plan, name);
            const std::vector<std::byte> expected =
                expected_plain(f.payload(src), spec.plan.rows, spec.plan.cols, 0U, 0U, spec.plan.cols);
            check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                return expected;
            });
        }
    }

    // Shared Expert (raw Q8_0 path; BF16 carrier is covered by its own test case).
    if (!f.opt.shared_bf16) {
        for (const auto& [name, src] :
             {std::pair{"layers.0.mlp.shared_expert.gate_proj.weight", std::string("blk.0.ffn_gate_shexp.weight")},
              std::pair{"layers.0.mlp.shared_expert.up_proj.weight", std::string("blk.0.ffn_up_shexp.weight")},
              std::pair{"layers.0.mlp.shared_expert.down_proj.weight", std::string("blk.0.ffn_down_shexp.weight")}}) {
            CAPTURE(name);
            const GgufTensorSpec& spec = find_spec(plan, name);
            const std::vector<std::byte> expected =
                expected_plain(f.payload(src), spec.plan.rows, spec.plan.cols, 0U, 0U, spec.plan.cols);
            check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                return expected;
            });
        }
    }

    // Head chunks: uneven tail across chunks and zero padding of empty chunks.
    {
        const GgufTensorSpec& spec = find_spec(plan, "lm_head.weight");
        const auto& src = f.payload("output.weight");
        check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
            const std::uint32_t valid =
                first_col < Q8Fixture::vocab ? std::min(Q8Fixture::vocab - first_col, padded_cols) : 0U;
            std::vector<RowSegment> segs{{&src, first_col, valid}};
            return expected_rows(segs, Q8Fixture::hidden, padded_cols, identity_map(valid, padded_cols));
        });
        CHECK(spec.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(spec.plan.layout.chunks == 7U);
        CHECK(spec.plan.layout.padded_cols == 7U * 8U * 2U * 32U);
    }
}

}  // namespace

TEST_CASE("qwen4_gguf_plan Q8 pages: split/fused GDN, QSA, GR, Shared and uneven head chunks decode independently") {
    for (const bool fused_sources : {true, false}) {
        FixtureOptions fopt;
        fopt.fused_sources = fused_sources;
        const Q8Fixture fixture(fopt);
        const ScopedPath file{temp_dir() / std::format("test_qwen4_q8_pages_single_{}.gguf", fused_sources)};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        for (const bool gr_fused : {false, true}) {
            for (const bool qsa_fused : {false, true}) {
                CAPTURE(fused_sources);
                CAPTURE(gr_fused);
                CAPTURE(qsa_fused);
                GgufPlanOptions opts = q8_options(qsa_fused, false);
                opts.gr_fused = gr_fused;
                const GgufUploadPlan plan = qwen4_gguf_plan(set, args, false, opts);
                check_q8_plan_set(plan, fixture, set, qsa_fused);
            }
        }
    }
}

TEST_CASE("qwen4_gguf_plan Q8 pages: multi-shard input produces identical pages and default plan stays legacy") {
    const Q8Fixture fixture;
    const ScopedPath dir{temp_dir() / "test_qwen4_q8_pages_split"};
    fs::create_directories(dir.path);
    const fs::path single = temp_dir() / "test_qwen4_q8_pages_split_single.gguf";
    fixture.write_single(single);
    const std::vector<fs::path> shards = fixture.write_split(dir.path, "q8pages");
    const GgufSet single_set(single);
    const GgufSet split_set(shards[0]);
    CHECK(split_set.shard_count() == 2U);
    const Qwen4Args args = Qwen4Args::from_gguf(single_set);
    const GgufPlanOptions opts = q8_options(false, false);
    const GgufUploadPlan single_plan = qwen4_gguf_plan(single_set, args, false, opts);
    const GgufUploadPlan split_plan = qwen4_gguf_plan(split_set, args, false, opts);
    REQUIRE(single_plan.tensors.size() == split_plan.tensors.size());
    for (std::size_t i = 0; i < single_plan.tensors.size(); ++i) {
        CAPTURE(single_plan.tensors[i].internal_name);
        const GgufTensorSpec& a = single_plan.tensors[i];
        const GgufTensorSpec& b = split_plan.tensors[i];
        REQUIRE(a.internal_name == b.internal_name);
        REQUIRE(a.q8.has_value() == b.q8.has_value());
        if (!a.q8.has_value()) {
            continue;
        }
        for (const auto [first_col, padded_cols] : spec_chunks(a)) {
            const ProducedPages pa = produce_chunk(a, single_set, first_col, padded_cols);
            const ProducedPages pb = produce_chunk(b, split_set, first_col, padded_cols);
            CHECK(pa.code == pb.code);
            CHECK(pa.scale == pb.scale);
        }
    }

    // Default policy keeps today's plans: no Q8 descriptor, legacy logical/layout and an unchanged digest path.
    const GgufUploadPlan default_plan = qwen4_gguf_plan(single_set, args, false, GgufPlanOptions{});
    for (const GgufTensorSpec& spec : default_plan.tensors) {
        CAPTURE(spec.internal_name);
        CHECK_FALSE(spec.q8.has_value());
        CHECK(spec.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
        CHECK(spec.plan.fallback_reason.empty());
    }
    std::vector<MatrixPlan> q8_matrix_plans;
    std::vector<MatrixPlan> default_matrix_plans;
    for (const GgufTensorSpec& s : single_plan.tensors) {
        q8_matrix_plans.push_back(s.plan);
    }
    for (const GgufTensorSpec& s : default_plan.tensors) {
        default_matrix_plans.push_back(s.plan);
    }
    CHECK(ttiom::dense::dense_plan_digest(q8_matrix_plans) != ttiom::dense::dense_plan_digest(default_matrix_plans));
    std::error_code ec;
    fs::remove(single, ec);
}

TEST_CASE("qwen4_gguf_plan Q8 pages: BF16 Shared Expert carrier matches an independent RNE oracle") {
    FixtureOptions fopt;
    fopt.shared_bf16 = true;
    const Q8Fixture fixture(fopt);
    const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_bf16_carrier.gguf"};
    fixture.write_single(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);
    const GgufPlanOptions opts = q8_options(false, /*lossy_shared=*/true);
    const GgufUploadPlan plan = qwen4_gguf_plan(set, args, false, opts);

    std::uint32_t q8_count = 0;
    for (const GgufTensorSpec& spec : plan.tensors) {
        CAPTURE(spec.internal_name);
        if (spec.plan.logical == ttiom::dense::LogicalFormat::Q8Code) {
            ++q8_count;
            CHECK(spec.internal_name.find("shared_expert") != std::string::npos);
            check_spec_size_and_useful(spec);
            const std::string layer = spec.internal_name.starts_with("layers.1.") ? "blk.1." : "blk.0.";
            const std::string blk =
                layer + (spec.internal_name.find("gate_proj") != std::string::npos
                             ? "ffn_gate_shexp.weight"
                             : (spec.internal_name.find("up_proj") != std::string::npos ? "ffn_up_shexp.weight"
                                                                                        : "ffn_down_shexp.weight"));
            const std::vector<std::byte> expected =
                expected_bf16_carrier(fixture.payload(blk), spec.plan.rows, spec.plan.cols);
            // Tie values from make_bf16_payload: 0.25/d=0.5 -> RNE 0 and 0.75/d=1.5 -> RNE 2.
            CHECK(static_cast<int>(std::bit_cast<std::int8_t>(expected[2U])) == 127);
            check_spec_pages_against_expected(spec, set, [&](std::uint32_t first_col, std::uint32_t padded_cols) {
                REQUIRE(first_col == 0U);
                REQUIRE(padded_cols == spec.plan.cols);
                return expected;
            });
        } else {
            CHECK_FALSE(spec.q8.has_value());
        }
    }
    CHECK(q8_count == 6U);  // 3 Shared Expert projections in each of 2 layers
}

TEST_CASE("qwen4_gguf_plan Q8 pages: -128 fallback, all-even -128, split scale groups and digest identity") {
    // Aligned fixture: all-even -128 group is representable and round-trips; -128 with an odd neighbour rejects.
    FixtureOptions aligned;
    Q8Fixture base(aligned);
    std::array<std::int8_t, 16> all_even{-128, 2, -2, 0, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12, 14, -14};
    std::array<std::int8_t, 16> odd_group = all_even;
    odd_group[1] = 1;
    {
        FixtureOptions fopt;
        fopt.overrides["blk.0.ffn_gate_shexp.weight"] = base.payload("blk.0.ffn_gate_shexp.weight");
        mutate_group(fopt.overrides["blk.0.ffn_gate_shexp.weight"], Q8Fixture::hidden, 0U, 0U, all_even);
        const Q8Fixture fixture(fopt);
        const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_min_even.gguf"};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        const GgufPlanOptions opts = q8_options(false, false);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, opts);
        const GgufTensorSpec& spec = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        REQUIRE(spec.q8.has_value());
        const ProducedPages pages = produce_chunk(spec, set, 0U, spec.cols);
        const std::vector<std::byte> expected = expected_plain(
            fixture.payload("blk.0.ffn_gate_shexp.weight"), Q8Fixture::hidden, spec.cols, 0U, 0U, spec.cols);
        const DecodeDiff diff =
            check_decoded_pages(pages.code, pages.scale, Q8Fixture::hidden, spec.cols, 8U, false, expected);
        CAPTURE(diff.mismatches);
        CAPTURE(diff.n);
        CAPTURE(diff.k);
        CAPTURE(diff.got_code);
        CAPTURE(diff.want_code);
        CHECK(diff.mismatches == 0U);
    }
    {
        FixtureOptions fopt;
        fopt.overrides["blk.0.ffn_gate_shexp.weight"] = base.payload("blk.0.ffn_gate_shexp.weight");
        mutate_group(fopt.overrides["blk.0.ffn_gate_shexp.weight"], Q8Fixture::hidden, 0U, 0U, odd_group);
        const Q8Fixture fixture(fopt);
        const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_min_odd.gguf"};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        const GgufPlanOptions opts = q8_options(false, false);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, opts);
        const GgufTensorSpec& spec = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        REQUIRE(spec.q8.has_value());
        std::vector<std::byte> code;
        std::vector<std::byte> scale;
        const auto err = spec.q8->produce(set, 0U, spec.cols, code, scale);
        REQUIRE(err.has_value());
        CHECK(*err == ttiom::ops::Q8CodeError::NonRepresentableGroup);
        REQUIRE(spec.q8->fallback_plan.resolved);
        CHECK(spec.q8->fallback_plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(spec.q8->fallback_plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(spec.q8->fallback_dtype == ttnn::DataType::BFLOAT16);
        CHECK(spec.q8->fallback_reason_prefix == "qwen4.dense_q8_codes");
        ttiom::dense::validate_matrix_plan(spec.q8->fallback_plan);
        std::vector<MatrixPlan> plan_copy;
        for (const GgufTensorSpec& s : plan.tensors) {
            plan_copy.push_back(s.plan);
        }
        std::vector<MatrixPlan> per_spec_q8{spec.plan};
        std::vector<MatrixPlan> per_spec_fb{spec.q8->fallback_plan};
        CHECK(ttiom::dense::dense_plan_digest(per_spec_q8) != ttiom::dense::dense_plan_digest(per_spec_fb));
        (void)plan_copy;
    }

    // Unaligned vd=16: GDN out falls back with split scale groups and a changed digest.
    {
        FixtureOptions fopt;
        fopt.vd = 16;
        const Q8Fixture fixture(fopt);
        const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_vd16.gguf"};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        const GgufPlanOptions opts = q8_options(false, false);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, opts);
        const GgufTensorSpec& out_spec = find_spec(plan, "layers.0.linear_attn.out_proj.weight");
        CHECK_FALSE(out_spec.q8.has_value());
        CHECK(out_spec.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(out_spec.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(out_spec.plan.fallback_reason.find("split scale groups") != std::string::npos);
        // qkv/z stay representable with vd=16 (N-axis permutations only).
        CHECK(
            find_spec(plan, "layers.0.linear_attn.in_proj_qkv.weight").plan.logical ==
            ttiom::dense::LogicalFormat::Q8Code);
        CHECK(
            find_spec(plan, "layers.0.linear_attn.in_proj_z.weight").plan.logical ==
            ttiom::dense::LogicalFormat::Q8Code);
        std::vector<MatrixPlan> with_fallback;
        for (const GgufTensorSpec& s : plan.tensors) {
            with_fallback.push_back(s.plan);
        }
        const Q8Fixture aligned_fixture;
        const ScopedPath aligned_file{temp_dir() / "test_qwen4_q8_pages_vd32_compare.gguf"};
        aligned_fixture.write_single(aligned_file.path);
        const GgufSet aligned_set(aligned_file.path);
        const GgufUploadPlan aligned_plan =
            qwen4_gguf_plan(aligned_set, Qwen4Args::from_gguf(aligned_set), false, q8_options(false, false));
        std::vector<MatrixPlan> aligned_plans;
        for (const GgufTensorSpec& s : aligned_plan.tensors) {
            aligned_plans.push_back(s.plan);
        }
        CHECK(ttiom::dense::dense_plan_digest(with_fallback) != ttiom::dense::dense_plan_digest(aligned_plans));
    }
}

TEST_CASE("qwen4_gguf_plan Q8 pages: non-HiFi4 gr_hc fidelity falls back and mtp.* tops stay legacy") {
    FixtureOptions fopt;
    fopt.add_nextn = true;
    const Q8Fixture fixture(fopt);
    const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_hifi2_hc.gguf"};
    fixture.write_single(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);
    GgufPlanOptions opts = q8_options(false, false);
    opts.precision = ttiom::models::qwen4::Precision{false, true, true, true};
    const GgufUploadPlan plan = qwen4_gguf_plan(set, args, false, opts);
    // A gr_hc stage fidelity of HiFi2 (qwen4.fp32 without hc) keeps the legacy plan and records the Q8 fallback.
    for (const char* name :
         {"layers.0.attn_hyper_connection.down_inject.weight",
          "layers.0.mlp_hyper_connection.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(plan, name);
        CHECK_FALSE(spec.q8.has_value());
        CHECK(spec.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(spec.plan.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(spec.plan.fallback_reason.find("qwen4.dense_q8_codes: fidelity hifi2 is not hifi4") != std::string::npos);
    }
    // Other eligible families keep HiFi4 and their Q8 plan; raw Q8_0 Shared Expert is eligible.
    CHECK(find_spec(plan, "layers.0.linear_attn.in_proj_z.weight").plan.logical == ttiom::dense::LogicalFormat::Q8Code);
    CHECK(find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight").q8.has_value());
    CHECK(find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan.fallback_reason.empty());

    // The Drafter's mtp.* tops keep legacy family/fidelity/plan identity, matching the default policy's digest.
    const GgufUploadPlan drafter = qwen4_drafter_plan(set, args, 2, opts);
    GgufPlanOptions legacy_opts = opts;
    legacy_opts.policy = ttiom::dense::DensePolicy{};
    const GgufUploadPlan drafter_legacy = qwen4_drafter_plan(set, args, 2, legacy_opts);
    for (const char* name :
         {"mtp.hyper_connection_mixer.input_mix_weight_down.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(drafter, name);
        const GgufTensorSpec& legacy = find_spec(drafter_legacy, name);
        CHECK(spec.plan.family == "gr_hc");
        CHECK(spec.plan.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK_FALSE(spec.q8.has_value());
        const std::array a{spec.plan}, b{legacy.plan};
        CHECK(ttiom::dense::dense_plan_digest(a) == ttiom::dense::dense_plan_digest(b));
    }
    CHECK(find_spec(drafter, "mtp.fc_embedding.weight").plan.family == "mtp");
}

TEST_CASE("qwen4_gguf_plan Q8 pages: scale chunk mutations are caught by the independent decoder") {
    const Q8Fixture fixture;
    const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_mutations.gguf"};
    fixture.write_single(file.path);
    const GgufSet set(file.path);
    const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, q8_options(false, false));
    const GgufTensorSpec& head = find_spec(plan, "lm_head.weight");
    const auto chunks = spec_chunks(head);
    REQUIRE(chunks.size() == 7U);
    const ProducedPages c0 = produce_chunk(head, set, chunks[0].first, chunks[0].second);
    const ProducedPages c1 = produce_chunk(head, set, chunks[1].first, chunks[1].second);
    const auto& src = fixture.payload("output.weight");
    auto expected_chunk = [&](std::uint32_t first_col, std::uint32_t padded_cols) {
        const std::uint32_t valid =
            first_col < Q8Fixture::vocab ? std::min(Q8Fixture::vocab - first_col, padded_cols) : 0U;
        std::vector<RowSegment> segs{{&src, first_col, valid}};
        return expected_rows(segs, Q8Fixture::hidden, padded_cols, identity_map(valid, padded_cols));
    };
    const std::vector<std::byte> exp0 = expected_chunk(chunks[0].first, chunks[0].second);
    const std::vector<std::byte> exp1 = expected_chunk(chunks[1].first, chunks[1].second);
    CHECK(
        check_decoded_pages(c0.code, c0.scale, Q8Fixture::hidden, chunks[0].second, 8U, false, exp0).mismatches == 0U);
    CHECK(
        check_decoded_pages(c1.code, c1.scale, Q8Fixture::hidden, chunks[1].second, 8U, false, exp1).mismatches == 0U);

    // Reordered scale chunks (chunk 1's scales against chunk 0's codes).
    CHECK(
        check_decoded_pages(c0.code, c1.scale, Q8Fixture::hidden, chunks[0].second, 8U, false, exp0).mismatches != 0U);
    // Dropped scale strip (zero first tile's 64-byte strip).
    std::vector<std::byte> dropped_scale = c0.scale;
    std::fill_n(dropped_scale.begin(), 64U, std::byte{0});
    CHECK(
        check_decoded_pages(c0.code, dropped_scale, Q8Fixture::hidden, chunks[0].second, 8U, false, exp0).mismatches !=
        0U);
    // Malformed/truncated scale payload.
    std::vector<std::byte> truncated_scale(c0.scale.begin(), c0.scale.begin() + 64);
    CHECK(
        check_decoded_pages(c0.code, truncated_scale, Q8Fixture::hidden, chunks[0].second, 8U, false, exp0)
            .mismatches != 0U);
}

TEST_CASE("qwen4_drafter_plan Q8 pages: supported Drafter tensors and a separate MTP source") {
    FixtureOptions fopt;
    fopt.add_nextn = true;
    const Q8Fixture fixture(fopt);
    const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_drafter_full.gguf"};
    fixture.write_single(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);
    const GgufPlanOptions opts = q8_options(false, false);
    const GgufUploadPlan drafter = qwen4_drafter_plan(set, args, 2, opts);
    for (const char* name :
         {"layers.2.self_attn.q_proj.weight",
          "layers.2.self_attn.k_proj.weight",
          "layers.2.self_attn.v_proj.weight",
          "layers.2.self_attn.o_proj.weight",
          "layers.2.mlp.shared_expert.gate_proj.weight",
          "layers.2.mlp.shared_expert.up_proj.weight",
          "layers.2.mlp.shared_expert.down_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(drafter, name);
        check_spec_size_and_useful(spec);
        CHECK(spec.plan.role == ttiom::dense::MatrixRole::Drafter);
    }
    for (const char* name :
         {"mtp.fc_embedding.weight",
          "mtp.fc_hidden.weight",
          "mtp.pre_fc_norm_embedding.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(drafter, name);
        CHECK_FALSE(spec.q8.has_value());
        CHECK(spec.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
    }

    // Separate MTP-only GGUF source: same Q8 pages as the full model's Drafter layer.
    const ScopedPath mtp_file{temp_dir() / "test_qwen4_q8_pages_drafter_mtp.gguf"};
    fixture.write_drafter_only(mtp_file.path);
    const GgufSet mtp(mtp_file.path, GgufSet::Contents::drafter);
    const GgufUploadPlan from_mtp = qwen4_drafter_plan(mtp, args, 2, opts);
    for (const char* name :
         {"layers.2.self_attn.q_proj.weight",
          "layers.2.self_attn.k_proj.weight",
          "layers.2.self_attn.v_proj.weight",
          "layers.2.mlp.shared_expert.gate_proj.weight",
          "layers.2.mlp.shared_expert.up_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& a = find_spec(drafter, name);
        const GgufTensorSpec& b = find_spec(from_mtp, name);
        REQUIRE(a.q8.has_value());
        REQUIRE(b.q8.has_value());
        const auto chunks = spec_chunks(a);
        REQUIRE(chunks.size() == 1U);
        const ProducedPages pa = produce_chunk(a, set, chunks[0].first, chunks[0].second);
        const ProducedPages pb = produce_chunk(b, mtp, chunks[0].first, chunks[0].second);
        CHECK(pa.code == pb.code);
        CHECK(pa.scale == pb.scale);
    }
}

TEST_CASE("qwen4_gguf_plan Q8 pages: mixed sources, head shortlist precedence and BF16 carrier rejection fall back") {
    // Mixed GR down/inject sources (Q8_0 down + BF16 inject) keep the legacy plan with a mixed-source reason.
    {
        FixtureOptions fopt;
        fopt.fused_sources = false;
        Q8Fixture fixture(fopt);
        for (FixtureTensor& t : fixture.tensors) {
            if (t.name == "blk.0.hc_attn_inject.weight") {
                t.type = Type::BF16;
                t.payload = make_bf16_payload(Q8Fixture::K_hc, Q8Fixture::hc_count, 123U);
            }
        }
        const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_mixed.gguf"};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, q8_options(false, false));
        const GgufTensorSpec& spec = find_spec(plan, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK_FALSE(spec.q8.has_value());
        CHECK(spec.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(spec.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(spec.plan.fallback_reason.find("mixed source types (Q8_0,BF16)") != std::string::npos);
        // The other Q8_0-only matrices still resolve Q8.
        CHECK(
            find_spec(plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight").plan.logical ==
            ttiom::dense::LogicalFormat::Q8Code);
    }

    // Non-BF16 head shortlist storage takes precedence over Q8 and records a Q8 fallback reason.
    {
        const Q8Fixture fixture;
        const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_head_shortlist.gguf"};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        GgufPlanOptions opts = q8_options(false, false);
        opts.head_dtype = ttnn::DataType::BFLOAT8_B;
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, opts);
        const GgufTensorSpec& head = find_spec(plan, "lm_head.weight");
        CHECK_FALSE(head.q8.has_value());
        CHECK(head.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(head.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(head.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            head.plan.fallback_reason.find("qwen4.dense_q8_codes: head shortlist dtype takes precedence") !=
            std::string::npos);
    }

    // BF16 Shared Expert carrier non-finite input rejects Q8 and stores the legacy fallback plan.
    {
        FixtureOptions fopt;
        fopt.shared_bf16 = true;
        Q8Fixture fixture(fopt);
        for (FixtureTensor& t : fixture.tensors) {
            if (t.name == "blk.0.ffn_gate_shexp.weight") {
                const std::uint16_t nan_bits = 0x7FC0U;
                std::memcpy(t.payload.data(), &nan_bits, 2U);
            }
        }
        const ScopedPath file{temp_dir() / "test_qwen4_q8_pages_bf16_nan.gguf"};
        fixture.write_single(file.path);
        const GgufSet set(file.path);
        const GgufUploadPlan plan =
            qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, q8_options(false, /*lossy_shared=*/true));
        const GgufTensorSpec& spec = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        REQUIRE(spec.q8.has_value());
        std::vector<std::byte> code;
        std::vector<std::byte> scale;
        const auto err = spec.q8->produce(set, 0U, spec.cols, code, scale);
        REQUIRE(err.has_value());
        CHECK(*err == ttiom::ops::Q8CodeError::NonFinite);
        CHECK(spec.q8->fallback_reason_prefix == "qwen4.dense_lossy");
        CHECK(spec.q8->fallback_plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(spec.q8->fallback_plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        std::vector<MatrixPlan> q8_plans{spec.plan};
        std::vector<MatrixPlan> fb_plans{spec.q8->fallback_plan};
        CHECK(ttiom::dense::dense_plan_digest(q8_plans) != ttiom::dense::dense_plan_digest(fb_plans));
    }
}

TEST_CASE("qwen4_gguf_plan Q8 consumer selector: default wires all 10 eligible families and keeps protected legacy") {
    const Q8Fixture fixture;
    const ScopedPath file{temp_dir() / "test_qwen4_q8_consumer_selector.gguf"};
    fixture.write_single(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    GgufPlanOptions opts;
    opts.dram_banks = 8;
    opts.dram_cores = 110;
    opts.policy = ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
    const GgufUploadPlan plan = qwen4_gguf_plan(set, args, false, opts);

    const std::set<std::string> wired{
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.0.linear_attn.in_proj_z.weight",
        "layers.0.linear_attn.out_proj.weight",
        "lm_head.weight",
        "layers.1.self_attn.q_proj.weight",
        "layers.1.self_attn.k_proj.weight",
        "layers.1.self_attn.v_proj.weight",
        "layers.1.self_attn.o_proj.weight",
        "layers.0.attn_hyper_connection.down_inject.weight",
        "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "layers.0.mlp_hyper_connection.down_inject.weight",
        "layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "layers.1.attn_hyper_connection.down_inject.weight",
        "layers.1.attn_hyper_connection.input_mix_weight_up.weight",
        "layers.1.mlp_hyper_connection.down_inject.weight",
        "layers.1.mlp_hyper_connection.input_mix_weight_up.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight",
        "layers.0.mlp.shared_expert.gate_proj.weight",
        "layers.0.mlp.shared_expert.up_proj.weight",
        "layers.0.mlp.shared_expert.down_proj.weight",
        "layers.1.mlp.shared_expert.gate_proj.weight",
        "layers.1.mlp.shared_expert.up_proj.weight",
        "layers.1.mlp.shared_expert.down_proj.weight"};

    for (const GgufTensorSpec& spec : plan.tensors) {
        CAPTURE(spec.internal_name);
        if (wired.contains(spec.internal_name)) {
            CHECK(spec.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
            CHECK(spec.q8.has_value());
            CHECK(spec.plan.fallback_reason.empty());
        } else {
            CHECK(spec.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
            CHECK_FALSE(spec.q8.has_value());
            CHECK(spec.plan.fallback_reason.find("qwen4.dense_q8_codes") == std::string::npos);
        }
    }

    // GDN a/b stay untouched BF16 with no Q8 fallback reason.
    for (const std::string_view ab :
         {"layers.0.linear_attn.in_proj_a.weight", "layers.0.linear_attn.in_proj_b.weight"}) {
        const GgufTensorSpec& spec = find_spec(plan, ab);
        CHECK(spec.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(spec.plan.fallback_reason.empty());
    }

    // Turning dense_q8_codes off keeps every wired matrix legacy BF16.
    GgufPlanOptions off_opts = opts;
    off_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, false, "", "");
    const GgufUploadPlan off_plan = qwen4_gguf_plan(set, args, false, off_opts);
    for (const std::string& name : wired) {
        const GgufTensorSpec& spec = find_spec(off_plan, name);
        CHECK(spec.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK_FALSE(spec.q8.has_value());
    }
}
