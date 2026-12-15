// SPDX-License-Identifier: Apache-2.0

// Host unit tests for Qwen4 GGUF dense weight mapping and on-the-fly transforms (src/model/dense/gguf_weights.*).

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "dense/tilize.hpp"
#include "model/dense/args.hpp"
#include "model/dense/gguf_weights.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace fs = std::filesystem;
using ttiom::GgufSet;
using ttiom::dense::GgufTensorSpec;
using ttiom::dense::GgufUploadPlan;
using ttiom::gguf::Type;
using ttiom::models::qwen4::qwen4_gguf_plan;
using ttiom::models::qwen4::Qwen4Args;
using ttiom::test::GgufWriter;

fs::path temp_dir() {
    if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
        return fs::path(d);
    }
    return fs::temp_directory_path();
}

struct ScopedFile {
    fs::path path;
    ~ScopedFile() { fs::remove(path); }
};

std::uint16_t f32_to_bf16(float v) {
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t h = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
    return h == 0x8000U ? std::uint16_t{0} : h;
}

std::uint16_t f32_to_f16(float v) {
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t sign = static_cast<std::uint16_t>((b >> 16) & 0x8000U);
    const int exp = static_cast<int>((b >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = (b >> 13) & 0x3FFU;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

std::vector<std::byte> pack_bf16(const std::vector<float>& vals) {
    std::vector<std::byte> out(vals.size() * 2U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint16_t h = f32_to_bf16(vals[i]);
        std::memcpy(out.data() + (i * 2U), &h, 2U);
    }
    return out;
}

std::vector<std::byte> pack_f32(const std::vector<float>& vals) {
    std::vector<std::byte> out(vals.size() * 4U);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<std::byte> pack_f16(const std::vector<float>& vals) {
    std::vector<std::byte> out(vals.size() * 2U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint16_t h = f32_to_f16(vals[i]);
        std::memcpy(out.data() + (i * 2U), &h, 2U);
    }
    return out;
}

std::vector<std::byte> make_quant_payload(Type type, std::uint32_t rows, std::uint32_t cols) {
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t row_bytes = (cols / tr.block_elems) * tr.block_bytes;
    std::vector<std::byte> buf(std::size_t{rows} * row_bytes, std::byte{0});
    if (type == Type::MXFP4) {
        for (std::size_t b = 0; b < buf.size(); b += 17) {
            buf[b] = static_cast<std::byte>(127);
            for (std::size_t j = 1; j < 17; ++j) {
                buf[b + j] = static_cast<std::byte>(((b + j) & 0x7U) | ((((b + j + 1) & 0x7U)) << 4));
            }
        }
    } else if (type == Type::Q8_0) {
        const std::uint16_t d = f32_to_f16(0.25f);
        for (std::size_t b = 0; b < buf.size(); b += 34) {
            std::memcpy(buf.data() + b, &d, 2);
            for (std::size_t j = 0; j < 32; ++j) {
                buf[b + 2 + j] = static_cast<std::byte>(static_cast<std::int8_t>(static_cast<int>(j) - 16));
            }
        }
    } else if (type == Type::Q4_K) {
        const std::uint16_t d = f32_to_f16(0.5f);
        const std::uint16_t dmin = f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 144) {
            std::memcpy(buf.data() + b, &d, 2);
            std::memcpy(buf.data() + b + 2, &dmin, 2);
            for (std::size_t j = 4; j < 144; ++j) {
                buf[b + j] = static_cast<std::byte>((b + j) & 0x3FU);
            }
        }
    } else if (type == Type::Q6_K) {
        const std::uint16_t d = f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 210) {
            for (std::size_t j = 0; j < 192; ++j) {
                buf[b + j] = static_cast<std::byte>((b + (j * 7)) & 0xFFU);
            }
            for (std::size_t j = 192; j < 208; ++j) {
                buf[b + j] = static_cast<std::byte>(static_cast<std::int8_t>(2));
            }
            std::memcpy(buf.data() + b + 208, &d, 2);
        }
    }
    return buf;
}

std::uint16_t read_tiled_bf16(std::span<const std::byte> tiled, std::uint32_t ct, std::uint32_t r, std::uint32_t c) {
    const std::uint32_t t = ((r / 32U) * ct) + (c / 32U);
    const std::uint32_t i = r % 32U;
    const std::uint32_t j = c % 32U;
    const std::uint32_t f = (2U * (i / 16U)) + (j / 16U);
    const std::uint32_t m = (256U * f) + (16U * (i % 16U)) + (j % 16U);
    std::uint16_t val = 0;
    std::memcpy(&val, tiled.data() + ((std::size_t{t} * 1024U + m) * 2U), 2U);
    return val;
}

const GgufTensorSpec& find_spec(const GgufUploadPlan& plan, std::string_view name) {
    for (const auto& s : plan.tensors) {
        if (s.internal_name == name) {
            return s;
        }
    }
    throw std::out_of_range("missing spec: " + std::string(name));
}

// Mini Qwen4 geometry: 2 trunk layers (L0 GDN, L1 QSA), hidden=256 (fits 256-elem K-quants), hc=2, lowrank=32.
struct MiniCfg {
    static constexpr std::uint32_t hidden = 256;
    static constexpr std::uint32_t hc_count = 2;
    static constexpr std::uint32_t hc_lowrank = 32;
    static constexpr std::uint32_t K_hc = hidden * hc_count;  // 512
    static constexpr std::uint32_t vocab = 96;
    static constexpr std::uint32_t experts = 4;
    static constexpr std::uint32_t moe_inter = 256;
    static constexpr std::uint32_t shared_inter = 32;
    // GDN
    static constexpr std::uint32_t nk = 2;
    static constexpr std::uint32_t nv = 4;  // r = 2
    static constexpr std::uint32_t kd = 16;
    static constexpr std::uint32_t vd = 16;
    static constexpr std::uint32_t k_dim = nk * kd;              // 32
    static constexpr std::uint32_t v_dim = nv * vd;              // 64
    static constexpr std::uint32_t qkv_dim = 2 * k_dim + v_dim;  // 128
    static constexpr std::uint32_t conv_t = 4;
    // QSA
    static constexpr std::uint32_t nh = 2;
    static constexpr std::uint32_t nkv = 1;
    static constexpr std::uint32_t hd = 32;
    static constexpr std::uint32_t rope_r = 8;
    static constexpr std::uint32_t ix_nh = 2;
    static constexpr std::uint32_t ix_nkv = 1;
    static constexpr std::uint32_t ix_hd = 16;

    bool fused = true;
    bool tied_head = false;
    bool add_nextn = false;
    Type linear_type = Type::BF16;
    bool bad_ssm_a = false;
    bool inject_nan = false;
};

// Deterministic distinct finite values (exact in bf16: multiples of 0.125).
std::vector<float> seq_vals(std::size_t n, float base = 0.0f) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = base + (static_cast<float>((i % 97U) + 1U) * 0.125f);
    }
    return v;
}

void write_mini_qwen4(const fs::path& path, const MiniCfg& cfg) {
    GgufWriter w;
    w.set_alignment(4096);
    const std::uint32_t nextn = cfg.add_nextn ? 1U : 0U;
    const std::uint32_t total_blocks = 2U + nextn;
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.embedding_length", MiniCfg::hidden);
    w.add_u32("qwen4exp.hyper_connection.count", MiniCfg::hc_count);
    w.add_u32("qwen4exp.hyper_connection.low_rank", MiniCfg::hc_lowrank);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen4exp.vocab_size", MiniCfg::vocab);
    w.add_u32("qwen4exp.block_count", total_blocks);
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
    w.add_u32("qwen4exp.ssm.group_count", MiniCfg::nk);
    w.add_u32("qwen4exp.ssm.time_step_rank", MiniCfg::nv);
    w.add_u32("qwen4exp.ssm.state_size", MiniCfg::kd);
    w.add_u32("qwen4exp.ssm.inner_size", MiniCfg::v_dim);
    w.add_u32("qwen4exp.ssm.conv_kernel", MiniCfg::conv_t);
    w.add_u32("qwen4exp.attention.head_count", MiniCfg::nh);
    w.add_u32("qwen4exp.attention.head_count_kv", MiniCfg::nkv);
    w.add_u32("qwen4exp.attention.key_length", MiniCfg::hd);
    w.add_f32("qwen4exp.rope.freq_base", 1e7f);
    w.add_u32("qwen4exp.rope.dimension_count", MiniCfg::rope_r);
    w.add_u32("qwen4exp.attention.indexer.head_count", MiniCfg::ix_nh);
    w.add_u32("qwen4exp.attention.indexer.key_length", MiniCfg::ix_hd);
    w.add_array_i32("qwen4exp.attention.compress_ratios", comp);
    w.add_u32("qwen4exp.attention.indexer.top_k", 32);
    w.add_u32("qwen4exp.expert_count", MiniCfg::experts);
    w.add_u32("qwen4exp.expert_used_count", 2);
    w.add_u32("qwen4exp.expert_feed_forward_length", MiniCfg::moe_inter);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", MiniCfg::shared_inter);

    auto add_linear = [&](std::string name, std::uint32_t K, std::uint32_t N, const std::vector<float>& vals) {
        if (cfg.linear_type == Type::BF16) {
            w.add_tensor(std::move(name), Type::BF16, {K, N}, pack_bf16(vals));
        } else if (cfg.linear_type == Type::F32) {
            w.add_tensor(std::move(name), Type::F32, {K, N}, pack_f32(vals));
        } else if (cfg.linear_type == Type::F16) {
            w.add_tensor(std::move(name), Type::F16, {K, N}, pack_f16(vals));
        } else {
            w.add_tensor(std::move(name), cfg.linear_type, {K, N}, make_quant_payload(cfg.linear_type, N, K));
        }
    };

    // Embeddings & head.
    std::vector<float> emb_vals = seq_vals(std::size_t{MiniCfg::vocab} * MiniCfg::hidden, 1.0f);
    w.add_tensor("token_embd.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::vocab}, pack_bf16(emb_vals));
    if (!cfg.tied_head) {
        std::vector<float> head_vals = seq_vals(std::size_t{MiniCfg::vocab} * MiniCfg::hidden, 2.0f);
        if (cfg.inject_nan) {
            head_vals[7] = std::numeric_limits<float>::quiet_NaN();
        }
        if (cfg.linear_type == Type::BF16 || cfg.linear_type == Type::F32 || cfg.linear_type == Type::F16) {
            add_linear("output.weight", MiniCfg::hidden, MiniCfg::vocab, head_vals);
        } else {
            w.add_tensor(
                "output.weight",
                cfg.linear_type,
                {MiniCfg::hidden, MiniCfg::vocab},
                make_quant_payload(cfg.linear_type, MiniCfg::vocab, MiniCfg::hidden));
        }
    }

    // Top HC mixer.
    std::vector<float> out_norm(MiniCfg::K_hc, 1.5f);  // +1 folded -> -1 gives 0.5f
    out_norm[0] = 1.0f;                                // -1 gives +0.0f
    w.add_tensor("output_hc_norm.weight", Type::F32, {MiniCfg::hidden, MiniCfg::hc_count}, pack_f32(out_norm));
    w.add_tensor(
        "output_hc_down.weight",
        Type::BF16,
        {MiniCfg::K_hc, MiniCfg::hc_lowrank},
        pack_bf16(seq_vals(std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc)));
    w.add_tensor(
        "output_hc_up.weight",
        Type::BF16,
        {MiniCfg::hc_lowrank, MiniCfg::K_hc},
        pack_bf16(seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank)));

    for (std::uint32_t L = 0; L < 2U; ++L) {
        const std::string blk = "blk." + std::to_string(L) + ".";
        // Stacked routed experts (required by GgufSet).
        w.add_tensor(
            blk + "ffn_gate_exps.weight", Type::MXFP4, {MiniCfg::hidden, MiniCfg::moe_inter, MiniCfg::experts});
        w.add_tensor(blk + "ffn_up_exps.weight", Type::MXFP4, {MiniCfg::hidden, MiniCfg::moe_inter, MiniCfg::experts});
        w.add_tensor(
            blk + "ffn_down_exps.weight", Type::MXFP4, {MiniCfg::moe_inter, MiniCfg::hidden, MiniCfg::experts});

        // HC attn & ffn.
        for (const char* tag : {"hc_attn", "hc_ffn"}) {
            std::vector<float> hn(MiniCfg::K_hc, 2.25f);
            w.add_tensor(blk + tag + "_norm.weight", Type::F32, {MiniCfg::K_hc}, pack_f32(hn));
            // Distinct values: row r has value (r + 1) * 0.25f across K_hc.
            const std::uint32_t n_di = MiniCfg::hc_lowrank + MiniCfg::hc_count;
            std::vector<float> di(std::size_t{n_di} * MiniCfg::K_hc);
            for (std::uint32_t r = 0; r < n_di; ++r) {
                for (std::uint32_t k = 0; k < MiniCfg::K_hc; ++k) {
                    di[(std::size_t{r} * MiniCfg::K_hc) + k] = static_cast<float>(r + 1U) * 0.25f;
                }
            }
            if (cfg.fused) {
                w.add_tensor(blk + tag + "_down_inject.weight", Type::BF16, {MiniCfg::K_hc, n_di}, pack_bf16(di));
            } else {
                const std::vector<float> down(
                    di.begin(), di.begin() + (std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc));
                const std::vector<float> inj(di.begin() + (std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc), di.end());
                w.add_tensor(
                    blk + tag + "_down.weight", Type::BF16, {MiniCfg::K_hc, MiniCfg::hc_lowrank}, pack_bf16(down));
                w.add_tensor(
                    blk + tag + "_inject.weight", Type::BF16, {MiniCfg::K_hc, MiniCfg::hc_count}, pack_bf16(inj));
            }
            w.add_tensor(
                blk + tag + "_up.weight",
                Type::BF16,
                {MiniCfg::hc_lowrank, MiniCfg::K_hc},
                pack_bf16(seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank)));
        }

        // Router & shared expert.
        add_linear(
            blk + "ffn_gate_inp.weight",
            MiniCfg::hidden,
            MiniCfg::experts,
            seq_vals(std::size_t{MiniCfg::experts} * MiniCfg::hidden));
        w.add_tensor(
            blk + "ffn_gate_inp_shexp.weight", Type::F32, {MiniCfg::hidden}, pack_f32(seq_vals(MiniCfg::hidden)));
        add_linear(
            blk + "ffn_gate_shexp.weight",
            MiniCfg::hidden,
            MiniCfg::shared_inter,
            seq_vals(std::size_t{MiniCfg::shared_inter} * MiniCfg::hidden));
        add_linear(
            blk + "ffn_up_shexp.weight",
            MiniCfg::hidden,
            MiniCfg::shared_inter,
            seq_vals(std::size_t{MiniCfg::shared_inter} * MiniCfg::hidden));
        w.add_tensor(
            blk + "ffn_down_shexp.weight",
            Type::BF16,
            {MiniCfg::shared_inter, MiniCfg::hidden},
            pack_bf16(seq_vals(std::size_t{MiniCfg::hidden} * MiniCfg::shared_inter)));

        if (L == 0U) {
            // GDN layer 0.
            // Encode GGUF tiled V-head index into values so un-reorder is directly verifiable!
            // Q/K rows: value = 100 + row; V rows in GGUF tiled order (g = 0..nv-1): value = 10 + g.
            std::vector<float> qkv(std::size_t{MiniCfg::qkv_dim} * MiniCfg::hidden);
            for (std::uint32_t r = 0; r < 2U * MiniCfg::k_dim; ++r) {
                std::fill_n(
                    qkv.data() + (std::size_t{r} * MiniCfg::hidden), MiniCfg::hidden, 100.0f + static_cast<float>(r));
            }
            for (std::uint32_t g = 0; g < MiniCfg::nv; ++g) {
                for (std::uint32_t d = 0; d < MiniCfg::vd; ++d) {
                    const std::uint32_t r = (2U * MiniCfg::k_dim) + (g * MiniCfg::vd) + d;
                    std::fill_n(
                        qkv.data() + (std::size_t{r} * MiniCfg::hidden),
                        MiniCfg::hidden,
                        10.0f + static_cast<float>(g) + (static_cast<float>(d) * 0.0625f));
                }
            }
            std::vector<float> gate(std::size_t{MiniCfg::v_dim} * MiniCfg::hidden);
            for (std::uint32_t g = 0; g < MiniCfg::nv; ++g) {
                for (std::uint32_t d = 0; d < MiniCfg::vd; ++d) {
                    const std::uint32_t r = (g * MiniCfg::vd) + d;
                    std::fill_n(
                        gate.data() + (std::size_t{r} * MiniCfg::hidden),
                        MiniCfg::hidden,
                        20.0f + static_cast<float>(g) + (static_cast<float>(d) * 0.0625f));
                }
            }
            if (cfg.fused) {
                std::vector<float> qkvg = qkv;
                qkvg.insert(qkvg.end(), gate.begin(), gate.end());
                w.add_tensor(
                    blk + "attn_qkv_gate.weight",
                    Type::BF16,
                    {MiniCfg::hidden, MiniCfg::qkv_dim + MiniCfg::v_dim},
                    pack_bf16(qkvg));
            } else {
                w.add_tensor(blk + "attn_qkv.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::qkv_dim}, pack_bf16(qkv));
                w.add_tensor(blk + "attn_gate.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::v_dim}, pack_bf16(gate));
            }

            // ssm_conv1d: [T=4, qkv_dim=128] channel-major.
            std::vector<float> conv(std::size_t{MiniCfg::qkv_dim} * MiniCfg::conv_t);
            for (std::uint32_t c = 0; c < 2U * MiniCfg::k_dim; ++c) {
                for (std::uint32_t t = 0; t < MiniCfg::conv_t; ++t) {
                    conv[(std::size_t{c} * MiniCfg::conv_t) + t] =
                        static_cast<float>(t + 1U) + (static_cast<float>(c) * 0.125f);
                }
            }
            for (std::uint32_t g = 0; g < MiniCfg::nv; ++g) {
                for (std::uint32_t d = 0; d < MiniCfg::vd; ++d) {
                    const std::uint32_t c = (2U * MiniCfg::k_dim) + (g * MiniCfg::vd) + d;
                    for (std::uint32_t t = 0; t < MiniCfg::conv_t; ++t) {
                        conv[(std::size_t{c} * MiniCfg::conv_t) + t] =
                            50.0f + (static_cast<float>(t) * 10.0f) + static_cast<float>(g);
                    }
                }
            }
            w.add_tensor(blk + "ssm_conv1d.weight", Type::F32, {MiniCfg::conv_t, MiniCfg::qkv_dim}, pack_f32(conv));

            // dt_bias: [0.5, 1.5, 2.5, 3.5] in GGUF tiled order.
            const std::vector<float> dt{0.5f, 1.5f, 2.5f, 3.5f};
            w.add_tensor(blk + "ssm_dt.bias", Type::F32, {MiniCfg::nv}, pack_f32(dt));

            // ssm_a: -exp(A_log) for A_log = [0.0, 1.0, 2.0, 3.0] in GGUF tiled order.
            std::vector<float> ssm_a{-std::exp(0.0f), -std::exp(1.0f), -std::exp(2.0f), -std::exp(3.0f)};
            if (cfg.bad_ssm_a) {
                ssm_a[1] = 0.0f;
            }
            w.add_tensor(blk + "ssm_a", Type::F32, {MiniCfg::nv}, pack_f32(ssm_a));

            // ssm_beta_alpha vs split.
            std::vector<float> beta(std::size_t{MiniCfg::nv} * MiniCfg::hidden);
            std::vector<float> alpha(std::size_t{MiniCfg::nv} * MiniCfg::hidden);
            for (std::uint32_t g = 0; g < MiniCfg::nv; ++g) {
                std::fill_n(
                    beta.data() + (std::size_t{g} * MiniCfg::hidden), MiniCfg::hidden, 1.0f + static_cast<float>(g));
                std::fill_n(
                    alpha.data() + (std::size_t{g} * MiniCfg::hidden), MiniCfg::hidden, 5.0f + static_cast<float>(g));
            }
            if (cfg.fused) {
                std::vector<float> ba = beta;
                ba.insert(ba.end(), alpha.begin(), alpha.end());
                w.add_tensor(
                    blk + "ssm_beta_alpha.weight", Type::BF16, {MiniCfg::hidden, 2U * MiniCfg::nv}, pack_bf16(ba));
            } else {
                w.add_tensor(blk + "ssm_beta.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::nv}, pack_bf16(beta));
                w.add_tensor(blk + "ssm_alpha.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::nv}, pack_bf16(alpha));
            }

            // ssm_norm: verbatim (no -1).
            w.add_tensor(
                blk + "ssm_norm.weight", Type::F32, {MiniCfg::vd}, pack_f32(std::vector<float>(MiniCfg::vd, 1.75f)));

            // ssm_out: [v_dim, hidden], V heads along K (input) dim.
            std::vector<float> ssm_out(std::size_t{MiniCfg::hidden} * MiniCfg::v_dim);
            for (std::uint32_t row = 0; row < MiniCfg::hidden; ++row) {
                for (std::uint32_t g = 0; g < MiniCfg::nv; ++g) {
                    for (std::uint32_t d = 0; d < MiniCfg::vd; ++d) {
                        ssm_out[(std::size_t{row} * MiniCfg::v_dim) + (g * MiniCfg::vd) + d] =
                            30.0f + static_cast<float>(g) + (static_cast<float>(d) * 0.0625f);
                    }
                }
            }
            w.add_tensor(blk + "ssm_out.weight", Type::BF16, {MiniCfg::v_dim, MiniCfg::hidden}, pack_bf16(ssm_out));
        } else {
            // QSA layer 1.
            // q: [nh=2, 2*hd=64], row value = head*100 + local_row (0..31 q, 32..63 gate).
            const std::uint32_t q_rows = 2U * MiniCfg::nh * MiniCfg::hd;
            const std::uint32_t kv_rows = MiniCfg::nkv * MiniCfg::hd;
            std::vector<float> q(std::size_t{q_rows} * MiniCfg::hidden);
            for (std::uint32_t h = 0; h < MiniCfg::nh; ++h) {
                for (std::uint32_t lr = 0; lr < 2U * MiniCfg::hd; ++lr) {
                    const std::uint32_t r = (h * 2U * MiniCfg::hd) + lr;
                    std::fill_n(
                        q.data() + (std::size_t{r} * MiniCfg::hidden),
                        MiniCfg::hidden,
                        static_cast<float>(h * 100U + lr));
                }
            }
            std::vector<float> k(std::size_t{kv_rows} * MiniCfg::hidden);
            for (std::uint32_t lr = 0; lr < kv_rows; ++lr) {
                std::fill_n(
                    k.data() + (std::size_t{lr} * MiniCfg::hidden), MiniCfg::hidden, 500.0f + static_cast<float>(lr));
            }
            std::vector<float> v(std::size_t{kv_rows} * MiniCfg::hidden);
            for (std::uint32_t lr = 0; lr < kv_rows; ++lr) {
                std::fill_n(
                    v.data() + (std::size_t{lr} * MiniCfg::hidden), MiniCfg::hidden, 600.0f + static_cast<float>(lr));
            }
            if (cfg.fused) {
                std::vector<float> qkv = q;
                qkv.insert(qkv.end(), k.begin(), k.end());
                qkv.insert(qkv.end(), v.begin(), v.end());
                w.add_tensor(
                    blk + "attn_qkv.weight", Type::BF16, {MiniCfg::hidden, q_rows + (2U * kv_rows)}, pack_bf16(qkv));
            } else {
                w.add_tensor(blk + "attn_q.weight", Type::BF16, {MiniCfg::hidden, q_rows}, pack_bf16(q));
                w.add_tensor(blk + "attn_k.weight", Type::BF16, {MiniCfg::hidden, kv_rows}, pack_bf16(k));
                w.add_tensor(blk + "attn_v.weight", Type::BF16, {MiniCfg::hidden, kv_rows}, pack_bf16(v));
            }
            w.add_tensor(
                blk + "attn_output.weight",
                Type::BF16,
                {MiniCfg::nh * MiniCfg::hd, MiniCfg::hidden},
                pack_bf16(seq_vals(std::size_t{MiniCfg::hidden} * MiniCfg::nh * MiniCfg::hd)));

            // q_norm & k_norm: +1 folded, value[i] = 1.0 + i*0.25 -> after -1: i*0.25, then RoPE-permuted.
            std::vector<float> qn(MiniCfg::hd), kn(MiniCfg::hd);
            for (std::uint32_t i = 0; i < MiniCfg::hd; ++i) {
                qn[i] = 1.0f + (static_cast<float>(i) * 0.25f);
                kn[i] = 1.0f + (static_cast<float>(i) * 0.5f);
            }
            w.add_tensor(blk + "attn_q_norm.weight", Type::F32, {MiniCfg::hd}, pack_f32(qn));
            w.add_tensor(blk + "attn_k_norm.weight", Type::F32, {MiniCfg::hd}, pack_f32(kn));

            // indexer q_proj, k_proj, q_norm, k_norm.
            const std::uint32_t ix_q_rows = MiniCfg::ix_nh * MiniCfg::ix_hd;
            const std::uint32_t ix_k_rows = MiniCfg::ix_nkv * MiniCfg::ix_hd;
            std::vector<float> ix_q(std::size_t{ix_q_rows} * MiniCfg::hidden);
            for (std::uint32_t r = 0; r < ix_q_rows; ++r) {
                std::fill_n(ix_q.data() + (std::size_t{r} * MiniCfg::hidden), MiniCfg::hidden, static_cast<float>(r));
            }
            std::vector<float> ix_k(std::size_t{ix_k_rows} * MiniCfg::hidden);
            for (std::uint32_t r = 0; r < ix_k_rows; ++r) {
                std::fill_n(
                    ix_k.data() + (std::size_t{r} * MiniCfg::hidden), MiniCfg::hidden, 100.0f + static_cast<float>(r));
            }
            w.add_tensor(blk + "indexer.q_proj.weight", Type::BF16, {MiniCfg::hidden, ix_q_rows}, pack_bf16(ix_q));
            w.add_tensor(blk + "indexer.k_proj.weight", Type::BF16, {MiniCfg::hidden, ix_k_rows}, pack_bf16(ix_k));

            std::vector<float> ix_qn(MiniCfg::ix_hd), ix_kn(MiniCfg::ix_hd);
            for (std::uint32_t i = 0; i < MiniCfg::ix_hd; ++i) {
                ix_qn[i] = 1.0f + static_cast<float>(i);
                ix_kn[i] = 1.0f + (static_cast<float>(i) * 2.0f);
            }
            w.add_tensor(blk + "indexer.q_norm.weight", Type::F32, {MiniCfg::ix_hd}, pack_f32(ix_qn));
            w.add_tensor(blk + "indexer.k_norm.weight", Type::F32, {MiniCfg::ix_hd}, pack_f32(ix_kn));
        }
    }

    if (cfg.add_nextn) {
        // Extra MTP tensors that must be ignored by qwen4_gguf_plan.
        w.add_tensor("blk.2.nextn.eh_proj.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::hidden});
        w.add_tensor("nextn.norm.weight", Type::F32, {MiniCfg::hidden});
    }
    w.write(path);
}

}  // namespace

TEST_CASE("qwen4_gguf_plan: norms, conv1d, ssm_a, V-head reorder, RoPE, down_inject (fused vs split)") {
    const ScopedFile fused_file{temp_dir() / "test_qwen4_dense_fused.gguf"};
    const ScopedFile split_file{temp_dir() / "test_qwen4_dense_split.gguf"};

    MiniCfg fused_cfg;
    fused_cfg.fused = true;
    fused_cfg.add_nextn = true;
    write_mini_qwen4(fused_file.path, fused_cfg);

    MiniCfg split_cfg;
    split_cfg.fused = false;
    split_cfg.tied_head = true;
    write_mini_qwen4(split_file.path, split_cfg);

    const GgufSet fused_set(fused_file.path);
    const GgufSet split_set(split_file.path);
    const Qwen4Args fused_args = Qwen4Args::from_gguf(fused_set);
    const Qwen4Args split_args = Qwen4Args::from_gguf(split_set);
    CHECK(fused_args.num_hidden_layers == 2);
    CHECK(split_args.tie_word_embeddings);

    const GgufUploadPlan fused_plan = qwen4_gguf_plan(fused_set, fused_args, false);
    const GgufUploadPlan split_plan = qwen4_gguf_plan(split_set, split_args, false);
    CHECK(fused_plan.tensors.size() == split_plan.tensors.size());

    // No MTP layer 2 tensors emitted.
    for (const auto& s : fused_plan.tensors) {
        CHECK(s.layer < 2);
        CHECK(s.internal_name.find("nextn") == std::string::npos);
    }

    // Fused and split variants must produce bitwise-identical tiles for every layer tensor!
    for (const auto& fs : fused_plan.tensors) {
        if (fs.internal_name == "lm_head.weight") {
            continue;  // split_set is tied to token_embd.weight (distinct values)
        }
        CAPTURE(fs.internal_name);
        const auto& ss = find_spec(split_plan, fs.internal_name);
        std::vector<std::byte> a, b;
        fs.produce_pages(fused_set, 0, fs.cols, a);
        ss.produce_pages(split_set, 0, ss.cols, b);
        CHECK(a == b);
    }

    // 1. Norms: output_hc_norm subtracts 1.0 (1.5 -> 0.5, 1.0 -> +0.0); ssm_norm stays verbatim (1.75).
    {
        const auto& s = find_spec(fused_plan, "hyper_connection_mixer.hc_norm.weight");
        std::vector<std::byte> out;
        s.produce_pages(fused_set, 0, s.cols, out);
        const std::uint32_t ct = (s.cols + 31U) / 32U;
        CHECK(read_tiled_bf16(out, ct, 0, 0) == 0U);
        CHECK(read_tiled_bf16(out, ct, 0, 1) == f32_to_bf16(0.5f));
        CHECK(read_tiled_bf16(out, ct, 1, 0) == 0U);  // padded row 1..31 is zero
    }
    {
        const auto& s = find_spec(fused_plan, "layers.0.linear_attn.norm.weight");
        std::vector<std::byte> out;
        s.produce_pages(fused_set, 0, s.cols, out);
        CHECK(read_tiled_bf16(out, 1U, 0, 0) == f32_to_bf16(1.75f));
    }

    // 2. ssm_a -> A_log with V-head un-reorder: GGUF [0, 1, 2, 3] (r=2, nk=2) -> HF [g=0, g=2, g=1, g=3] = [0, 2, 1,
    // 3].
    {
        const auto& s = find_spec(fused_plan, "layers.0.linear_attn.A_log");
        std::vector<std::byte> out;
        s.produce_pages(fused_set, 0, s.cols, out);
        const std::vector<float> want{0.0f, 2.0f, 1.0f, 3.0f};
        for (std::uint32_t c = 0; c < 4U; ++c) {
            CHECK(read_tiled_bf16(out, 1U, 0, c) == f32_to_bf16(want[c]));
        }
    }

    // 3. dt_bias V-head un-reorder: GGUF [0.5, 1.5, 2.5, 3.5] -> HF [0.5, 2.5, 1.5, 3.5].
    {
        const auto& s = find_spec(fused_plan, "layers.0.linear_attn.dt_bias");
        std::vector<std::byte> out;
        s.produce_pages(fused_set, 0, s.cols, out);
        const std::vector<float> want{0.5f, 2.5f, 1.5f, 3.5f};
        for (std::uint32_t c = 0; c < 4U; ++c) {
            CHECK(read_tiled_bf16(out, 1U, 0, c) == f32_to_bf16(want[c]));
        }
    }

    // 4. conv1d: [T=4, qkv_dim=128] padded to [32, 128], V channels un-reordered (h=1 gets g=2).
    {
        const auto& s = find_spec(fused_plan, "layers.0.linear_attn.conv1d.weight");
        std::vector<std::byte> out;
        s.produce_pages(fused_set, 0, s.cols, out);
        const std::uint32_t ct = s.cols / 32U;
        for (std::uint32_t t = 0; t < MiniCfg::conv_t; ++t) {
            // h=1 -> g=2 at channel 2*k_dim + 1*vd.
            CHECK(
                read_tiled_bf16(out, ct, t, (2U * MiniCfg::k_dim) + MiniCfg::vd) ==
                f32_to_bf16(50.0f + (static_cast<float>(t) * 10.0f) + 2.0f));
        }
        CHECK(read_tiled_bf16(out, ct, 4, 0) == 0U);  // row 4..31 zero-padded
    }

    // 5. GDN in_proj_z, in_proj_b, in_proj_a, out_proj V-head un-reorder (h=1 gets g=2, h=2 gets g=1).
    {
        const auto& sz = find_spec(fused_plan, "layers.0.linear_attn.in_proj_z.weight");
        std::vector<std::byte> out;
        sz.produce_pages(fused_set, 0, sz.cols, out);
        const std::uint32_t ct = sz.cols / 32U;
        CHECK(read_tiled_bf16(out, ct, 0, MiniCfg::vd) == f32_to_bf16(22.0f));       // h=1 -> g=2
        CHECK(read_tiled_bf16(out, ct, 0, 2U * MiniCfg::vd) == f32_to_bf16(21.0f));  // h=2 -> g=1

        const auto& sb = find_spec(fused_plan, "layers.0.linear_attn.in_proj_b.weight");
        sb.produce_pages(fused_set, 0, sb.cols, out);
        CHECK(read_tiled_bf16(out, 1U, 0, 1) == f32_to_bf16(3.0f));  // h=1 -> g=2 -> 1+2

        const auto& so = find_spec(fused_plan, "layers.0.linear_attn.out_proj.weight");
        so.produce_pages(fused_set, 0, so.cols, out);
        const std::uint32_t oct = so.cols / 32U;
        CHECK(read_tiled_bf16(out, oct, MiniCfg::vd, 0) == f32_to_bf16(32.0f));       // K row h=1 -> g=2
        CHECK(read_tiled_bf16(out, oct, 2U * MiniCfg::vd, 0) == f32_to_bf16(31.0f));  // K row h=2 -> g=1
    }

    // 6. down_inject fusion & tile-padding (+ DRAM-sharded padded_cols > cols).
    {
        const auto& s = find_spec(fused_plan, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK(s.rows == MiniCfg::K_hc);
        CHECK(s.cols == MiniCfg::hc_lowrank + (32U * MiniCfg::hc_count));  // 32 + 64 = 96
        const std::uint32_t padded_cols = 128U;
        std::vector<std::byte> out;
        s.produce_pages(fused_set, 0, padded_cols, out);
        const std::uint32_t ct = padded_cols / 32U;
        // down rows 0..31: row r has (r+1)*0.25f.
        CHECK(read_tiled_bf16(out, ct, 0, 0) == f32_to_bf16(0.25f));
        CHECK(read_tiled_bf16(out, ct, 0, 31) == f32_to_bf16(8.0f));
        // inject row 0 at col 32, row 1 at col 64; cols 33..63 and 65..127 zero.
        CHECK(read_tiled_bf16(out, ct, 0, 32) == f32_to_bf16(33.0f * 0.25f));
        CHECK(read_tiled_bf16(out, ct, 0, 33) == 0U);
        CHECK(read_tiled_bf16(out, ct, 0, 64) == f32_to_bf16(34.0f * 0.25f));
        CHECK(read_tiled_bf16(out, ct, 0, 65) == 0U);
        CHECK(read_tiled_bf16(out, ct, 0, 120) == 0U);
    }

    // 7. TT RoPE permutation on QSA attn_q (q-half only, gate untouched), attn_k, attn_{q,k}_norm, indexer.
    {
        // d=32, r=8: non_rot = 24. new[0]=old[8], new[23]=old[31], new[24]=old[0], new[25]=old[4], new[30]=old[3],
        // new[31]=old[7].
        const auto& sq = find_spec(fused_plan, "layers.1.self_attn.q_proj.weight");
        std::vector<std::byte> out;
        sq.produce_pages(fused_set, 0, sq.cols, out);
        const std::uint32_t ct = sq.cols / 32U;
        // Head 0 q-half (cols 0..31):
        CHECK(read_tiled_bf16(out, ct, 0, 0) == f32_to_bf16(8.0f));
        CHECK(read_tiled_bf16(out, ct, 0, 23) == f32_to_bf16(31.0f));
        CHECK(read_tiled_bf16(out, ct, 0, 24) == f32_to_bf16(0.0f));
        CHECK(read_tiled_bf16(out, ct, 0, 25) == f32_to_bf16(4.0f));
        // Head 0 gate-half (cols 32..63): untouched!
        CHECK(read_tiled_bf16(out, ct, 0, 32) == f32_to_bf16(32.0f));
        CHECK(read_tiled_bf16(out, ct, 0, 63) == f32_to_bf16(63.0f));

        // q_norm: old[i] = i*0.25 after -1.
        const auto& sqn = find_spec(fused_plan, "layers.1.self_attn.q_norm.weight");
        sqn.produce_pages(fused_set, 0, sqn.cols, out);
        CHECK(read_tiled_bf16(out, 1U, 0, 0) == f32_to_bf16(8.0f * 0.25f));
        CHECK(read_tiled_bf16(out, 1U, 0, 24) == f32_to_bf16(0.0f));
        CHECK(read_tiled_bf16(out, 1U, 0, 25) == f32_to_bf16(4.0f * 0.25f));

        // indexer.index_qk_proj: d=16, r=8 -> non_rot=8, padded to 64 cols (from 48).
        const auto& six = find_spec(fused_plan, "layers.1.self_attn.indexer.index_qk_proj.weight");
        CHECK(six.cols == 48U);
        six.produce_pages(fused_set, 0, 64U, out);
        // k_proj starts at col 32 (old values 100..115): new[32+0]=108, new[32+8]=100, new[32+9]=104, padded col 48=0.
        CHECK(read_tiled_bf16(out, 2U, 0, 32) == f32_to_bf16(108.0f));
        CHECK(read_tiled_bf16(out, 2U, 0, 40) == f32_to_bf16(100.0f));
        CHECK(read_tiled_bf16(out, 2U, 0, 41) == f32_to_bf16(104.0f));
        CHECK(read_tiled_bf16(out, 2U, 0, 48) == 0U);

        // indexer.q_layernorm: old[i] = i after -1.
        const auto& sixn = find_spec(fused_plan, "layers.1.self_attn.indexer.q_layernorm.weight");
        sixn.produce_pages(fused_set, 0, sixn.cols, out);
        CHECK(read_tiled_bf16(out, 1U, 0, 0) == f32_to_bf16(8.0f));
        CHECK(read_tiled_bf16(out, 1U, 0, 8) == f32_to_bf16(0.0f));
        CHECK(read_tiled_bf16(out, 1U, 0, 9) == f32_to_bf16(4.0f));
    }

    // 8. Tied output.weight fallback + multi-chunk column slicing on lm_head.weight.
    {
        const auto& s_tied = find_spec(split_plan, "lm_head.weight");
        std::vector<std::byte> chunk0, chunk1;
        // vocab=96 cut into 2 chunks of 64 cols (chunk 1 has 32 valid + 32 zero-padded cols).
        s_tied.produce_pages(split_set, 0U, 64U, chunk0);
        s_tied.produce_pages(split_set, 64U, 64U, chunk1);
        const std::vector<float> emb = seq_vals(std::size_t{MiniCfg::vocab} * MiniCfg::hidden, 1.0f);
        CHECK(read_tiled_bf16(chunk0, 2U, 0, 0) == f32_to_bf16(emb[0]));
        CHECK(read_tiled_bf16(chunk1, 2U, 0, 0) == f32_to_bf16(emb[std::size_t{64} * MiniCfg::hidden]));
        CHECK(read_tiled_bf16(chunk1, 2U, 0, 32) == 0U);  // past vocab=96 is zero-padded
    }
}

TEST_CASE("qwen4_gguf_plan: quantized dense weights (MXFP4, Q8_0, Q6_K, Q4_K, F32, F16) and error rejection") {
    const ScopedFile file{temp_dir() / "test_qwen4_dense_quant.gguf"};

    for (const Type type : {Type::F32, Type::F16, Type::MXFP4, Type::Q8_0, Type::Q6_K, Type::Q4_K}) {
        CAPTURE(ttiom::gguf::type_name(type));
        MiniCfg cfg;
        cfg.linear_type = type;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false);
        const auto& s = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        CHECK(s.dtype == ttnn::DataType::BFLOAT16);
        std::vector<std::byte> out;
        s.produce_pages(set, 0, s.cols, out);
        CHECK(out.size() == (MiniCfg::hidden / 32U) * (MiniCfg::shared_inter / 32U) * ttiom::dense::kBf16TileBytes);
    }

    // Non-negative ssm_a rejected.
    {
        MiniCfg cfg;
        cfg.bad_ssm_a = true;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false);
        std::vector<std::byte> out;
        CHECK_THROWS_AS(
            find_spec(plan, "layers.0.linear_attn.A_log").produce_pages(set, 0, 4U, out), std::invalid_argument);
    }

    // NaN in output.weight rejected.
    {
        MiniCfg cfg;
        cfg.linear_type = Type::F32;
        cfg.inject_nan = true;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false);
        std::vector<std::byte> out;
        CHECK_THROWS_AS(
            find_spec(plan, "lm_head.weight").produce_pages(set, 0, MiniCfg::vocab, out), std::invalid_argument);
    }
}
