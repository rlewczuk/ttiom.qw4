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
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "dense/embedding.hpp"
#include "dense/tilize.hpp"
#include "model/dense/args.hpp"
#include "model/dense/gguf_weights.hpp"
#include "support/gguf_writer.hpp"
#include "support/temp_dir.hpp"
#include "test_paths.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/loader/card.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/drafter_experts.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/qsa_proj.hpp"

namespace {

namespace fs = std::filesystem;
using ttiom::GgufSet;
using ttiom::dense::GgufTensorSpec;
using ttiom::dense::GgufUploadPlan;
using ttiom::gguf::Type;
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
    bool add_nextn = false;     // a Drafter layer 2: a byte copy of QSA layer 1, its experts and nextn.*
    bool drafter_only = false;  // with add_nextn: llama.cpp's MTP-only layout (token_embd, output, blk.2.* only)
    Type linear_type = Type::BF16;
    bool all_dense_use_linear_type = false;
    bool emb_uses_linear_type = false;
    bool mixed_gr_down_inject = false;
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

// The mini Drafter's eh_proj value at output row n, input column k (k < h: embedding half, else hidden half).
float eh_proj_val(std::uint32_t n, std::uint32_t k) {
    if (k < MiniCfg::hidden) {
        return 1.0f + (static_cast<float>((n + k) % 16U) * 0.125f);
    }
    return -1.0f - (static_cast<float>((n + (2U * k)) % 16U) * 0.25f);
}

std::vector<float> eh_proj_vals() {
    std::vector<float> v(std::size_t{2U * MiniCfg::hidden} * MiniCfg::hidden);
    for (std::uint32_t n = 0; n < MiniCfg::hidden; ++n) {
        for (std::uint32_t k = 0; k < 2U * MiniCfg::hidden; ++k) {
            v[(std::size_t{n} * 2U * MiniCfg::hidden) + k] = eh_proj_val(n, k);
        }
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
    if (cfg.emb_uses_linear_type) {
        add_linear("token_embd.weight", MiniCfg::hidden, MiniCfg::vocab, emb_vals);
    } else {
        w.add_tensor("token_embd.weight", Type::BF16, {MiniCfg::hidden, MiniCfg::vocab}, pack_bf16(emb_vals));
    }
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

    auto add_dense = [&](std::string name, std::uint32_t K, std::uint32_t N, const std::vector<float>& vals) {
        if (cfg.all_dense_use_linear_type && K % ttiom::gguf::traits(cfg.linear_type).block_elems == 0U) {
            add_linear(std::move(name), K, N, vals);
        } else {
            w.add_tensor(std::move(name), Type::BF16, {K, N}, pack_bf16(vals));
        }
    };

    // Top HC mixer (not in an MTP-only file).
    if (!cfg.drafter_only) {
        std::vector<float> out_norm(MiniCfg::K_hc, 1.5f);  // +1 folded -> -1 gives 0.5f
        out_norm[0] = 1.0f;                                // -1 gives +0.0f
        w.add_tensor("output_hc_norm.weight", Type::F32, {MiniCfg::hidden, MiniCfg::hc_count}, pack_f32(out_norm));
        add_dense(
            "output_hc_down.weight",
            MiniCfg::K_hc,
            MiniCfg::hc_lowrank,
            seq_vals(std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc));
        add_dense(
            "output_hc_up.weight",
            MiniCfg::hc_lowrank,
            MiniCfg::K_hc,
            seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank));
    }

    for (std::uint32_t L = cfg.drafter_only ? 2U : 0U; L < 2U + nextn; ++L) {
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
                add_dense(blk + tag + "_down_inject.weight", MiniCfg::K_hc, n_di, di);
            } else {
                const std::vector<float> down(
                    di.begin(), di.begin() + (std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc));
                const std::vector<float> inj(di.begin() + (std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc), di.end());
                if (cfg.mixed_gr_down_inject) {
                    add_linear(blk + tag + "_down.weight", MiniCfg::K_hc, MiniCfg::hc_lowrank, down);
                    w.add_tensor(
                        blk + tag + "_inject.weight", Type::BF16, {MiniCfg::K_hc, MiniCfg::hc_count}, pack_bf16(inj));
                } else {
                    add_dense(blk + tag + "_down.weight", MiniCfg::K_hc, MiniCfg::hc_lowrank, down);
                    add_dense(blk + tag + "_inject.weight", MiniCfg::K_hc, MiniCfg::hc_count, inj);
                }
            }
            add_dense(
                blk + tag + "_up.weight",
                MiniCfg::hc_lowrank,
                MiniCfg::K_hc,
                seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank));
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
        add_dense(
            blk + "ffn_down_shexp.weight",
            MiniCfg::shared_inter,
            MiniCfg::hidden,
            seq_vals(std::size_t{MiniCfg::hidden} * MiniCfg::shared_inter));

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
                add_dense(blk + "attn_qkv_gate.weight", MiniCfg::hidden, MiniCfg::qkv_dim + MiniCfg::v_dim, qkvg);
            } else {
                add_dense(blk + "attn_qkv.weight", MiniCfg::hidden, MiniCfg::qkv_dim, qkv);
                add_dense(blk + "attn_gate.weight", MiniCfg::hidden, MiniCfg::v_dim, gate);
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
            add_dense(blk + "ssm_out.weight", MiniCfg::v_dim, MiniCfg::hidden, ssm_out);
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
                add_dense(blk + "attn_qkv.weight", MiniCfg::hidden, q_rows + (2U * kv_rows), qkv);
            } else {
                add_dense(blk + "attn_q.weight", MiniCfg::hidden, q_rows, q);
                add_dense(blk + "attn_k.weight", MiniCfg::hidden, kv_rows, k);
                add_dense(blk + "attn_v.weight", MiniCfg::hidden, kv_rows, v);
            }
            add_dense(
                blk + "attn_output.weight",
                MiniCfg::nh * MiniCfg::hd,
                MiniCfg::hidden,
                seq_vals(std::size_t{MiniCfg::hidden} * MiniCfg::nh * MiniCfg::hd));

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
        // eh_proj [2h, h]: output row n, input column k; distinct embedding and hidden halves (multiples of 0.125).
        w.add_tensor(
            "blk.2.nextn.eh_proj.weight",
            Type::BF16,
            {2U * MiniCfg::hidden, MiniCfg::hidden},
            pack_bf16(eh_proj_vals()));
        std::vector<float> enorm(MiniCfg::hidden, 1.25f);
        enorm[1] = 3.0f;
        w.add_tensor("blk.2.nextn.enorm.weight", Type::F32, {MiniCfg::hidden}, pack_f32(enorm));
        std::vector<float> hnorm(MiniCfg::K_hc, 1.75f);
        hnorm[MiniCfg::K_hc - 1] = 0.5f;
        w.add_tensor("blk.2.nextn.hnorm.weight", Type::F32, {MiniCfg::K_hc}, pack_f32(hnorm));
        w.add_tensor(
            "blk.2.nextn.hc_head_norm.weight",
            Type::F32,
            {MiniCfg::K_hc},
            pack_f32(std::vector<float>(MiniCfg::K_hc, 2.5f)));
        w.add_tensor(
            "blk.2.nextn.hc_head_down.weight",
            Type::BF16,
            {MiniCfg::K_hc, MiniCfg::hc_lowrank},
            pack_bf16(seq_vals(std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc, 3.0f)));
        w.add_tensor(
            "blk.2.nextn.hc_head_up.weight",
            Type::BF16,
            {MiniCfg::hc_lowrank, MiniCfg::K_hc},
            pack_bf16(seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank, 4.0f)));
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

    // The Backbone's plan holds no Drafter layer 2 tensors.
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

TEST_CASE("qwen4_drafter_plan: layer D pages equal the Backbone QSA layer's, eh_proj halves, mtp norms -1") {
    for (const bool fused : {true, false}) {
        CAPTURE(fused);
        const ScopedFile file{temp_dir() / "test_qwen4_dense_drafter.gguf"};
        MiniCfg cfg;
        cfg.fused = fused;
        cfg.add_nextn = true;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        REQUIRE(set.drafter_layer() == 2);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        const GgufUploadPlan backbone = qwen4_gguf_plan(set, args, false);
        const GgufUploadPlan drafter = qwen4_drafter_plan(set, args, 2);

        // Every layer-2 tensor is a byte copy of QSA layer 1's, so its pages equal layer 1's bitwise.
        int layer_specs = 0;
        for (const auto& d : drafter.tensors) {
            if (d.layer < 0) {
                continue;
            }
            CAPTURE(d.internal_name);
            CHECK(d.layer == 2);
            REQUIRE(d.internal_name.starts_with("layers.2."));
            const auto& b = find_spec(backbone, "layers.1." + d.internal_name.substr(9));
            std::vector<std::byte> want, got;
            b.produce_pages(set, 0, b.cols, want);
            d.produce_pages(set, 0, d.cols, got);
            CHECK(got == want);
            ++layer_specs;
        }
        int qsa_layer_specs = 0;
        for (const auto& b : backbone.tensors) {
            qsa_layer_specs += b.layer == 1 ? 1 : 0;
        }
        CHECK(layer_specs == qsa_layer_specs);

        // The tops: the mtp.* names only, never lm_head / token_embd / output.
        const std::vector<std::string> tops{
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight"};
        CHECK(drafter.top == tops);

        // fc_embedding (k, n) = eh_proj[n][k], fc_hidden (k, n) = eh_proj[n][h + k], kn [h, h].
        constexpr std::uint32_t h = MiniCfg::hidden;
        for (const auto& [name, offset] :
             {std::pair{"mtp.fc_embedding.weight", 0U}, std::pair{"mtp.fc_hidden.weight", h}}) {
            CAPTURE(name);
            const auto& s = find_spec(drafter, name);
            CHECK(s.rows == h);
            CHECK(s.cols == h);
            std::vector<std::byte> out;
            s.produce_pages(set, 0, h, out);
            const std::uint32_t ct = h / 32U;
            bool all = true;
            for (std::uint32_t k = 0; k < h; ++k) {
                for (std::uint32_t n = 0; n < h; ++n) {
                    all = all && read_tiled_bf16(out, ct, k, n) == f32_to_bf16(eh_proj_val(n, offset + k));
                }
            }
            CHECK(all);
            // A column chunk: [first_col, first_col + 64) of the outputs.
            s.produce_pages(set, 128U, 64U, out);
            CHECK(read_tiled_bf16(out, 2U, 5, 3) == f32_to_bf16(eh_proj_val(131U, offset + 5U)));
        }

        // Norms -1: enorm 1.25 (3.0 at 1) -> 0.25 (2.0), hnorm 1.75 (0.5 last) -> 0.75 (-0.5), hc_head_norm 2.5 -> 1.5.
        std::vector<std::byte> out;
        const auto& en = find_spec(drafter, "mtp.pre_fc_norm_embedding.weight");
        CHECK(en.cols == h);
        en.produce_pages(set, 0, en.cols, out);
        CHECK(read_tiled_bf16(out, h / 32U, 0, 0) == f32_to_bf16(0.25f));
        CHECK(read_tiled_bf16(out, h / 32U, 0, 1) == f32_to_bf16(2.0f));
        const auto& hn = find_spec(drafter, "mtp.pre_fc_norm_hidden.weight");
        CHECK(hn.cols == MiniCfg::K_hc);
        hn.produce_pages(set, 0, hn.cols, out);
        CHECK(read_tiled_bf16(out, MiniCfg::K_hc / 32U, 0, 0) == f32_to_bf16(0.75f));
        CHECK(read_tiled_bf16(out, MiniCfg::K_hc / 32U, 0, MiniCfg::K_hc - 1U) == f32_to_bf16(-0.5f));
        const auto& hcn = find_spec(drafter, "mtp.hyper_connection_mixer.hc_norm.weight");
        hcn.produce_pages(set, 0, hcn.cols, out);
        CHECK(read_tiled_bf16(out, MiniCfg::K_hc / 32U, 0, 7) == f32_to_bf16(1.5f));
        const auto& up = find_spec(drafter, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        CHECK(up.rows == MiniCfg::hc_lowrank);
        CHECK(up.cols == MiniCfg::K_hc);
    }
}

TEST_CASE("qwen4_drafter_plan: an MTP-only file opens Drafter-only and its token_embd / output are not in the plan") {
    const ScopedFile full_file{temp_dir() / "test_qwen4_dense_drafter_full.gguf"};
    const ScopedFile mtp_file{temp_dir() / "test_qwen4_dense_drafter_mtp.gguf"};
    MiniCfg cfg;
    cfg.add_nextn = true;
    write_mini_qwen4(full_file.path, cfg);
    cfg.drafter_only = true;
    write_mini_qwen4(mtp_file.path, cfg);

    const GgufSet model(full_file.path);
    const GgufSet mtp(mtp_file.path, GgufSet::Contents::drafter);
    CHECK_THROWS(GgufSet{mtp_file.path});
    REQUIRE(mtp.drafter_layer() == 2);
    const Qwen4Args args = Qwen4Args::from_gguf(model);
    const GgufUploadPlan from_model = qwen4_drafter_plan(model, args, 2);
    const GgufUploadPlan from_mtp = qwen4_drafter_plan(mtp, args, 2);
    REQUIRE(from_mtp.tensors.size() == from_model.tensors.size());
    for (std::size_t i = 0; i < from_mtp.tensors.size(); ++i) {
        const auto& a = from_model.tensors[i];
        const auto& b = from_mtp.tensors[i];
        CAPTURE(b.internal_name);
        CHECK(a.internal_name == b.internal_name);
        CHECK(b.internal_name != "lm_head.weight");
        std::vector<std::byte> want, got;
        a.produce_pages(model, 0, a.cols, want);
        b.produce_pages(mtp, 0, b.cols, got);
        CHECK(got == want);
    }
}

TEST_CASE("qwen4_gguf_plan: gr_fused in-place packing (fused vs split GGUF), 1/4 fold, BankLocalNMajor, dtype hook") {
    const ScopedFile fused_file{temp_dir() / "test_qwen4_gr_fused_src.gguf"};
    const ScopedFile split_file{temp_dir() / "test_qwen4_gr_split_src.gguf"};

    MiniCfg fused_cfg;
    fused_cfg.fused = true;
    fused_cfg.add_nextn = true;
    write_mini_qwen4(fused_file.path, fused_cfg);

    MiniCfg split_cfg = fused_cfg;
    split_cfg.fused = false;
    write_mini_qwen4(split_file.path, split_cfg);

    const GgufSet fused_set(fused_file.path);
    const GgufSet split_set(split_file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(fused_set);

    const GgufUploadPlan unfused_plan = qwen4_gguf_plan(fused_set, args, false);
    ttiom::models::qwen4::GgufPlanOptions opts;
    opts.gr_fused = true;
    opts.dram_banks = 8;
    const GgufUploadPlan fused_plan = qwen4_gguf_plan(fused_set, args, false, opts);
    const GgufUploadPlan split_fused_plan = qwen4_gguf_plan(split_set, args, false, opts);

    // Unfused fallback leaves device_spec unset and keeps tile-padded down_inject (L + 32*S = 96).
    {
        const GgufTensorSpec& u_di = find_spec(unfused_plan, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK(u_di.rows == MiniCfg::K_hc);
        CHECK(u_di.cols == MiniCfg::hc_lowrank + (32U * MiniCfg::hc_count));
        CHECK_FALSE(static_cast<bool>(u_di.device_spec));
        CHECK_FALSE(static_cast<bool>(
            find_spec(unfused_plan, "hyper_connection_mixer.input_mix_weight_down.weight").device_spec));
        CHECK_FALSE(static_cast<bool>(
            find_spec(unfused_plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight").device_spec));
    }

    // Layer down_inject: 64 cols (2 tiles: 32 lowrank + 2 inject + 30 zeros), 1/4 folded, K-sharded packed.
    for (const char* name :
         {"layers.0.attn_hyper_connection.down_inject.weight",
          "layers.0.mlp_hyper_connection.down_inject.weight",
          "layers.1.attn_hyper_connection.down_inject.weight",
          "layers.1.mlp_hyper_connection.down_inject.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& fs = find_spec(fused_plan, name);
        const GgufTensorSpec& ss = find_spec(split_fused_plan, name);
        CHECK(fs.rows == MiniCfg::K_hc);
        CHECK(fs.cols == 64U);
        CHECK(fs.dtype == ttnn::DataType::BFLOAT16);
        CHECK(static_cast<bool>(fs.device_spec));

        std::vector<std::byte> f_bytes, s_bytes;
        fs.produce_pages(fused_set, 0, fs.cols, f_bytes);
        ss.produce_pages(split_set, 0, ss.cols, s_bytes);
        CHECK(f_bytes.size() == std::size_t{MiniCfg::K_hc} * 64U * 2U);
        CHECK(f_bytes == s_bytes);

        ttiom::ops::unpack_gr_down_inplace(
            f_bytes, ttiom::dense::kBf16TileBytes, MiniCfg::K_hc / 32U, 64U / 32U, opts.dram_banks);
        const std::uint32_t ct = 64U / 32U;
        for (std::uint32_t c = 0; c < 64U; ++c) {
            const float expected =
                c < (MiniCfg::hc_lowrank + MiniCfg::hc_count) ? (static_cast<float>(c + 1U) * 0.25f) * 0.25f : 0.0f;
            const std::uint16_t exp_bf16 = f32_to_bf16(expected);
            CHECK(read_tiled_bf16(f_bytes, ct, 0, c) == exp_bf16);
            CHECK(read_tiled_bf16(f_bytes, ct, MiniCfg::K_hc - 1U, c) == exp_bf16);
        }
    }

    // Final mix output_hc_down: [512, 32], 1/4 folded, K-sharded packed.
    {
        const GgufTensorSpec& spec = find_spec(fused_plan, "hyper_connection_mixer.input_mix_weight_down.weight");
        CHECK(spec.rows == MiniCfg::K_hc);
        CHECK(spec.cols == MiniCfg::hc_lowrank);
        CHECK(static_cast<bool>(spec.device_spec));
        std::vector<std::byte> bytes;
        spec.produce_pages(fused_set, 0, spec.cols, bytes);
        CHECK(bytes.size() == std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank * 2U);

        ttiom::ops::unpack_gr_down_inplace(
            bytes, ttiom::dense::kBf16TileBytes, MiniCfg::K_hc / 32U, MiniCfg::hc_lowrank / 32U, opts.dram_banks);
        const std::vector<float> orig = seq_vals(std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc);
        const std::uint32_t ct = MiniCfg::hc_lowrank / 32U;
        for (std::uint32_t r : {0U, 31U, 255U, MiniCfg::K_hc - 1U}) {
            for (std::uint32_t c : {0U, 15U, MiniCfg::hc_lowrank - 1U}) {
                const float exp = orig[(std::size_t{c} * MiniCfg::K_hc) + r] * 0.25f;
                CHECK(read_tiled_bf16(bytes, ct, r, c) == f32_to_bf16(exp));
            }
        }
    }

    // Layer and final up weights: [32, 512], BankLocalNMajor packed, no scale fold.
    for (const char* name :
         {"layers.0.attn_hyper_connection.input_mix_weight_up.weight",
          "layers.1.mlp_hyper_connection.input_mix_weight_up.weight",
          "hyper_connection_mixer.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(fused_plan, name);
        CHECK(spec.rows == MiniCfg::hc_lowrank);
        CHECK(spec.cols == MiniCfg::K_hc);
        CHECK(static_cast<bool>(spec.device_spec));
        std::vector<std::byte> bytes;
        spec.produce_pages(fused_set, 0, spec.cols, bytes);
        CHECK(bytes.size() == std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc * 2U);

        ttiom::ops::unpack_bank_local_nmajor_inplace(
            bytes, ttiom::dense::kBf16TileBytes, MiniCfg::hc_lowrank / 32U, MiniCfg::K_hc / 32U, opts.dram_banks);
        const std::vector<float> orig = seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank);
        const std::uint32_t ct = MiniCfg::K_hc / 32U;
        for (std::uint32_t r : {0U, 15U, MiniCfg::hc_lowrank - 1U}) {
            for (std::uint32_t c : {0U, 33U, MiniCfg::K_hc - 1U}) {
                const float exp = orig[(std::size_t{c} * MiniCfg::hc_lowrank) + r];
                CHECK(read_tiled_bf16(bytes, ct, r, c) == f32_to_bf16(exp));
            }
        }
    }

    // Non-GR weights and Drafter weights stay unfused.
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "lm_head.weight").device_spec));
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "layers.0.mlp.gate.weight").device_spec));
    const GgufUploadPlan drafter = qwen4_drafter_plan(fused_set, args, 2);
    CHECK_FALSE(static_cast<bool>(find_spec(drafter, "layers.2.attn_hyper_connection.down_inject.weight").device_spec));
    CHECK_FALSE(
        static_cast<bool>(find_spec(drafter, "mtp.hyper_connection_mixer.input_mix_weight_down.weight").device_spec));

    // DENSE-PLAN dtype hook: accepts BFLOAT16, rejects non-BFLOAT16 naming the tensor.
    int seen_gr_weights = 0;
    ttiom::models::qwen4::GgufPlanOptions hook_opts = opts;
    hook_opts.gr_dtype_for = [&](std::string_view) {
        ++seen_gr_weights;
        return ttnn::DataType::BFLOAT16;
    };
    (void)qwen4_gguf_plan(fused_set, args, false, hook_opts);
    // 2 layers * (2 down_inject + 2 up) + 1 final down + 1 final up = 10 GR weights.
    CHECK(seen_gr_weights == 10);

    ttiom::models::qwen4::GgufPlanOptions bfp8_opts = opts;
    bfp8_opts.gr_dtype_for = [](std::string_view) { return ttnn::DataType::BFLOAT8_B; };
    const GgufUploadPlan bfp8_gr_plan = qwen4_gguf_plan(fused_set, args, false, bfp8_opts);
    CHECK(
        find_spec(bfp8_gr_plan, "layers.0.attn_hyper_connection.down_inject.weight").dtype ==
        ttnn::DataType::BFLOAT8_B);
    CHECK(
        find_spec(bfp8_gr_plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight").dtype ==
        ttnn::DataType::BFLOAT8_B);

    ttiom::models::qwen4::GgufPlanOptions bad_opts = opts;
    bad_opts.gr_dtype_for = [](std::string_view) { return ttnn::DataType::BFLOAT4_B; };
    CHECK_THROWS_WITH_AS(
        (void)qwen4_gguf_plan(fused_set, args, false, bad_opts), doctest::Contains("BFLOAT16"), std::invalid_argument);
}

TEST_CASE("qwen4_drafter_plan: gr_fused in-place packing (layer down_inject, mtp hc_head, 1/4 fold, zero duplicates)") {
    const ScopedFile fused_file{temp_dir() / "test_qwen4_drafter_gr_fused_src.gguf"};
    const ScopedFile split_file{temp_dir() / "test_qwen4_drafter_gr_split_src.gguf"};

    MiniCfg fused_cfg;
    fused_cfg.fused = true;
    fused_cfg.add_nextn = true;
    write_mini_qwen4(fused_file.path, fused_cfg);

    MiniCfg split_cfg = fused_cfg;
    split_cfg.fused = false;
    write_mini_qwen4(split_file.path, split_cfg);

    const GgufSet fused_set(fused_file.path);
    const GgufSet split_set(split_file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(fused_set);

    const GgufUploadPlan unfused_plan = qwen4_drafter_plan(fused_set, args, 2);
    ttiom::models::qwen4::GgufPlanOptions opts;
    opts.gr_fused = true;
    opts.dram_banks = 8;
    const GgufUploadPlan fused_plan = qwen4_drafter_plan(fused_set, args, 2, opts);
    const GgufUploadPlan split_fused_plan = qwen4_drafter_plan(split_set, args, 2, opts);

    // Zero duplicate tensor entries: same count and unique internal names as unfused plan.
    CHECK(fused_plan.tensors.size() == unfused_plan.tensors.size());
    std::set<std::string> names;
    for (const auto& t : fused_plan.tensors) {
        CHECK(names.insert(t.internal_name).second);
    }

    // Drafter layer down_inject: 64 cols (2 tiles: 32 lowrank + 2 inject + 30 zeros), 1/4 folded, K-sharded packed.
    for (const char* name :
         {"layers.2.attn_hyper_connection.down_inject.weight", "layers.2.mlp_hyper_connection.down_inject.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& fs = find_spec(fused_plan, name);
        const GgufTensorSpec& ss = find_spec(split_fused_plan, name);
        CHECK(fs.rows == MiniCfg::K_hc);
        CHECK(fs.cols == 64U);
        CHECK(fs.dtype == ttnn::DataType::BFLOAT16);
        CHECK(static_cast<bool>(fs.device_spec));

        std::vector<std::byte> f_bytes, s_bytes;
        fs.produce_pages(fused_set, 0, fs.cols, f_bytes);
        ss.produce_pages(split_set, 0, ss.cols, s_bytes);
        CHECK(f_bytes.size() == std::size_t{MiniCfg::K_hc} * 64U * 2U);
        CHECK(f_bytes == s_bytes);

        ttiom::ops::unpack_gr_down_inplace(
            f_bytes, ttiom::dense::kBf16TileBytes, MiniCfg::K_hc / 32U, 64U / 32U, opts.dram_banks);
        const std::uint32_t ct = 64U / 32U;
        for (std::uint32_t c = 0; c < 64U; ++c) {
            const float expected =
                c < (MiniCfg::hc_lowrank + MiniCfg::hc_count) ? (static_cast<float>(c + 1U) * 0.25f) * 0.25f : 0.0f;
            const std::uint16_t exp_bf16 = f32_to_bf16(expected);
            CHECK(read_tiled_bf16(f_bytes, ct, 0, c) == exp_bf16);
            CHECK(read_tiled_bf16(f_bytes, ct, MiniCfg::K_hc - 1U, c) == exp_bf16);
        }
    }

    // Drafter hc_head down: [K_hc, hc_lowrank], 1/4 folded, K-sharded packed.
    {
        const GgufTensorSpec& spec = find_spec(fused_plan, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        CHECK(spec.rows == MiniCfg::K_hc);
        CHECK(spec.cols == MiniCfg::hc_lowrank);
        CHECK(spec.dtype == ttnn::DataType::BFLOAT16);
        CHECK(static_cast<bool>(spec.device_spec));
        std::vector<std::byte> bytes;
        spec.produce_pages(fused_set, 0, spec.cols, bytes);
        CHECK(bytes.size() == std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank * 2U);

        ttiom::ops::unpack_gr_down_inplace(
            bytes, ttiom::dense::kBf16TileBytes, MiniCfg::K_hc / 32U, MiniCfg::hc_lowrank / 32U, opts.dram_banks);
        const std::vector<float> orig = seq_vals(std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc, 3.0f);
        const std::uint32_t ct = MiniCfg::hc_lowrank / 32U;
        for (std::uint32_t r : {0U, 31U, 255U, MiniCfg::K_hc - 1U}) {
            for (std::uint32_t c : {0U, 15U, MiniCfg::hc_lowrank - 1U}) {
                const float exp = orig[(std::size_t{c} * MiniCfg::K_hc) + r] * 0.25f;
                CHECK(read_tiled_bf16(bytes, ct, r, c) == f32_to_bf16(exp));
            }
        }
    }

    // Drafter layer and hc_head up weights: [hc_lowrank, K_hc], BankLocalNMajor packed, no scale fold.
    for (const auto& [name, seed] : std::vector<std::pair<const char*, float>>{
             {"layers.2.attn_hyper_connection.input_mix_weight_up.weight", 0.0f},
             {"layers.2.mlp_hyper_connection.input_mix_weight_up.weight", 0.0f},
             {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", 4.0f}}) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(fused_plan, name);
        CHECK(spec.rows == MiniCfg::hc_lowrank);
        CHECK(spec.cols == MiniCfg::K_hc);
        CHECK(static_cast<bool>(spec.device_spec));
        std::vector<std::byte> bytes;
        spec.produce_pages(fused_set, 0, spec.cols, bytes);
        CHECK(bytes.size() == std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc * 2U);

        ttiom::ops::unpack_bank_local_nmajor_inplace(
            bytes, ttiom::dense::kBf16TileBytes, MiniCfg::hc_lowrank / 32U, MiniCfg::K_hc / 32U, opts.dram_banks);
        const std::vector<float> orig = seq_vals(std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank, seed);
        const std::uint32_t ct = MiniCfg::K_hc / 32U;
        for (std::uint32_t r : {0U, 15U, MiniCfg::hc_lowrank - 1U}) {
            for (std::uint32_t c : {0U, 33U, MiniCfg::K_hc - 1U}) {
                const float exp = orig[(std::size_t{c} * MiniCfg::hc_lowrank) + r];
                CHECK(read_tiled_bf16(bytes, ct, r, c) == f32_to_bf16(exp));
            }
        }
    }

    // Non-GR Drafter weights stay unfused.
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "mtp.fc_embedding.weight").device_spec));
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "mtp.fc_hidden.weight").device_spec));
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "layers.2.mlp.gate.weight").device_spec));
}

// Writes ~15 MiB synthetic GGUF (8–64 MiB budget: pack_qsa_proj_weights_inplace requires full K=2048, N=8192).
TEST_CASE("qwen4_gguf_plan: qsa_fused in-place BankLocalNMajor packing, RoPE permutation, zero pad, hook, Drafter") {
    constexpr std::uint32_t kHidden = 2048;
    constexpr std::uint32_t kHcCount = 1;
    constexpr std::uint32_t kHcLowrank = 32;
    constexpr std::uint32_t kKHc = kHidden * kHcCount;
    constexpr std::uint32_t kVocab = 32;
    constexpr std::uint32_t kExperts = 1;
    constexpr std::uint32_t kMoeInter = 32;
    constexpr std::uint32_t kSharedInter = 32;
    constexpr std::uint32_t kNh = 16;
    constexpr std::uint32_t kNkv = 2;
    constexpr std::uint32_t kHd = 256;
    constexpr std::uint32_t kRopeR = 64;
    constexpr std::uint32_t kIxNh = 4;
    constexpr std::uint32_t kIxNkv = 1;
    constexpr std::uint32_t kIxHd = 128;
    constexpr std::uint32_t kQRows = 2U * kNh * kHd;          // 8192
    constexpr std::uint32_t kKvRows = kNkv * kHd;             // 512
    constexpr std::uint32_t kIxQRows = kIxNh * kIxHd;         // 512
    constexpr std::uint32_t kIxKRows = kIxNkv * kIxHd;        // 128
    constexpr std::uint32_t kIxQkRows = kIxQRows + kIxKRows;  // 640
    constexpr std::uint32_t kBanks = 8;

    const ttiom::test::TempDir tmp;
    const fs::path gguf_path = tmp.path("qsa_fused_pack.gguf");
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.embedding_length", kHidden);
        w.add_u32("qwen4exp.hyper_connection.count", kHcCount);
        w.add_u32("qwen4exp.hyper_connection.low_rank", kHcLowrank);
        w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        w.add_u32("qwen4exp.vocab_size", kVocab);
        w.add_u32("qwen4exp.block_count", 2);
        w.add_u32("qwen4exp.nextn_predict_layers", 1);
        w.add_array_bool("qwen4exp.attention.recurrent_layers", {false, false});
        w.add_u32("qwen4exp.ssm.group_count", 16);
        w.add_u32("qwen4exp.ssm.time_step_rank", 32);
        w.add_u32("qwen4exp.ssm.state_size", 128);
        w.add_u32("qwen4exp.ssm.inner_size", 4096);
        w.add_u32("qwen4exp.ssm.conv_kernel", 4);
        w.add_u32("qwen4exp.attention.head_count", kNh);
        w.add_u32("qwen4exp.attention.head_count_kv", kNkv);
        w.add_u32("qwen4exp.attention.key_length", kHd);
        w.add_f32("qwen4exp.rope.freq_base", 1e7f);
        w.add_u32("qwen4exp.rope.dimension_count", kRopeR);
        w.add_u32("qwen4exp.attention.indexer.head_count", kIxNh);
        w.add_u32("qwen4exp.attention.indexer.key_length", kIxHd);
        w.add_array_i32("qwen4exp.attention.compress_ratios", {4, 4});
        w.add_u32("qwen4exp.attention.indexer.top_k", 2048);
        w.add_u32("qwen4exp.expert_count", kExperts);
        w.add_u32("qwen4exp.expert_used_count", 1);
        w.add_u32("qwen4exp.expert_feed_forward_length", kMoeInter);
        w.add_u32("qwen4exp.expert_shared_feed_forward_length", kSharedInter);

        w.add_sparse_tensor("token_embd.weight", Type::BF16, {kHidden, kVocab});
        w.add_sparse_tensor("output.weight", Type::BF16, {kHidden, kVocab});
        w.add_sparse_tensor("output_hc_norm.weight", Type::F32, {kKHc});
        w.add_sparse_tensor("output_hc_down.weight", Type::BF16, {kKHc, kHcLowrank});
        w.add_sparse_tensor("output_hc_up.weight", Type::BF16, {kHcLowrank, kKHc});

        for (std::uint32_t L = 0; L < 2U; ++L) {
            const std::string blk = "blk." + std::to_string(L) + ".";
            w.add_sparse_tensor(blk + "ffn_gate_exps.weight", Type::MXFP4, {kHidden, kMoeInter, kExperts});
            w.add_sparse_tensor(blk + "ffn_up_exps.weight", Type::MXFP4, {kHidden, kMoeInter, kExperts});
            w.add_sparse_tensor(blk + "ffn_down_exps.weight", Type::MXFP4, {kMoeInter, kHidden, kExperts});
            for (const char* tag : {"hc_attn", "hc_ffn"}) {
                w.add_sparse_tensor(blk + tag + "_norm.weight", Type::F32, {kKHc});
                w.add_sparse_tensor(blk + tag + "_down_inject.weight", Type::BF16, {kKHc, kHcLowrank + kHcCount});
                w.add_sparse_tensor(blk + tag + "_up.weight", Type::BF16, {kHcLowrank, kKHc});
            }
            w.add_sparse_tensor(blk + "ffn_gate_inp.weight", Type::BF16, {kHidden, kExperts});
            w.add_sparse_tensor(blk + "ffn_gate_inp_shexp.weight", Type::BF16, {kHidden, 1U});
            w.add_sparse_tensor(blk + "ffn_gate_shexp.weight", Type::BF16, {kHidden, kSharedInter});
            w.add_sparse_tensor(blk + "ffn_up_shexp.weight", Type::BF16, {kHidden, kSharedInter});
            w.add_sparse_tensor(blk + "ffn_down_shexp.weight", Type::BF16, {kSharedInter, kHidden});
            w.add_sparse_tensor(blk + "attn_output.weight", Type::BF16, {kNh * kHd, kHidden});
            w.add_sparse_tensor(blk + "attn_q_norm.weight", Type::F32, {kHd});
            w.add_sparse_tensor(blk + "attn_k_norm.weight", Type::F32, {kHd});
            w.add_sparse_tensor(blk + "indexer.q_norm.weight", Type::F32, {kIxHd});
            w.add_sparse_tensor(blk + "indexer.k_norm.weight", Type::F32, {kIxHd});

            if (L == 0U) {
                // Non-zero, row-distinct payloads for Backbone L0 QSA projections (MXFP4 q_proj keeps writes ~15 MiB).
                w.add_tensor(
                    blk + "attn_q.weight",
                    Type::MXFP4,
                    {kHidden, kQRows},
                    make_quant_payload(Type::MXFP4, kQRows, kHidden));
                w.add_tensor(
                    blk + "attn_k.weight",
                    Type::BF16,
                    {kHidden, kKvRows},
                    pack_bf16(seq_vals(std::size_t{kKvRows} * kHidden, 1.0f)));
                w.add_tensor(
                    blk + "attn_v.weight",
                    Type::BF16,
                    {kHidden, kKvRows},
                    pack_bf16(seq_vals(std::size_t{kKvRows} * kHidden, 2.0f)));
                w.add_tensor(
                    blk + "indexer.q_proj.weight",
                    Type::BF16,
                    {kHidden, kIxQRows},
                    pack_bf16(seq_vals(std::size_t{kIxQRows} * kHidden, 3.0f)));
                w.add_tensor(
                    blk + "indexer.k_proj.weight",
                    Type::BF16,
                    {kHidden, kIxKRows},
                    pack_bf16(seq_vals(std::size_t{kIxKRows} * kHidden, 4.0f)));
            } else {
                w.add_sparse_tensor(blk + "attn_q.weight", Type::BF16, {kHidden, kQRows});
                w.add_sparse_tensor(blk + "attn_k.weight", Type::BF16, {kHidden, kKvRows});
                w.add_sparse_tensor(blk + "attn_v.weight", Type::BF16, {kHidden, kKvRows});
                w.add_sparse_tensor(blk + "indexer.q_proj.weight", Type::BF16, {kHidden, kIxQRows});
                w.add_sparse_tensor(blk + "indexer.k_proj.weight", Type::BF16, {kHidden, kIxKRows});
                const std::string nextn = blk + "nextn.";
                w.add_sparse_tensor(nextn + "eh_proj.weight", Type::BF16, {2U * kHidden, kHidden});
                w.add_sparse_tensor(nextn + "enorm.weight", Type::F32, {kHidden});
                w.add_sparse_tensor(nextn + "hnorm.weight", Type::F32, {kKHc});
                w.add_sparse_tensor(nextn + "hc_head_norm.weight", Type::F32, {kKHc});
                w.add_sparse_tensor(nextn + "hc_head_down.weight", Type::BF16, {kKHc, kHcLowrank});
                w.add_sparse_tensor(nextn + "hc_head_up.weight", Type::BF16, {kHcLowrank, kKHc});
            }
        }
        w.write(gguf_path);
    }

    const GgufSet set(gguf_path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    const GgufUploadPlan unfused_plan = qwen4_gguf_plan(set, args, false);
    ttiom::models::qwen4::GgufPlanOptions opts;
    opts.qsa_fused = true;
    opts.dram_banks = kBanks;
    const GgufUploadPlan fused_plan = qwen4_gguf_plan(set, args, false, opts);
    for (const char* name :
         {"layers.0.self_attn.q_proj.weight",
          "layers.0.self_attn.k_proj.weight",
          "layers.0.self_attn.v_proj.weight",
          "layers.0.self_attn.indexer.index_qk_proj.weight"}) {
        CAPTURE(name);
        const auto& fused_layout = find_spec(fused_plan, name).plan.layout;
        CHECK(fused_layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(fused_layout.banks == kBanks);
        const auto& unfused_layout = find_spec(unfused_plan, name).plan.layout;
        const bool expected_unfused = std::string_view(name).ends_with("q_proj.weight")
                                          ? unfused_layout.kind == ttiom::dense::LayoutKind::Interleaved
                                          : unfused_layout.kind == ttiom::dense::LayoutKind::WidthSharded;
        CHECK(expected_unfused);
    }
    CHECK(find_spec(fused_plan, "layers.0.self_attn.k_proj.weight").plan.layout.padded_cols == kKvRows);

    // Zero duplicate tensor entries: same count and unique internal names as unfused plan.
    CHECK(fused_plan.tensors.size() == unfused_plan.tensors.size());
    std::set<std::string> names;
    for (const auto& t : fused_plan.tensors) {
        CHECK(names.insert(t.internal_name).second);
    }

    // All 4 Backbone QSA projection weights pack in place into BankLocalNMajor matching unfused pages after unpack.
    struct ExpectedProj {
        const char* name;
        std::uint32_t cols;
    };
    const std::array<ExpectedProj, 4> projs{{
        {"layers.0.self_attn.q_proj.weight", kQRows},
        {"layers.0.self_attn.k_proj.weight", kKvRows},
        {"layers.0.self_attn.v_proj.weight", kKvRows},
        {"layers.0.self_attn.indexer.index_qk_proj.weight", kIxQkRows},
    }};
    for (const auto& p : projs) {
        CAPTURE(p.name);
        const GgufTensorSpec& fs = find_spec(fused_plan, p.name);
        const GgufTensorSpec& us = find_spec(unfused_plan, p.name);
        CHECK(fs.rows == kHidden);
        CHECK(fs.cols == p.cols);
        CHECK(fs.dtype == ttnn::DataType::BFLOAT16);
        CHECK(static_cast<bool>(fs.device_spec));
        CHECK_FALSE(static_cast<bool>(us.device_spec));

        std::vector<std::byte> f_bytes, u_bytes;
        fs.produce_pages(set, 0, fs.cols, f_bytes);
        us.produce_pages(set, 0, us.cols, u_bytes);

        const std::uint32_t kt = kHidden / 32U;
        const std::uint32_t nt = p.cols / 32U;
        const std::uint32_t nt_per_bank = (nt + kBanks - 1U) / kBanks;
        const std::size_t expected_packed = std::size_t{kt} * kBanks * nt_per_bank * ttiom::dense::kBf16TileBytes;
        CHECK(f_bytes.size() == expected_packed);
        CHECK(u_bytes.size() == std::size_t{kt} * nt * ttiom::dense::kBf16TileBytes);

        // Verify unused padded bank slots on index_qk_proj (nt=20, nt_per_bank=3 -> banks 4..7 at nl=2) are zero.
        if (nt % kBanks != 0U) {
            const std::uint32_t rem = nt % kBanks;
            const std::size_t row_stride = std::size_t{kBanks} * kt;
            for (std::uint32_t b = rem; b < kBanks; ++b) {
                for (std::uint32_t k = 0; k < kt; ++k) {
                    const std::size_t tile_idx =
                        (std::size_t{nt_per_bank - 1U} * row_stride) + (std::size_t{b} * kt) + k;
                    const std::size_t off = tile_idx * ttiom::dense::kBf16TileBytes;
                    for (std::size_t byte = 0; byte < ttiom::dense::kBf16TileBytes; ++byte) {
                        REQUIRE(f_bytes[off + byte] == std::byte{0});
                    }
                }
            }
        }

        // Unpacking BankLocalNMajor reproduces the unfused RoPE-permuted pages bitwise on every valid tile.
        ttiom::ops::unpack_bank_local_nmajor_inplace(f_bytes, ttiom::dense::kBf16TileBytes, kt, nt, kBanks);
        CHECK(std::memcmp(f_bytes.data(), u_bytes.data(), u_bytes.size()) == 0);
        // Any trailing pad tiles past valid_tiles remain zero after unpack.
        for (std::size_t byte = u_bytes.size(); byte < f_bytes.size(); ++byte) {
            REQUIRE(f_bytes[byte] == std::byte{0});
        }
    }

    // o_proj and non-QSA weights stay unfused.
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "layers.0.self_attn.o_proj.weight").device_spec));
    CHECK_FALSE(static_cast<bool>(find_spec(fused_plan, "layers.0.mlp.gate.weight").device_spec));

    // Drafter plan forces qsa_fused=false even when options.qsa_fused=true.
    const GgufUploadPlan drafter_plan = qwen4_drafter_plan(set, args, 1, opts);
    for (const char* name :
         {"layers.1.self_attn.q_proj.weight",
          "layers.1.self_attn.k_proj.weight",
          "layers.1.self_attn.v_proj.weight",
          "layers.1.self_attn.indexer.index_qk_proj.weight"}) {
        CAPTURE(name);
        CHECK_FALSE(static_cast<bool>(find_spec(drafter_plan, name).device_spec));
    }

    // DENSE-PLAN qsa_dtype_for hook: not invoked when qsa_fused=false or in qwen4_drafter_plan; when qsa_fused=true
    // on Backbone, accepts BFLOAT16 and rejects non-BFLOAT16 naming the tensor.
    int unfused_hook_calls = 0;
    ttiom::models::qwen4::GgufPlanOptions unfused_hook_opts = opts;
    unfused_hook_opts.qsa_fused = false;
    unfused_hook_opts.qsa_dtype_for = [&](std::string_view) {
        ++unfused_hook_calls;
        return ttnn::DataType::BFLOAT8_B;
    };
    (void)qwen4_gguf_plan(set, args, false, unfused_hook_opts);
    CHECK(unfused_hook_calls == 0);

    int drafter_hook_calls = 0;
    ttiom::models::qwen4::GgufPlanOptions drafter_hook_opts = opts;
    drafter_hook_opts.qsa_fused = true;
    drafter_hook_opts.qsa_dtype_for = [&](std::string_view) {
        ++drafter_hook_calls;
        return ttnn::DataType::BFLOAT8_B;
    };
    (void)qwen4_drafter_plan(set, args, 1, drafter_hook_opts);
    CHECK(drafter_hook_calls == 0);

    int seen_qsa_weights = 0;
    ttiom::models::qwen4::GgufPlanOptions hook_opts = opts;
    hook_opts.qsa_dtype_for = [&](std::string_view) {
        ++seen_qsa_weights;
        return ttnn::DataType::BFLOAT16;
    };
    (void)qwen4_gguf_plan(set, args, false, hook_opts);
    CHECK(seen_qsa_weights == 4);

    ttiom::models::qwen4::GgufPlanOptions bfp8_qsa_opts = opts;
    bfp8_qsa_opts.qsa_dtype_for = [](std::string_view name) {
        return name.find("indexer") == std::string_view::npos ? ttnn::DataType::BFLOAT8_B : ttnn::DataType::BFLOAT16;
    };
    const GgufUploadPlan bfp8_qsa_plan = qwen4_gguf_plan(set, args, false, bfp8_qsa_opts);
    CHECK(find_spec(bfp8_qsa_plan, "layers.0.self_attn.q_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);
    CHECK(find_spec(bfp8_qsa_plan, "layers.0.self_attn.k_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);
    CHECK(find_spec(bfp8_qsa_plan, "layers.0.self_attn.v_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);
    CHECK(
        find_spec(bfp8_qsa_plan, "layers.0.self_attn.indexer.index_qk_proj.weight").dtype == ttnn::DataType::BFLOAT16);

    // Bfp8B fused QSA byte-exact check (reuses the same GGUF, zero extra disk writes):
    // independent FP32 RoPE -> tilize_kn_f32_to_bfp8 -> 1,088-byte pack_qsa_proj_weights_inplace.
    {
        const auto& q_spec = find_spec(bfp8_qsa_plan, "layers.0.self_attn.q_proj.weight");
        const auto& k_spec = find_spec(bfp8_qsa_plan, "layers.0.self_attn.k_proj.weight");
        const auto& v_spec = find_spec(bfp8_qsa_plan, "layers.0.self_attn.v_proj.weight");
        CHECK(q_spec.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(q_spec.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(q_spec.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        std::vector<std::byte> got_v, exp_v;
        v_spec.produce_pages(set, 0U, kKvRows, got_v);
        const auto v_st = set.find("blk.0.attn_v.weight");
        REQUIRE(v_st.has_value());
        ttiom::io::AlignedBuffer io_buf;
        const auto raw_v = set.read(
            ttiom::FileRange{.file = v_st->shard, .offset = v_st->info->offset, .size = v_st->info->size}, io_buf);
        std::vector<float> v_f32;
        ttiom::dense::dequantize_rows_to_f32(v_st->info->type, raw_v, kKvRows, kHidden, v_f32);
        ttiom::dense::tilize_kn_f32_to_bfp8(v_f32, kHidden, kKvRows, kKvRows, exp_v);
        const std::uint32_t kt = kHidden / 32U;
        const std::uint32_t kv_nt = kKvRows / 32U;
        exp_v.resize(std::size_t{kt} * 8U * ((kv_nt + 7U) / 8U) * ttiom::dense::kBfp8TileBytes, std::byte{0});
        ttiom::ops::pack_qsa_proj_weights_inplace(
            ttiom::ops::QsaProjKind::V, exp_v, ttiom::dense::kBfp8TileBytes, kHidden, kKvRows, 8U);
        CHECK(got_v == exp_v);

        std::vector<std::byte> got_k, exp_k;
        k_spec.produce_pages(set, 0U, kKvRows, got_k);
        const auto k_st = set.find("blk.0.attn_k.weight");
        REQUIRE(k_st.has_value());
        const auto raw_k = set.read(
            ttiom::FileRange{.file = k_st->shard, .offset = k_st->info->offset, .size = k_st->info->size}, io_buf);
        std::vector<float> k_f32;
        ttiom::dense::dequantize_rows_to_f32(k_st->info->type, raw_k, kKvRows, kHidden, k_f32);
        const std::uint32_t non_rot = kHd - kRopeR;
        const std::uint32_t half = kRopeR / 2U;
        std::vector<float> tmp_hd(std::size_t{kHd} * kHidden);
        for (std::uint32_t h = 0; h < kNkv; ++h) {
            float* base = k_f32.data() + (std::size_t{h} * kHd * kHidden);
            for (std::uint32_t j = 0; j < non_rot; ++j) {
                std::memcpy(
                    tmp_hd.data() + (std::size_t{j} * kHidden),
                    base + (std::size_t{kRopeR + j} * kHidden),
                    kHidden * sizeof(float));
            }
            for (std::uint32_t i = 0; i < half; ++i) {
                std::memcpy(
                    tmp_hd.data() + (std::size_t{non_rot + 2U * i} * kHidden),
                    base + (std::size_t{i} * kHidden),
                    kHidden * sizeof(float));
                std::memcpy(
                    tmp_hd.data() + (std::size_t{non_rot + 2U * i + 1U} * kHidden),
                    base + (std::size_t{i + half} * kHidden),
                    kHidden * sizeof(float));
            }
            std::memcpy(base, tmp_hd.data(), tmp_hd.size() * sizeof(float));
        }
        ttiom::dense::tilize_kn_f32_to_bfp8(k_f32, kHidden, kKvRows, kKvRows, exp_k);
        exp_k.resize(std::size_t{kt} * 8U * ((kv_nt + 7U) / 8U) * ttiom::dense::kBfp8TileBytes, std::byte{0});
        ttiom::ops::pack_qsa_proj_weights_inplace(
            ttiom::ops::QsaProjKind::K, exp_k, ttiom::dense::kBfp8TileBytes, kHidden, kKvRows, 8U);
        CHECK(got_k == exp_k);
    }

    // Indexer is protected: requesting BFLOAT8_B on indexer.index_qk_proj must throw.
    ttiom::models::qwen4::GgufPlanOptions bad_indexer_opts = opts;
    bad_indexer_opts.qsa_dtype_for = [](std::string_view) { return ttnn::DataType::BFLOAT8_B; };
    CHECK_THROWS_WITH_AS(
        (void)qwen4_gguf_plan(set, args, false, bad_indexer_opts),
        doctest::Contains("protected"),
        std::invalid_argument);

    ttiom::models::qwen4::GgufPlanOptions bad_opts = opts;
    bad_opts.qsa_dtype_for = [](std::string_view) { return ttnn::DataType::BFLOAT4_B; };
    CHECK_THROWS_WITH_AS(
        (void)qwen4_gguf_plan(set, args, false, bad_opts), doctest::Contains("BFLOAT16"), std::invalid_argument);
}

// MTP-LOAD on Unsloth's files (TTIOM_QWEN4_UNSLOTH_DIR): the UD-Q4_K_XL main GGUF's Drafter layer (blk.40.*, Q5_K
// experts) and the MTP-only Q8_0 file, through --model and as a --drafter file.
TEST_SUITE("model") {
    TEST_CASE(
        "Unsloth: the UD-Q4_K_XL Drafter layer and the MTP-only file open, form bfp8_b, the same plan both ways") {
        const std::filesystem::path dir = ttiom::test::require_path("TTIOM_QWEN4_UNSLOTH_DIR");
        const std::filesystem::path ud = dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
        const std::filesystem::path mtp_path = dir / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf";

        const GgufSet model(ud);
        REQUIRE(model.drafter_layer() == 40);
        CHECK(model.layers() == 40);
        CHECK(ttiom::DrafterExperts::form_of(model).mode == ttiom::moe::DeviceMode::bfp8_b);
        const Qwen4Args args = Qwen4Args::from_gguf(model);
        const GgufUploadPlan through_model = qwen4_drafter_plan(model, args, 40);

        const GgufSet as_drafter(ud, GgufSet::Contents::drafter);
        REQUIRE(as_drafter.drafter_layer() == 40);
        ttiom::engine::check_drafter_keys(model, as_drafter);
        const GgufUploadPlan through_drafter = qwen4_drafter_plan(as_drafter, args, 40);
        REQUIRE(through_drafter.tensors.size() == through_model.tensors.size());
        CHECK(through_drafter.top == through_model.top);
        std::vector<std::byte> want, got;
        for (std::size_t i = 0; i < through_model.tensors.size(); ++i) {
            const GgufTensorSpec& a = through_model.tensors[i];
            const GgufTensorSpec& b = through_drafter.tensors[i];
            CAPTURE(a.internal_name);
            CHECK(b.internal_name == a.internal_name);
            a.produce_pages(model, 0, a.cols, want);
            b.produce_pages(as_drafter, 0, b.cols, got);
            CHECK(got == want);
        }

        const GgufSet mtp(mtp_path, GgufSet::Contents::drafter);
        REQUIRE(mtp.drafter_layer() == 40);
        CHECK(ttiom::DrafterExperts::form_of(mtp).mode == ttiom::moe::DeviceMode::bfp8_b);
        ttiom::engine::check_drafter_keys(model, mtp);  // its keys are the Model's (the MTP-only layout has no ple.*)
        const GgufUploadPlan through_mtp = qwen4_drafter_plan(mtp, args, 40);
        REQUIRE(through_mtp.tensors.size() == through_model.tensors.size());
        for (const GgufTensorSpec& t : through_mtp.tensors) {
            CAPTURE(t.internal_name);
            CHECK(t.internal_name != "lm_head.weight");
            t.produce_pages(mtp, 0, t.cols, got);
            CHECK_FALSE(got.empty());
        }
    }
}

TEST_CASE("qwen4_gguf_plan: resolved plans for split/fused sources, tied output, head shortlist and policy fallback") {
    const ScopedFile fused_file{temp_dir() / "test_qwen4_plan_fused.gguf"};
    const ScopedFile split_file{temp_dir() / "test_qwen4_plan_split.gguf"};
    const ScopedFile tied_file{temp_dir() / "test_qwen4_plan_tied.gguf"};

    MiniCfg fused_cfg;
    fused_cfg.add_nextn = true;
    write_mini_qwen4(fused_file.path, fused_cfg);
    MiniCfg split_cfg;
    split_cfg.fused = false;
    write_mini_qwen4(split_file.path, split_cfg);

    const GgufSet fused_set(fused_file.path);
    const GgufSet split_set(split_file.path);
    const Qwen4Args fused_args = Qwen4Args::from_gguf(fused_set);
    const Qwen4Args split_args = Qwen4Args::from_gguf(split_set);

    const auto check_default_plans = [&](const GgufUploadPlan& plan) {
        for (const GgufTensorSpec& spec : plan.tensors) {
            CAPTURE(spec.internal_name);
            REQUIRE(spec.plan.resolved);
            CHECK(spec.plan.internal_name == spec.internal_name);
            CHECK(spec.plan.storage == spec.dtype);
            CHECK(spec.plan.role == ttiom::dense::MatrixRole::Backbone);
            CHECK(spec.plan.fallback_reason.empty());
            ttiom::dense::validate_matrix_plan(spec.plan);
            // Interleaved and width-sharded plans keep the spec's logical rows; fused GR down is the only one whose
            // spec.cols is already padded.
            CHECK(spec.plan.rows == spec.rows);
            if (spec.plan.layout.kind != ttiom::dense::LayoutKind::FusedGrDown) {
                CHECK(spec.plan.cols == spec.cols);
            }
        }
        const auto& head = find_spec(plan, "lm_head.weight").plan;
        CHECK(head.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(head.family == "lm_head");
        CHECK(head.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(head.layout.banks == 8U);
        CHECK(head.layout.readers == 2U);
        CHECK(head.layout.chunks == 7U);
        CHECK(head.layout.chunk_tiles == 16U);
        CHECK(head.layout.padded_cols == 7U * 16U * 32U);
        CHECK(head.fidelity == ttiom::dense::Fidelity::HiFi4);

        const auto& qkv = find_spec(plan, "layers.0.linear_attn.in_proj_qkv.weight").plan;
        CHECK(qkv.family == "gdn_qkv");
        CHECK(qkv.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(qkv.layout.chunk_tiles == 16U);
        CHECK(qkv.layout.padded_cols == 512U);
        CHECK(
            find_spec(plan, "layers.0.linear_attn.in_proj_z.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            find_spec(plan, "layers.0.linear_attn.in_proj_b.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::Interleaved);
        CHECK(
            find_spec(plan, "layers.0.linear_attn.out_proj.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            find_spec(plan, "layers.1.self_attn.q_proj.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::Interleaved);
        CHECK(
            find_spec(plan, "layers.1.self_attn.k_proj.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            find_spec(plan, "layers.1.self_attn.o_proj.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            find_spec(plan, "layers.1.self_attn.indexer.index_qk_proj.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan.family == "shared");
        CHECK(
            find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(find_spec(plan, "layers.0.mlp.gate.weight").plan.family == "router");
        CHECK(find_spec(plan, "layers.0.mlp.gate.weight").plan.layout.kind == ttiom::dense::LayoutKind::Interleaved);
        // Unfused GR down_inject and final down are width-sharded (readers=1); up stays interleaved.
        CHECK(find_spec(plan, "layers.0.attn_hyper_connection.down_inject.weight").plan.family == "gr_hc");
        CHECK(
            find_spec(plan, "layers.0.attn_hyper_connection.down_inject.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            find_spec(plan, "hyper_connection_mixer.input_mix_weight_down.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            find_spec(plan, "hyper_connection_mixer.input_mix_weight_up.weight").plan.layout.kind ==
            ttiom::dense::LayoutKind::Interleaved);
        CHECK(find_spec(plan, "layers.0.linear_attn.conv1d.weight").plan.family == "conv");
        CHECK(find_spec(plan, "layers.0.linear_attn.A_log").plan.family == "gdn_ab");
        CHECK(find_spec(plan, "layers.0.attn_hyper_connection.hc_norm.weight").plan.family == "norm");
    };

    const GgufUploadPlan fused_plan = qwen4_gguf_plan(fused_set, fused_args, false);
    const GgufUploadPlan split_plan = qwen4_gguf_plan(split_set, split_args, false);
    check_default_plans(fused_plan);
    check_default_plans(split_plan);

    // Fused and split sources describe the same plans except GR down_inject's fused layout.
    for (const GgufTensorSpec& fs : fused_plan.tensors) {
        const GgufTensorSpec& ss = find_spec(split_plan, fs.internal_name);
        CAPTURE(fs.internal_name);
        CHECK(fs.plan.logical == ss.plan.logical);
        CHECK(fs.plan.storage == ss.plan.storage);
        CHECK(fs.plan.layout.kind == ss.plan.layout.kind);
        const bool plain = fs.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded ||
                           fs.plan.layout.kind == ttiom::dense::LayoutKind::Interleaved;
        CHECK(plain);
    }

    // gr_fused: FusedGrDown down_inject/final down, BankOrder up; producers' fixed outputs agree with padded bytes.
    {
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        const GgufUploadPlan plan = qwen4_gguf_plan(fused_set, fused_args, false, opts);
        const auto& di = find_spec(plan, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK(di.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown);
        CHECK(di.plan.rows == MiniCfg::K_hc);
        CHECK(di.plan.cols == MiniCfg::hc_lowrank + MiniCfg::hc_count);  // logical L + S before padding
        CHECK(di.plan.layout.padded_cols == 64U);
        CHECK(di.plan.padded_bytes == std::size_t{MiniCfg::K_hc} * 64U * 2U);
        std::vector<std::byte> di_bytes;
        di.produce_pages(fused_set, 0, di.cols, di_bytes);
        CHECK(di_bytes.size() == di.plan.padded_bytes);

        const auto& fd = find_spec(plan, "hyper_connection_mixer.input_mix_weight_down.weight");
        CHECK(fd.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown);
        CHECK(fd.plan.layout.padded_cols == MiniCfg::hc_lowrank);
        CHECK(fd.plan.padded_bytes == std::size_t{MiniCfg::K_hc} * MiniCfg::hc_lowrank * 2U);

        const auto& up = find_spec(plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight");
        CHECK(up.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(up.plan.layout.banks == opts.dram_banks);
        CHECK(up.plan.layout.padded_cols == MiniCfg::K_hc);
        CHECK(up.plan.padded_bytes == std::size_t{MiniCfg::hc_lowrank} * MiniCfg::K_hc * 2U);
        std::vector<std::byte> up_bytes;
        up.produce_pages(fused_set, 0, up.cols, up_bytes);
        CHECK(up_bytes.size() == up.plan.padded_bytes);
        ttiom::dense::validate_matrix_plan(up.plan);
    }

    // Head shortlist: storage and logical format stay separate; fidelity follows the shortlist dtype.
    for (const auto& [head_dtype, logical, fidelity, page] :
         {std::tuple{
              ttnn::DataType::BFLOAT8_B,
              ttiom::dense::LogicalFormat::Bfp8B,
              ttiom::dense::Fidelity::HiFi2,
              std::size_t{1088}},
          std::tuple{
              ttnn::DataType::BFLOAT4_B,
              ttiom::dense::LogicalFormat::Bfp4B,
              ttiom::dense::Fidelity::LoFi,
              std::size_t{576}}}) {
        CAPTURE(head_dtype);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.head_dtype = head_dtype;
        const GgufUploadPlan plan = qwen4_gguf_plan(fused_set, fused_args, false, opts);
        const auto& head = find_spec(plan, "lm_head.weight");
        CHECK(head.dtype == head_dtype);
        CHECK(head.plan.storage == head_dtype);
        CHECK(head.plan.logical == logical);
        CHECK(head.plan.fidelity == fidelity);
        CHECK(head.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(head.plan.layout.chunks == 7U);
        CHECK(head.plan.padded_bytes == std::size_t{8U} * 7U * 16U * page);
    }

    // Policy requests without producers record their fallback reasons and keep today's effective plan.
    {
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.policy =
            ttiom::dense::parse_dense_policy(true, true, true, true, "qsa_k,shared,gr_hc,gdn_z,lm_head", "gdn_z=hifi2");
        const GgufUploadPlan plan = qwen4_gguf_plan(fused_set, fused_args, false, opts);
        const auto& head = find_spec(plan, "lm_head.weight").plan;
        CHECK(head.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(head.storage == ttnn::DataType::BFLOAT8_B);
        CHECK(head.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(head.fallback_reason.find("qwen4.dense_stream") != std::string::npos);
        CHECK(head.fallback_reason.find("qwen4.dense_reordered") != std::string::npos);
        CHECK(head.fallback_reason.find("qwen4.dense_lossy") == std::string::npos);

        const auto& q = find_spec(plan, "layers.1.self_attn.q_proj.weight").plan;
        CHECK(q.fallback_reason.find("qwen4.dense_stream") != std::string::npos);
        CHECK(q.fallback_reason.find("qwen4.dense_lossy") == std::string::npos);

        const auto& k = find_spec(plan, "layers.1.self_attn.k_proj.weight").plan;
        CHECK(k.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(k.fallback_reason.find("qwen4.dense_lossy") == std::string::npos);

        const auto& shared = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan;
        CHECK(shared.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(shared.storage == ttnn::DataType::BFLOAT8_B);
        CHECK(shared.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(shared.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(shared.fallback_reason.find("qwen4.dense_lossy") == std::string::npos);
        CHECK(shared.fallback_reason.find("qwen4.dense_reordered") != std::string::npos);

        const auto& router = find_spec(plan, "layers.0.mlp.gate.weight").plan;
        CHECK(router.fallback_reason.empty());
        CHECK(find_spec(plan, "layers.0.attn_hyper_connection.hc_norm.weight").plan.fallback_reason.empty());

        // Fused GR up is already BankOrder: dense_stream is satisfied, lossy resolves Bfp8B, reordered falls back.
        ttiom::models::qwen4::GgufPlanOptions fused_opts = opts;
        fused_opts.gr_fused = true;
        const GgufUploadPlan fused_res = qwen4_gguf_plan(fused_set, fused_args, false, fused_opts);
        const auto& up = find_spec(fused_res, "layers.0.attn_hyper_connection.input_mix_weight_up.weight").plan;
        CHECK(up.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(up.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(up.fallback_reason.find("qwen4.dense_stream") == std::string::npos);
        CHECK(up.fallback_reason.find("qwen4.dense_reordered") != std::string::npos);
        CHECK(up.fallback_reason.find("qwen4.dense_lossy") == std::string::npos);

        // dense_stream records no reason for an existing bank-order matrix or a non-whole-tile matrix, and one for
        // a whole-tile matrix whose effective layout is not bank-order.
        ttiom::models::qwen4::GgufPlanOptions stream_only = fused_opts;
        stream_only.policy = ttiom::dense::parse_dense_policy(true, false, false, false, "", "");
        const GgufUploadPlan streamed = qwen4_gguf_plan(fused_set, fused_args, false, stream_only);
        CHECK(find_spec(streamed, "layers.0.attn_hyper_connection.input_mix_weight_up.weight")
                  .plan.fallback_reason.empty());
        CHECK(find_spec(streamed, "layers.0.attn_hyper_connection.hc_norm.weight").plan.fallback_reason.empty());
        CHECK(
            find_spec(streamed, "lm_head.weight").plan.fallback_reason.find("qwen4.dense_stream") != std::string::npos);
    }

    // Tied output uses token_embd.weight: a Q8_0 output.weight requests Q8 codes, the BF16 tied embedding does not.
    {
        MiniCfg untied;
        untied.linear_type = Type::Q8_0;
        write_mini_qwen4(fused_file.path, untied);
        MiniCfg tied = untied;
        tied.tied_head = true;
        write_mini_qwen4(tied_file.path, tied);
        const GgufSet untied_set(fused_file.path);
        const GgufSet tied_set(tied_file.path);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.policy = ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
        const GgufUploadPlan untied_plan = qwen4_gguf_plan(untied_set, Qwen4Args::from_gguf(untied_set), false, opts);
        const GgufUploadPlan tied_plan = qwen4_gguf_plan(tied_set, Qwen4Args::from_gguf(tied_set), false, opts);
        const auto& untied_head = find_spec(untied_plan, "lm_head.weight").plan;
        CHECK(untied_head.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(untied_head.storage == ttnn::DataType::BFLOAT8_B);
        CHECK(untied_head.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(untied_head.layout.chunks == 7U);
        CHECK(untied_head.fallback_reason.empty());
        const auto& tied_head = find_spec(tied_plan, "lm_head.weight").plan;
        CHECK(tied_head.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(tied_head.fallback_reason.find("qwen4.dense_q8_codes") == std::string::npos);
        // Shared Expert gate_proj is wired and selects Q8Code when Q8_0.
        const auto& shared_gate = find_spec(tied_plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan;
        CHECK(shared_gate.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(shared_gate.storage == ttnn::DataType::BFLOAT8_B);
        CHECK(shared_gate.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(shared_gate.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(shared_gate.fallback_reason.empty());
        // Protected shared_expert_gate scalar stays BF16 with no Q8 fallback.
        const auto& shared_scalar = find_spec(tied_plan, "layers.0.mlp.shared_expert_gate.weight").plan;
        CHECK(shared_scalar.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(shared_scalar.fallback_reason.empty());
    }

    // AUTO-BFP8 applies only to eligible pre-quantized source types and families, never protected precisions.
    {
        MiniCfg q6;
        q6.linear_type = Type::Q6_K;
        write_mini_qwen4(fused_file.path, q6);
        const GgufSet set(fused_file.path);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan plan = qwen4_gguf_plan(set, Qwen4Args::from_gguf(set), false, opts);
        const auto& shared_gate = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        CHECK(shared_gate.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(shared_gate.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(shared_gate.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(shared_gate.plan.fallback_reason.empty());
        const auto& router = find_spec(plan, "layers.0.mlp.gate.weight");
        CHECK(router.dtype == ttnn::DataType::BFLOAT16);
        CHECK(router.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(router.plan.fallback_reason.empty());
        const auto& shared_down = find_spec(plan, "layers.0.mlp.shared_expert.down_proj.weight");
        CHECK(shared_down.dtype == ttnn::DataType::BFLOAT16);
        CHECK(shared_down.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(shared_down.plan.fallback_reason.empty());
        const auto& head = find_spec(plan, "lm_head.weight");
        CHECK(head.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(head.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(head.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(head.plan.fallback_reason.empty());
    }

    // GR/router fidelity follows the stage precision.
    {
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        opts.precision = ttiom::models::qwen4::Precision{};
        const GgufUploadPlan plan = qwen4_gguf_plan(fused_set, fused_args, false, opts);
        CHECK(
            find_spec(plan, "layers.0.attn_hyper_connection.down_inject.weight").plan.fidelity ==
            ttiom::dense::Fidelity::HiFi2);
        CHECK(find_spec(plan, "layers.0.mlp.gate.weight").plan.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(
            find_spec(plan, "layers.0.linear_attn.in_proj_qkv.weight").plan.fidelity == ttiom::dense::Fidelity::HiFi4);
    }
}

TEST_CASE("qwen4_drafter_plan: resolved plans for a layer subset and a separate MTP GGUF source") {
    const ScopedFile full_file{temp_dir() / "test_qwen4_plan_drafter_full.gguf"};
    const ScopedFile mtp_file{temp_dir() / "test_qwen4_plan_drafter_mtp.gguf"};
    MiniCfg full_cfg;
    full_cfg.add_nextn = true;
    write_mini_qwen4(full_file.path, full_cfg);
    MiniCfg mtp_cfg = full_cfg;
    mtp_cfg.drafter_only = true;
    mtp_cfg.linear_type = Type::Q6_K;
    write_mini_qwen4(mtp_file.path, mtp_cfg);

    const GgufSet model(full_file.path);
    const GgufSet mtp(mtp_file.path, GgufSet::Contents::drafter);
    const Qwen4Args args = Qwen4Args::from_gguf(model);
    const GgufUploadPlan backbone = qwen4_gguf_plan(model, args, false);
    for (const GgufTensorSpec& spec : backbone.tensors) {
        CAPTURE(spec.internal_name);
        CHECK(spec.plan.role == ttiom::dense::MatrixRole::Backbone);
        if (spec.layer >= 0) {
            CHECK(spec.layer < args.num_hidden_layers);
        }
    }

    const GgufUploadPlan from_model = qwen4_drafter_plan(model, args, 2);
    const GgufUploadPlan from_mtp = qwen4_drafter_plan(mtp, args, 2);
    REQUIRE(from_mtp.tensors.size() == from_model.tensors.size());
    for (std::size_t i = 0; i < from_model.tensors.size(); ++i) {
        const GgufTensorSpec& a = from_model.tensors[i];
        const GgufTensorSpec& b = from_mtp.tensors[i];
        CAPTURE(b.internal_name);
        CHECK(a.plan.resolved);
        CHECK(b.plan.resolved);
        CHECK(a.plan.role == ttiom::dense::MatrixRole::Drafter);
        CHECK(b.plan.role == ttiom::dense::MatrixRole::Drafter);
        ttiom::dense::validate_matrix_plan(a.plan);
        ttiom::dense::validate_matrix_plan(b.plan);
        CHECK(a.plan.logical == b.plan.logical);
        CHECK(a.plan.layout.kind == b.plan.layout.kind);
        CHECK(a.plan.layout.padded_rows == b.plan.layout.padded_rows);
        CHECK(a.plan.layout.padded_cols == b.plan.layout.padded_cols);
        CHECK(a.plan.layout.chunks == b.plan.layout.chunks);
        CHECK(a.plan.layout.chunk_tiles == b.plan.layout.chunk_tiles);
        CHECK(a.plan.fidelity == b.plan.fidelity);
        if (b.layer >= 0) {
            CHECK(b.layer == 2);
        }
    }
    CHECK_THROWS(find_spec(from_model, "lm_head.weight"));
    CHECK(
        find_spec(from_model, "layers.2.self_attn.q_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);
    CHECK(
        find_spec(from_model, "layers.2.self_attn.k_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(
        find_spec(from_model, "layers.2.attn_hyper_connection.down_inject.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(find_spec(from_model, "mtp.fc_embedding.weight").plan.family == "mtp");
    CHECK(find_spec(from_model, "mtp.fc_embedding.weight").plan.layout.kind == ttiom::dense::LayoutKind::Interleaved);
    CHECK(
        find_spec(from_model, "mtp.hyper_connection_mixer.input_mix_weight_down.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(
        find_spec(from_model, "mtp.hyper_connection_mixer.input_mix_weight_up.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);

    // The separate MTP source's Q6_K shared gate/up selects Bfp8B; the BF16 model source stays Bf16.
    ttiom::models::qwen4::GgufPlanOptions opts;
    opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
    const GgufUploadPlan model_opt = qwen4_drafter_plan(model, args, 2, opts);
    const GgufUploadPlan mtp_opt = qwen4_drafter_plan(mtp, args, 2, opts);
    const auto& model_gate = find_spec(model_opt, "layers.2.mlp.shared_expert.gate_proj.weight");
    CHECK(model_gate.dtype == ttnn::DataType::BFLOAT16);
    CHECK(model_gate.plan.logical == ttiom::dense::LogicalFormat::Bf16);
    CHECK(model_gate.plan.fallback_reason.empty());
    const auto& mtp_gate = find_spec(mtp_opt, "layers.2.mlp.shared_expert.gate_proj.weight");
    CHECK(mtp_gate.dtype == ttnn::DataType::BFLOAT8_B);
    CHECK(mtp_gate.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
    CHECK(mtp_gate.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
    CHECK(mtp_gate.plan.fallback_reason.empty());

    // GR fused Drafter layouts.
    ttiom::models::qwen4::GgufPlanOptions fused_opts;
    fused_opts.gr_fused = true;
    fused_opts.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan fused = qwen4_drafter_plan(model, args, 2, fused_opts);
    CHECK(
        find_spec(fused, "layers.2.attn_hyper_connection.down_inject.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::FusedGrDown);
    CHECK(
        find_spec(fused, "mtp.hyper_connection_mixer.input_mix_weight_down.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::FusedGrDown);
    CHECK(
        find_spec(fused, "mtp.hyper_connection_mixer.input_mix_weight_up.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::BankOrder);
}

TEST_CASE("qwen4_gguf_plan: invalid plan options are rejected before producers run") {
    const ScopedFile file{temp_dir() / "test_qwen4_plan_invalid.gguf"};
    MiniCfg cfg;
    write_mini_qwen4(file.path, cfg);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    ttiom::models::qwen4::GgufPlanOptions bad_head;
    bad_head.head_dtype = ttnn::DataType::INT32;
    CHECK_THROWS_WITH_AS(
        (void)qwen4_gguf_plan(set, args, false, bad_head), doctest::Contains("head_dtype"), std::invalid_argument);

    ttiom::models::qwen4::GgufPlanOptions bad_gr;
    bad_gr.gr_fused = true;
    bad_gr.gr_dtype_for = [](std::string_view) { return ttnn::DataType::BFLOAT4_B; };
    CHECK_THROWS_AS((void)qwen4_gguf_plan(set, args, false, bad_gr), std::invalid_argument);

    const auto ignored = ttiom::dense::parse_dense_policy(false, true, false, false, "", "");
    CHECK_FALSE(ignored.stream);
    CHECK_FALSE(ignored.reordered);
    CHECK_THROWS_AS(
        ttiom::dense::parse_dense_policy(false, false, false, false, "gdn_z", "qsa_k=hifi2"), std::invalid_argument);
}

namespace {

// Writes a compact 2-layer + Drafter MXFP4 GGUF at Qwen4's exact mixer shapes (hidden=2048, qkv=8192, v=4096,
// nh*hd=4096) so dense_stream_table.hpp lookups match on host.
void write_mixer_shape_qwen4(const fs::path& path) {
    constexpr std::uint32_t hidden = 2048;
    constexpr std::uint32_t hc_count = 1;
    constexpr std::uint32_t hc_lowrank = 32;
    constexpr std::uint32_t K_hc = hidden * hc_count;
    constexpr std::uint32_t vocab = 32;
    constexpr std::uint32_t experts = 2;
    constexpr std::uint32_t moe_inter = 32;
    constexpr std::uint32_t shared_inter = 32;
    constexpr std::uint32_t nk = 16;
    constexpr std::uint32_t nv = 32;
    constexpr std::uint32_t kd = 128;
    constexpr std::uint32_t vd = 128;
    constexpr std::uint32_t k_dim = nk * kd;
    constexpr std::uint32_t v_dim = nv * vd;
    constexpr std::uint32_t qkv_dim = 2U * k_dim + v_dim;
    constexpr std::uint32_t conv_t = 4;
    constexpr std::uint32_t nh = 16;
    constexpr std::uint32_t nkv = 2;
    constexpr std::uint32_t hd = 256;
    constexpr std::uint32_t rope_r = 64;
    constexpr std::uint32_t ix_nh = 4;
    constexpr std::uint32_t ix_hd = 128;

    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.embedding_length", hidden);
    w.add_u32("qwen4exp.hyper_connection.count", hc_count);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lowrank);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen4exp.vocab_size", vocab);
    w.add_u32("qwen4exp.block_count", 3U);
    w.add_u32("qwen4exp.nextn_predict_layers", 1U);
    w.add_array_bool("qwen4exp.attention.recurrent_layers", {true, false, true});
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
    w.add_array_i32("qwen4exp.attention.compress_ratios", {0, 4, 0});
    w.add_u32("qwen4exp.attention.indexer.top_k", 32);
    w.add_u32("qwen4exp.expert_count", experts);
    w.add_u32("qwen4exp.expert_used_count", 2);
    w.add_u32("qwen4exp.expert_feed_forward_length", moe_inter);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", shared_inter);

    const auto add_mxfp4 = [&](std::string name, std::uint32_t K, std::uint32_t N) {
        w.add_tensor(std::move(name), Type::MXFP4, {K, N}, make_quant_payload(Type::MXFP4, N, K));
    };

    add_mxfp4("token_embd.weight", hidden, vocab);
    add_mxfp4("output.weight", hidden, vocab);
    w.add_tensor("output_hc_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("output_hc_down.weight", K_hc, hc_lowrank);
    add_mxfp4("output_hc_up.weight", hc_lowrank, K_hc);

    for (std::uint32_t L = 0; L < 3U; ++L) {
        const std::string blk = "blk." + std::to_string(L) + ".";
        w.add_tensor(blk + "ffn_gate_exps.weight", Type::MXFP4, {hidden, moe_inter, experts});
        w.add_tensor(blk + "ffn_up_exps.weight", Type::MXFP4, {hidden, moe_inter, experts});
        w.add_tensor(blk + "ffn_down_exps.weight", Type::MXFP4, {moe_inter, hidden, experts});
        for (const char* tag : {"hc_attn", "hc_ffn"}) {
            w.add_tensor(blk + tag + "_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 2.0f)));
            add_mxfp4(blk + tag + "_down_inject.weight", K_hc, hc_lowrank + hc_count);
            add_mxfp4(blk + tag + "_up.weight", hc_lowrank, K_hc);
        }
        add_mxfp4(blk + "ffn_gate_inp.weight", hidden, experts);
        w.add_tensor(blk + "ffn_gate_inp_shexp.weight", Type::F32, {hidden}, pack_f32(seq_vals(hidden)));
        add_mxfp4(blk + "ffn_gate_shexp.weight", hidden, shared_inter);
        add_mxfp4(blk + "ffn_up_shexp.weight", hidden, shared_inter);
        add_mxfp4(blk + "ffn_down_shexp.weight", shared_inter, hidden);
        if (L == 0U) {
            add_mxfp4(blk + "attn_qkv.weight", hidden, qkv_dim);
            add_mxfp4(blk + "attn_gate.weight", hidden, v_dim);
            w.add_tensor(
                blk + "ssm_conv1d.weight",
                Type::F32,
                {conv_t, qkv_dim},
                pack_f32(seq_vals(std::size_t{conv_t} * qkv_dim)));
            w.add_tensor(blk + "ssm_dt.bias", Type::F32, {nv}, pack_f32(seq_vals(nv)));
            w.add_tensor(blk + "ssm_a", Type::F32, {nv}, pack_f32(std::vector<float>(nv, -1.0f)));
            add_mxfp4(blk + "ssm_beta.weight", hidden, nv);
            add_mxfp4(blk + "ssm_alpha.weight", hidden, nv);
            w.add_tensor(blk + "ssm_norm.weight", Type::F32, {vd}, pack_f32(seq_vals(vd)));
            add_mxfp4(blk + "ssm_out.weight", v_dim, hidden);
        } else {
            add_mxfp4(blk + "attn_q.weight", hidden, 2U * nh * hd);
            add_mxfp4(blk + "attn_k.weight", hidden, nkv * hd);
            add_mxfp4(blk + "attn_v.weight", hidden, nkv * hd);
            add_mxfp4(blk + "attn_output.weight", nh * hd, hidden);
            w.add_tensor(blk + "attn_q_norm.weight", Type::F32, {hd}, pack_f32(seq_vals(hd)));
            w.add_tensor(blk + "attn_k_norm.weight", Type::F32, {hd}, pack_f32(seq_vals(hd)));
            add_mxfp4(blk + "indexer.q_proj.weight", hidden, ix_nh * ix_hd);
            add_mxfp4(blk + "indexer.k_proj.weight", hidden, ix_hd);
            w.add_tensor(blk + "indexer.q_norm.weight", Type::F32, {ix_hd}, pack_f32(seq_vals(ix_hd)));
            w.add_tensor(blk + "indexer.k_norm.weight", Type::F32, {ix_hd}, pack_f32(seq_vals(ix_hd)));
            w.add_tensor(
                blk + "indexer.weights_proj.weight",
                Type::F32,
                {hidden, ix_nh},
                pack_f32(seq_vals(std::size_t{ix_nh} * hidden)));
            w.add_tensor(blk + "indexer.k_scale", Type::F32, {ix_hd}, pack_f32(std::vector<float>(ix_hd, 1.0f)));
        }
    }
    w.add_tensor("blk.2.nextn.enorm.weight", Type::F32, {hidden}, pack_f32(std::vector<float>(hidden, 1.5f)));
    w.add_tensor("blk.2.nextn.hnorm.weight", Type::F32, {hidden}, pack_f32(std::vector<float>(hidden, 1.5f)));
    add_mxfp4("blk.2.nextn.eh_proj.weight", 2U * hidden, hidden);
    w.add_tensor("blk.2.nextn.hc_head_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("blk.2.nextn.hc_head_down.weight", K_hc, hc_lowrank);
    add_mxfp4("blk.2.nextn.hc_head_up.weight", hc_lowrank, K_hc);
    w.write(path);
}

// Writes a 2-layer (1 Backbone QSA + Engram PLE, 1 Drafter QSA) GGUF at full Qwen4 STREAM-REST shapes
// (hc_count=4, hc_lowrank=256, K_hc=8192, ple_embed_dim=2048, nh=16, hd=256) so all 5 STREAM-REST families hit
// dense_stream_table.hpp entries within the 64 MiB test write budget (~50 MiB).
void write_stream_rest_shape_qwen4(const std::filesystem::path& path) {
    constexpr std::uint32_t hidden = 2048;
    constexpr std::uint32_t hc_count = 4;
    constexpr std::uint32_t hc_lowrank = 256;
    constexpr std::uint32_t K_hc = hidden * hc_count;
    constexpr std::uint32_t vocab = 32;
    constexpr std::uint32_t experts = 2;
    constexpr std::uint32_t moe_inter = 32;
    constexpr std::uint32_t shared_inter = 32;
    constexpr std::uint32_t nk = 1;
    constexpr std::uint32_t nv = 2;
    constexpr std::uint32_t kd = 32;
    constexpr std::uint32_t vd = 32;
    constexpr std::uint32_t v_dim = nv * vd;
    constexpr std::uint32_t conv_t = 4;
    constexpr std::uint32_t nh = 16;
    constexpr std::uint32_t nkv = 2;
    constexpr std::uint32_t hd = 256;
    constexpr std::uint32_t rope_r = 64;
    constexpr std::uint32_t ix_nh = 4;
    constexpr std::uint32_t ix_hd = 128;

    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.embedding_length", hidden);
    w.add_u32("qwen4exp.hyper_connection.count", hc_count);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lowrank);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen4exp.vocab_size", vocab);
    w.add_u32("qwen4exp.block_count", 2U);
    w.add_u32("qwen4exp.nextn_predict_layers", 1U);
    w.add_array_bool("qwen4exp.attention.recurrent_layers", {false, false});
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
    w.add_array_i32("qwen4exp.attention.compress_ratios", {4, 4});
    w.add_u32("qwen4exp.attention.indexer.top_k", 32);
    w.add_u32("qwen4exp.expert_count", experts);
    w.add_u32("qwen4exp.expert_used_count", 2);
    w.add_u32("qwen4exp.expert_feed_forward_length", moe_inter);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", shared_inter);
    w.add_array_i32("qwen4exp.ple.layers", {0});
    w.add_u32("qwen4exp.ple.ngram_size", 3U);
    w.add_u32("qwen4exp.ple.heads_per_ngram", 8U);
    w.add_u32("qwen4exp.embedding_length_per_layer_input", 128U);
    w.add_u32("qwen4exp.ple.conv_kernel", 4U);
    w.add_u32("qwen4exp.ple.eos_token_id", 0U);

    const auto add_mxfp4 = [&](std::string name, std::uint32_t K, std::uint32_t N) {
        w.add_tensor(std::move(name), Type::MXFP4, {K, N}, make_quant_payload(Type::MXFP4, N, K));
    };

    add_mxfp4("token_embd.weight", hidden, vocab);
    add_mxfp4("output.weight", hidden, vocab);
    w.add_tensor("output_hc_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("output_hc_down.weight", K_hc, hc_lowrank);
    add_mxfp4("output_hc_up.weight", hc_lowrank, K_hc);

    for (std::uint32_t L = 0; L < 2U; ++L) {
        const std::string blk = "blk." + std::to_string(L) + ".";
        w.add_tensor(blk + "ffn_gate_exps.weight", Type::MXFP4, {hidden, moe_inter, experts});
        w.add_tensor(blk + "ffn_up_exps.weight", Type::MXFP4, {hidden, moe_inter, experts});
        w.add_tensor(blk + "ffn_down_exps.weight", Type::MXFP4, {moe_inter, hidden, experts});
        for (const char* tag : {"hc_attn", "hc_ffn"}) {
            w.add_tensor(blk + tag + "_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 2.0f)));
            add_mxfp4(blk + tag + "_down_inject.weight", K_hc, hc_lowrank + hc_count);
            add_mxfp4(blk + tag + "_up.weight", hc_lowrank, K_hc);
        }
        add_mxfp4(blk + "ffn_gate_inp.weight", hidden, experts);
        w.add_tensor(blk + "ffn_gate_inp_shexp.weight", Type::F32, {hidden}, pack_f32(seq_vals(hidden)));
        add_mxfp4(blk + "ffn_gate_shexp.weight", hidden, shared_inter);
        add_mxfp4(blk + "ffn_up_shexp.weight", hidden, shared_inter);
        add_mxfp4(blk + "ffn_down_shexp.weight", shared_inter, hidden);
        add_mxfp4(blk + "attn_q.weight", hidden, 2U * nh * hd);
        add_mxfp4(blk + "attn_k.weight", hidden, nkv * hd);
        add_mxfp4(blk + "attn_v.weight", hidden, nkv * hd);
        add_mxfp4(blk + "attn_output.weight", nh * hd, hidden);
        w.add_tensor(blk + "attn_q_norm.weight", Type::F32, {hd}, pack_f32(seq_vals(hd)));
        w.add_tensor(blk + "attn_k_norm.weight", Type::F32, {hd}, pack_f32(seq_vals(hd)));
        add_mxfp4(blk + "indexer.q_proj.weight", hidden, ix_nh * ix_hd);
        add_mxfp4(blk + "indexer.k_proj.weight", hidden, ix_hd);
        w.add_tensor(blk + "indexer.q_norm.weight", Type::F32, {ix_hd}, pack_f32(seq_vals(ix_hd)));
        w.add_tensor(blk + "indexer.k_norm.weight", Type::F32, {ix_hd}, pack_f32(seq_vals(ix_hd)));
        w.add_tensor(
            blk + "indexer.weights_proj.weight",
            Type::F32,
            {hidden, ix_nh},
            pack_f32(seq_vals(std::size_t{ix_nh} * hidden)));
        w.add_tensor(blk + "indexer.k_scale", Type::F32, {ix_hd}, pack_f32(std::vector<float>(ix_hd, 1.0f)));
        if (L == 0U) {
            add_mxfp4(blk + "ple_key.weight", hidden, K_hc);
            add_mxfp4(blk + "ple_value.weight", hidden, hidden);
            w.add_tensor(blk + "ple_norm_key.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
            w.add_tensor(blk + "ple_norm_query.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
            w.add_tensor(blk + "ple_norm_conv.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
            w.add_tensor(
                blk + "ple_conv1d.weight", Type::F32, {4U, K_hc}, pack_f32(std::vector<float>(4U * K_hc, 0.25f)));
        }
    }
    w.add_tensor("blk.1.nextn.enorm.weight", Type::F32, {hidden}, pack_f32(std::vector<float>(hidden, 1.5f)));
    w.add_tensor("blk.1.nextn.hnorm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("blk.1.nextn.eh_proj.weight", 2U * hidden, hidden);
    w.add_tensor("blk.1.nextn.hc_head_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("blk.1.nextn.hc_head_down.weight", K_hc, hc_lowrank);
    add_mxfp4("blk.1.nextn.hc_head_up.weight", hc_lowrank, K_hc);
    w.write(path);
}

}  // namespace

TEST_CASE("qwen4_gguf_plan: dense_stream mixer sites resolve BankOrder, unpack parity, fallback and Drafter") {
    // Disk writes ~48 MiB (within 8-64 MiB): full Qwen4 mixer shapes (2048x8192, 2048x4096, 4096x2048) are needed to
    // match dense_stream_table.hpp entries and verify host BankLocalNMajor packing parity.
    const ScopedFile file{temp_dir() / "test_qwen4_plan_mixer_stream.gguf"};
    write_mixer_shape_qwen4(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<ttiom::dense::MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& s : p.tensors) {
            plans.push_back(s.plan);
        }
        return ttiom::dense::dense_plan_digest(plans);
    };

    // Streaming off (and streaming off + dense_reordered=true) produce identical legacy plans.
    ttiom::models::qwen4::GgufPlanOptions legacy_opts;
    legacy_opts.gdn_proj = false;
    legacy_opts.gdn_norm = true;
    legacy_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, false, "", "");
    const GgufUploadPlan legacy_plan = qwen4_gguf_plan(set, args, false, legacy_opts);

    ttiom::models::qwen4::GgufPlanOptions ignored_reordered = legacy_opts;
    ignored_reordered.policy = ttiom::dense::parse_dense_policy(false, true, false, false, "", "");
    const GgufUploadPlan ignored_plan = qwen4_gguf_plan(set, args, false, ignored_reordered);
    CHECK(digest_of(legacy_plan) == digest_of(ignored_plan));

    // Streaming on with !gdn_proj, gdn_norm=true, precision.qsa=true routes all 4 BF16 mixer sites to BankOrder Exact.
    ttiom::models::qwen4::GgufPlanOptions stream_opts = legacy_opts;
    stream_opts.policy = ttiom::dense::parse_dense_policy(true, false, false, false, "", "");
    const GgufUploadPlan stream_plan = qwen4_gguf_plan(set, args, false, stream_opts);
    CHECK(digest_of(stream_plan) != digest_of(legacy_plan));

    for (const char* name :
         {"layers.0.linear_attn.in_proj_qkv.weight",
          "layers.0.linear_attn.in_proj_z.weight",
          "layers.0.linear_attn.out_proj.weight",
          "layers.1.self_attn.o_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& sp = find_spec(stream_plan, name);
        const GgufTensorSpec& lp = find_spec(legacy_plan, name);
        CHECK(sp.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(sp.plan.layout.k_order == ttiom::dense::KOrder::Standard);
        CHECK(sp.plan.fallback_reason.empty());
        CHECK(sp.device_spec != nullptr);
        CHECK(lp.plan.layout.kind != ttiom::dense::LayoutKind::BankOrder);

        // Unpacking the BankLocalNMajor payload recovers the exact legacy tile bytes.
        std::vector<std::byte> packed_bytes, legacy_bytes;
        sp.produce_pages(set, 0U, sp.cols, packed_bytes);
        lp.produce_pages(set, 0U, lp.cols, legacy_bytes);
        ttiom::ops::unpack_bank_local_nmajor_inplace(
            packed_bytes, ttiom::dense::kBf16TileBytes, sp.rows / 32U, sp.cols / 32U, 8U);
        CHECK(packed_bytes == legacy_bytes);
    }

    // Fused gdn_proj keeps qkv/z on legacy DsKMajor while out_proj and o_proj stay BankOrder.
    ttiom::models::qwen4::GgufPlanOptions fused_proj = stream_opts;
    fused_proj.gdn_proj = true;
    const GgufUploadPlan fused_proj_plan = qwen4_gguf_plan(set, args, false, fused_proj);
    CHECK(
        find_spec(fused_proj_plan, "layers.0.linear_attn.in_proj_qkv.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(
        find_spec(fused_proj_plan, "layers.0.linear_attn.in_proj_z.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(
        find_spec(fused_proj_plan, "layers.0.linear_attn.out_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::BankOrder);
    CHECK(
        find_spec(fused_proj_plan, "layers.1.self_attn.o_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::BankOrder);

    // gdn_norm=false falls back out_proj before upload; precision.qsa=false falls back o_proj before upload.
    ttiom::models::qwen4::GgufPlanOptions no_norm = stream_opts;
    no_norm.gdn_norm = false;
    no_norm.precision.qsa = false;
    const GgufUploadPlan no_norm_plan = qwen4_gguf_plan(set, args, false, no_norm);
    CHECK(
        find_spec(no_norm_plan, "layers.0.linear_attn.out_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(
        find_spec(no_norm_plan, "layers.1.self_attn.o_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);

    // Unsupported topology falls back before upload.
    ttiom::models::qwen4::GgufPlanOptions bad_topo = stream_opts;
    bad_topo.dram_banks = 4;
    const GgufUploadPlan bad_topo_plan = qwen4_gguf_plan(set, args, false, bad_topo);
    CHECK(
        find_spec(bad_topo_plan, "layers.1.self_attn.o_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);

    // Drafter QSA o_proj also routes to BankOrder with unpack parity.
    ttiom::models::qwen4::GgufPlanOptions drafter_opts = stream_opts;
    drafter_opts.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan drafter_stream = qwen4_drafter_plan(set, args, 2, drafter_opts);
    ttiom::models::qwen4::GgufPlanOptions drafter_legacy_opts = legacy_opts;
    drafter_legacy_opts.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan drafter_legacy = qwen4_drafter_plan(set, args, 2, drafter_legacy_opts);
    const GgufTensorSpec& dsp = find_spec(drafter_stream, "layers.2.self_attn.o_proj.weight");
    const GgufTensorSpec& dlp = find_spec(drafter_legacy, "layers.2.self_attn.o_proj.weight");
    CHECK(dsp.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
    CHECK(dsp.plan.fallback_reason.empty());
    std::vector<std::byte> d_packed, d_legacy;
    dsp.produce_pages(set, 0U, dsp.cols, d_packed);
    dlp.produce_pages(set, 0U, dlp.cols, d_legacy);
    ttiom::ops::unpack_bank_local_nmajor_inplace(
        d_packed, ttiom::dense::kBf16TileBytes, dsp.rows / 32U, dsp.cols / 32U, 8U);
    CHECK(d_packed == d_legacy);
}

TEST_CASE("qwen4_gguf_plan: STREAM-REST sites resolve BankOrder Reordered, unpack parity, fusion and precision gates") {
    // Disk writes ~50 MiB (within 8-64 MiB): full Qwen4 shapes for Engram PLE, QSA q, GR up and Drafter mtp.fc_*.
    const ScopedFile file{temp_dir() / "test_qwen4_plan_stream_rest.gguf"};
    write_stream_rest_shape_qwen4(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<ttiom::dense::MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& s : p.tensors) {
            plans.push_back(s.plan);
        }
        return ttiom::dense::dense_plan_digest(plans);
    };

    const auto check_unpack_parity = [&](const GgufTensorSpec& sp, const GgufTensorSpec& lp) {
        CHECK(sp.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(sp.plan.layout.k_order == ttiom::dense::KOrder::Reordered);
        CHECK(sp.plan.fallback_reason.empty());
        CHECK(sp.device_spec != nullptr);
        CHECK(lp.plan.layout.kind == ttiom::dense::LayoutKind::Interleaved);
        std::vector<std::byte> packed_bytes, legacy_bytes;
        sp.produce_pages(set, 0U, sp.cols, packed_bytes);
        lp.produce_pages(set, 0U, lp.cols, legacy_bytes);
        ttiom::ops::unpack_bank_local_nmajor_inplace(
            packed_bytes, ttiom::dense::kBf16TileBytes, sp.rows / 32U, sp.cols / 32U, 8U);
        CHECK(packed_bytes == legacy_bytes);
    };

    ttiom::models::qwen4::GgufPlanOptions exact_opts;
    exact_opts.gr_fused = false;
    exact_opts.qsa_fused = false;
    exact_opts.gdn_proj = false;
    exact_opts.gdn_norm = true;
    exact_opts.precision = {.hc = true, .qsa = true, .indexer = true, .router = true};
    exact_opts.policy = ttiom::dense::parse_dense_policy(true, false, false, false, "", "");
    const GgufUploadPlan exact_plan = qwen4_gguf_plan(set, args, true, exact_opts);

    ttiom::models::qwen4::GgufPlanOptions reordered_opts = exact_opts;
    reordered_opts.policy = ttiom::dense::parse_dense_policy(true, true, false, false, "", "");
    const GgufUploadPlan reordered_plan = qwen4_gguf_plan(set, args, true, reordered_opts);
    CHECK(digest_of(reordered_plan) != digest_of(exact_plan));

    // Backbone STREAM-REST sites: Interleaved when dense_reordered=false, BankOrder Reordered when true.
    for (const char* name :
         {"layers.0.ple.key_proj.weight",
          "layers.0.ple.value_proj.weight",
          "layers.0.self_attn.q_proj.weight",
          "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
          "layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
          "hyper_connection_mixer.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        check_unpack_parity(find_spec(reordered_plan, name), find_spec(exact_plan, name));
    }

    // Omitted narrow sites keep their legacy layout even with dense_stream=true, dense_reordered=true.
    for (const char* name :
         {"layers.0.attn_hyper_connection.down_inject.weight",
          "layers.0.self_attn.k_proj.weight",
          "layers.0.self_attn.v_proj.weight",
          "layers.0.self_attn.indexer.index_qk_proj.weight",
          "layers.0.mlp.shared_expert.gate_proj.weight",
          "layers.0.mlp.shared_expert.up_proj.weight",
          "layers.0.mlp.shared_expert.down_proj.weight"}) {
        CAPTURE(name);
        CHECK(find_spec(reordered_plan, name).plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
    }
    CHECK(
        find_spec(reordered_plan, "layers.0.mlp.gate.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);

    // Drafter STREAM-REST sites: q_proj, mtp.fc_embedding, mtp.fc_hidden, unfused mtp.hyper_connection_mixer up.
    ttiom::models::qwen4::GgufPlanOptions d_exact = exact_opts;
    d_exact.role = ttiom::dense::MatrixRole::Drafter;
    ttiom::models::qwen4::GgufPlanOptions d_reord = reordered_opts;
    d_reord.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan drafter_exact = qwen4_drafter_plan(set, args, 1, d_exact);
    const GgufUploadPlan drafter_reord = qwen4_drafter_plan(set, args, 1, d_reord);
    for (const char* name :
         {"layers.1.self_attn.q_proj.weight",
          "mtp.fc_embedding.weight",
          "mtp.fc_hidden.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        check_unpack_parity(find_spec(drafter_reord, name), find_spec(drafter_exact, name));
    }

    // Fused GR preserves FusedGrDown and fused GR up (Standard), while mtp.fc_* stays BankOrder Reordered.
    ttiom::models::qwen4::GgufPlanOptions gr_fused_opts = reordered_opts;
    gr_fused_opts.gr_fused = true;
    const GgufUploadPlan gr_fused_plan = qwen4_gguf_plan(set, args, true, gr_fused_opts);
    CHECK(
        find_spec(gr_fused_plan, "layers.0.attn_hyper_connection.down_inject.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::FusedGrDown);
    CHECK(
        find_spec(gr_fused_plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight").plan.layout.k_order ==
        ttiom::dense::KOrder::Standard);
    ttiom::models::qwen4::GgufPlanOptions d_gr_fused = gr_fused_opts;
    d_gr_fused.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan drafter_gr_fused = qwen4_drafter_plan(set, args, 1, d_gr_fused);
    CHECK(
        find_spec(drafter_gr_fused, "mtp.fc_embedding.weight").plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
    CHECK(
        find_spec(drafter_gr_fused, "mtp.fc_embedding.weight").plan.layout.k_order == ttiom::dense::KOrder::Reordered);
    CHECK(find_spec(drafter_gr_fused, "mtp.fc_hidden.weight").plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);

    // Fused QSA preserves Backbone fused QSA (Standard), while Drafter q_proj stays standalone BankOrder Reordered.
    ttiom::models::qwen4::GgufPlanOptions qsa_fused_opts = reordered_opts;
    qsa_fused_opts.qsa_fused = true;
    const GgufUploadPlan qsa_fused_plan = qwen4_gguf_plan(set, args, true, qsa_fused_opts);
    CHECK(
        find_spec(qsa_fused_plan, "layers.0.self_attn.q_proj.weight").plan.layout.k_order ==
        ttiom::dense::KOrder::Standard);
    ttiom::models::qwen4::GgufPlanOptions d_qsa_fused = qsa_fused_opts;
    d_qsa_fused.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan drafter_qsa_fused = qwen4_drafter_plan(set, args, 1, d_qsa_fused);
    CHECK(
        find_spec(drafter_qsa_fused, "layers.1.self_attn.q_proj.weight").plan.layout.k_order ==
        ttiom::dense::KOrder::Reordered);

    // Precision off falls back hc/qsa sites while Engram PLE stays BankOrder Reordered.
    ttiom::models::qwen4::GgufPlanOptions no_fp32 = reordered_opts;
    no_fp32.precision = {};
    const GgufUploadPlan no_fp32_plan = qwen4_gguf_plan(set, args, true, no_fp32);
    CHECK(
        find_spec(no_fp32_plan, "layers.0.self_attn.q_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);
    CHECK(
        find_spec(no_fp32_plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);
    CHECK(
        find_spec(no_fp32_plan, "layers.0.ple.key_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::BankOrder);
    CHECK(
        find_spec(no_fp32_plan, "layers.0.ple.value_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::BankOrder);

    // Unsupported topology falls back cleanly.
    ttiom::models::qwen4::GgufPlanOptions bad_topo = reordered_opts;
    bad_topo.dram_banks = 4;
    const GgufUploadPlan bad_topo_plan = qwen4_gguf_plan(set, args, true, bad_topo);
    CHECK(
        find_spec(bad_topo_plan, "layers.0.ple.key_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);
    CHECK(
        find_spec(bad_topo_plan, "layers.0.self_attn.q_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::Interleaved);

    // Paired Engram projection (engram_fused=true): concatenates ple_key + ple_value into ple.kv_proj.weight
    // [2048, 10240] in place with no second copy, matching BF16/BFP8_b/BankOrder parity and 0 B padding growth.
    {
        const auto has_spec = [](const GgufUploadPlan& p, std::string_view name) {
            return std::any_of(p.tensors.begin(), p.tensors.end(), [name](const GgufTensorSpec& s) {
                return s.internal_name == name;
            });
        };
        ttiom::models::qwen4::GgufPlanOptions fused_exact = exact_opts;
        fused_exact.engram_fused = true;
        const GgufUploadPlan fused_plan = qwen4_gguf_plan(set, args, true, fused_exact);
        CHECK(has_spec(fused_plan, "layers.0.ple.kv_proj.weight"));
        CHECK_FALSE(has_spec(fused_plan, "layers.0.ple.key_proj.weight"));
        CHECK_FALSE(has_spec(fused_plan, "layers.0.ple.value_proj.weight"));

        const auto& key_spec = find_spec(exact_plan, "layers.0.ple.key_proj.weight");
        const auto& val_spec = find_spec(exact_plan, "layers.0.ple.value_proj.weight");
        const auto& kv_spec = find_spec(fused_plan, "layers.0.ple.kv_proj.weight");
        CHECK(kv_spec.rows == key_spec.rows);
        CHECK(kv_spec.cols == key_spec.cols + val_spec.cols);
        CHECK(kv_spec.dtype == ttnn::DataType::BFLOAT16);
        CHECK(kv_spec.plan.family == "engram");

        std::vector<std::byte> key_pages, val_pages, kv_pages;
        key_spec.produce_pages(set, 0U, key_spec.cols, key_pages);
        val_spec.produce_pages(set, 0U, val_spec.cols, val_pages);
        kv_spec.produce_pages(set, 0U, kv_spec.cols, kv_pages);
        REQUIRE(kv_pages.size() == key_pages.size() + val_pages.size());
        const std::uint32_t kt = kv_spec.rows / 32U;
        const std::uint32_t key_nt = key_spec.cols / 32U;
        const std::uint32_t val_nt = val_spec.cols / 32U;
        const std::uint32_t kv_nt = kv_spec.cols / 32U;
        const std::size_t tb = ttiom::dense::kBf16TileBytes;
        for (std::uint32_t r = 0; r < kt; ++r) {
            const std::size_t kv_row = std::size_t{r} * kv_nt * tb;
            const std::size_t key_row = std::size_t{r} * key_nt * tb;
            const std::size_t val_row = std::size_t{r} * val_nt * tb;
            CHECK(std::memcmp(kv_pages.data() + kv_row, key_pages.data() + key_row, key_nt * tb) == 0);
            CHECK(std::memcmp(kv_pages.data() + kv_row + (key_nt * tb), val_pages.data() + val_row, val_nt * tb) == 0);
        }

        ttiom::models::qwen4::GgufPlanOptions fused_reord = reordered_opts;
        fused_reord.engram_fused = true;
        const GgufUploadPlan bank_plan = qwen4_gguf_plan(set, args, true, fused_reord);
        const auto& bank_spec = find_spec(bank_plan, "layers.0.ple.kv_proj.weight");
        CHECK(bank_spec.plan.padded_bytes == kv_spec.plan.padded_bytes);
        check_unpack_parity(bank_spec, kv_spec);

        // Protected engram family rejects BFP8_b override and stays BF16 under dense_auto_bfp8.
        ttiom::models::qwen4::GgufPlanOptions bfp8_opts = fused_exact;
        bfp8_opts.dense_override_for = [](ttiom::dense::MatrixRole,
                                          std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
            if (name.ends_with("ple.kv_proj.weight")) {
                return ttiom::dense::MatrixOverride{
                    .logical = ttiom::dense::LogicalFormat::Bfp8B, .fidelity = ttiom::dense::Fidelity::HiFi4};
            }
            return std::nullopt;
        };
        CHECK_THROWS_AS(qwen4_gguf_plan(set, args, true, bfp8_opts), std::invalid_argument);
        ttiom::models::qwen4::GgufPlanOptions auto_bfp8_opts = fused_exact;
        auto_bfp8_opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan auto_bfp8_plan = qwen4_gguf_plan(set, args, true, auto_bfp8_opts);
        CHECK(find_spec(auto_bfp8_plan, "layers.0.ple.kv_proj.weight").dtype == ttnn::DataType::BFLOAT16);
    }
}

namespace {

// Compact 2-layer + Drafter MXFP4 GGUF at Qwen4's exact Shared Expert shapes (hidden=2048, shared_inter=512).
void write_shared_shape_qwen4(const fs::path& path) {
    constexpr std::uint32_t hidden = 2048;
    constexpr std::uint32_t hc_count = 1;
    constexpr std::uint32_t hc_lowrank = 32;
    constexpr std::uint32_t K_hc = hidden * hc_count;
    constexpr std::uint32_t vocab = 32;
    constexpr std::uint32_t experts = 2;
    constexpr std::uint32_t moe_inter = 32;
    constexpr std::uint32_t shared_inter = 512;
    constexpr std::uint32_t nk = 1;
    constexpr std::uint32_t nv = 1;
    constexpr std::uint32_t kd = 32;
    constexpr std::uint32_t vd = 32;
    constexpr std::uint32_t k_dim = nk * kd;
    constexpr std::uint32_t v_dim = nv * vd;
    constexpr std::uint32_t qkv_dim = 2U * k_dim + v_dim;
    constexpr std::uint32_t conv_t = 4;
    constexpr std::uint32_t nh = 1;
    constexpr std::uint32_t nkv = 1;
    constexpr std::uint32_t hd = 32;
    constexpr std::uint32_t rope_r = 16;
    constexpr std::uint32_t ix_nh = 1;
    constexpr std::uint32_t ix_hd = 32;

    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.embedding_length", hidden);
    w.add_u32("qwen4exp.hyper_connection.count", hc_count);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lowrank);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen4exp.vocab_size", vocab);
    w.add_u32("qwen4exp.block_count", 3U);
    w.add_u32("qwen4exp.nextn_predict_layers", 1U);
    w.add_array_bool("qwen4exp.attention.recurrent_layers", {true, false, true});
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
    w.add_array_i32("qwen4exp.attention.compress_ratios", {0, 4, 0});
    w.add_u32("qwen4exp.attention.indexer.top_k", 32);
    w.add_u32("qwen4exp.expert_count", experts);
    w.add_u32("qwen4exp.expert_used_count", 2);
    w.add_u32("qwen4exp.expert_feed_forward_length", moe_inter);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", shared_inter);

    const auto add_mxfp4 = [&](std::string name, std::uint32_t K, std::uint32_t N) {
        w.add_tensor(std::move(name), Type::MXFP4, {K, N}, make_quant_payload(Type::MXFP4, N, K));
    };

    add_mxfp4("token_embd.weight", hidden, vocab);
    add_mxfp4("output.weight", hidden, vocab);
    w.add_tensor("output_hc_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("output_hc_down.weight", K_hc, hc_lowrank);
    add_mxfp4("output_hc_up.weight", hc_lowrank, K_hc);

    for (std::uint32_t l = 0; l < 3U; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        w.add_tensor(blk + "ffn_gate_exps.weight", Type::MXFP4, {hidden, moe_inter, experts});
        w.add_tensor(blk + "ffn_up_exps.weight", Type::MXFP4, {hidden, moe_inter, experts});
        w.add_tensor(blk + "ffn_down_exps.weight", Type::MXFP4, {moe_inter, hidden, experts});
        for (const char* tag : {"hc_attn", "hc_ffn"}) {
            w.add_tensor(blk + tag + "_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 2.0f)));
            add_mxfp4(blk + tag + "_down_inject.weight", K_hc, hc_lowrank + hc_count);
            add_mxfp4(blk + tag + "_up.weight", hc_lowrank, K_hc);
        }
        add_mxfp4(blk + "ffn_gate_inp.weight", hidden, experts);
        w.add_tensor(blk + "ffn_gate_inp_shexp.weight", Type::F32, {hidden}, pack_f32(seq_vals(hidden)));
        add_mxfp4(blk + "ffn_gate_shexp.weight", hidden, shared_inter);
        add_mxfp4(blk + "ffn_up_shexp.weight", hidden, shared_inter);
        add_mxfp4(blk + "ffn_down_shexp.weight", shared_inter, hidden);
        if (l == 0U) {
            add_mxfp4(blk + "attn_qkv.weight", hidden, qkv_dim);
            add_mxfp4(blk + "attn_gate.weight", hidden, v_dim);
            add_mxfp4(blk + "ssm_alpha.weight", hidden, nv);
            add_mxfp4(blk + "ssm_beta.weight", hidden, nv);
            w.add_tensor(blk + "ssm_dt.bias", Type::F32, {nv}, pack_f32(std::vector<float>(nv, 0.25f)));
            w.add_tensor(blk + "ssm_a", Type::F32, {nv}, pack_f32(std::vector<float>(nv, -2.0f)));
            w.add_tensor(blk + "ssm_conv1d.weight", Type::F32, {conv_t, qkv_dim}, pack_f32(seq_vals(conv_t * qkv_dim)));
            w.add_tensor(blk + "ssm_norm.weight", Type::F32, {vd}, pack_f32(std::vector<float>(vd, 1.0f)));
            add_mxfp4(blk + "ssm_out.weight", v_dim, hidden);
        } else {
            add_mxfp4(blk + "attn_q.weight", hidden, 2U * nh * hd);
            add_mxfp4(blk + "attn_k.weight", hidden, nkv * hd);
            add_mxfp4(blk + "attn_v.weight", hidden, nkv * hd);
            add_mxfp4(blk + "attn_output.weight", nh * hd, hidden);
            w.add_tensor(blk + "attn_q_norm.weight", Type::F32, {hd}, pack_f32(std::vector<float>(hd, 1.5f)));
            w.add_tensor(blk + "attn_k_norm.weight", Type::F32, {hd}, pack_f32(std::vector<float>(hd, 1.5f)));
            add_mxfp4(blk + "indexer.q_proj.weight", hidden, ix_nh * ix_hd);
            add_mxfp4(blk + "indexer.k_proj.weight", hidden, ix_hd);
            w.add_tensor(blk + "indexer.q_norm.weight", Type::F32, {ix_hd}, pack_f32(seq_vals(ix_hd)));
            w.add_tensor(blk + "indexer.k_norm.weight", Type::F32, {ix_hd}, pack_f32(seq_vals(ix_hd)));
            w.add_tensor(
                blk + "indexer.weights_proj.weight",
                Type::F32,
                {hidden, ix_nh},
                pack_f32(seq_vals(std::size_t{ix_nh} * hidden)));
            w.add_tensor(blk + "indexer.k_scale", Type::F32, {ix_hd}, pack_f32(std::vector<float>(ix_hd, 1.0f)));
        }
    }
    w.add_tensor("blk.2.nextn.enorm.weight", Type::F32, {hidden}, pack_f32(std::vector<float>(hidden, 1.5f)));
    w.add_tensor("blk.2.nextn.hnorm.weight", Type::F32, {hidden}, pack_f32(std::vector<float>(hidden, 1.5f)));
    add_mxfp4("blk.2.nextn.eh_proj.weight", 2U * hidden, hidden);
    w.add_tensor("blk.2.nextn.hc_head_norm.weight", Type::F32, {K_hc}, pack_f32(std::vector<float>(K_hc, 1.5f)));
    add_mxfp4("blk.2.nextn.hc_head_down.weight", K_hc, hc_lowrank);
    add_mxfp4("blk.2.nextn.hc_head_up.weight", hc_lowrank, K_hc);
    w.write(path);
}

}  // namespace

TEST_CASE("qwen4_gguf_plan: shared_expert_bank_order packs Backbone in-place, keeps off/Drafter WidthSharded") {
    const ScopedFile file{temp_dir() / "test_qwen4_plan_shared_bank_order.gguf"};
    write_shared_shape_qwen4(file.path);
    const GgufSet set(file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    ttiom::models::qwen4::GgufPlanOptions off_opts;
    off_opts.shared_expert_bank_order = false;
    const GgufUploadPlan off_plan = qwen4_gguf_plan(set, args, false, off_opts);

    ttiom::models::qwen4::GgufPlanOptions on_opts;
    on_opts.shared_expert_bank_order = true;
    const GgufUploadPlan on_plan = qwen4_gguf_plan(set, args, false, on_opts);

    for (const char* name :
         {"layers.0.mlp.shared_expert.gate_proj.weight",
          "layers.0.mlp.shared_expert.up_proj.weight",
          "layers.0.mlp.shared_expert.down_proj.weight",
          "layers.1.mlp.shared_expert.gate_proj.weight",
          "layers.1.mlp.shared_expert.up_proj.weight",
          "layers.1.mlp.shared_expert.down_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& on_s = find_spec(on_plan, name);
        const GgufTensorSpec& off_s = find_spec(off_plan, name);
        CHECK(off_s.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(on_s.plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(on_s.plan.layout.k_order == ttiom::dense::KOrder::Standard);
        CHECK(on_s.plan.layout.banks == 8U);
        CHECK(on_s.plan.layout.padded_cols == on_s.cols);
        CHECK(on_s.device_spec != nullptr);

        std::vector<std::byte> packed_bytes, legacy_bytes;
        on_s.produce_pages(set, 0U, on_s.cols, packed_bytes);
        off_s.produce_pages(set, 0U, off_s.cols, legacy_bytes);
        CHECK(packed_bytes.size() == legacy_bytes.size());
        ttiom::ops::unpack_bank_local_nmajor_inplace(
            packed_bytes, ttiom::dense::kBf16TileBytes, on_s.rows / 32U, on_s.cols / 32U, 8U);
        CHECK(packed_bytes == legacy_bytes);
    }

    // Drafter always keeps WidthSharded even if shared_expert_bank_order=true is passed.
    const GgufUploadPlan drafter_plan = qwen4_drafter_plan(set, args, 2, on_opts);
    for (const char* name :
         {"layers.2.mlp.shared_expert.gate_proj.weight",
          "layers.2.mlp.shared_expert.up_proj.weight",
          "layers.2.mlp.shared_expert.down_proj.weight"}) {
        CAPTURE(name);
        CHECK(find_spec(drafter_plan, name).plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
    }

    // Non-8 banks falls back to WidthSharded.
    ttiom::models::qwen4::GgufPlanOptions bad_banks = on_opts;
    bad_banks.dram_banks = 4U;
    const GgufUploadPlan bad_plan = qwen4_gguf_plan(set, args, false, bad_banks);
    CHECK(
        find_spec(bad_plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan.layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
}

TEST_CASE("qwen4_gguf_plan: Q8-WIRE full 10-family selection, BF16 shared carrier, Drafter, fallbacks and digest") {
    const ScopedFile q8_file{temp_dir() / "test_qwen4_q8_wire_all.gguf"};
    const ScopedFile bf16_file{temp_dir() / "test_qwen4_q8_wire_bf16.gguf"};

    MiniCfg q8_cfg;
    q8_cfg.linear_type = Type::Q8_0;
    q8_cfg.all_dense_use_linear_type = true;
    q8_cfg.add_nextn = true;
    write_mini_qwen4(q8_file.path, q8_cfg);

    MiniCfg bf16_cfg;
    bf16_cfg.linear_type = Type::BF16;
    bf16_cfg.add_nextn = true;
    write_mini_qwen4(bf16_file.path, bf16_cfg);

    const GgufSet q8_set(q8_file.path);
    const Qwen4Args q8_args = Qwen4Args::from_gguf(q8_set);
    const GgufSet bf16_set(bf16_file.path);
    const Qwen4Args bf16_args = Qwen4Args::from_gguf(bf16_set);

    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<ttiom::dense::MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& s : p.tensors) {
            plans.push_back(s.plan);
        }
        return ttiom::dense::dense_plan_digest(plans);
    };

    // 1. All 10 eligible families select Q8Code under dense_q8_codes=true.
    ttiom::models::qwen4::GgufPlanOptions q8_opts;
    q8_opts.gr_fused = true;
    q8_opts.qsa_fused =
        false;  // MiniCfg has ix_qk width 48 (non-tile-multiple); fused QSA shape is covered in q8_pages
    q8_opts.dram_banks = 8;
    q8_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
    const GgufUploadPlan q8_plan = qwen4_gguf_plan(q8_set, q8_args, false, q8_opts);

    for (const std::string_view name :
         {"layers.0.linear_attn.in_proj_qkv.weight",
          "layers.0.linear_attn.in_proj_z.weight",
          "lm_head.weight",
          "layers.0.attn_hyper_connection.down_inject.weight",
          "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
          "layers.0.mlp_hyper_connection.down_inject.weight",
          "layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
          "hyper_connection_mixer.input_mix_weight_down.weight",
          "hyper_connection_mixer.input_mix_weight_up.weight",
          "layers.0.mlp.shared_expert.gate_proj.weight",
          "layers.0.mlp.shared_expert.up_proj.weight",
          "layers.0.mlp.shared_expert.down_proj.weight",
          "layers.1.self_attn.q_proj.weight",
          "layers.1.self_attn.k_proj.weight",
          "layers.1.self_attn.v_proj.weight",
          "layers.1.self_attn.o_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& sp = find_spec(q8_plan, name);
        CHECK(sp.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(sp.plan.storage == ttnn::DataType::BFLOAT8_B);
        CHECK(sp.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(sp.plan.fallback_reason.empty());
        CHECK(sp.q8.has_value());
    }
    // MiniCfg has vd=16 (< 32), so GDN out_proj V-head un-reorder splits Q8_0 32-element scale groups.
    {
        const GgufTensorSpec& out_proj = find_spec(q8_plan, "layers.0.linear_attn.out_proj.weight");
        CHECK(out_proj.plan.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(out_proj.plan.fallback_reason.find("split scale groups") != std::string::npos);
    }

    // Protected families remain non-Q8 with no Q8 fallback reason.
    for (const char* name :
         {"layers.0.linear_attn.in_proj_a.weight",
          "layers.0.linear_attn.in_proj_b.weight",
          "layers.0.linear_attn.norm.weight",
          "layers.0.linear_attn.conv1d.weight",
          "layers.0.mlp.gate.weight",
          "layers.0.mlp.shared_expert_gate.weight",
          "layers.1.self_attn.indexer.index_qk_proj.weight",
          "layers.1.self_attn.q_norm.weight",
          "layers.1.self_attn.k_norm.weight",
          "layers.0.attn_hyper_connection.hc_norm.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& sp = find_spec(q8_plan, name);
        CHECK(sp.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
        CHECK_FALSE(sp.q8.has_value());
        CHECK(sp.plan.fallback_reason.find("qwen4.dense_q8_codes") == std::string::npos);
    }

    // 2. Drafter layers.2.* selects Q8Code for QSA/GR/Shared while mtp.* tops stay legacy.
    ttiom::models::qwen4::GgufPlanOptions drafter_opts = q8_opts;
    drafter_opts.role = ttiom::dense::MatrixRole::Drafter;
    const GgufUploadPlan drafter_plan = qwen4_drafter_plan(q8_set, q8_args, 2, drafter_opts);
    for (const char* name :
         {"layers.2.attn_hyper_connection.down_inject.weight",
          "layers.2.attn_hyper_connection.input_mix_weight_up.weight",
          "layers.2.mlp_hyper_connection.down_inject.weight",
          "layers.2.mlp_hyper_connection.input_mix_weight_up.weight",
          "layers.2.self_attn.q_proj.weight",
          "layers.2.self_attn.k_proj.weight",
          "layers.2.self_attn.v_proj.weight",
          "layers.2.self_attn.o_proj.weight",
          "layers.2.mlp.shared_expert.gate_proj.weight",
          "layers.2.mlp.shared_expert.up_proj.weight",
          "layers.2.mlp.shared_expert.down_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& sp = find_spec(drafter_plan, name);
        CHECK(sp.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(sp.q8.has_value());
        CHECK(sp.plan.fallback_reason.empty());
    }
    for (const char* name :
         {"mtp.fc_embedding.weight",
          "mtp.fc_hidden.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_up.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& sp = find_spec(drafter_plan, name);
        CHECK(sp.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
        CHECK_FALSE(sp.q8.has_value());
    }

    // 3. BF16 Shared Expert carrier under dense_lossy=shared works with dense_q8_codes=false, leaving gate scalar BF16.
    ttiom::models::qwen4::GgufPlanOptions lossy_opts;
    lossy_opts.dram_banks = 8;
    lossy_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, false, "shared", "");
    const GgufUploadPlan lossy_plan = qwen4_gguf_plan(bf16_set, bf16_args, false, lossy_opts);
    for (const char* name :
         {"layers.0.mlp.shared_expert.gate_proj.weight",
          "layers.0.mlp.shared_expert.up_proj.weight",
          "layers.0.mlp.shared_expert.down_proj.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& sp = find_spec(lossy_plan, name);
        CHECK(sp.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(sp.plan.storage == ttnn::DataType::BFLOAT8_B);
        CHECK(sp.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(sp.plan.fallback_reason.empty());
        CHECK(sp.q8.has_value());
        CHECK(sp.q8->fallback_reason_prefix == "qwen4.dense_lossy");
    }
    CHECK(
        find_spec(lossy_plan, "layers.0.mlp.shared_expert_gate.weight").plan.logical ==
        ttiom::dense::LogicalFormat::Bf16);
    CHECK(
        find_spec(lossy_plan, "layers.0.linear_attn.in_proj_qkv.weight").plan.logical ==
        ttiom::dense::LogicalFormat::Bf16);

    // 4. Fallback on non-HiFi4 gr_hc (precision.hc=false), Q8-off parity with baseline DensePolicy{}, and digest
    // separation across on, off, and fallback.
    ttiom::models::qwen4::GgufPlanOptions off_opts = q8_opts;
    off_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, false, "", "");
    const GgufUploadPlan off_plan = qwen4_gguf_plan(q8_set, q8_args, false, off_opts);

    ttiom::models::qwen4::GgufPlanOptions default_opts = q8_opts;
    default_opts.policy = ttiom::dense::DensePolicy{};
    const GgufUploadPlan default_q8_plan = qwen4_gguf_plan(q8_set, q8_args, false, default_opts);
    const GgufUploadPlan default_bf16_plan = qwen4_gguf_plan(bf16_set, bf16_args, false, default_opts);

    REQUIRE(off_plan.tensors.size() == default_q8_plan.tensors.size());
    REQUIRE(off_plan.tensors.size() == default_bf16_plan.tensors.size());
    for (std::size_t i = 0; i < off_plan.tensors.size(); ++i) {
        const GgufTensorSpec& off_s = off_plan.tensors[i];
        const GgufTensorSpec& def_s = default_q8_plan.tensors[i];
        const GgufTensorSpec& bf16_s = default_bf16_plan.tensors[i];
        CAPTURE(off_s.internal_name);
        CHECK(off_s.internal_name == def_s.internal_name);
        CHECK(off_s.internal_name == bf16_s.internal_name);
        CHECK_FALSE(off_s.q8.has_value());
        CHECK(off_s.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
        for (const auto* ref : {&def_s.plan, &bf16_s.plan}) {
            CHECK(off_s.plan.logical == ref->logical);
            CHECK(off_s.plan.storage == ref->storage);
            CHECK(off_s.plan.fidelity == ref->fidelity);
            CHECK(off_s.plan.layout.kind == ref->layout.kind);
            CHECK(off_s.plan.layout.k_order == ref->layout.k_order);
            CHECK(off_s.plan.layout.padded_rows == ref->layout.padded_rows);
            CHECK(off_s.plan.layout.padded_cols == ref->layout.padded_cols);
            CHECK(off_s.plan.padded_bytes == ref->padded_bytes);
            CHECK(off_s.plan.fallback_reason == ref->fallback_reason);
        }
    }
    for (const std::string_view name :
         {"layers.0.linear_attn.in_proj_qkv.weight",
          "layers.0.attn_hyper_connection.down_inject.weight",
          "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
          "layers.0.mlp.shared_expert.gate_proj.weight",
          "layers.1.self_attn.q_proj.weight",
          "layers.1.self_attn.o_proj.weight",
          "lm_head.weight"}) {
        CAPTURE(name);
        const GgufTensorSpec& off_s = find_spec(off_plan, name);
        const GgufTensorSpec& def_s = find_spec(default_q8_plan, name);
        const std::uint32_t padded_cols =
            off_s.plan.layout.padded_cols > 0U ? off_s.plan.layout.padded_cols : off_s.cols;
        std::vector<std::byte> off_pages, def_pages;
        off_s.produce_pages(q8_set, 0U, padded_cols, off_pages);
        def_s.produce_pages(q8_set, 0U, padded_cols, def_pages);
        CHECK(off_pages == def_pages);
    }

    ttiom::models::qwen4::GgufPlanOptions fb_opts = q8_opts;
    fb_opts.gr_fused = false;
    fb_opts.precision.hc = false;
    const GgufUploadPlan fb_plan = qwen4_gguf_plan(q8_set, q8_args, false, fb_opts);
    const auto& hc_fb = find_spec(fb_plan, "layers.0.attn_hyper_connection.down_inject.weight").plan;
    CHECK(hc_fb.logical == ttiom::dense::LogicalFormat::Bf16);
    CHECK(hc_fb.fallback_reason.find("qwen4.dense_q8_codes: fidelity hifi2 is not hifi4") != std::string::npos);

    const ttiom::Checksum d_on = digest_of(q8_plan);
    const ttiom::Checksum d_off = digest_of(off_plan);
    const ttiom::Checksum d_default_bf16 = digest_of(default_bf16_plan);
    const ttiom::Checksum d_fb = digest_of(fb_plan);
    CHECK(d_off == d_default_bf16);
    CHECK(d_on != d_off);
    CHECK(d_on != d_fb);
    CHECK(d_off != d_fb);
}

TEST_CASE("qwen4_gguf_plan: Bfp8B tile-byte parity across all families, fused/split, GR padding, head tail, Drafter") {
    const ScopedFile fused_file{temp_dir() / "test_qwen4_bfp8_fused.gguf"};
    const ScopedFile split_file{temp_dir() / "test_qwen4_bfp8_split.gguf"};

    MiniCfg fused_cfg;
    fused_cfg.fused = true;
    fused_cfg.tied_head = false;
    fused_cfg.add_nextn = true;
    fused_cfg.linear_type = Type::F32;
    write_mini_qwen4(fused_file.path, fused_cfg);

    MiniCfg split_cfg = fused_cfg;
    split_cfg.fused = false;
    split_cfg.tied_head = true;
    write_mini_qwen4(split_file.path, split_cfg);

    const GgufSet fused_set(fused_file.path);
    const GgufSet split_set(split_file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(fused_set);

    const auto read_f32_tensor = [](const GgufSet& s, std::string_view name) {
        const auto st = s.find(name);
        REQUIRE(st.has_value());
        ttiom::io::AlignedBuffer io_buf;
        const std::span<const std::byte> raw =
            s.read(ttiom::FileRange{.file = st->shard, .offset = st->info->offset, .size = st->info->size}, io_buf);
        const std::uint32_t cols = static_cast<std::uint32_t>(st->info->ne[0]);
        const std::uint32_t rows = st->info->ne.size() >= 2U ? static_cast<std::uint32_t>(st->info->ne[1]) : 1U;
        std::vector<float> out;
        ttiom::dense::dequantize_rows_to_f32(st->info->type, raw, rows, cols, out);
        return out;
    };
    const auto vhead_unreorder_rows = [](const std::vector<float>& src,
                                         std::uint32_t row_off,
                                         std::uint32_t nk,
                                         std::uint32_t nv,
                                         std::uint32_t vd,
                                         std::uint32_t K) {
        const std::uint32_t r = nv / nk;
        std::vector<float> dst(std::size_t{nv} * vd * K);
        for (std::uint32_t h = 0; h < nv; ++h) {
            const std::uint32_t g = ((h % r) * nk) + (h / r);
            std::memcpy(
                dst.data() + (std::size_t{h} * vd * K),
                src.data() + ((std::size_t{row_off} + (std::size_t{g} * vd)) * K),
                std::size_t{vd} * K * sizeof(float));
        }
        return dst;
    };
    const auto rope_permute_ref = [](std::vector<float>& rows,
                                     std::uint32_t n_heads,
                                     std::uint32_t hd,
                                     std::uint32_t stride,
                                     std::uint32_t r,
                                     std::uint32_t K) {
        const std::uint32_t non_rot = hd - r;
        const std::uint32_t half = r / 2U;
        std::vector<float> tmp(std::size_t{hd} * K);
        for (std::uint32_t h = 0; h < n_heads; ++h) {
            float* base = rows.data() + (std::size_t{h} * stride * K);
            for (std::uint32_t j = 0; j < non_rot; ++j) {
                std::memcpy(tmp.data() + (std::size_t{j} * K), base + (std::size_t{r + j} * K), K * sizeof(float));
            }
            for (std::uint32_t i = 0; i < half; ++i) {
                std::memcpy(
                    tmp.data() + (std::size_t{non_rot + 2U * i} * K), base + (std::size_t{i} * K), K * sizeof(float));
                std::memcpy(
                    tmp.data() + (std::size_t{non_rot + 2U * i + 1U} * K),
                    base + (std::size_t{i + half} * K),
                    K * sizeof(float));
            }
            std::memcpy(base, tmp.data(), tmp.size() * sizeof(float));
        }
    };
    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<ttiom::dense::MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& t : p.tensors) {
            plans.push_back(t.plan);
        }
        return ttiom::dense::dense_plan_digest(plans).hex();
    };

    // Fused GR + unfused QSA Backbone plan with heterogeneous Bfp8B + BF16 + explicit fidelity overrides.
    ttiom::models::qwen4::GgufPlanOptions default_fused;
    default_fused.gr_fused = true;
    default_fused.qsa_fused = false;
    const GgufUploadPlan base_plan = qwen4_gguf_plan(fused_set, args, false, default_fused);

    ttiom::models::qwen4::GgufPlanOptions bfp8_fused = default_fused;
    bfp8_fused.dense_override_for = [](ttiom::dense::MatrixRole role,
                                       std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
        using ttiom::dense::Fidelity;
        using ttiom::dense::LogicalFormat;
        using ttiom::dense::MatrixOverride;
        if (role == ttiom::dense::MatrixRole::Drafter) {
            if (name == "layers.2.self_attn.q_proj.weight" || name == "layers.2.self_attn.v_proj.weight" ||
                name == "layers.2.attn_hyper_connection.down_inject.weight" ||
                name == "mtp.hyper_connection_mixer.input_mix_weight_down.weight" ||
                name == "mtp.hyper_connection_mixer.input_mix_weight_up.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
            }
            return std::nullopt;
        }
        if (name == "layers.0.linear_attn.in_proj_qkv.weight") {
            return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
        }
        if (name == "layers.0.linear_attn.in_proj_z.weight" || name == "layers.0.linear_attn.out_proj.weight" ||
            name == "layers.0.mlp.shared_expert.gate_proj.weight" ||
            name == "layers.0.mlp.shared_expert.up_proj.weight" ||
            name == "layers.0.mlp.shared_expert.down_proj.weight" ||
            name == "layers.0.attn_hyper_connection.down_inject.weight" ||
            name == "layers.0.attn_hyper_connection.input_mix_weight_up.weight" ||
            name == "layers.1.self_attn.q_proj.weight" || name == "layers.1.self_attn.k_proj.weight" ||
            name == "layers.1.self_attn.v_proj.weight" || name == "layers.1.self_attn.o_proj.weight" ||
            name == "hyper_connection_mixer.input_mix_weight_down.weight" ||
            name == "hyper_connection_mixer.input_mix_weight_up.weight" || name == "lm_head.weight") {
            return MatrixOverride{.logical = LogicalFormat::Bfp8B};
        }
        return std::nullopt;
    };
    const GgufUploadPlan compact_fused = qwen4_gguf_plan(fused_set, args, false, bfp8_fused);
    const GgufUploadPlan compact_split = qwen4_gguf_plan(split_set, args, false, bfp8_fused);
    CHECK(digest_of(compact_fused) != digest_of(base_plan));

    // Ordinary Bfp8B keeps default HiFi4 unless overridden; explicit override sets HiFi2.
    CHECK(
        find_spec(compact_fused, "layers.0.linear_attn.in_proj_qkv.weight").plan.fidelity ==
        ttiom::dense::Fidelity::HiFi2);
    CHECK(
        find_spec(compact_fused, "layers.0.linear_attn.in_proj_z.weight").plan.fidelity ==
        ttiom::dense::Fidelity::HiFi4);
    CHECK(find_spec(compact_fused, "lm_head.weight").plan.fidelity == ttiom::dense::Fidelity::HiFi4);
    // Unaffected matrix (layer 1 shared expert gate_proj) stays BF16 and matches default plan byte-for-byte.
    {
        const auto& base_sp = find_spec(base_plan, "layers.1.mlp.shared_expert.gate_proj.weight");
        const auto& comp_sp = find_spec(compact_fused, "layers.1.mlp.shared_expert.gate_proj.weight");
        CHECK(comp_sp.dtype == ttnn::DataType::BFLOAT16);
        std::vector<std::byte> a, b;
        base_sp.produce_pages(fused_set, 0, base_sp.cols, a);
        comp_sp.produce_pages(fused_set, 0, comp_sp.cols, b);
        CHECK(a == b);
    }

    // 1. GDN qkv, z, out (fused and split sources match independent FP32 V-head un-reorder -> Bfp8B).
    {
        const auto raw_qkv = read_f32_tensor(fused_set, "blk.0.attn_qkv_gate.weight");
        std::vector<float> qkv_ref(raw_qkv.begin(), raw_qkv.begin() + std::size_t{MiniCfg::qkv_dim} * MiniCfg::hidden);
        const auto v_reord =
            vhead_unreorder_rows(raw_qkv, 2U * MiniCfg::k_dim, MiniCfg::nk, MiniCfg::nv, MiniCfg::vd, MiniCfg::hidden);
        std::memcpy(
            qkv_ref.data() + (std::size_t{2U * MiniCfg::k_dim} * MiniCfg::hidden),
            v_reord.data(),
            v_reord.size() * sizeof(float));
        std::vector<std::byte> exp_qkv, got_fused, got_split;
        ttiom::dense::tilize_kn_f32_to_bfp8(qkv_ref, MiniCfg::hidden, MiniCfg::qkv_dim, MiniCfg::qkv_dim, exp_qkv);
        find_spec(compact_fused, "layers.0.linear_attn.in_proj_qkv.weight")
            .produce_pages(fused_set, 0, MiniCfg::qkv_dim, got_fused);
        find_spec(compact_split, "layers.0.linear_attn.in_proj_qkv.weight")
            .produce_pages(split_set, 0, MiniCfg::qkv_dim, got_split);
        CHECK(got_fused == exp_qkv);
        CHECK(got_split == exp_qkv);

        const auto z_ref =
            vhead_unreorder_rows(raw_qkv, MiniCfg::qkv_dim, MiniCfg::nk, MiniCfg::nv, MiniCfg::vd, MiniCfg::hidden);
        std::vector<std::byte> exp_z, got_zf, got_zs;
        ttiom::dense::tilize_kn_f32_to_bfp8(z_ref, MiniCfg::hidden, MiniCfg::v_dim, MiniCfg::v_dim, exp_z);
        find_spec(compact_fused, "layers.0.linear_attn.in_proj_z.weight")
            .produce_pages(fused_set, 0, MiniCfg::v_dim, got_zf);
        find_spec(compact_split, "layers.0.linear_attn.in_proj_z.weight")
            .produce_pages(split_set, 0, MiniCfg::v_dim, got_zs);
        CHECK(got_zf == exp_z);
        CHECK(got_zs == exp_z);

        const auto raw_out = read_f32_tensor(fused_set, "blk.0.ssm_out.weight");
        std::vector<float> out_ref(raw_out.size());
        const std::uint32_t r = MiniCfg::nv / MiniCfg::nk;
        for (std::uint32_t row = 0; row < MiniCfg::hidden; ++row) {
            for (std::uint32_t h = 0; h < MiniCfg::nv; ++h) {
                const std::uint32_t g = ((h % r) * MiniCfg::nk) + (h / r);
                std::memcpy(
                    out_ref.data() + (std::size_t{row} * MiniCfg::v_dim) + (std::size_t{h} * MiniCfg::vd),
                    raw_out.data() + (std::size_t{row} * MiniCfg::v_dim) + (std::size_t{g} * MiniCfg::vd),
                    MiniCfg::vd * sizeof(float));
            }
        }
        std::vector<std::byte> exp_out, got_out;
        ttiom::dense::tilize_kn_f32_to_bfp8(out_ref, MiniCfg::v_dim, MiniCfg::hidden, MiniCfg::hidden, exp_out);
        find_spec(compact_fused, "layers.0.linear_attn.out_proj.weight")
            .produce_pages(fused_set, 0, MiniCfg::hidden, got_out);
        CHECK(got_out == exp_out);
    }

    // 2. QSA unfused Q/K/V (FP32 RoPE -> Bfp8B) and O, fused vs split GGUF sources.
    {
        const std::uint32_t q_rows = 2U * MiniCfg::nh * MiniCfg::hd;
        const std::uint32_t kv_rows = MiniCfg::nkv * MiniCfg::hd;
        const auto raw_qkv = read_f32_tensor(fused_set, "blk.1.attn_qkv.weight");
        std::vector<float> q_ref(raw_qkv.begin(), raw_qkv.begin() + std::size_t{q_rows} * MiniCfg::hidden);
        rope_permute_ref(q_ref, MiniCfg::nh, MiniCfg::hd, 2U * MiniCfg::hd, MiniCfg::rope_r, MiniCfg::hidden);
        std::vector<std::byte> exp_q, got_qf, got_qs;
        ttiom::dense::tilize_kn_f32_to_bfp8(q_ref, MiniCfg::hidden, q_rows, q_rows, exp_q);
        find_spec(compact_fused, "layers.1.self_attn.q_proj.weight").produce_pages(fused_set, 0, q_rows, got_qf);
        find_spec(compact_split, "layers.1.self_attn.q_proj.weight").produce_pages(split_set, 0, q_rows, got_qs);
        CHECK(got_qf == exp_q);
        CHECK(got_qs == exp_q);

        std::vector<float> v_ref(
            raw_qkv.begin() + std::size_t{q_rows + kv_rows} * MiniCfg::hidden,
            raw_qkv.begin() + std::size_t{q_rows + 2U * kv_rows} * MiniCfg::hidden);
        std::vector<std::byte> exp_v, got_vf, got_vs;
        ttiom::dense::tilize_kn_f32_to_bfp8(v_ref, MiniCfg::hidden, kv_rows, kv_rows, exp_v);
        find_spec(compact_fused, "layers.1.self_attn.v_proj.weight").produce_pages(fused_set, 0, kv_rows, got_vf);
        find_spec(compact_split, "layers.1.self_attn.v_proj.weight").produce_pages(split_set, 0, kv_rows, got_vs);
        CHECK(got_vf == exp_v);
        CHECK(got_vs == exp_v);
    }

    // 3. GR fused (single x0.25 fold, tile-padded down_inject, final down, BankLocalNMajor up) and standalone GR.
    {
        const std::uint32_t n_raw = MiniCfg::hc_lowrank + MiniCfg::hc_count;  // 34 -> padded to 64
        const std::uint32_t n_tiles = (n_raw + 31U) / 32U;
        const std::uint32_t n_packed = n_tiles * 32U;
        const std::uint32_t kt = MiniCfg::K_hc / 32U;
        std::vector<float> di_ref = read_f32_tensor(fused_set, "blk.0.hc_attn_down_inject.weight");
        for (float& v : di_ref) {
            v *= 0.25f;
        }
        std::vector<std::byte> exp_di, got_dif, got_dis;
        ttiom::dense::tilize_kn_f32_to_bfp8(di_ref, MiniCfg::K_hc, n_raw, n_packed, exp_di);
        ttiom::ops::pack_gr_down_inplace(exp_di, ttiom::dense::kBfp8TileBytes, kt, n_tiles, 8U);
        find_spec(compact_fused, "layers.0.attn_hyper_connection.down_inject.weight")
            .produce_pages(fused_set, 0, n_packed, got_dif);
        find_spec(compact_split, "layers.0.attn_hyper_connection.down_inject.weight")
            .produce_pages(split_set, 0, n_packed, got_dis);
        CHECK(got_dif == exp_di);
        CHECK(got_dis == exp_di);

        std::vector<float> up_ref = read_f32_tensor(fused_set, "blk.0.hc_attn_up.weight");
        std::vector<std::byte> exp_up, got_up;
        ttiom::dense::tilize_kn_f32_to_bfp8(up_ref, MiniCfg::hc_lowrank, MiniCfg::K_hc, MiniCfg::K_hc, exp_up);
        const std::uint32_t up_kt = MiniCfg::hc_lowrank / 32U;
        const std::uint32_t up_nt = MiniCfg::K_hc / 32U;
        exp_up.resize(std::size_t{up_kt} * 8U * ((up_nt + 7U) / 8U) * ttiom::dense::kBfp8TileBytes, std::byte{0});
        ttiom::ops::pack_bank_local_nmajor_inplace(exp_up, ttiom::dense::kBfp8TileBytes, up_kt, up_nt, 8U);
        find_spec(compact_fused, "layers.0.attn_hyper_connection.input_mix_weight_up.weight")
            .produce_pages(fused_set, 0, MiniCfg::K_hc, got_up);
        CHECK(got_up == exp_up);

        // Standalone GR down_inject: no x0.25 fold, pitch-32 inject columns.
        ttiom::models::qwen4::GgufPlanOptions standalone_opts = bfp8_fused;
        standalone_opts.gr_fused = false;
        standalone_opts.qsa_fused = false;
        const GgufUploadPlan compact_standalone = qwen4_gguf_plan(split_set, args, false, standalone_opts);
        const std::uint32_t n_std = MiniCfg::hc_lowrank + (32U * MiniCfg::hc_count);
        const auto down_raw = read_f32_tensor(split_set, "blk.0.hc_attn_down.weight");
        const auto inj_raw = read_f32_tensor(split_set, "blk.0.hc_attn_inject.weight");
        std::vector<float> std_ref(std::size_t{n_std} * MiniCfg::K_hc, 0.0f);
        std::memcpy(std_ref.data(), down_raw.data(), down_raw.size() * sizeof(float));
        for (std::uint32_t s = 0; s < MiniCfg::hc_count; ++s) {
            std::memcpy(
                std_ref.data() + ((std::size_t{MiniCfg::hc_lowrank} + (32U * s)) * MiniCfg::K_hc),
                inj_raw.data() + (std::size_t{s} * MiniCfg::K_hc),
                MiniCfg::K_hc * sizeof(float));
        }
        std::vector<std::byte> exp_std, got_std;
        ttiom::dense::tilize_kn_f32_to_bfp8(std_ref, MiniCfg::K_hc, n_std, n_std, exp_std);
        find_spec(compact_standalone, "layers.0.attn_hyper_connection.down_inject.weight")
            .produce_pages(split_set, 0, n_std, got_std);
        CHECK(got_std == exp_std);
    }

    // 4. Shared Expert gate_proj + LM head (output.weight and tied token_embd.weight, partial tail + past-end chunk).
    {
        const auto se_ref = read_f32_tensor(fused_set, "blk.0.ffn_gate_shexp.weight");
        std::vector<std::byte> exp_se, got_se;
        ttiom::dense::tilize_kn_f32_to_bfp8(
            se_ref, MiniCfg::hidden, MiniCfg::shared_inter, MiniCfg::shared_inter, exp_se);
        find_spec(compact_fused, "layers.0.mlp.shared_expert.gate_proj.weight")
            .produce_pages(fused_set, 0, MiniCfg::shared_inter, got_se);
        CHECK(got_se == exp_se);

        const auto head_ref = read_f32_tensor(fused_set, "output.weight");
        const auto tied_ref = read_f32_tensor(split_set, "token_embd.weight");
        std::vector<std::byte> exp_tail, got_tail, exp_tied_tail, got_tied_tail, got_past;
        // vocab = 96; chunk [64, 128) has 32 valid rows + 32 zero-padded tail rows.
        ttiom::dense::tilize_kn_f32_to_bfp8(
            std::span<const float>(head_ref).subspan(
                std::size_t{64} * MiniCfg::hidden, std::size_t{32} * MiniCfg::hidden),
            MiniCfg::hidden,
            32U,
            64U,
            exp_tail);
        ttiom::dense::tilize_kn_f32_to_bfp8(
            std::span<const float>(tied_ref).subspan(
                std::size_t{64} * MiniCfg::hidden, std::size_t{32} * MiniCfg::hidden),
            MiniCfg::hidden,
            32U,
            64U,
            exp_tied_tail);
        find_spec(compact_fused, "lm_head.weight").produce_pages(fused_set, 64U, 64U, got_tail);
        find_spec(compact_split, "lm_head.weight").produce_pages(split_set, 64U, 64U, got_tied_tail);
        CHECK(got_tail == exp_tail);
        CHECK(got_tied_tail == exp_tied_tail);
        // Whole chunk past vocab must be all-zero BFP8_b tiles (1,088 B/tile).
        find_spec(compact_fused, "lm_head.weight").produce_pages(fused_set, 128U, 64U, got_past);
        CHECK(
            got_past ==
            std::vector<std::byte>((MiniCfg::hidden / 32U) * 2U * ttiom::dense::kBfp8TileBytes, std::byte{0}));
    }

    // 5. Drafter plan: unfused QSA (no BankLocalNMajor) + fused GR (FusedGrDown + BankOrder) at Bfp8B HiFi2.
    {
        const GgufUploadPlan drafter = qwen4_drafter_plan(fused_set, args, 2, bfp8_fused);
        const auto& dq = find_spec(drafter, "layers.2.self_attn.q_proj.weight");
        CHECK(dq.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(dq.plan.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(dq.plan.layout.kind == ttiom::dense::LayoutKind::Interleaved);
        CHECK_FALSE(static_cast<bool>(dq.device_spec));
        const auto& dv = find_spec(drafter, "layers.2.self_attn.v_proj.weight");
        CHECK(dv.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(dv.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        const auto& ddown = find_spec(drafter, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        CHECK(ddown.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(ddown.plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown);
        CHECK(
            ddown.plan.padded_bytes ==
            (MiniCfg::K_hc / 32U) * (MiniCfg::hc_lowrank / 32U) * ttiom::dense::kBfp8TileBytes);
    }
}

TEST_CASE("qwen4_gguf_plan: Bfp8B protected-site rejection, Q8 guard, and dense_stream fallback") {
    const ScopedFile q8_file{temp_dir() / "test_qwen4_bfp8_guards.gguf"};
    MiniCfg cfg;
    cfg.add_nextn = true;
    cfg.linear_type = Type::Q8_0;
    write_mini_qwen4(q8_file.path, cfg);
    const GgufSet set(q8_file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    // Protected families reject both Bfp8B and fidelity overrides.
    for (const char* protected_name :
         {"layers.1.self_attn.indexer.index_qk_proj.weight",
          "layers.0.mlp.gate.weight",
          "layers.0.mlp.shared_expert_gate.weight",
          "layers.0.linear_attn.in_proj_a.weight",
          "layers.0.linear_attn.in_proj_b.weight",
          "layers.0.linear_attn.norm.weight",
          "layers.0.linear_attn.conv1d.weight",
          "layers.0.attn_hyper_connection.hc_norm.weight"}) {
        CAPTURE(protected_name);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.dense_override_for = [protected_name](
                                      ttiom::dense::MatrixRole,
                                      std::string_view n) -> std::optional<ttiom::dense::MatrixOverride> {
            if (n == protected_name) {
                return ttiom::dense::MatrixOverride{.logical = ttiom::dense::LogicalFormat::Bfp8B};
            }
            return std::nullopt;
        };
        CHECK_THROWS_WITH_AS(
            (void)qwen4_gguf_plan(set, args, false, opts), doctest::Contains("protected"), std::invalid_argument);

        opts.dense_override_for = [protected_name](
                                      ttiom::dense::MatrixRole,
                                      std::string_view n) -> std::optional<ttiom::dense::MatrixOverride> {
            if (n == protected_name) {
                return ttiom::dense::MatrixOverride{.fidelity = ttiom::dense::Fidelity::HiFi2};
            }
            return std::nullopt;
        };
        CHECK_THROWS_WITH_AS(
            (void)qwen4_gguf_plan(set, args, false, opts), doctest::Contains("protected"), std::invalid_argument);
    }

    // Drafter protected mtp.fc_* reject Bfp8B.
    for (const char* mtp_name : {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
        CAPTURE(mtp_name);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.dense_override_for =
            [mtp_name](ttiom::dense::MatrixRole, std::string_view n) -> std::optional<ttiom::dense::MatrixOverride> {
            if (n == mtp_name) {
                return ttiom::dense::MatrixOverride{.logical = ttiom::dense::LogicalFormat::Bfp8B};
            }
            return std::nullopt;
        };
        CHECK_THROWS_WITH_AS(
            (void)qwen4_drafter_plan(set, args, 2, opts), doctest::Contains("protected"), std::invalid_argument);
    }

    // Explicit Bfp8B is not overwritten by Q8Code even on a Q8_0 tensor (output.weight) with qwen4.dense_q8_codes=true.
    {
        ttiom::models::qwen4::GgufPlanOptions q8_opts;
        q8_opts.policy = ttiom::dense::parse_dense_policy(true, false, false, true, "", "");
        const GgufUploadPlan q8_plan = qwen4_gguf_plan(set, args, false, q8_opts);
        CHECK(find_spec(q8_plan, "lm_head.weight").plan.logical == ttiom::dense::LogicalFormat::Q8Code);

        ttiom::models::qwen4::GgufPlanOptions opts = q8_opts;
        opts.dense_override_for = [](ttiom::dense::MatrixRole,
                                     std::string_view n) -> std::optional<ttiom::dense::MatrixOverride> {
            if (n == "lm_head.weight" || n == "layers.0.linear_attn.in_proj_z.weight") {
                return ttiom::dense::MatrixOverride{.logical = ttiom::dense::LogicalFormat::Bfp8B};
            }
            return std::nullopt;
        };
        const GgufUploadPlan p = qwen4_gguf_plan(set, args, false, opts);
        const auto& head = find_spec(p, "lm_head.weight");
        CHECK(head.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK_FALSE(head.q8.has_value());
        CHECK(head.plan.fallback_reason.find("explicit compact dtype takes precedence") != std::string::npos);
        // Non-matching dense_stream shape/format falls back before upload to WidthSharded with fallback reason.
        const auto& z = find_spec(p, "layers.0.linear_attn.in_proj_z.weight");
        CHECK(z.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(z.plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(z.plan.fallback_reason.find("qwen4.dense_stream: bank-order consumer unavailable") != std::string::npos);
    }
}

TEST_CASE("qwen4_gguf_plan: auto_bfp8 source types, mixed, protected, tied, fused, toggles and drafter") {
    using ttiom::dense::Fidelity;
    using ttiom::dense::LogicalFormat;
    using ttiom::dense::MatrixPlan;
    const auto collect_plans = [](const GgufUploadPlan& p) {
        std::vector<MatrixPlan> out;
        out.reserve(p.tensors.size());
        for (const auto& s : p.tensors) {
            out.push_back(s.plan);
        }
        return out;
    };

    // 1. Each approved source type (Q6_K, Q5_K, Q4_K, MXFP4) selects Bfp8B across eligible families while preserving
    // fidelity and leaving protected families (router, norms, conv, indexer, GDN a/b, mtp.fc_*) unchanged.
    for (const Type type : {Type::Q6_K, Type::Q5_K, Type::Q4_K, Type::MXFP4}) {
        CAPTURE(ttiom::gguf::type_name(type));
        const ScopedFile file{temp_dir() / "test_qwen4_auto_bfp8_approved.gguf"};
        MiniCfg cfg;
        cfg.fused = true;
        cfg.add_nextn = true;
        cfg.linear_type = type;
        cfg.all_dense_use_linear_type = true;
        write_mini_qwen4(file.path, cfg);

        const GgufSet set(file.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions off_opts;
        off_opts.gr_fused = true;
        ttiom::models::qwen4::GgufPlanOptions on_opts = off_opts;
        on_opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");

        const GgufUploadPlan p_off = qwen4_gguf_plan(set, args, false, off_opts);
        const GgufUploadPlan p_on = qwen4_gguf_plan(set, args, false, on_opts);
        CHECK(
            ttiom::dense::dense_plan_digest(collect_plans(p_off)) !=
            ttiom::dense::dense_plan_digest(collect_plans(p_on)));

        for (const char* eligible :
             {"lm_head.weight",
              "layers.0.linear_attn.in_proj_qkv.weight",
              "layers.0.linear_attn.in_proj_z.weight",
              "layers.0.linear_attn.out_proj.weight",
              "layers.1.self_attn.q_proj.weight",
              "layers.1.self_attn.k_proj.weight",
              "layers.1.self_attn.v_proj.weight",
              "layers.1.self_attn.o_proj.weight",
              "layers.0.attn_hyper_connection.down_inject.weight",
              "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
              "hyper_connection_mixer.input_mix_weight_down.weight",
              "hyper_connection_mixer.input_mix_weight_up.weight",
              "layers.0.mlp.shared_expert.gate_proj.weight",
              "layers.0.mlp.shared_expert.up_proj.weight",
              "layers.0.mlp.shared_expert.down_proj.weight"}) {
            CAPTURE(eligible);
            const auto& off_s = find_spec(p_off, eligible);
            const auto& on_s = find_spec(p_on, eligible);
            CHECK(off_s.dtype == ttnn::DataType::BFLOAT16);
            CHECK(off_s.plan.logical == LogicalFormat::Bf16);
            const bool quantized_here = off_s.rows % ttiom::gguf::traits(type).block_elems == 0U;
            if (quantized_here) {
                CHECK(on_s.dtype == ttnn::DataType::BFLOAT8_B);
                CHECK(on_s.plan.logical == LogicalFormat::Bfp8B);
                CHECK(on_s.plan.storage == ttnn::DataType::BFLOAT8_B);
            } else {
                CHECK(on_s.dtype == ttnn::DataType::BFLOAT16);
                CHECK(on_s.plan.logical == LogicalFormat::Bf16);
            }
            CHECK(on_s.plan.fidelity == off_s.plan.fidelity);
            CHECK(on_s.plan.fallback_reason.empty());
        }

        for (const char* prot :
             {"layers.0.mlp.gate.weight",
              "layers.0.mlp.shared_expert_gate.weight",
              "layers.0.linear_attn.in_proj_a.weight",
              "layers.0.linear_attn.in_proj_b.weight",
              "layers.0.linear_attn.conv1d.weight",
              "layers.0.linear_attn.norm.weight",
              "layers.1.self_attn.indexer.index_qk_proj.weight",
              "hyper_connection_mixer.hc_norm.weight"}) {
            CAPTURE(prot);
            const auto& on_s = find_spec(p_on, prot);
            CHECK(on_s.dtype == ttnn::DataType::BFLOAT16);
            CHECK(on_s.plan.logical == LogicalFormat::Bf16);
            CHECK(on_s.plan.fallback_reason.empty());
        }
    }

    // 2. Unchanged Q8_0, BF16, F16, F32 and I-quants (IQ4_XS, IQ4_NL, IQ2_XXS) stay Bf16 with auto_bfp8=true.
    for (const Type type : {Type::Q8_0, Type::BF16, Type::F16, Type::F32, Type::IQ4_XS, Type::IQ4_NL, Type::IQ2_XXS}) {
        CAPTURE(ttiom::gguf::type_name(type));
        const ScopedFile file{temp_dir() / "test_qwen4_auto_bfp8_ineligible.gguf"};
        MiniCfg cfg;
        cfg.linear_type = type;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions off_opts;
        ttiom::models::qwen4::GgufPlanOptions on_opts;
        on_opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan p_off = qwen4_gguf_plan(set, args, false, off_opts);
        const GgufUploadPlan p_on = qwen4_gguf_plan(set, args, false, on_opts);
        CHECK(
            ttiom::dense::dense_plan_digest(collect_plans(p_off)) ==
            ttiom::dense::dense_plan_digest(collect_plans(p_on)));
        const auto& head = find_spec(p_on, "lm_head.weight");
        CHECK(head.dtype == ttnn::DataType::BFLOAT16);
        CHECK(head.plan.logical == LogicalFormat::Bf16);
        CHECK(head.plan.fallback_reason.empty());
    }

    // 3. Tied lm_head resolves from token_embd.weight: BF16 token_embd stays Bf16; Q6_K token_embd becomes Bfp8B.
    {
        const ScopedFile file{temp_dir() / "test_qwen4_auto_bfp8_tied.gguf"};
        MiniCfg cfg;
        cfg.tied_head = true;
        cfg.linear_type = Type::Q6_K;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan p = qwen4_gguf_plan(set, args, false, opts);
        CHECK(find_spec(p, "lm_head.weight").dtype == ttnn::DataType::BFLOAT16);
        CHECK(find_spec(p, "lm_head.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(find_spec(p, "layers.0.mlp.shared_expert.gate_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);

        cfg.emb_uses_linear_type = true;
        write_mini_qwen4(file.path, cfg);
        const GgufSet tied_q6_set(file.path);
        const GgufUploadPlan p_q6 = qwen4_gguf_plan(tied_q6_set, Qwen4Args::from_gguf(tied_q6_set), false, opts);
        const auto& tied_head = find_spec(p_q6, "lm_head.weight");
        CHECK(tied_head.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(tied_head.plan.logical == LogicalFormat::Bfp8B);
        CHECK(tied_head.plan.fallback_reason.empty());
    }

    // 4. Split vs fused inputs, independent toggles (auto_bfp8 + q8_codes + head shortlist + dense_override_for).
    {
        const ScopedFile file{temp_dir() / "test_qwen4_auto_bfp8_toggles.gguf"};
        MiniCfg cfg;
        cfg.fused = false;
        cfg.linear_type = Type::Q6_K;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);

        // Head shortlist takes precedence over auto_bfp8.
        ttiom::models::qwen4::GgufPlanOptions short_opts;
        short_opts.head_dtype = ttnn::DataType::BFLOAT4_B;
        short_opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan p_short = qwen4_gguf_plan(set, args, false, short_opts);
        const auto& head_short = find_spec(p_short, "lm_head.weight");
        CHECK(head_short.dtype == ttnn::DataType::BFLOAT4_B);
        CHECK(head_short.plan.logical == LogicalFormat::Bfp4B);
        CHECK(head_short.plan.fidelity == Fidelity::LoFi);
        CHECK(
            head_short.plan.fallback_reason.find("qwen4.dense_auto_bfp8: head shortlist dtype takes precedence") !=
            std::string::npos);

        // Explicit Bf16 override takes precedence over auto_bfp8 without a fallback reason.
        ttiom::models::qwen4::GgufPlanOptions ov_opts;
        ov_opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        ov_opts.dense_override_for = [](ttiom::dense::MatrixRole,
                                        std::string_view n) -> std::optional<ttiom::dense::MatrixOverride> {
            if (n == "lm_head.weight") {
                return ttiom::dense::MatrixOverride{.logical = LogicalFormat::Bf16};
            }
            return std::nullopt;
        };
        const GgufUploadPlan p_ov = qwen4_gguf_plan(set, args, false, ov_opts);
        const auto& head_ov = find_spec(p_ov, "lm_head.weight");
        CHECK(head_ov.dtype == ttnn::DataType::BFLOAT16);
        CHECK(head_ov.plan.logical == LogicalFormat::Bf16);
        CHECK(head_ov.plan.fallback_reason.empty());
        // Other Q6_K tensors still promote to Bfp8B.
        CHECK(find_spec(p_ov, "layers.0.mlp.shared_expert.gate_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);

        // Turning off auto_bfp8 while q8_codes stays on restores Bf16 for Q6_K without affecting q8_codes.
        ttiom::models::qwen4::GgufPlanOptions both_opts;
        both_opts.policy = ttiom::dense::parse_dense_policy(false, false, true, true, "", "");
        ttiom::models::qwen4::GgufPlanOptions q8_only_opts;
        q8_only_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
        const GgufUploadPlan p_both = qwen4_gguf_plan(set, args, false, both_opts);
        const GgufUploadPlan p_q8 = qwen4_gguf_plan(set, args, false, q8_only_opts);
        CHECK(find_spec(p_both, "lm_head.weight").plan.logical == LogicalFormat::Bfp8B);
        CHECK(find_spec(p_q8, "lm_head.weight").plan.logical == LogicalFormat::Bf16);
    }

    // 5. Mixed-source split GR down_inject (Q6_K down + BF16 inject) preserves Bf16 and records mixed-source reason.
    {
        const ScopedFile file{temp_dir() / "test_qwen4_auto_bfp8_mixed_gr.gguf"};
        MiniCfg cfg;
        cfg.fused = false;
        cfg.linear_type = Type::Q6_K;
        cfg.mixed_gr_down_inject = true;
        write_mini_qwen4(file.path, cfg);
        const GgufSet set(file.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan p = qwen4_gguf_plan(set, args, false, opts);
        const auto& gr_di = find_spec(p, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK(gr_di.dtype == ttnn::DataType::BFLOAT16);
        CHECK(gr_di.plan.logical == LogicalFormat::Bf16);
        CHECK(
            gr_di.plan.fallback_reason.find("qwen4.dense_auto_bfp8: mixed source types (Q6_K,BF16)") !=
            std::string::npos);
    }

    // 6. Drafter protected mtp.fc_* stay BF16 even on Q6_K while gr_hc and shared_expert promote to Bfp8B.
    {
        const ScopedFile file{temp_dir() / "test_qwen4_auto_bfp8_drafter.gguf"};
        MiniCfg cfg;
        cfg.add_nextn = true;
        cfg.drafter_only = true;
        cfg.linear_type = Type::Q6_K;
        cfg.all_dense_use_linear_type = true;
        write_mini_qwen4(file.path, cfg);
        const GgufSet mtp(file.path, GgufSet::Contents::drafter);
        const ScopedFile full_file{temp_dir() / "test_qwen4_auto_bfp8_drafter_full.gguf"};
        MiniCfg full_cfg;
        full_cfg.add_nextn = true;
        write_mini_qwen4(full_file.path, full_cfg);
        const Qwen4Args args = Qwen4Args::from_gguf(GgufSet(full_file.path));

        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        opts.policy = ttiom::dense::parse_dense_policy(false, false, true, false, "", "");
        const GgufUploadPlan dp = qwen4_drafter_plan(mtp, args, 2, opts);
        CHECK(find_spec(dp, "layers.2.mlp.shared_expert.gate_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(find_spec(dp, "layers.2.self_attn.q_proj.weight").dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(find_spec(dp, "mtp.fc_embedding.weight").dtype == ttnn::DataType::BFLOAT16);
        CHECK(find_spec(dp, "mtp.fc_hidden.weight").dtype == ttnn::DataType::BFLOAT16);
        CHECK(find_spec(dp, "mtp.fc_embedding.weight").plan.fallback_reason.empty());
        CHECK(find_spec(dp, "mtp.fc_hidden.weight").plan.fallback_reason.empty());
    }
}

TEST_CASE("qwen4_gguf_plan: BF16 dense_lossy per-family, combined sets, tied head, fused QSA V, non-BF16 and digests") {
    using ttiom::dense::Fidelity;
    using ttiom::dense::LogicalFormat;
    using ttiom::dense::MatrixPlan;
    using ttiom::dense::parse_dense_policy;

    const ScopedFile bf16_file{temp_dir() / "test_qwen4_lossy_bf16.gguf"};
    const ScopedFile tied_file{temp_dir() / "test_qwen4_lossy_tied.gguf"};
    const ScopedFile q4_file{temp_dir() / "test_qwen4_lossy_q4.gguf"};

    MiniCfg cfg;
    cfg.fused = true;  // single-tensor QSA attn_qkv.weight & GDN attn_qkv_gate.weight
    cfg.add_nextn = true;
    cfg.linear_type = Type::BF16;
    write_mini_qwen4(bf16_file.path, cfg);

    MiniCfg tied_cfg = cfg;
    tied_cfg.tied_head = true;
    write_mini_qwen4(tied_file.path, tied_cfg);

    MiniCfg q4_cfg = cfg;
    q4_cfg.linear_type = Type::Q4_K;
    write_mini_qwen4(q4_file.path, q4_cfg);

    const GgufSet bf16_set(bf16_file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(bf16_set);

    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& t : p.tensors) {
            plans.push_back(t.plan);
        }
        return ttiom::dense::dense_plan_digest(plans).hex();
    };

    // 1. Each of the 9 families alone: only that family changes; unselected & protected stay BF16.
    for (const std::string_view family :
         {"qsa_k", "lm_head", "gdn_z", "gdn_qkv", "gdn_out", "qsa_q", "gr_hc", "qsa_o", "shared"}) {
        CAPTURE(family);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        opts.policy = parse_dense_policy(false, false, false, false, family, "");
        const GgufUploadPlan plan = qwen4_gguf_plan(bf16_set, args, false, opts);
        int matched = 0;
        for (const auto& spec : plan.tensors) {
            CAPTURE(spec.internal_name);
            CHECK(spec.dtype == spec.plan.storage);
            if (spec.plan.family == family) {
                ++matched;
                if (family == "shared") {
                    CHECK(spec.plan.logical == LogicalFormat::Q8Code);
                    CHECK(spec.plan.storage == ttnn::DataType::BFLOAT8_B);
                    CHECK(spec.plan.fidelity == Fidelity::HiFi4);
                    CHECK(spec.q8.has_value());
                } else {
                    CHECK(spec.plan.logical == LogicalFormat::Bfp8B);
                    CHECK(spec.plan.storage == ttnn::DataType::BFLOAT8_B);
                    CHECK(spec.plan.fidelity == Fidelity::HiFi4);
                    CHECK_FALSE(spec.q8.has_value());
                    std::vector<std::byte> pages;
                    spec.produce_pages(bf16_set, 0U, spec.cols, pages);
                    CHECK_FALSE(pages.empty());
                    CHECK(pages.size() % ttiom::dense::kBfp8TileBytes == 0U);
                }
            } else {
                CHECK(spec.plan.logical == LogicalFormat::Bf16);
                CHECK(spec.plan.storage == ttnn::DataType::BFLOAT16);
                CHECK_FALSE(spec.q8.has_value());
            }
        }
        CHECK(matched > 0);
    }

    // 2. Both approved 9-family sets (ordinary & lower fidelity) on fused and unfused paths.
    const std::string_view kAll9 = "qsa_k,lm_head,gdn_z,gdn_qkv,gdn_out,qsa_q,gr_hc,qsa_o,shared";
    const std::string_view kLowerFid =
        "qsa_k=hifi2,lm_head=lofi,gdn_z=hifi2,gdn_qkv=hifi2,gdn_out=hifi2,qsa_q=hifi2,gr_hc=hifi2,qsa_o=hifi2";
    for (const bool fused : {true, false}) {
        CAPTURE(fused);
        ttiom::models::qwen4::GgufPlanOptions base_opts;
        base_opts.gr_fused = fused;
        const GgufUploadPlan def_plan = qwen4_gguf_plan(bf16_set, args, false, base_opts);

        ttiom::models::qwen4::GgufPlanOptions ord_opts = base_opts;
        ord_opts.policy = parse_dense_policy(false, false, false, false, kAll9, "");
        const GgufUploadPlan ord_plan = qwen4_gguf_plan(bf16_set, args, false, ord_opts);

        ttiom::models::qwen4::GgufPlanOptions low_opts = base_opts;
        low_opts.policy = parse_dense_policy(false, false, false, false, kAll9, kLowerFid);
        const GgufUploadPlan low_plan = qwen4_gguf_plan(bf16_set, args, false, low_opts);

        CHECK(digest_of(def_plan) != digest_of(ord_plan));
        CHECK(digest_of(ord_plan) != digest_of(low_plan));

        // Single-tensor QSA attn_qkv: q_proj & k_proj are Bfp8B, v_proj stays BF16.
        CHECK(find_spec(low_plan, "layers.1.self_attn.q_proj.weight").plan.logical == LogicalFormat::Bfp8B);
        CHECK(find_spec(low_plan, "layers.1.self_attn.q_proj.weight").plan.fidelity == Fidelity::HiFi2);
        CHECK(find_spec(low_plan, "layers.1.self_attn.k_proj.weight").plan.logical == LogicalFormat::Bfp8B);
        CHECK(find_spec(low_plan, "layers.1.self_attn.k_proj.weight").plan.fidelity == Fidelity::HiFi2);
        CHECK(find_spec(low_plan, "layers.1.self_attn.v_proj.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(find_spec(low_plan, "layers.1.self_attn.v_proj.weight").dtype == ttnn::DataType::BFLOAT16);

        // Protected tensors stay BF16 HiFi4.
        for (const char* keep :
             {"layers.0.linear_attn.in_proj_a.weight",
              "layers.0.linear_attn.in_proj_b.weight",
              "layers.1.self_attn.indexer.index_qk_proj.weight",
              "layers.0.mlp.gate.weight",
              "layers.0.mlp.shared_expert_gate.weight"}) {
            const auto& s = find_spec(low_plan, keep);
            CHECK(s.plan.logical == LogicalFormat::Bf16);
            CHECK(s.dtype == ttnn::DataType::BFLOAT16);
            CHECK(s.plan.fidelity == Fidelity::HiFi4);
        }

        // lm_head is Bfp8B LoFi; shared is Q8Code HiFi4 even with dense_q8_codes=false.
        const auto& head = find_spec(low_plan, "lm_head.weight");
        CHECK(head.plan.logical == LogicalFormat::Bfp8B);
        CHECK(head.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(head.plan.fidelity == Fidelity::LoFi);
        const auto& sh = find_spec(low_plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        CHECK(sh.plan.logical == LogicalFormat::Q8Code);
        CHECK(sh.plan.fidelity == Fidelity::HiFi4);
        CHECK(sh.q8.has_value());
    }

    // 3. Tied lm_head: lm_head.weight resolves Bfp8B while EmbeddingTable::load still yields BF16 rows.
    {
        const GgufSet tied_set(tied_file.path);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.policy = parse_dense_policy(false, false, false, false, "lm_head", "lm_head=lofi");
        const GgufUploadPlan plan = qwen4_gguf_plan(tied_set, Qwen4Args::from_gguf(tied_set), false, opts);
        const auto& head = find_spec(plan, "lm_head.weight");
        CHECK(head.plan.logical == LogicalFormat::Bfp8B);
        CHECK(head.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(head.plan.fidelity == Fidelity::LoFi);
        std::vector<std::byte> head_pages;
        head.produce_pages(tied_set, 0U, head.cols, head_pages);
        CHECK(head_pages.size() == (MiniCfg::hidden / 32U) * (MiniCfg::vocab / 32U) * ttiom::dense::kBfp8TileBytes);
        const ttiom::dense::EmbeddingTable emb = ttiom::dense::EmbeddingTable::load(tied_set);
        CHECK(emb.vocab() == static_cast<int>(MiniCfg::vocab));
        CHECK(emb.row_bytes() == MiniCfg::hidden * 2U);
    }

    // 4. Non-BF16 (Q4_K) tensors are untouched by dense_lossy.
    {
        const GgufSet q4_set(q4_file.path);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.policy = parse_dense_policy(false, false, false, false, kAll9, kLowerFid);
        const GgufUploadPlan plan = qwen4_gguf_plan(q4_set, Qwen4Args::from_gguf(q4_set), false, opts);
        // MiniCfg puts linear_type on shared_expert.gate_proj and lm_head (output.weight).
        const auto& head = find_spec(plan, "lm_head.weight");
        CHECK(head.plan.logical == LogicalFormat::Bf16);
        CHECK(head.dtype == ttnn::DataType::BFLOAT16);
        CHECK(head.plan.fidelity == Fidelity::HiFi4);
        const auto& sh = find_spec(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        CHECK(sh.plan.logical == LogicalFormat::Bf16);
        CHECK_FALSE(sh.q8.has_value());
    }

    // 5. Drafter plan: mtp.fc_* stay BF16, mtp.hyper_connection_mixer.* follow gr_hc.
    {
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        opts.policy = parse_dense_policy(false, false, false, false, "gr_hc", "gr_hc=hifi2");
        const GgufUploadPlan drafter = qwen4_drafter_plan(bf16_set, args, 2, opts);
        CHECK(find_spec(drafter, "mtp.fc_embedding.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(find_spec(drafter, "mtp.fc_hidden.weight").plan.logical == LogicalFormat::Bf16);
        const auto& md = find_spec(drafter, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        CHECK(md.plan.logical == LogicalFormat::Bfp8B);
        CHECK(md.dtype == ttnn::DataType::BFLOAT8_B);
        CHECK(md.plan.fidelity == Fidelity::HiFi2);
    }
}

TEST_CASE("qwen4_gguf_plan: Q8-GATE explicit-off BF16 parity and combined q8_codes + auto_bfp8 plan") {
    using ttiom::dense::Fidelity;
    using ttiom::dense::LogicalFormat;
    using ttiom::dense::MatrixPlan;
    using ttiom::dense::parse_dense_policy;

    const ScopedFile q8_file{temp_dir() / "test_qwen4_q8_gate_q8.gguf"};
    MiniCfg cfg;
    cfg.fused = false;
    cfg.linear_type = Type::Q8_0;
    cfg.all_dense_use_linear_type = true;
    write_mini_qwen4(q8_file.path, cfg);

    const GgufSet set(q8_file.path);
    const Qwen4Args args = Qwen4Args::from_gguf(set);

    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& t : p.tensors) {
            plans.push_back(t.plan);
        }
        return ttiom::dense::dense_plan_digest(plans).hex();
    };

    // 1. Explicit dense_q8_codes=false with other precision controls disabled matches DensePolicy{} BF16 upload
    //    bitwise (plans and digest) with zero Q8Code or Bfp8B entries.
    ttiom::models::qwen4::GgufPlanOptions off_opts;
    off_opts.gr_fused = true;
    off_opts.policy = parse_dense_policy(false, false, false, false, "", "");
    ttiom::models::qwen4::GgufPlanOptions base_opts = off_opts;
    base_opts.policy = ttiom::dense::DensePolicy{};

    const GgufUploadPlan off_plan = qwen4_gguf_plan(set, args, false, off_opts);
    const GgufUploadPlan base_plan = qwen4_gguf_plan(set, args, false, base_opts);
    REQUIRE(off_plan.tensors.size() == base_plan.tensors.size());
    CHECK(digest_of(off_plan) == digest_of(base_plan));
    for (std::size_t i = 0; i < off_plan.tensors.size(); ++i) {
        CHECK_FALSE(off_plan.tensors[i].q8.has_value());
        CHECK(off_plan.tensors[i].plan.logical != LogicalFormat::Q8Code);
        CHECK(off_plan.tensors[i].plan.logical != LogicalFormat::Bfp8B);
        CHECK(off_plan.tensors[i].dtype == base_plan.tensors[i].dtype);
        CHECK(off_plan.tensors[i].plan.useful_bytes == base_plan.tensors[i].plan.useful_bytes);
    }

    // 2. Combined dense_q8_codes=true + dense_auto_bfp8=true activates Q8Code/HiFi4 on Q8_0 eligible families (never
    //    demoting Q8_0 to Bfp8B), keeps protected families BF16, and separates dense_plan_digest from off.
    ttiom::models::qwen4::GgufPlanOptions q8_only_opts = off_opts;
    q8_only_opts.policy = parse_dense_policy(false, false, false, true, "", "");
    ttiom::models::qwen4::GgufPlanOptions combined_opts = off_opts;
    combined_opts.policy = parse_dense_policy(false, false, true, true, "", "");

    const GgufUploadPlan q8_only_plan = qwen4_gguf_plan(set, args, false, q8_only_opts);
    const GgufUploadPlan combined_plan = qwen4_gguf_plan(set, args, false, combined_opts);

    CHECK(find_spec(combined_plan, "lm_head.weight").plan.logical == LogicalFormat::Q8Code);
    CHECK(find_spec(combined_plan, "layers.0.linear_attn.in_proj_qkv.weight").plan.logical == LogicalFormat::Q8Code);
    CHECK(find_spec(combined_plan, "layers.0.linear_attn.in_proj_qkv.weight").plan.fidelity == Fidelity::HiFi4);
    CHECK(
        find_spec(combined_plan, "layers.0.mlp.shared_expert.gate_proj.weight").plan.logical == LogicalFormat::Q8Code);
    CHECK(find_spec(combined_plan, "layers.0.mlp.shared_expert_gate.weight").plan.logical == LogicalFormat::Bf16);
    CHECK(find_spec(combined_plan, "layers.0.mlp.gate.weight").plan.logical == LogicalFormat::Bf16);

    const std::string d_off = digest_of(off_plan);
    const std::string d_q8 = digest_of(q8_only_plan);
    const std::string d_comb = digest_of(combined_plan);
    CHECK(d_off != d_q8);
    CHECK(d_q8 == d_comb);  // Q8_0-only GGUF: auto_bfp8 leaves Q8_0 untouched.
    CHECK(d_off != d_comb);
}

TEST_CASE("qwen4_gguf_plan: WEIGHTS-SWEEP combined toggle matrix across all six file source families") {
    using ttiom::dense::Fidelity;
    using ttiom::dense::LogicalFormat;
    using ttiom::dense::MatrixPlan;
    using ttiom::dense::parse_dense_policy;

    const auto digest_of = [](const GgufUploadPlan& p) {
        std::vector<MatrixPlan> plans;
        plans.reserve(p.tensors.size());
        for (const auto& t : p.tensors) {
            plans.push_back(t.plan);
        }
        return ttiom::dense::dense_plan_digest(plans).hex();
    };

    const auto check_protected_unchanged = [](const GgufUploadPlan& p) {
        for (const auto& t : p.tensors) {
            if (t.plan.family == "router" || t.plan.family == "engram" || t.plan.family == "qsa_indexer" ||
                t.plan.family == "gdn_ab" || t.plan.family == "norm" || t.plan.family == "conv" ||
                t.plan.family == "mtp") {
                CHECK(t.plan.logical != LogicalFormat::Bfp8B);
                CHECK(t.plan.logical != LogicalFormat::Q8Code);
            }
        }
    };

    // 1. BF16 dense (primary MXFP4 GGUF): auto_bfp8 and q8_codes leave BF16 unchanged; dense_lossy activates BF16 only.
    {
        const ScopedFile f{temp_dir() / "test_qwen4_ws_bf16.gguf"};
        MiniCfg cfg;
        cfg.fused = false;
        cfg.linear_type = Type::BF16;
        cfg.all_dense_use_linear_type = true;
        write_mini_qwen4(f.path, cfg);

        const GgufSet set(f.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;

        opts.policy = parse_dense_policy(false, false, false, false, "", "");
        const GgufUploadPlan p_off = qwen4_gguf_plan(set, args, false, opts);

        opts.policy = parse_dense_policy(true, false, true, false, "", "");
        const GgufUploadPlan p_def = qwen4_gguf_plan(set, args, false, opts);

        opts.policy = parse_dense_policy(true, false, true, true, "", "");
        const GgufUploadPlan p_q8 = qwen4_gguf_plan(set, args, false, opts);

        opts.policy = parse_dense_policy(true, false, true, false, "lm_head,shared", "lm_head=lofi");
        const GgufUploadPlan p_lossy = qwen4_gguf_plan(set, args, false, opts);

        CHECK(find_spec(p_def, "lm_head.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(digest_of(p_def) == digest_of(p_q8));
        CHECK(find_spec(p_lossy, "lm_head.weight").plan.logical == LogicalFormat::Bfp8B);
        CHECK(find_spec(p_lossy, "lm_head.weight").plan.fidelity == Fidelity::LoFi);
        CHECK(find_spec(p_lossy, "layers.0.mlp.shared_expert.gate_proj.weight").plan.logical == LogicalFormat::Q8Code);
        CHECK(find_spec(p_lossy, "layers.0.mlp.shared_expert.gate_proj.weight").plan.fidelity == Fidelity::HiFi4);
        CHECK(digest_of(p_def) != digest_of(p_lossy));
        check_protected_unchanged(p_off);
        check_protected_unchanged(p_def);
        check_protected_unchanged(p_lossy);
    }

    // 2. Q6_K and Q4_K dense (UD-Q4_K_XL / UD-Q6_K_XL): auto_bfp8 promotes eligible tensors to Bfp8B; q8_codes leaves
    //    K-quants on Bfp8B; protected families remain unchanged.
    for (const Type t : {Type::Q6_K, Type::Q4_K}) {
        const ScopedFile f{temp_dir() / ("test_qwen4_ws_kquant_" + std::to_string(static_cast<int>(t)) + ".gguf")};
        MiniCfg cfg;
        cfg.fused = false;
        cfg.linear_type = t;
        cfg.all_dense_use_linear_type = true;
        write_mini_qwen4(f.path, cfg);

        const GgufSet set(f.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;

        opts.policy = parse_dense_policy(false, false, false, false, "", "");
        const GgufUploadPlan p_off = qwen4_gguf_plan(set, args, false, opts);

        opts.policy = parse_dense_policy(true, false, true, false, "", "");
        const GgufUploadPlan p_def = qwen4_gguf_plan(set, args, false, opts);

        opts.policy = parse_dense_policy(true, false, true, true, "", "");
        const GgufUploadPlan p_q8 = qwen4_gguf_plan(set, args, false, opts);

        CHECK(find_spec(p_off, "lm_head.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(find_spec(p_def, "lm_head.weight").plan.logical == LogicalFormat::Bfp8B);
        CHECK(find_spec(p_q8, "lm_head.weight").plan.logical == LogicalFormat::Bfp8B);
        CHECK(digest_of(p_off) != digest_of(p_def));
        CHECK(digest_of(p_def) == digest_of(p_q8));
        check_protected_unchanged(p_def);
        check_protected_unchanged(p_q8);
    }

    // 3. IQ4_XS dense (UD-IQ4_XS I-quant tensors): auto_bfp8 and q8_codes never expand to I-quants.
    {
        const ScopedFile f{temp_dir() / "test_qwen4_ws_iq4xs.gguf"};
        MiniCfg cfg;
        cfg.fused = false;
        cfg.linear_type = Type::IQ4_XS;
        cfg.all_dense_use_linear_type = true;
        write_mini_qwen4(f.path, cfg);

        const GgufSet set(f.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;
        opts.policy = parse_dense_policy(true, true, true, true, "", "");
        const GgufUploadPlan p = qwen4_gguf_plan(set, args, false, opts);

        CHECK(find_spec(p, "lm_head.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(find_spec(p, "layers.0.linear_attn.in_proj_qkv.weight").plan.logical == LogicalFormat::Bf16);
        check_protected_unchanged(p);
    }

    // 4. Q8_0 dense (UD-Q8_K_XL / ggml-org Q8_0): combined default keeps BF16; q8_codes=true selects Q8Code/HiFi4;
    //    protected families stay unchanged across all combinations.
    {
        const ScopedFile f{temp_dir() / "test_qwen4_ws_q8.gguf"};
        MiniCfg cfg;
        cfg.fused = false;
        cfg.linear_type = Type::Q8_0;
        cfg.all_dense_use_linear_type = true;
        write_mini_qwen4(f.path, cfg);

        const GgufSet set(f.path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);
        ttiom::models::qwen4::GgufPlanOptions opts;
        opts.gr_fused = true;

        opts.policy = parse_dense_policy(true, false, true, false, "", "");
        const GgufUploadPlan p_def = qwen4_gguf_plan(set, args, false, opts);

        opts.policy = parse_dense_policy(true, true, true, true, "", "");
        const GgufUploadPlan p_q8_reord = qwen4_gguf_plan(set, args, false, opts);

        CHECK(find_spec(p_def, "lm_head.weight").plan.logical == LogicalFormat::Bf16);
        CHECK(find_spec(p_q8_reord, "lm_head.weight").plan.logical == LogicalFormat::Q8Code);
        CHECK(find_spec(p_q8_reord, "lm_head.weight").plan.fidelity == Fidelity::HiFi4);
        CHECK(digest_of(p_def) != digest_of(p_q8_reord));
        check_protected_unchanged(p_def);
        check_protected_unchanged(p_q8_reord);
    }
}

namespace {

struct MiniQ8CardData {
    // Raw GGML Q8_0 blocks [N, K] for selected tensors, used as the independent ground truth.
    std::vector<std::byte> ssm_beta_q8;
    std::vector<std::byte> ssm_alpha_q8;
    std::vector<std::byte> indexer_qk_q8;
    std::vector<std::byte> ple_kv_q8;
    std::vector<std::byte> eh_proj_q8;
    std::vector<std::byte> lm_head_q8;
};

// Builds deterministic GGML Q8_0 blocks for [N, K] (row-major: row n has K/32 34-byte blocks).
// When include_neg128 is true, block (n=0, k_tile=0) uses all-even codes containing -128 (triggers exponent 134).
std::vector<std::byte> make_q8_0_blocks(
    std::uint32_t K, std::uint32_t N, std::uint32_t seed, bool include_neg128 = false) {
    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> out(std::size_t{N} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t kb = 0; kb < kt; ++kb) {
            std::byte* blk = out.data() + ((std::size_t{n} * kt + kb) * ttiom::ops::kQ8BlockBytes);
            const float scale = 0.0625f * static_cast<float>(((seed + n * 5U + kb * 3U) % 15U) + 1U);
            const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(scale);
            std::memcpy(blk, &d_bits, sizeof(d_bits));
            for (std::uint32_t i = 0; i < 32U; ++i) {
                std::int8_t q = 0;
                if (include_neg128 && kb == 0U && i == 0U && n < 16U) {
                    q = (n == 0U) ? static_cast<std::int8_t>(-128)
                                  : static_cast<std::int8_t>((static_cast<int>(n % 15U) - 7) * 2);
                } else {
                    const int raw = static_cast<int>((seed * 7U + n * 13U + kb * 17U + i * 11U) % 255U) - 127;
                    q = static_cast<std::int8_t>(raw);
                }
                blk[2U + i] = static_cast<std::byte>(q);
            }
        }
    }
    return out;
}

// Reference value for (k, n) from raw GGML Q8_0 blocks [N, K]: bfloat16(float(q) * float(fp16_scale)).
std::uint16_t ref_q8_0_bf16(std::span<const std::byte> raw_q8, std::uint32_t K, std::uint32_t k, std::uint32_t n) {
    const std::uint32_t kt = K / 32U;
    const std::byte* blk = raw_q8.data() + ((std::size_t{n} * kt + (k / 32U)) * ttiom::ops::kQ8BlockBytes);
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk, sizeof(d_bits));
    const auto q = static_cast<std::int8_t>(blk[2U + (k % 32U)]);
    const float val = static_cast<float>(q) * ttiom::ops::q8_widen_binary16(d_bits);
    return ttiom::dense::float_to_bf16_finite(val);
}

// Writes a compact synthetic GGUF-sourced Card File where wired, unwired, and K-sliced dense tensors are
// TTIOM_Q8_CODE_SCALE in bank_local_nmajor layout under bulk_dense=HiFi2, lm_head=LoFi.
MiniQ8CardData write_mini_q8_card_file(const fs::path& path) {
    using json = nlohmann::json;
    constexpr std::uint64_t kAlign = 4096;
    constexpr std::uint32_t kBanks = 8;
    constexpr std::uint32_t kHidden = 64;
    constexpr std::uint32_t kHcCount = 4;
    constexpr std::uint32_t kHcLowrank = 32;
    constexpr std::uint32_t kKHc = kHidden * kHcCount;  // 256 (kt=8, divisible by kBanks=8 for fused_gr_down)
    constexpr std::uint32_t kVocab = 3200;              // 100 tiles -> 7 chunks of 16 tiles (12 trailing zero tiles)
    constexpr std::uint32_t kExperts = 4;
    constexpr std::uint32_t kSharedInter = 32;
    constexpr std::uint32_t kNk = 2;
    constexpr std::uint32_t kNv = 4;
    constexpr std::uint32_t kKd = 16;
    constexpr std::uint32_t kVd = 16;
    constexpr std::uint32_t kKDim = kNk * kKd;            // 32
    constexpr std::uint32_t kVDim = kNv * kVd;            // 64
    constexpr std::uint32_t kQkvDim = 2 * kKDim + kVDim;  // 128
    constexpr std::uint32_t kNh = 2;
    constexpr std::uint32_t kNkv = 1;
    constexpr std::uint32_t kHd = 32;
    constexpr std::uint32_t kIxNh = 2;
    constexpr std::uint32_t kIxNkv = 1;
    constexpr std::uint32_t kIxHd = 32;  // (2 + 1) * 32 = 96 cols -> WidthSharded pads to 128 cols

    const auto align_up = [](std::uint64_t n, std::uint64_t a) { return ((n + a - 1U) / a) * a; };

    MiniQ8CardData data;
    data.ssm_beta_q8 = make_q8_0_blocks(kHidden, kNv, 1U, /*include_neg128=*/true);
    data.ssm_alpha_q8 = make_q8_0_blocks(kHidden, kNv, 2U, /*include_neg128=*/false);
    data.indexer_qk_q8 = make_q8_0_blocks(kHidden, (kIxNh + kIxNkv) * kIxHd, 3U, /*include_neg128=*/true);
    data.ple_kv_q8 = make_q8_0_blocks(kHidden, kKHc + kHidden, 4U, /*include_neg128=*/false);
    data.eh_proj_q8 = make_q8_0_blocks(2U * kHidden, kHidden, 6U, /*include_neg128=*/true);
    data.lm_head_q8 = make_q8_0_blocks(kHidden, kVocab, 7U, /*include_neg128=*/true);

    struct Entry {
        std::string name;
        std::uint32_t type_id = 0;
        std::vector<std::uint64_t> ne;
        std::vector<std::byte> payload;
    };
    json tensors_json = json::object();
    std::vector<Entry> tensors;

    auto add_q8_card =
        [&](const std::string& name, std::uint32_t K, std::uint32_t N, std::span<const std::byte> raw_q8 = {}) {
            const std::uint32_t kt = (K + 31U) / 32U;
            const std::uint32_t nt = (N + 31U) / 32U;
            const std::uint32_t nt_pb = (nt + kBanks - 1U) / kBanks;
            const std::uint64_t code_bytes_pb = std::uint64_t{kt} * nt_pb * ttiom::ops::kQ8CodeTileBytes;
            const std::uint64_t scale_off = align_up(code_bytes_pb, kAlign);
            const std::uint64_t scale_bytes_pb = std::uint64_t{kt} * nt_pb * ttiom::ops::kQ8ScaleStripBytes;
            const std::uint64_t stride = scale_off + align_up(scale_bytes_pb, kAlign);
            std::vector<std::byte> payload(std::size_t{kBanks} * stride, std::byte{0});

            if (!raw_q8.empty()) {
                // Pad N to multiple of 32 with zero Q8_0 rows for pack_q8_0_bank_local.
                const std::uint32_t n_pad = nt * 32U;
                std::vector<std::byte> padded_q8(std::size_t{n_pad} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
                std::memcpy(padded_q8.data(), raw_q8.data(), raw_q8.size());
                const auto geom = ttiom::ops::q8_code_geometry(kt * 32U, n_pad, kBanks);
                std::vector<std::byte> packed_code(geom.padded_code_bytes, std::byte{0});
                std::vector<std::byte> packed_scale(geom.padded_scale_bytes, std::byte{0});
                const auto err =
                    ttiom::ops::pack_q8_0_bank_local(padded_q8, kt * 32U, n_pad, kBanks, packed_code, packed_scale);
                REQUIRE_FALSE(err.has_value());
                // Rearrange [nl][b][kt] -> bank-contiguous [b][nl][kt] with per-bank stride and scale_off.
                const std::size_t code_row = std::size_t{kt} * ttiom::ops::kQ8CodeTileBytes;
                const std::size_t scale_row = std::size_t{kt} * ttiom::ops::kQ8ScaleStripBytes;
                for (std::uint32_t b = 0; b < kBanks; ++b) {
                    for (std::uint32_t nl = 0; nl < nt_pb; ++nl) {
                        const std::size_t src_idx = (std::size_t{nl} * kBanks) + b;
                        std::memcpy(
                            payload.data() + (std::size_t{b} * stride) + (std::size_t{nl} * code_row),
                            packed_code.data() + (src_idx * code_row),
                            code_row);
                        std::memcpy(
                            payload.data() + (std::size_t{b} * stride) + scale_off + (std::size_t{nl} * scale_row),
                            packed_scale.data() + (src_idx * scale_row),
                            scale_row);
                    }
                }
            }

            tensors_json[name] = {
                {"layout", "bank_local_nmajor"},
                {"banks", kBanks},
                {"kt", kt},
                {"nt", nt},
                {"nt_per_bank", nt_pb},
                {"bank_stride_bytes", stride},
                {"tile_bytes", ttiom::ops::kQ8CodeTileBytes},
                {"scale_offset_bytes", scale_off},
                {"group_k_tiles", 0},
                {"cols_per_worker", 0},
                {"transforms", json::array({"transpose_kn"})},
            };
            tensors.push_back(
                {name,
                 static_cast<std::uint32_t>(Type::TTIOM_Q8_CODE_SCALE),
                 {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
                 std::move(payload)});
        };

    auto add_q8_fused_gr_down = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        REQUIRE(kt % kBanks == 0U);
        const std::uint32_t kt_pb = kt / kBanks;
        const std::uint64_t code_bytes_pb = std::uint64_t{nt} * kt_pb * ttiom::ops::kQ8CodeTileBytes;
        const std::uint64_t scale_off = align_up(code_bytes_pb, kAlign);
        const std::uint64_t scale_bytes_pb = std::uint64_t{nt} * kt_pb * ttiom::ops::kQ8ScaleStripBytes;
        const std::uint64_t stride = scale_off + align_up(scale_bytes_pb, kAlign);
        tensors_json[name] = {
            {"layout", "fused_gr_down"},
            {"banks", kBanks},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", stride},
            {"tile_bytes", ttiom::ops::kQ8CodeTileBytes},
            {"scale_offset_bytes", scale_off},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(Type::TTIOM_Q8_CODE_SCALE),
             {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
             std::vector<std::byte>(std::size_t{kBanks} * stride, std::byte{0})});
    };

    auto add_std = [&](const std::string& name, Type type, std::vector<std::uint64_t> ne, float fill = 0.0f) {
        std::uint64_t elems = 1;
        for (std::uint64_t d : ne) {
            elems *= d;
        }
        std::vector<std::byte> payload;
        if (type == Type::F32) {
            payload = pack_f32(std::vector<float>(elems, fill));
        } else {
            payload = pack_bf16(std::vector<float>(elems, fill));
        }
        tensors.push_back({name, static_cast<std::uint32_t>(type), std::move(ne), std::move(payload)});
    };

    auto add_bf16_card = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        const std::uint64_t nbytes = std::uint64_t{kt} * nt * ttiom::dense::kBf16TileBytes;
        tensors_json[name] = {
            {"layout", "interleaved_tiles"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", nbytes},
            {"tile_bytes", ttiom::dense::kBf16TileBytes},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(Type::TTIOM_BF16_TILED),
             {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
             std::vector<std::byte>(nbytes, std::byte{0})});
    };

    auto add_card_exp = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = K / 32U;
        const std::uint32_t nt = N / 32U;
        const std::uint32_t pages = kt * nt;
        const std::uint64_t slot_bytes = std::uint64_t{pages} * 576U;
        tensors_json[name] = {
            {"layout", "slot_pages"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", slot_bytes},
            {"tile_bytes", 576},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"experts", kExperts},
            {"pages_per_slot", pages},
            {"transforms", json::array({"slot_pages_bfp4"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(Type::TTIOM_BFP4_B),
             {K, N, kExperts},
             std::vector<std::byte>(std::size_t{kExperts} * slot_bytes, std::byte{0})});
    };

    // Top tensors.
    add_std("token_embd.weight", Type::BF16, {kHidden, kVocab});
    add_q8_card("output.weight", kHidden, kVocab, data.lm_head_q8);
    add_std("output_hc_norm.weight", Type::F32, {kKHc}, 1.0f);
    add_q8_fused_gr_down("output_hc_down.weight", kKHc, kHcLowrank);
    add_q8_card("output_hc_up.weight", kHcLowrank, kKHc);

    // Layer 0 (GDN + Engram), Layer 1 (QSA), Layer 2 (Drafter QSA).
    for (std::uint32_t l = 0; l < 3U; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        for (const char* hc : {"hc_attn", "hc_ffn"}) {
            add_std(pfx + hc + "_norm.weight", Type::F32, {kKHc}, 1.0f);
            add_q8_fused_gr_down(pfx + hc + "_down_inject.weight", kKHc, kHcLowrank + kHcCount);
            add_q8_card(pfx + hc + "_up.weight", kHcLowrank, kKHc);
        }
        add_std(pfx + "ffn_gate_inp.weight", Type::BF16, {kHidden, kExperts});
        add_std(pfx + "ffn_gate_inp_shexp.weight", Type::F32, {kHidden}, 1.0f);
        add_q8_card(pfx + "ffn_gate_shexp.weight", kHidden, kSharedInter);
        add_q8_card(pfx + "ffn_up_shexp.weight", kHidden, kSharedInter);
        add_q8_card(pfx + "ffn_down_shexp.weight", kSharedInter, kHidden);
        add_card_exp(pfx + "ffn_gate_exps.weight", kHidden, kSharedInter);
        add_card_exp(pfx + "ffn_up_exps.weight", kHidden, kSharedInter);
        add_card_exp(pfx + "ffn_down_exps.weight", kSharedInter, kHidden);

        if (l == 0U) {
            add_q8_card(pfx + "attn_qkv.weight", kHidden, kQkvDim);
            add_q8_card(pfx + "attn_gate.weight", kHidden, kVDim);
            add_bf16_card(pfx + "ssm_conv1d.weight", 4, kQkvDim);
            add_std(pfx + "ssm_dt.bias", Type::F32, {kNv}, 0.0f);
            add_std(pfx + "ssm_a", Type::F32, {kNv}, -1.0f);
            add_q8_card(pfx + "ssm_beta.weight", kHidden, kNv, data.ssm_beta_q8);
            add_q8_card(pfx + "ssm_alpha.weight", kHidden, kNv, data.ssm_alpha_q8);
            add_std(pfx + "ssm_norm.weight", Type::F32, {kVd}, 1.0f);
            add_q8_card(pfx + "ssm_out.weight", kVDim, kHidden);
            // Engram on layer 0 (v2 fused ple_kv)
            add_q8_card(pfx + "ple_kv.weight", kHidden, kKHc + kHidden, data.ple_kv_q8);
            add_std(pfx + "ple_norm_key.weight", Type::F32, {kKHc}, 1.0f);
            add_std(pfx + "ple_norm_query.weight", Type::F32, {kKHc}, 1.0f);
            add_std(pfx + "ple_norm_conv.weight", Type::F32, {kKHc}, 1.0f);
            add_bf16_card(pfx + "ple_conv1d.weight", 4, kKHc);
        } else {
            add_q8_card(pfx + "attn_q.weight", kHidden, 2U * kNh * kHd);
            add_q8_card(pfx + "attn_k.weight", kHidden, kNkv * kHd);
            add_q8_card(pfx + "attn_v.weight", kHidden, kNkv * kHd);
            add_q8_card(pfx + "attn_output.weight", kNh * kHd, kHidden);
            add_std(pfx + "attn_q_norm.weight", Type::F32, {kHd}, 1.0f);
            add_std(pfx + "attn_k_norm.weight", Type::F32, {kHd}, 1.0f);
            add_q8_card(
                pfx + "indexer.index_qk_proj.weight",
                kHidden,
                (kIxNh + kIxNkv) * kIxHd,
                std::span<const std::byte>(data.indexer_qk_q8));
            add_std(pfx + "indexer.q_norm.weight", Type::F32, {kIxHd}, 1.0f);
            add_std(pfx + "indexer.k_norm.weight", Type::F32, {kIxHd}, 1.0f);
        }
    }

    // Drafter MTP top tensors (K-sliced eh_proj stored as TTIOM_Q8_CODE_SCALE).
    add_std("blk.2.nextn.enorm.weight", Type::F32, {kHidden}, 1.0f);
    add_std("blk.2.nextn.hnorm.weight", Type::F32, {kKHc}, 1.0f);
    add_q8_card("blk.2.nextn.eh_proj.weight", 2U * kHidden, kHidden, data.eh_proj_q8);
    add_std("blk.2.nextn.hc_head_norm.weight", Type::F32, {kKHc}, 1.0f);
    add_q8_fused_gr_down("blk.2.nextn.hc_head_down.weight", kKHc, kHcLowrank);
    add_q8_card("blk.2.nextn.hc_head_up.weight", kHcLowrank, kKHc);

    const json profile_json = {
        {"profile_name", "GGUF-Q8-Test"},
        {"cli_profile", "gguf-q8"},
        {"dense_dtype", "bfp8_b"},
        {"expert_dtype", "bfp4_b"},
        {"shared_expert_dtype", "q8_code"},
        {"kv_dtype", "bfp8_b"},
        {"index_dtype", "bfp8_b"},
        {"fp32_parts", json::array({"hc", "gdn_state", "qsa_softmax", "router"})},
        {"fidelity",
         {{"bulk_dense", "HiFi2"},
          {"shared_expert", "HiFi4"},
          {"small_dense", "HiFi4"},
          {"lm_head", "LoFi"},
          {"routed_experts", "LoFi"}}},
        {"overrides", json::object()},
        {"profile_sha256", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
    };
    const json device_json = {
        {"arch", "blackhole"},
        {"dram_banks", kBanks},
        {"worker_grid", json::array({11, 10})},
        {"harvesting", "p150a_11x10"},
        {"page_alignment", kAlign},
    };
    const json source_json = {
        {"source_file", "synthetic_gguf_q8"},
        {"source_format", "gguf"},
        {"source_sha256", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
        {"converter_commit", "test"},
        {"gptq", {{"enabled", false}}},
    };

    std::vector<std::uint8_t> out;
    auto push_u32 = [&](std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        out.insert(out.end(), p, p + sizeof(v));
    };
    auto push_u64 = [&](std::uint64_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        out.insert(out.end(), p, p + sizeof(v));
    };
    auto push_str = [&](std::string_view s) {
        push_u64(s.size());
        out.insert(
            out.end(),
            reinterpret_cast<const std::uint8_t*>(s.data()),
            reinterpret_cast<const std::uint8_t*>(s.data() + s.size()));
    };

    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3U);
    push_u64(tensors.size());
    const std::size_t kv_pos = out.size();
    push_u64(0U);

    std::uint64_t kv_count = 0;
    auto kv_str = [&](std::string_view k, std::string_view v) {
        push_str(k);
        push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::STRING));
        push_str(v);
        ++kv_count;
    };
    auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
        push_str(k);
        push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT32));
        push_u32(v);
        ++kv_count;
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        push_str(k);
        push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::FLOAT32));
        push_u32(std::bit_cast<std::uint32_t>(v));
        ++kv_count;
    };

    kv_str("general.architecture", "qwen4exp");
    kv_u32("general.alignment", static_cast<std::uint32_t>(kAlign));
    kv_u32("qwen4exp.embedding_length", kHidden);
    kv_u32("qwen4exp.hyper_connection.count", kHcCount);
    kv_u32("qwen4exp.hyper_connection.low_rank", kHcLowrank);
    kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_u32("qwen4exp.vocab_size", kVocab);
    kv_u32("qwen4exp.block_count", 3U);
    kv_u32("qwen4exp.nextn_predict_layers", 1U);
    kv_u32("qwen4exp.full_attention_interval", 2U);
    kv_u32("qwen4exp.ssm.group_count", kNk);
    kv_u32("qwen4exp.ssm.time_step_rank", kNv);
    kv_u32("qwen4exp.ssm.state_size", kVd);
    kv_u32("qwen4exp.ssm.inner_size", kVDim);
    kv_u32("qwen4exp.ssm.conv_kernel", 4U);
    kv_u32("qwen4exp.attention.head_count", kNh);
    kv_u32("qwen4exp.attention.head_count_kv", kNkv);
    kv_u32("qwen4exp.attention.key_length", kHd);
    kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    kv_u32("qwen4exp.rope.dimension_count", 8U);
    kv_u32("qwen4exp.attention.indexer.head_count", kIxNh);
    kv_u32("qwen4exp.attention.indexer.key_length", kIxHd);
    push_str("qwen4exp.attention.compress_ratios");
    push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
    push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::INT32));
    push_u64(3U);
    push_u32(0U);
    push_u32(4U);
    push_u32(4U);
    ++kv_count;
    kv_u32("qwen4exp.attention.indexer.top_k", 32U);
    kv_u32("qwen4exp.expert_count", kExperts);
    kv_u32("qwen4exp.expert_used_count", 2U);
    kv_u32("qwen4exp.expert_feed_forward_length", kSharedInter);
    kv_u32("qwen4exp.expert_shared_feed_forward_length", kSharedInter);
    push_str("qwen4exp.ple.layers");
    push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
    push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::INT32));
    push_u64(1U);
    push_u32(0U);
    ++kv_count;
    kv_u32("qwen4exp.embedding_length_per_layer_input", kHidden);
    kv_u32("qwen4exp.ple.conv_kernel", 4U);
    kv_u32("qwen4exp.ple.ngram_size", 3U);
    kv_u32("qwen4exp.ple.heads_per_ngram", 2U);
    kv_u32("qwen4exp.ple.eos_token_id", 0U);
    kv_u32("ttiom.card.layout_version", 2U);
    kv_str("ttiom.card.profile", profile_json.dump());
    kv_str("ttiom.card.device", device_json.dump());
    kv_str("ttiom.card.source", source_json.dump());
    kv_str("ttiom.card.tensors", tensors_json.dump());

    std::memcpy(out.data() + kv_pos, &kv_count, sizeof(kv_count));

    std::uint64_t rel_off = 0;
    for (const auto& t : tensors) {
        push_str(t.name);
        push_u32(static_cast<std::uint32_t>(t.ne.size()));
        for (std::uint64_t d : t.ne) {
            push_u64(d);
        }
        push_u32(t.type_id);
        push_u64(rel_off);
        rel_off += align_up(t.payload.size(), kAlign);
    }

    out.resize(align_up(out.size(), kAlign), 0U);
    for (const auto& t : tensors) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(t.payload.data());
        out.insert(out.end(), p, p + t.payload.size());
        out.resize(align_up(out.size(), kAlign), 0U);
    }

    fs::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    REQUIRE(f.good());
    return data;
}

void check_gguf_spec(const GgufTensorSpec& s) {
    CHECK(s.rows > 0U);
    CHECK(s.cols > 0U);
    CHECK_NOTHROW(ttiom::dense::validate_matrix_plan(s.plan));
    if (s.q8.has_value()) {
        const auto& q8 = *s.q8;
        CHECK(static_cast<bool>(q8.produce));
        CHECK(static_cast<bool>(q8.code_device_spec));
        CHECK(static_cast<bool>(q8.scale_device_spec));
        CHECK(static_cast<bool>(q8.fallback_produce_pages));
        CHECK(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
        CHECK(s.dtype == s.plan.storage);
        CHECK_NOTHROW(ttiom::dense::validate_matrix_plan(q8.fallback_plan));
        CHECK(q8.fallback_plan.logical != ttiom::dense::LogicalFormat::Q8Code);
        CHECK(q8.fallback_dtype == q8.fallback_plan.storage);
    } else {
        CHECK(s.plan.logical != ttiom::dense::LogicalFormat::Q8Code);
        CHECK(static_cast<bool>(s.produce_pages));
        CHECK(s.dtype == s.plan.storage);
    }
}

}  // namespace

TEST_CASE("qwen4_gguf_plan: card q8 wired families resolve Q8Code HiFi4 and unwired/K-sliced decode to BF16") {
    using ttiom::dense::Fidelity;
    using ttiom::dense::LayoutKind;
    using ttiom::dense::LogicalFormat;

    const ScopedFile f{temp_dir() / "test_qwen4_card_q8_wired_unwired.card.gguf"};
    const MiniQ8CardData data = write_mini_q8_card_file(f.path);

    const GgufSet set(f.path);
    REQUIRE(set.is_card_file());
    Qwen4Args args = Qwen4Args::from_gguf(set);
    args.ple_embed_dim = args.hidden_size;

    ttiom::models::qwen4::GgufPlanOptions opts{};
    opts.gr_fused = true;
    opts.qsa_fused = true;
    opts.engram_fused = true;
    opts.policy.stream = true;

    const GgufUploadPlan plan = qwen4_gguf_plan(set, args, /*engram=*/true, opts);
    REQUIRE(set.drafter_layer().has_value());
    const GgufUploadPlan drafter = qwen4_drafter_plan(set, args, *set.drafter_layer(), opts);

    // 1. All 10 wired Q8 families resolve to Q8Code / HiFi4 (FusedGrDown for hc_down_inject, BankOrder for the rest).
    {
        const GgufTensorSpec& di = find_spec(plan, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK(di.plan.logical == LogicalFormat::Q8Code);
        CHECK(di.plan.fidelity == Fidelity::HiFi4);
        CHECK(di.plan.layout.kind == LayoutKind::FusedGrDown);
        CHECK(di.cols == di.plan.layout.padded_cols);
        REQUIRE(di.q8.has_value());
        CHECK(di.q8->fallback_plan.layout.kind == LayoutKind::FusedGrDown);
        check_gguf_spec(di);
    }
    const std::vector<std::string_view> wired = {
        "layers.0.attn_hyper_connection.input_mix_weight_up.weight",  // gr_hc
        "layers.0.linear_attn.in_proj_qkv.weight",                    // gdn_qkv
        "layers.0.linear_attn.in_proj_z.weight",                      // gdn_z
        "layers.0.linear_attn.out_proj.weight",                       // gdn_out
        "layers.1.self_attn.q_proj.weight",                           // qsa_q
        "layers.1.self_attn.k_proj.weight",                           // qsa_k
        "layers.1.self_attn.v_proj.weight",                           // qsa_v
        "layers.1.self_attn.o_proj.weight",                           // qsa_o
        "layers.0.mlp.shared_expert.gate_proj.weight",                // shared
        "lm_head.weight",                                             // lm_head
    };
    for (const std::string_view name : wired) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(plan, name);
        CHECK(spec.plan.logical == LogicalFormat::Q8Code);
        CHECK(spec.plan.fidelity == Fidelity::HiFi4);
        CHECK(spec.plan.layout.kind == LayoutKind::BankOrder);
        CHECK(spec.q8.has_value());
        check_gguf_spec(spec);
    }

    // 2. Unwired Q8 families and K-sliced Drafter tensors skip attach_q8() and decode bit-exact to BF16.
    auto check_unwired_bf16 = [&](const GgufUploadPlan& p,
                                  std::string_view name,
                                  std::span<const std::byte> raw_q8,
                                  std::uint32_t src_K,
                                  std::uint32_t k_offset,
                                  std::uint32_t K,
                                  std::uint32_t N,
                                  std::uint32_t padded_cols) {
        CAPTURE(name);
        const GgufTensorSpec& spec = find_spec(p, name);
        CHECK_FALSE(spec.q8.has_value());
        CHECK(spec.dtype == ttnn::DataType::BFLOAT16);
        CHECK(spec.plan.logical == LogicalFormat::Bf16);
        check_gguf_spec(spec);

        std::vector<std::byte> pages;
        spec.produce_pages(set, 0U, padded_cols, pages);
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t pad_nt = (padded_cols + 31U) / 32U;
        REQUIRE(pages.size() == std::size_t{kt} * pad_nt * ttiom::dense::kBf16TileBytes);

        for (std::uint32_t k = 0; k < K; ++k) {
            for (std::uint32_t n = 0; n < pad_nt * 32U; ++n) {
                const std::uint16_t got = read_tiled_bf16(pages, pad_nt, k, n);
                const std::uint16_t expected =
                    (n < N) ? ref_q8_0_bf16(raw_q8, src_K, k_offset + k, n) : std::uint16_t{0};
                REQUIRE(got == expected);
            }
        }

        // Past-end slice returns all zeros.
        std::vector<std::byte> past_end;
        spec.produce_pages(set, ((N + 31U) / 32U) * 32U, 32U, past_end);
        REQUIRE(past_end.size() == std::size_t{kt} * ttiom::dense::kBf16TileBytes);
        for (std::byte b : past_end) {
            REQUIRE(b == std::byte{0});
        }
    };

    check_unwired_bf16(plan, "layers.0.linear_attn.in_proj_b.weight", data.ssm_beta_q8, 64U, 0U, 64U, 4U, 32U);
    check_unwired_bf16(plan, "layers.0.linear_attn.in_proj_a.weight", data.ssm_alpha_q8, 64U, 0U, 64U, 4U, 32U);
    check_unwired_bf16(
        drafter, "layers.2.self_attn.indexer.index_qk_proj.weight", data.indexer_qk_q8, 64U, 0U, 64U, 96U, 128U);
    check_unwired_bf16(plan, "layers.0.ple.kv_proj.weight", data.ple_kv_q8, 64U, 0U, 64U, 320U, 320U);
    check_unwired_bf16(drafter, "mtp.fc_embedding.weight", data.eh_proj_q8, 128U, 0U, 64U, 64U, 64U);
    check_unwired_bf16(drafter, "mtp.fc_hidden.weight", data.eh_proj_q8, 128U, 64U, 64U, 64U, 64U);

    // 3. Unwired qsa_indexer under qsa_fused=true (force_bank_order=true) decodes to BankOrder BF16 ([nl][b][k]).
    {
        const GgufTensorSpec& ix = find_spec(plan, "layers.1.self_attn.indexer.index_qk_proj.weight");
        CHECK_FALSE(ix.q8.has_value());
        CHECK(ix.dtype == ttnn::DataType::BFLOAT16);
        CHECK(ix.plan.logical == LogicalFormat::Bf16);
        CHECK(ix.plan.fidelity == Fidelity::HiFi4);
        CHECK(ix.plan.layout.kind == LayoutKind::BankOrder);
        CHECK(static_cast<bool>(ix.device_spec));
        check_gguf_spec(ix);

        std::vector<std::byte> pages;
        ix.produce_pages(set, 0U, 96U, pages);
        constexpr std::uint32_t kBanks = 8U;
        constexpr std::uint32_t kKt = 2U;
        constexpr std::uint32_t kNt = 3U;
        constexpr std::uint32_t kNtPerBank = 1U;
        REQUIRE(pages.size() == std::size_t{kNtPerBank} * kBanks * kKt * ttiom::dense::kBf16TileBytes);
        for (std::uint32_t b = 0; b < kBanks; ++b) {
            const std::uint32_t valid_n = b < kNt ? 1U : 0U;
            for (std::uint32_t k = 0; k < 64U; ++k) {
                const std::uint32_t kt_i = k / 32U;
                const std::size_t tile_idx = (std::size_t{b} * kKt) + kt_i;
                const std::byte* tile = pages.data() + (tile_idx * ttiom::dense::kBf16TileBytes);
                const std::uint32_t r = k % 32U;
                const std::uint32_t face_r = r / 16U;
                const std::uint32_t fr = r % 16U;
                for (std::uint32_t c = 0; c < 32U; ++c) {
                    const std::uint32_t face_c = c / 16U;
                    const std::uint32_t fc = c % 16U;
                    const std::size_t elem = (std::size_t{(face_r * 2U) + face_c} * 256U) + (fr * 16U) + fc;
                    std::uint16_t got = 0;
                    std::memcpy(&got, tile + (elem * sizeof(std::uint16_t)), sizeof(got));
                    const std::uint16_t expected =
                        (valid_n > 0U) ? ref_q8_0_bf16(data.indexer_qk_q8, 64U, k, (b * 32U) + c) : std::uint16_t{0};
                    REQUIRE(got == expected);
                }
            }
        }
    }
}

TEST_CASE("qwen4_gguf_plan: card q8 chunked lm_head slicing produces bit-exact code and scale buffers") {
    using ttiom::dense::Fidelity;
    using ttiom::dense::LayoutKind;
    using ttiom::dense::LogicalFormat;

    const ScopedFile f{temp_dir() / "test_qwen4_card_q8_chunked_head.card.gguf"};
    const MiniQ8CardData data = write_mini_q8_card_file(f.path);

    const GgufSet set(f.path);
    REQUIRE(set.is_card_file());
    Qwen4Args args = Qwen4Args::from_gguf(set);
    args.ple_embed_dim = args.hidden_size;

    ttiom::models::qwen4::GgufPlanOptions opts{};
    opts.gr_fused = true;
    opts.qsa_fused = true;
    opts.engram_fused = true;
    opts.policy.stream = true;

    const GgufUploadPlan plan = qwen4_gguf_plan(set, args, /*engram=*/true, opts);
    const GgufTensorSpec& head = find_spec(plan, "lm_head.weight");
    REQUIRE(head.plan.logical == LogicalFormat::Q8Code);
    REQUIRE(head.plan.fidelity == Fidelity::HiFi4);
    REQUIRE(head.plan.layout.kind == LayoutKind::BankOrder);
    REQUIRE(head.plan.layout.chunks == 7U);
    REQUIRE(head.plan.layout.chunk_tiles == 16U);
    REQUIRE(head.q8.has_value());
    check_gguf_spec(head);

    constexpr std::uint32_t kK = 64U;
    constexpr std::uint32_t kKt = kK / 32U;
    constexpr std::uint32_t kVocab = 3200U;
    constexpr std::uint32_t kBanks = 8U;
    const std::uint32_t chunk_cols = head.plan.layout.chunk_tiles * 32U;  // 512
    const auto chunk_geom = ttiom::ops::q8_code_geometry(kK, chunk_cols, kBanks);
    const std::size_t q8_row_bytes = std::size_t{kKt} * ttiom::ops::kQ8BlockBytes;

    for (std::uint32_t c = 0; c < head.plan.layout.chunks; ++c) {
        const std::uint32_t first_col = c * chunk_cols;
        std::vector<std::byte> code;
        std::vector<std::byte> scale;
        const auto err = head.q8->produce(set, first_col, chunk_cols, code, scale);
        REQUIRE_FALSE(err.has_value());
        REQUIRE(code.size() == chunk_geom.padded_code_bytes);
        REQUIRE(scale.size() == chunk_geom.padded_scale_bytes);

        // Build independent expected chunk directly from raw GGML Q8_0 rows [first_col .. first_col + chunk_cols).
        std::vector<std::byte> chunk_q8(std::size_t{chunk_cols} * q8_row_bytes, std::byte{0});
        if (first_col < kVocab) {
            const std::uint32_t valid = std::min(chunk_cols, kVocab - first_col);
            std::memcpy(
                chunk_q8.data(),
                data.lm_head_q8.data() + (std::size_t{first_col} * q8_row_bytes),
                std::size_t{valid} * q8_row_bytes);
        }
        std::vector<std::byte> ref_code(chunk_geom.padded_code_bytes, std::byte{0});
        std::vector<std::byte> ref_scale(chunk_geom.padded_scale_bytes, std::byte{0});
        const auto pack_err = ttiom::ops::pack_q8_0_bank_local(chunk_q8, kK, chunk_cols, kBanks, ref_code, ref_scale);
        REQUIRE_FALSE(pack_err.has_value());

        CAPTURE(c);
        CAPTURE(first_col);
        CHECK(code == ref_code);
        CHECK(scale == ref_scale);

        // Cross-check decoded codes and scales through Q8CodeReader on boundary tiles (including chunk 6 tail zeros).
        const ttiom::ops::Q8CodeReader reader(code, scale, chunk_geom);
        for (std::uint32_t nt_local : {0U, chunk_geom.nt - 1U}) {
            for (std::uint32_t kt_i = 0; kt_i < kKt; ++kt_i) {
                for (std::uint32_t j = 0; j < 32U; ++j) {
                    const std::uint32_t n_glob = first_col + (nt_local * 32U) + j;
                    if (n_glob < kVocab) {
                        const std::byte* blk =
                            data.lm_head_q8.data() + ((std::size_t{n_glob} * kKt + kt_i) * ttiom::ops::kQ8BlockBytes);
                        std::uint16_t d_bits = 0;
                        std::memcpy(&d_bits, blk, sizeof(d_bits));
                        REQUIRE(reader.scale_bits(kt_i, nt_local, j) == d_bits);
                        for (std::uint32_t i = 0; i < 32U; ++i) {
                            REQUIRE(reader.code(kt_i, nt_local, i, j) == static_cast<std::int8_t>(blk[2U + i]));
                        }
                    } else {
                        REQUIRE(reader.scale_bits(kt_i, nt_local, j) == 0U);
                        for (std::uint32_t i = 0; i < 32U; ++i) {
                            REQUIRE(reader.code(kt_i, nt_local, i, j) == 0);
                        }
                    }
                }
            }
        }
    }

    // Whole-chunk-past-end call returns all zeros of exact chunk size.
    {
        std::vector<std::byte> code;
        std::vector<std::byte> scale;
        const auto err = head.q8->produce(set, head.plan.layout.chunks * chunk_cols, chunk_cols, code, scale);
        REQUIRE_FALSE(err.has_value());
        REQUIRE(code.size() == chunk_geom.padded_code_bytes);
        REQUIRE(scale.size() == chunk_geom.padded_scale_bytes);
        for (std::byte b : code) {
            REQUIRE(b == std::byte{0});
        }
        for (std::byte b : scale) {
            REQUIRE(b == std::byte{0});
        }
    }
}
