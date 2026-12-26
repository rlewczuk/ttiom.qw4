// SPDX-License-Identifier: Apache-2.0

// Qwen's Qwen4Args, check_args, shape and Precision (src/model/dense/), host only. Suite `host`: a committed
// copy of the real config.json's text_config fields, mutated one field per case, and in-process qwen4exp GGUFs.
// Suite `config`: $TTIOM_QWEN4_CHECKPOINT_DIR/config.json (read only).

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/dense/args.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/recipe.hpp"
#include "model/model.hpp"
#include "real_config.hpp"
#include "support/gguf_writer.hpp"
#include "support/temp_dir.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace {

using json = nlohmann::json;
using ttiom::models::qwen4::check_args;
using ttiom::models::qwen4::Precision;
using ttiom::models::qwen4::Qwen4Args;
using ttiom::test::qwen4::kConfigJson;

json copy() { return json::parse(kConfigJson); }

Qwen4Args parse(const json& j) { return Qwen4Args::parse(j.dump()); }

// The message of the std::invalid_argument f throws ("" when it throws none).
template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

std::vector<int> every_fourth() {
    std::vector<int> v;
    for (int i = 3; i < 40; i += 4) {
        v.push_back(i);
    }
    return v;
}

// gr-math.md's values.
void check_real_values(const Qwen4Args& a) {
    CHECK(a.hidden_size == 2048);
    CHECK(a.hc_count == 4);
    CHECK(a.hc_lowrank == 256);
    CHECK(a.rms_norm_eps == 1e-6);
    CHECK(a.vocab_size == 248320);
    CHECK(a.num_hidden_layers == 40);
    CHECK(a.layer_types.size() == 40);
    CHECK_FALSE(a.tie_word_embeddings);
    CHECK(a.linear_num_key_heads == 16);
    CHECK(a.linear_num_value_heads == 32);
    CHECK(a.linear_key_head_dim == 128);
    CHECK(a.linear_value_head_dim == 128);
    CHECK(a.linear_conv_kernel_dim == 4);
    CHECK(a.num_attention_heads == 16);
    CHECK(a.num_key_value_heads == 2);
    CHECK(a.head_dim == 256);
    CHECK(a.rope_theta == 1e7);
    CHECK(a.partial_rotary_factor == 0.25);
    CHECK(a.output_gate_type == "sigmoid");
    CHECK(a.indexer_n_heads == 4);
    CHECK(a.indexer_kv_heads == 1);
    CHECK(a.indexer_head_dim == 128);
    CHECK(a.indexer_compress_ratio == 4);
    CHECK(a.indexer_budget == 2048);
    CHECK(a.num_experts == 256);
    CHECK(a.num_experts_per_tok == 8);
    CHECK(a.moe_intermediate_size == 512);
    CHECK(a.shared_expert_intermediate_size == 512);
    CHECK(a.hidden_act == "silu");
    CHECK(a.norm_topk_prob);
    CHECK(a.ple_layer_ids == std::vector<int>{2});
    CHECK(a.ple_embed_dim == 2048);
    CHECK(a.ple_conv_kernel_size == 4);
    CHECK(a.ngram_size == 3);
    CHECK(a.heads_per_ngram == 8);
    CHECK(a.ngram_vocab_size_base == 10000000);
    CHECK(a.make_ngram_vocab_size_divisible_by == 512);
    CHECK(a.split_ngram_parts == 128);
    CHECK(a.eos_token_id == 248044);
    CHECK(a.qsa_layers == every_fourth());
    CHECK(a.engram_layers == std::vector<int>{1});
}

void check_real_shape(const Qwen4Args& a) {
    const ttiom::moe::MoeShape s = ttiom::models::qwen4::moe_shape(a);
    CHECK(s.backbone_layers == 40);
    CHECK(s.experts == 256);
    CHECK(s.k == 8);
    CHECK(s.dim == 2048);
    CHECK(s.inter == 512);
    CHECK(s.swiglu_limit == 0.0f);
    CHECK(a.vocab_size == 248320);
}

std::string check_refusal(const json& j, std::int64_t context_length = 131072) {
    ttiom::dense::Config config;
    config.context_length = context_length;
    const Qwen4Args args = parse(j);
    return refusal([&] { check_args(args, config); });
}

ttiom::test::GgufWriter make_full_writer(std::uint32_t nextn = 0) {
    ttiom::test::GgufWriter w;
    const std::uint32_t total_layers = 40U + nextn;
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.embedding_length", 2048);
    w.add_u32("qwen4exp.hyper_connection.count", 4);
    w.add_u32("qwen4exp.hyper_connection.low_rank", 256);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen4exp.vocab_size", 248320);
    w.add_u32("qwen4exp.block_count", total_layers);
    if (nextn > 0) {
        w.add_u32("qwen4exp.nextn_predict_layers", nextn);
    }
    std::vector<bool> recurrent(total_layers, true);
    std::vector<std::int32_t> compress(total_layers, 0);
    for (std::uint32_t i = 3; i < 40; i += 4) {
        recurrent[i] = false;
        compress[i] = 4;
    }
    w.add_array_bool("qwen4exp.attention.recurrent_layers", recurrent);
    w.add_u32("qwen4exp.ssm.group_count", 16);
    w.add_u32("qwen4exp.ssm.time_step_rank", 32);
    w.add_u32("qwen4exp.ssm.state_size", 128);
    w.add_u32("qwen4exp.ssm.inner_size", 4096);
    w.add_u32("qwen4exp.ssm.conv_kernel", 4);
    w.add_u32("qwen4exp.attention.head_count", 16);
    w.add_u32("qwen4exp.attention.head_count_kv", 2);
    w.add_u32("qwen4exp.attention.key_length", 256);
    w.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.add_u32("qwen4exp.rope.dimension_count", 64);
    w.add_u32("qwen4exp.attention.indexer.head_count", 4);
    w.add_u32("qwen4exp.attention.indexer.key_length", 128);
    w.add_array_i32("qwen4exp.attention.compress_ratios", compress);
    w.add_u32("qwen4exp.attention.indexer.top_k", 2048);
    w.add_u32("qwen4exp.expert_count", 256);
    w.add_u32("qwen4exp.expert_used_count", 8);
    w.add_u32("qwen4exp.expert_feed_forward_length", 512);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", 512);
    w.add_array_i32("qwen4exp.ple.layers", {1});
    w.add_u32("qwen4exp.embedding_length_per_layer_input", 128);
    w.add_u32("qwen4exp.ple.conv_kernel", 4);
    w.add_u32("qwen4exp.ple.ngram_size", 3);
    w.add_u32("qwen4exp.ple.heads_per_ngram", 8);
    w.add_u32("qwen4exp.ple.eos_token_id", 248044);
    return w;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("Qwen4Args: the committed copy parses to the real values") { check_real_values(parse(copy())); }

    TEST_CASE("Qwen4Args: a missing field is refused naming it") {
        for (const char* field :
             {"hidden_size",
              "layer_types",
              "tie_word_embeddings",
              "linear_conv_kernel_dim",
              "output_gate_type",
              "indexer_budget",
              "num_experts_per_tok",
              "ple_layer_ids",
              "eos_token_id",
              "rope_parameters"}) {
            CAPTURE(field);
            json j = copy();
            j["text_config"].erase(field);
            CHECK(refusal([&] { parse(j); }) == std::string("qwen4 config: missing text_config.") + field);
        }
        for (const char* field : {"rope_theta", "partial_rotary_factor"}) {
            CAPTURE(field);
            json j = copy();
            j["text_config"]["rope_parameters"].erase(field);
            CHECK(refusal([&] {
                      parse(j);
                  }) == std::string("qwen4 config: missing text_config.rope_parameters.") + field);
        }
        json j = copy();
        j.erase("text_config");
        CHECK(refusal([&] { parse(j); }) == "qwen4 config: missing text_config");
        CHECK(refusal([] { Qwen4Args::parse("{"); }).starts_with("qwen4 config: "));
    }

    TEST_CASE("Qwen4Args: a mistyped field is refused naming it") {
        const auto mistyped = [](const char* field, const json& value) {
            json j = copy();
            j["text_config"][field] = value;
            return refusal([&] { parse(j); });
        };
        const auto wrong = [](const char* field) {
            return std::string("qwen4 config: text_config.") + field + " has the wrong type";
        };
        CHECK(mistyped("hidden_size", "2048") == wrong("hidden_size"));
        CHECK(mistyped("hidden_size", 2048.5) == wrong("hidden_size"));
        CHECK(mistyped("layer_types", 40) == wrong("layer_types"));
        CHECK(mistyped("layer_types", json::array({1, 2})) == wrong("layer_types"));
        CHECK(mistyped("tie_word_embeddings", 0) == wrong("tie_word_embeddings"));
        CHECK(mistyped("ple_layer_ids", 2) == wrong("ple_layer_ids"));
        CHECK(mistyped("rms_norm_eps", "1e-6") == wrong("rms_norm_eps"));
        CHECK(mistyped("output_gate_type", 1) == wrong("output_gate_type"));
        CHECK(mistyped("rope_parameters", 1) == wrong("rope_parameters"));
        // Out of int's range: get<int> would wrap 4,294,967,336 to 40.
        CHECK(mistyped("num_hidden_layers", std::uint64_t{4294967336}) == wrong("num_hidden_layers"));
        CHECK(mistyped("ple_layer_ids", json::array({std::int64_t{-3000000000}})) == wrong("ple_layer_ids"));
        CHECK(mistyped("hidden_size", std::int64_t{-2147483649}) == wrong("hidden_size"));
        json j = copy();
        j["text_config"]["rope_parameters"]["rope_theta"] = "1e7";
        CHECK(refusal([&] { parse(j); }) == wrong("rope_parameters.rope_theta"));
        j = copy();
        j["text_config"] = json::array();
        CHECK(refusal([&] { parse(j); }) == "qwen4 config: text_config has the wrong type");
    }

    TEST_CASE("check_args: the copy passes, up to the Model's max_context") {
        CHECK(check_refusal(copy()) == "");
        CHECK(check_refusal(copy(), 1048576) == "");
    }

    TEST_CASE("check_args: each refusal names the field and both numbers") {
        const auto with = [](const char* field, const json& value) {
            json j = copy();
            j["text_config"][field] = value;
            return j;
        };
        CHECK(
            check_refusal(with("num_hidden_layers", 39)) ==
            "qwen4: the Device Pack's num_hidden_layers is 39, the Model's 40");
        CHECK(
            check_refusal(with("num_experts", 384)) == "qwen4: the Device Pack's num_experts is 384, the Model's 256");
        CHECK(
            check_refusal(with("num_experts_per_tok", 6)) ==
            "qwen4: the Device Pack's num_experts_per_tok is 6, the Model's 8");
        CHECK(
            check_refusal(with("hidden_size", 5120)) ==
            "qwen4: the Device Pack's hidden_size is 5120, GR's stages' 2048");
        CHECK(check_refusal(with("hc_count", 2)) == "qwen4: the Device Pack's hc_count is 2, GR's stages' 4");
        CHECK(check_refusal(with("hc_lowrank", 128)) == "qwen4: the Device Pack's hc_lowrank is 128, GR's stages' 256");

        json third = copy();
        third["text_config"]["layer_types"][5] = "sliding_attention";
        CHECK(
            check_refusal(third) ==
            "qwen4: the Device Pack's layer_types[5] is sliding_attention, not linear_attention or full_attention");
        json short_types = copy();
        short_types["text_config"]["layer_types"].erase(39);
        CHECK(
            check_refusal(short_types) ==
            "qwen4: the Device Pack's layer_types has 39 entries, its num_hidden_layers 40");
        CHECK(
            check_refusal(with("tie_word_embeddings", true)) ==
            "qwen4: the Device Pack's tie_word_embeddings is true, GR's head needs false");
        CHECK(
            check_refusal(copy(), 1048577) == "qwen4: context_length 1048577 is over the Model's max_context 1048576");
    }

    TEST_CASE("moe_shape: the copy's MoeShape") { check_real_shape(parse(copy())); }

    TEST_CASE("Qwen4Args::from_gguf & open_recipe: a 4-layer GgufSet parses and is refused before device work") {
        const ttiom::test::TempDir tmp;
        const std::filesystem::path path = tmp.path("test_qwen4_recipe_mini.gguf");

        ttiom::test::GgufWriter w;
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.embedding_length", 64);
        w.add_u32("qwen4exp.hyper_connection.count", 4);
        w.add_u32("qwen4exp.hyper_connection.low_rank", 16);
        w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        w.add_u32("qwen4exp.vocab_size", 128);
        w.add_u32("qwen4exp.block_count", 4);
        w.add_u32("qwen4exp.full_attention_interval", 4);
        w.add_u32("qwen4exp.ssm.group_count", 2);
        w.add_u32("qwen4exp.ssm.time_step_rank", 4);
        w.add_u32("qwen4exp.ssm.state_size", 16);
        w.add_u32("qwen4exp.ssm.inner_size", 64);
        w.add_u32("qwen4exp.ssm.conv_kernel", 4);
        w.add_u32("qwen4exp.attention.head_count", 4);
        w.add_u32("qwen4exp.attention.head_count_kv", 2);
        w.add_u32("qwen4exp.attention.key_length", 32);
        w.add_f32("qwen4exp.rope.freq_base", 1e6f);
        w.add_u32("qwen4exp.rope.dimension_count", 8);
        w.add_u32("qwen4exp.attention.indexer.head_count", 2);
        w.add_u32("qwen4exp.attention.indexer.key_length", 16);
        w.add_array_i32("qwen4exp.attention.compress_ratios", {0, 0, 0, 4});
        w.add_u32("qwen4exp.attention.indexer.top_k", 32);
        w.add_u32("qwen4exp.expert_count", 4);
        w.add_u32("qwen4exp.expert_used_count", 2);
        w.add_u32("qwen4exp.expert_feed_forward_length", 64);
        w.add_u32("qwen4exp.expert_shared_feed_forward_length", 64);
        w.add_array_i32("qwen4exp.ple.layers", {1});
        w.add_u32("qwen4exp.embedding_length_per_layer_input", 128);
        w.add_u32("qwen4exp.ple.conv_kernel", 4);
        w.add_u32("qwen4exp.ple.ngram_size", 3);
        w.add_u32("qwen4exp.ple.heads_per_ngram", 8);
        w.add_u32("qwen4exp.ple.eos_token_id", 248044);
        w.add_tensor("token_embd.weight", ttiom::gguf::Type::BF16, {64, 128});
        for (int l = 0; l < 4; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {64, 64, 4});
            w.add_tensor(pfx + "ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {64, 64, 4});
            w.add_tensor(pfx + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {64, 64, 4});
        }
        w.write(path);

        const ttiom::GgufSet gguf(path);
        const Qwen4Args a = Qwen4Args::from_gguf(gguf);
        CHECK(a.num_hidden_layers == 4);
        CHECK(a.layer_types.size() == 4);
        CHECK(a.qsa_layers == std::vector<int>{3});
        CHECK(a.engram_layers == std::vector<int>{1});
        CHECK(a.hidden_act == "silu");
        CHECK(a.norm_topk_prob);

        const std::string msg = refusal([&] { (void)ttiom::models::qwen4::open_recipe(gguf, ttiom::dense::Config{}); });
        CHECK(msg.find("num_hidden_layers is 4") != std::string::npos);

        ttiom::dense::Config bad_cfg;
        bad_cfg.gr_fused = false;
        bad_cfg.gr_deferred_norm = true;
        const std::string deferred_msg =
            refusal([&] { (void)ttiom::models::qwen4::Recipe(gguf, bad_cfg, Precision{.hc = true}); });
        CHECK(deferred_msg.find("gr_deferred_norm") != std::string::npos);
        CHECK(deferred_msg.find("gr_fused") != std::string::npos);

        ttiom::dense::Config bad_gdn;
        bad_gdn.gdn_fuse = "proj,proj";
        const std::string gdn_msg =
            refusal([&] { (void)ttiom::models::qwen4::Recipe(gguf, bad_gdn, Precision{.hc = true}); });
        CHECK(gdn_msg.find("qwen4.gdn_fuse") != std::string::npos);
        CHECK(gdn_msg.find("proj,proj") != std::string::npos);

        // dense_reordered with dense_stream=false is accepted (ignored when streaming is disabled).
        ttiom::dense::Config ignored_reordered;
        ignored_reordered.dense_stream = false;
        ignored_reordered.dense_reordered = true;
        const std::string reordered_msg =
            refusal([&] { (void)ttiom::models::qwen4::Recipe(gguf, ignored_reordered, Precision{.hc = true}); });
        CHECK(reordered_msg.find("qwen4.dense_reordered") == std::string::npos);

        ttiom::dense::Config bad_lossy;
        bad_lossy.dense_lossy = "gdn_z";
        bad_lossy.dense_lossy_fidelity = "qsa_k=hifi2";
        const std::string lossy_msg =
            refusal([&] { (void)ttiom::models::qwen4::Recipe(gguf, bad_lossy, Precision{.hc = true}); });
        CHECK(lossy_msg.find("qwen4.dense_lossy_fidelity") != std::string::npos);
        CHECK(lossy_msg.find("qsa_k") != std::string::npos);

        ttiom::dense::Config bad_shared;
        bad_shared.dense_lossy = "shared";
        bad_shared.dense_lossy_fidelity = "shared=hifi2";
        const std::string shared_msg =
            refusal([&] { (void)ttiom::models::qwen4::Recipe(gguf, bad_shared, Precision{.hc = true}); });
        CHECK(shared_msg.find("shared stays hifi4") != std::string::npos);
    }

    TEST_CASE("dram_sharded_table: lm_head's chunks fit its dtype (bfp8_b, bfp4_b, and bf16)") {
        namespace ds = ttiom::dense::ds;
        constexpr ds::Device kBlackhole{.banks = 8, .cores = 110};
        for (const auto [dtype, chunks, chunk_tiles] :
             {std::tuple{ttnn::DataType::BFLOAT8_B, 7U, 1120U},
              std::tuple{ttnn::DataType::BFLOAT4_B, 7U, 1120U},
              std::tuple{ttnn::DataType::BFLOAT16, 7U, 1120U}}) {
            CAPTURE(chunks);
            const auto table = ttiom::models::qwen4::dram_sharded_table(dtype);
            const ds::Entry* e = ds::entry(table, "lm_head.weight");
            REQUIRE(e != nullptr);
            CHECK(e->chunks == chunks);
            const ds::Plan p = ds::plan(*e, 2048, 248320, kBlackhole, dtype);  // throws when it does not fit
            CHECK(p.chunks == chunks);
            CHECK(p.chunk_tiles == chunk_tiles);
            CHECK(p.cb_bytes <= ds::kCbBudget);
        }
    }

    TEST_CASE(
        "dram_sharded_table: every Entry plans at both Pack dtypes and both x dtypes; only GR down and the "
        "indexer pad") {
        namespace ds = ttiom::dense::ds;
        constexpr ds::Device kBlackhole{.banks = 8, .cores = 110};
        const auto bf16 = ttnn::DataType::BFLOAT16, bfp8 = ttnn::DataType::BFLOAT8_B;
        struct Weight {
            const char* name;
            std::uint32_t K, N;
            ttnn::DataType pack;   // the default Device Pack's dtype; --dense-bf16's is bf16
            std::uint32_t padded;  // N's tiles as planned on 8 banks
        };
        const std::vector<Weight> weights{
            {"attn_hyper_connection.down_inject.weight", 8192, 384, bf16, 16},
            {"mlp_hyper_connection.down_inject.weight", 8192, 384, bf16, 16},
            {"hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256, bf16, 8},
            {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256, bf16, 8},
            {"linear_attn.out_proj.weight", 4096, 2048, bf16, 64},
            {"linear_attn.in_proj_qkv.weight", 2048, 8192, bf16, 256},
            {"linear_attn.in_proj_z.weight", 2048, 4096, bfp8, 128},
            {"self_attn.o_proj.weight", 4096, 2048, bf16, 64},
            {"self_attn.k_proj.weight", 2048, 512, bfp8, 16},
            {"self_attn.v_proj.weight", 2048, 512, bfp8, 16},
            {"self_attn.indexer.index_qk_proj.weight", 2048, 640, bfp8, 32},
            {"mlp.shared_expert.gate_proj.weight", 2048, 512, bfp8, 16},
            {"mlp.shared_expert.up_proj.weight", 2048, 512, bfp8, 16},
            {"mlp.shared_expert.down_proj.weight", 512, 2048, bfp8, 64},
        };
        const auto table = ttiom::models::qwen4::dram_sharded_table(bfp8);
        CHECK(table.size() == weights.size() + 1);  // and lm_head
        for (const ds::Entry& e : table) {
            CAPTURE(e.name);
            const bool padding = e.name == "lm_head.weight" || e.name.ends_with("down_inject.weight") ||
                                 e.name == "self_attn.indexer.index_qk_proj.weight";
            CHECK(e.pads == padding);
        }
        for (const Weight& w : weights) {
            CAPTURE(w.name);
            const ds::Entry* e = ds::entry(table, w.name);
            REQUIRE(e != nullptr);
            for (const auto in1 : {w.pack, bf16}) {
                for (const auto in0 : {ttnn::DataType::FLOAT32, bf16}) {
                    CAPTURE(in1);
                    CAPTURE(in0);
                    const ds::Plan p = ds::plan(*e, w.K, w.N, kBlackhole, in1, in0);  // throws when it cannot
                    CHECK(p.chunk_tiles == w.padded);
                    CHECK(p.chunks == 1);
                }
            }
        }
    }

    TEST_CASE("dram_sharded_table: gr_fused=true zeroes readers on Backbone and Drafter GR down entries only") {
        namespace ds = ttiom::dense::ds;
        const auto unfused = ttiom::models::qwen4::dram_sharded_table(ttnn::DataType::BFLOAT16, false);
        const auto fused = ttiom::models::qwen4::dram_sharded_table(ttnn::DataType::BFLOAT16, true);
        CHECK(fused.size() == unfused.size());
        for (const char* name :
             {"attn_hyper_connection.down_inject.weight",
              "mlp_hyper_connection.down_inject.weight",
              "hyper_connection_mixer.input_mix_weight_down.weight",
              "mtp.hyper_connection_mixer.input_mix_weight_down.weight"}) {
            CAPTURE(name);
            const ds::Entry* u = ds::entry(unfused, name);
            const ds::Entry* f = ds::entry(fused, name);
            REQUIRE(u != nullptr);
            REQUIRE(f != nullptr);
            CHECK(u->readers == 1U);
            CHECK(f->readers == 0U);
        }
        // Non-GR entries keep their readers under gr_fused=true.
        for (const ds::Entry& u : unfused) {
            if (u.name == "attn_hyper_connection.down_inject.weight" ||
                u.name == "mlp_hyper_connection.down_inject.weight" ||
                u.name == "hyper_connection_mixer.input_mix_weight_down.weight" ||
                u.name == "mtp.hyper_connection_mixer.input_mix_weight_down.weight") {
                continue;
            }
            CAPTURE(u.name);
            const ds::Entry* f = ds::entry(fused, u.name);
            REQUIRE(f != nullptr);
            CHECK(f->readers == u.readers);
            CHECK(f->chunks == u.chunks);
        }
    }

    TEST_CASE("dram_sharded_table_for: drops linear_attn.in_proj_qkv.weight when gdn_proj is false") {
        namespace ds = ttiom::dense::ds;
        const auto with_proj = ttiom::models::qwen4::dram_sharded_table_for(ttnn::DataType::BFLOAT16, true, true);
        const auto without_proj = ttiom::models::qwen4::dram_sharded_table_for(ttnn::DataType::BFLOAT16, true, false);
        CHECK(with_proj.size() == without_proj.size() + 1);
        const ds::Entry* qkv = ds::entry(with_proj, "linear_attn.in_proj_qkv.weight");
        REQUIRE(qkv != nullptr);
        CHECK(qkv->readers == 2U);
        CHECK(qkv->chunks == 1U);
        CHECK(qkv->out == ttnn::DataType::BFLOAT16);
        CHECK_FALSE(qkv->pads);
        CHECK(ds::entry(without_proj, "linear_attn.in_proj_qkv.weight") == nullptr);
        for (const ds::Entry& e : with_proj) {
            if (e.name == "linear_attn.in_proj_qkv.weight") {
                continue;
            }
            const ds::Entry* other = ds::entry(without_proj, e.name);
            REQUIRE(other != nullptr);
            CHECK(other->readers == e.readers);
            CHECK(other->chunks == e.chunks);
            CHECK(other->out == e.out);
            CHECK(other->pads == e.pads);
        }
    }

    TEST_CASE("dram_sharded_table: qsa_fused=true zeroes readers on k_proj, v_proj, index_qk_proj only") {
        namespace ds = ttiom::dense::ds;
        const auto unfused = ttiom::models::qwen4::dram_sharded_table(ttnn::DataType::BFLOAT16, false, false);
        const auto qsa_only = ttiom::models::qwen4::dram_sharded_table(ttnn::DataType::BFLOAT16, false, true);
        const auto both = ttiom::models::qwen4::dram_sharded_table(ttnn::DataType::BFLOAT16, true, true);
        CHECK(qsa_only.size() == unfused.size());
        CHECK(both.size() == unfused.size());
        for (const char* name :
             {"self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.indexer.index_qk_proj.weight"}) {
            CAPTURE(name);
            const ds::Entry* u = ds::entry(unfused, name);
            const ds::Entry* q = ds::entry(qsa_only, name);
            const ds::Entry* b = ds::entry(both, name);
            REQUIRE(u != nullptr);
            REQUIRE(q != nullptr);
            REQUIRE(b != nullptr);
            CHECK(u->readers == 2U);
            CHECK(q->readers == 0U);
            CHECK(b->readers == 0U);
        }
        // o_proj stays sharded at readers = 2.
        const ds::Entry* o_entry = ds::entry(qsa_only, "self_attn.o_proj.weight");
        REQUIRE(o_entry != nullptr);
        CHECK(o_entry->readers == 2U);
        // Non-QSA entries keep their readers under qsa_fused=true.
        for (const ds::Entry& u : unfused) {
            if (u.name == "self_attn.k_proj.weight" || u.name == "self_attn.v_proj.weight" ||
                u.name == "self_attn.indexer.index_qk_proj.weight") {
                continue;
            }
            CAPTURE(u.name);
            const ds::Entry* q = ds::entry(qsa_only, u.name);
            REQUIRE(q != nullptr);
            CHECK(q->readers == u.readers);
            CHECK(q->chunks == u.chunks);
        }
    }

    TEST_CASE("Precision: every subset round-trips") {
        const char* names[] = {"hc", "qsa", "indexer", "router"};
        for (int mask = 0; mask < 16; ++mask) {
            const Precision p{
                .hc = (mask & 1) != 0, .qsa = (mask & 2) != 0, .indexer = (mask & 4) != 0, .router = (mask & 8) != 0};
            std::string text;
            for (int i = 0; i < 4; ++i) {
                if ((mask >> i) & 1) {
                    text += (text.empty() ? "" : ",") + std::string(names[i]);
                }
            }
            CAPTURE(text);
            CHECK(p.str() == text);
            CHECK(Precision::parse(text) == p);
        }
        CHECK(Precision::parse("") == Precision{});
        CHECK(Precision::parse("router,hc") == Precision{.hc = true, .router = true});
        CHECK(Precision::parse("hc,hc") == Precision{.hc = true});
    }

    TEST_CASE("Precision: an unknown part is refused naming it") {
        CHECK(refusal([] { Precision::parse("hc,bogus"); }) == "qwen4 precision: unknown part \"bogus\"");
        CHECK(refusal([] { Precision::parse("hc,"); }) == "qwen4 precision: unknown part \"\"");
        CHECK(refusal([] { Precision::parse("HC"); }) == "qwen4 precision: unknown part \"HC\"");
    }

    TEST_CASE("Qwen4Args::from_gguf: matches Qwen4Args::parse(kConfigJson) on a qwen4exp header") {
        const ttiom::test::TempDir tmp;
        const std::filesystem::path path = tmp.path("test_qwen4_args_from_gguf.gguf");

        // Compare against Qwen4Args::parse(kConfigJson) (clearing HF-only PLE build fields & float32 rms_norm_eps).
        Qwen4Args expected = parse(copy());
        expected.ngram_vocab_size_base = 0;
        expected.make_ngram_vocab_size_divisible_by = 0;
        expected.split_ngram_parts = 0;
        expected.rms_norm_eps = static_cast<double>(1e-6f);

        make_full_writer(0).write(path);
        const Qwen4Args got = Qwen4Args::from_gguf(ttiom::gguf::Reader(path));
        CHECK(got == expected);
        CHECK_NOTHROW(check_args(got, ttiom::dense::Config{}));

        // The Drafter's layer (nextn_predict_layers = 1) is not a Backbone layer: the Args are unchanged, and the
        // MoeShape with a Drafter keeps the Backbone's 40 layers beside its one Drafter layer.
        make_full_writer(1).write(path);
        const Qwen4Args got_mtp = Qwen4Args::from_gguf(ttiom::gguf::Reader(path));
        CHECK(got_mtp == expected);
        CHECK(got_mtp.num_hidden_layers == 40);
        CHECK(got_mtp.layer_types.size() == 40);
        const ttiom::moe::MoeShape with_drafter = ttiom::models::qwen4::moe_shape(got_mtp, 1);
        CHECK(with_drafter.backbone_layers == 40);
        CHECK(with_drafter.drafter_layers == 1);
        CHECK(ttiom::models::qwen4::moe_shape(got_mtp).drafter_layers == 0);
    }

    TEST_CASE("Qwen4Args::from_gguf: fallbacks, tie_word_embeddings, and missing/mistyped refusals") {
        const ttiom::test::TempDir tmp;
        const std::filesystem::path path = tmp.path("test_qwen4_args_fallbacks.gguf");

        const auto write_minimal = [&](std::string_view skip_key, std::string_view wrong_type_key, bool add_output) {
            ttiom::test::GgufWriter w;
            auto add_u32 = [&](const char* k, std::uint32_t v) {
                if (skip_key == k) {
                    return;
                }
                if (wrong_type_key == k) {
                    w.add_string(k, "bad");
                    return;
                }
                w.add_u32(k, v);
            };
            auto add_f32 = [&](const char* k, float v) {
                if (skip_key == k) {
                    return;
                }
                if (wrong_type_key == k) {
                    w.add_string(k, "bad");
                    return;
                }
                w.add_f32(k, v);
            };
            w.add_string("general.architecture", "qwen4exp");
            add_u32("qwen4exp.embedding_length", 64);
            add_u32("qwen4exp.hyper_connection.count", 4);
            add_u32("qwen4exp.hyper_connection.low_rank", 16);
            add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            add_u32("qwen4exp.block_count", 4);
            add_u32("qwen4exp.full_attention_interval", 4);
            add_u32("qwen4exp.ssm.group_count", 2);
            add_u32("qwen4exp.ssm.time_step_rank", 4);
            add_u32("qwen4exp.ssm.state_size", 16);
            add_u32("qwen4exp.ssm.inner_size", 64);
            add_u32("qwen4exp.ssm.conv_kernel", 4);
            add_u32("qwen4exp.attention.head_count", 4);
            add_u32("qwen4exp.attention.head_count_kv", 2);
            add_u32("qwen4exp.attention.key_length", 32);
            add_f32("qwen4exp.rope.freq_base", 1e6f);
            add_u32("qwen4exp.rope.dimension_count", 8);
            add_u32("qwen4exp.attention.indexer.head_count", 2);
            add_u32("qwen4exp.attention.indexer.key_length", 16);
            if (skip_key != "qwen4exp.attention.compress_ratios") {
                if (wrong_type_key == "qwen4exp.attention.compress_ratios") {
                    w.add_u32("qwen4exp.attention.compress_ratios", 4);
                } else {
                    w.add_array_i32("qwen4exp.attention.compress_ratios", {0, 0, 0, 4});
                }
            }
            add_u32("qwen4exp.attention.indexer.top_k", 32);
            add_u32("qwen4exp.expert_count", 4);
            add_u32("qwen4exp.expert_used_count", 2);
            if (skip_key != "qwen4exp.expert_feed_forward_length") {
                if (wrong_type_key == "qwen4exp.expert_feed_forward_length") {
                    w.add_string("qwen4exp.expert_feed_forward_length", "bad");
                } else {
                    w.add_array_u32("qwen4exp.expert_feed_forward_length", {32, 32, 32, 32});
                }
            }
            add_u32("qwen4exp.expert_shared_feed_forward_length", 32);
            w.add_array_u32("qwen4exp.ple.layers", {});
            // token_embd.weight provides vocab_size fallback (ne[1] = 128) and tied detection.
            if (skip_key != "qwen4exp.vocab_size") {
                w.add_tensor("token_embd.weight", ttiom::gguf::Type::BF16, {64, 128});
            }
            if (add_output) {
                w.add_tensor("output.weight", ttiom::gguf::Type::BF16, {64, 128});
            }
            w.write(path);
        };

        // Fallbacks: full_attention_interval, array expert_feed_forward_length, vocab_size from token_embd, tied=true.
        write_minimal("", "", false);
        const Qwen4Args tied = Qwen4Args::from_gguf(ttiom::gguf::Reader(path));
        CHECK(tied.vocab_size == 128);
        CHECK(tied.tie_word_embeddings);
        CHECK(tied.qsa_layers == std::vector<int>{3});
        CHECK(tied.moe_intermediate_size == 32);
        CHECK(tied.engram_layers.empty());

        write_minimal("", "", true);
        const Qwen4Args untied = Qwen4Args::from_gguf(ttiom::gguf::Reader(path));
        CHECK_FALSE(untied.tie_word_embeddings);

        // Missing required keys throw std::invalid_argument naming the GGUF key.
        for (const char* key :
             {"qwen4exp.embedding_length",
              "qwen4exp.hyper_connection.count",
              "qwen4exp.attention.layer_norm_rms_epsilon",
              "qwen4exp.vocab_size",
              "qwen4exp.block_count",
              "qwen4exp.ssm.inner_size",
              "qwen4exp.attention.key_length",
              "qwen4exp.rope.freq_base",
              "qwen4exp.attention.compress_ratios",
              "qwen4exp.expert_count",
              "qwen4exp.expert_feed_forward_length"}) {
            CAPTURE(key);
            write_minimal(key, "", false);
            const std::string msg = refusal([&] { (void)Qwen4Args::from_gguf(ttiom::gguf::Reader(path)); });
            CHECK_FALSE(msg.empty());
            CHECK(msg.find(key) != std::string::npos);
        }

        // Mistyped required keys throw std::invalid_argument naming the GGUF key.
        for (const char* key :
             {"qwen4exp.embedding_length",
              "qwen4exp.attention.layer_norm_rms_epsilon",
              "qwen4exp.attention.compress_ratios",
              "qwen4exp.expert_feed_forward_length"}) {
            CAPTURE(key);
            write_minimal("", key, false);
            const std::string msg = refusal([&] { (void)Qwen4Args::from_gguf(ttiom::gguf::Reader(path)); });
            CHECK_FALSE(msg.empty());
            CHECK(msg.find(key) != std::string::npos);
        }
    }

    TEST_CASE("Recipe::qsa_fused: gated on config.qsa_fused, bfp8_b KV, and precision.{qsa,indexer}") {
        const ttiom::test::TempDir tmp;
        const std::filesystem::path path = tmp.path("test_qwen4_recipe_qsa_fused.gguf");

        ttiom::test::GgufWriter w = make_full_writer();
        w.add_sparse_tensor("output.weight", ttiom::gguf::Type::BF16, {2048, 248320});
        for (int l = 0; l < 40; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_sparse_tensor(pfx + "ffn_gate_up_exps.weight", ttiom::gguf::Type::MXFP4, {2048, 1024, 256});
            w.add_sparse_tensor(pfx + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {512, 2048, 256});
        }
        w.write(path);

        const ttiom::GgufSet gguf(path);
        const Precision all{.hc = true, .qsa = true, .indexer = true, .router = true};

        // Default config has qsa_fused = true (015-QW4-PERF/QSA/QSA-SWEEP).
        {
            const ttiom::dense::Config cfg;
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_fused());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_score_fp32());
        }
        // Disabled by config.qsa_fused = false.
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = false;
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_fused());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_score_fp32());
        }
        // Enabled with bfp8_b KV and precision.{qsa,indexer} set.
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = true;
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_fused());
            // Independent of hc and router precision flags.
            const Precision qsa_ix{.hc = false, .qsa = true, .indexer = true, .router = false};
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, qsa_ix).qsa_fused());
        }
        // qsa_score_fp32: gated on qsa_fused, refuses true without qsa_fused, falls back on bf16 KV/precision.
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = true;
            cfg.qsa_score_fp32 = true;
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_score_fp32());
            const Precision qsa_ix{.hc = false, .qsa = true, .indexer = true, .router = false};
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, qsa_ix).qsa_score_fp32());
        }
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = false;
            cfg.qsa_score_fp32 = true;
            bool threw = false;
            try {
                (void)ttiom::models::qwen4::Recipe(gguf, cfg, all);
            } catch (const std::invalid_argument& e) {
                threw = true;
                const std::string msg = e.what();
                CHECK(msg.find("qwen4.qsa.score_fp32") != std::string::npos);
                CHECK(msg.find("qwen4.qsa.fused") != std::string::npos);
            }
            CHECK(threw);
        }
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = true;
            cfg.qsa_score_fp32 = true;
            cfg.kv_format = "bf16";
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_fused());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_score_fp32());
            const Precision no_qsa{.hc = true, .qsa = false, .indexer = true, .router = true};
            const Precision no_ix{.hc = true, .qsa = true, .indexer = false, .router = true};
            cfg.kv_format = "bfp8_b";
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, no_qsa).qsa_score_fp32());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, no_ix).qsa_score_fp32());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, Precision{}).qsa_score_fp32());
        }
        // qsa_topk_desc: default true (when qsa_fused=true), opt-out false, gated off when qsa_fused=false (no throw)
        // or on ineligible kv_format/precision.
        {
            ttiom::dense::Config cfg;
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_topk_desc());
            const Precision qsa_ix{.hc = false, .qsa = true, .indexer = true, .router = false};
            CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, qsa_ix).qsa_topk_desc());
            cfg.qsa_topk_desc = false;
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_topk_desc());
        }
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = false;
            cfg.qsa_topk_desc = true;
            const ttiom::models::qwen4::Recipe r(gguf, cfg, all);
            CHECK_FALSE(r.qsa_fused());
            CHECK_FALSE(r.qsa_topk_desc());
        }
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = true;
            cfg.qsa_topk_desc = true;
            cfg.kv_format = "bf16";
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_fused());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_topk_desc());
            const Precision no_qsa{.hc = true, .qsa = false, .indexer = true, .router = true};
            const Precision no_ix{.hc = true, .qsa = true, .indexer = false, .router = true};
            cfg.kv_format = "bfp8_b";
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, no_qsa).qsa_topk_desc());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, no_ix).qsa_topk_desc());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, Precision{}).qsa_topk_desc());
        }
        // Fallback to false on kv_format=bf16.
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = true;
            cfg.kv_format = "bf16";
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).qsa_fused());
        }
        // Fallback to false when precision.qsa or precision.indexer is off.
        {
            ttiom::dense::Config cfg;
            cfg.qsa_fused = true;
            const Precision no_qsa{.hc = true, .qsa = false, .indexer = true, .router = true};
            const Precision no_ix{.hc = true, .qsa = true, .indexer = false, .router = true};
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, no_qsa).qsa_fused());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, no_ix).qsa_fused());
            CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, Precision{}).qsa_fused());
        }
    }

    TEST_CASE("Recipe::moe_fast_path: threads config.moe_fast_path (default false)") {
        const ttiom::test::TempDir tmp;
        const std::filesystem::path path = tmp.path("test_qwen4_recipe_moe_fast_path.gguf");
        ttiom::test::GgufWriter w = make_full_writer();
        w.add_sparse_tensor("output.weight", ttiom::gguf::Type::BF16, {2048, 248320});
        for (int l = 0; l < 40; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_sparse_tensor(pfx + "ffn_gate_up_exps.weight", ttiom::gguf::Type::MXFP4, {2048, 1024, 256});
            w.add_sparse_tensor(pfx + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {512, 2048, 256});
        }
        w.write(path);

        const ttiom::GgufSet gguf(path);
        const Precision all{.hc = true, .qsa = true, .indexer = true, .router = true};
        ttiom::dense::Config cfg;
        CHECK_FALSE(cfg.moe_fast_path);
        CHECK_FALSE(ttiom::models::qwen4::Recipe(gguf, cfg, all).moe_fast_path());
        cfg.moe_fast_path = true;
        CHECK(ttiom::models::qwen4::Recipe(gguf, cfg, all).moe_fast_path());
    }

    TEST_CASE("Recipe: v2 Card File enables fused defaults and refuses unfused GR/Engram") {
        const ttiom::test::TempDir tmp;
        const std::filesystem::path path = tmp.path("test_qwen4_recipe_card_flags.gguf");
        ttiom::test::GgufWriter w = make_full_writer();
        w.add_u32("ttiom.card.layout_version", 2);
        w.add_sparse_tensor("output.weight", ttiom::gguf::Type::BF16, {2048, 248320});
        for (int l = 0; l < 40; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_sparse_tensor(pfx + "ffn_gate_up_exps.weight", ttiom::gguf::Type::MXFP4, {2048, 1024, 256});
            w.add_sparse_tensor(pfx + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {512, 2048, 256});
        }
        w.write(path);

        const ttiom::GgufSet gguf(path);
        REQUIRE(gguf.is_card_file());
        const Precision all{.hc = true, .qsa = true, .indexer = true, .router = true};
        ttiom::dense::Config cfg;
        CHECK(cfg.engram_fused);
        CHECK(cfg.gr_fused);
        CHECK(cfg.qsa_fused);
        cfg.gr_deferred_norm = true;
        cfg.qsa_score_fp32 = true;
        const ttiom::models::qwen4::Recipe recipe(gguf, cfg, all);
        CHECK(recipe.engram_fused());
        CHECK(recipe.gr_fused());
        CHECK(recipe.gr_deferred_norm());
        CHECK(recipe.qsa_fused());
        CHECK(recipe.qsa_score_fp32());

        // qwen4.qsa.fused=false remains allowed on v2 Card Files.
        {
            ttiom::dense::Config qsa_off = cfg;
            qsa_off.qsa_fused = false;
            qsa_off.qsa_score_fp32 = false;
            const ttiom::models::qwen4::Recipe r_qsa_off(gguf, qsa_off, all);
            CHECK_FALSE(r_qsa_off.qsa_fused());
            CHECK(r_qsa_off.gr_fused());
            CHECK(r_qsa_off.engram_fused());
        }

        // qwen4.gr.fused=false, !precision.hc, and qwen4.engram.fused=false are refused on v2 Card Files.
        {
            ttiom::dense::Config gr_off = cfg;
            gr_off.gr_fused = false;
            gr_off.gr_deferred_norm = false;
            CHECK_THROWS_WITH_AS(
                ttiom::models::qwen4::Recipe(gguf, gr_off, all),
                doctest::Contains("portable GGUF"),
                std::invalid_argument);
        }
        {
            const Precision no_hc{.hc = false, .qsa = true, .indexer = true, .router = true};
            CHECK_THROWS_WITH_AS(
                ttiom::models::qwen4::Recipe(gguf, cfg, no_hc),
                doctest::Contains("portable GGUF"),
                std::invalid_argument);
        }
        {
            ttiom::dense::Config eng_off = cfg;
            eng_off.engram_fused = false;
            CHECK_THROWS_WITH_AS(
                ttiom::models::qwen4::Recipe(gguf, eng_off, all),
                doctest::Contains("portable GGUF"),
                std::invalid_argument);
        }
    }
}

TEST_SUITE("config") {
    TEST_CASE("Qwen4Args: the real config.json holds the copy's values") {
        const auto path = ttiom::test::require_path("TTIOM_QWEN4_CHECKPOINT_DIR") / "config.json";
        std::ifstream f(path);
        REQUIRE_MESSAGE(f, path.string());
        const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
        const Qwen4Args real = Qwen4Args::parse(text);
        CHECK(real == parse(copy()));
        check_real_values(real);
        check_real_shape(real);
        ttiom::dense::Config config;
        CHECK_NOTHROW(check_args(real, config));
    }
}
