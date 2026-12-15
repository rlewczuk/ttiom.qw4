// SPDX-License-Identifier: Apache-2.0

#include "model/dense/args.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/model.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::models::qwen4 {

namespace {

using json = nlohmann::json;

// GR's stages are written for these (src/model/dense/gr.cpp: the GR reads and writes).
constexpr int kHiddenSize = 2048;
constexpr int kHcCount = 4;
constexpr int kHcLowrank = 256;

constexpr std::string_view kLinear = "linear_attention";
constexpr std::string_view kFull = "full_attention";

template <typename T>
bool holds(const json& v) {
    if constexpr (std::is_same_v<T, bool>) {
        return v.is_boolean();
    } else if constexpr (std::is_same_v<T, int>) {  // and within int's range: get<int> would wrap
        if (v.is_number_unsigned()) {
            return v.get<std::uint64_t>() <= static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        }
        if (!v.is_number_integer()) {
            return false;
        }
        const auto i = v.get<std::int64_t>();
        return i >= std::numeric_limits<int>::min() && i <= std::numeric_limits<int>::max();
    } else if constexpr (std::is_same_v<T, double>) {
        return v.is_number();
    } else if constexpr (std::is_same_v<T, std::string>) {
        return v.is_string();
    } else if constexpr (std::is_same_v<T, json>) {
        return v.is_object();
    } else {  // std::vector<E>
        if (!v.is_array()) {
            return false;
        }
        for (const json& e : v) {
            if (!holds<typename T::value_type>(e)) {
                return false;
            }
        }
        return true;
    }
}

// text_config.<path><key> of the object o, std::invalid_argument naming it when missing or mistyped.
template <typename T>
T get(const json& o, const std::string& path, const char* key) {
    const auto it = o.find(key);
    if (it == o.end()) {
        throw std::invalid_argument("qwen4 config: missing text_config." + path + key);
    }
    if (!holds<T>(*it)) {
        throw std::invalid_argument("qwen4 config: text_config." + path + key + " has the wrong type");
    }
    return it->get<T>();
}

// get, or `fallback` when the key is absent.
template <typename T>
T get_or(const json& o, const std::string& path, const char* key, T fallback) {
    return o.contains(key) ? get<T>(o, path, key) : fallback;
}

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("qwen4: " + what); }

int gguf_u32(const gguf::Reader& r, std::string_view key) {
    try {
        const std::uint32_t v = r.get<std::uint32_t>(key);
        if (v > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("qwen4 gguf: " + std::string(key) + " exceeds int range");
        }
        return static_cast<int>(v);
    } catch (const gguf::Error& e) {
        throw std::invalid_argument("qwen4 gguf: " + std::string(key) + ": " + e.what());
    }
}

double gguf_f32(const gguf::Reader& r, std::string_view key) {
    try {
        const float v = r.get<float>(key);
        if (!std::isfinite(v)) {
            throw std::invalid_argument("qwen4 gguf: " + std::string(key) + " is not finite");
        }
        return static_cast<double>(v);
    } catch (const gguf::Error& e) {
        throw std::invalid_argument("qwen4 gguf: " + std::string(key) + ": " + e.what());
    }
}

int gguf_vocab_size(const gguf::Reader& r, const gguf::TensorInfo* token_embd) {
    if (r.has("qwen4exp.vocab_size")) {
        return gguf_u32(r, "qwen4exp.vocab_size");
    }
    if (const auto info = r.value_info("tokenizer.ggml.tokens");
        info && info->array && info->type == gguf::ValueType::STRING &&
        info->count <= static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        return static_cast<int>(info->count);
    }
    if (token_embd != nullptr && token_embd->ne.size() == 2 &&
        token_embd->ne[1] <= static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        return static_cast<int>(token_embd->ne[1]);
    }
    throw std::invalid_argument("qwen4 gguf: missing qwen4exp.vocab_size");
}

std::vector<std::string> gguf_layer_types(const gguf::Reader& r, int num_layers) {
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(num_layers));
    if (r.has("qwen4exp.attention.recurrent_layers")) {
        std::vector<bool> rec;
        try {
            rec = r.get_array<bool>("qwen4exp.attention.recurrent_layers");
        } catch (const gguf::Error& e) {
            throw std::invalid_argument("qwen4 gguf: qwen4exp.attention.recurrent_layers: " + std::string(e.what()));
        }
        if (rec.size() < static_cast<std::size_t>(num_layers)) {
            throw std::invalid_argument(
                "qwen4 gguf: qwen4exp.attention.recurrent_layers has fewer entries than num_hidden_layers");
        }
        for (int i = 0; i < num_layers; ++i) {
            out.emplace_back(rec[static_cast<std::size_t>(i)] ? kLinear : kFull);
        }
        return out;
    }
    const int interval =
        r.has("qwen4exp.full_attention_interval") ? gguf_u32(r, "qwen4exp.full_attention_interval") : 4;
    if (interval <= 0) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.full_attention_interval must be positive");
    }
    for (int i = 0; i < num_layers; ++i) {
        out.emplace_back((i + 1) % interval != 0 ? kLinear : kFull);
    }
    return out;
}

int gguf_moe_intermediate(const gguf::Reader& r, int num_layers) {
    const auto info = r.value_info("qwen4exp.expert_feed_forward_length");
    if (!info) {
        throw std::invalid_argument("qwen4 gguf: missing qwen4exp.expert_feed_forward_length");
    }
    if (!info->array) {
        return gguf_u32(r, "qwen4exp.expert_feed_forward_length");
    }
    if (info->type != gguf::ValueType::UINT32) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.expert_feed_forward_length has the wrong type");
    }
    const auto vals = r.get_array<std::uint32_t>("qwen4exp.expert_feed_forward_length");
    if (vals.size() < static_cast<std::size_t>(num_layers) || num_layers <= 0) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.expert_feed_forward_length has too few entries");
    }
    const std::uint32_t first = vals[0];
    if (first > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.expert_feed_forward_length exceeds int range");
    }
    for (int i = 1; i < num_layers; ++i) {
        if (vals[static_cast<std::size_t>(i)] != first) {
            throw std::invalid_argument("qwen4 gguf: qwen4exp.expert_feed_forward_length must be uniform");
        }
    }
    return static_cast<int>(first);
}

int gguf_compress_ratio(const gguf::Reader& r, const std::vector<std::string>& layer_types) {
    std::vector<std::int32_t> ratios;
    try {
        ratios = r.get_array<std::int32_t>("qwen4exp.attention.compress_ratios");
    } catch (const gguf::Error& e) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.attention.compress_ratios: " + std::string(e.what()));
    }
    if (ratios.size() < layer_types.size()) {
        throw std::invalid_argument(
            "qwen4 gguf: qwen4exp.attention.compress_ratios has fewer entries than num_hidden_layers");
    }
    int ratio = 0;
    for (std::size_t i = 0; i < layer_types.size(); ++i) {
        if (layer_types[i] != kFull) {
            continue;
        }
        const int v = ratios[i];
        if (v <= 0) {
            throw std::invalid_argument(
                "qwen4 gguf: qwen4exp.attention.compress_ratios must be positive on QSA layers");
        }
        if (ratio == 0) {
            ratio = v;
        } else if (v != ratio) {
            throw std::invalid_argument("qwen4 gguf: qwen4exp.attention.compress_ratios must be uniform on QSA layers");
        }
    }
    return ratio;
}

std::vector<int> gguf_ple_layers(const gguf::Reader& r) {
    const auto info = r.value_info("qwen4exp.ple.layers");
    if (!info) {
        return {};
    }
    if (!info->array) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.ple.layers must be an array");
    }
    std::vector<int> out;
    if (info->type == gguf::ValueType::INT32) {
        for (const std::int32_t v : r.get_array<std::int32_t>("qwen4exp.ple.layers")) {
            if (v < 0) {
                throw std::invalid_argument("qwen4 gguf: qwen4exp.ple.layers has negative layer index");
            }
            out.push_back(v);
        }
        return out;
    }
    if (info->type == gguf::ValueType::UINT32) {
        for (const std::uint32_t v : r.get_array<std::uint32_t>("qwen4exp.ple.layers")) {
            if (v > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("qwen4 gguf: qwen4exp.ple.layers exceeds int range");
            }
            out.push_back(static_cast<int>(v));
        }
        return out;
    }
    throw std::invalid_argument("qwen4 gguf: qwen4exp.ple.layers has the wrong type");
}

Qwen4Args parse_gguf(const gguf::Reader& r, const gguf::TensorInfo* token_embd, bool tie_word_embeddings) {
    const int block_count = gguf_u32(r, "qwen4exp.block_count");
    const int nextn = r.has("qwen4exp.nextn_predict_layers") ? gguf_u32(r, "qwen4exp.nextn_predict_layers") : 0;
    if (block_count <= nextn) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.block_count must exceed qwen4exp.nextn_predict_layers");
    }
    const int num_layers = block_count - nextn;
    const int linear_num_value_heads = gguf_u32(r, "qwen4exp.ssm.time_step_rank");
    if (linear_num_value_heads <= 0) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.ssm.time_step_rank must be positive");
    }
    const int ssm_inner_size = gguf_u32(r, "qwen4exp.ssm.inner_size");
    if (ssm_inner_size <= 0 || ssm_inner_size % linear_num_value_heads != 0) {
        throw std::invalid_argument(
            "qwen4 gguf: qwen4exp.ssm.inner_size must be a positive multiple of qwen4exp.ssm.time_step_rank");
    }
    const int head_dim = gguf_u32(r, "qwen4exp.attention.key_length");
    if (head_dim <= 0) {
        throw std::invalid_argument("qwen4 gguf: qwen4exp.attention.key_length must be positive");
    }
    const int rope_dim = gguf_u32(r, "qwen4exp.rope.dimension_count");
    std::vector<std::string> layer_types = gguf_layer_types(r, num_layers);
    const int compress_ratio = gguf_compress_ratio(r, layer_types);
    std::vector<int> engram_layers = gguf_ple_layers(r);

    Qwen4Args a{
        .hidden_size = gguf_u32(r, "qwen4exp.embedding_length"),
        .hc_count = gguf_u32(r, "qwen4exp.hyper_connection.count"),
        .hc_lowrank = gguf_u32(r, "qwen4exp.hyper_connection.low_rank"),
        .rms_norm_eps = gguf_f32(r, "qwen4exp.attention.layer_norm_rms_epsilon"),
        .vocab_size = gguf_vocab_size(r, token_embd),
        .num_hidden_layers = num_layers,
        .layer_types = std::move(layer_types),
        .tie_word_embeddings = tie_word_embeddings,
        .linear_num_key_heads = gguf_u32(r, "qwen4exp.ssm.group_count"),
        .linear_num_value_heads = linear_num_value_heads,
        .linear_key_head_dim = gguf_u32(r, "qwen4exp.ssm.state_size"),
        .linear_value_head_dim = ssm_inner_size / linear_num_value_heads,
        .linear_conv_kernel_dim = gguf_u32(r, "qwen4exp.ssm.conv_kernel"),
        .num_attention_heads = gguf_u32(r, "qwen4exp.attention.head_count"),
        .num_key_value_heads = gguf_u32(r, "qwen4exp.attention.head_count_kv"),
        .head_dim = head_dim,
        .rope_theta = gguf_f32(r, "qwen4exp.rope.freq_base"),
        .partial_rotary_factor = static_cast<double>(rope_dim) / static_cast<double>(head_dim),
        .output_gate_type = "sigmoid",
        .indexer_n_heads = gguf_u32(r, "qwen4exp.attention.indexer.head_count"),
        .indexer_kv_heads = 1,
        .indexer_head_dim = gguf_u32(r, "qwen4exp.attention.indexer.key_length"),
        .indexer_compress_ratio = compress_ratio,
        .indexer_budget = gguf_u32(r, "qwen4exp.attention.indexer.top_k"),
        .num_experts = gguf_u32(r, "qwen4exp.expert_count"),
        .num_experts_per_tok = gguf_u32(r, "qwen4exp.expert_used_count"),
        .moe_intermediate_size = gguf_moe_intermediate(r, num_layers),
        .shared_expert_intermediate_size = gguf_u32(r, "qwen4exp.expert_shared_feed_forward_length"),
        .hidden_act = "silu",
        .norm_topk_prob = true,
    };

    if (!engram_layers.empty()) {
        a.ngram_size = gguf_u32(r, "qwen4exp.ple.ngram_size");
        if (a.ngram_size < 2) {
            throw std::invalid_argument("qwen4 gguf: qwen4exp.ple.ngram_size must be at least 2");
        }
        a.heads_per_ngram = gguf_u32(r, "qwen4exp.ple.heads_per_ngram");
        const int ple_head_dim = gguf_u32(r, "qwen4exp.embedding_length_per_layer_input");
        a.ple_embed_dim = ple_head_dim * (a.ngram_size - 1) * a.heads_per_ngram;
        a.ple_conv_kernel_size = gguf_u32(r, "qwen4exp.ple.conv_kernel");
        a.eos_token_id = gguf_u32(r, "qwen4exp.ple.eos_token_id");
        a.ple_layer_ids.reserve(engram_layers.size());
        for (const int idx : engram_layers) {
            a.ple_layer_ids.push_back(idx + 1);
        }
        a.engram_layers = std::move(engram_layers);
    } else if (r.has("qwen4exp.ple.eos_token_id")) {
        a.eos_token_id = gguf_u32(r, "qwen4exp.ple.eos_token_id");
    }

    for (std::size_t i = 0; i < a.layer_types.size(); ++i) {
        if (a.layer_types[i] == kFull) {
            a.qsa_layers.push_back(static_cast<int>(i));
        }
    }
    return a;
}

}  // namespace

Qwen4Args Qwen4Args::parse(std::string_view text) {
    json config;
    try {
        config = json::parse(text);
    } catch (const json::parse_error& e) {
        throw std::invalid_argument(std::string("qwen4 config: ") + e.what());
    }
    if (!config.is_object()) {
        throw std::invalid_argument("qwen4 config: not a JSON object");
    }
    const auto it = config.find("text_config");
    if (it == config.end()) {
        throw std::invalid_argument("qwen4 config: missing text_config");
    }
    if (!it->is_object()) {
        throw std::invalid_argument("qwen4 config: text_config has the wrong type");
    }
    const json& t = *it;
    const json rope = get<json>(t, "", "rope_parameters");
    Qwen4Args a{
        .hidden_size = get<int>(t, "", "hidden_size"),
        .hc_count = get<int>(t, "", "hc_count"),
        .hc_lowrank = get<int>(t, "", "hc_lowrank"),
        .rms_norm_eps = get<double>(t, "", "rms_norm_eps"),
        .vocab_size = get<int>(t, "", "vocab_size"),
        .num_hidden_layers = get<int>(t, "", "num_hidden_layers"),
        .layer_types = get<std::vector<std::string>>(t, "", "layer_types"),
        .tie_word_embeddings = get<bool>(t, "", "tie_word_embeddings"),
        .linear_num_key_heads = get<int>(t, "", "linear_num_key_heads"),
        .linear_num_value_heads = get<int>(t, "", "linear_num_value_heads"),
        .linear_key_head_dim = get<int>(t, "", "linear_key_head_dim"),
        .linear_value_head_dim = get<int>(t, "", "linear_value_head_dim"),
        .linear_conv_kernel_dim = get<int>(t, "", "linear_conv_kernel_dim"),
        .num_attention_heads = get<int>(t, "", "num_attention_heads"),
        .num_key_value_heads = get<int>(t, "", "num_key_value_heads"),
        .head_dim = get<int>(t, "", "head_dim"),
        .rope_theta = get<double>(rope, "rope_parameters.", "rope_theta"),
        .partial_rotary_factor = get<double>(rope, "rope_parameters.", "partial_rotary_factor"),
        .output_gate_type = get<std::string>(t, "", "output_gate_type"),
        .indexer_n_heads = get<int>(t, "", "indexer_n_heads"),
        .indexer_kv_heads = get<int>(t, "", "indexer_kv_heads"),
        .indexer_head_dim = get<int>(t, "", "indexer_head_dim"),
        .indexer_compress_ratio = get<int>(t, "", "indexer_compress_ratio"),
        .indexer_budget = get<int>(t, "", "indexer_budget"),
        .num_experts = get<int>(t, "", "num_experts"),
        .num_experts_per_tok = get<int>(t, "", "num_experts_per_tok"),
        .moe_intermediate_size = get<int>(t, "", "moe_intermediate_size"),
        .shared_expert_intermediate_size = get<int>(t, "", "shared_expert_intermediate_size"),
        .hidden_act = get<std::string>(t, "", "hidden_act"),
        .norm_topk_prob = get_or<bool>(t, "", "norm_topk_prob", true),
        .ple_layer_ids = get<std::vector<int>>(t, "", "ple_layer_ids"),
        .ple_embed_dim = get<int>(t, "", "ple_embed_dim"),
        .ple_conv_kernel_size = get<int>(t, "", "ple_conv_kernel_size"),
        .ngram_size = get<int>(t, "", "ngram_size"),
        .heads_per_ngram = get<int>(t, "", "heads_per_ngram"),
        .ngram_vocab_size_base = get<int>(t, "", "ngram_vocab_size_base"),
        .make_ngram_vocab_size_divisible_by = get<int>(t, "", "make_ngram_vocab_size_divisible_by"),
        .split_ngram_parts = get<int>(t, "", "split_ngram_parts"),
        .eos_token_id = get<int>(t, "", "eos_token_id"),
    };
    for (std::size_t i = 0; i < a.layer_types.size(); ++i) {
        if (a.layer_types[i] == kFull) {
            a.qsa_layers.push_back(static_cast<int>(i));
        }
    }
    for (const int id : a.ple_layer_ids) {
        a.engram_layers.push_back(id - 1);
    }
    return a;
}

Qwen4Args Qwen4Args::read(const DevicePack& pack) {
    return parse(pack.metadata().get<std::string>("ttiom-pack.config.hf"));
}

Qwen4Args Qwen4Args::from_gguf(const gguf::Reader& reader) {
    bool multi_shard = false;
    if (const auto sc = reader.value_info("split.count"); sc && !sc->array && sc->type == gguf::ValueType::UINT16) {
        multi_shard = reader.get<std::uint16_t>("split.count") > 1U;
    }
    const gguf::TensorInfo* tok = reader.find("token_embd.weight");
    const bool tied =
        !multi_shard && !reader.tensors().empty() && tok != nullptr && reader.find("output.weight") == nullptr;
    return parse_gguf(reader, tok, tied);
}

Qwen4Args Qwen4Args::from_gguf(const GgufSet& set) {
    const auto tok = set.find("token_embd.weight");
    const bool tied = tok.has_value() && !set.find("output.weight").has_value();
    return parse_gguf(set.metadata(), tok ? tok->info : nullptr, tied);
}

void check_args(const Qwen4Args& args, const dense::Config& config) {
    const ModelConstants& constants = qwen4::constants();
    const auto against_model = [](std::string_view field, int pack, int fixed) {
        if (pack != fixed) {
            refuse(std::format("the Device Pack's {} is {}, the Model's {}", field, pack, fixed));
        }
    };
    against_model("num_hidden_layers", args.num_hidden_layers, constants.layers);
    against_model("num_experts", args.num_experts, constants.experts);
    against_model("num_experts_per_tok", args.num_experts_per_tok, constants.k);
    const auto against_gr = [](std::string_view field, int pack, int fixed) {
        if (pack != fixed) {
            refuse(std::format("the Device Pack's {} is {}, GR's stages' {}", field, pack, fixed));
        }
    };
    against_gr("hidden_size", args.hidden_size, kHiddenSize);
    against_gr("hc_count", args.hc_count, kHcCount);
    against_gr("hc_lowrank", args.hc_lowrank, kHcLowrank);
    if (args.layer_types.size() != static_cast<std::size_t>(args.num_hidden_layers)) {
        refuse(std::format(
            "the Device Pack's layer_types has {} entries, its num_hidden_layers {}",
            args.layer_types.size(),
            args.num_hidden_layers));
    }
    for (std::size_t i = 0; i < args.layer_types.size(); ++i) {
        if (args.layer_types[i] != kLinear && args.layer_types[i] != kFull) {
            refuse(std::format(
                "the Device Pack's layer_types[{}] is {}, not {} or {}", i, args.layer_types[i], kLinear, kFull));
        }
    }
    if (args.tie_word_embeddings) {
        refuse("the Device Pack's tie_word_embeddings is true, GR's head needs false");
    }
    if (args.hidden_act != "silu") {
        refuse(std::format("the Device Pack's hidden_act is {}, MOE's Shared Expert needs silu", args.hidden_act));
    }
    if (!args.norm_topk_prob) {
        refuse("the Device Pack's norm_topk_prob is false, MOE's router needs true");
    }
    if (const std::int64_t max_context = qwen4::limits().max_context; config.context_length > max_context) {
        refuse(std::format("context_length {} is over the Model's max_context {}", config.context_length, max_context));
    }
}

moe::MoeShape moe_shape(const Qwen4Args& args) {
    return moe::MoeShape{
        .layers = args.num_hidden_layers,
        .experts = args.num_experts,
        .k = args.num_experts_per_tok,
        .dim = args.hidden_size,
        .inter = args.moe_intermediate_size,
        .swiglu_limit = 0.0f};  // none
}

}  // namespace ttiom::models::qwen4
