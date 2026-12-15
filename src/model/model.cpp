// SPDX-License-Identifier: Apache-2.0

#include "model/model.hpp"

#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/dense/args.hpp"
#include "model/dense/recipe.hpp"
#include "model/fp32.hpp"
#include "model/kv_format.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::models::qwen4 {

namespace {

using engine::HardwareRow;

// The end texts, primary first (generation_config.json's eos_token_id).
constexpr std::string_view im_end = "<|im_end|>";
constexpr std::string_view end_of_text = "<|endoftext|>";

// The fake's codec: the ChatML, reasoning and tool-call texts of the chat template; <|endoftext|> is held down, the
// markup bytes `<`, `/`, `"` (id 3 + b) and the tool-call tags are the ids fake.markup_logit lifts.
engine::FakeCodec make_fake_codec() {
    return engine::FakeCodec{
        .specials =
            {{std::string(end_of_text), 0},
             {std::string(im_end), 1},
             {"<|im_start|>", 2},
             {"<think>", 259},
             {"</think>", 260},
             {"<tool_call>", 261},
             {"</tool_call>", 262}},
        .pre = "qwen4",
        .joins_strings = false,
        .held_ids = {0},
        .markup_ids = {3 + '<', 3 + '/', 3 + '"', 261, 262}};
}

// One (cores, cap) row: MXFP4 by default, chunk 2,048 and the sweep at its "auto" value under both forms.
HardwareRow row(int cores, std::uint64_t gib, std::string name) {
    using Values = std::vector<std::pair<std::string, nlohmann::json>>;
    const Values values{{"prefill.chunk_tokens", 2048}, {"prefill.sweep_tokens", "auto"}};
    return HardwareRow{
        .cores = cores,
        .cap_mib = gib * 1024,
        .name = std::move(name),
        .forms = {{.form = "mxfp4", .values = values}, {.form = "bfp8_b", .values = values}}};
}

std::vector<HardwareRow> hardware_table() {
    // Measured: 007-QWEN4-35B/QWEN-RUNS/BENCH (2026-12-14, clean build adabe770, --cold --runs 3):
    // runs 1-4 (mxfp4) and runs 12-15 (bfp8_b); decode / prefill tok/s recorded in docs/engine.md § Hardware defaults.
    return {row(8, 128, "8c-128"), row(8, 160, "8c-top"), row(16, 128, "16c-128"), row(16, 160, "16c-top")};
}

}  // namespace

void check_manifest_name(std::string_view name) {
    if (name != kManifestName) {
        throw std::invalid_argument(
            "manifest name " + std::string(name) + " is not supported (expected: " + std::string(kManifestName) + ")");
    }
}

const ModelLimits& limits() {
    static const ModelLimits l{
        .max_context = 1'048'576, .chunk_granule = 32, .chunk_granule_above = 256, .host_forms = {"mxfp4", "bfp8_b"}};
    return l;
}

const ModelConstants& constants() {
    static const ModelConstants c{.layers = 40, .experts = 256, .k = 8, .restore_ids = 2};
    return c;
}

const std::vector<engine::HardwareRow>& hardware_rows() {
    static const std::vector<engine::HardwareRow> rows = hardware_table();
    return rows;
}

ModelFiles files() {
    const ModelConstants& c = constants();
    return {
        .required = {FileRole::device_pack, FileRole::coded_pack, FileRole::engram, FileRole::usage_profile},
        .optional = {FileRole::coded_pack_bfp8},
        .shape = {.layers = c.layers, .experts = c.experts, .hidden = 2048, .intermediate = 512}};
}

// Each Host Form's source: MXFP4's the Coded Pack, BFP8_b's the BFP8_b Coded Pack.
std::vector<std::string> kv_files(std::string_view host_form) {
    if (host_form == "mxfp4") {
        return {"device-pack", "coded-pack", "engram"};
    }
    if (host_form == "bfp8_b") {
        return {"device-pack", "coded-pack-bfp8", "engram"};
    }
    throw std::invalid_argument("qwen4: no host.form " + std::string(host_form) + "; it has mxfp4 and bfp8_b");
}

// Final measured: QWEN-RUNS/PLACEMENT (2026-12-14; method in docs/architecture.md § 10.8).
engine::LedgerModel ledger() {
    return {
        // Allowance (not measured; Engram File is read buffered and reclaimed under the cap): 1 GB. Verified across
        // PLACEMENT runs 1-10 (2026-12-14): no run's scope passed its cap. final: QWEN-RUNS/PLACEMENT.
        .engram_allowance = 1'000'000'000,
        // Intercept of ASSEMBLY's least-squares fit (runs 1-3, 2026-12-11, chunk 2,048 / 512 / 1,024, residuals
        // within 0.03 % of RSS), kept because all PLACEMENT runs 1-10 (2026-12-14) stayed within |ledger_ratio - 1|
        // <= 0.013 (bound 0.03). final: QWEN-RUNS/PLACEMENT.
        .fixed_buffers = 1'208'929'552,
        // Slope of ASSEMBLY's least-squares fit (runs 1-3, 2026-12-11), B per chunk row; kept because all PLACEMENT
        // runs 1-10 (2026-12-14) stayed within |ledger_ratio - 1| <= 0.013 (bound 0.03). final: QWEN-RUNS/PLACEMENT.
        .prefill_per_row = 62'025,
        // Measured from PLACEMENT run 6 (prefill.sweep_tokens=8,192, R=2,048) against run 1 (sweep=2,048, R=2,048)
        // on 2026-12-14: (delta median VmRSS 227,893,248 B - delta host_form_scratch 76,136,448 B) / 6,144 rows =
        // 24,700 B/row; larger than ASSEMBLY's code-derived 23,923 B/row (+777 B/row allocator growth and page
        // rounding). final: QWEN-RUNS/PLACEMENT.
        .sweep_per_row = 24'700,
        // Least-squares slope of (median VmRSS from host_cache_loaded on - other anonymous entries - 470,000 * S)
        // against S * C over PLACEMENT runs 1-5 (C = 128k..1M at S = 1, and C = 256k at S = 4, 2026-12-14): 5.09
        // B/token -> 5 B/token; shared kSessionBytes (470,000 B) checked by run 5 (ledger_ratio within 0.03).
        // final: QWEN-RUNS/PLACEMENT.
        .session_token_bytes = 5};
}

std::unique_ptr<engine::Codec> open_codec(const ModelDir& dir) { return codec_of(dir.device_pack().metadata()); }

std::unique_ptr<engine::Codec> open_codec(const GgufSet& set) { return codec_of(set.metadata()); }

std::vector<std::int32_t> end_ids(const engine::Codec& codec) {
    std::vector<std::int32_t> ids;
    for (const std::string_view text : {im_end, end_of_text}) {
        const auto id = codec.special(text);
        if (!id) {
            throw std::runtime_error("qwen4: the codec has no end token " + std::string(text));
        }
        ids.push_back(*id);
    }
    return ids;
}

const engine::FakeCodec& fake_codec() {
    static const engine::FakeCodec fake = make_fake_codec();
    return fake;
}

std::unique_ptr<Recipe> open_recipe(const ModelDir& dir, const dense::Config& config) {
    return std::make_unique<Recipe>(dir, config, fp32(config));
}

std::unique_ptr<Recipe> open_recipe(const GgufSet& set, const dense::Config& config) {
    return std::make_unique<Recipe>(set, config, fp32(config));
}

std::unique_ptr<engram::HashPolicy> engram_policy(const ModelDir& dir) {
    const Qwen4Args args = Qwen4Args::read(dir.device_pack());
    const ttiom::engram::HashConfig cfg{
        .eos_token_id = args.eos_token_id,
        .vocab_size = args.vocab_size,
        .ngram_size = args.ngram_size,
        .heads_per_ngram = args.heads_per_ngram,
        .ple_layer_ids = args.ple_layer_ids,
        .ple_embed_dim = args.ple_embed_dim,
        .ple_conv_kernel_size = args.ple_conv_kernel_size};
    return std::make_unique<ttiom::engram::HashPolicy>(ttiom::engram::HashConstants::from(dir.engram()), cfg);
}

std::unique_ptr<engram::HashPolicy> engram_policy(const GgufSet& set) {
    return std::make_unique<ttiom::engram::HashPolicy>(ttiom::engram::HashPolicy::open(set));
}

void check_engram_policy(const engram::HashPolicy* policy) {
    const int history = policy != nullptr ? policy->history() : 0;
    const int expected = constants().restore_ids;
    if (history != expected) {
        throw std::invalid_argument(
            "Model " + std::string(kId) + ": the Engram policy keeps " + std::to_string(history) +
            " ids, the description " + std::to_string(expected));
    }
}

engine::KvPolicy kv_policy(const engine::Config& config) { return engine::KvPolicy::device(kv_format(config).format); }

engine::KvReachRule reach_rule(std::int32_t sets) { return engine::KvReachRule(sets); }

engine::KvPolicy fake_kv_policy() { return engine::KvPolicy::fake(); }

std::unique_ptr<engine::TokenizerCodec> codec_of(const gguf::Reader& header) {
    constexpr std::string_view key = "tokenizer.ggml.pre";
    const std::string pre = header.has(key) ? header.get<std::string>(key) : "";
    if (pre != "qwen4") {
        throw std::runtime_error("qwen4: the Device Pack's " + std::string(key) + " is \"" + pre + "\", not qwen4");
    }
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(header), false);
}

}  // namespace ttiom::models::qwen4
