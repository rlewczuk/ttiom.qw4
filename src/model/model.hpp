// SPDX-License-Identifier: Apache-2.0

// Qwen4-35B-A3B model constants, limits, and entry points.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "engine/memory_ledger.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/hardware_defaults.hpp"
#include "ttiom/engine/kv_policy.hpp"

namespace ttiom {
class GgufSet;
}  // namespace ttiom

namespace ttiom::dense {
struct Config;
}  // namespace ttiom::dense

namespace ttiom::engram {
class HashPolicy;
}

namespace ttiom::engine {
class Config;
}

namespace ttiom::gguf {
class Reader;
}

namespace ttiom::models::qwen4 {

struct ModelLimits {                   // a shared key's range under Qwen4
    std::int64_t max_context;          // context_length's maximum
    std::int64_t chunk_granule;        // prefill.chunk_tokens, .shared_chunk_tokens: a multiple of it
    std::int64_t chunk_granule_above;  // above it, also a multiple of it (0: no such step)
};

struct ModelConstants {  // the fixed values: read where no pack is open; each recipe checks its pack against them
    int layers;          // Backbone layers
    int experts;         // Routed Experts per layer
    int k;               // Routed Experts per token
    int restore_ids;     // the Engram hash history, ModelInfo::restore_ids and restore()'s tail
};

inline constexpr std::string_view kId = "qwen4";
inline constexpr std::string_view kServedName = "qwen4-35b-a3b";

const ModelLimits& limits();
const ModelConstants& constants();
const std::vector<engine::HardwareRow>& hardware_rows();

// The memory ledger's measured constants.
engine::LedgerModel ledger();

// The device's codec, from the portable GgufSet.
std::unique_ptr<engine::Codec> open_codec(const GgufSet&);

// The end tokens (ModelInfo::end_ids, the primary first). std::runtime_error naming a text the codec lacks.
std::vector<std::int32_t> end_ids(const engine::Codec&);

// The fake backend's description: its ByteCodec and logit ids.
const engine::FakeCodec& fake_codec();

class Recipe;

// The layer recipe of the portable GgufSet, with the Drafter of `drafter` (RecipeOptions::drafter) when not null.
std::unique_ptr<Recipe> open_recipe(const GgufSet&, const dense::Config&, const GgufSet* drafter = nullptr);

// The Engram hashing of the portable GgufSet.
std::unique_ptr<engram::HashPolicy> engram_policy(const GgufSet&);

// The policy's history (0 for none) against constants().restore_ids; std::invalid_argument when they differ.
void check_engram_policy(const engram::HashPolicy*);

// The Prompt Cache's layout and reach rule.
engine::KvPolicy kv_policy(const engine::Config&, bool drafter = false);
engine::KvReachRule reach_rule(std::int32_t sets);
engine::KvPolicy fake_kv_policy(bool drafter = false);

// Qwen's codec over a Device Pack header's tokenizer.ggml.* keys (each string encoded alone, joins_strings false);
// std::runtime_error unless its tokenizer.ggml.pre is qwen4.
std::unique_ptr<engine::TokenizerCodec> codec_of(const gguf::Reader& header);

}  // namespace ttiom::models::qwen4
