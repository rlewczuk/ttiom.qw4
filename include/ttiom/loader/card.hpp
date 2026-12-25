// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ttiom/loader/error.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom {

class GgufSet;

constexpr std::uint32_t kSupportedCardLayoutVersion = 2;
constexpr std::uint64_t kCardAlignment = 4096;
constexpr std::uint64_t kQ8ScaleStripBytes = 64;

struct CardFidelity {
    std::string bulk_dense;
    std::string shared_expert;
    std::string small_dense;
    std::string lm_head;
    std::string routed_experts;
};

struct CardOverride {
    std::optional<std::string> dtype;
    std::optional<std::string> fidelity;
};

struct CardProfile {
    std::string profile_name;
    std::string cli_profile;
    std::string dense_dtype;
    std::string expert_dtype;
    std::string shared_expert_dtype;
    std::string kv_dtype;
    std::string index_dtype;
    std::vector<std::string> fp32_parts;
    CardFidelity fidelity;
    std::unordered_map<std::string, CardOverride> overrides;
    std::string profile_sha256;
};

struct CardDevice {
    std::string arch;
    std::uint32_t dram_banks = 0;
    std::array<std::uint32_t, 2> worker_grid{0, 0};
    std::string harvesting;
    std::uint32_t page_alignment = 0;
};

struct CardGptq {
    bool enabled = false;
    double damp = 0.0;
    std::string dead_policy;
    int exp_search = 0;
    std::optional<std::string> hessian_sha256;
    std::uint64_t calibration_tokens = 0;
    double agentic_weight = 1.0;
};

struct CardSource {
    std::string source_file;
    std::string source_format;
    std::string source_sha256;
    std::string converter_commit;
    CardGptq gptq;
};

struct CardTensorDesc {
    std::string layout;
    std::uint32_t banks = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t nt_per_bank = 0;
    std::uint64_t bank_stride_bytes = 0;
    std::uint32_t tile_bytes = 0;
    std::uint64_t scale_offset_bytes = 0;
    std::uint32_t group_k_tiles = 0;
    std::uint32_t cols_per_worker = 0;
    std::uint32_t experts = 0;
    std::uint32_t pages_per_slot = 0;
    std::vector<std::string> transforms;

    bool has_transform(std::string_view name) const;
};

struct CardMetadata {
    bool has_layout_version = false;
    std::uint32_t layout_version = 0;
    CardProfile profile;
    CardDevice device;
    CardSource source;
    std::unordered_map<std::string, CardTensorDesc> tensors;
    // Recorded during header parse so validate_card_file() emits the formatted refusal block.
    std::optional<std::string> parse_error;

    const CardTensorDesc* find_tensor(std::string_view name) const;
};

struct CardRuntimeInfo {
    std::string arch = "blackhole";
    std::uint32_t dram_banks = 8;
    std::array<std::uint32_t, 2> worker_grid{11, 10};
    std::uint32_t layout_version = kSupportedCardLayoutVersion;
};

// Thrown by validate_card_file() when a Card File is incompatible with the runtime engine/device.
// what() holds the exact multi-line stderr refusal block (no "<path>: " prefix).
class CardIncompatibleError : public LoadError {
public:
    explicit CardIncompatibleError(const std::string& refusal_block) : LoadError(refusal_block) {}
};

// Tile/page byte size for a known private Card type (0 if unknown).
std::uint32_t card_tile_bytes(gguf::Type type);

// Validate `desc` against `type` and `ne` and return its exact unpadded payload byte size.
// Throws std::runtime_error with a diagnostic reason if invalid.
std::uint64_t expected_card_tensor_bytes(
    const CardTensorDesc& desc, gguf::Type type, std::span<const std::uint64_t> ne);

// Parse shard-0 ttiom.card.* keys into CardMetadata without throwing on missing/malformed keys
// (any anomaly is captured in parse_error while parsing remaining fields for the refusal message).
CardMetadata parse_card_metadata(const gguf::Reader& shard0);

// Validate a Card File GgufSet against `runtime` before any device DRAM allocation.
// No-op when !set.is_card_file(). Throws CardIncompatibleError on any mismatch.
void validate_card_file(const GgufSet& set, const CardRuntimeInfo& runtime, std::string_view eng_commit);

}  // namespace ttiom
