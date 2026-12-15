// SPDX-License-Identifier: Apache-2.0

// Qwen4's Engram hashing and stored row layout (HF's Qwen4MoeTextNGramEmbedding):
// raw token ids, heads 0–7 the bigram (t0·m0 ⊕ t1·m1), 8–15 the trigram (⊕ t2·m2), each mod prime + offset;
// an EOS among a token's predecessors replaces it and every older one by the EOS, the token's own EOS never cuts.
// Rows are 128 values stored as 4 GGUF Q8_0 blocks (136 B: fp16 scale + 32 int8 per block).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::engram {

inline constexpr std::string_view kRowFormat = "q8_0";
inline constexpr int kRowValues = 128;
inline constexpr std::size_t kRowBytes = 136;  // kRowValues / 32 · 34
inline constexpr int kHistory = 2;             // lookbacks: n-grams of up to 3 ids
inline constexpr int kLayers = 1;              // Engram layers (tables), in EngramFile::layers()' order
inline constexpr int kColumns = 16;            // row ids per token: 2 n-gram sizes × 8 heads
inline constexpr int kMultipliers = 3;         // one per n-gram position
inline constexpr std::int32_t kVocab = 248'320;
inline constexpr std::int32_t kEos = 248'044;  // config.hf's eos_token_id: the context before the start, the cut
// The largest multiplier: no product with an id < kVocab exceeds 2^63 − 1 (HF builds its multipliers so).
inline constexpr std::int64_t kMaxMultiplier = INT64_MAX / kVocab;

// The Engram File's identity and its (only) table's hash constants as stored, unchecked: HashPolicy checks them.
struct HashConstants {
    std::filesystem::path file{};  // named in every file-side refusal
    std::uint32_t version = 0;
    std::string hash_family{}, row_format{};
    std::vector<int> layer_ids{};                                  // every table's (EngramFile::layers())
    std::vector<std::int64_t> multipliers{}, primes{}, offsets{};  // layer_ids[0]'s, at their stored lengths

    // Copies only; never throws on content.
    static HashConstants from(const EngramFile& file);
    // Reads qwen4exp.ple.* metadata from shard 0 of a portable GGUF set.
    static HashConstants from(const GgufSet& gguf);
};

// The config.hf fields HashPolicy checks against Qwen4's compiled-in Engram layout.
struct HashConfig {
    int eos_token_id = kEos;
    int vocab_size = kVocab;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    std::vector<int> ple_layer_ids = {2};
    int ple_embed_dim = kColumns * kRowValues;
    int ple_conv_kernel_size = 4;

    static HashConfig qwen4() { return {}; }
};

// Qwen4's n-gram hashing; const, thread-safe, allocates nothing after construction.
class HashPolicy {
public:
    // Every check, the file's first (version 2, hash_family qwen4, row_format q8_0, one table, layer_ids [1], 3
    // multipliers, 16 primes and offsets, each multiplier odd in (0, kMaxMultiplier], each prime in [1, 2^32) and
    // offset in [0, 2^32 − prime]), then config.hf's (eos_token_id, vocab_size, ngram_size, heads_per_ngram,
    // ple_layer_ids, ple_embed_dim, ple_conv_kernel_size). The first failing one throws std::runtime_error naming the
    // file or config.hf key, the value found, the value expected and qwen4.
    explicit HashPolicy(const HashConstants& constants, const HashConfig& config = HashConfig::qwen4());

    // Reads qwen4exp.ple.* metadata from shard 0, validates per_layer_token_embd.{weight,scale} and head ranges,
    // and returns the validated HashPolicy. Throws std::runtime_error naming shard/key/tensor on any mismatch.
    static HashPolicy open(const GgufSet& gguf);

    static constexpr int history() { return kHistory; }
    static constexpr int layers() { return kLayers; }
    static constexpr int columns() { return kColumns; }
    static constexpr std::int32_t vocab() { return kVocab; }

    // The row ids of `id` at Engram layer `layer` (0) after `previous`: the Session's last ids,
    // oldest first, at most history() of them (fewer near the sequence start; padded with kEos).
    void rows(int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const;

private:
    std::array<std::uint64_t, kMultipliers> multipliers_{};
    std::array<std::uint64_t, kColumns> primes_{}, offsets_{};
};

// GGUF Q8_0 blocks, each an fp16 scale d then 32 int8 → bf16 (int8 × d in fp32, d exact, subnormals included; RNE);
// out.size() a multiple of 32, row.size() = out.size() · 34 / 32, else std::invalid_argument.
void dequantize_q8_0(std::span<const std::byte> row, std::span<bfloat16> out);

}  // namespace ttiom::engram
