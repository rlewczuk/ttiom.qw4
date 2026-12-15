// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::engram::detail {

struct PleTableInfo {
    int layer_id = 0;
    std::filesystem::path shard_path;
    std::uint64_t data_offset = 0;
    std::uint64_t rows = 0;
    std::size_t row_bytes = 0;
    gguf::Type type = gguf::Type::Q8_0;
    float scale = 1.0f;
    bool has_scale = false;
};

// Reads qwen4exp.ple.layers (ARRAY[INT32] or ARRAY[UINT32]) from shard 0.
std::vector<int> gguf_ple_layers(const GgufSet& gguf);

// Validates qwen4exp.ple.layers (1 layer), per_layer_token_embd.weight ([128, ple_rows], dequantizable type with
// 128 % block_elems == 0), and optional per_layer_token_embd.scale (F32, [1]).
PleTableInfo gguf_ple_table(const GgufSet& gguf);

// Decodes one unpadded PLE row (kRowValues elements) into bf16 (RNE) using `scratch` without heap allocation.
void decode_row(
    gguf::Type type,
    float scale,
    bool has_scale,
    std::span<const std::byte> raw,
    std::span<float, static_cast<std::size_t>(kRowValues)> scratch,
    std::span<bfloat16> out);

}  // namespace ttiom::engram::detail
