// SPDX-License-Identifier: Apache-2.0

#include "engram/gguf_table.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::engram::detail {

namespace {

bool is_dequantizable(gguf::Type type) {
    switch (type) {
        case gguf::Type::I8:
        case gguf::Type::I32:
        case gguf::Type::I64: return false;
        default: return true;
    }
}

}  // namespace

std::vector<int> gguf_ple_layers(const GgufSet& gguf) {
    constexpr std::string_view kKey = "qwen4exp.ple.layers";
    const gguf::Reader& shard0 = gguf.metadata();
    const auto info = shard0.value_info(kKey);
    if (!info) {
        throw std::runtime_error(shard0.path().string() + ": missing key " + std::string(kKey));
    }
    if (!info->array) {
        throw std::runtime_error(shard0.path().string() + ": " + std::string(kKey) + " is not an array");
    }
    std::vector<int> layers;
    if (info->type == gguf::ValueType::INT32) {
        const auto raw = shard0.get_array<std::int32_t>(kKey);
        layers.reserve(raw.size());
        for (const std::int32_t v : raw) {
            layers.push_back(static_cast<int>(v));
        }
        return layers;
    }
    if (info->type == gguf::ValueType::UINT32) {
        const auto raw = shard0.get_array<std::uint32_t>(kKey);
        layers.reserve(raw.size());
        for (const std::uint32_t v : raw) {
            if (v > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(
                    shard0.path().string() + ": " + std::string(kKey) + " entry " + std::to_string(v) +
                    " overflows int");
            }
            layers.push_back(static_cast<int>(v));
        }
        return layers;
    }
    throw std::runtime_error(
        shard0.path().string() + ": " + std::string(kKey) + " has unsupported element type; expected INT32 or UINT32");
}

PleTableInfo gguf_ple_table(const GgufSet& gguf) {
    const gguf::Reader& shard0 = gguf.metadata();
    const std::vector<int> layers = gguf_ple_layers(gguf);
    if (layers.size() != 1) {
        throw std::runtime_error(
            shard0.path().string() + ": qwen4exp.ple.layers has " + std::to_string(layers.size()) +
            " entries; expected 1");
    }

    constexpr std::string_view kWeight = "per_layer_token_embd.weight";
    const auto found = gguf.find(kWeight);
    if (!found) {
        throw std::runtime_error(shard0.path().string() + ": missing tensor " + std::string(kWeight));
    }
    const std::filesystem::path& shard_path = gguf.shard_paths()[found->shard];
    const gguf::TensorInfo& info = *found->info;
    if (info.ne.size() != 2 || info.ne[0] != static_cast<std::uint64_t>(kRowValues) || info.ne[1] == 0) {
        throw std::runtime_error(
            shard_path.string() + ": " + std::string(kWeight) + " has invalid shape; expected [" +
            std::to_string(kRowValues) + ", ple_rows] with ple_rows > 0");
    }

    gguf::TypeTraits tr{};
    try {
        tr = gguf::traits(info.type);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(shard_path.string() + ": " + std::string(kWeight) + ": " + e.what());
    }
    if (!is_dequantizable(info.type)) {
        throw std::runtime_error(
            shard_path.string() + ": " + std::string(kWeight) + " has unsupported type " +
            std::string(gguf::type_name(info.type)));
    }
    if (static_cast<std::uint32_t>(kRowValues) % tr.block_elems != 0) {
        throw std::runtime_error(
            shard_path.string() + ": " + std::string(kWeight) + " ne[0] " + std::to_string(kRowValues) +
            " is not divisible by " + std::string(gguf::type_name(info.type)) + " block size " +
            std::to_string(tr.block_elems));
    }
    const std::size_t row_bytes =
        (static_cast<std::size_t>(kRowValues) / static_cast<std::size_t>(tr.block_elems)) * tr.block_bytes;

    float scale = 1.0f;
    bool has_scale = false;
    constexpr std::string_view kScale = "per_layer_token_embd.scale";
    if (const auto scale_found = gguf.find(kScale); scale_found.has_value()) {
        const std::filesystem::path& scale_shard = gguf.shard_paths()[scale_found->shard];
        const gguf::TensorInfo& sinfo = *scale_found->info;
        if (sinfo.type != gguf::Type::F32) {
            throw std::runtime_error(
                scale_shard.string() + ": " + std::string(kScale) + " has type " +
                std::string(gguf::type_name(sinfo.type)) + "; expected F32");
        }
        if (sinfo.ne.size() != 1 || sinfo.ne[0] != 1 || sinfo.size != sizeof(float)) {
            throw std::runtime_error(scale_shard.string() + ": " + std::string(kScale) + " must have shape [1] (4 B)");
        }
        io::AlignedBuffer buf;
        const auto bytes = gguf.read(FileRange{scale_found->shard, sinfo.offset, sizeof(float)}, buf);
        std::memcpy(&scale, bytes.data(), sizeof(float));
        has_scale = (info.type == gguf::Type::F8_E4M3);
    }

    return PleTableInfo{
        .layer_id = layers[0],
        .shard_path = shard_path,
        .data_offset = info.offset,
        .rows = info.ne[1],
        .row_bytes = row_bytes,
        .type = info.type,
        .scale = scale,
        .has_scale = has_scale,
    };
}

}  // namespace ttiom::engram::detail
