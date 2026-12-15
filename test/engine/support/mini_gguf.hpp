// SPDX-License-Identifier: Apache-2.0

// Minimal valid qwen4exp GGUF writers for engine host tests (config, device_backend, process).

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

#include "gguf_writer.hpp"

namespace ttiom::test::engine {

struct MiniGgufSpec {
    std::uint32_t layers = 2;
    std::uint32_t experts = 4;
    std::uint32_t hidden = 64;
    std::uint32_t intermediate = 64;
    gguf::Type gate_type = gguf::Type::MXFP4;
    gguf::Type up_type = gguf::Type::MXFP4;
    gguf::Type down_type = gguf::Type::MXFP4;
    std::string arch = "qwen4exp";
    std::uint32_t alignment = 4096;
};

inline std::vector<std::byte> valid_payload(gguf::Type type, const std::vector<std::uint64_t>& ne) {
    const auto tr = gguf::traits(type);
    std::uint64_t elems = 1;
    for (std::uint64_t n : ne) {
        elems *= n;
    }
    const std::uint64_t blocks = elems / tr.block_elems;
    std::vector<std::byte> out(blocks * tr.block_bytes, std::byte{0});
    if (type == gguf::Type::MXFP4) {
        for (std::uint64_t b = 0; b < blocks; ++b) {
            out[b * 17] = std::byte{127};  // E8M0 scale = 1.0 (in valid range 3..252)
            for (std::size_t j = 1; j < 17; ++j) {
                out[b * 17 + j] = std::byte{0x11};
            }
        }
    } else if (type == gguf::Type::Q8_0) {
        for (std::uint64_t b = 0; b < blocks; ++b) {
            out[b * 34] = std::byte{0x00};
            out[b * 34 + 1] = std::byte{0x3c};  // fp16 scale = 1.0
            for (std::size_t j = 2; j < 34; ++j) {
                out[b * 34 + j] = std::byte{0x01};
            }
        }
    }
    return out;
}

inline std::filesystem::path write_mini_gguf(const std::filesystem::path& path, const MiniGgufSpec& spec = {}) {
    GgufWriter w;
    w.set_alignment(spec.alignment);
    w.add_string("general.architecture", spec.arch);
    w.add_u32("qwen4exp.block_count", spec.layers);
    w.add_u32("qwen4exp.expert_count", spec.experts);
    w.add_u32("qwen4exp.embedding_length", spec.hidden);
    w.add_u32("qwen4exp.expert_feed_forward_length", spec.intermediate);
    w.add_tensor("token_embd.weight", gguf::Type::BF16, {spec.hidden, 8});
    w.add_tensor("per_layer_token_embd.weight", gguf::Type::Q8_0, {128, 4});
    for (std::uint32_t l = 0; l < spec.layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const std::vector<std::uint64_t> gu_ne{spec.hidden, spec.intermediate, spec.experts};
        const std::vector<std::uint64_t> dn_ne{spec.intermediate, spec.hidden, spec.experts};
        w.add_tensor(pfx + "ffn_gate_exps.weight", spec.gate_type, gu_ne, valid_payload(spec.gate_type, gu_ne));
        w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, gu_ne, valid_payload(spec.up_type, gu_ne));
        w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, dn_ne, valid_payload(spec.down_type, dn_ne));
    }
    w.write(path);
    return path;
}

inline std::vector<std::filesystem::path> write_mini_sharded_gguf(
    const std::filesystem::path& dir, const std::string& prefix, const MiniGgufSpec& spec = {}) {
    const std::uint16_t count = 2;
    const std::int32_t total_tensors = static_cast<std::int32_t>(2 + 3 * spec.layers);
    std::vector<std::filesystem::path> paths;
    for (std::uint16_t s = 0; s < count; ++s) {
        paths.push_back(dir / std::format("{}-{:05d}-of-{:05d}.gguf", prefix, s + 1, count));
    }
    {
        GgufWriter w;
        w.set_alignment(spec.alignment);
        w.add_string("general.architecture", spec.arch);
        w.add_u32("qwen4exp.block_count", spec.layers);
        w.add_u32("qwen4exp.expert_count", spec.experts);
        w.add_u32("qwen4exp.embedding_length", spec.hidden);
        w.add_u32("qwen4exp.expert_feed_forward_length", spec.intermediate);
        w.add_u16("split.no", 0);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("token_embd.weight", gguf::Type::BF16, {spec.hidden, 8});
        w.add_tensor("blk.0.ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor("blk.0.ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor("blk.0.ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        w.write(paths[0]);
    }
    {
        GgufWriter w;
        w.set_alignment(spec.alignment);
        w.add_u16("split.no", 1);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("per_layer_token_embd.weight", gguf::Type::Q8_0, {128, 4});
        for (std::uint32_t l = 1; l < spec.layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        }
        w.write(paths[1]);
    }
    return paths;
}

}  // namespace ttiom::test::engine
