// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ttiom/loader/card.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

enum class Matrix : std::uint8_t { gate, up, down };

struct ShardTensor {
    std::uint32_t shard;
    const gguf::TensorInfo* info;
};

// A single-file or split.* multi-shard qwen4exp GGUF v3 model set (docs/formats.md § Sharding and discovery).
// Opens from a single-file path or any shard path of a split.* set, validates all shard headers and
// stacked expert tensors (both split gate+up and fused gate_up), indexes all tensors across shards,
// and exposes O_DIRECT shard readers.
// The Drafter layer (docs/formats.md § Portable qwen4exp GGUF): with qwen4exp.nextn_predict_layers 1, layer
// D = block_count - 1 is the Drafter's when blk.D.nextn.eh_proj.weight exists; its expert tensors are checked like
// a trunk layer's and expert_slice/expert_type accept D. layers() stays the Backbone's. Contents::drafter opens a
// file for its Drafter layer only (llama.cpp's MTP-only layout or a full GGUF): no trunk expert checks, and a file
// without a Drafter layer is a LoadError.
// Every const member may run concurrently. Move-only; a moved-from GgufSet may only be destroyed or
// assigned to. Out-of-range shard, layer, matrix, or expert indices throw std::out_of_range.
class GgufSet {
public:
    enum class Contents : std::uint8_t { full, drafter };

    // Throws LoadError (or gguf::Error) naming the file and reason.
    explicit GgufSet(const std::filesystem::path& path, Contents contents = Contents::full);
    GgufSet(GgufSet&&) noexcept;
    GgufSet& operator=(GgufSet&&) noexcept;
    GgufSet(const GgufSet&) = delete;
    GgufSet& operator=(const GgufSet&) = delete;
    ~GgufSet();

    const gguf::Reader& metadata() const;  // shard 0
    std::uint32_t shard_count() const;
    std::span<const std::filesystem::path> shard_paths() const;
    const gguf::Reader& shard_header(std::uint32_t shard) const;

    std::optional<ShardTensor> find(std::string_view name) const;
    FileRange expert_slice(int layer, Matrix matrix, int expert) const;
    gguf::Type expert_type(int layer, Matrix matrix) const;
    bool all_experts_mxfp4() const { return all_experts_mxfp4_; }
    bool is_card_file() const { return is_card_file_; }
    const CardMetadata* card_metadata() const { return card_metadata_ ? &*card_metadata_ : nullptr; }

    int layers() const { return layers_; }
    std::optional<int> drafter_layer() const { return drafter_layer_; }
    Contents contents() const { return contents_; }
    int experts() const { return experts_; }
    std::uint64_t hidden_size() const { return hidden_size_; }
    std::uint64_t intermediate_size() const { return intermediate_size_; }

    const io::DirectReader& reader(std::uint32_t shard) const;
    // reader(range.file).read_into(range.offset, range.size, buf).
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;

private:
    struct TensorLoc {
        std::uint32_t shard;
        std::size_t index;
    };
    struct ExpertTensor {
        gguf::Type type;
        std::uint32_t shard;
        std::uint64_t base_offset;  // expert 0 slice offset in `shard`
        std::uint64_t stride;       // bytes between consecutive experts (2 * slice_size for fused gate_up)
        std::uint64_t slice_size;
    };
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using TensorIndex = std::unordered_map<std::string, TensorLoc, Hash, std::equal_to<>>;

    const ExpertTensor& expert_tensor(int layer, Matrix matrix) const;
    void check_layer_experts(std::uint32_t layer, std::size_t base_idx);

    Contents contents_ = Contents::full;
    int layers_ = 0;
    std::optional<int> drafter_layer_;
    int experts_ = 0;
    std::uint64_t hidden_size_ = 0;
    std::uint64_t intermediate_size_ = 0;
    bool all_experts_mxfp4_ = false;
    bool is_card_file_ = false;
    std::optional<CardMetadata> card_metadata_;
    std::vector<std::filesystem::path> paths_;
    std::vector<gguf::Reader> headers_;
    std::vector<io::DirectReader> readers_;
    TensorIndex index_;
    std::vector<ExpertTensor> expert_tensors_;  // index 3 * layer + Matrix; the Drafter's at 3 * layers_ + Matrix
};

}  // namespace ttiom
