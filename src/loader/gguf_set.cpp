// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/gguf_set.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/loader/error.hpp"

namespace ttiom {

namespace {

constexpr std::string_view architecture = "qwen4exp";
constexpr std::array<std::string_view, 3> matrix_names{"gate", "up", "down"};  // Matrix order

std::string str(std::uint64_t value) { return std::to_string(value); }

std::string ne_string(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + str(ne[i]);
    }
    return s + "]";
}

std::uint32_t dimension(const gguf::Reader& shard0, std::string_view key) {
    const auto value = shard0.get<std::uint32_t>(key);
    if (value == 0) {
        throw LoadError(shard0.path(), std::string(key) + " is 0");
    }
    return value;
}

std::uint32_t uniform_intermediate(const gguf::Reader& shard0, std::uint32_t n_layers) {
    constexpr std::string_view key = "qwen4exp.expert_feed_forward_length";
    const auto info = shard0.value_info(key);
    if (!info) {
        // Trigger gguf::Reader's standard missing-key error.
        return shard0.get<std::uint32_t>(key);
    }
    if (!info->array) {
        return dimension(shard0, key);
    }
    const auto values = shard0.get_array<std::uint32_t>(key);
    if (values.size() < n_layers) {
        throw LoadError(
            shard0.path(),
            std::string(key) + " has " + str(values.size()) + " entries, need at least " + str(n_layers));
    }
    const std::uint32_t first = values[0];
    if (first == 0) {
        throw LoadError(shard0.path(), std::string(key) + "[0] is 0");
    }
    for (std::uint32_t i = 1; i < n_layers; ++i) {
        if (values[i] != first) {
            throw LoadError(
                shard0.path(),
                std::string(key) + " is non-uniform: entry " + str(i) + " is " + str(values[i]) + ", expected " +
                    str(first));
        }
    }
    return first;
}

std::size_t matrix_index(Matrix matrix) {
    const auto m = static_cast<std::size_t>(matrix);
    if (m >= matrix_names.size()) {
        throw std::out_of_range("GgufSet: matrix " + str(m) + " out of range");
    }
    return m;
}

bool parse_5_digits(std::string_view s, std::uint32_t& out) {
    if (s.size() != 5) {
        return false;
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && end == s.data() + s.size();
}

struct ParsedShardName {
    std::string prefix;
    std::uint32_t index;  // 0-based
    std::uint32_t count;
};

// Parses "<prefix>-<NNNNN>-of-<MMMMM>.gguf" (1-based 5-digit indices).
ParsedShardName parse_shard_filename(const std::filesystem::path& path, std::uint16_t expected_count) {
    const std::string fname = path.filename().string();
    constexpr std::string_view ext = ".gguf";
    constexpr std::string_view of_sep = "-of-";
    // Minimum suffix: "-" + 5 digits + "-of-" + 5 digits + ".gguf" = 20 chars, plus >= 1 char prefix.
    if (fname.size() <= 20 || !fname.ends_with(ext)) {
        throw LoadError(path, "multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf");
    }
    const std::string_view stem(fname.data(), fname.size() - ext.size());
    const std::size_t tail_len = 1 + 5 + of_sep.size() + 5;  // "-NNNNN-of-MMMMM"
    const std::string_view tail = stem.substr(stem.size() - tail_len);
    std::uint32_t one_based = 0;
    std::uint32_t total = 0;
    if (tail[0] != '-' || tail.substr(6, of_sep.size()) != of_sep || !parse_5_digits(tail.substr(1, 5), one_based) ||
        !parse_5_digits(tail.substr(10, 5), total)) {
        throw LoadError(path, "multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf");
    }
    if (total != expected_count) {
        throw LoadError(
            path, "filename shard count " + str(total) + " does not match split.count " + str(expected_count));
    }
    if (one_based < 1 || one_based > total) {
        throw LoadError(path, "filename shard index " + str(one_based) + " out of range 1.." + str(total));
    }
    return {std::string(stem.substr(0, stem.size() - tail_len)), one_based - 1, total};
}

}  // namespace

GgufSet::GgufSet(const std::filesystem::path& path, Contents contents) {
    gguf::Reader initial(path);
    std::uint16_t count = 1;
    if (initial.has("split.count")) {
        count = initial.get<std::uint16_t>("split.count");
    }

    if (count <= 1) {
        paths_.push_back(path);
        headers_.push_back(std::move(initial));
    } else {
        const ParsedShardName parsed = parse_shard_filename(path, count);
        const std::filesystem::path dir = path.parent_path();
        paths_.reserve(count);
        headers_.reserve(count);
        for (std::uint32_t s = 0; s < count; ++s) {
            const std::string name = std::format("{}-{:05d}-of-{:05d}.gguf", parsed.prefix, s + 1, count);
            paths_.push_back(dir / name);
        }
        for (std::uint32_t s = 0; s < count; ++s) {
            if (s == parsed.index) {
                headers_.push_back(std::move(initial));
            } else {
                headers_.emplace_back(paths_[s]);
            }
        }
    }

    const std::uint32_t n_shards = static_cast<std::uint32_t>(headers_.size());
    const gguf::Reader& shard0 = headers_[0];

    // Check 1 & 2: split.* keys and total tensor count for multi-shard sets.
    std::uint64_t total_tensors = 0;
    std::int32_t declared_total = 0;
    if (n_shards > 1) {
        declared_total = shard0.get<std::int32_t>("split.tensors.count");
    }
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const gguf::Reader& shard = headers_[s];
        if (n_shards > 1) {
            if (const auto sc = shard.get<std::uint16_t>("split.count"); sc != n_shards) {
                throw LoadError(shard.path(), "split.count is " + str(sc) + ", expected " + str(n_shards));
            }
            if (const auto no = shard.get<std::uint16_t>("split.no"); no != s) {
                throw LoadError(shard.path(), "split.no is " + str(no) + ", expected " + str(s) + " by its name");
            }
            if (const auto tc = shard.get<std::int32_t>("split.tensors.count"); tc != declared_total) {
                throw LoadError(
                    shard.path(),
                    "split.tensors.count is " + std::to_string(tc) + ", shard 0 has " + std::to_string(declared_total));
            }
        }
        // Check 4 (shards > 0): no general.architecture or qwen4exp.* keys.
        if (s > 0) {
            for (const auto& key : shard.keys()) {
                if (key == "general.architecture" || key.starts_with("qwen4exp.")) {
                    throw LoadError(shard.path(), "key " + key + " is only allowed in shard 0");
                }
            }
        }
        total_tensors += shard.tensors().size();
    }
    if (n_shards > 1 && (declared_total < 0 || total_tensors != static_cast<std::uint64_t>(declared_total))) {
        throw LoadError(
            paths_[0],
            "the shards hold " + str(total_tensors) + " tensors, split.tensors.count is " +
                std::to_string(declared_total));
    }

    // Check 4 (shard 0): general.architecture == "qwen4exp".
    if (const auto arch = shard0.get<std::string>("general.architecture"); arch != architecture) {
        throw LoadError(shard0.path(), "general.architecture is '" + arch + "', expected 'qwen4exp'");
    }

    // Check 3: global tensor index and no duplicates across shards; also detect Card Files.
    index_.reserve(total_tensors);
    is_card_file_ = shard0.has("ttiom.card.layout_version");
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const auto tensors = headers_[s].tensors();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            if (gguf::is_card_type(tensors[i].type)) {
                is_card_file_ = true;
            }
            const auto [it, inserted] = index_.emplace(tensors[i].name, TensorLoc{s, i});
            if (!inserted) {
                throw LoadError(
                    paths_[s],
                    "duplicate tensor '" + tensors[i].name + "' in shards " + str(it->second.shard) + " and " + str(s));
            }
        }
    }
    if (is_card_file_) {
        card_metadata_ = parse_card_metadata(shard0);
    }

    // Check 5: positive dimensions on shard 0; subtract optional nextn_predict_layers (the Drafter layer).
    const std::uint32_t block_count = dimension(shard0, "qwen4exp.block_count");
    const std::uint32_t nextn =
        shard0.has("qwen4exp.nextn_predict_layers") ? shard0.get<std::uint32_t>("qwen4exp.nextn_predict_layers") : 0U;
    if (nextn >= block_count) {
        throw LoadError(
            shard0.path(),
            "qwen4exp.nextn_predict_layers (" + str(nextn) + ") >= qwen4exp.block_count (" + str(block_count) + ")");
    }
    if (nextn > 1) {
        throw LoadError(
            shard0.path(), "qwen4exp.nextn_predict_layers is " + str(nextn) + ", only 1 MTP layer is supported");
    }
    const std::uint32_t n_layers = block_count - nextn;
    const std::uint32_t n_experts = dimension(shard0, "qwen4exp.expert_count");
    const std::uint64_t hidden = dimension(shard0, "qwen4exp.embedding_length");
    const std::uint64_t intermediate = uniform_intermediate(shard0, n_layers);
    contents_ = contents;
    layers_ = static_cast<int>(n_layers);
    experts_ = static_cast<int>(n_experts);
    hidden_size_ = hidden;
    intermediate_size_ = intermediate;
    if (nextn == 1 && find("blk." + str(n_layers) + ".nextn.eh_proj.weight")) {
        drafter_layer_ = static_cast<int>(n_layers);
    }

    // Check 6: per-layer stacked expert tensors (split gate+up OR fused gate_up, plus down), the Backbone's and the
    // Drafter's; the Drafter's are stored after the Backbone's.
    expert_tensors_.resize(3 * (static_cast<std::size_t>(n_layers) + 1));
    if (contents == Contents::full) {
        if (2 * std::uint64_t{n_layers} > total_tensors) {
            throw LoadError(
                shard0.path(),
                "trunk layer count is " + str(n_layers) + ", but the shards hold only " + str(total_tensors) +
                    " tensors (at least 2 expert tensors per layer)");
        }
        all_experts_mxfp4_ = true;
        for (std::uint32_t layer = 0; layer < n_layers; ++layer) {
            const std::size_t base_idx = 3 * static_cast<std::size_t>(layer);
            check_layer_experts(layer, base_idx);
            for (std::size_t m = 0; m < 3; ++m) {
                if (expert_tensors_[base_idx + m].type != gguf::Type::MXFP4) {
                    all_experts_mxfp4_ = false;
                }
            }
        }
    } else if (!drafter_layer_) {
        throw LoadError(
            shard0.path(),
            "no Drafter layer (blk." + str(n_layers) + ".nextn.eh_proj.weight with nextn_predict_layers 1)");
    }
    if (drafter_layer_) {
        check_layer_experts(n_layers, 3 * static_cast<std::size_t>(n_layers));
    }

    readers_.reserve(n_shards);
    for (const auto& p : paths_) {
        readers_.emplace_back(p);
    }
}

void GgufSet::check_layer_experts(std::uint32_t layer, std::size_t base_idx) {
    const std::uint64_t hidden = hidden_size_;
    const std::uint64_t intermediate = intermediate_size_;
    const auto n_experts = static_cast<std::uint64_t>(experts_);
    const std::string pfx = "blk." + str(layer) + ".";
    const std::string fused_name = pfx + "ffn_gate_up_exps.weight";
    const std::string gate_name = pfx + "ffn_gate_exps.weight";
    const std::string up_name = pfx + "ffn_up_exps.weight";
    const std::string down_name = pfx + "ffn_down_exps.weight";

    const auto expert_slice_bytes = [&](const gguf::TensorInfo& info,
                                        const std::string& name,
                                        std::uint64_t rows,
                                        std::uint64_t cols) -> std::uint64_t {
        if (gguf::is_card_type(info.type)) {
            if (card_metadata_) {
                if (const auto* desc = card_metadata_->find_tensor(name);
                    desc != nullptr && desc->layout == "slot_pages" && desc->bank_stride_bytes > 0) {
                    return desc->bank_stride_bytes;
                }
            }
            // Fallback for malformed/incompatible Card Files so validate_card_file() emits exit 3.
            return n_experts > 0 ? info.size / n_experts : 0;
        }
        const auto tr = gguf::traits(info.type);
        return rows * (cols / tr.block_elems * tr.block_bytes);
    };

    const auto fused = find(fused_name);
    const auto gate = find(gate_name);
    const auto up = find(up_name);
    if (fused && (gate || up)) {
        throw LoadError(
            paths_[fused->shard],
            "layer " + str(layer) + " has both fused " + fused_name + " and split gate/up expert tensors");
    }
    if (fused) {
        const gguf::TensorInfo& info = *fused->info;
        const std::vector<std::uint64_t> expected_ne{hidden, 2 * intermediate, n_experts};
        if (info.ne != expected_ne) {
            throw LoadError(
                paths_[fused->shard],
                fused_name + ": ne " + ne_string(info.ne) + ", expected " + ne_string(expected_ne));
        }
        const std::uint64_t half_bytes = expert_slice_bytes(info, fused_name, intermediate, hidden);
        expert_tensors_[base_idx + 0] = {info.type, fused->shard, info.offset, 2 * half_bytes, half_bytes};
        expert_tensors_[base_idx + 1] = {info.type, fused->shard, info.offset + half_bytes, 2 * half_bytes, half_bytes};
    } else {
        if (!gate) {
            throw LoadError(paths_[0], gate_name + " is in no shard");
        }
        if (!up) {
            throw LoadError(paths_[0], up_name + " is in no shard");
        }
        const std::vector<std::uint64_t> expected_ne{hidden, intermediate, n_experts};
        const auto check_split = [&](const ShardTensor& st, const std::string& name) -> ExpertTensor {
            const gguf::TensorInfo& info = *st.info;
            if (info.ne != expected_ne) {
                throw LoadError(
                    paths_[st.shard], name + ": ne " + ne_string(info.ne) + ", expected " + ne_string(expected_ne));
            }
            const std::uint64_t slice = expert_slice_bytes(info, name, intermediate, hidden);
            return {info.type, st.shard, info.offset, slice, slice};
        };
        expert_tensors_[base_idx + 0] = check_split(*gate, gate_name);
        expert_tensors_[base_idx + 1] = check_split(*up, up_name);
    }

    const auto down = find(down_name);
    if (!down) {
        throw LoadError(paths_[0], down_name + " is in no shard");
    }
    const gguf::TensorInfo& info = *down->info;
    const std::vector<std::uint64_t> expected_ne{intermediate, hidden, n_experts};
    if (info.ne != expected_ne) {
        throw LoadError(
            paths_[down->shard], down_name + ": ne " + ne_string(info.ne) + ", expected " + ne_string(expected_ne));
    }
    const std::uint64_t slice = expert_slice_bytes(info, down_name, hidden, intermediate);
    expert_tensors_[base_idx + 2] = {info.type, down->shard, info.offset, slice, slice};
}

GgufSet::GgufSet(GgufSet&&) noexcept = default;
GgufSet& GgufSet::operator=(GgufSet&&) noexcept = default;
GgufSet::~GgufSet() = default;

const gguf::Reader& GgufSet::metadata() const { return headers_.at(0); }

std::uint32_t GgufSet::shard_count() const { return static_cast<std::uint32_t>(headers_.size()); }

std::span<const std::filesystem::path> GgufSet::shard_paths() const { return paths_; }

const gguf::Reader& GgufSet::shard_header(std::uint32_t shard) const {
    if (shard >= headers_.size()) {
        throw std::out_of_range("GgufSet: shard index " + str(shard) + " out of range");
    }
    return headers_[shard];
}

std::optional<ShardTensor> GgufSet::find(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return std::nullopt;
    }
    return ShardTensor{it->second.shard, &headers_[it->second.shard].tensors()[it->second.index]};
}

const GgufSet::ExpertTensor& GgufSet::expert_tensor(int layer, Matrix matrix) const {
    const std::size_t m = matrix_index(matrix);
    const bool backbone = contents_ == Contents::full && layer >= 0 && layer < layers_;
    if (!backbone && layer != drafter_layer_) {
        throw std::out_of_range("GgufSet: layer " + std::to_string(layer) + " out of range");
    }
    return expert_tensors_[3 * static_cast<std::size_t>(layer) + m];
}

FileRange GgufSet::expert_slice(int layer, Matrix matrix, int expert) const {
    const ExpertTensor& t = expert_tensor(layer, matrix);
    if (expert < 0 || expert >= experts_) {
        throw std::out_of_range("GgufSet: expert " + std::to_string(expert) + " out of range");
    }
    return {t.shard, t.base_offset + static_cast<std::uint64_t>(expert) * t.stride, t.slice_size};
}

gguf::Type GgufSet::expert_type(int layer, Matrix matrix) const { return expert_tensor(layer, matrix).type; }

const io::DirectReader& GgufSet::reader(std::uint32_t shard) const {
    if (shard >= readers_.size()) {
        throw std::out_of_range("GgufSet: shard index " + str(shard) + " out of range");
    }
    return readers_[shard];
}

std::span<const std::byte> GgufSet::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return reader(range.file).read_into(range.offset, range.size, buf);
}

}  // namespace ttiom
