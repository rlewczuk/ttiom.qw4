// SPDX-License-Identifier: Apache-2.0

#include "dense/weights.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"

namespace ttiom::dense {

namespace {

tt::tt_metal::TensorSpec tile_spec(
    const ttnn::Shape& shape, ttnn::DataType dtype, const tt::tt_metal::MemoryConfig& memory = {}) {
    return tt::tt_metal::TensorSpec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), memory));
}

}  // namespace

std::optional<std::pair<int, std::string_view>> pack_layer(std::string_view name) {
    constexpr std::string_view prefix = "layers.";
    if (!name.starts_with(prefix)) {
        return std::nullopt;
    }
    int layer = -1;
    const char* first = name.data() + prefix.size();
    const auto [end, ec] = std::from_chars(first, name.data() + name.size(), layer);
    if (ec != std::errc{} || end == first || end == name.data() + name.size() || *end != '.') {
        return std::nullopt;
    }
    return std::pair{layer, std::string_view(end + 1, name.data() + name.size() - (end + 1))};
}

namespace {

// The internal name's table key: without "layers.L.".
std::string_view table_name(std::string_view name) {
    const auto layer = pack_layer(name);
    return layer ? layer->second : name;
}

struct GgufJob {
    const GgufTensorSpec* spec;
    std::uint32_t first_col;
    std::uint32_t padded_cols;
    tt::tt_metal::TensorSpec device_spec;
};

void validate_gguf_spec(const GgufTensorSpec& s) {
    if (s.rows == 0U || s.cols == 0U) {
        throw std::invalid_argument("upload_gguf: " + s.internal_name + " has zero dimension");
    }
    if (s.dtype != ttnn::DataType::BFLOAT16 && s.dtype != ttnn::DataType::FLOAT32 &&
        s.dtype != ttnn::DataType::BFLOAT8_B && s.dtype != ttnn::DataType::BFLOAT4_B) {
        throw std::invalid_argument(
            "upload_gguf: " + s.internal_name + " must be BFLOAT16, FLOAT32, BFLOAT8_B, or BFLOAT4_B");
    }
    if (!s.produce_pages) {
        throw std::invalid_argument("upload_gguf: " + s.internal_name + " has no page producer");
    }
}

std::vector<ttnn::Tensor> upload_gguf_jobs(
    ttnn::MeshDevice& device, const GgufSet& set, std::span<const GgufJob> jobs) {
    std::vector<ttnn::Tensor> out;
    out.reserve(jobs.size());
    if (jobs.empty()) {
        return out;
    }
    // Double-buffered host prep (SSD read + dequant + transform + tilize) overlapped with CQ0 upload.
    // `bufs` is declared before `next` so `next`'s destructor always joins any in-flight prep before `bufs` goes.
    std::array<std::vector<std::byte>, 2> bufs;
    const auto prepare = [&](std::size_t k) {
        return std::async(std::launch::async, [&set, job = jobs[k], &buf = bufs[k % 2]] {
            job.spec->produce_pages(set, job.first_col, job.padded_cols, buf);
        });
    };
    auto& queue = device.mesh_command_queue(0);
    std::future<void> next = prepare(0);
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        next.get();
        const std::vector<std::byte>& pages = bufs[k % 2];
        const std::uint64_t expected = jobs[k].device_spec.compute_packed_buffer_size_bytes();
        if (pages.size() != expected) {
            throw std::invalid_argument(
                "upload_gguf: " + jobs[k].spec->internal_name + ": produced " + std::to_string(pages.size()) +
                " B, expected " + std::to_string(expected) + " B");
        }
        if (k + 1 < jobs.size()) {
            next = prepare(k + 1);
        }
        out.push_back(ttnn::create_device_tensor(jobs[k].device_spec, &device));
        ttnn::copy_to_device(queue, pages.data(), out.back(), std::nullopt);
        tt::tt_metal::distributed::Finish(queue);  // keep pages alive until DMA completes
    }
    return out;
}

}  // namespace

std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice& device, const GgufSet& set, std::span<const ds::Entry> table, const GgufTensorSpec& spec) {
    validate_gguf_spec(spec);
    const ds::Entry* e = ds::entry(table, table_name(spec.internal_name));
    if (e == nullptr || e->readers == 0U) {
        throw std::invalid_argument(
            "upload_sharded: " + spec.internal_name + " is not a width-sharded weight of the table");
    }
    const ds::Plan p = ds::plan(*e, spec.rows, spec.cols, ds::device_facts(device), spec.dtype);
    const tt::tt_metal::MemoryConfig mc = ds::weight_memory_config(p, device);
    const std::uint32_t chunk_cols = p.chunk_tiles * 32U;
    const tt::tt_metal::TensorSpec dev_spec = tile_spec(ttnn::Shape({spec.rows, chunk_cols}), spec.dtype, mc);
    std::vector<GgufJob> jobs;
    jobs.reserve(p.chunks);
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        jobs.push_back(
            GgufJob{.spec = &spec, .first_col = c * chunk_cols, .padded_cols = chunk_cols, .device_spec = dev_spec});
    }
    return upload_gguf_jobs(device, set, jobs);
}

Weights::Weights(
    ttnn::MeshDevice& device,
    const GgufSet& set,
    std::span<const ds::Entry> table,
    const GgufUploadPlan& plan,
    const std::optional<std::vector<int>>& layers,
    bool top) :
    top_names_(plan.top) {
    const ds::Device facts = ds::device_facts(device);
    struct Target {
        std::string name;
        std::size_t job_begin;
        std::uint32_t chunks;
    };
    std::vector<GgufJob> jobs;
    std::vector<Target> targets;
    for (const GgufTensorSpec& spec : plan.tensors) {
        if (spec.layer >= 0) {
            ++layer_counts_[spec.layer].first;
        }
        if ((spec.layer < 0 && !top) ||
            (spec.layer >= 0 && layers && std::find(layers->begin(), layers->end(), spec.layer) == layers->end())) {
            continue;
        }
        if (spec.layer >= 0) {
            ++layer_counts_[spec.layer].second;
        }
        validate_gguf_spec(spec);
        const std::size_t job_begin = jobs.size();
        if (spec.device_spec) {
            const tt::tt_metal::TensorSpec dev_spec = spec.device_spec(device);
            jobs.push_back(GgufJob{.spec = &spec, .first_col = 0U, .padded_cols = spec.cols, .device_spec = dev_spec});
            targets.push_back(Target{.name = spec.internal_name, .job_begin = job_begin, .chunks = 1U});
        } else if (const ds::Entry* e = ds::entry(table, table_name(spec.internal_name));
                   e != nullptr && e->readers > 0U) {
            const ds::Plan p = ds::plan(*e, spec.rows, spec.cols, facts, spec.dtype);
            const tt::tt_metal::MemoryConfig mc = ds::weight_memory_config(p, device);
            const std::uint32_t chunk_cols = p.chunk_tiles * 32U;
            const tt::tt_metal::TensorSpec dev_spec = tile_spec(ttnn::Shape({spec.rows, chunk_cols}), spec.dtype, mc);
            for (std::uint32_t c = 0; c < p.chunks; ++c) {
                jobs.push_back(GgufJob{
                    .spec = &spec, .first_col = c * chunk_cols, .padded_cols = chunk_cols, .device_spec = dev_spec});
            }
            targets.push_back(Target{.name = spec.internal_name, .job_begin = job_begin, .chunks = p.chunks});
        } else {
            const tt::tt_metal::TensorSpec dev_spec = tile_spec(ttnn::Shape({spec.rows, spec.cols}), spec.dtype);
            jobs.push_back(GgufJob{.spec = &spec, .first_col = 0U, .padded_cols = spec.cols, .device_spec = dev_spec});
            targets.push_back(Target{.name = spec.internal_name, .job_begin = job_begin, .chunks = 1U});
        }
    }
    std::vector<ttnn::Tensor> uploaded = upload_gguf_jobs(device, set, jobs);
    for (const Target& t : targets) {
        if (t.chunks > 1U) {
            std::vector<ttnn::Tensor> parts;
            parts.reserve(t.chunks);
            for (std::uint32_t c = 0; c < t.chunks; ++c) {
                parts.push_back(std::move(uploaded[t.job_begin + c]));
            }
            chunks_.emplace(t.name, std::move(parts));
        } else {
            tensors_.emplace(t.name, std::move(uploaded[t.job_begin]));
        }
    }
}

bool Weights::has_layer(int layer) const {
    const auto it = layer_counts_.find(layer);
    return it != layer_counts_.end() && it->second.first > 0 && it->second.second == it->second.first;
}

bool Weights::has_top() const {
    return std::all_of(top_names_.begin(), top_names_.end(), [&](const std::string& name) {
        return tensors_.contains(name) || chunks_.contains(name);
    });
}

const ttnn::Tensor& Weights::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::out_of_range(
            "weights: no tensor " + name + (chunks_.contains(name) ? " (uploaded in chunks: top_chunks)" : ""));
    }
    return it->second;
}

const ttnn::Tensor& Weights::at(int layer, std::string_view name) const {
    return find("layers." + std::to_string(layer) + "." + std::string(name));
}

const ttnn::Tensor& Weights::top(std::string_view name) const { return find(std::string(name)); }

std::span<const ttnn::Tensor> Weights::top_chunks(std::string_view name) const {
    const auto it = chunks_.find(name);
    if (it == chunks_.end()) {
        throw std::out_of_range("weights: no chunked tensor " + std::string(name));
    }
    return it->second;
}

}  // namespace ttiom::dense
