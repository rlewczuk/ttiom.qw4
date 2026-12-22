// SPDX-License-Identifier: Apache-2.0

#include "dense/embedding.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "ttiom/loader/gguf_dequant.hpp"

namespace ttiom::dense {

namespace {

std::uint16_t float_to_bf16_finite(float v) {
    if (!std::isfinite(v)) {
        throw std::invalid_argument("embedding: token_embd.weight contains non-finite value");
    }
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t h = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
    if ((h & 0x7F80U) == 0x7F80U) {
        throw std::invalid_argument("embedding: token_embd.weight overflows bf16");
    }
    return h == 0x8000U ? std::uint16_t{0} : h;
}

}  // namespace

EmbeddingTable::EmbeddingTable(const GgufSet& set) {
    const auto found = set.find("token_embd.weight");
    if (!found) {
        throw std::invalid_argument("embedding: missing token_embd.weight");
    }
    const gguf::TensorInfo& t = *found->info;
    if (t.ne.size() != 2 || t.ne[0] == 0 || t.ne[1] == 0 ||
        t.ne[0] > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        t.ne[1] > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("embedding: token_embd.weight must be a non-empty rank-2 [width, vocab] tensor");
    }
    const gguf::TypeTraits tr = gguf::traits(t.type);
    if (t.type == gguf::Type::I8 || t.type == gguf::Type::I32 || t.type == gguf::Type::I64) {
        throw std::invalid_argument("embedding: unsupported token_embd.weight type");
    }
    if (t.ne[0] % tr.block_elems != 0) {
        throw std::invalid_argument("embedding: token_embd.weight width is not a multiple of quant block size");
    }
    width_ = static_cast<int>(t.ne[0]);
    vocab_ = static_cast<int>(t.ne[1]);
    const std::uint64_t src_row_bytes = (t.ne[0] / tr.block_elems) * tr.block_bytes;
    const std::uint64_t expected_size = t.ne[1] * src_row_bytes;
    if (t.size != expected_size) {
        throw std::invalid_argument("embedding: token_embd.weight byte size does not match its shape and type");
    }

    if (t.type == gguf::Type::BF16) {
        const std::span<const std::byte> raw =
            set.read(FileRange{.file = found->shard, .offset = t.offset, .size = t.size}, buf_);
        const auto off = static_cast<std::size_t>(raw.data() - buf_.data());
        std::byte* dst = buf_.data() + off;
        const std::size_t elems = static_cast<std::size_t>(vocab_) * static_cast<std::size_t>(width_);
        for (std::size_t i = 0; i < elems; ++i) {
            std::uint16_t h = 0;
            std::memcpy(&h, dst + (i * sizeof(std::uint16_t)), sizeof(h));
            if ((h & 0x7F80U) == 0x7F80U) {
                throw std::invalid_argument("embedding: token_embd.weight contains non-finite bf16 value");
            }
            if (h == 0x8000U) {
                h = 0U;
                std::memcpy(dst + (i * sizeof(std::uint16_t)), &h, sizeof(h));
            }
        }
        rows_ = raw;
        return;
    }

    const std::size_t dst_row_bytes = row_bytes();
    dequant_.resize(static_cast<std::size_t>(vocab_) * dst_row_bytes);
    constexpr std::uint64_t kChunkBytes = std::uint64_t{16} << 20;
    const std::uint64_t chunk_rows = std::max<std::uint64_t>(1, kChunkBytes / src_row_bytes);
    io::AlignedBuffer io_buf;
    std::vector<float> tmp(static_cast<std::size_t>(width_));
    for (std::uint64_t r0 = 0; r0 < t.ne[1]; r0 += chunk_rows) {
        const std::uint64_t count = std::min(chunk_rows, t.ne[1] - r0);
        const std::span<const std::byte> chunk = set.read(
            FileRange{.file = found->shard, .offset = t.offset + (r0 * src_row_bytes), .size = count * src_row_bytes},
            io_buf);
        for (std::uint64_t i = 0; i < count; ++i) {
            const std::span<const std::byte> row_src = chunk.subspan(i * src_row_bytes, src_row_bytes);
            gguf::dequantize_row(t.type, row_src, tmp, static_cast<std::size_t>(width_));
            std::byte* row_dst = dequant_.data() + ((r0 + i) * dst_row_bytes);
            for (int c = 0; c < width_; ++c) {
                const std::uint16_t h = float_to_bf16_finite(tmp[static_cast<std::size_t>(c)]);
                std::memcpy(row_dst + (static_cast<std::size_t>(c) * sizeof(h)), &h, sizeof(h));
            }
        }
    }
    rows_ = dequant_;
}

void EmbeddingTable::gather(std::span<const std::int32_t> tokens, std::span<std::byte> out) const {
    const std::size_t row = row_bytes();
    if (out.size() != tokens.size() * row) {
        throw std::out_of_range("embedding: the output holds another number of rows than the tokens");
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t token = tokens[i];
        if (token < 0 || token >= vocab_) {
            throw std::out_of_range("embedding: token " + std::to_string(token) + " outside the table");
        }
        std::memcpy(out.data() + i * row, rows_.data() + static_cast<std::size_t>(token) * row, row);
    }
}

std::vector<E0Region> e0_regions(int prev_rows, int rows) {
    std::vector<E0Region> regions{{.first_row = 0, .rows = rows, .zero = false}};
    if (prev_rows > rows) {
        regions.push_back({.first_row = rows, .rows = prev_rows - rows, .zero = true});
    }
    return regions;
}

void expand_embedding(const ttnn::Tensor& embed_rows, ttnn::Tensor& streams) {
    const ttnn::Tensor x = ttnn::typecast(ttnn::tilize_with_zero_padding(embed_rows), ttnn::DataType::FLOAT32);
    ttnn::copy(ttnn::concat({x, x, x, x}, -1), streams);  // concat takes no output tensor
}

std::uint64_t demb_required_bytes(
    int vocab, int width, std::uint32_t dram_banks, std::uint32_t dram_alignment, std::uint64_t extra_bytes) {
    if (vocab <= 0 || width <= 0 || dram_banks == 0 || dram_alignment == 0) {
        throw std::invalid_argument("demb: vocab, width, dram_banks and dram_alignment must be positive");
    }
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(width) * 2U;
    const std::uint64_t align = dram_alignment;
    if (row_bytes > std::numeric_limits<std::uint64_t>::max() - (align - 1U)) {
        throw std::overflow_error("demb: row alignment overflow");
    }
    const std::uint64_t aligned_row = ((row_bytes + align - 1U) / align) * align;
    const std::uint64_t num_rows = static_cast<std::uint64_t>(vocab) + 1U;
    const std::uint64_t banks = dram_banks;
    if (num_rows > std::numeric_limits<std::uint64_t>::max() - (banks - 1U)) {
        throw std::overflow_error("demb: bank rounding overflow");
    }
    const std::uint64_t rows_per_bank = (num_rows + banks - 1U) / banks;
    if (rows_per_bank > std::numeric_limits<std::uint64_t>::max() / aligned_row) {
        throw std::overflow_error("demb: per-bank byte count overflow");
    }
    const std::uint64_t per_bank_bytes = rows_per_bank * aligned_row;
    if (per_bank_bytes > std::numeric_limits<std::uint64_t>::max() / banks) {
        throw std::overflow_error("demb: total DRAM byte count overflow");
    }
    const std::uint64_t weight_bytes = per_bank_bytes * banks;
    if (extra_bytes > std::numeric_limits<std::uint64_t>::max() - weight_bytes) {
        throw std::overflow_error("demb: total required bytes overflow");
    }
    return weight_bytes + extra_bytes;
}

DembCapacityDecision demb_capacity_check(const DembCapacityInput& in) {
    if (!in.moe_fast_path) {
        return {.enabled = false, .reason = "moe.fast_path disabled"};
    }
    if (!in.layer0_fast_struct) {
        return {.enabled = false, .reason = "layer 0 fast-path capture unavailable"};
    }
    if (!in.capacity_known) {
        return {.enabled = false, .reason = "MoE Expert Cache capacity unknown"};
    }
    if (!in.all_backbone_resident) {
        return {.enabled = false, .reason = "not all Backbone experts are device-resident"};
    }
    if (in.required_bytes == 0) {
        return {.enabled = false, .reason = "invalid required DRAM size"};
    }
    if (in.free_dram_bytes < in.reserve_bytes || (in.free_dram_bytes - in.reserve_bytes) < in.required_bytes) {
        const double free_mib = static_cast<double>(in.free_dram_bytes) / 1048576.0;
        const double reserve_mib = static_cast<double>(in.reserve_bytes) / 1048576.0;
        const double req_mib = static_cast<double>(in.required_bytes) / 1048576.0;
        return {
            .enabled = false,
            .reason = std::format(
                "insufficient free DRAM headroom (free {:.1f} MiB < reserve {:.1f} MiB + required {:.1f} MiB)",
                free_mib,
                reserve_mib,
                req_mib)};
    }
    return {.enabled = true, .reason = {}};
}

void check_token_ids(std::span<const std::int32_t> tokens, int vocab) {
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= vocab) {
            throw std::out_of_range(
                "embedding: token " + std::to_string(token) + " outside [0, " + std::to_string(vocab) + ")");
        }
    }
}

DeviceEmbedding::DeviceEmbedding(ttnn::MeshDevice& device, const EmbeddingTable& table) :
    vocab_(table.vocab()), width_(table.width()) {
    if (vocab_ <= 0 || width_ <= 0) {
        throw std::invalid_argument("demb: embedding table must be non-empty");
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(vocab_ + 1), static_cast<std::uint32_t>(width_)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM}));
    weight_ = ttnn::create_device_tensor(spec, &device);
    auto& queue = device.mesh_command_queue(0);
    const std::span<const std::byte> rows = table.data();
    const std::size_t row_bytes = table.row_bytes();
    ttnn::copy_to_device(queue, rows.data(), weight_, tt::tt_metal::BufferRegion(0, rows.size()));
    const std::vector<std::byte> zero_row(row_bytes, std::byte{0});
    ttnn::copy_to_device(queue, zero_row.data(), weight_, tt::tt_metal::BufferRegion(rows.size(), row_bytes));
    tt::tt_metal::distributed::Finish(queue);
}

void DeviceEmbedding::lookup(const ttnn::Tensor& token_ids, ttnn::Tensor& e0) const {
    (void)ttnn::embedding(
        token_ids,
        weight_,
        /*pad_token=*/std::nullopt,
        ttnn::Layout::ROW_MAJOR,
        ttnn::prim::EmbeddingsType::GENERIC,
        /*dtype=*/std::nullopt,
        /*memory_config=*/std::nullopt,
        e0);
}

}  // namespace ttiom::dense
