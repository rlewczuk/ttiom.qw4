// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::dense {

// The bf16 row-major embedding table [vocab, width], read into RAM once.
class EmbeddingTable {
public:
    // Loads token_embd.weight from a portable GgufSet (BF16, F32, F16, or any supported GGML quant type),
    // dequantizing losslessly to row-major bf16 (-0 canonicalized to +0; non-finite values rejected).
    // Throws std::invalid_argument on missing tensor, invalid rank/shape/type/size, or non-finite values.
    explicit EmbeddingTable(const GgufSet&);
    static EmbeddingTable load(const GgufSet& set) { return EmbeddingTable(set); }

    int vocab() const { return vocab_; }
    int width() const { return width_; }
    std::size_t row_bytes() const { return static_cast<std::size_t>(width_) * 2; }
    std::span<const std::byte> data() const { return rows_; }
    // Row i of out = the row of tokens[i]. Throws std::out_of_range for a token outside the table or an out
    // other than tokens.size() rows.
    void gather(std::span<const std::int32_t> tokens, std::span<std::byte> out) const;

private:
    io::AlignedBuffer buf_;
    std::vector<std::byte> dequant_;
    std::span<const std::byte> rows_;
    int vocab_ = 0, width_ = 0;
};

// One region write of E0: rows [first_row, first_row + rows) take the step's rows, or zeros.
struct E0Region {
    int first_row, rows;
    bool zero;
    bool operator==(const E0Region&) const = default;
};

// The writes of a step of `rows` valid rows after one of `prev_rows` on the same shape: the data rows, then
// the rows that turned into padding (docs/architecture.md § 3.5).
std::vector<E0Region> e0_regions(int prev_rows, int rows);

// The head of segment A_0: embed_rows [1,1,R,W] bf16 ROW_MAJOR, tilized, in fp32, as the 4 streams of
// streams [1,1,R,4W] fp32 TILE (model.py 1261).
void expand_embedding(const ttnn::Tensor& embed_rows, ttnn::Tensor& streams);

struct DembCapacityInput {
    bool moe_fast_path = false;
    bool layer0_fast_struct = false;
    bool capacity_known = false;
    bool all_backbone_resident = false;
    std::uint64_t free_dram_bytes = 0;
    std::uint64_t reserve_bytes = 0;
    std::uint64_t required_bytes = 0;
};

struct DembCapacityDecision {
    bool enabled = false;
    std::string reason;
};

// Bank-rounded DRAM bytes for [1, 1, vocab + 1, width] BF16 ROW_MAJOR interleaved DRAM plus any extra bytes.
std::uint64_t demb_required_bytes(
    int vocab, int width, std::uint32_t dram_banks, std::uint32_t dram_alignment, std::uint64_t extra_bytes = 0);

// Pure capacity guard for on-device embedding (DEMB): enables only when fast path + layer-0 fast capture are
// active, MoE reports full Backbone residency, and free_dram_bytes >= reserve_bytes + required_bytes.
DembCapacityDecision demb_capacity_check(const DembCapacityInput&);

// Validates that every live token is in [0, vocab); throws std::out_of_range otherwise.
void check_token_ids(std::span<const std::int32_t> tokens, int vocab);

// Device-resident [1, 1, vocab + 1, width] BF16 ROW_MAJOR embedding table with an all-zero sentinel row at `vocab`.
class DeviceEmbedding {
public:
    DeviceEmbedding(ttnn::MeshDevice&, const EmbeddingTable&);
    DeviceEmbedding(const DeviceEmbedding&) = delete;
    DeviceEmbedding& operator=(const DeviceEmbedding&) = delete;

    int vocab() const { return vocab_; }
    int width() const { return width_; }
    std::uint32_t pad_id() const { return static_cast<std::uint32_t>(vocab_); }
    const ttnn::Tensor& weight() const { return weight_; }

    // Runs stock ttnn::embedding(token_ids, weight_) into e0 ([1, 1, R, width] BF16 ROW_MAJOR) in-place.
    void lookup(const ttnn::Tensor& token_ids, ttnn::Tensor& e0) const;

private:
    int vocab_ = 0;
    int width_ = 0;
    ttnn::Tensor weight_;
};

}  // namespace ttiom::dense
