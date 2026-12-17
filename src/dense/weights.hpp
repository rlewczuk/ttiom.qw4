// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::dense {

namespace ds {
struct Entry;
}  // namespace ds

// Forward-declared below.
struct GgufTensorSpec;
struct GgufUploadPlan;

// Uploads a width-sharded GGUF tensor (by its internal table key) as its chunk tensors, [K, chunk_tiles·32] each,
// width-sharded over the DRAM banks with double-buffered async prep overlapped with CQ0 upload.
// Throws std::invalid_argument for any tensor not in the width-sharded table or with an invalid spec.
std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice&, const GgufSet&, std::span<const ds::Entry> table, const GgufTensorSpec&);

// "layers.L.<rest>": L and rest; nullopt for any other name.
std::optional<std::pair<int, std::string_view>> pack_layer(std::string_view name);

// One dense device tensor to be produced on the fly from a GgufSet and uploaded over CQ0.
struct GgufTensorSpec {
    std::string internal_name;  // e.g. "layers.0.linear_attn.in_proj_qkv.weight", "lm_head.weight"
    int layer = -1;             // >= 0 for per-layer tensors, -1 for top tensors
    std::uint32_t rows = 0;     // logical device rows (R for nk, K for kn)
    std::uint32_t cols = 0;     // logical device cols (C for nk, N for kn)
    ttnn::DataType dtype = ttnn::DataType::BFLOAT16;  // BFLOAT16 or FLOAT32
    // Produces TILED_NFACES pages for columns [first_col, first_col + padded_cols), zero-padding past `cols`
    // and to whole 32x32 tiles. For unchunked/unpadded tensors, first_col == 0 and padded_cols == cols.
    std::function<void(const GgufSet&, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out)>
        produce_pages;
    // Optional custom device TensorSpec builder (e.g. bank-order WIDTH_SHARDED DRAM layouts). When set,
    // dense::Weights bypasses dram_sharded_table and uploads produce_pages(set, 0, cols, buf) directly into
    // device_spec(device) in a single create_device_tensor + copy_to_device call.
    std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> device_spec;
};

// Model-specific dense upload plan emitted from a GgufSet (e.g. qwen4_gguf_plan).
struct GgufUploadPlan {
    std::vector<GgufTensorSpec> tensors;
    std::vector<std::string> top;  // internal top names has_top() requires, whole or in chunks
};

// Dense device tensors by Pack name: the tensors the rule uploads, of the chosen layers, and the top ones when asked.
// The weights of the given table are loaded DRAM-sharded (src/dense/dram_sharded.hpp), the Pack's pages in logical
// order and dtype; a padded one ([K, N] with N padded) has its padded logical shape and zero pages in the padding,
// and a chunked one is ds's chunks, top_chunks(name).
class Weights {
public:
    // On-the-fly GGUF dense weight loader: runs plan's host page producers with double-buffered async prep
    // overlapped with CQ0 upload, indexing tensors under their internal keys.
    Weights(
        ttnn::MeshDevice&,
        const GgufSet&,
        std::span<const ds::Entry> table,
        const GgufUploadPlan& plan,
        const std::optional<std::vector<int>>& layers,
        bool top);

    const ttnn::Tensor& at(int layer, std::string_view name) const;  // name without "layers.L."; std::out_of_range
    const ttnn::Tensor& top(std::string_view name) const;            // throws for a chunked name
    std::span<const ttnn::Tensor> top_chunks(std::string_view name) const;  // a chunked weight: [K, chunk] each
    std::size_t size() const { return tensors_.size() + chunks_.size(); }   // names
    bool has_layer(int layer) const;  // the Pack has tensors of the layer to upload, and every one was uploaded
    bool has_top() const;             // every one of the rule's top names was uploaded

private:
    const ttnn::Tensor& find(const std::string& name) const;
    std::map<std::string, ttnn::Tensor, std::less<>> tensors_;
    std::map<std::string, std::vector<ttnn::Tensor>, std::less<>> chunks_;
    std::map<int, std::pair<int, int>> layer_counts_;  // by layer: the Pack's uploadable tensors, those uploaded
    std::vector<std::string> top_names_;               // the rule's
};

}  // namespace ttiom::dense
