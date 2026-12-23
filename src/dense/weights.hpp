// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::dense {

namespace ds {
struct Entry;
}  // namespace ds

// Forward-declared below.
struct GgufTensorSpec;
struct GgufUploadPlan;

// One dense matrix's effective format, layout and fidelity (015-QW4-PERF/WEIGHTS/DENSE-PLAN).
enum class MatrixRole : std::uint8_t { Backbone, Drafter };
enum class LogicalFormat : std::uint8_t { Bf16, Fp32, Bfp8B, Bfp4B, Q8Code };
enum class Fidelity : std::uint8_t { HiFi4, HiFi2, LoFi };
enum class KOrder : std::uint8_t { Standard, Reordered };
enum class LayoutKind : std::uint8_t { Interleaved, WidthSharded, BankOrder, FusedGrDown };

// Explicit per-matrix override for plan fixtures and compact-format callers (015-QW4-PERF/WEIGHTS/COMPACT-DENSE).
struct MatrixOverride {
    std::optional<LogicalFormat> logical{};
    std::optional<Fidelity> fidelity{};
};

std::string_view matrix_role_name(MatrixRole);
std::string_view logical_format_name(LogicalFormat);
std::string_view storage_format_name(ttnn::DataType);
std::string_view fidelity_name(Fidelity);
std::string_view k_order_name(KOrder);
std::string_view layout_kind_name(LayoutKind);

// A matrix's device layout: tile counts, chunking, bank packing and padding. `padded_rows`/`padded_cols` are the
// logical matrix's dimensions after tile, chunk and bank padding.
struct MatrixLayout {
    LayoutKind kind = LayoutKind::Interleaved;
    KOrder k_order = KOrder::Standard;
    std::uint32_t banks = 0;
    std::uint32_t readers = 0;
    std::uint32_t chunks = 1;
    std::uint32_t chunk_tiles = 0;  // one chunk's N width in tiles (WidthSharded) or per-bank tiles (BankOrder)
    std::uint32_t k_tiles = 0;
    std::uint32_t n_tiles = 0;
    std::uint32_t nt_per_bank = 0;
    std::uint32_t padded_rows = 0;
    std::uint32_t padded_cols = 0;
};

// One GGUF source tensor contributing to a matrix (split and fused matrices may have several).
struct MatrixSource {
    gguf::Type type = gguf::Type::F32;
    std::vector<std::uint32_t> dims;
};

// What the plan resolver needs to know about one matrix, before policy.
struct MatrixRequest {
    std::string internal_name;  // full internal name, e.g. "layers.0.self_attn.q_proj.weight"
    MatrixRole role = MatrixRole::Backbone;
    std::string family;  // family token (Q1's nine, or a descriptive group)
    std::vector<MatrixSource> sources;
    std::uint32_t rows = 0;                                 // logical rows (K)
    std::uint32_t cols = 0;                                 // logical cols (N)
    ttnn::DataType stage_dtype = ttnn::DataType::BFLOAT16;  // today's storage dtype from the existing hooks
    Fidelity fidelity = Fidelity::HiFi4;                    // today's stage fidelity
    LayoutKind layout = LayoutKind::Interleaved;            // today's layout from existing fusions
    KOrder k_order = KOrder::Standard;                      // selected K order (Reordered only with BankOrder)
    bool gr_fused = false;
    bool qsa_fused = false;
    bool stream_eligible = false;  // a 2-D projection that dense_stream / dense_reordered concern
    // Q8 layout metadata (015-QW4-PERF/WEIGHTS/Q8-PAGES): a K-axis transform that splits 32-K scale groups
    // (e.g. GDN out's V-head permutation with vd % 32 != 0), or a non-BF16 lm_head shortlist dtype that takes
    // precedence over Q8, makes the matrix fall back to its legacy plan with an explicit reason.
    bool q8_scale_groups_intact = true;
    bool q8_head_shortlist = false;
    bool q8_consumer_available = true;
    bool explicit_dtype_override = false;
};

// Device layout constraints for the plan being built (defaults match ttb1's 8 DRAM banks and 11x10 grid).
struct MatrixConstraints {
    std::uint32_t dram_banks = 8;
    std::uint32_t dram_cores = 110;
    // Effective DRAM-sharded table entry: readers == 0 when the matrix is not width-sharded.
    std::uint32_t readers = 0;
    std::uint32_t chunks = 1;
    ttnn::DataType out = ttnn::DataType::FLOAT32;
    bool pads = false;
};

// The six qwen4.dense_* controls, parsed and validated (include/ttiom/dense/step.hpp's Config carries the raw keys).
struct DensePolicy {
    bool stream = false;
    bool reordered = false;
    bool auto_bfp8 = false;
    bool q8_codes = false;
    std::vector<std::string> lossy;                                // canonical family order
    std::vector<std::pair<std::string, Fidelity>> lossy_fidelity;  // canonical family order
    bool lossy_selected(std::string_view family) const;
    std::optional<Fidelity> fidelity_override(std::string_view family) const;
};

// The config-string parsers shared by engine::Config and parse_dense_policy. They validate and canonicalize the
// qwen4.dense_lossy and qwen4.dense_lossy_fidelity strings ("" stays ""): unknown, duplicate, malformed or shared
// non-hifi4 entries throw std::invalid_argument with a reason (no config key prefix).
std::string canonical_dense_lossy(std::string_view lossy);
std::string canonical_dense_lossy_fidelity(std::string_view lossy_fidelity);
// Checks that every family in `lossy_fidelity` is selected in `lossy`; throws std::invalid_argument naming the first
// out-of-subset family (no config key prefix).
void check_dense_lossy_fidelity_subset(std::string_view lossy, std::string_view lossy_fidelity);

// Parses and validates the canonical config strings. Throws std::invalid_argument with a message naming the policy
// for malformed, duplicate, unknown or out-of-subset entries, or a shared fidelity other than hifi4. When `stream` is
// false, `reordered` is ignored (`policy.reordered == false`).
DensePolicy parse_dense_policy(
    bool stream,
    bool reordered,
    bool auto_bfp8,
    bool q8_codes,
    std::string_view lossy,
    std::string_view lossy_fidelity);

// Resolved effective plan for one matrix after policy and fallback. `fallback_reason` is empty for an exact request,
// else names every requested control that had no available producer or consumer in this build.
struct MatrixPlan {
    std::string internal_name;
    MatrixRole role = MatrixRole::Backbone;
    std::string family;
    LogicalFormat logical = LogicalFormat::Bf16;
    ttnn::DataType storage = ttnn::DataType::BFLOAT16;
    Fidelity fidelity = Fidelity::HiFi4;
    MatrixLayout layout;
    std::uint32_t rows = 0;  // logical rows (K)
    std::uint32_t cols = 0;  // logical cols (N)
    std::uint64_t useful_bytes = 0;
    std::uint64_t tile_bytes = 0;
    std::uint64_t chunk_bytes = 0;
    std::uint64_t bank_bytes = 0;
    std::uint64_t padded_bytes = 0;
    std::string fallback_reason;
    bool resolved = false;
};

// Resolves a matrix's effective plan from the request, the policy and the device layout constraints. Unavailable
// requests record their reason in `fallback_reason` and keep today's plan; this build selects no new producer/consumer.
MatrixPlan resolve_matrix_plan(const MatrixRequest&, const DensePolicy&, const MatrixConstraints&);

// Host validation of a resolved plan's storage/logical format pairing, dimensions, layout invariants and byte totals.
// Throws std::invalid_argument naming the matrix.
void validate_matrix_plan(const MatrixPlan&);

// Canonical XXH3-128 digest of sorted (internal name, logical dtype, layout with K order and packing, fidelity)
// tuples; fallback reasons and pointers are excluded.
Checksum dense_plan_digest(std::span<const MatrixPlan>);

// The immutable loaded-matrix metadata carried from Recipe::load to MemoryReport and the diagnostics.
struct DensePlan {
    std::vector<MatrixPlan> matrices;  // sorted by internal_name
    std::string digest;                // dense_plan_digest(matrices).hex()
};

// Uploads a width-sharded GGUF tensor (by its internal table key) as its chunk tensors, [K, chunk_tiles·32] each,
// width-sharded over the DRAM banks with double-buffered async prep overlapped with CQ0 upload.
// Throws std::invalid_argument for any tensor not in the width-sharded table or with an invalid spec.
std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice&, const GgufSet&, std::span<const ds::Entry> table, const GgufTensorSpec&);

// "layers.L.<rest>": L and rest; nullopt for any other name.
std::optional<std::pair<int, std::string_view>> pack_layer(std::string_view name);

// One legacy page producer for [first_col, first_col + padded_cols).
using LegacyPageProducer = std::function<void(
    const GgufSet&, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out)>;
// One paired Q8 code+scale page producer for one allocation/chunk.
using Q8PageProducer = std::function<std::optional<ops::Q8CodeError>(
    const GgufSet&,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::vector<std::byte>& code,
    std::vector<std::byte>& scale)>;

// Paired Q8 code + scale page production for one matrix (015-QW4-PERF/WEIGHTS/Q8-PAGES). `produce` returns a
// Q8CodeError when a block cannot be represented exactly (the matrix falls back to the stored legacy producer);
// geometry/size mismatches throw std::invalid_argument. `code_device_spec` and `scale_device_spec` build one
// code allocation's paired code and scale device specs (a chunk for chunked BankOrder). The legacy fallback
// fields hold today's producer, device spec, dtype and resolved plan, used when `produce` rejects.
struct Q8PageSpec {
    Q8PageProducer produce;
    std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> code_device_spec;
    std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> scale_device_spec;
    ttnn::DataType fallback_dtype = ttnn::DataType::BFLOAT16;
    LegacyPageProducer fallback_produce_pages;
    std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> fallback_device_spec;
    MatrixPlan fallback_plan;
    std::string fallback_reason_prefix = "qwen4.dense_q8_codes";
};

// One dense device tensor to be produced on the fly from a GgufSet and uploaded over CQ0.
struct GgufTensorSpec {
    std::string internal_name;  // e.g. "layers.0.linear_attn.in_proj_qkv.weight", "lm_head.weight"
    int layer = -1;             // >= 0 for per-layer tensors, -1 for top tensors
    std::uint32_t rows = 0;     // logical device rows (R for nk, K for kn)
    std::uint32_t cols = 0;     // logical device cols (C for nk, N for kn)
    ttnn::DataType dtype = ttnn::DataType::BFLOAT16;  // BFLOAT16 or FLOAT32
    // Produces TILED_NFACES pages for columns [first_col, first_col + padded_cols), zero-padding past `cols`
    // and to whole 32x32 tiles. For unchunked/unpadded tensors, first_col == 0 and padded_cols == cols.
    LegacyPageProducer produce_pages;
    // Optional custom device TensorSpec builder (e.g. bank-order WIDTH_SHARDED DRAM layouts). When set,
    // dense::Weights bypasses dram_sharded_table and uploads produce_pages(set, 0, cols, buf) directly into
    // device_spec(device) in a single create_device_tensor + copy_to_device call.
    std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> device_spec;
    MatrixPlan
        plan;  // trailing so existing designated initializers keep working; resolved from plan builder or Weights
    // When set, `plan` is the resolved Q8Code plan and this spec uploads paired code/scale tensors; the legacy
    // fallback fields inside carry today's spec for representability rejection.
    std::optional<Q8PageSpec> q8;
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
    // Scale partners aligned with the code tensors of a Q8 matrix (same key/chunk layout; throw when not Q8).
    const ttnn::Tensor& scale_at(int layer, std::string_view name) const;
    const ttnn::Tensor& scale_top(std::string_view name) const;
    std::span<const ttnn::Tensor> top_scale_chunks(std::string_view name) const;
    std::size_t size() const { return tensors_.size() + chunks_.size(); }  // names
    bool has_layer(int layer) const;  // the Pack has tensors of the layer to upload, and every one was uploaded
    bool has_top() const;             // every one of the rule's top names was uploaded
    // Immutable metadata of loaded matrices by full internal name ("layers.L.name" or a top name); out_of_range when
    // not loaded. plans() is the loaded set in plan order.
    const MatrixPlan& plan(std::string_view internal_name) const;
    std::span<const MatrixPlan> plans() const { return plans_; }

private:
    const ttnn::Tensor& find(const std::string& name) const;
    const ttnn::Tensor& find_scale(const std::string& name) const;
    std::map<std::string, ttnn::Tensor, std::less<>> tensors_;
    std::map<std::string, std::vector<ttnn::Tensor>, std::less<>> chunks_;
    std::map<std::string, ttnn::Tensor, std::less<>> scales_;
    std::map<std::string, std::vector<ttnn::Tensor>, std::less<>> scale_chunks_;
    std::map<int, std::pair<int, int>> layer_counts_;  // by layer: the Pack's uploadable tensors, those uploaded
    std::vector<std::string> top_names_;               // the rule's
    std::vector<MatrixPlan> plans_;
    std::map<std::string, std::size_t, std::less<>> plan_index_;
};

}  // namespace ttiom::dense
