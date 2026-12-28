// SPDX-License-Identifier: Apache-2.0

// Qwen's stage interfaces and what a stage sees (docs/architecture.md § 11). A
// stage is made from StageEnv& by its owner's factory, allocates its own scratch, and fills one slot of Program
// (program.cpp's constructor). Below, the helpers the stages share.

#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/points.hpp"
#include "dense/weights.hpp"
#include "model/dense/args.hpp"
#include "model/dense/buffers.hpp"
#include "model/dense/gdn_fuse.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/session_state.hpp"
#include "model/dense/step_tables.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::dense {
class MoeHook;
}  // namespace ttiom::dense

namespace ttiom::models::qwen4 {

// The layer of the top weights' and points (final.x, logits, argmax).
inline constexpr int kTopLayer = -1;

struct StageEnv;
struct Slots;

// Which dense weights a Recipe loads (tests load fewer), plus test hooks for synthetic state/slots.
struct RecipeOptions {
    std::optional<std::vector<int>> layers{};  // only these layers' weights; default all
    bool top = true;                           // hyper_connection_mixer.* and lm_head.weight
    bool allocate_state = true;                // false: skip GDN/Engram/QSA state allocation (tests)
    std::function<void(SessionState&)> configure_state{};
    std::function<void(StageEnv&, Slots&)> make_slots{};
    // The Drafter's source set (--model's own or the --drafter file), whose drafter_layer() is the Backbone's layer
    // count; null: no Drafter. Its dense weights load after the Backbone's (Recipe::drafter_weights).
    const GgufSet* drafter = nullptr;
    int drafter_head_vocab = 0;
    // Explicit per-matrix format/fidelity override seam forwarded to Backbone and Drafter plans.
    std::function<std::optional<dense::MatrixOverride>(dense::MatrixRole, std::string_view internal_name)>
        dense_override_for{};
};

// run only enqueues (no host I/O, no allocation); tables, in the host phase, fills the stage's own step tables for
// chunk `chunk` of a step (StepTables::host), added at construction.
class Stage : public dense::Stage {
public:
    virtual void tables(const dense::Step&, int /*chunk*/, StepTables&) {}
    virtual std::optional<dense::ConcurrentSharedExpert> concurrent_shared(int /*layer*/) const { return std::nullopt; }
};

// The Engram term at an Engram layer, on the rows EngramHook::rows staged.
class EngramStage {
public:
    virtual ~EngramStage() = default;
    virtual void run(int layer, const ttnn::Tensor& rows) = 0;
    virtual void tables(const dense::Step&, int /*chunk*/, StepTables&) {}
};

// What a shape's stages see: one per shape, living as long as its program.
struct StageEnv {
    ttnn::MeshDevice& device;
    const Qwen4Args& args;
    const dense::Weights& weights;  // read through weight, top and top_chunks
    const RecipeOptions& options;
    Buffers& buffers;
    StepTables& tables;
    int R;
    const Precision& precision;
    const dense::ShapeEnv& shape;  // the Runtime's per-step fields: rows, step, points, breakdown, chunk
    SessionState& state;
    bool gr_fused = false;          // Recipe::gr_fused(): config.gr_fused && precision.hc
    bool gr_deferred_norm = false;  // Recipe::gr_deferred_norm(): config.gr_deferred_norm && gr_fused
    bool qsa_fused = false;         // Recipe::qsa_fused(): config.qsa_fused && bfp8_b KV && precision.{qsa,indexer}
    bool qsa_score_fp32 = false;    // Recipe::qsa_score_fp32(): config.qsa_score_fp32 && qsa_fused
    bool qsa_topk_desc = false;     // Recipe::qsa_topk_desc(): config.qsa_topk_desc && qsa_fused
    GdnFuse gdn_fuse{};             // Recipe::gdn_fuse(): parsed qwen4.gdn_fuse parts
    bool engram_fused = false;      // Recipe::engram_fused(): qwen4.engram_fused toggle
    // PERF § 6C host BF16 copy of lm_head.weight [vocab, hidden] when qwen4.head.shortlist_rescore != "off"; else
    // empty.
    std::span<const std::uint16_t> host_head_bf16{};
    bool moe_fast_path = false;                // Recipe::moe_fast_path(): moe.fast_path toggle
    bool router_fused = false;                 // Recipe::router_fused(): qwen4.router.fused toggle
    std::string shared_expert_layout = "off";  // Recipe::shared_expert_layout(): qwen4.shared_expert.layout toggle
    // Optional per-segment live-row override for WeightMatmul (set by Program::segment_a to 32 and
    // Program::segment_ab to 1 without mutating shape.rows seen by hooks/PointSink).
    std::optional<int> live_rows_override{};
    // The MoE hook for Fast-path Layer device routing in Router::run; set by DENSE's Runtime (null in the Drafter and
    // stage tests unless a test installs one).
    ttiom::dense::MoeHook* moe = nullptr;

    // A layer's weight by its name without "layers.L."; std::logic_error naming the layer when RecipeOptions left it
    // out, std::out_of_range when it is not in the Pack.
    const ttnn::Tensor& weight(int layer, std::string_view name) const;
    // A top weight, whole or in chunks; std::logic_error naming "top" when RecipeOptions left the top out.
    const ttnn::Tensor& top(std::string_view name) const;
    std::span<const ttnn::Tensor> top_chunks(std::string_view name) const;
    // Scale partners of Q8 matrices; std::logic_error when RecipeOptions left the layer/top out, std::out_of_range
    // when not Q8.
    const ttnn::Tensor& scale(int layer, std::string_view name) const;
    const ttnn::Tensor& scale_top(std::string_view name) const;
    std::span<const ttnn::Tensor> top_scale_chunks(std::string_view name) const;
    // `name` of the first of `layers` RecipeOptions loaded (default: every layer); null when it loaded none.
    const ttnn::Tensor* first_loaded(std::string_view name, std::span<const int> layers = {}) const;
    // The resolved plan of a loaded matrix by full internal name; std::out_of_range when not loaded.
    const dense::MatrixPlan& dense_plan(std::string_view internal_name) const { return weights.plan(internal_name); }
    std::span<const dense::MatrixPlan> dense_plans() const { return weights.plans(); }

    void point(std::string_view name, int layer, ttnn::Tensor& t, const dense::PointMap* map = nullptr) const {
        shape.point(name, layer, t, map);
    }

    // True when a PointSink that probes or overrides GR/FFN intermediate tensors is attached (EagerMode).
    bool gr_points_active() const { return shape.points != nullptr && !shape.points->preserves_fused_path(); }
};

// A dense weight matmul with fp32 accumulation at `fidelity` into a preallocated `out`-dtype output. Scans every
// loaded matrix matching `name` in `env.dense_plans()` before trace capture and binds one deduplicated dispatch
// entry per compatible effective MatrixPlan: ops::q8_code_matmul for Q8Code BankOrder, ops::dense_stream for plain
// BankOrder, ds::Linear for WidthSharded, and ttnn::matmul for Interleaved. Rejects unsupported BankOrder/Q8Code
// plans rather than passing bank-ordered bytes to ordinary matmul.
class WeightMatmul {
public:
    WeightMatmul(
        StageEnv&,
        std::string_view name,
        const ttnn::Tensor* weight,
        tt::tt_metal::MathFidelity,
        ttnn::DataType out,
        ttnn::DataType in0,
        bool qsa_unpacked = false);

    // The output's width for a weight of N columns: N, or the DRAM-sharded plan's padded N.
    std::uint32_t width(std::uint32_t n) const;
    bool is_sharded() const { return x_mc_.has_value(); }
    const tt::tt_metal::MemoryConfig& x_memory_config() const;
    dense::LayoutKind layout_for(int layer) const;
    dense::Fidelity fidelity_for(int layer) const;
    std::size_t binding_count() const { return bindings_.size(); }

    void run(const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& out) const;
    void run(int layer, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& out) const;
    // Weights of one shape, dtype and memory (x resharded once when DRAM-sharded) into outs[i].
    void run(const ttnn::Tensor& x, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const;
    void run(
        int layer, const ttnn::Tensor& x, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const;
    // Pre-sharded x entry (DRAM-sharded, BankOrder stream_x, or BankOrder L1 WIDTH_SHARDED at R == 32; converts
    // L1 -> DRAM when unsupported or Interleaved).
    void run_sharded(const ttnn::Tensor& xs, const ttnn::Tensor& w, const ttnn::Tensor& out) const;
    void run_sharded(int layer, const ttnn::Tensor& xs, const ttnn::Tensor& w, const ttnn::Tensor& out) const;
    void run_sharded(
        const ttnn::Tensor& xs, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const;

private:
    struct StreamBucket {
        ops::DenseStreamConfig config;
        bool stream_x = false;
        bool width_sharded_x = false;
        std::optional<tt::tt_metal::MemoryConfig> replicate_x_mc;
        std::uint32_t replicate_x_cores = 0;
    };
    struct BankOrderBinding {
        std::array<StreamBucket, 7> decode_buckets{};  // m_live in {1, 2, 3, 4, 8, 16, 32}
        ops::DenseStreamConfig chunk_config{};
        bool is_chunk = false;
        std::optional<tt::tt_metal::MemoryConfig> x_mc;  // L1 WIDTH_SHARDED config (stream_x or Direct16c all-gather)
    };
    struct Q8CodeBinding {
        std::array<ops::Q8CodeMatmulConfig, 7> decode_buckets{};  // m_live in {1, 2, 3, 4, 8, 16, 32}
        ops::Q8CodeMatmulConfig chunk_config{};
        bool is_chunk = false;
    };
    struct Binding {
        dense::LayoutKind kind = dense::LayoutKind::Interleaved;
        dense::Fidelity fidelity = dense::Fidelity::HiFi4;
        ttnn::ComputeKernelConfig compute{};
        std::optional<dense::ds::Linear> linear;
        std::optional<BankOrderBinding> bank_order;
        std::optional<Q8CodeBinding> q8_code;
    };

    const Binding& binding_for(int layer) const;
    const Binding& default_binding() const;
    const ttnn::Tensor* scale_for(int layer) const;
    std::size_t decode_bucket_index() const;
    const StreamBucket& decode_bucket(const BankOrderBinding& b) const;
    const ops::Q8CodeMatmulConfig& q8_decode_bucket(const Q8CodeBinding& b) const;
    void run_binding(
        const Binding& b,
        const ttnn::Tensor* scale,
        const ttnn::Tensor& x,
        std::span<const ttnn::Tensor> ws,
        std::span<const ttnn::Tensor> outs) const;
    void run_sharded_binding(
        const Binding& b,
        const ttnn::Tensor* scale,
        const ttnn::Tensor& xs,
        std::span<const ttnn::Tensor> ws,
        std::span<const ttnn::Tensor> outs) const;

    const StageEnv* env_ = nullptr;
    std::string name_;
    std::vector<Binding> bindings_;
    std::map<int, std::size_t> layer_binding_;
    std::map<int, const ttnn::Tensor*> layer_scale_;
    std::optional<std::size_t> default_binding_;
    const ttnn::Tensor* default_scale_ = nullptr;
    std::optional<tt::tt_metal::MemoryConfig> x_mc_;
    std::uint32_t sharded_width_ = 0;
    dense::Fidelity default_fidelity_ = dense::Fidelity::HiFi4;
    ttnn::ComputeKernelConfig compute_;
    ttnn::DataType out_;
};

// A stage's scratch: a zero-filled [1,1,R,width] TILE tensor of dtype on env's device (DRAM interleaved).
ttnn::Tensor scratch(StageEnv& env, int width, ttnn::DataType dtype);

// A tensor spec of shape, dtype and layout in DRAM interleaved.
tt::tt_metal::TensorSpec spec(ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout = ttnn::Layout::TILE);

// Elementwise into out. fp32 operands take binary_ng's SFPU kernels, every operand unpacked to fp32 (the FPU kernel
// reads an fp32 operand at TF32): mul passes fast_and_approximate_mode = false; add takes the SFPU for two fp32
// operands by default (and refuses the flag for an fp32 output).
void mul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out);
void add(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out);

// The values of a layer's bf16 Pack weight `name` (without "layers.L."), read to the host; std::invalid_argument
// "qwen4 <stage>: layers.L.<name> is not bf16" or "… has <k> values, not <n>". Load time only.
std::vector<bfloat16> bf16_values(
    const StageEnv& env, int layer, const std::string& name, std::size_t n, std::string_view stage);

}  // namespace ttiom::models::qwen4
