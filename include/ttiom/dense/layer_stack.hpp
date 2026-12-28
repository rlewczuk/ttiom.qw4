// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/device.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/dense/memory_report.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/route_topk.hpp"

namespace ttiom {
class GgufSet;
}  // namespace ttiom

namespace ttiom::models::qwen4 {
class Recipe;
}  // namespace ttiom::models::qwen4

namespace ttiom::dense {

class PointSink;

namespace ds {
struct Entry;  // src/dense/dram_sharded.hpp
}  // namespace ds

struct Context {  // given to hooks once, after the dense weights are uploaded
    ttnn::MeshDevice& device;
    int decode_rows;                                            // 32
    int chunk_tokens;                                           // Config::chunk_tokens
    std::function<ttnn::Tensor(std::string_view name)> upload;  // legacy callback (unused under GgufSet)
    std::function<std::vector<ttnn::Tensor>(std::span<const ds::Entry> table, std::string_view name)> upload_sharded;
    // The most rows of a run(): Config::sweep_tokens resolved, chunk_tokens without sweeps (docs/architecture.md
    // § 3.2 Prefill Sweep). A sweep has up to sweep_tokens / chunk_tokens chunks.
    int sweep_tokens = chunk_tokens;
    // The recipe's engram_layers() when the stack has an Engram hook, else empty: where the hook stages rows and the
    // recipe adds its Engram term.
    std::vector<int> engram_layers = {};
    // Set when opened from a portable GgufSet.
    const ttiom::GgufSet* gguf = nullptr;
};

class Hook {
public:
    virtual ~Hook() = default;
    virtual void prepare(const Context&) {}  // allocate every device buffer here
    virtual void begin(const Step&) {}       // before the embedding upload
    virtual void end(const Step&) {}         // after segment H is enqueued
};

struct MoeInput {  // host phases: one layer of one step
    const Step& step;
    int layer;                       // 0..39
    int rows;                        // valid rows
    int k;                           // experts per row, from the model (6)
    std::span<const int32_t> picks;  // rows×k expert ids, biased score descending, ties to the lower id
    std::span<const float> weights;  // rows×k gate weights (unbiased, normalized, ×1.5)
    std::function<std::span<const bfloat16>()> x_host;  // rows×5120, from the staging readback
    // The router's alternates for the skip rule's stand-ins (OFFLINE-SKIP), rows × (M − k): ranks k+1 … M in
    // biased-score order (ties to the lower id), and their unbiased scores over the picks' sum, ×1.5. Empty unless
    // Config::alternates > 0.
    std::span<const int32_t> alternates{};
    std::span<const float> alternate_weights{};
    // A Prefill Sweep's chunk (docs/architecture.md § 3.2): chunk c of `chunks`, its rows the Step's rows first_row ..
    // first_row + rows − 1. A chunk step is chunk 0 of 1. In a sweep `cold` gets the last chunk's input, and
    // `cold_sum` gets step, layer, rows, k and the chunk with empty picks, weights, x_host and alternates.
    int chunk = 0;
    int chunks = 1;
    int first_row = 0;
    // Optional device row index (0..31) for each of the `rows` entries in picks/weights (Drafter sparse rows).
    // Empty: rows 0..rows − 1.
    std::span<const std::int32_t> active_rows{};
    // Optional Direct16c L1 routed output on Backbone R == 32 when routed_writes_l1 is active (non-null only when
    // FusedGrWriteFfn reads *routed_l1, so cold() folds any transient Cold picks into it).
    ttnn::Tensor* routed_l1 = nullptr;
};

// Shared Expert inputs passed from Program::segment_b into MoeHook::hot for Layout 2b
// (ops::expert_down_with_shared / ops::bfp4_expert_down_with_shared) concurrent dispatch on Backbone R == 32.
struct ConcurrentSharedExpert {
    const ttnn::Tensor* x = nullptr;            // Direct16c L1 ffn_x_l1 or DRAM ffn_x
    const ttnn::Tensor* w_gate = nullptr;       // BankLocalNMajor WIDTH_SHARDED DRAM
    const ttnn::Tensor* w_up = nullptr;         // BankLocalNMajor WIDTH_SHARDED DRAM
    const ttnn::Tensor* w_down = nullptr;       // BankLocalNMajor WIDTH_SHARDED DRAM
    const ttnn::Tensor* shared_gate = nullptr;  // [1, 1, 32, 1] fp32 TILE
    ttnn::Tensor* out = nullptr;                // Direct16c L1 shared_y_l1 or DRAM shared_y
    std::uint32_t m_live = 1U;
    bool allow_half_live = true;
    std::optional<tt::tt_metal::MathFidelity> fidelity = std::nullopt;
    std::optional<ops::WeightFormat> weight_format = std::nullopt;
    const ttnn::Tensor* w_gate_scales = nullptr;  // UINT16 ROW_MAJOR DRAM scales (Q8Code only)
    const ttnn::Tensor* w_up_scales = nullptr;
    const ttnn::Tensor* w_down_scales = nullptr;
};

struct MoeDeviceInput {  // device phases: device tensors only
    int layer;
    // [1,1,R,dim] bf16 TILE: the MoE input as the recipe made it
    const ttnn::Tensor& x;
    int chunk = 0;  // a Prefill Sweep's chunk (MoeInput::chunk); 0 in a chunk step
    // The variant of segment B_L being run or captured (MoeHook::route's; docs/architecture.md § 6.1); 0 at the chunk
    // shape.
    int variant = 0;
    // Optional [1] UINT32 ROW_MAJOR live_rows table for fused expert ops (nullptr: all 32 rows live).
    const ttnn::Tensor* live_rows = nullptr;
    // Optional Direct16c L1 input/output tensors on Backbone R == 32 when GR-HANDOFF is enabled.
    const ttnn::Tensor* x_l1 = nullptr;
    ttnn::Tensor* out_l1 = nullptr;
    // Optional concurrent Shared Expert inputs for Layout 2b (ops::expert_down_with_shared /
    // ops::bfp4_expert_down_with_shared) on Backbone R == 32.
    const ConcurrentSharedExpert* shared_expert = nullptr;
    // True when router_proj_topk_with_gate_up already ran bfp4_expert_gate_up for this layer/variant.
    bool skip_gate_up = false;
};

// Multi-row Fast-path Layer bucket mapping (015-QW4-PERF/MOE/MULTI-ROW): 1..16 rows map to compact variants 1..5
// (G = 8, 16, 32, 64, 128; m_live_cap = 1, 2, 4, 8, 16).
inline constexpr int kMaxFastPathRows = 16;

inline constexpr int fast_path_variant(int rows) {
    if (rows <= 1) {
        return 1;
    }
    if (rows <= 2) {
        return 2;
    }
    if (rows <= 4) {
        return 3;
    }
    if (rows <= 8) {
        return 4;
    }
    return 5;
}

inline constexpr int fast_path_cap(int variant) { return 1 << (variant - 1); }

// Optional bfp4_native gate+up tensors for router_proj_topk_with_gate_up on Fast-path Layers.
struct Bfp4GateUpBindings {
    const ttnn::Tensor* w_gate = nullptr;
    const ttnn::Tensor* w_up = nullptr;
    const ttnn::Tensor* h_out = nullptr;
    float swiglu_limit = 0.0f;
};

// Device tensors and optional compact G-bucket table that route_topk writes inside A_L / AB_L for a Fast-path Layer
// (015-QW4-PERF/MOE/FAST-PATH, MULTI-ROW): owned by the hook, valid until its next call.
struct FastPathBindings {
    const ttnn::Tensor* slot_map = nullptr;       // [41, 256] UINT16 ROW_MAJOR DRAM
    const ttnn::Tensor* eligibility = nullptr;    // [41] UINT32 ROW_MAJOR DRAM
    const ttnn::Tensor* picks_out = nullptr;      // [41, m_live_cap, 16] UINT32 ROW_MAJOR DRAM
    std::optional<ops::RouteTopkBTable> b_table;  // the layer's G-bucket compact tables, when it has one
    std::optional<Bfp4GateUpBindings> bfp4_gate_up;
};

// Expert Cache capacity facts exposed after MoeHook::prepare() for DEMB's DRAM guard.
struct ExpertCacheCapacity {
    bool all_backbone_resident = false;
    std::uint64_t reserve_bytes = 0;
};

class MoeHook : public Hook {
public:
    // host: Hot/Cold split, write the Hot pick tables. Returns the variant of segment B_L the tables are for, which
    // DENSE replays (or runs) next and passes to hot: below variants(layer), 0 at the chunk shape.
    [[nodiscard]] virtual int route(const MoeInput&) = 0;
    // The 32-row shape's variants of segment B_L (docs/architecture.md § 6.1), after prepare: DENSE captures each. A
    // wrapper forwards it with route; one that does not has no capture for a variant its inner route returns, and the
    // replay throws std::out_of_range.
    virtual int variants(int /*layer*/) const { return 1; }
    // Opt-in flags for GR-HANDOFF Direct16c L1 exchange on Backbone R == 32 (queried after prepare()).
    virtual bool fused_l1_in() const { return false; }
    virtual bool fused_l1_out() const { return false; }
    // Layout 2b concurrent Shared Expert capability on Backbone R == 32 (requires MXFP4 or bfp4_native,
    // fused_experts, slots > 0, variant > 0).
    virtual bool supports_concurrent_shared(int /*layer*/, int /*variant*/) const { return false; }
    // Prefer overlapping expert_shared with route_topk (route_topk_with_shared) instead of expert_down on
    // Backbone R == 32 (bfp4_native, where down+shared suffers 80-core DRAM bank contention).
    virtual bool prefers_route_topk_shared(int /*layer*/, int /*variant*/) const { return false; }
    virtual void hot(const MoeDeviceInput&) = 0;  // device: the Hot Experts into the hook's Hot sum
    // host: the Cold Experts, write their sum; in a Prefill Sweep (chunks > 1) once per layer, after every chunk's
    // `hot`, and it writes no sum
    virtual void cold(const MoeInput&) = 0;
    // host, Prefill Sweeps only: chunk `chunk`'s rows of the layer's Cold sum into the sum `combine` adds, before that
    // chunk's segment A of the next layer (or segment H after layer 39). The default throws std::logic_error: a hook
    // that never sweeps need not override it.
    virtual void cold_sum(const MoeInput&);
    // device: out = Hot + Cold ([1,1,R,5120] fp32 TILE, DENSE's buffer); padding rows ignored
    virtual void combine(const MoeDeviceInput&, ttnn::Tensor& out) = 0;
    // device: out = Hot ([1,1,R,5120] fp32 TILE, DENSE's buffer), no Cold staging read; the fast FFN tail's combine.
    // The default is combine (a hook without a COLD-free copy still works).
    virtual void copy_hot(const MoeDeviceInput& in, ttnn::Tensor& out) { combine(in, out); }
    // host: keeps rows 0 .. rows - 1 of Session `session`'s uncommitted Verify Window (0 on discard).
    virtual void commit(int /*session*/, int /*rows*/) {}
    // Fast-path Layer (015-QW4-PERF/MOE/FAST-PATH): eligible on this step's 1-row Decode; DENSE skips host routing
    // and replays B_L variant 1 directly.
    virtual bool is_fast_path(int /*layer*/) const { return false; }
    // host: the layer is device-routed this step; invalidate host compact-table caches and clear any dirty cold
    // staging row so segment H's combine adds exact +0.0f.
    virtual void device_routed(int /*layer*/) {}
    // [41, 1, 16] UINT32 ROW_MAJOR DRAM picks records from route_topk, nullptr when absent.
    virtual const ttnn::Tensor* picks_out_tensor() const { return nullptr; }
    // Device tensors for route_topk inside Router::run at compact bucket `variant` (1..5), nullopt when host-routed.
    virtual std::optional<FastPathBindings> fast_path_bindings(int /*layer*/, int /*variant*/ = 1) const {
        return std::nullopt;
    }
    // Fast-path Layers (015-QW4-PERF/MOE/PICK-ACCOUNTING): after segment H is enqueued, the step's Backbone mask of
    // Fast-path Layers (non-zero only on a 1-row Decode with Fast-path Layers). The hook may enqueue one non-blocking
    // CQ0 picks D2H; cq0_finished() reports that CQ0's Finish has completed since, and drain_pending() consumes any
    // pending picks at a request boundary (including the Swap Tick it owes).
    virtual void enqueue_picks(std::uint64_t /*fast_layers_mask*/) {}
    virtual void cq0_finished() {}
    virtual void drain_pending() {}
    // Drafter step (015-QW4-PERF/MOE/DRAFTER-FAST): before D_A, consume the previous Drafter picks (1-step lag),
    // write eligibility[40] (dirty-checked on CQ0) and invalidate the Drafter compact table on a fast <-> host
    // switch; returns whether this Drafter step is device-routed. `want` is DENSE's gate (moe.fast_path, replay,
    // one head, no point sink).
    virtual bool drafter_step_begin(bool /*want*/) { return false; }
    // After D_H and before read_drafter_argmax: enqueue the non-blocking 64 B picks_out[40] D2H for (session, pos).
    virtual void drafter_enqueue_picks(int /*session*/, std::uint64_t /*pos*/) {}
    // Capacity facts after prepare() for DEMB's DRAM guard; nullopt on hooks without an Expert Cache.
    virtual std::optional<ExpertCacheCapacity> expert_cache_capacity() const { return std::nullopt; }
};

class EngramHook : public Hook {
public:
    virtual void upload(const Step&, int layer) = 0;  // host: wait for the layer's rows, write them
    // host: the Step's rows first_row .. first_row + rows − 1 into the staging's rows 0 .. rows − 1, a Prefill
    // Sweep's chunk (docs/architecture.md § 3.2); upload_rows. Not virtual, so a hook overriding only
    // upload(step, layer) hides no overload.
    void upload(const Step& step, int layer, int first_row, int rows) { upload_rows(step, layer, first_row, rows); }
    // Device phase, before block `layer` (one of Context::engram_layers): the layer's staging for the R-row shape,
    // the tensor upload last wrote ([1,1,R,width] bf16 ROW_MAJOR for EngramStage), which the recipe's Engram term
    // reads. The same tensor at every call for a (layer, R): traces bake its address.
    virtual const ttnn::Tensor& rows(int layer, int R) = 0;
    // host: seeds the Session's hash history at position R with its last min(2, R) tokens (e.g. at Verify commit).
    virtual void seed(int /*session*/, std::int64_t /*R*/, std::span<const std::int32_t> /*tail*/) {}

protected:
    // The default: upload(step, layer) for the whole Step, std::logic_error for any other range.
    virtual void upload_rows(const Step&, int layer, int first_row, int rows);
};

struct Sampling {  // temperature 0: greedy; top_k 0: off
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

struct TokenCount {  // a generated id and how often it was sampled, count >= 1
    int32_t id, count;
};

// Presence and frequency penalties (docs/ENGINE-JSONL.md § generate): a row has one iff presence != 0 || frequency
// != 0. Each listed id's logit is lowered by frequency · count + presence before the mask's draw.
struct Penalties {
    float presence = 0, frequency = 0;        // each in [-2, 2]
    std::span<const TokenCount> counts = {};  // ascending by id, each id once; valid during sample
};

struct RowSample {  // one row of the last step to sample
    int row;        // 0 .. rows-1 of that step; after a prefill chunk (> 32 rows) only rows-1
    Sampling sampling;
    // The Request's generated-token index of the sampled token (0 first): the draw's key with sampling.seed
    // (docs/adr/014-qw4-mtp.md decision 2), not its position.
    int64_t index;
    // Vocab bits as engine::SampleRow::allowed (id i allowed iff bit i % 64 of word i / 64), empty = unconstrained;
    // valid during sample. A masked row reads its logits back and is sampled (or argmaxed) on the host.
    std::span<const uint64_t> allowed = {};
    // A penalized row reads its logits back and is sampled on the host, greedy or not.
    Penalties penalties = {};
};

namespace detail {
struct Runtime;
struct Access;  // src/dense/testing.hpp
}  // namespace detail

class LayerStack {
public:
    // Loads the recipe (models::qwen4::open_recipe), then shapes, hooks and traces (docs/architecture.md § 4.3). Owns
    // the recipe; its traces go first at close, its recipe last.
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&,
        const ttiom::GgufSet&,
        const Config&,
        std::unique_ptr<models::qwen4::Recipe>,
        MoeHook&,
        EngramHook*);
    // The recipe of the Model that the GgufSet names.
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&, const ttiom::GgufSet&, const Config&, MoeHook&, EngramHook*);
    ~LayerStack();  // clears the device's program cache: no other LayerStack or trace may be alive on the device
    LayerStack(const LayerStack&) = delete;
    LayerStack& operator=(const LayerStack&) = delete;

    // embedding, blocks 0..39, head.
    void run(const Step&);
    // Keeps rows 0 .. rows - 1 of the Session's uncommitted Verify Window (1 <= rows <= its part's rows = Accepted
    // Length of the window that fed them, row 0 the previous sample): position(session) = first position + rows; the
    // rest of the window leaves no trace in any state. std::logic_error without an uncommitted window;
    // std::invalid_argument for session or rows.
    void commit(int session, int rows);
    // host fp32, 1 or rows × 129280, as Step::logits asked; with Logits::All and logit_rows the marked rows only, in
    // row order
    std::span<const float> logits();
    // One id per entry, in order, each as if sampled alone (docs/architecture.md § 3.4). std::logic_error before any
    // step; std::invalid_argument, before any readback, for a mask of other than ⌈vocab / 64⌉ words, a row outside
    // [0, rows), a chunk's row other than rows-1, or invalid settings or penalties (dense::check_penalties).
    std::vector<int32_t> sample(std::span<const RowSample>);
    // sample({{rows-1, s, index, allowed, penalties}})[0]; index as RowSample::index.
    int32_t sample(
        const Sampling&, int64_t index, std::span<const uint64_t> allowed = {}, const Penalties& penalties = {});
    // Session `session`'s empty sequence: its compressor state and position (its KV rows are hidden by the counts).
    // std::invalid_argument for a session outside [0, sessions).
    void reset(int session);
    void reset();                         // reset(0)
    int64_t position(int session) const;  // the Session's next start_pos; std::invalid_argument as reset
    int64_t position() const;             // position(0)

    // A Session's KV as raw host bytes in the model's KvPolicy layout, between steps,
    // through the recipe's SessionState (docs/architecture.md § 8.1.7). Each throws std::invalid_argument for a session
    // outside
    // [0, sessions), rows or R past context_length, or a buffer of another size, before any copy. The caller checks
    // reach (KvReachRule): which rows and points are exact. Rows [first, end) of the Session's KV; std::logic_error
    // while the state is stale (write_rows since the Session's last restore or reset).
    void read_rows(int session, int64_t first, int64_t end, std::span<std::byte> out);
    // Marks the Session stale (SessionState::stale): until restore or reset, a step with a row of it throws
    // std::logic_error, and so may read_rows and read_point.
    void write_rows(int session, int64_t first, int64_t end, std::span<const std::byte> in);
    // The point at R (0 <= R <= context_length), from where the KvReachRule's `source` says it is held.
    // std::logic_error while stale, as read_rows.
    void read_point(int session, int64_t R, std::span<std::byte> out, std::uint32_t source);
    // Resumes the Session at R (0 <= R < context_length): position(session) = R and no last step (sample throws until
    // a row is fed). A non-empty point (point_bytes(R)) is the Session's state at R; an empty one restores in place,
    // from where `source` says. R = 0 is reset(session).
    void restore(int session, int64_t R, std::span<const std::byte> point, std::uint32_t source = 0);
    // The Drafter (blk.40.*); std::logic_error when the recipe has no Drafter layer.
    Drafter& drafter();
    // Copy row `row` of the last step's layer-39 streams into Session `session`'s pending row; std::logic_error without
    // a Drafter or prior step, std::invalid_argument for session or row out of range.
    void keep_pending(int session, int row);
    // Attaches or clears a read-only PointSink for the next run() (nullptr restores normal traced execution).
    void set_point_sink(PointSink* sink);
    // Per-Session QSA pooled-key block stride (QsaState::S() / 4); 0 when no QSA state is loaded.
    std::uint32_t qsa_block_stride() const;
    // Reads every GDN layer's Recurrent State [32, 128, 128] and conv state [3, 8192] for `session`.
    void read_gdn_state(
        int session,
        const std::function<void(int layer, std::span<const float> recurrent, std::span<const float> conv)>& cb) const;
    const MemoryReport& memory() const;  // what open allocated; the KV per Session and in all
    ttnn::MeshDevice& device();

private:
    explicit LayerStack(std::unique_ptr<detail::Runtime>);
    friend struct detail::Access;
    std::unique_ptr<detail::Runtime> runtime_;
};

}  // namespace ttiom::dense
