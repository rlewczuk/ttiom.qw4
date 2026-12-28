// SPDX-License-Identifier: Apache-2.0

// The layer recipe (docs/architecture.md § 11): what the model gives the shared LayerStack Runtime. The Runtime keeps
// run and sweep loops, the traces, the readbacks and the hook phases; a Model's recipe and its per-shape program
// say what each segment enqueues.

#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::models::qwen4 {
class Program;
}  // namespace ttiom::models::qwen4

namespace ttiom::dense {

class PointSink;
struct PointMap;
struct SampleReads;

// Device work on CQ0 only: no host read or write and no allocation. At R = 32, the same ops on the same buffers
// at every call. Each factory allocates the stage's own scratch.
class Stage {
public:
    virtual ~Stage() = default;
    virtual void run(int layer) = 0;
};

struct RouterFastResult {
    bool shared_done = false;
    bool gate_up_done = false;
};

class RouterStage : public Stage {
public:
    // Capture-time fast router: projection, Shared Expert gate, FP32 softmax and route_topk (optionally overlapped
    // with expert_shared and/or bfp4_expert_gate_up on disjoint cores), without the staging untilizes and slice writes.
    virtual RouterFastResult run_fast(int layer, const ConcurrentSharedExpert* /*shared*/ = nullptr) {
        run(layer);
        return {};
    }
    // Host: from staging_rows (the readback: rows of fp32 whose last `experts` columns are the scores, the whole
    // staging rows or, at the chunk shape, the scores alone), picks and weights, rows × k each, and rows × A
    // alternates with their weights (route_rows; empty spans: none).
    virtual void pick(
        int layer,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) = 0;
};

class HeadStage : public Stage {
public:
    // Host, after segment H finished: rows × vocab for Logits::All, vocab for Last, none for None.
    virtual std::span<const float> logits(const Step&) = 0;
    // Host, after segment H finished: out[i] for entries[i] by `reads` (plan_sample_reads of the same entries), with
    // the rows argmax enqueued eagerly first when reads asks for it.
    virtual void sample(std::span<const RowSample> entries, const SampleReads& reads, std::span<std::int32_t> out) = 0;
    // Once at open, after the captures: compiles the eager ops sample may enqueue, so no step compiles one.
    virtual void warm() {}
    // Head-owned input tensor [1,1,32,hidden] bf16 TILE at R == 32 (so final_mix writes into it and it survives D_F);
    // nullptr when chunked or NoTopHead.
    virtual ttnn::Tensor* input() { return nullptr; }
    // Traced Drafter head: lm_head on x ([1,1,32,hidden] bf16 TILE), read_tile_rows selected by `rows` ([32] u32,
    // skip_row for inactive rows) into logits_rm, and per-row argmax into argmax_rows.
    virtual void run_drafter(int /*layer*/, const ttnn::Tensor& /*x*/, const ttnn::Tensor& /*rows*/, int /*slots*/) {
        throw std::logic_error("HeadStage::run_drafter: not supported");
    }
    // Host, after run_drafter: read back the `slots` argmax entries written by the last run_drafter into out
    // (size >= slots).
    virtual void read_drafter_argmax(std::span<std::uint32_t> /*out*/) {
        throw std::logic_error("HeadStage::read_drafter_argmax: not supported");
    }
    // Host, after run_drafter: read back one row (0..31) of logits_rm into out (size >= drafter_vocab()).
    virtual void read_drafter_logits(int /*row*/, std::span<float> /*out*/) {
        throw std::logic_error("HeadStage::read_drafter_logits: not supported");
    }
    // Vocabulary width scored by run_drafter (full vocab when prefix is off, else prefix chunks' width).
    virtual std::size_t drafter_vocab() const { throw std::logic_error("HeadStage::drafter_vocab: not supported"); }
};

// One per shape, the Runtime's; the program's stages read the per-step fields.
struct ShapeEnv {
    ttnn::MeshDevice& device;
    int R;
    const Config& config;
    int rows = 0;                          // the current step's (or sweep chunk's) valid rows
    std::uint64_t step = 0;                // the Runtime's count of this shape's steps; traced replays skip Stage::run
    PointSink* points = nullptr;           // null in normal runs
    perf::Breakdown* breakdown = nullptr;  // Config::breakdown
    int chunk = 0, chunks = 1;             // a Prefill Sweep's bound chunk of `chunks` (1 outside a sweep)
    int variant = 0;                       // the variant of the segment B_L or H being run or captured (SegmentId's)
    bool h_logits = false;                 // true when the current step's H segment wrote logits (Hv1)

    void point(std::string_view name, int layer, ttnn::Tensor& t, const PointMap* map = nullptr) const;
};

// The device phases a program calls inside its segments; the Runtime's, one per shape.
class SegmentHooks {
public:
    // engram_layers: the recipe's engram_layers(), outliving the hooks.
    SegmentHooks(
        MoeHook& moe,
        EngramHook* engram,
        const ShapeEnv& env,
        models::qwen4::Program& program,
        const std::vector<int>& engram_layers) :
        moe_(moe), engram_(engram), env_(env), program_(program), engram_layers_(engram_layers) {}

    void moe_combine(int layer, ttnn::Tensor& out);  // MoeHook::combine of `layer` into out ([R, dim] fp32)
    // MoeHook::copy_hot of `layer` into out ([R, dim] fp32): the Hot sum without the Cold add.
    void moe_copy_hot(int layer, ttnn::Tensor& out);
    // MoeHook::hot of `layer` on the program's moe_x() (or Direct16c L1 when allow_l1 && GR-HANDOFF active).
    void moe_hot(
        int layer,
        const ttnn::Tensor* live_rows = nullptr,
        bool allow_l1 = true,
        const ConcurrentSharedExpert* shared_expert = nullptr,
        bool skip_gate_up = false);
    bool moe_supports_concurrent_shared(int layer) const;
    bool moe_prefers_route_topk_shared(int layer) const;
    // EngramHook::rows(layer, R) of the segment's shape; nullptr when the stack has no Engram hook (tests open
    // stacks without one). std::logic_error for a layer outside the recipe's engram_layers(), hook or not.
    const ttnn::Tensor* engram_rows(int layer);

private:
    MoeHook& moe_;
    EngramHook* engram_;
    const ShapeEnv& env_;
    models::qwen4::Program& program_;
    const std::vector<int>& engram_layers_;
};

}  // namespace ttiom::dense
