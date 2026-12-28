// SPDX-License-Identifier: Apache-2.0

// Qwen's layer program: one shape's buffers, step tables and stage slots, and its segments
// (GR's spec § Recipe and program).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "model/dense/buffers.hpp"
#include "model/dense/stage.hpp"
#include "model/dense/step_tables.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::dense {
class DeviceEmbedding;
}  // namespace ttiom::dense

namespace ttiom::models::qwen4 {

class Recipe;

struct FastStepInputs {
    bool use_demb = false;
    bool use_dpos = false;
    bool seed_dpos = false;
    std::uint32_t dpos_seed = 0;
    std::span<const std::int32_t> tokens = {};
    std::uint32_t pad_token_id = 0;
};

// The program's stage slots, each filled in one line of Program's constructor.
struct Slots {
    std::unique_ptr<Stage> gdn, qsa;  // the attention of a linear_attention, a full_attention layer
    std::unique_ptr<EngramStage> engram;
    std::unique_ptr<dense::RouterStage> router;
    std::unique_ptr<Stage> ffn_combine, shared_expert;
    std::unique_ptr<Stage> gr_read_attn, gr_write_attn, gr_read_ffn, gr_write_ffn;
    std::unique_ptr<Stage> final_mix;
    std::unique_ptr<dense::HeadStage> head;
};

class Program {
public:
    // After recipe.load; shape and recipe outlive the program.
    Program(dense::ShapeEnv& shape, Recipe& recipe);
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    // GR's positions [R] (each row's absolute position, padded rows 0) and head_row [R] (0 at the chunk's last valid
    // row, ops::skip_row elsewhere), then each Stage and EngramStage slot's tables, in segment order.
    void tables(std::span<const dense::Step> chunks);
    // Binds the device-resident embedding table used by fast layer-0 prefixes (nullptr disables DEMB).
    void bind_device_embedding(const dense::DeviceEmbedding* demb) { device_embedding_ = demb; }
    // Configures token_ids, positions and dpos.counter skip/seed/dirty state after tables() and before write_tables(0)
    // on the decode shape (R == 32).
    void prepare_step_inputs(const FastStepInputs&);
    // Marks positions and dpos.counter dirty after warmup/capture so the next write cannot hit a stale host cache.
    void invalidate_dpos_tables();
    // Runs the Q4_DPOS device update (positions = dpos.counter; dpos.counter[0] += 1).
    void run_dpos();
    std::size_t write_tables(int chunk, std::uint64_t* bytes = nullptr) {
        const StepTables::WriteResult r = tables_.write(chunk);
        if (bytes != nullptr) {
            *bytes = r.bytes;
        }
        return r.writes;
    }
    int head_row() const { return head_row_; }
    void segment_a(int layer, dense::SegmentHooks&);
    // Fused fast-path capture body: the layer's prefix with the fast router, then segment B at compact `variant`
    // (1..5).
    void segment_ab(int layer, dense::SegmentHooks&, int variant = 1);
    void segment_b(int layer, dense::SegmentHooks&, bool skip_gate_up = false);
    // Split B_L for non-replayed chunk steps: shared_expert reads only ffn_x and writes shared_y, so it can enqueue
    // before host routing while moe_hot enqueues after moe.route writes the Hot pick tables.
    void segment_b_shared(int layer);
    void segment_b_hot(int layer, dense::SegmentHooks&);
    void segment_h(dense::SegmentHooks&);
    void segment_h_fast(dense::SegmentHooks&);
    // Split H for Prefill Sweeps with drafter_fill: ffn_tail_last runs per chunk (forming streams for DrafterPrefill),
    // head_only runs on the last chunk only.
    void ffn_tail_last(dense::SegmentHooks&);
    // Fast FFN tail: the ordinary tail except that the Cold combine is replaced by copy_hot (or skipped under the L1
    // handoff, which already wrote routed_l1).
    void ffn_tail_fast(int layer, dense::SegmentHooks&);
    void ffn_tail_fast_last(dense::SegmentHooks&);
    void head_only();
    dense::RouterStage& router(int /*layer*/) { return *slots_.router; }
    dense::HeadStage& head() { return *slots_.head; }
    const ttnn::Tensor& moe_x() const { return b_.ffn_x; }
    const ttnn::Tensor& live_rows() const { return tables_.tensor("live_rows"); }
    ttnn::Tensor& e0() { return b_.e0; }
    ttnn::Tensor& staging() { return b_.staging; }
    void add_chunk_sets(int extra) { b_.add_chunk_sets(extra); }
    int chunk_sets() const { return b_.chunk_sets(); }
    void bind_chunk(int c) { b_.bind_chunk(c); }

    // Tests and the stage-test driver (testing.hpp puts a stage into a slot by name).
    Slots& slots() { return slots_; }
    StageEnv& env() { return env_; }
    Buffers& buffers() { return b_; }

private:
    bool engram_layer(int layer) const;
    bool qsa_layer(int layer) const;
    void ffn_tail(int layer, dense::SegmentHooks&);  // layer's, in segment A of the next layer or H
    void ffn_tail_impl(int layer, dense::SegmentHooks&, bool fast);
    void segment_h_impl(dense::SegmentHooks&, bool fast);
    dense::RouterFastResult segment_prefix(int layer, bool fast, dense::SegmentHooks&, bool run_dpos_at_0 = true);

    dense::ShapeEnv& shape_;  // the Runtime's per-step fields; env_.shape refers to it
    Recipe& recipe_;
    int last_;                     // the last layer
    std::vector<bool> mid_in_l1_;  // per-layer: true when layer's gr_write_attn wrote residual_out to mid_l1_64c
    Buffers b_;
    StepTables tables_;
    StageEnv env_;
    Slots slots_;
    int head_row_;  // the last tables() call's last chunk's
    const dense::DeviceEmbedding* device_embedding_ = nullptr;
    std::optional<ttnn::Tensor> dpos_inc_;
};

}  // namespace ttiom::models::qwen4
