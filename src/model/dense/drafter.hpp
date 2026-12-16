// SPDX-License-Identifier: Apache-2.0

// Qwen4 MTP Drafter (blk.40.*): host validation & tail tables, plus the 32-row DrafterProgram
// (fuse, layer-40 QSA/GR/MoE, HC head, shared HeadStage) next to the 32-row Backbone Program.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "model/dense/buffers.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "model/dense/stage.hpp"
#include "model/dense/step_tables.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::models::qwen4 {

class Recipe;

// Snapshot of the last Backbone Step's geometry, used to validate Drafter::catch_up().
struct LastStepInfo {
    bool has_step = false;
    bool is_chunk = false;
    int valid_rows = 0;
    std::vector<int> row_session;
    std::vector<std::int64_t> row_pos;
};

// Per-Session Drafter state across catch_up() and draft() calls.
struct DrafterSessionState {
    bool pending_draft = false;
    int last_row = -1;
    std::int64_t last_pos = -1;
    std::int32_t draft1 = 0;
    bool tail_saved = false;
};

// Pure host validation (throws std::invalid_argument / std::logic_error before any device work).
void validate_catch_up(
    std::span<const dense::CatchUp> parts,
    const LastStepInfo& last,
    int num_sessions,
    std::span<const std::int64_t> positions = {});
void validate_draft(
    std::span<const int> sessions, int k, std::size_t out_size, std::span<const DrafterSessionState> state);

// Pure host fill plans for 32-row prompt parts (D_F) and chunk steps / Prefill Sweep chunks (DrafterPrefill).
struct DecodeFillPlan {
    bool has_prefill = false;
    std::vector<QsaRow> qsa_rows;
    // [sets] u32: pending_row[u] -> h_in_rm_[r0] for each Session u with a prefill part starting at s > 0.
    std::vector<std::uint32_t> from_session_pending;
    // [32] u32: backbone.streams[r0 + i - 1] -> h_in_rm_[r0 + i] for interior prefill rows.
    std::vector<std::uint32_t> fill_from_backbone;
    // [32] u32: backbone.streams[r_last] -> pending_row[u] for every Session u with a prefill part.
    std::vector<std::uint32_t> save_pending;
};

struct ChunkFillPlan {
    bool has_boundary = false;  // true when start_pos > 0
    int session = 0;
    int token_offset = 0;       // 0 when s > 0 (tokens[0..rows-1]), 1 when s == 0 (tokens[1..rows-1])
    int fill_rows = 0;          // rows when s > 0, max(0, rows - 1) when s == 0
    int save_pending_row = -1;  // rows - 1 (backbone.streams row saved into pending_row[session])
    std::vector<QsaRow> qsa_rows;
};

DecodeFillPlan plan_decode_fill(const dense::Step& step, int sets);
ChunkFillPlan plan_chunk_fill(int session, std::int64_t start_pos, int rows, int R);

// Fills a [tail_slots * sets] u32 row_map for ops::write_rows: maps [u*T .. u*T + T - 1] to itself
// for every session u in `sessions`, and ops::skip_row elsewhere.
void fill_drafter_tail_copy_table(
    std::span<const int> sessions, int sets, int tail_slots, std::span<std::uint32_t> out);

// Tables filled per Drafter step (all host vectors preallocated in the caller; no step-time allocation).
struct DrafterStepPlan {
    enum class Source : std::uint8_t { none, backbone, pending, streams };
    Source h_source = Source::none;
    std::span<const QsaRow> qsa_rows{};
    std::span<const int> head_rows{};     // device rows that run MoE + head + argmax
    bool save_out = false;                // true on catch_up (saves head_rows into pending_out_)
    std::span<const int> tail_restore{};  // sessions whose layer-10 tail is restored from tail_save_
    std::span<const int> tail_save{};     // sessions whose layer-10 tail is saved into tail_save_
    // Optional (session, dev_row) pairs copied from PendingRowState into h_in_rm_ (excluded from h_source).
    std::span<const std::pair<int, int>> from_session_pending{};
};

class DrafterProgram {
public:
    DrafterProgram(dense::ShapeEnv& shape, Recipe& recipe, Program& backbone, int head_slots = 32);
    DrafterProgram(const DrafterProgram&) = delete;
    DrafterProgram& operator=(const DrafterProgram&) = delete;

    int layer() const { return drafter_layer_; }
    int head_slots() const { return head_slots_; }
    void set_tables(const DrafterStepPlan& plan);
    void set_fill_tables(const DecodeFillPlan& plan, std::span<const int> tail_restore = {});
    void set_zero_tables();
    std::size_t write_tables() { return tables_.write(0); }

    void segment_a();
    void segment_b(dense::SegmentHooks&);
    void segment_h(dense::SegmentHooks&);
    void segment_fill();
    void restore_tail(std::span<const int> sessions);

    dense::RouterStage& router() { return *router_; }
    dense::HeadStage& head() { return backbone_.head(); }
    ttnn::Tensor& e0() { return b_.e0; }
    ttnn::Tensor& staging() { return b_.staging; }
    const ttnn::Tensor& moe_x() const { return b_.ffn_x; }
    Buffers& buffers() { return b_; }
    StageEnv& env() { return env_; }
    QsaState& qsa_state() { return qsa_state_; }
    PendingRowState& pending_row() { return pending_row_; }

private:
    Recipe& recipe_;
    Program& backbone_;
    int drafter_layer_;
    int head_slots_;
    QsaState& qsa_state_;
    PendingRowState& pending_row_;
    RecipeOptions options_;
    Buffers b_;
    StepTables tables_;
    StageEnv env_;
    float eps_;
    std::uint32_t hnorm_group_;

    // Drafter-owned device buffers (R = 32).
    ttnn::Tensor h_in_rm_;      // [1,1,32,8192] fp32 ROW_MAJOR
    ttnn::Tensor pending_out_;  // [1,1,32,8192] fp32 ROW_MAJOR
    ttnn::Tensor tail_save_;    // [1,1,T*N,128] fp32 ROW_MAJOR
    ttnn::Tensor e0_f32_;       // [1,1,32,2048] fp32 TILE
    ttnn::Tensor enorm_out_;    // [1,1,32,2048] hc_dt TILE
    ttnn::Tensor hnorm_out_;    // [1,1,32,8192] hc_dt TILE
    ttnn::Tensor emb_proj_;     // [1,1,32,2048] fp32 TILE
    ttnn::Tensor hid_proj_;     // [1,1,32,2048] fp32 TILE
    std::array<ttnn::Tensor, kStreams> hnorm_streams_;
    std::array<ttnn::Tensor, kStreams> in_streams_;
    WeightMatmul fc_emb_mm_;
    WeightMatmul fc_hid_mm_;

    // Layer-40 stages.
    std::unique_ptr<Stage> gr_read_attn_, qsa_, gr_write_attn_, gr_read_ffn_;
    std::unique_ptr<dense::RouterStage> router_;
    std::unique_ptr<Stage> shared_expert_, ffn_combine_, gr_write_ffn_, hc_head_;
};

}  // namespace ttiom::models::qwen4
