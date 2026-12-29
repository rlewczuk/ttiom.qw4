// SPDX-License-Identifier: Apache-2.0

// Chunk-shape (R > 32) KV-only Drafter prefill filler: reuses Program's free post-layer-39 buffers and shares the
// Backbone's GR read scratch (FusedChunkGrScratch when gr_fused, or GrScratch while reusing b.mid as g), owning only
// a kv_only Qsa stage and StepTables so extra chunk DRAM stays <= 64 MiB.

#pragma once

#include <cstdint>
#include <memory>

#include "model/dense/drafter.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/stage.hpp"
#include "model/dense/step_tables.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::models::qwen4 {

class Recipe;

class DrafterPrefill {
public:
    DrafterPrefill(dense::ShapeEnv& shape, Recipe& recipe, Program& backbone);
    DrafterPrefill(const DrafterPrefill&) = delete;
    DrafterPrefill& operator=(const DrafterPrefill&) = delete;

    // Compiles all chunk-fill ops on all-skip tables (writes nothing to KV or PendingRowState).
    void warm();
    // Runs KV-only Drafter prefill for one chunk (chunk step or one chunk of a Prefill Sweep).
    void run(const ChunkFillPlan& plan);

private:
    void execute(const ChunkFillPlan& plan, bool force_run);

    Program& backbone_;
    int drafter_layer_;
    int R_;
    QsaState& qsa_state_;
    PendingRowState& pending_row_;
    RecipeOptions options_;
    StepTables tables_;
    StageEnv env_;
    float eps_;
    bool hc32_;
    WeightMatmul fc_emb_mm_;
    WeightMatmul fc_hid_mm_;
    std::unique_ptr<Stage> gr_read_attn_;
    std::unique_ptr<Stage> qsa_;
};

}  // namespace ttiom::models::qwen4
