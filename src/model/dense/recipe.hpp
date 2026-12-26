// SPDX-License-Identifier: Apache-2.0

// Qwen's layer recipe: its hyperparameters, dense weights, precision and Session state under
// the shared LayerStack Runtime.

#pragma once

#include <memory>
#include <vector>

#include "dense/weights.hpp"
#include "model/dense/args.hpp"
#include "model/dense/gdn_fuse.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/session_state.hpp"
#include "model/dense/stage.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::models::qwen4 {

class Program;

class Recipe {
public:
    // Qwen4Args::from_gguf of a GgufSet, then check_args against model():
    // std::invalid_argument before any device work. Host only.
    Recipe(const GgufSet&, const dense::Config&, Precision, RecipeOptions = {});

    const moe::MoeShape& moe_shape() const { return moe_shape_; }
    std::vector<int> engram_layers() const { return args_.engram_layers; }
    // The dense weights (the Engram projections only for a non-empty Context::engram_layers), then the Drafter's
    // (MemoryReport::drafter_weights), into MemoryReport::weights, then the Session state's parts into
    // MemoryReport::kv.
    void load(const dense::Context&, dense::MemoryReport&);
    std::unique_ptr<Program> program(dense::ShapeEnv&);

    const Qwen4Args& args() const { return args_; }
    const Precision& precision() const { return precision_; }
    const GdnFuse& gdn_fuse() const { return gdn_fuse_; }
    bool engram_fused() const { return engram_fused_; }
    bool gr_fused() const { return gr_fused_; }
    bool gr_deferred_norm() const { return gr_deferred_norm_; }
    bool qsa_fused() const { return qsa_fused_; }
    bool qsa_score_fp32() const { return qsa_score_fp32_; }
    bool qsa_topk_desc() const { return qsa_topk_desc_; }
    bool router_fused() const { return router_fused_; }
    const std::string& shared_expert_layout() const { return shared_expert_layout_; }
    bool moe_fast_path() const { return moe_fast_path_; }
    const RecipeOptions& options() const { return options_; }
    const dense::Weights& weights() const;  // std::logic_error before load
    // The Drafter's dense weights (RecipeOptions::drafter): at(D, name) as a Backbone QSA layer's and the mtp.* tops
    // (qwen4_drafter_plan); nullptr without a Drafter or before load.
    const dense::Weights* drafter_weights() const { return drafter_weights_.get(); }
    SessionState& session_state();  // std::logic_error before load
    std::span<const std::uint16_t> host_head_bf16() const { return host_head_bf16_; }

private:
    Qwen4Args args_;
    // The Runtime's KV sets (dense::Config::sessions: the sessions plus the device Tier's): the Session state's.
    int sets_;
    int verify_rows_ = 0;
    QsaShape qsa_;  // the Config's C and kv_format, which size the QSA state (dense::Context carries neither)
    moe::MoeShape moe_shape_;
    Precision precision_;
    GdnFuse gdn_fuse_;
    bool engram_fused_ = false;
    bool gr_fused_ = false;
    bool gr_deferred_norm_ = false;
    bool qsa_fused_ = false;
    bool qsa_score_fp32_ = false;
    bool qsa_topk_desc_ = false;
    bool router_fused_ = false;
    std::string shared_expert_layout_ = "off";
    bool moe_fast_path_ = false;
    std::string head_shortlist_rescore_ = "off";
    dense::DensePolicy dense_policy_;
    RecipeOptions options_;
    std::unique_ptr<const dense::Weights> weights_;
    std::unique_ptr<const dense::Weights> drafter_weights_;
    std::vector<std::uint16_t> host_head_bf16_;
    std::unique_ptr<SessionState> state_;
};

}  // namespace ttiom::models::qwen4
