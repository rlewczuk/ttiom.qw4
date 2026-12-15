// SPDX-License-Identifier: Apache-2.0

// Qwen's layer recipe: its hyperparameters, dense weights, precision and Session state under
// the shared LayerStack Runtime.

#pragma once

#include <memory>
#include <vector>

#include "dense/weights.hpp"
#include "model/dense/args.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/session_state.hpp"
#include "model/dense/stage.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::models::qwen4 {

class Program;

class Recipe {
public:
    // Qwen4Args::read of the Device Pack (or from_gguf of a GgufSet), then check_args against model():
    // std::invalid_argument before any device work. Host only.
    Recipe(const ModelDir&, const dense::Config&, Precision, RecipeOptions = {});
    Recipe(const GgufSet&, const dense::Config&, Precision, RecipeOptions = {});

    const moe::MoeShape& moe_shape() const { return moe_shape_; }
    std::vector<int> engram_layers() const { return args_.engram_layers; }
    // The dense weights (upload_rule: the Engram projections only for a non-empty Context::engram_layers) into
    // MemoryReport::weights, then the Session state's parts into MemoryReport::kv.
    void load(const dense::Context&, dense::MemoryReport&);
    std::unique_ptr<Program> program(dense::ShapeEnv&);

    const Qwen4Args& args() const { return args_; }
    const Precision& precision() const { return precision_; }
    const RecipeOptions& options() const { return options_; }
    const dense::Weights& weights() const;  // std::logic_error before load
    SessionState& session_state();          // std::logic_error before load

private:
    Qwen4Args args_;
    // The Runtime's KV sets (dense::Config::sessions: the sessions plus the device Tier's): the Session state's.
    int sets_;
    QsaShape qsa_;  // the Config's C and kv_format, which size the QSA state (dense::Context carries neither)
    moe::MoeShape moe_shape_;
    Precision precision_;
    RecipeOptions options_;
    std::unique_ptr<const dense::Weights> weights_;
    std::unique_ptr<SessionState> state_;
};

}  // namespace ttiom::models::qwen4
