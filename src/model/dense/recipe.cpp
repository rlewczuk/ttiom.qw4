// SPDX-License-Identifier: Apache-2.0

#include "model/dense/recipe.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "dense/runtime.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/engram_history.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "model/model.hpp"

namespace ttiom::models::qwen4 {

Recipe::Recipe(const GgufSet& set, const dense::Config& config, Precision precision, RecipeOptions options) :
    args_(Qwen4Args::from_gguf(set)),
    sets_(config.sessions),
    verify_rows_(config.verify_rows),
    qsa_{config.context_length, kv_format(config), qsa_tail_slots(config.verify_rows), options.drafter != nullptr},
    precision_(precision),
    options_(std::move(options)) {
    check_args(args_, config);
    if (options_.drafter != nullptr && options_.drafter->drafter_layer() != args_.num_hidden_layers) {
        throw std::invalid_argument(
            "qwen4::Recipe: the Drafter's layer is " +
            (options_.drafter->drafter_layer() ? std::to_string(*options_.drafter->drafter_layer()) : "none") +
            ", the Backbone has " + std::to_string(args_.num_hidden_layers) + " layers");
    }
    moe_shape_ = qwen4::moe_shape(args_, options_.drafter != nullptr ? 1 : 0);
}

void Recipe::load(const dense::Context& ctx, dense::MemoryReport& report) {
    ttnn::MeshDevice& device = ctx.device;
    if (ctx.gguf == nullptr) {
        throw std::logic_error("qwen4::Recipe::load: gguf is not set");
    }
    const dense::GgufUploadPlan plan = qwen4_gguf_plan(*ctx.gguf, args_, !ctx.engram_layers.empty());
    const auto table = dram_sharded_table(ttnn::DataType::BFLOAT16);
    report.weights = dense::detail::measure(device, [&] {
        weights_ =
            std::make_unique<const dense::Weights>(device, *ctx.gguf, table, plan, options_.layers, options_.top);
    });
    if (options_.drafter != nullptr) {
        const dense::GgufUploadPlan drafter_plan =
            qwen4_drafter_plan(*options_.drafter, args_, *options_.drafter->drafter_layer());
        report.drafter_weights = dense::detail::measure(device, [&] {
            drafter_weights_ = std::make_unique<const dense::Weights>(
                device, *options_.drafter, table, drafter_plan, std::nullopt, true);
        });
        report.weights += report.drafter_weights;
    }
    report.kv = dense::detail::measure(device, [&] {
        state_ = std::make_unique<SessionState>();
        if (options_.allocate_state) {
            // The state parts, one line each under their owner: a sibling replaces its line with its part's factory.
            // 007-QWEN4-35B/QWEN-STACK/GDN
            state_->gdn = make_gdn_state(args_, device, sets_, options_.layers, verify_rows_);
            // 007-QWEN4-35B/QWEN-STACK/ENGRAM
            state_->engram = make_engram_history(ctx, sets_, verify_rows_);
            // 007-QWEN4-35B/QWEN-STACK/QSA
            state_->qsa = make_qsa_state(args_, device, qsa_, sets_, options_.layers);
            // 014-QW4-MTP/DRAFTER-PREFILL
            if (options_.drafter != nullptr) {
                state_->drafter_pending = make_pending_row_state(device, sets_);
            }
        }
        if (options_.configure_state) {
            options_.configure_state(*state_);
        }
    });
}

const dense::Weights& Recipe::weights() const {
    if (!weights_) {
        throw std::logic_error("qwen4::Recipe: no weights before load");
    }
    return *weights_;
}

SessionState& Recipe::session_state() {
    if (!state_) {
        throw std::logic_error("qwen4::Recipe: no Session state before load");
    }
    return *state_;
}

std::unique_ptr<Program> Recipe::program(dense::ShapeEnv& env) { return std::make_unique<Program>(env, *this); }

}  // namespace ttiom::models::qwen4
