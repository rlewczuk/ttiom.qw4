// SPDX-License-Identifier: Apache-2.0

#include "model/dense/recipe.hpp"

#include <stdexcept>
#include <utility>

#include "dense/runtime.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/engram_history.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/upload_rule.hpp"
#include "model/model.hpp"
#include "ttiom/loader/device_pack.hpp"

namespace ttiom::models::qwen4 {

Recipe::Recipe(const ModelDir& dir, const dense::Config& config, Precision precision, RecipeOptions options) :
    args_(Qwen4Args::read(dir.device_pack())),
    sets_(config.sessions),
    qsa_{config.context_length, kv_format(config)},
    precision_(precision),
    options_(std::move(options)) {
    check_args(args_, config);
    moe_shape_ = qwen4::moe_shape(args_);
}

Recipe::Recipe(const GgufSet& set, const dense::Config& config, Precision precision, RecipeOptions options) :
    args_(Qwen4Args::from_gguf(set)),
    sets_(config.sessions),
    qsa_{config.context_length, kv_format(config)},
    precision_(precision),
    options_(std::move(options)) {
    check_args(args_, config);
    moe_shape_ = qwen4::moe_shape(args_);
}

void Recipe::load(const dense::Context& ctx, dense::MemoryReport& report) {
    ttnn::MeshDevice& device = ctx.device;
    if (ctx.gguf != nullptr) {
        const dense::GgufUploadPlan plan = qwen4_gguf_plan(*ctx.gguf, args_, !ctx.engram_layers.empty());
        const auto table = dram_sharded_table(ttnn::DataType::BFLOAT16);
        report.weights = dense::detail::measure(device, [&] {
            weights_ =
                std::make_unique<const dense::Weights>(device, *ctx.gguf, table, plan, options_.layers, options_.top);
        });
    } else {
        if (ctx.model_dir == nullptr) {
            throw std::logic_error("qwen4::Recipe::load: neither gguf nor model_dir is set");
        }
        const DevicePack& pack = ctx.model_dir->device_pack();
        const PackTensor* head = pack.find("lm_head.weight");
        const auto table = dram_sharded_table(head != nullptr ? to_data_type(head->format) : ttnn::DataType::BFLOAT8_B);
        report.weights = dense::detail::measure(device, [&] {
            weights_ = std::make_unique<const dense::Weights>(
                device, pack, table, upload_rule(!ctx.engram_layers.empty()), options_.layers, options_.top);
        });
    }
    report.kv = dense::detail::measure(device, [&] {
        state_ = std::make_unique<SessionState>();
        if (options_.allocate_state) {
            // The state parts, one line each under their owner: a sibling replaces its line with its part's factory.
            // 007-QWEN4-35B/QWEN-STACK/GDN
            state_->gdn = make_gdn_state(args_, device, sets_, options_.layers);
            // 007-QWEN4-35B/QWEN-STACK/ENGRAM
            state_->engram = make_engram_history(ctx, sets_);
            // 007-QWEN4-35B/QWEN-STACK/QSA
            state_->qsa = make_qsa_state(args_, device, qsa_, sets_, options_.layers);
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
