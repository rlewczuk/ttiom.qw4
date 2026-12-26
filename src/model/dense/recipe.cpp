// SPDX-License-Identifier: Apache-2.0

#include "model/dense/recipe.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/runtime.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/engram_history.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "model/gdn_fuse.hpp"
#include "model/model.hpp"
#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::models::qwen4 {

Recipe::Recipe(const GgufSet& set, const dense::Config& config, Precision precision, RecipeOptions options) :
    args_(Qwen4Args::from_gguf(set)),
    sets_(config.sessions),
    verify_rows_(config.verify_rows),
    qsa_{config.context_length, kv_format(config), qsa_tail_slots(config.verify_rows), options.drafter != nullptr},
    precision_(precision),
    gdn_fuse_(qwen4::gdn_fuse(config)),
    engram_fused_(config.engram_fused),
    gr_fused_(config.gr_fused && precision.hc),
    gr_deferred_norm_(config.gr_deferred_norm && gr_fused_),
    qsa_fused_(
        config.qsa_fused && qsa_.format.dtype == ttnn::DataType::BFLOAT8_B && precision_.qsa && precision_.indexer),
    qsa_score_fp32_(config.qsa_score_fp32 && qsa_fused_),
    qsa_topk_desc_(config.qsa_topk_desc && qsa_fused_),
    router_fused_(config.router_fused),
    shared_expert_layout_(config.shared_expert_layout),
    moe_fast_path_(config.moe_fast_path),
    head_shortlist_rescore_(config.head_shortlist_rescore),
    dense_policy_(dense::parse_dense_policy(
        config.dense_stream,
        config.dense_reordered,
        config.dense_auto_bfp8,
        config.dense_q8_codes,
        config.dense_lossy,
        config.dense_lossy_fidelity)),
    options_(std::move(options)) {
    if (config.gr_deferred_norm && !config.gr_fused) {
        throw std::invalid_argument("qwen4::Recipe: gr_deferred_norm requires gr_fused=true");
    }
    if (config.qsa_score_fp32 && !config.qsa_fused) {
        throw std::invalid_argument("qwen4::Recipe: qwen4.qsa.score_fp32 requires qwen4.qsa.fused=true");
    }
    if (set.is_card_file()) {
        if (!gr_fused_) {
            throw std::invalid_argument(
                "qwen4::Recipe: qwen4.gr.fused=false (or non-fp32 hc precision) is not supported on Card Files; "
                "use a portable GGUF for unfused GR debugging");
        }
        if (!engram_fused_) {
            throw std::invalid_argument(
                "qwen4::Recipe: qwen4.engram.fused=false is not supported on Card Files; "
                "use a portable GGUF for unfused Engram debugging");
        }
    }
    check_args(args_, config);
    if (head_shortlist_rescore_ != "off" && head_shortlist_rescore_ != "bfp8" && head_shortlist_rescore_ != "bfp4") {
        throw std::invalid_argument(
            "qwen4::Recipe: qwen4.head.shortlist_rescore must be off, bfp8, or bfp4 (got " + head_shortlist_rescore_ +
            ")");
    }
    if (shared_expert_layout_ != "off" && shared_expert_layout_ != "fused" && shared_expert_layout_ != "concurrent") {
        throw std::invalid_argument(
            "qwen4::Recipe: qwen4.shared_expert.layout must be off, fused, or concurrent (got " +
            shared_expert_layout_ + ")");
    }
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
    const dense::ds::Device facts = dense::ds::device_facts(device);
    const ttnn::DataType head_dtype = (head_shortlist_rescore_ == "bfp8")   ? ttnn::DataType::BFLOAT8_B
                                      : (head_shortlist_rescore_ == "bfp4") ? ttnn::DataType::BFLOAT4_B
                                                                            : ttnn::DataType::BFLOAT16;
    const bool shared_bank_order = shared_expert_layout_ != "off" && args_.hidden_size == 2048 &&
                                   args_.shared_expert_intermediate_size == 512 && facts.banks == 8U;
    const GgufPlanOptions plan_opts{
        .gr_fused = gr_fused_,
        .qsa_fused = qsa_fused_,
        .gdn_proj = gdn_fuse_.proj,
        .gdn_norm = gdn_fuse_.norm,
        .engram_fused = engram_fused_,
        .dram_banks = facts.banks,
        .dram_cores = facts.cores,
        .dense_stream_device = ops::dense_stream_device_info(device),
        .role = dense::MatrixRole::Backbone,
        .policy = dense_policy_,
        .precision = precision_,
        .dense_override_for = options_.dense_override_for,
        .head_dtype = head_dtype,
        .shared_expert_bank_order = shared_bank_order};
    const dense::GgufUploadPlan plan = qwen4_gguf_plan(*ctx.gguf, args_, !ctx.engram_layers.empty(), plan_opts);
    const auto table = dram_sharded_table_for(head_dtype, gr_fused_, gdn_fuse_.proj, qsa_fused_, shared_bank_order);
    report.weights = dense::detail::measure(device, [&] {
        weights_ =
            std::make_unique<const dense::Weights>(device, *ctx.gguf, table, plan, options_.layers, options_.top);
    });
    if (head_dtype != ttnn::DataType::BFLOAT16 && options_.top) {
        host_head_bf16_ = load_host_head_bf16(*ctx.gguf, args_);
    }
    const int sample_layer = options_.layers ? (options_.layers->empty() ? -1 : options_.layers->front()) : 0;
    if (sample_layer >= 0 && weights_->has_layer(sample_layer)) {
        report.gr_down_bytes_per_site =
            weights_->at(sample_layer, "attn_hyper_connection.down_inject.weight").buffer()->size();
        report.gr_up_bytes_per_site =
            weights_->at(sample_layer, "attn_hyper_connection.input_mix_weight_up.weight").buffer()->size();
    }
    if (options_.top && weights_->has_top()) {
        report.gr_final_down_bytes =
            weights_->top("hyper_connection_mixer.input_mix_weight_down.weight").buffer()->size();
        if (report.gr_up_bytes_per_site == 0U) {
            report.gr_up_bytes_per_site =
                weights_->top("hyper_connection_mixer.input_mix_weight_up.weight").buffer()->size();
        }
    }
    if (options_.drafter != nullptr) {
        GgufPlanOptions drafter_opts = plan_opts;
        drafter_opts.qsa_fused = false;
        drafter_opts.qsa_dtype_for = nullptr;
        drafter_opts.shared_expert_bank_order = false;
        drafter_opts.role = dense::MatrixRole::Drafter;
        const dense::GgufUploadPlan drafter_plan =
            qwen4_drafter_plan(*options_.drafter, args_, *options_.drafter->drafter_layer(), drafter_opts);
        const auto drafter_table = dram_sharded_table(ttnn::DataType::BFLOAT16, gr_fused_, /*qsa_fused=*/false);
        report.drafter_weights = dense::detail::measure(device, [&] {
            drafter_weights_ = std::make_unique<const dense::Weights>(
                device, *options_.drafter, drafter_table, drafter_plan, std::nullopt, true);
        });
        report.weights += report.drafter_weights;
    }
    {
        std::vector<dense::MatrixPlan> matrices;
        const auto append = [&](const dense::Weights* weights) {
            if (weights == nullptr) {
                return;
            }
            const std::span<const dense::MatrixPlan> plans = weights->plans();
            matrices.insert(matrices.end(), plans.begin(), plans.end());
        };
        append(weights_.get());
        append(drafter_weights_.get());
        std::sort(matrices.begin(), matrices.end(), [](const dense::MatrixPlan& a, const dense::MatrixPlan& b) {
            return a.internal_name < b.internal_name;
        });
        auto dense_plan = std::make_shared<dense::DensePlan>();
        dense_plan->digest = dense::dense_plan_digest(matrices).hex();
        dense_plan->matrices = std::move(matrices);
        report.dense_plan_digest = dense_plan->digest;
        report.dense_plan = std::move(dense_plan);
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
