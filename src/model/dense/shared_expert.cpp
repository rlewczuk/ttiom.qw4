// SPDX-License-Identifier: Apache-2.0

// Qwen's sigmoid-gated Shared Expert (HF's Qwen4MoeTextMLP and the shared half of Qwen4MoeTextSparseMoeBlock;
// docs/architecture.md § 11.1 row 28): out = down(silu(gate(x)) · up(x)) in bf16, no clamp and no rounding but bf16;
// g = x · shared_expert_gate in fp32; shared_y = sigmoid(g) ⊙ out in fp32. gate_proj and up_proj are separate in the
// Pack (as in the checkpoint), so two matmuls.
//
// Math fidelity is taken from each layer's MatrixPlan (defaulting to HiFi4 when synthetic). For fused/concurrent
// dispatch, all three projections in a layer must share the same planned fidelity; mixed-fidelity layers fall back to
// standalone WeightMatmul.
// The gate's matmul is fp32 out at HiFi4 whatever the dtype; with buffers.shared_gate set, the router made g in its
// own matmul (router.cpp) and this stage only reads it.

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>

#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "model/dense/ffn_stages.hpp"
#include "ttiom/ops/expert_shared.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr const char* kGate = "mlp.shared_expert.gate_proj.weight";
constexpr const char* kUp = "mlp.shared_expert.up_proj.weight";
constexpr const char* kDown = "mlp.shared_expert.down_proj.weight";

// A bf16 x, bf16 out matmul planned from each loaded layer's MatrixPlan (falling back to HiFi4 when synthetic).
WeightMatmul weight_matmul(StageEnv& env, const char* name) {
    const ttnn::Tensor* w = env.first_loaded(name);
    return {env, name, w, tt::tt_metal::MathFidelity::HiFi4, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16};
}

struct FusedLayerConfig {
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    ops::WeightFormat weight_format = ops::WeightFormat::Bf16;
};

tt::tt_metal::MathFidelity math_fidelity_of(dense::Fidelity f) {
    switch (f) {
        case dense::Fidelity::HiFi4: return tt::tt_metal::MathFidelity::HiFi4;
        case dense::Fidelity::HiFi2: return tt::tt_metal::MathFidelity::HiFi2;
        case dense::Fidelity::LoFi: return tt::tt_metal::MathFidelity::LoFi;
    }
    throw std::invalid_argument("qwen4 shared_expert: unsupported Fidelity");
}

ops::WeightFormat weight_format_of(dense::LogicalFormat logical) {
    switch (logical) {
        case dense::LogicalFormat::Bf16: return ops::WeightFormat::Bf16;
        case dense::LogicalFormat::Bfp8B: return ops::WeightFormat::Bfp8B;
        case dense::LogicalFormat::Q8Code: return ops::WeightFormat::Q8Code;
    }
    throw std::invalid_argument("qwen4 shared_expert: unsupported LogicalFormat for fused dispatch");
}

std::map<int, FusedLayerConfig> collect_fused_shared_layers(const StageEnv& env) {
    if (env.R != 32 || env.shared_expert_layout == "off" || !env.buffers.shared_gate.has_value() ||
        env.args.hidden_size != static_cast<int>(ops::kExpertSharedK) ||
        env.args.shared_expert_intermediate_size != static_cast<int>(ops::kExpertSharedInter)) {
        return {};
    }
    struct LayerCheck {
        int count = 0;
        dense::LogicalFormat logical = dense::LogicalFormat::Bf16;
        ttnn::DataType dtype = ttnn::DataType::INVALID;
        dense::Fidelity fidelity = dense::Fidelity::HiFi4;
    };
    std::map<int, LayerCheck> seen;
    for (const dense::MatrixPlan& p : env.dense_plans()) {
        const auto parsed = dense::pack_layer(p.internal_name);
        if (!parsed) {
            continue;
        }
        const std::string_view suffix = parsed->second;
        if (suffix != kGate && suffix != kUp && suffix != kDown) {
            continue;
        }
        const int layer = parsed->first;
        if (layer < 0 || layer >= env.args.num_hidden_layers) {
            return {};
        }
        if (p.layout.kind != dense::LayoutKind::BankOrder || p.layout.banks != ops::kExpertSharedBanks ||
            (p.logical != dense::LogicalFormat::Bf16 && p.logical != dense::LogicalFormat::Bfp8B &&
             p.logical != dense::LogicalFormat::Q8Code) ||
            (p.storage != ttnn::DataType::BFLOAT16 && p.storage != ttnn::DataType::BFLOAT8_B)) {
            return {};
        }
        if (p.logical == dense::LogicalFormat::Q8Code &&
            (p.storage != ttnn::DataType::BFLOAT8_B || p.fidelity != dense::Fidelity::HiFi4)) {
            return {};
        }
        LayerCheck& lc = seen[layer];
        if (lc.count == 0) {
            lc.logical = p.logical;
            lc.dtype = p.storage;
            lc.fidelity = p.fidelity;
        } else if (lc.logical != p.logical || lc.dtype != p.storage || lc.fidelity != p.fidelity) {
            return {};
        }
        ++lc.count;
    }
    if (seen.empty()) {
        return {};
    }
    std::map<int, FusedLayerConfig> out;
    for (const auto& [layer, lc] : seen) {
        if (lc.count != 3) {
            return {};
        }
        out.emplace(
            layer,
            FusedLayerConfig{.fidelity = math_fidelity_of(lc.fidelity), .weight_format = weight_format_of(lc.logical)});
    }
    return out;
}

void matmul(
    const ttnn::Tensor& a,
    const ttnn::Tensor& w,
    ttnn::DataType dtype,
    tt::tt_metal::MathFidelity f,
    ttnn::Tensor& out) {
    ttnn::matmul(
        a,
        w,
        false,
        false,
        std::nullopt,
        dtype,
        std::nullopt,
        std::nullopt,
        dense::matmul_config(f),
        std::nullopt,
        std::nullopt,
        out);
}

class SharedExpert final : public Stage {
public:
    explicit SharedExpert(StageEnv& env) :
        env_(env),
        x_(env.buffers.ffn_x),
        shared_y_(env.buffers.shared_y),
        gate_(scratch(env, env.args.shared_expert_intermediate_size, ttnn::DataType::BFLOAT16)),
        up_(scratch(env, env.args.shared_expert_intermediate_size, ttnn::DataType::BFLOAT16)),
        out_(scratch(env, kWidth, ttnn::DataType::BFLOAT16)),
        router_gate_(env.buffers.shared_gate.has_value()),
        g_(router_gate_ ? *env.buffers.shared_gate : scratch(env, 1, ttnn::DataType::FLOAT32)),
        gate_mm_(weight_matmul(env, kGate)),
        up_mm_(weight_matmul(env, kUp)),
        down_mm_(weight_matmul(env, kDown)),
        fused_layers_(collect_fused_shared_layers(env)),
        fused_mode_(!fused_layers_.empty()),
        use_l1_(fused_mode_ && env.buffers.ffn_x_l1.has_value() && env.buffers.shared_y_l1.has_value()) {
        if (use_l1_) {
            env.buffers.handoff.shared_expert_reads_l1 = true;
            env.buffers.handoff.shared_y_writes_l1 = true;
        }
    }

    std::optional<dense::ConcurrentSharedExpert> concurrent_shared(int layer) const override {
        if (!fused_mode_ || env_.shared_expert_layout != "concurrent" || env_.gr_points_active()) {
            return std::nullopt;
        }
        const FusedLayerConfig& fc = fused_layers_.at(layer);
        const bool is_q8 = (fc.weight_format == ops::WeightFormat::Q8Code);
        const bool allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4;
        return dense::ConcurrentSharedExpert{
            .x = use_l1_ ? &*env_.buffers.ffn_x_l1 : &x_,
            .w_gate = &env_.weight(layer, kGate),
            .w_up = &env_.weight(layer, kUp),
            .w_down = &env_.weight(layer, kDown),
            .shared_gate = router_gate_ ? &*env_.buffers.shared_gate : &g_,
            .out = use_l1_ ? &*env_.buffers.shared_y_l1 : &shared_y_,
            .m_live = 1U,
            .allow_half_live = allow_half_live,
            .fidelity = fc.fidelity,
            .weight_format = fc.weight_format,
            .w_gate_scales = is_q8 ? &env_.scale(layer, kGate) : nullptr,
            .w_up_scales = is_q8 ? &env_.scale(layer, kUp) : nullptr,
            .w_down_scales = is_q8 ? &env_.scale(layer, kDown) : nullptr};
    }

    void run(int layer) override {
        if (fused_mode_ && !env_.gr_points_active()) {
            const FusedLayerConfig& fc = fused_layers_.at(layer);
            const ttnn::Tensor& x_in = use_l1_ ? *env_.buffers.ffn_x_l1 : x_;
            ttnn::Tensor& y_out = use_l1_ ? *env_.buffers.shared_y_l1 : shared_y_;
            ops::ExpertSharedConfig cfg;
            cfg.fidelity = fc.fidelity;
            cfg.m_live = 1U;
            cfg.weight_format = fc.weight_format;
            cfg.allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4;
            ops::ExpertSharedScales scales;
            if (fc.weight_format == ops::WeightFormat::Q8Code) {
                scales.w_gate_scales = env_.scale(layer, kGate);
                scales.w_up_scales = env_.scale(layer, kUp);
                scales.w_down_scales = env_.scale(layer, kDown);
            }
            ops::expert_shared(
                x_in,
                env_.weight(layer, kGate),
                env_.weight(layer, kUp),
                env_.weight(layer, kDown),
                g_,
                y_out,
                cfg,
                env_.tables.tensor("live_rows"),
                scales);
            return;
        }
        const ttnn::Tensor& gate_w = env_.weight(layer, kGate);
        const ttnn::Tensor& up_w = env_.weight(layer, kUp);
        if (gate_mm_.layout_for(layer) == dense::LayoutKind::WidthSharded &&
            up_mm_.layout_for(layer) == dense::LayoutKind::WidthSharded &&
            gate_mm_.fidelity_for(layer) == up_mm_.fidelity_for(layer) && up_w.dtype() == gate_w.dtype() &&
            up_w.memory_config() == gate_w.memory_config()) {
            gate_mm_.run(layer, x_, std::array{gate_w, up_w}, std::array{gate_, up_});
        } else {
            gate_mm_.run(layer, x_, gate_w, gate_);
            up_mm_.run(layer, x_, up_w, up_);
        }
        // h = silu(gate) · up into gate_, bf16 (HF: act_fn(gate_proj(x)) * up_proj(x) in bf16).
        const ttnn::operations::unary::EltwiseUnaryWithParam silu[] = {{ttnn::operations::unary::UnaryOpType::SILU}};
        ttnn::multiply(gate_, up_, ttnn::DataType::BFLOAT16, std::nullopt, gate_, {}, silu, {});
        down_mm_.run(layer, gate_, env_.weight(layer, kDown), out_);
        env_.point("shared.out", layer, out_);
        if (!router_gate_) {
            matmul(
                x_,
                env_.weight(layer, "mlp.shared_expert_gate.weight"),
                ttnn::DataType::FLOAT32,
                tt::tt_metal::MathFidelity::HiFi4,
                g_);
        }
        env_.point("shared.gate", layer, g_);
        ttnn::sigmoid(
            g_,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            g_);
        // One scalar per row, broadcast over the columns; an fp32 output, so binary_ng reads g at fp32 (gr.cpp's note).
        ttnn::multiply(out_, g_, ttnn::DataType::FLOAT32, std::nullopt, shared_y_);
    }

private:
    StageEnv& env_;
    // References to the program's buffers, so bind_chunk redirects them.
    ttnn::Tensor& x_;         // [1,1,R,2,048] bf16 TILE
    ttnn::Tensor& shared_y_;  // [1,1,R,2,048] fp32 TILE
    ttnn::Tensor gate_, up_;  // [1,1,R,512] bf16 TILE; gate_ then h
    ttnn::Tensor out_;        // [1,1,R,2,048] bf16 TILE
    bool router_gate_;        // g is the router's (buffers.shared_gate)
    ttnn::Tensor g_;          // [1,1,R,1] fp32 TILE
    WeightMatmul gate_mm_, up_mm_, down_mm_;
    std::map<int, FusedLayerConfig> fused_layers_;
    bool fused_mode_ = false;
    bool use_l1_ = false;
};

}  // namespace

std::unique_ptr<Stage> make_shared_expert(StageEnv& env) { return std::make_unique<SharedExpert>(env); }

}  // namespace ttiom::models::qwen4
