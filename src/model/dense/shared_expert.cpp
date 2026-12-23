// SPDX-License-Identifier: Apache-2.0

// Qwen's sigmoid-gated Shared Expert (HF's Qwen4MoeTextMLP and the shared half of Qwen4MoeTextSparseMoeBlock;
// docs/architecture.md § 11.1 row 28): out = down(silu(gate(x)) · up(x)) in bf16, no clamp and no rounding but bf16;
// g = x · shared_expert_gate in fp32; shared_y = sigmoid(g) ⊙ out in fp32. gate_proj and up_proj are separate in the
// Pack (as in the checkpoint), so two matmuls.
//
// Math fidelity by the Pack's dtype of each weight, so the full-16-bit dense option keeps working: bf16 HiFi4 (the BF16
// dense class, docs/architecture.md § 11.3); bfp8_b (the default Pack's) HiFi2. shared.out's rel L2 against golden on
// qwen4_moe_stages_full's runs (s1 at layers 0–3, 39; l1 at 3, 39), bound max(5e-2, 4c): LoFi 3.0e-2 at layer 0 and up
// to 4.8e-2 at the others, within 4 % of the bound, too close to keep for 40 layers; HiFi2 9.5e-3 – 1.8e-2; HiFi4
// 6.0e-3 at layer 0.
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

// The fidelity of a Shared Expert matmul on weight w (the file comment). Q8Code stores codes in BFLOAT8_B but
// requires HiFi4 in WeightMatmul.
tt::tt_metal::MathFidelity fidelity(const StageEnv& env, std::string_view name, const ttnn::Tensor& w) {
    if (w.dtype() == ttnn::DataType::BFLOAT16) {
        return tt::tt_metal::MathFidelity::HiFi4;
    }
    const std::string dot = "." + std::string(name);
    for (const dense::MatrixPlan& p : env.dense_plans()) {
        if ((p.internal_name == name || p.internal_name.ends_with(dot)) && p.logical == dense::LogicalFormat::Q8Code) {
            return tt::tt_metal::MathFidelity::HiFi4;
        }
    }
    return tt::tt_metal::MathFidelity::HiFi2;
}

// A bf16 x, bf16 out matmul planned on the first loaded layer's `name` (gate_proj's also runs up_proj: one shape and
// dtype), at that weight's fidelity.
WeightMatmul weight_matmul(StageEnv& env, const char* name) {
    const ttnn::Tensor* w = env.first_loaded(name);
    return {
        env,
        name,
        w,
        w != nullptr ? fidelity(env, name, *w) : tt::tt_metal::MathFidelity::HiFi2,
        ttnn::DataType::BFLOAT16,
        ttnn::DataType::BFLOAT16};
}

bool fused_shared_eligible(const StageEnv& env) {
    if (env.R != 32 || env.shared_expert_layout == "off" || !env.buffers.shared_gate.has_value() ||
        env.args.hidden_size != static_cast<int>(ops::kExpertSharedK) ||
        env.args.shared_expert_intermediate_size != static_cast<int>(ops::kExpertSharedInter)) {
        return false;
    }
    struct LayerCheck {
        int count = 0;
        ttnn::DataType dtype = ttnn::DataType::INVALID;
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
            return false;
        }
        if (p.layout.kind != dense::LayoutKind::BankOrder || p.layout.banks != ops::kExpertSharedBanks ||
            (p.logical != dense::LogicalFormat::Bf16 && p.logical != dense::LogicalFormat::Bfp8B) ||
            (p.storage != ttnn::DataType::BFLOAT16 && p.storage != ttnn::DataType::BFLOAT8_B)) {
            return false;
        }
        LayerCheck& lc = seen[layer];
        if (lc.count == 0) {
            lc.dtype = p.storage;
        } else if (lc.dtype != p.storage) {
            return false;
        }
        ++lc.count;
    }
    if (seen.empty()) {
        return false;
    }
    for (const auto& [layer, lc] : seen) {
        if (lc.count != 3) {
            return false;
        }
    }
    return true;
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
        fused_mode_(fused_shared_eligible(env)),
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
        return dense::ConcurrentSharedExpert{
            .x = use_l1_ ? &*env_.buffers.ffn_x_l1 : &x_,
            .w_gate = &env_.weight(layer, kGate),
            .w_up = &env_.weight(layer, kUp),
            .w_down = &env_.weight(layer, kDown),
            .shared_gate = router_gate_ ? &*env_.buffers.shared_gate : &g_,
            .out = use_l1_ ? &*env_.buffers.shared_y_l1 : &shared_y_,
            .m_live = 1U};
    }

    void run(int layer) override {
        if (fused_mode_ && !env_.gr_points_active()) {
            const ttnn::Tensor& x_in = use_l1_ ? *env_.buffers.ffn_x_l1 : x_;
            ttnn::Tensor& y_out = use_l1_ ? *env_.buffers.shared_y_l1 : shared_y_;
            ops::ExpertSharedConfig cfg;
            cfg.m_live = 1U;
            ops::expert_shared(
                x_in,
                env_.weight(layer, kGate),
                env_.weight(layer, kUp),
                env_.weight(layer, kDown),
                g_,
                y_out,
                cfg,
                env_.tables.tensor("live_rows"));
            return;
        }
        const ttnn::Tensor& gate_w = env_.weight(layer, kGate);
        const ttnn::Tensor& up_w = env_.weight(layer, kUp);
        if (gate_mm_.layout_for(layer) == dense::LayoutKind::WidthSharded &&
            up_mm_.layout_for(layer) == dense::LayoutKind::WidthSharded && up_w.dtype() == gate_w.dtype() &&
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
    bool fused_mode_ = false;
    bool use_l1_ = false;
};

}  // namespace

std::unique_ptr<Stage> make_shared_expert(StageEnv& env) { return std::make_unique<SharedExpert>(env); }

}  // namespace ttiom::models::qwen4
