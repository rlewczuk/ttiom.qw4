// SPDX-License-Identifier: Apache-2.0

#include "model/dense/gr.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/eager_mode.hpp"
#include "dense/tensor_helpers.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_read.hpp"
#include "ttiom/ops/gr_site_deferred.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/gr_write_norm.hpp"
#include "ttiom/ops/hc_post.hpp"
#include "ttiom/ops/hc_pre.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kInjectWidth = kStreams * dense::kColumnPitch;  // the inject columns of input_mix_weight_down: 128
constexpr float kInvStreams = 1.0f / kStreams;

tt::tt_metal::MathFidelity gr_plan_fidelity(const dense::MatrixPlan& plan) {
    switch (plan.fidelity) {
        case dense::Fidelity::HiFi4: return tt::tt_metal::MathFidelity::HiFi4;
        case dense::Fidelity::HiFi2: return tt::tt_metal::MathFidelity::HiFi2;
        case dense::Fidelity::LoFi: return tt::tt_metal::MathFidelity::LoFi;
    }
    throw std::invalid_argument("qwen4 gr: unknown fidelity");
}

ops::WeightFormat gr_plan_format(const dense::MatrixPlan& plan) {
    switch (plan.logical) {
        case dense::LogicalFormat::Bf16: return ops::WeightFormat::Bf16;
        case dense::LogicalFormat::Bfp8B: return ops::WeightFormat::Bfp8B;
        case dense::LogicalFormat::Bfp4B: return ops::WeightFormat::Bfp4B;
        case dense::LogicalFormat::Q8Code: return ops::WeightFormat::Q8Code;
        case dense::LogicalFormat::Fp32: throw std::invalid_argument("qwen4 gr: FP32 weight format invalid for GR");
    }
    throw std::invalid_argument("qwen4 gr: unknown weight format");
}

std::string gr_internal_name(int layer, bool top, std::string_view suffix) {
    return top ? std::string(suffix) : "layers." + std::to_string(layer) + "." + std::string(suffix);
}

bool is_engram_layer(const Qwen4Args& args, int layer) {
    return std::find(args.engram_layers.begin(), args.engram_layers.end(), layer) != args.engram_layers.end();
}

bool is_qsa_layer(const Qwen4Args& args, int layer) {
    return std::find(args.qsa_layers.begin(), args.qsa_layers.end(), layer) != args.qsa_layers.end();
}

struct GrQ8Dispatch {
    std::optional<ops::WeightFormat> weight_format = std::nullopt;
    std::optional<ttnn::Tensor> scales = std::nullopt;
};

GrQ8Dispatch gr_q8_dispatch(const StageEnv& env, bool is_top, int layer, std::string_view rel_name) {
    const std::string full =
        is_top ? std::string(rel_name) : ("layers." + std::to_string(layer) + "." + std::string(rel_name));
    const dense::MatrixPlan& plan = env.dense_plan(full);
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return {};
    }
    if (plan.fidelity != dense::Fidelity::HiFi4) {
        throw std::invalid_argument("qwen4 gr: Q8Code matrix " + full + " requires HiFi4 fidelity");
    }
    return GrQ8Dispatch{
        .weight_format = ops::WeightFormat::Q8Code,
        .scales = is_top ? env.scale_top(rel_name) : env.scale(layer, rel_name)};
}

ttnn::Tensor zeros(StageEnv& env, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

// [1,1,R,width] fp32 holding `value` at the given columns of every row, 0 elsewhere.
ttnn::Tensor constant_columns(StageEnv& env, int width, const std::vector<int>& columns, float value) {
    const auto w = static_cast<std::size_t>(width);
    std::vector<float> v(static_cast<std::size_t>(env.R) * w, 0.0f);
    for (std::size_t r = 0; r < static_cast<std::size_t>(env.R); ++r) {
        for (const int c : columns) {
            v[(r * w) + static_cast<std::size_t>(c)] = value;
        }
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(v, spec, &env.device);
}

// A read's scratch, shared by the reads of one program: at R 2,048 under hc, xn and g are 64 MB each.
struct GrScratch {
    ttnn::Tensor xn;  // [R, 4·hidden]: the normalized streams, fp32 under hc, else bf16
    ttnn::Tensor di;  // [R, lowrank + 128] fp32: [down ‖ inject], padded as down_inject (WeightMatmul::width)
    std::optional<ttnn::Tensor>
        di_unpadded;                // [R, lowrank + 128] fp32 when di is WidthSharded-padded + BankOrder layer
    ttnn::Tensor down;              // [R, lowrank] fp32
    ttnn::Tensor act;               // [R, lowrank]: silu(down / 4), fp32 under hc, else bf16
    std::optional<ttnn::Tensor> g;  // [R, 4·hidden] fp32: the gate, then g ⊙ xn (nullopt when reuse_in_as_g)
    ttnn::Tensor quarter;           // [R, 128] fp32: the pre-mix, 1 / 4 at columns 32s
};

const ttnn::Tensor* fused_chunk_gr_xn(const Stage* stage);

std::shared_ptr<GrScratch> make_gr_scratch(
    StageEnv& env,
    ttnn::DataType act_dtype,
    const WeightMatmul& down,
    bool has_post,
    bool reuse_in_as_g,
    const ttnn::Tensor* shared_xn) {
    const int streams = env.args.hc_count * env.args.hidden_size, lowrank = env.args.hc_lowrank;
    const int logical_di = lowrank + kInjectWidth;
    const int di_width = has_post ? static_cast<int>(down.width(logical_di)) : logical_di;
    std::vector<int> columns;
    for (int s = 0; s < env.args.hc_count; ++s) {
        columns.push_back(s * dense::kColumnPitch);
    }
    return std::make_shared<GrScratch>(GrScratch{
        .xn = shared_xn != nullptr ? *shared_xn : zeros(env, streams, act_dtype),
        .di = zeros(env, di_width, ttnn::DataType::FLOAT32),
        .di_unpadded = (has_post && di_width > logical_di)
                           ? std::optional<ttnn::Tensor>(zeros(env, logical_di, ttnn::DataType::FLOAT32))
                           : std::nullopt,
        .down = zeros(env, lowrank, ttnn::DataType::FLOAT32),
        .act = zeros(env, lowrank, act_dtype),
        .g = reuse_in_as_g ? std::nullopt : std::optional<ttnn::Tensor>(zeros(env, streams, ttnn::DataType::FLOAT32)),
        .quarter = constant_columns(env, kInjectWidth, columns, kInvStreams)});
}

class GrRead final : public Stage {
public:
    GrRead(StageEnv& env, GrReadSpec spec) :
        env_(env),
        spec_(std::move(spec)),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        group_(static_cast<std::uint32_t>(env.args.hidden_size)),
        act_dtype_(env.precision.hc ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
        down_(env, down_name(), loaded_down(), fidelity(env), ttnn::DataType::FLOAT32, act_dtype_),
        up_(env, up_name(), loaded_up(), fidelity(env), ttnn::DataType::FLOAT32, act_dtype_) {
        if (spec_.share != nullptr) {
            if (const auto* other = dynamic_cast<const GrRead*>(spec_.share); other != nullptr) {
                if (!other->s_->g && !spec_.reuse_in_as_g) {
                    throw std::invalid_argument(
                        "qwen4 gr: a read without reuse_in_as_g cannot share scratch without g");
                }
                s_ = other->s_;
                if (spec_.post != nullptr) {
                    const std::uint32_t logical_di = static_cast<std::uint32_t>(env.args.hc_lowrank) + kInjectWidth;
                    const std::uint32_t need_di = down_.width(logical_di);
                    if (need_di > s_->di.logical_shape()[-1]) {
                        if (!s_->di_unpadded) {
                            s_->di_unpadded = std::move(s_->di);
                        }
                        s_->di = zeros(env, static_cast<int>(need_di), ttnn::DataType::FLOAT32);
                    }
                }
            } else if (const ttnn::Tensor* shared_xn = fused_chunk_gr_xn(spec_.share); shared_xn != nullptr) {
                const auto streams = static_cast<std::uint32_t>(env.args.hc_count * env.args.hidden_size);
                const ttnn::Shape want({1, 1, static_cast<std::uint32_t>(env.R), streams});
                if (shared_xn->dtype() != act_dtype_ || shared_xn->logical_shape() != want) {
                    throw std::invalid_argument("qwen4 gr: shared fused chunk GR xn has incompatible dtype or shape");
                }
                s_ = make_gr_scratch(env, act_dtype_, down_, spec_.post != nullptr, spec_.reuse_in_as_g, shared_xn);
            } else {
                throw std::invalid_argument("qwen4 gr: a read shares the scratch of a stage that is no GR read");
            }
        } else {
            s_ = make_gr_scratch(env, act_dtype_, down_, spec_.post != nullptr, spec_.reuse_in_as_g, nullptr);
        }
        if (!s_->g && spec_.in.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("qwen4 gr: reuse_in_as_g requires fp32 input tensor");
        }
    }

    const ttnn::Tensor& xn() const { return s_->xn; }

    void run(int layer) override {
        GrScratch& s = *s_;
        const std::string& p = spec_.points;
        const ttnn::Tensor& norm = weight(layer, "hc_norm.weight");
        const ttnn::Tensor& down_w = top_or_layer(layer, down_name());
        const ttnn::Tensor& up_w = weight(layer, "input_mix_weight_up.weight");
        const int key_layer = spec_.top ? kTopLayer : layer;
        const std::uint32_t lowrank = s.down.logical_shape()[-1];
        const std::uint32_t logical_w = lowrank + (spec_.post != nullptr ? kInjectWidth : 0);
        const bool down_bank_order = down_.layout_for(key_layer) == dense::LayoutKind::BankOrder;
        // BankOrder (including Q8Code) uses exact logical width; WidthSharded pads output to down_.width(...).
        const std::uint32_t want = down_bank_order ? logical_w : down_.width(logical_w);
        ttnn::Tensor& di =
            spec_.post != nullptr ? ((want == logical_w && s.di_unpadded) ? *s.di_unpadded : s.di) : s.down;
        if ((!down_bank_order && down_w.logical_shape()[-1] != want) || di.logical_shape()[-1] != want) {
            throw std::logic_error(
                "qwen4 gr: " + down_name() + " has " + std::to_string(down_w.logical_shape()[-1]) +
                " columns and its output " + std::to_string(di.logical_shape()[-1]) + ", the read takes " +
                std::to_string(want));
        }

        ops::block_norm(spec_.in, norm, eps_, s.xn, group_, true);
        env_.point(p + ".gr.norm", layer, s.xn);
        down_.run(key_layer, s.xn, down_w, di);
        if (spec_.post != nullptr) {
            const std::uint32_t R = env_.R;
            ttnn::slice(
                di,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
                ttsl::SmallVector<std::uint32_t>{1, 1, R, lowrank},
                ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1},
                std::nullopt,
                s.down);
        }
        env_.point(p + ".gr.down", layer, s.down);
        ttnn::multiply(s.down, kInvStreams, act_dtype_, std::nullopt, s.act);
        ttnn::silu(s.act, std::nullopt, s.act);
        ttnn::Tensor& g = s.g ? *s.g : spec_.in;
        up_.run(key_layer, s.act, up_w, g);
        env_.point(p + ".gr.up", layer, g);
        sigmoid(g);
        // An fp32 output: with a bf16 output and a bf16 operand, binary_ng reads the fp32 operand at TF32.
        ttnn::multiply(g, s.xn, ttnn::DataType::FLOAT32, std::nullopt, g);
        ops::hc_pre(g, s.quarter, spec_.x32);
        env_.point(p + ".x", layer, spec_.x32);  // before the cast, so an override reaches x too
        if (spec_.x != nullptr) {
            ttnn::typecast(spec_.x32, ttnn::DataType::BFLOAT16, std::nullopt, *spec_.x);
        }
        if (spec_.post != nullptr) {
            ttnn::Tensor& post = *spec_.post;
            const std::uint32_t R = env_.R;
            ttnn::slice(
                di,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, lowrank},
                ttsl::SmallVector<std::uint32_t>{1, 1, R, lowrank + kInjectWidth},
                ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1},
                std::nullopt,
                post);
            env_.point(p + ".gr.inject", layer, post, post_map());
            ttnn::multiply(post, kInvStreams, std::nullopt, std::nullopt, post);
            sigmoid(post);
            ttnn::multiply(post, 2.0f, std::nullopt, std::nullopt, post);
            env_.point(p + ".post", layer, post, post_map());
        }
    }

private:
    static tt::tt_metal::MathFidelity fidelity(const StageEnv& env) {
        return env.precision.hc ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2;
    }

    // The Pack's down_inject is input_mix_weight_down with block_inject_weight at columns lowrank + 32s.
    std::string down_name() const {
        return spec_.weights + (spec_.post != nullptr ? "down_inject.weight" : "input_mix_weight_down.weight");
    }

    std::string up_name() const { return spec_.weights + "input_mix_weight_up.weight"; }

    // The down weight WeightMatmul plans from: the top's, or the first loaded layer's; null when none is loaded.
    const ttnn::Tensor* loaded_down() const {
        if (spec_.top) {
            return env_.options.top ? &env_.top(down_name()) : nullptr;
        }
        return env_.first_loaded(down_name());
    }

    const ttnn::Tensor* loaded_up() const {
        if (spec_.top) {
            return env_.options.top ? &env_.top(up_name()) : nullptr;
        }
        return env_.first_loaded(up_name());
    }

    const ttnn::Tensor& top_or_layer(int layer, const std::string& full) const {
        return spec_.top ? env_.top(full) : env_.weight(layer, full);
    }

    const ttnn::Tensor& weight(int layer, const char* name) const { return top_or_layer(layer, spec_.weights + name); }

    static void sigmoid(ttnn::Tensor& t) {
        ttnn::sigmoid(
            t,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            t);
    }

    StageEnv& env_;
    GrReadSpec spec_;
    float eps_;
    std::uint32_t group_;
    ttnn::DataType act_dtype_;
    WeightMatmul down_, up_;
    std::shared_ptr<GrScratch> s_;
};

// Precision::hc changes nothing here: hc_post is fp32 throughout and y (attn_y, ffn_y) is fp32 at both.
class GrWrite final : public Stage {
public:
    GrWrite(StageEnv& env, ttnn::Tensor& y, ttnn::Tensor& residual, ttnn::Tensor& post, ttnn::Tensor& out) :
        y_(y), residual_(residual), post_(post), out_(out), comb_(identity(env)) {}

    void run(int /*layer*/) override { ops::hc_post(y_, residual_, post_, comb_, out_); }

private:
    // comb[4i + j] = (i == j): stream j's residual is stream j's.
    static ttnn::Tensor identity(StageEnv& env) {
        const int n = env.args.hc_count;
        std::vector<int> columns;
        for (int i = 0; i < n; ++i) {
            columns.push_back(((n * i) + i) * dense::kColumnPitch);
        }
        return constant_columns(env, n * n * dense::kColumnPitch, columns, 1.0f);
    }

    // References to the program's buffers, so bind_chunk redirects them.
    ttnn::Tensor &y_, &residual_, &post_, &out_;
    ttnn::Tensor comb_;
};

// Zero-initialized FP32 TILE tensor in an explicit memory config (DRAM interleaved or L1 sharded).
ttnn::Tensor fp32_tile_zeros(
    StageEnv& env, std::uint32_t rows, std::uint32_t cols, const tt::tt_metal::MemoryConfig& mc) {
    const std::vector<float> v(static_cast<std::size_t>(rows) * cols, 0.0f);
    const tt::tt_metal::TensorSpec ts(
        ttnn::Shape({1, 1, rows, cols}),
        tt::tt_metal::TensorLayout(ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
    return ttnn::Tensor::from_vector(v, ts, &env.device);
}

// [1, 1, 32, 128] BF16 TILE with 1.0 at (s, 32*s) for s = 0..3: scatters compact [R, 32] post to pitch-32 [R, 128].
ttnn::Tensor make_scatter_post(StageEnv& env) {
    constexpr std::uint32_t kRows = 32U;
    constexpr std::uint32_t kCols = static_cast<std::uint32_t>(kInjectWidth);
    std::vector<bfloat16> v(std::size_t{kRows} * kCols, bfloat16(0.0f));
    for (int s = 0; s < env.args.hc_count; ++s) {
        const auto su = static_cast<std::size_t>(s);
        v[(su * kCols) + (su * dense::kColumnPitch)] = bfloat16(1.0f);
    }
    const tt::tt_metal::TensorSpec ts(
        ttnn::Shape({1, 1, kRows, kCols}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(v, ts, &env.device);
}

// [1, 1, 128, 32] BF16 TILE with 1.0 at (32*s, s) for s = 0..3: gathers pitch-32 [32, 128] post to compact [32, 32].
ttnn::Tensor make_gather_post(StageEnv& env) {
    constexpr std::uint32_t kRows = static_cast<std::uint32_t>(kInjectWidth);
    constexpr std::uint32_t kCols = 32U;
    std::vector<bfloat16> v(std::size_t{kRows} * kCols, bfloat16(0.0f));
    for (int s = 0; s < env.args.hc_count; ++s) {
        const auto su = static_cast<std::size_t>(s);
        v[((su * dense::kColumnPitch) * kCols) + su] = bfloat16(1.0f);
    }
    const tt::tt_metal::TensorSpec ts(
        ttnn::Shape({1, 1, kRows, kCols}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(v, ts, &env.device);
}

void fp32_matmul(
    const ttnn::Tensor& a, const ttnn::Tensor& b, ttnn::Tensor& out, const ttnn::ComputeKernelConfig& cfg) {
    ttnn::matmul(
        a,
        b,
        false,
        false,
        std::nullopt,
        ttnn::DataType::FLOAT32,
        std::nullopt,
        std::nullopt,
        cfg,
        std::nullopt,
        std::nullopt,
        out);
}

// Exact FP32 matrix multiply by a 0/1 selection matrix `w_bf16` without FPU TF32 truncation: splits `a` into 3 BF16
// limbs (8 + 8 + 8 = 24 bits of FP32 mantissa) and accumulates the 3 exact products in SFPU FP32.
struct ExactSelectScratch {
    ttnn::Tensor limb_bf16;  // same shape as input `a`, BF16 TILE
    ttnn::Tensor limb_f32;   // same shape as input `a`, FP32 TILE
    ttnn::Tensor rem_f32;    // same shape as input `a`, FP32 TILE
    ttnn::Tensor tmp_out;    // same shape as output `out`, FP32 TILE
};

ExactSelectScratch make_exact_select_scratch(
    StageEnv& env, std::uint32_t rows, std::uint32_t in_cols, std::uint32_t out_cols) {
    const tt::tt_metal::MemoryConfig dram{};
    const auto bf16_zeros = [&](std::uint32_t r, std::uint32_t c) {
        return ttnn::zeros(
            ttnn::Shape({1, 1, r, c}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(env.device), dram);
    };
    return ExactSelectScratch{
        .limb_bf16 = bf16_zeros(rows, in_cols),
        .limb_f32 = fp32_tile_zeros(env, rows, in_cols, dram),
        .rem_f32 = fp32_tile_zeros(env, rows, in_cols, dram),
        .tmp_out = fp32_tile_zeros(env, rows, out_cols, dram)};
}

void exact_fp32_select(
    const ttnn::Tensor& a,
    const ttnn::Tensor& w_bf16,
    ttnn::Tensor& out,
    ExactSelectScratch& sc,
    const ttnn::ComputeKernelConfig& cfg) {
    ttnn::typecast(a, ttnn::DataType::BFLOAT16, std::nullopt, sc.limb_bf16);
    fp32_matmul(sc.limb_bf16, w_bf16, out, cfg);

    ttnn::typecast(sc.limb_bf16, ttnn::DataType::FLOAT32, std::nullopt, sc.limb_f32);
    ttnn::subtract(a, sc.limb_f32, std::nullopt, std::nullopt, sc.rem_f32);
    ttnn::typecast(sc.rem_f32, ttnn::DataType::BFLOAT16, std::nullopt, sc.limb_bf16);
    fp32_matmul(sc.limb_bf16, w_bf16, sc.tmp_out, cfg);
    add(out, sc.tmp_out, out);

    ttnn::typecast(sc.limb_bf16, ttnn::DataType::FLOAT32, std::nullopt, sc.limb_f32);
    ttnn::subtract(sc.rem_f32, sc.limb_f32, std::nullopt, std::nullopt, sc.rem_f32);
    ttnn::typecast(sc.rem_f32, ttnn::DataType::BFLOAT16, std::nullopt, sc.limb_bf16);
    fp32_matmul(sc.limb_bf16, w_bf16, sc.tmp_out, cfg);
    add(out, sc.tmp_out, out);
}

// Shared intra-GR scratch at decode shape R = 32 under gr_fused (gr_read_attn, gr_write_attn, gr_read_ffn,
// gr_write_ffn, final_mix never overlap on CQ0).
struct FusedGrScratch {
    ttnn::Tensor xn;              // [1, 1, 32, 8192] FP32 TILE, L1 Sharded16c (zero-copy write/norm -> down/up_mix)
    ttnn::Tensor xn_64c;          // [1, 1, 32, 8192] FP32 TILE, L1 Sharded64c (16 KiB/core, 64c fused GR transition)
    ttnn::Tensor streams_l1_64c;  // [1, 1, 32, 8192] FP32 TILE, L1 Sharded64c (16 KiB/core, intra-segment streams)
    ttnn::Tensor mid_l1_64c;      // [1, 1, 32, 8192] FP32 TILE, L1 Sharded64c (16 KiB/core, intra-segment mid)
    ttnn::Tensor act;             // [1, 1, 32, 256] FP32 TILE, L1 Direct16c[0..7] (zero-copy down/deferred -> up_mix)
    ttnn::Tensor post_attn_l1;    // [1, 1, 128, 32] FP32 TILE, L1 4-core replicated (attn post -> gr_write_attn)
    ttnn::Tensor post_ffn_l1;     // [1, 1, 128, 32] FP32 TILE, L1 4-core replicated (ffn post -> gr_write_ffn)
    ttnn::Tensor post_dram;       // [1, 1, 32, 32] FP32 TILE, DRAM interleaved (compact post for scatter/gather)
    ttnn::Tensor scatter_post;    // [1, 1, 32, 128] BF16 TILE, DRAM interleaved
    ttnn::Tensor gather_post;     // [1, 1, 128, 32] BF16 TILE, DRAM interleaved
    ExactSelectScratch scatter_sc;
    ExactSelectScratch gather_sc;
};

std::shared_ptr<FusedGrScratch> make_fused_gr_scratch(StageEnv& env) {
    const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(env.device);
    const std::uint32_t streams = static_cast<std::uint32_t>(env.args.hc_count * env.args.hidden_size);
    const std::uint32_t lowrank = static_cast<std::uint32_t>(env.args.hc_lowrank);
    const tt::tt_metal::MemoryConfig sh64 =
        ops::gr_write_norm_xn_l1_memory_config(info, ops::GrWriteNormXnLayout::Sharded64c);
    ttnn::Tensor post_attn = fp32_tile_zeros(env, 128U, 32U, ops::gr_down_post_l1_memory_config(info));
    // Alias post_ffn_l1 = post_attn_l1 when !gr_deferred_norm (disjoint lifetimes; keeps total L1 <= 112 KiB/core).
    ttnn::Tensor post_ffn =
        env.gr_deferred_norm ? fp32_tile_zeros(env, 128U, 32U, ops::gr_down_post_l1_memory_config(info)) : post_attn;
    return std::make_shared<FusedGrScratch>(FusedGrScratch{
        .xn = fp32_tile_zeros(
            env, 32U, streams, ops::gr_write_norm_xn_l1_memory_config(info, ops::GrWriteNormXnLayout::Sharded16c)),
        .xn_64c = fp32_tile_zeros(env, 32U, streams, sh64),
        .streams_l1_64c = fp32_tile_zeros(env, 32U, streams, sh64),
        .mid_l1_64c = fp32_tile_zeros(env, 32U, streams, sh64),
        .act = fp32_tile_zeros(env, 32U, lowrank, ops::gr_down_act_l1_memory_config(info)),
        .post_attn_l1 = std::move(post_attn),
        .post_ffn_l1 = std::move(post_ffn),
        .post_dram = fp32_tile_zeros(env, 32U, 32U, tt::tt_metal::MemoryConfig{}),
        .scatter_post = make_scatter_post(env),
        .gather_post = make_gather_post(env),
        .scatter_sc = make_exact_select_scratch(env, 32U, 32U, static_cast<std::uint32_t>(kInjectWidth)),
        .gather_sc = make_exact_select_scratch(env, 32U, static_cast<std::uint32_t>(kInjectWidth), 32U)});
}

class FusedGrRead final : public Stage {
public:
    FusedGrRead(StageEnv& env, GrReadSpec spec) :
        env_(env),
        spec_(std::move(spec)),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        compute_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)) {
        if (spec_.share != nullptr) {
            const auto* other = dynamic_cast<const FusedGrRead*>(spec_.share);
            if (other == nullptr) {
                throw std::invalid_argument(
                    "qwen4 gr: a fused read shares the scratch of a stage that is no fused GR read");
            }
            s_ = other->s_;
        } else {
            s_ = make_fused_gr_scratch(env);
        }
    }

    const std::shared_ptr<FusedGrScratch>& scratch() const { return s_; }

    const ttnn::Tensor& xn() const { return s_->xn; }

    bool is_top() const { return spec_.top; }

    bool can_run_fused_with_write(int layer) const {
        if (!env_.gr_fused || env_.R != 32 || env_.gr_deferred_norm || env_.gr_points_active()) {
            return false;
        }
        const std::string dn = down_name();
        const std::string un = spec_.weights + "input_mix_weight_up.weight";
        const dense::MatrixPlan& down_plan = env_.dense_plan(gr_internal_name(layer, spec_.top, dn));
        const dense::MatrixPlan& up_plan = env_.dense_plan(gr_internal_name(layer, spec_.top, un));
        return gr_plan_fidelity(down_plan) == gr_plan_fidelity(up_plan) &&
               down_plan.logical != dense::LogicalFormat::Q8Code && up_plan.logical != dense::LogicalFormat::Q8Code;
    }

    bool run_fused_with_write(
        int layer,
        ops::GrReadWriteMode write_mode,
        const ttnn::Tensor& residual,
        const ttnn::Tensor& y,
        std::optional<ttnn::Tensor> shared_y,
        const ttnn::Tensor& post_in,
        const ttnn::Tensor& norm_w,
        const ttnn::Tensor& residual_out) {
        if (!can_run_fused_with_write(layer)) {
            return false;
        }
        const std::string dn = down_name();
        const std::string un = spec_.weights + "input_mix_weight_up.weight";
        const dense::MatrixPlan& down_plan = env_.dense_plan(gr_internal_name(layer, spec_.top, dn));
        const dense::MatrixPlan& up_plan = env_.dense_plan(gr_internal_name(layer, spec_.top, un));
        FusedGrScratch& s = *s_;
        const ttnn::Tensor& live_rows = env_.tables.tensor("live_rows");
        const bool has_post = spec_.post != nullptr;
        const bool post_direct_l1 = has_post && spec_.post_to_l1;
        ttnn::Tensor& post_l1_slot = spec_.post_slot == PostSlot::ffn ? s.post_ffn_l1 : s.post_attn_l1;
        std::optional<ttnn::Tensor> post_out = std::nullopt;
        if (has_post) {
            post_out = post_direct_l1 ? post_l1_slot : s.post_dram;
        }

        const ttnn::Tensor& down_w = top_or_layer(layer, dn);
        const ttnn::Tensor& up_w = top_or_layer(layer, un);
        ResolvedOutputs out = resolve_outputs(layer, /*points_on=*/false);

        ops::gr_read(
            s.xn_64c,
            down_w,
            up_w,
            std::move(post_out),
            std::move(out.x_bf16_out),
            std::move(out.x_fp32_out),
            std::move(out.x_dram_mirror),
            ops::GrReadConfig{
                .emit_inject = has_post,
                .emit_bf16 = out.emit_bf16,
                .emit_fp32 = out.emit_fp32,
                .mirror_dram = out.mirror_dram,
                .fidelity = gr_plan_fidelity(up_plan),
                .down_weight_format = gr_plan_format(down_plan),
                .up_weight_format = gr_plan_format(up_plan),
                .write_mode = write_mode,
                .eps = eps_,
                .zero_centred = true,
                .grid = ops::GrReadGrid::Grid64c},
            live_rows,
            std::nullopt,
            std::nullopt,
            ops::GrReadWriteArgs{
                .residual = residual,
                .y = y,
                .shared_y = std::move(shared_y),
                .post_in = post_in,
                .norm_w = norm_w,
                .residual_out = residual_out});

        if (has_post && !post_direct_l1) {
            exact_fp32_select(s.post_dram, s.scatter_post, *spec_.post, s.scatter_sc, compute_);
        }
        return true;
    }

    void run(int layer) override {
        FusedGrScratch& s = *s_;
        const ttnn::Tensor& live_rows = env_.tables.tensor("live_rows");
        const bool points_on = env_.gr_points_active();

        const bool run_norm =
            points_on || spec_.fused_norm == FusedNorm::Always ||
            (spec_.fused_norm == FusedNorm::SkipAfterFfnWrite && (layer == 0 || is_engram_layer(env_.args, layer)));
        const bool has_post = spec_.post != nullptr;
        const bool post_direct_l1 = has_post && spec_.post_to_l1 && !points_on;
        ttnn::Tensor& post_l1_slot = spec_.post_slot == PostSlot::ffn ? s.post_ffn_l1 : s.post_attn_l1;
        std::optional<ttnn::Tensor> post_out = std::nullopt;
        if (has_post) {
            post_out = post_direct_l1 ? post_l1_slot : s.post_dram;
        }

        const std::string dn = down_name();
        const GrQ8Dispatch down_q8 = gr_q8_dispatch(env_, spec_.top, layer, dn);
        const dense::MatrixPlan& down_plan = env_.dense_plan(gr_internal_name(layer, spec_.top, dn));
        const dense::MatrixPlan& up_plan =
            env_.dense_plan(gr_internal_name(layer, spec_.top, spec_.weights + "input_mix_weight_up.weight"));
        const bool fuse_read = !env_.gr_deferred_norm && gr_plan_fidelity(down_plan) == gr_plan_fidelity(up_plan);

        if (env_.gr_deferred_norm) {
            if (run_norm) {
                const ttnn::Tensor& norm_w = weight(layer, "hc_norm.weight");
                const ttnn::Tensor& down_w = top_or_layer(layer, dn);
                if (down_q8.weight_format == ops::WeightFormat::Q8Code) {
                    ops::gr_write_norm(
                        spec_.in,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        norm_w,
                        std::nullopt,
                        s.xn,
                        ops::GrWriteNormConfig{
                            .mode = ops::GrWriteNormMode::NormOnly,
                            .eps = eps_,
                            .zero_centred = true,
                            .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
                        live_rows);
                    ops::gr_down(
                        s.xn,
                        down_w,
                        s.act,
                        post_out,
                        ops::GrDownConfig{
                            .emit_inject = has_post,
                            .fidelity = tt::tt_metal::MathFidelity::HiFi4,
                            .weight_format = down_q8.weight_format},
                        live_rows,
                        down_q8.scales);
                } else {
                    ops::gr_site_deferred(
                        spec_.in,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        norm_w,
                        down_w,
                        std::nullopt,
                        s.xn,
                        s.act,
                        post_out,
                        ops::GrSiteDeferredConfig{
                            .mode = ops::GrSiteDeferredMode::NormDownOnly,
                            .emit_inject = has_post,
                            .eps = eps_,
                            .zero_centred = true,
                            .fidelity = gr_plan_fidelity(down_plan),
                            .weight_format = gr_plan_format(down_plan)},
                        live_rows);
                }
            }
        } else {
            if (run_norm) {
                const ttnn::Tensor& norm_w = weight(layer, "hc_norm.weight");
                ops::gr_write_norm(
                    spec_.in,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    norm_w,
                    std::nullopt,
                    s.xn,
                    ops::GrWriteNormConfig{
                        .mode = ops::GrWriteNormMode::NormOnly,
                        .eps = eps_,
                        .zero_centred = true,
                        .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
                    live_rows);
            }

            if (!fuse_read) {
                const ttnn::Tensor& down_w = top_or_layer(layer, dn);
                ops::gr_down(
                    s.xn,
                    down_w,
                    s.act,
                    post_out,
                    ops::GrDownConfig{
                        .emit_inject = has_post,
                        .fidelity = gr_plan_fidelity(down_plan),
                        .weight_format = gr_plan_format(down_plan)},
                    live_rows,
                    down_q8.scales);
            }
        }

        const std::string un = spec_.weights + "input_mix_weight_up.weight";
        const GrQ8Dispatch up_q8 = gr_q8_dispatch(env_, spec_.top, layer, un);
        const ttnn::Tensor& up_w = top_or_layer(layer, un);
        Buffers& b = env_.buffers;
        const bool is_drafter = !spec_.top && layer >= env_.args.num_hidden_layers;
        const bool is_qsa = is_drafter || (!spec_.top && is_qsa_layer(env_.args, layer));
        const bool qsa_need_fp32 = env_.precision.qsa || env_.precision.indexer;
        const bool qsa_need_bf16 = !env_.precision.qsa || !env_.precision.indexer;

        auto dispatch_read = [&](std::optional<ttnn::Tensor> x_bf16_out,
                                 std::optional<ttnn::Tensor> x_fp32_out,
                                 std::optional<ttnn::Tensor> x_dram_mirror,
                                 bool emit_bf16,
                                 bool emit_fp32,
                                 bool mirror_dram) {
            if (fuse_read) {
                const ttnn::Tensor& down_w = top_or_layer(layer, dn);
                ops::gr_read(
                    s.xn,
                    down_w,
                    up_w,
                    post_out,
                    std::move(x_bf16_out),
                    std::move(x_fp32_out),
                    std::move(x_dram_mirror),
                    ops::GrReadConfig{
                        .emit_inject = has_post,
                        .emit_bf16 = emit_bf16,
                        .emit_fp32 = emit_fp32,
                        .mirror_dram = mirror_dram,
                        .fidelity = gr_plan_fidelity(up_plan),
                        .down_weight_format = gr_plan_format(down_plan),
                        .up_weight_format = gr_plan_format(up_plan)},
                    live_rows,
                    down_q8.scales,
                    up_q8.scales);
            } else {
                ops::gr_up_mix(
                    s.act,
                    s.xn,
                    up_w,
                    std::move(x_bf16_out),
                    std::move(x_fp32_out),
                    std::move(x_dram_mirror),
                    ops::GrUpMixConfig{
                        .emit_bf16 = emit_bf16,
                        .emit_fp32 = emit_fp32,
                        .mirror_dram = mirror_dram,
                        .fidelity = gr_plan_fidelity(up_plan),
                        .weight_format = gr_plan_format(up_plan)},
                    live_rows,
                    up_q8.scales);
            }
        };

        ResolvedOutputs out = resolve_outputs(layer, points_on);
        dispatch_read(
            std::move(out.x_bf16_out),
            std::move(out.x_fp32_out),
            std::move(out.x_dram_mirror),
            out.emit_bf16,
            out.emit_fp32,
            out.mirror_dram);

        if (points_on) {
            env_.point(spec_.points + ".x", layer, spec_.x32);
            if (spec_.x != nullptr) {
                ttnn::typecast(spec_.x32, ttnn::DataType::BFLOAT16, std::nullopt, *spec_.x);
            }
            if (!is_drafter && !spec_.top && b.attn_x_l1.has_value()) {
                if (spec_.points == "attn" && !is_qsa && b.handoff.gdn_reads_l1) {
                    if (spec_.x != nullptr) {
                        ttnn::to_memory_config(*spec_.x, b.attn_x_l1->memory_config(), std::nullopt, *b.attn_x_l1);
                    }
                    if (b.handoff.gdn_needs_x32) {
                        ttnn::to_memory_config(spec_.x32, b.attn_x32_l1->memory_config(), std::nullopt, *b.attn_x32_l1);
                    }
                } else if (spec_.points == "attn" && is_qsa && b.handoff.qsa_reads_l1) {
                    if (qsa_need_bf16 && spec_.x != nullptr) {
                        ttnn::to_memory_config(*spec_.x, b.attn_x_l1->memory_config(), std::nullopt, *b.attn_x_l1);
                    }
                    if (qsa_need_fp32) {
                        ttnn::to_memory_config(spec_.x32, b.attn_x32_l1->memory_config(), std::nullopt, *b.attn_x32_l1);
                    }
                } else if (
                    spec_.points == "ffn" &&
                    (b.handoff.router_reads_l1 || b.handoff.shared_expert_reads_l1 || b.handoff.moe_hot_reads_l1)) {
                    if (spec_.x != nullptr) {
                        ttnn::to_memory_config(*spec_.x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
                    }
                }
            }
        }
        if (has_post && !post_direct_l1) {
            exact_fp32_select(s.post_dram, s.scatter_post, *spec_.post, s.scatter_sc, compute_);
            env_.point(spec_.points + ".post", layer, *spec_.post, post_map());
        }
    }

private:
    struct ResolvedOutputs {
        std::optional<ttnn::Tensor> x_bf16_out = std::nullopt;
        std::optional<ttnn::Tensor> x_fp32_out = std::nullopt;
        std::optional<ttnn::Tensor> x_dram_mirror = std::nullopt;
        bool emit_bf16 = false;
        bool emit_fp32 = false;
        bool mirror_dram = false;
    };

    ResolvedOutputs resolve_outputs(int layer, bool points_on) const {
        ResolvedOutputs out;
        Buffers& b = env_.buffers;
        if (points_on || !b.attn_x_l1.has_value()) {
            out.emit_bf16 = !points_on && spec_.x != nullptr;
            out.emit_fp32 = true;
            out.x_bf16_out = out.emit_bf16 ? std::optional<ttnn::Tensor>(*spec_.x) : std::nullopt;
            out.x_fp32_out = spec_.x32;
            return out;
        }
        const bool is_drafter = !spec_.top && layer >= env_.args.num_hidden_layers;
        const bool is_qsa = is_drafter || (!spec_.top && is_qsa_layer(env_.args, layer));
        const bool qsa_need_fp32 = env_.precision.qsa || env_.precision.indexer;
        const bool qsa_need_bf16 = !env_.precision.qsa || !env_.precision.indexer;

        if (spec_.top) {
            if (spec_.x != nullptr) {
                out.emit_bf16 = true;
                out.x_bf16_out = *spec_.x;
            } else {
                out.emit_fp32 = true;
                out.x_fp32_out = spec_.x32;
            }
        } else if (spec_.points == "ffn") {
            const bool need_dram = is_drafter || !b.handoff.router_reads_l1 || !b.handoff.shared_expert_reads_l1 ||
                                   !b.handoff.moe_hot_reads_l1;
            out.emit_bf16 = true;
            out.x_bf16_out = *b.ffn_x_l1;
            if (need_dram && spec_.x != nullptr) {
                out.mirror_dram = true;
                out.x_dram_mirror = *spec_.x;
            }
        } else if (spec_.points == "attn" && !is_qsa) {
            if (!b.handoff.gdn_needs_x32) {
                out.emit_bf16 = true;
                out.x_bf16_out = *b.attn_x_l1;
                if (!b.handoff.gdn_reads_l1 && spec_.x != nullptr) {
                    out.mirror_dram = true;
                    out.x_dram_mirror = *spec_.x;
                }
            } else {
                out.emit_bf16 = true;
                out.emit_fp32 = true;
                if (b.handoff.gdn_reads_l1) {
                    out.x_bf16_out = *b.attn_x_l1;
                    out.x_fp32_out = *b.attn_x32_l1;
                } else {
                    out.x_bf16_out = spec_.x != nullptr ? std::optional<ttnn::Tensor>(*spec_.x) : std::nullopt;
                    out.x_fp32_out = spec_.x32;
                    out.emit_bf16 = out.x_bf16_out.has_value();
                }
            }
        } else if (spec_.points == "attn" && is_qsa) {
            const bool qsa_l1 = !is_drafter && b.handoff.qsa_reads_l1;
            if (qsa_need_fp32 && !qsa_need_bf16) {
                out.emit_fp32 = true;
                out.x_fp32_out = *b.attn_x32_l1;
                if (!qsa_l1) {
                    out.mirror_dram = true;
                    out.x_dram_mirror = spec_.x32;
                }
            } else if (qsa_need_bf16 && !qsa_need_fp32) {
                out.emit_bf16 = true;
                out.x_bf16_out = *b.attn_x_l1;
                if (!qsa_l1 && spec_.x != nullptr) {
                    out.mirror_dram = true;
                    out.x_dram_mirror = *spec_.x;
                }
            } else {
                out.emit_bf16 = true;
                out.emit_fp32 = true;
                if (qsa_l1) {
                    out.x_bf16_out = *b.attn_x_l1;
                    out.x_fp32_out = *b.attn_x32_l1;
                } else {
                    out.x_bf16_out = spec_.x != nullptr ? std::optional<ttnn::Tensor>(*spec_.x) : std::nullopt;
                    out.x_fp32_out = spec_.x32;
                    out.emit_bf16 = out.x_bf16_out.has_value();
                }
            }
        } else {
            out.emit_bf16 = spec_.x != nullptr;
            out.emit_fp32 = true;
            out.x_bf16_out = out.emit_bf16 ? std::optional<ttnn::Tensor>(*spec_.x) : std::nullopt;
            out.x_fp32_out = spec_.x32;
        }
        return out;
    }
    std::string down_name() const {
        return spec_.weights + (spec_.post != nullptr ? "down_inject.weight" : "input_mix_weight_down.weight");
    }

    const ttnn::Tensor& top_or_layer(int layer, const std::string& full) const {
        return spec_.top ? env_.top(full) : env_.weight(layer, full);
    }

    const ttnn::Tensor& weight(int layer, const char* name) const { return top_or_layer(layer, spec_.weights + name); }

    StageEnv& env_;
    GrReadSpec spec_;
    float eps_;
    ttnn::ComputeKernelConfig compute_;
    std::shared_ptr<FusedGrScratch> s_;
};

class FusedGrWriteAttn final : public Stage {
public:
    FusedGrWriteAttn(StageEnv& env, const Stage* share) :
        env_(env),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        compute_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)) {
        if (share != nullptr) {
            const auto* other = dynamic_cast<const FusedGrRead*>(share);
            if (other == nullptr) {
                throw std::invalid_argument(
                    "qwen4 gr: fused gr_write_attn shares the scratch of a stage that is no fused GR read");
            }
            s_ = other->scratch();
        } else {
            s_ = make_fused_gr_scratch(env);
        }
    }

    const ttnn::Tensor& xn() const { return s_->xn; }

    StageEnv& env() { return env_; }
    const StageEnv& env() const { return env_; }
    FusedGrScratch& scratch_ref() { return *s_; }

    void run(int layer) override {
        Buffers& b = env_.buffers;
        FusedGrScratch& s = *s_;
        const ttnn::Tensor& norm_w = env_.weight(layer, "mlp_hyper_connection.hc_norm.weight");
        const ttnn::Tensor& live_rows = env_.tables.tensor("live_rows");
        const bool points_on = env_.gr_points_active();
        const bool is_drafter = layer >= env_.args.num_hidden_layers;
        const bool y_l1 = !points_on && !is_drafter && b.attn_y_l1.has_value() &&
                          (is_qsa_layer(env_.args, layer) ? b.handoff.qsa_writes_l1 : b.handoff.gdn_writes_l1);
        const ttnn::Tensor& y_in = y_l1 ? *b.attn_y_l1 : b.attn_y;
        const ttnn::Tensor* post_in = &s.post_attn_l1;
        if (points_on) {
            exact_fp32_select(b.attn_post, s.gather_post, s.post_dram, s.gather_sc, compute_);
            post_in = &s.post_dram;
        }
        if (env_.gr_deferred_norm) {
            constexpr std::string_view kMlpDown = "mlp_hyper_connection.down_inject.weight";
            const ttnn::Tensor& down_w = env_.weight(layer, kMlpDown);
            const dense::MatrixPlan& down_plan = env_.dense_plan(gr_internal_name(layer, false, kMlpDown));
            const GrQ8Dispatch down_q8 = gr_q8_dispatch(env_, false, layer, kMlpDown);
            if (down_q8.weight_format == ops::WeightFormat::Q8Code) {
                ops::gr_write_norm(
                    b.streams,
                    y_in,
                    std::nullopt,
                    *post_in,
                    norm_w,
                    b.mid,
                    s.xn,
                    ops::GrWriteNormConfig{
                        .mode = ops::GrWriteNormMode::WriteNorm,
                        .eps = eps_,
                        .zero_centred = true,
                        .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
                    live_rows);
                ops::gr_down(
                    s.xn,
                    down_w,
                    s.act,
                    s.post_ffn_l1,
                    ops::GrDownConfig{
                        .emit_inject = true,
                        .fidelity = tt::tt_metal::MathFidelity::HiFi4,
                        .weight_format = down_q8.weight_format},
                    live_rows,
                    down_q8.scales);
                return;
            }
            ops::gr_site_deferred(
                b.streams,
                y_in,
                std::nullopt,
                *post_in,
                norm_w,
                down_w,
                b.mid,
                s.xn,
                s.act,
                s.post_ffn_l1,
                ops::GrSiteDeferredConfig{
                    .mode = ops::GrSiteDeferredMode::WriteNormDown,
                    .emit_inject = true,
                    .eps = eps_,
                    .zero_centred = true,
                    .fidelity = gr_plan_fidelity(down_plan),
                    .weight_format = gr_plan_format(down_plan)},
                live_rows);
            return;
        }
        ops::gr_write_norm(
            b.streams,
            y_in,
            std::nullopt,
            *post_in,
            norm_w,
            b.mid,
            s.xn,
            ops::GrWriteNormConfig{
                .mode = ops::GrWriteNormMode::WriteNorm,
                .eps = eps_,
                .zero_centred = true,
                .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
            live_rows);
    }

private:
    StageEnv& env_;
    float eps_;
    ttnn::ComputeKernelConfig compute_;
    std::shared_ptr<FusedGrScratch> s_;
};

class FusedGrWriteFfn final : public Stage {
public:
    FusedGrWriteFfn(StageEnv& env, const Stage* share) :
        env_(env),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        compute_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)) {
        if (share != nullptr) {
            const auto* other = dynamic_cast<const FusedGrRead*>(share);
            if (other == nullptr) {
                throw std::invalid_argument(
                    "qwen4 gr: fused gr_write_ffn shares the scratch of a stage that is no fused GR read");
            }
            s_ = other->scratch();
        } else {
            s_ = make_fused_gr_scratch(env);
        }
    }

    const ttnn::Tensor& xn() const { return s_->xn; }

    StageEnv& env() { return env_; }
    const StageEnv& env() const { return env_; }
    FusedGrScratch& scratch_ref() { return *s_; }

    void run(int layer) override {
        Buffers& b = env_.buffers;
        FusedGrScratch& s = *s_;
        const ttnn::Tensor& live_rows = env_.tables.tensor("live_rows");
        if (env_.gr_points_active()) {
            exact_fp32_select(b.ffn_post, s.gather_post, s.post_dram, s.gather_sc, compute_);
            ops::gr_write_norm(
                b.mid,
                b.ffn_y,
                std::nullopt,
                s.post_dram,
                std::nullopt,
                b.streams,
                std::nullopt,
                ops::GrWriteNormConfig{
                    .mode = ops::GrWriteNormMode::WriteOnly,
                    .eps = eps_,
                    .zero_centred = true,
                    .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
                live_rows);
            return;
        }
        const bool is_drafter = layer >= env_.args.num_hidden_layers;
        const ttnn::Tensor& routed_in =
            (!is_drafter && b.routed_l1.has_value() && b.handoff.routed_writes_l1) ? *b.routed_l1 : b.routed;
        const ttnn::Tensor& shared_y_in =
            (!is_drafter && b.shared_y_l1.has_value() && b.handoff.shared_y_writes_l1) ? *b.shared_y_l1 : b.shared_y;
        const int next = layer + 1;
        if (next < env_.args.num_hidden_layers && is_engram_layer(env_.args, next)) {
            ops::gr_write_norm(
                b.mid,
                routed_in,
                shared_y_in,
                s.post_ffn_l1,
                std::nullopt,
                b.streams,
                std::nullopt,
                ops::GrWriteNormConfig{
                    .mode = ops::GrWriteNormMode::WriteOnlyFfnCombine,
                    .eps = eps_,
                    .zero_centred = true,
                    .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
                live_rows);
            return;
        }
        const bool is_final = is_drafter || next == env_.args.num_hidden_layers;
        const ttnn::Tensor& norm_w = [&]() -> const ttnn::Tensor& {
            if (is_drafter) {
                return env_.top("mtp.hyper_connection_mixer.hc_norm.weight");
            }
            if (is_final) {
                return env_.top("hyper_connection_mixer.hc_norm.weight");
            }
            return env_.weight(next, "attn_hyper_connection.hc_norm.weight");
        }();
        if (env_.gr_deferred_norm) {
            const bool down_is_top = is_drafter || is_final;
            const std::string_view down_rel =
                is_drafter ? std::string_view("mtp.hyper_connection_mixer.input_mix_weight_down.weight")
                           : (is_final ? std::string_view("hyper_connection_mixer.input_mix_weight_down.weight")
                                       : std::string_view("attn_hyper_connection.down_inject.weight"));
            const ttnn::Tensor& down_w = down_is_top ? env_.top(down_rel) : env_.weight(next, down_rel);
            const dense::MatrixPlan& down_plan = env_.dense_plan(gr_internal_name(next, down_is_top, down_rel));
            const GrQ8Dispatch down_q8 = gr_q8_dispatch(env_, down_is_top, next, down_rel);
            if (down_q8.weight_format == ops::WeightFormat::Q8Code) {
                ops::gr_write_norm(
                    b.mid,
                    routed_in,
                    shared_y_in,
                    s.post_ffn_l1,
                    norm_w,
                    b.streams,
                    s.xn,
                    ops::GrWriteNormConfig{
                        .mode = ops::GrWriteNormMode::WriteNormFfnCombine,
                        .eps = eps_,
                        .zero_centred = true,
                        .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
                    live_rows);
                ops::gr_down(
                    s.xn,
                    down_w,
                    s.act,
                    is_final ? std::nullopt : std::optional<ttnn::Tensor>(s.post_attn_l1),
                    ops::GrDownConfig{
                        .emit_inject = !is_final,
                        .fidelity = tt::tt_metal::MathFidelity::HiFi4,
                        .weight_format = down_q8.weight_format},
                    live_rows,
                    down_q8.scales);
                return;
            }
            ops::gr_site_deferred(
                b.mid,
                routed_in,
                shared_y_in,
                s.post_ffn_l1,
                norm_w,
                down_w,
                b.streams,
                s.xn,
                s.act,
                is_final ? std::nullopt : std::optional<ttnn::Tensor>(s.post_attn_l1),
                ops::GrSiteDeferredConfig{
                    .mode = ops::GrSiteDeferredMode::WriteNormDownFfnCombine,
                    .emit_inject = !is_final,
                    .eps = eps_,
                    .zero_centred = true,
                    .fidelity = gr_plan_fidelity(down_plan),
                    .weight_format = gr_plan_format(down_plan)},
                live_rows);
            return;
        }
        ops::gr_write_norm(
            b.mid,
            routed_in,
            shared_y_in,
            s.post_ffn_l1,
            norm_w,
            b.streams,
            s.xn,
            ops::GrWriteNormConfig{
                .mode = ops::GrWriteNormMode::WriteNormFfnCombine,
                .eps = eps_,
                .zero_centred = true,
                .allow_half_live = !env_.live_rows_override.has_value() || *env_.live_rows_override > 4},
            live_rows);
    }

private:
    StageEnv& env_;
    float eps_;
    ttnn::ComputeKernelConfig compute_;
    std::shared_ptr<FusedGrScratch> s_;
};

// Shared scratch at chunk shape R > 32 under gr_fused (single-call multi-row gr_down + gr_up_mix).
struct FusedChunkGrScratch {
    ttnn::Tensor xn;            // [1, 1, R, 8192] FP32 TILE, DRAM interleaved
    ttnn::Tensor act;           // [1, 1, R, 256] FP32 TILE, DRAM interleaved
    ttnn::Tensor post_all;      // [1, 1, R, 32] FP32 TILE, DRAM interleaved
    ttnn::Tensor scatter_post;  // [1, 1, 32, 128] BF16 TILE, DRAM interleaved
    ExactSelectScratch scatter_sc;
};

class FusedChunkGrRead final : public Stage {
public:
    FusedChunkGrRead(StageEnv& env, GrReadSpec spec) :
        env_(env),
        spec_(std::move(spec)),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        group_(static_cast<std::uint32_t>(env.args.hidden_size)),
        compute_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)) {
        if (env.R <= 0 || env.R % 32 != 0) {
            throw std::invalid_argument("qwen4 gr: fused chunk read requires R > 0 divisible by 32");
        }
        if (spec_.share != nullptr) {
            const auto* other = dynamic_cast<const FusedChunkGrRead*>(spec_.share);
            if (other == nullptr) {
                throw std::invalid_argument(
                    "qwen4 gr: a fused chunk read shares the scratch of a stage that is no fused chunk GR read");
            }
            s_ = other->s_;
        } else {
            const auto streams = static_cast<std::uint32_t>(env.args.hc_count * env.args.hidden_size);
            const auto lowrank = static_cast<std::uint32_t>(env.args.hc_lowrank);
            s_ = std::make_shared<FusedChunkGrScratch>(FusedChunkGrScratch{
                .xn = zeros(env, static_cast<int>(streams), ttnn::DataType::FLOAT32),
                .act = zeros(env, static_cast<int>(lowrank), ttnn::DataType::FLOAT32),
                .post_all = zeros(env, 32, ttnn::DataType::FLOAT32),
                .scatter_post = make_scatter_post(env),
                .scatter_sc = make_exact_select_scratch(
                    env, static_cast<std::uint32_t>(env.R), 32U, static_cast<std::uint32_t>(kInjectWidth))});
        }
    }

    const ttnn::Tensor& xn() const { return s_->xn; }

    void run(int layer) override {
        FusedChunkGrScratch& s = *s_;
        const std::string dn = down_name();
        const std::string un = spec_.weights + "input_mix_weight_up.weight";
        const GrQ8Dispatch down_q8 = gr_q8_dispatch(env_, spec_.top, layer, dn);
        const GrQ8Dispatch up_q8 = gr_q8_dispatch(env_, spec_.top, layer, un);
        const ttnn::Tensor& norm_w = weight(layer, "hc_norm.weight");
        const ttnn::Tensor& down_w = top_or_layer(layer, dn);
        const ttnn::Tensor& up_w = top_or_layer(layer, un);
        const bool has_post = spec_.post != nullptr;
        const bool points_on = env_.gr_points_active();

        const dense::MatrixPlan& down_plan = env_.dense_plan(gr_internal_name(layer, spec_.top, down_name()));
        const dense::MatrixPlan& up_plan =
            env_.dense_plan(gr_internal_name(layer, spec_.top, spec_.weights + "input_mix_weight_up.weight"));

        ops::block_norm(spec_.in, norm_w, eps_, s.xn, group_, true);
        ops::gr_down(
            s.xn,
            down_w,
            s.act,
            has_post ? std::optional<ttnn::Tensor>(s.post_all) : std::nullopt,
            ops::GrDownConfig{
                .emit_inject = has_post,
                .fidelity = gr_plan_fidelity(down_plan),
                .weight_format = gr_plan_format(down_plan)},
            std::nullopt,
            down_q8.scales);

        // Emit BF16+FP32 directly when point capture/override is off; keep FP32 -> point -> typecast when active.
        const bool fuse_bf16 = !points_on && spec_.x != nullptr;
        ops::gr_up_mix(
            s.act,
            s.xn,
            up_w,
            fuse_bf16 ? std::optional<ttnn::Tensor>(*spec_.x) : std::nullopt,
            spec_.x32,
            std::nullopt,
            ops::GrUpMixConfig{
                .emit_bf16 = fuse_bf16,
                .emit_fp32 = true,
                .mirror_dram = false,
                .fidelity = gr_plan_fidelity(up_plan),
                .weight_format = gr_plan_format(up_plan)},
            std::nullopt,
            up_q8.scales);

        if (points_on) {
            env_.point(spec_.points + ".x", layer, spec_.x32);
            if (spec_.x != nullptr) {
                ttnn::typecast(spec_.x32, ttnn::DataType::BFLOAT16, std::nullopt, *spec_.x);
            }
        }
        if (has_post) {
            exact_fp32_select(s.post_all, s.scatter_post, *spec_.post, s.scatter_sc, compute_);
            env_.point(spec_.points + ".post", layer, *spec_.post, post_map());
        }
    }

private:
    std::string down_name() const {
        return spec_.weights + (spec_.post != nullptr ? "down_inject.weight" : "input_mix_weight_down.weight");
    }

    const ttnn::Tensor& top_or_layer(int layer, const std::string& full) const {
        return spec_.top ? env_.top(full) : env_.weight(layer, full);
    }

    const ttnn::Tensor& weight(int layer, const char* name) const { return top_or_layer(layer, spec_.weights + name); }

    StageEnv& env_;
    GrReadSpec spec_;
    float eps_;
    std::uint32_t group_;
    ttnn::ComputeKernelConfig compute_;
    std::shared_ptr<FusedChunkGrScratch> s_;
};

const ttnn::Tensor* fused_chunk_gr_xn(const Stage* stage) {
    const auto* fused = dynamic_cast<const FusedChunkGrRead*>(stage);
    return fused != nullptr ? &fused->xn() : nullptr;
}

}  // namespace

const dense::PointMap* post_map() {
    static const dense::PointMap map{
        .golden_width = kStreams, .to_golden = {}, .from_golden = {}, .column_pitch = dense::kColumnPitch};
    return &map;
}

std::unique_ptr<Stage> make_gr_read(StageEnv& env, GrReadSpec spec) {
    if (env.gr_fused) {
        if (env.R == 32) {
            return std::make_unique<FusedGrRead>(env, std::move(spec));
        }
        return std::make_unique<FusedChunkGrRead>(env, std::move(spec));
    }
    return std::make_unique<GrRead>(env, std::move(spec));
}

std::unique_ptr<Stage> make_gr_read(StageEnv& env, Sublayer sublayer, const Stage* share) {
    Buffers& b = env.buffers;
    const bool attn = sublayer == Sublayer::attn;
    return make_gr_read(
        env,
        GrReadSpec{
            .points = attn ? "attn" : "ffn",
            .weights = attn ? "attn_hyper_connection." : "mlp_hyper_connection.",
            .top = false,
            .in = attn ? b.streams : b.mid,
            .x = attn ? &b.attn_x : &b.ffn_x,
            .x32 = attn ? b.attn_x32 : b.ffn_x32,
            .post = attn ? &b.attn_post : &b.ffn_post,
            .share = share,
            .fused_norm = attn ? FusedNorm::SkipAfterFfnWrite : FusedNorm::Skip,
            .post_to_l1 = true,
            .post_slot = attn ? PostSlot::attn : PostSlot::ffn});
}

std::unique_ptr<Stage> make_gr_write(StageEnv& env, Sublayer sublayer, const Stage* share) {
    Buffers& b = env.buffers;
    if (sublayer == Sublayer::attn) {
        if (env.gr_fused && env.R == 32) {
            return std::make_unique<FusedGrWriteAttn>(env, share);
        }
        return std::make_unique<GrWrite>(env, b.attn_y, b.streams, b.attn_post, b.mid);
    }
    if (env.gr_fused && env.R == 32) {
        return std::make_unique<FusedGrWriteFfn>(env, share);
    }
    return std::make_unique<GrWrite>(env, b.ffn_y, b.mid, b.ffn_post, b.streams);
}

bool can_run_fused_gr_write_attn_read_ffn(const Stage& gr_write_attn, const Stage& gr_read_ffn, int layer) {
    const auto* wa = dynamic_cast<const FusedGrWriteAttn*>(&gr_write_attn);
    const auto* rf = dynamic_cast<const FusedGrRead*>(&gr_read_ffn);
    return wa != nullptr && rf != nullptr && rf->can_run_fused_with_write(layer);
}

bool can_run_fused_gr_write_ffn_read_next(const Stage& gr_write_ffn, const Stage& gr_read_next, int prev_layer) {
    const auto* wf = dynamic_cast<const FusedGrWriteFfn*>(&gr_write_ffn);
    const auto* rn = dynamic_cast<const FusedGrRead*>(&gr_read_next);
    if (wf == nullptr || rn == nullptr) {
        return false;
    }
    const StageEnv& env = wf->env();
    const bool is_drafter = prev_layer >= env.args.num_hidden_layers;
    const int next = prev_layer + 1;
    if (!is_drafter && next < env.args.num_hidden_layers && is_engram_layer(env.args, next)) {
        return false;
    }
    const bool is_final = rn->is_top() || is_drafter || next == env.args.num_hidden_layers;
    return rn->can_run_fused_with_write(is_final ? kTopLayer : next);
}

bool try_run_fused_gr_write_attn_read_ffn(
    Stage& gr_write_attn, Stage& gr_read_ffn, int layer, bool residual_in_l1, bool residual_out_l1) {
    auto* wa = dynamic_cast<FusedGrWriteAttn*>(&gr_write_attn);
    auto* rf = dynamic_cast<FusedGrRead*>(&gr_read_ffn);
    if (wa == nullptr || rf == nullptr) {
        return false;
    }
    StageEnv& env = wa->env();
    if (!env.gr_fused || env.R != 32 || env.gr_deferred_norm || env.gr_points_active()) {
        return false;
    }
    Buffers& b = env.buffers;
    FusedGrScratch& s = wa->scratch_ref();
    const bool is_drafter = layer >= env.args.num_hidden_layers;
    const bool y_l1 = !is_drafter && b.attn_y_l1.has_value() &&
                      (is_qsa_layer(env.args, layer) ? b.handoff.qsa_writes_l1 : b.handoff.gdn_writes_l1);
    const ttnn::Tensor& y_in = y_l1 ? *b.attn_y_l1 : b.attn_y;
    const ttnn::Tensor& res_in = residual_in_l1 ? s.streams_l1_64c : b.streams;
    const ttnn::Tensor& res_out = residual_out_l1 ? s.mid_l1_64c : b.mid;
    const ttnn::Tensor& norm_w = env.weight(layer, "mlp_hyper_connection.hc_norm.weight");
    return rf->run_fused_with_write(
        layer, ops::GrReadWriteMode::WriteNorm, res_in, y_in, std::nullopt, s.post_attn_l1, norm_w, res_out);
}

bool try_run_fused_gr_write_ffn_read_next(
    Stage& gr_write_ffn, Stage& gr_read_next, int prev_layer, bool residual_in_l1, bool residual_out_l1) {
    auto* wf = dynamic_cast<FusedGrWriteFfn*>(&gr_write_ffn);
    auto* rn = dynamic_cast<FusedGrRead*>(&gr_read_next);
    if (wf == nullptr || rn == nullptr) {
        return false;
    }
    StageEnv& env = wf->env();
    if (!env.gr_fused || env.R != 32 || env.gr_deferred_norm || env.gr_points_active()) {
        return false;
    }
    const bool is_drafter = prev_layer >= env.args.num_hidden_layers;
    const int next = prev_layer + 1;
    if (!is_drafter && next < env.args.num_hidden_layers && is_engram_layer(env.args, next)) {
        return false;
    }
    Buffers& b = env.buffers;
    FusedGrScratch& s = wf->scratch_ref();
    const ttnn::Tensor& routed_in =
        (!is_drafter && b.routed_l1.has_value() && b.handoff.routed_writes_l1) ? *b.routed_l1 : b.routed;
    const ttnn::Tensor& shared_y_in =
        (!is_drafter && b.shared_y_l1.has_value() && b.handoff.shared_y_writes_l1) ? *b.shared_y_l1 : b.shared_y;
    const bool is_final = rn->is_top() || is_drafter || next == env.args.num_hidden_layers;
    const ttnn::Tensor& norm_w = [&]() -> const ttnn::Tensor& {
        if (is_drafter) {
            return env.top("mtp.hyper_connection_mixer.hc_norm.weight");
        }
        if (is_final) {
            return env.top("hyper_connection_mixer.hc_norm.weight");
        }
        return env.weight(next, "attn_hyper_connection.hc_norm.weight");
    }();
    const ttnn::Tensor& res_in = residual_in_l1 ? s.mid_l1_64c : b.mid;
    const ttnn::Tensor& res_out = residual_out_l1 ? s.streams_l1_64c : b.streams;
    return rn->run_fused_with_write(
        is_final ? kTopLayer : next,
        ops::GrReadWriteMode::WriteNormFfnCombine,
        res_in,
        routed_in,
        shared_y_in,
        s.post_ffn_l1,
        norm_w,
        res_out);
}

}  // namespace ttiom::models::qwen4
