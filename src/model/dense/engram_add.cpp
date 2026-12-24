// SPDX-License-Identifier: Apache-2.0

#include "model/dense/engram_add.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>

#include "dense/tensor_helpers.hpp"
#include "model/dense/engram_history.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/engram_add.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kGroup = kWidth;            // a stream's columns: the norms' group, the gate's sum
constexpr std::uint32_t kWide = kStreams * kWidth;  // 8,192
constexpr int kTaps = 4;                            // ple_conv_kernel_size
constexpr int kDilation = 3;                        // HF's conv dilation: tap k reads n[p − 9 + 3k]
constexpr float kClamp = 1e-6f;                     // HF's max(|gate|, 1e-6)
constexpr std::uint32_t kRowsWidth = kWidth;        // the staged rows: 16 rows of 128 values

std::string tap_name(int j) { return "engram.tap" + std::to_string(j); }
std::string tap_history_name(int j) { return tap_name(j) + ".history"; }
constexpr const char* kHistoryWrite = "engram.history";

ttnn::Tensor zeros(StageEnv& env, const ttnn::Shape& shape, ttnn::Layout layout = ttnn::Layout::TILE) {
    return ttnn::zeros(shape, ttnn::DataType::FLOAT32, layout, std::ref(env.device), tt::tt_metal::MemoryConfig{});
}

ttnn::Tensor rows_of(StageEnv& env, std::uint32_t width, ttnn::Layout layout = ttnn::Layout::TILE) {
    return zeros(env, ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), width}), layout);
}

class UnloadedEngram final : public EngramStage {
public:
    void run(int layer, const ttnn::Tensor&) override {
        throw std::logic_error(
            "qwen4 engram: rows for layer " + std::to_string(layer) +
            " but the recipe loaded no Engram (Context::engram_layers empty)");
    }
};

class EngramAdd final : public EngramStage {
public:
    EngramAdd(StageEnv& env, EngramHistory& history) :
        env_(env), history_(history), eps_(static_cast<float>(env.args.rms_norm_eps)), fused_(env.engram_fused) {
        const auto R = static_cast<std::uint32_t>(env.R);
        if (env.args.hc_count != kStreams || env.args.ple_embed_dim != kWidth ||
            env.args.ple_conv_kernel_size != kTaps || R % 32 != 0) {
            throw std::invalid_argument("qwen4 engram: a model other than 4 streams of 2,048, kernel 4, or R % 32");
        }
        if (fused_) {
            kv_mm_.emplace(
                env,
                "ple.kv_proj.weight",
                env.first_loaded("ple.kv_proj.weight", env.args.engram_layers),
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::BFLOAT16);
            kv_out_ = rows_of(env, kWide + kWidth);
            if (R > 32U) {
                X_ = rows_of(env, kWide);
                value_ = rows_of(env, kWidth);
            }
        } else {
            // One fidelity for either Device Pack dtype of key_proj and value_proj (bfp8_b, or bf16 under
            // --dense-bf16): the stage names neither.
            key_mm_.emplace(
                env,
                "ple.key_proj.weight",
                env.first_loaded("ple.key_proj.weight", env.args.engram_layers),
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::BFLOAT16);
            value_mm_.emplace(
                env,
                "ple.value_proj.weight",
                env.first_loaded("ple.value_proj.weight", env.args.engram_layers),
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::BFLOAT16);
            ensure_unfused_scratch();
        }
        for (int j = 1; j < kTaps; ++j) {
            env.tables.add(tap_name(j), {R});
            env.tables.add(tap_history_name(j), {static_cast<std::uint32_t>(history.slots() * history.sets())});
        }
        env.tables.add(kHistoryWrite, {R});
    }

    void run(int layer, const ttnn::Tensor& rows) override {
        const auto R = static_cast<std::uint32_t>(env_.R);
        if (rows.logical_shape() != ttnn::Shape({1, 1, R, kRowsWidth}) || rows.dtype() != ttnn::DataType::BFLOAT16 ||
            rows.layout() != ttnn::Layout::ROW_MAJOR) {
            throw std::logic_error(
                "qwen4 engram: layer " + std::to_string(layer) + "'s rows are not [1,1," + std::to_string(R) + "," +
                std::to_string(kRowsWidth) + "] bf16 ROW_MAJOR");
        }
        ttnn::Tensor& streams = env_.buffers.streams;
        StepTables& tables = env_.tables;

        if (fused_) {
            {
                const ttnn::Tensor x = ttnn::tilize_with_zero_padding(rows);
                kv_mm_->run(layer, x, env_.weight(layer, "ple.kv_proj.weight"), kv_out_);
            }
            if (!want_unfused_points()) {
                ttnn::Tensor key;
                ttnn::Tensor val;
                if (R == 32U) {
                    key = dense::page_view(kv_out_, ttnn::Shape({1, 1, R, kWide}), 0U);
                    val = dense::page_view(kv_out_, ttnn::Shape({1, 1, R, kWidth}), kWide / 32U);
                } else {
                    slice_kv(R);
                    key = X_;
                    val = value_;
                }
                const ops::EngramAddTables et{
                    .tap = {tables.tensor(tap_name(1)), tables.tensor(tap_name(2)), tables.tensor(tap_name(3))},
                    .hist =
                        {tables.tensor(tap_history_name(1)),
                         tables.tensor(tap_history_name(2)),
                         tables.tensor(tap_history_name(3))},
                    .write = tables.tensor(kHistoryWrite)};
                const std::optional<ttnn::Tensor> live_rows =
                    (R == 32U) ? std::optional<ttnn::Tensor>(tables.tensor("live_rows")) : std::nullopt;
                ops::engram_add(
                    key,
                    val,
                    streams,
                    env_.weight(layer, "ple.norm_key.weight"),
                    env_.weight(layer, "ple.norm_query.weight"),
                    env_.weight(layer, "ple.norm_conv.weight"),
                    env_.weight(layer, "ple.conv1d.weight"),
                    history_.tensor(),
                    et,
                    ops::EngramAddConfig{.eps = eps_, .zero_centred = true},
                    live_rows);
                return;
            }
            ensure_unfused_scratch();
            if (R == 32U) {
                ttnn::copy(dense::page_view(kv_out_, ttnn::Shape({1, 1, R, kWide}), 0U), X_);
                ttnn::copy(dense::page_view(kv_out_, ttnn::Shape({1, 1, R, kWidth}), kWide / 32U), value_);
            } else {
                slice_kv(R);
            }
            run_unfused_post_proj(layer, streams, tables);
            return;
        }

        // Unfused fallback (qwen4.engram_fused=false): separate key/value projections + composite chain.
        {
            const ttnn::Tensor x = ttnn::tilize_with_zero_padding(rows);
            key_mm_->run(layer, x, env_.weight(layer, "ple.key_proj.weight"), X_);
            value_mm_->run(layer, x, env_.weight(layer, "ple.value_proj.weight"), value_);
        }
        run_unfused_post_proj(layer, streams, tables);
    }

    void tables(const dense::Step& step, int chunk, StepTables& t) override {
        const EngramTables et = engram_tables(step, env_.R, history_.sets(), history_.slots());
        for (int j = 1; j < kTaps; ++j) {
            std::vector<std::uint32_t>& tap = t.host(tap_name(j), chunk);
            std::vector<std::uint32_t>& hist = t.host(tap_history_name(j), chunk);
            std::copy(
                et.tap[static_cast<std::size_t>(j - 1)].begin(),
                et.tap[static_cast<std::size_t>(j - 1)].end(),
                tap.begin());
            std::copy(
                et.hist[static_cast<std::size_t>(j - 1)].begin(),
                et.hist[static_cast<std::size_t>(j - 1)].end(),
                hist.begin());
        }
        std::vector<std::uint32_t>& write = t.host(kHistoryWrite, chunk);
        std::copy(et.write.begin(), et.write.end(), write.begin());
    }

private:
    bool want_unfused_points() const {
        const dense::PointSink* p = env_.shape.points;
        if (p == nullptr || p->preserves_fused_path()) {
            return false;
        }
        return p->wants("engram.key") || p->wants("engram.query") || p->wants("engram.value") ||
               p->wants("engram.gated") || p->wants("engram.conv_in") || p->wants("engram.out");
    }

    void ensure_unfused_scratch() {
        if (unfused_scratch_ready_) {
            return;
        }
        const auto R = static_cast<std::uint32_t>(env_.R);
        if (!fused_ || R == 32U) {
            X_ = rows_of(env_, kWide);
            value_ = rows_of(env_, kWidth);
        }
        A_ = rows_of(env_, kWide);
        C_ = rows_of(env_, kWide);
        tap_ = rows_of(env_, kWide, ttnn::Layout::ROW_MAJOR);
        gate_ = zeros(env_, ttnn::Shape({R / 32, kStreams, 32, 1}));
        for (const int L : env_.args.engram_layers) {
            if (env_.options.layers &&
                std::find(env_.options.layers->begin(), env_.options.layers->end(), L) == env_.options.layers->end()) {
                continue;  // not loaded: run's weight lookup names the layer
            }
            conv_.emplace(L, conv_rows(env_, L));
        }
        unfused_scratch_ready_ = true;
    }

    void slice_kv(std::uint32_t R) {
        (void)ttnn::slice(
            kv_out_,
            std::array<std::uint32_t, 4>{0, 0, 0, 0},
            std::array<std::uint32_t, 4>{1, 1, R, kWide},
            std::array<std::uint32_t, 4>{1, 1, 1, 1},
            std::nullopt,
            X_);
        (void)ttnn::slice(
            kv_out_,
            std::array<std::uint32_t, 4>{0, 0, 0, kWide},
            std::array<std::uint32_t, 4>{1, 1, R, kWide + kWidth},
            std::array<std::uint32_t, 4>{1, 1, 1, 1},
            std::nullopt,
            value_);
    }

    void run_unfused_post_proj(int layer, ttnn::Tensor& streams, StepTables& tables) {
        const auto R = static_cast<std::uint32_t>(env_.R);
        const std::string w = "ple.";
        const auto conv = conv_.find(layer);
        if (conv == conv_.end()) {
            (void)env_.weight(layer, w + "conv1d.weight");  // throws, naming the layer
            throw std::logic_error("qwen4 engram: no conv weights of layer " + std::to_string(layer));
        }
        env_.point("engram.value", layer, value_);
        ops::block_norm(X_, env_.weight(layer, w + "norm_key.weight"), eps_, A_, kGroup, true);
        env_.point("engram.key", layer, A_);
        ops::block_norm(streams, env_.weight(layer, w + "norm_query.weight"), eps_, X_, kGroup, true);
        env_.point("engram.query", layer, X_);

        // The gate per (row, stream): d = Σ_2048 key·query / √2048, sigmoid(sign(d) · √max(|d|, 1e-6)). Viewed as
        // [R/32, 4, 32, 2048] (tile row, stream), the streams are dim 1. The sums are the column sums of the
        // transpose: tt-metal's fp32 SFPU row SUM adds a tile's row groups in different trees, so a row's bits would
        // depend on its row in the tile; the column SUM runs one sequence in every lane.
        mul(A_, X_, A_);
        const ttnn::Shape four({R / 32, kStreams, 32, kGroup});
        {
            const ttnn::Tensor d =
                ttnn::transpose(ttnn::sum(ttnn::transpose(dense::page_view(A_, four), -2, -1), -2, true), -2, -1);
            ttnn::multiply(d, 1.0f / std::sqrt(static_cast<float>(kGroup)), std::nullopt, std::nullopt, gate_);
            ttnn::abs(gate_, std::nullopt, d);
            ttnn::relu_min(d, kClamp, std::nullopt, d);
            ttnn::sqrt(d, false, std::nullopt, d);
            ttnn::sign(gate_, std::nullopt, gate_);  // sign(0) = 0: sigmoid(0) at d = 0, as HF
            mul(gate_, d, gate_);
            ttnn::sigmoid(
                gate_,
                static_cast<int>(ttnn::operations::unary::VecMode::RC),
                ttnn::operations::unary::SigmoidMode::ACCURATE,
                std::nullopt,
                gate_);
        }
        // gated = value (broadcast over the streams) · gate (broadcast over the columns).
        mul(dense::page_view(value_, ttnn::Shape({R / 32, 1, 32, kGroup})), gate_, dense::page_view(X_, four));
        env_.point("engram.gated", layer, X_);
        ops::block_norm(X_, env_.weight(layer, w + "norm_conv.weight"), eps_, A_, kGroup, true);
        env_.point("engram.conv_in", layer, A_);

        // conv = Σ_k w_k ⊙ n[p − 9 + 3k]: k = 3 is the row itself; tap j = 3 − k is the row 3j positions back, from
        // this step's rows or the Session's history (write_rows scatters both into tap_, per the step tables). The
        // history is read before this step's rows are written into it.
        const std::array<ttnn::Tensor, kTaps>& cw = conv->second;
        const ttnn::Tensor n = ttnn::untilize(A_);
        mul(A_, cw[kTaps - 1], C_);
        for (int j = 1; j < kTaps; ++j) {
            ops::write_rows(n, tables.tensor(tap_name(j)), tap_, 0);
            ops::write_rows(history_.tensor(), tables.tensor(tap_history_name(j)), tap_, 0);
            const ttnn::Tensor t = ttnn::tilize_with_zero_padding(tap_);
            mul(t, cw[static_cast<std::size_t>(kTaps - 1 - j)], t);
            add(C_, t, C_);
        }
        ops::write_rows(n, tables.tensor(kHistoryWrite), history_.tensor(), 0);
        ttnn::silu(C_, std::nullopt, C_);
        add(X_, C_, C_);
        env_.point("engram.out", layer, C_);
        add(streams, C_, streams);
    }

    // conv1d [4, 8192] bf16 (row k = tap k) as four [1,1,1,8192] fp32 rows, read once here (bf16 widens exactly).
    static std::array<ttnn::Tensor, kTaps> conv_rows(StageEnv& env, int layer) {
        const ttnn::Tensor& w = env.weight(layer, "ple.conv1d.weight");
        const std::vector<bfloat16> v = w.to_vector<bfloat16>();
        if (v.size() != std::size_t{kTaps} * kWide) {
            throw std::invalid_argument(
                "qwen4 engram: layers." + std::to_string(layer) + ".ple.conv1d.weight has " + std::to_string(v.size()) +
                " values, not 4 × 8,192");
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, 1, kWide}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        std::array<ttnn::Tensor, kTaps> out;
        for (std::size_t k = 0; k < kTaps; ++k) {
            std::vector<float> row(kWide);
            for (std::size_t c = 0; c < kWide; ++c) {
                row[c] = static_cast<float>(v[(k * kWide) + c]);
            }
            out[k] = ttnn::Tensor::from_vector(std::move(row), spec, &env.device);
        }
        return out;
    }

    StageEnv& env_;
    EngramHistory& history_;
    float eps_;
    bool fused_;
    std::optional<WeightMatmul> kv_mm_, key_mm_, value_mm_;
    ttnn::Tensor kv_out_;
    // fp32 TILE [1,1,R,8192] unless said: X key, then query, then gated; A key's norm, then key·query, then n; C the
    // conv, then the output; value [R, 2048]; tap_ [R, 8192] ROW_MAJOR, a tap's rows; gate_ [R/32, 4, 32, 1].
    ttnn::Tensor X_, A_, C_, value_, tap_, gate_;
    bool unfused_scratch_ready_ = false;
    std::map<int, std::array<ttnn::Tensor, kTaps>> conv_;  // by Engram layer
};

}  // namespace

std::unique_ptr<EngramStage> make_engram_add(StageEnv& env) {
    auto* history = dynamic_cast<EngramHistory*>(env.state.engram.get());
    if (history == nullptr) {
        return std::make_unique<UnloadedEngram>();
    }
    return std::make_unique<EngramAdd>(env, *history);
}

}  // namespace ttiom::models::qwen4
