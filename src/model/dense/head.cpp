// SPDX-License-Identifier: Apache-2.0

#include "model/dense/head.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/head_readback.hpp"
#include "dense/tensor_helpers.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gr.hpp"
#include "ttiom/ops/head_topk.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_read.hpp"
#include "ttiom/ops/tile_row_write.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kHeadRows = dense::HeadReadback::kRows;
constexpr const char* kHeadWeight = "lm_head.weight";

ttnn::Tensor zeros(StageEnv& env, std::uint32_t rows, int width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

// Rows [0, n) of the 32-row path to themselves, the others skipped: n = 1 is a chunk's head row table, n = a step's
// valid rows the fill of logits_rm.
ttnn::Tensor row_table(StageEnv& env, int n) {
    std::vector<std::uint32_t> rows(kHeadRows, ops::skip_row);
    for (int r = 0; r < n; ++r) {
        rows[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(r);
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({kHeadRows}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(rows), spec, &env.device);
}

tt::tt_metal::MathFidelity to_tt_fidelity(dense::Fidelity f) {
    switch (f) {
        case dense::Fidelity::HiFi4: return tt::tt_metal::MathFidelity::HiFi4;
        case dense::Fidelity::HiFi2: return tt::tt_metal::MathFidelity::HiFi2;
        case dense::Fidelity::LoFi: return tt::tt_metal::MathFidelity::LoFi;
    }
    throw std::invalid_argument("qwen4 head: unknown fidelity");
}

ops::WeightFormat to_head_weight_format(dense::LogicalFormat logical) {
    switch (logical) {
        case dense::LogicalFormat::Bf16: return ops::WeightFormat::Bf16;
        case dense::LogicalFormat::Bfp8B: return ops::WeightFormat::Bfp8B;
        case dense::LogicalFormat::Bfp4B: return ops::WeightFormat::Bfp4B;
        case dense::LogicalFormat::Q8Code: return ops::WeightFormat::Q8Code;
        case dense::LogicalFormat::Fp32:
            throw std::invalid_argument("qwen4 head: FP32 lm_head.weight is not supported");
    }
    throw std::invalid_argument("qwen4 head: unknown logical format");
}

dense::ds::Linear head_matmul(StageEnv& env, const ttnn::Tensor& chunk, const dense::MatrixPlan& plan) {
    const auto table = dram_sharded_table(plan.storage);
    return dense::ds::Linear::of(env.device, table, kHeadWeight, chunk, kHeadRows, to_tt_fidelity(plan.fidelity));
}

std::uint32_t head_chunk_tiles(const dense::MatrixPlan& plan, const std::optional<dense::ds::Linear>& matmul) {
    if (plan.logical == dense::LogicalFormat::Q8Code) {
        if (plan.layout.kind != dense::LayoutKind::BankOrder || plan.layout.chunk_tiles == 0U ||
            plan.fidelity != dense::Fidelity::HiFi4 || plan.storage != ttnn::DataType::BFLOAT8_B) {
            throw std::invalid_argument("qwen4 head: Q8Code lm_head.weight requires BankOrder BFLOAT8_B HiFi4");
        }
        return plan.layout.chunk_tiles;
    }
    return matmul->plan().chunk_tiles;
}

class Head final : public dense::HeadStage {
public:
    explicit Head(StageEnv& env) :
        env_(env),
        chunked_(env.R != kHeadRows),
        vocab_(static_cast<std::size_t>(env.args.vocab_size)),
        head_x_(zeros(env, kHeadRows, env.args.hidden_size, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)),
        chunks_(env.top_chunks(kHeadWeight)),
        is_q8_(env.dense_plan(kHeadWeight).logical == dense::LogicalFormat::Q8Code),
        head_format_(to_head_weight_format(env.dense_plan(kHeadWeight).logical)),
        head_layout_(is_q8_ ? ops::HeadTopkWeightLayout::BankLocalNMajor : ops::HeadTopkWeightLayout::DsKMajor),
        head_fidelity_(to_tt_fidelity(env.dense_plan(kHeadWeight).fidelity)),
        scale_chunks_(is_q8_ ? env.top_scale_chunks(kHeadWeight) : std::span<const ttnn::Tensor>{}),
        matmul_(
            is_q8_ ? std::nullopt
                   : std::optional<dense::ds::Linear>(head_matmul(env, chunks_.front(), env.dense_plan(kHeadWeight)))),
        chunk_tiles_(head_chunk_tiles(env.dense_plan(kHeadWeight), matmul_)),
        drafter_chunks_(
            (chunked_ || env.options.drafter == nullptr)
                ? chunks_.size()
                : drafter_head_chunks(
                      env.options.drafter_head_vocab, chunks_.size(), static_cast<std::size_t>(chunk_tiles_) * 32)),
        drafter_vocab_(
            drafter_chunks_ == chunks_.size()
                ? vocab_
                : std::min(vocab_, drafter_chunks_ * static_cast<std::size_t>(chunk_tiles_) * 32)),
        logits_(logits_tensor(env, chunk_tiles_, chunks_.size())),
        vocab_view_(
            dense::page_view(logits_, ttnn::Shape({1, 1, kHeadRows, static_cast<std::uint32_t>(env.args.vocab_size)}))),
        drafter_vocab_view_(
            drafter_chunks_ < chunks_.size()
                ? dense::page_view(logits_, ttnn::Shape({1, 1, kHeadRows, static_cast<std::uint32_t>(drafter_vocab_)}))
                : ttnn::Tensor()),
        logits_rm_(
            chunked_ ? ttnn::Tensor()
                     : zeros(env, kHeadRows, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        drafter_logits_rm_(
            drafter_chunks_ < chunks_.size() ? zeros(
                                                   env,
                                                   kHeadRows,
                                                   static_cast<int>(drafter_vocab_),
                                                   ttnn::DataType::FLOAT32,
                                                   ttnn::Layout::ROW_MAJOR)
                                             : ttnn::Tensor()),
        head_logits_(
            (chunked_ || env.options.drafter != nullptr)
                ? zeros(env, 1, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)
                : ttnn::Tensor()),
        argmax_out_(
            (chunked_ || env.options.drafter != nullptr)
                ? zeros(env, 1, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR)
                : ttnn::Tensor()),
        argmax_rows_(
            (!chunked_ && env.options.drafter != nullptr)
                ? zeros(env, kHeadRows, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR)
                : ttnn::Tensor()),
        records_(
            chunked_ ? ttnn::Tensor()
                     : zeros(
                           env,
                           kHeadRows,
                           static_cast<int>(dense::kHeadRecordWords),
                           ttnn::DataType::UINT32,
                           ttnn::Layout::ROW_MAJOR)),
        readback_(
            env.shape,
            vocab_,
            chunked_ ? head_logits_ : logits_rm_,
            chunked_ ? &argmax_out_ : nullptr,
            chunked_ ? nullptr : &records_),
        head_x_host_(
            (!chunked_ && !env.host_head_bf16.empty())
                ? static_cast<std::size_t>(kHeadRows) * static_cast<std::size_t>(env.args.hidden_size)
                : 0),
        x_row_fp32_((!chunked_ && !env.host_head_bf16.empty()) ? static_cast<std::size_t>(env.args.hidden_size) : 0) {
        // The chunks' outputs are page views of logits_ (chunk c at tile column c · chunk, the padding last), so the
        // vocabulary is its first pages: no slice, no concat.
        if (is_q8_) {
            if (scale_chunks_.size() != chunks_.size()) {
                throw std::invalid_argument("qwen4 head: Q8Code scale chunk count does not match code chunks");
            }
            const dense::MatrixPlan& plan = env.dense_plan(kHeadWeight);
            const auto dev_info = ops::dense_stream_device_info(env.device);
            ops::Q8CodeMatmulConfig check_cfg;
            check_cfg.m_live = kHeadRows;
            check_cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            (void)ops::plan_q8_code_matmul(
                plan.rows, chunk_tiles_ * 32U, dev_info, check_cfg, ttnn::DataType::BFLOAT16, ttnn::DataType::FLOAT32);
        }
        const std::uint32_t chunk = chunk_tiles_ * 32;
        outs_.reserve(chunks_.size());
        for (std::size_t c = 0; c < chunks_.size(); ++c) {
            outs_.push_back(dense::page_view(logits_, ttnn::Shape({1, 1, kHeadRows, chunk}), c * chunk_tiles_));
        }
        if (chunked_) {
            rows_.push_back(row_table(env, 1));
        } else {
            for (int n = 1; n <= kHeadRows; ++n) {
                rows_.push_back(row_table(env, n));
            }
        }
    }

    ttnn::Tensor* input() override { return chunked_ ? nullptr : &head_x_; }

    void run(int layer) override {
        Buffers& b = env_.buffers;
        filled_step_.reset();
        logits_step_.reset();
        head_x_read_step_.reset();
        if (chunked_) {
            // The chunk's last valid row into row 0; rows 1-31 stay zero from the allocation.
            const ttnn::Tensor& head_row = env_.tables.tensor("head_row");
            ops::write_tile_rows(ttnn::untilize(b.attn_x), head_row, head_x_);
            run_chunks(head_x_, chunks_.size());
            point("logits", layer, vocab_view_, 1);
            ops::read_tile_rows(vocab_view_, rows_.front(), head_logits_);
            ttnn::argmax(head_logits_, -1, true, std::nullopt, std::nullopt, argmax_out_);
            point("argmax", layer, argmax_out_, 1);
            return;
        }
        const ttnn::Tensor& head_rows = env_.tables.tensor("head_rows");
        const bool write_logits = (env_.shape.variant == 1) || (env_.shape.points != nullptr);
        ops::head_topk(
            head_x_,
            chunks_,
            head_rows,
            static_cast<std::uint32_t>(vocab_),
            static_cast<std::uint32_t>(dense::kHeadTopk),
            records_,
            write_logits ? std::optional<ttnn::Tensor>(logits_) : std::nullopt,
            head_topk_cfg());
        if (write_logits) {
            logits_step_ = env_.shape.step;
            point("logits", layer, vocab_view_, env_.shape.rows);
        }
    }

    std::span<const float> logits(const dense::Step& step) override {
        if (step.logits != dense::Logits::None) {
            fill();
        }
        return readback_.logits(step);
    }
    void sample(std::span<const dense::RowSample> entries, const dense::SampleReads& reads, std::span<std::int32_t> out)
        override {
        if (chunked_) {
            if (reads.logit_count > 0) {
                fill();
            }
            readback_.sample(entries, reads, out);
            return;
        }
        if (env_.host_head_bf16.empty()) {
            readback_.sample(entries, reads, out, [this] { fill(); });
            return;
        }
        const auto hidden = static_cast<std::size_t>(env_.args.hidden_size);
        readback_.sample(
            entries,
            reads,
            out,
            [this] { fill(); },
            [this, hidden](int row, dense::HeadRecord& rec) {
                if (head_x_read_step_ != env_.shape.step) {
                    const std::size_t bytes = head_x_host_.size() * sizeof(std::uint16_t);
                    perf::count_readback(env_.shape.breakdown, bytes);
                    const perf::Scope read(env_.shape.breakdown, perf::Part::sync, perf::SubPart::sync_head_read);
                    ttnn::copy_to_host(
                        env_.device.mesh_command_queue(0),
                        head_x_,
                        reinterpret_cast<std::byte*>(head_x_host_.data()),
                        tt::tt_metal::BufferRegion(0, bytes));
                    head_x_read_step_ = env_.shape.step;
                }
                dense::unpack_bf16_tile_row(head_x_host_, row, hidden, x_row_fp32_);
                dense::rescore_head_record_fp32(rec, x_row_fp32_, env_.host_head_bf16, hidden);
            });
    }
    void warm() override {
        if (!chunked_) {
            ops::read_tile_rows(vocab_view_, rows_.back(), logits_rm_);
        }
        readback_.warm();
    }
    void run_drafter(int layer, const ttnn::Tensor& x, const ttnn::Tensor& rows, int slots) override {
        if (chunked_) {
            throw std::logic_error("qwen4 head: run_drafter requires R == 32");
        }
        filled_step_.reset();
        logits_step_.reset();
        const auto T = static_cast<std::uint32_t>(slots);
        if (slots < 1 || slots > kHeadRows) {
            throw std::invalid_argument("qwen4 head: run_drafter slots out of range");
        }
        drafter_slots_ = slots;
        ttnn::Tensor am_view =
            (T == 1) ? argmax_out_
                     : dense::page_view(argmax_rows_, ttnn::Shape({1, 1, T, 1}), 0, ttnn::Layout::ROW_MAJOR);
        if (drafter_chunks_ < chunks_.size()) {
            run_chunks(x, drafter_chunks_);
            point("logits", layer, drafter_vocab_view_, env_.shape.rows);
            ttnn::Tensor rm_view = dense::page_view(
                drafter_logits_rm_,
                ttnn::Shape({1, 1, T, static_cast<std::uint32_t>(drafter_vocab_)}),
                0,
                ttnn::Layout::ROW_MAJOR);
            ops::read_tile_rows(drafter_vocab_view_, rows, rm_view);
            ttnn::argmax(rm_view, -1, true, std::nullopt, std::nullopt, am_view);
        } else {
            run_chunks(x, chunks_.size());
            point("logits", layer, vocab_view_, env_.shape.rows);
            ttnn::Tensor rm_view = (T == 1) ? head_logits_
                                            : dense::page_view(
                                                  logits_rm_,
                                                  ttnn::Shape({1, 1, T, static_cast<std::uint32_t>(vocab_)}),
                                                  0,
                                                  ttnn::Layout::ROW_MAJOR);
            ops::read_tile_rows(vocab_view_, rows, rm_view);
            ttnn::argmax(rm_view, -1, true, std::nullopt, std::nullopt, am_view);
        }
        point("argmax", layer, am_view, slots);
    }
    void read_drafter_argmax(std::span<std::uint32_t> out) override {
        if (chunked_) {
            throw std::logic_error("qwen4 head: read_drafter_argmax requires R == 32");
        }
        const auto slots = static_cast<std::size_t>(drafter_slots_);
        if (out.size() < slots) {
            throw std::invalid_argument("qwen4 head: argmax buffer smaller than drafter slots");
        }
        const ttnn::Tensor& src = (drafter_slots_ == 1) ? argmax_out_ : argmax_rows_;
        ttnn::copy_to_host(
            env_.device.mesh_command_queue(0),
            src,
            reinterpret_cast<std::byte*>(out.data()),
            tt::tt_metal::BufferRegion(0, slots * sizeof(std::uint32_t)));
    }
    void read_drafter_logits(int row, std::span<float> out) override {
        if (chunked_) {
            throw std::logic_error("qwen4 head: read_drafter_logits requires R == 32");
        }
        if (row < 0 || row >= drafter_slots_ || out.size() < drafter_vocab_) {
            throw std::invalid_argument("qwen4 head: read_drafter_logits row or buffer out of range");
        }
        const std::size_t row_bytes = drafter_vocab_ * sizeof(float);
        const ttnn::Tensor& src = (drafter_chunks_ < chunks_.size()) ? drafter_logits_rm_
                                  : (drafter_slots_ == 1)            ? head_logits_
                                                                     : logits_rm_;
        ttnn::copy_to_host(
            env_.device.mesh_command_queue(0),
            src,
            reinterpret_cast<std::byte*>(out.data()),
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(row) * row_bytes, row_bytes));
    }
    std::size_t drafter_vocab() const override { return drafter_vocab_; }

private:
    static ttnn::Tensor logits_tensor(StageEnv& env, std::uint32_t chunk_tiles, std::size_t chunks) {
        return ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, kHeadRows, chunk_tiles * 32 * static_cast<std::uint32_t>(chunks)}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            &env.device);
    }

    ops::HeadTopkConfig head_topk_cfg() const {
        ops::HeadTopkConfig cfg;
        cfg.weight_layout = head_layout_;
        cfg.fidelity = head_fidelity_;
        cfg.m_live = kHeadRows;
        cfg.weight_format = head_format_;
        cfg.scales = scale_chunks_;
        return cfg;
    }

    void run_chunks(const ttnn::Tensor& x, std::size_t count) const {
        if (is_q8_) {
            ops::Q8CodeMatmulConfig cfg;
            cfg.m_live = kHeadRows;
            cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            for (std::size_t c = 0; c < count; ++c) {
                ops::q8_code_matmul(x, chunks_[c], scale_chunks_[c], outs_[c], cfg);
            }
            return;
        }
        matmul_->run(x, chunks_.first(count), std::span(outs_).first(count));
    }

    // R 32: eager head_topk logits pass on head_x_ if H ran H_ids and a step needs full logits.
    void ensure_logits() {
        if (chunked_ || env_.shape.h_logits || logits_step_ == env_.shape.step) {
            return;
        }
        const perf::Scope dispatch(env_.shape.breakdown, perf::Part::dispatch);
        const ttnn::Tensor& head_rows = env_.tables.tensor("head_rows");
        ops::head_topk(
            head_x_,
            chunks_,
            head_rows,
            static_cast<std::uint32_t>(vocab_),
            static_cast<std::uint32_t>(dense::kHeadTopk),
            records_,
            logits_,
            head_topk_cfg());
        perf::count_head_logits_pass(env_.shape.breakdown);
        logits_step_ = env_.shape.step;
    }

    // R 32: the step's valid rows of the TILE logits into logits_rm, at most once per step (a traced replay skips
    // run() but advances the step). A chunk reads its head row from head_logits_, which H filled.
    void fill() {
        if (chunked_ || filled_step_ == env_.shape.step) {
            return;
        }
        ensure_logits();
        const int rows = env_.shape.rows;
        if (rows < 1 || rows > kHeadRows) {
            throw std::logic_error("qwen4 head: a step of " + std::to_string(rows) + " rows at R 32");
        }
        const perf::Scope dispatch(env_.shape.breakdown, perf::Part::dispatch);
        ops::read_tile_rows(vocab_view_, rows_[static_cast<std::size_t>(rows - 1)], logits_rm_);
        filled_step_ = env_.shape.step;
    }

    void point(const char* name, int layer, ttnn::Tensor& t, int rows) const {
        if (env_.shape.points != nullptr) {
            env_.shape.points->at_point(name, layer, t, rows, nullptr);
        }
    }

    StageEnv& env_;
    bool chunked_;  // R > 32
    std::size_t vocab_;
    ttnn::Tensor head_x_;                   // [1,1,32,2048] bf16 TILE: a chunk's head row in row 0; empty at R 32
    std::span<const ttnn::Tensor> chunks_;  // lm_head.weight in the Pack's chunks
    bool is_q8_ = false;
    ops::WeightFormat head_format_ = ops::WeightFormat::Bf16;
    ops::HeadTopkWeightLayout head_layout_ = ops::HeadTopkWeightLayout::DsKMajor;
    tt::tt_metal::MathFidelity head_fidelity_ = tt::tt_metal::MathFidelity::HiFi4;
    std::span<const ttnn::Tensor> scale_chunks_;  // Q8Code scale chunks aligned with chunks_; empty otherwise
    std::optional<dense::ds::Linear> matmul_;     // WidthSharded matmul; unset for Q8Code
    std::uint32_t chunk_tiles_ = 0;
    std::size_t drafter_chunks_;
    std::size_t drafter_vocab_;
    ttnn::Tensor logits_;              // [1,1,32,chunk·chunks] fp32 TILE: the matmul's output, padding last
    std::vector<ttnn::Tensor> outs_;   // its chunks' page views
    ttnn::Tensor vocab_view_;          // [1,1,32,vocab]: its first pages
    ttnn::Tensor drafter_vocab_view_;  // [1,1,32,drafter_vocab]: prefix pages when drafter_chunks_ < chunks_.size()
    ttnn::Tensor logits_rm_;           // [1,1,32,vocab] fp32 ROW_MAJOR: fill()'s; empty at a chunk
    ttnn::Tensor drafter_logits_rm_;   // [1,1,32,drafter_vocab] fp32 ROW_MAJOR: prefix Drafter's; empty when full
    ttnn::Tensor head_logits_;         // [1,1,1,vocab] fp32 ROW_MAJOR: the head row
    ttnn::Tensor argmax_out_;          // [1,1,1,1] u32 ROW_MAJOR: its argmax
    ttnn::Tensor argmax_rows_;         // [1,1,32,1] u32 ROW_MAJOR: Drafter's rows argmax; empty at a chunk
    ttnn::Tensor records_;             // [1,1,32,130] u32 ROW_MAJOR: head_topk records at R 32; empty at chunk
    std::vector<ttnn::Tensor> rows_;   // [32] u32 row_table(n) for n = 1..32 (R 32), n = 1 (a chunk)
    std::optional<std::uint64_t> filled_step_;  // the step fill() last ran at; reset by run()
    std::optional<std::uint64_t> logits_step_;  // the step logits_ was written at; reset by run()
    int drafter_slots_ = kHeadRows;
    dense::HeadReadback readback_;
    std::vector<std::uint16_t> head_x_host_;         // § 6C: 128 KiB TILE copy of head_x_ (empty when off)
    std::vector<float> x_row_fp32_;                  // § 6C: unpacked row of head_x_ (empty when off)
    std::optional<std::uint64_t> head_x_read_step_;  // step head_x_host_ was read at
};

// A program whose recipe left the top out: no head buffers.
class NoTopHead final : public dense::HeadStage {
public:
    void run(int) override { fail(); }
    std::span<const float> logits(const dense::Step&) override { fail(); }
    void sample(std::span<const dense::RowSample>, const dense::SampleReads&, std::span<std::int32_t>) override {
        fail();
    }
    void warm() override { fail(); }

private:
    [[noreturn]] static void fail() {
        throw std::logic_error(
            std::string("qwen4: the head asked for ") + kHeadWeight + " of the top, which RecipeOptions left out");
    }
};

}  // namespace

std::unique_ptr<Stage> make_final_mix(StageEnv& env, const Stage* share, ttnn::Tensor* head_x) {
    Buffers& b = env.buffers;
    return make_gr_read(
        env,
        GrReadSpec{
            .points = "final",
            .weights = "hyper_connection_mixer.",
            .top = true,
            .in = b.streams,
            .x = head_x != nullptr ? head_x : &b.attn_x,
            .x32 = b.attn_x32,
            .post = nullptr,
            .share = share,
            .fused_norm = FusedNorm::Skip});
}

std::unique_ptr<dense::HeadStage> make_head(StageEnv& env) {
    if (!env.options.top) {
        return std::make_unique<NoTopHead>();
    }
    return std::make_unique<Head>(env);
}

}  // namespace ttiom::models::qwen4
