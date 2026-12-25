// SPDX-License-Identifier: Apache-2.0

// segment_profile's Qwen target (docs/PERF.md § Segment profiles): FullStack at the registry defaults (qwen4.fp32,
// qwen4.kv_format) with the real Engram and the MoE kit's MXFP4 MoeStep, every Routed Expert Hot.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/dense/args.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/moe/moe_step.hpp"

namespace ttiom::engine {
class KvPolicy;
}

namespace ttiom::perf {
class Breakdown;
}

namespace ttiom::test::moe {
class MoeStepKit;
}

namespace ttiom::test::qwen4 {
class FullStack;
}

namespace ttiom::test::perf {

// The runner's MoE hook: forwards every MoeHook call to the target's own hook, given by wrap() in open.
class ForwardingMoe : public ttiom::dense::MoeHook {
public:
    void wrap(ttiom::dense::MoeHook& inner) { inner_ = &inner; }

    void prepare(const ttiom::dense::Context& ctx) override { inner().prepare(ctx); }
    void begin(const ttiom::dense::Step& s) override { inner().begin(s); }
    void end(const ttiom::dense::Step& s) override { inner().end(s); }
    int route(const ttiom::dense::MoeInput& in) override { return inner().route(in); }
    int variants(int layer) const override { return inner().variants(layer); }
    bool fused_l1_in() const override { return inner().fused_l1_in(); }
    bool fused_l1_out() const override { return inner().fused_l1_out(); }
    bool supports_concurrent_shared(int layer, int variant) const override {
        return inner().supports_concurrent_shared(layer, variant);
    }
    bool prefers_route_topk_shared(int layer, int variant) const override {
        return inner().prefers_route_topk_shared(layer, variant);
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { inner().hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { inner().cold(in); }
    void cold_sum(const ttiom::dense::MoeInput& in) override { inner().cold_sum(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { inner().combine(in, out); }
    void copy_hot(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { inner().copy_hot(in, out); }
    void commit(int session, int rows) override { inner().commit(session, rows); }
    bool is_fast_path(int layer) const override { return inner().is_fast_path(layer); }
    void device_routed(int layer) override { inner().device_routed(layer); }
    const ttnn::Tensor* picks_out_tensor() const override { return inner().picks_out_tensor(); }
    std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int layer, int variant = 1) const override {
        return inner().fast_path_bindings(layer, variant);
    }
    void enqueue_picks(std::uint64_t mask) override { inner().enqueue_picks(mask); }
    void cq0_finished() override { inner().cq0_finished(); }
    void drain_pending() override { inner().drain_pending(); }
    bool drafter_step_begin(bool want) override { return inner().drafter_step_begin(want); }
    void drafter_enqueue_picks(int session, std::uint64_t pos) override { inner().drafter_enqueue_picks(session, pos); }
    std::optional<ttiom::dense::ExpertCacheCapacity> expert_cache_capacity() const override {
        return inner().expert_cache_capacity();
    }

private:
    ttiom::dense::MoeHook& inner() const {
        if (inner_ == nullptr) {
            throw std::logic_error("segment_profile: the MoE hook was used before the target wrapped its own");
        }
        return *inner_;
    }
    ttiom::dense::MoeHook* inner_ = nullptr;
};

struct TargetOptions {
    int sessions = 1;
    std::int64_t context = 0;
    int verify_rows = 0;
    bool zero_engram = false;
    bool jump = false;                                              // --position-fill jump
    bool gr_deferred_norm = false;                                  // --gr-deferred-norm
    bool qsa_fused = false;                                         // --qsa-fused
    bool qsa_score_fp32 = false;                                    // --qsa-score-fp32
    std::optional<std::string> gdn_fuse{};                          // --gdn-fuse <val>; nullopt: Config default
    bool dense_stream = ttiom::dense::Config{}.dense_stream;        // --dense-stream / --no-dense-stream
    bool dense_reordered = ttiom::dense::Config{}.dense_reordered;  // --dense-reordered / --no-dense-reordered
    bool dense_auto_bfp8 = ttiom::dense::Config{}.dense_auto_bfp8;  // --dense-auto-bfp8 / --no-dense-auto-bfp8
    bool dense_q8_codes = false;                                    // --dense-q8-codes
    bool fused_experts = true;                                      // --fused-experts / --no-fused-experts
    bool router_fused = true;                                       // --router-fused / --no-router-fused
    std::optional<std::string> shared_expert_layout{};              // --shared-expert-layout <off|fused|concurrent>
    std::filesystem::path out{};                                    // the run directory, for a target's own files
    ttiom::perf::Breakdown* breakdown = nullptr;  // for a target's MoE hook that times itself (null: none)
};

class Qwen4Target {
public:
    Qwen4Target(const std::filesystem::path& model_path, const TargetOptions&);
    ~Qwen4Target();
    Qwen4Target(const Qwen4Target&) = delete;
    Qwen4Target& operator=(const Qwen4Target&) = delete;

    std::string model() const { return "qwen4"; }
    int layers() const { return args_.num_hidden_layers; }
    // The layer's kind in segments.json and the tables: the kind of attention, then +<feature>s.
    std::string layer_kind(int layer) const;
    std::string default_segments() const;
    // n prompt ids of real text, cyclically.
    std::vector<std::int32_t> tokens(std::size_t n) const;
    // std::invalid_argument for options the target does not run.
    void check(const TargetOptions&) const;
    // Opens the stack on the device fixture, its MoE hook `moe` after `moe.wrap(<the target's hook>)`; the target
    // owns the stack and closes it before `moe`, which outlives the target.
    ttiom::dense::LayerStack& open(const TargetOptions&, ForwardingMoe& moe);
    // The Session starts over at position 0 (the stack's, the Engram's and the MoE hook's state).
    void reset(int session);
    // The Session at position P without computing rows 0 .. P − 1 (the rows and the rest of the state are zeros),
    // its Engram history the ids before P.
    void jump(int session, std::int64_t P, std::span<const std::int32_t> ids);
    // The rows payload's bytes in the stack's KvPolicy layout (valid after open).
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const;
    // The Session handed over between processes (segment_profile's unprofiled fill): save writes the Session at P,
    // computed, to `file` and returns its bytes; load resumes the Session at P from such a file, as the engine's
    // restore does, its Engram history the ids before P.
    bool hands_over() const { return true; }
    std::uint64_t save(int session, std::int64_t P, const std::filesystem::path& file);
    void load(int session, std::int64_t P, const std::filesystem::path& file, std::span<const std::int32_t> ids);
    // Effective settings from the opened Recipe (valid after open): qwen4.qsa.fused / qwen4.qsa.score_fp32.
    bool qsa_fused() const;
    bool qsa_score_fp32() const;
    // config.json's moe after the run: the MoE hook's counters; std::runtime_error when a check on them fails.
    nlohmann::json moe_record();

private:
    ttiom::engine::KvPolicy kv_policy(std::int64_t P) const;
    ttiom::engine::KvPolicy kv_policy_like() const;

    ttiom::models::qwen4::Qwen4Args args_;
    std::unique_ptr<ttiom::test::moe::MoeStepKit> kit_;
    std::unique_ptr<ttiom::test::qwen4::FullStack> full_;
    int experts_ = 0, s_max_ = 0, history_ = 0;
    double load_s_ = 0;
    ttiom::MoeCounters before_;
};

}  // namespace ttiom::test::perf
