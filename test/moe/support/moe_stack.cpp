// SPDX-License-Identifier: Apache-2.0

#include "moe_stack.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "engine/scheduler.hpp"
#include "models/deepseek/dense/testing.hpp"
#include "ref_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/engine/model.hpp"

namespace ttiom::test::moe {

namespace testing = ::ttiom::models::deepseek::testing;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

constexpr int kScoreRows = 16;

// Valgrind preloads its core into the client (no valgrind.h needed).
bool under_valgrind() {
    const char* preload = std::getenv("LD_PRELOAD");
    return preload != nullptr && std::string_view(preload).find("vgpreload") != std::string_view::npos;
}

}  // namespace

const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        if (under_valgrind()) {
            // Its address space (128 GB in 3.22) is smaller than the Host Pack (≈ 149 GB), which record() maps.
            std::cerr << "skipped: valgrind cannot map the Host Pack the kit's Cold Experts read\n";
            std::exit(77);
        }
        return ModelDir::open(path, ttiom::engine::model_by_id("deepseek").files());
    }();
    return dir;
}

LayerForwardHook::LayerForwardHook(
    MoeStep& moe,
    test::dense::RefMoeHook& ref,
    int layer,
    std::function<void(const ttiom::dense::MoeInput&)> on_route) :
    moe_(moe), ref_(ref), layer_(layer), on_route_(std::move(on_route)) {}

ttiom::dense::MoeHook& LayerForwardHook::at(int layer) {
    if (layer == layer_) {
        return moe_;
    }
    return ref_;
}

void LayerForwardHook::prepare(const ttiom::dense::Context& c) {
    ref_.prepare(c);
    moe_.prepare(c);
}
void LayerForwardHook::begin(const Step& s) {
    ref_.begin(s);
    moe_.begin(s);
}
void LayerForwardHook::end(const Step& s) {
    ref_.end(s);
    moe_.end(s);
}
int LayerForwardHook::route(const ttiom::dense::MoeInput& in) {
    const int variant = at(in.layer).route(in);
    if (in.layer == layer_ && on_route_) {
        on_route_(in);
    }
    return variant;
}
int LayerForwardHook::variants(int layer) const { return moe_.variants(layer); }
void LayerForwardHook::hot(const ttiom::dense::MoeDeviceInput& in) { at(in.layer).hot(in); }
void LayerForwardHook::cold(const ttiom::dense::MoeInput& in) { at(in.layer).cold(in); }
void LayerForwardHook::combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) {
    at(in.layer).combine(in, out);
}

MoeStack::MoeStack(
    ttnn::MeshDevice& device, const ModelDir& dir, std::unique_ptr<MoeStepKit> kit, const StackOptions& options) :
    device_(device), chunk_tokens_(options.config.chunk_tokens), kit_(std::move(kit)) {
    ttiom::dense::MoeHook& hook =
        options.hook != nullptr ? *options.hook : static_cast<ttiom::dense::MoeHook&>(kit_->step());
    stack_ = testing::open(
        device,
        dir,
        options.config,
        hook,
        nullptr,
        testing::OpenOptions{
            .weight_layers = options.weight_layers,
            .top_weights = options.top_weights,
            .embedding = options.embedding});
    if (kit_->host() == KitHost::full) {
        kit_->wait_host_cache_loaded();  // every record resident before the first step
    }
    if (options.initial_load == InitialLoad::Wait) {
        kit_->step().load_initial_experts(true);
    }
}

MoeStack::~MoeStack() { stack_.reset(); }

int32_t MoeStack::prefill(std::span<const int32_t> tokens, std::vector<float>* last_logits, std::int64_t tail) {
    if (tokens.empty()) {
        throw std::invalid_argument("MoeStack::prefill: no tokens");
    }
    for (std::size_t at = 0; at < tokens.size(); at += static_cast<std::size_t>(chunk_tokens_)) {
        const std::span<const int32_t> chunk =
            tokens.subspan(at, std::min(tokens.size() - at, static_cast<std::size_t>(chunk_tokens_)));
        const bool last = at + chunk.size() == tokens.size();
        const std::int64_t from = ::ttiom::engine::detail::full_from(
            static_cast<std::int64_t>(tokens.size() - at),
            static_cast<std::int64_t>(chunk.size()),
            chunk_tokens_,
            tail);
        stack_->run(Step{
            .mode = Mode::Prefill,
            .tokens = chunk,
            .start_pos = stack_->position(),
            .logits = last && last_logits != nullptr ? Logits::Last : Logits::None,
            .full_from = static_cast<std::size_t>(from)});
        if (last && last_logits != nullptr) {
            const std::span<const float> l = stack_->logits();
            last_logits->assign(l.begin(), l.end());
        }
    }
    moe().end_prompt(0);
    return stack_->sample(ttiom::dense::Sampling{.temperature = 0});
}

int32_t MoeStack::decode(int32_t token, std::vector<float>* logits) {
    stack_->run(Step{
        .mode = Mode::Decode,
        .tokens = std::span(&token, 1),
        .start_pos = stack_->position(),
        .logits = logits != nullptr ? Logits::Last : Logits::None});
    if (logits != nullptr) {
        const std::span<const float> l = stack_->logits();
        logits->assign(l.begin(), l.end());
    }
    return stack_->sample(ttiom::dense::Sampling{.temperature = 0});
}

std::span<const float> MoeStack::score(std::span<const int32_t> tokens) {
    if (tokens.empty() || tokens.size() > kScoreRows) {
        throw std::invalid_argument("MoeStack::score: a Score Window has 1 to 16 rows");
    }
    stack_->run(Step{.mode = Mode::Score, .tokens = tokens, .start_pos = stack_->position(), .logits = Logits::All});
    return stack_->logits();
}

Generated MoeStack::generate_greedy(std::span<const int32_t> prompt, int n, bool logits, std::int64_t tail) {
    Generated g;
    if (n <= 0) {
        return g;
    }
    std::vector<float> row;
    std::vector<float>* want = logits ? &row : nullptr;
    reset();
    int32_t t = prefill(prompt, want, tail);
    for (int i = 0;; ++i) {
        g.tokens.push_back(t);
        g.logits.insert(g.logits.end(), row.begin(), row.end());
        if (i + 1 == n) {
            return g;
        }
        t = decode(t, want);
    }
}

void MoeStack::reset() { stack_->reset(); }
ttiom::dense::LayerStack& MoeStack::stack() { return *stack_; }
MoeStep& MoeStack::moe() { return kit_->step(); }
MoeStepKit& MoeStack::kit() { return *kit_; }
ttnn::MeshDevice& MoeStack::device() { return device_; }

}  // namespace ttiom::test::moe
