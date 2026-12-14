// SPDX-License-Identifier: Apache-2.0

// DeepSeek's MOE test kit (002-ENGINE/MOE/DEVICE): DeepSeek's ModelDir and LayerStack opened on a MoeStepKit with real
// stages at a few layers. Everything runs on the thread that opened the device.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <ttnn/device.hpp>

#include "moe_step_kit.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::dense {
class EmbeddingTable;  // src/dense/embedding.hpp
}
namespace ttiom::test::dense {
class RefMoeHook;  // test/models/deepseek/support/ref_hooks.hpp
}

namespace ttiom::test::moe {

const ModelDir& model_dir();  // $TTIOM_MODEL_DIR, opened once; std::exit(77) (ctest's skip) without manifest.json
                              // or under valgrind

// Wait: load_initial_experts(true) ends the constructor; None: the caller loads.
enum class InitialLoad : std::uint8_t { Wait, None };

struct StackOptions {
    ttiom::dense::Config config{};                    // context_length, chunk_tokens
    std::optional<std::vector<int>> weight_layers{};  // OpenOptions::weight_layers; nullopt: all 40
    bool top_weights = true;
    ttiom::dense::MoeHook* hook = nullptr;  // null: the stack's hook is the MoeStep; else the caller's, which
                                            // forwards to it (LAYERS, moe_device's recorder); outlives the stack
    InitialLoad initial_load = InitialLoad::Wait;
    std::shared_ptr<const ttiom::dense::EmbeddingTable> embedding{};  // null: open reads embed.weight itself
};

// The MoE hook of a per-layer run (LAYERS, REPRO): `layer`'s route/hot/cold/combine go to `moe`, every other layer's
// to `ref`; prepare, begin and end to both, `ref` first, so the MoeStep's cache stays the last device allocation.
// on_route, if set, sees each MoeInput at `layer` after forwarding (the MoeStep's split is then readable via
// cache().slot).
class LayerForwardHook : public ttiom::dense::MoeHook {
public:
    LayerForwardHook(
        MoeStep& moe,
        test::dense::RefMoeHook& ref,
        int layer,
        std::function<void(const ttiom::dense::MoeInput&)> on_route = {});
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    int route(const ttiom::dense::MoeInput&) override;
    int variants(int layer) const override;  // the MoeStep's at every layer: its captures cover the layer under test
    void hot(const ttiom::dense::MoeDeviceInput&) override;
    void cold(const ttiom::dense::MoeInput&) override;
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

private:
    ttiom::dense::MoeHook& at(int layer);

    MoeStep& moe_;
    test::dense::RefMoeHook& ref_;
    int layer_;
    std::function<void(const ttiom::dense::MoeInput&)> on_route_;
};

struct Generated {
    std::vector<int32_t> tokens;
    std::vector<float> logits;  // tokens.size() × vocab when asked (row i produced token i), else empty
};

class MoeStack {
public:
    // testing::open, Engram null
    MoeStack(ttnn::MeshDevice&, const ModelDir&, std::unique_ptr<MoeStepKit>, const StackOptions&);
    MoeStack(const MoeStack&) = delete;
    MoeStack& operator=(const MoeStack&) = delete;
    ~MoeStack();  // the LayerStack first, then the kit

    // `tail` > 0 (prefill.layer_skip's T, or a test's other value): each chunk's Step::full_from by the engine's rule
    // (engine::detail::full_from); needs the stack opened with Config::layer_skip.
    int32_t prefill(std::span<const int32_t> tokens, std::vector<float>* last_logits = nullptr, std::int64_t tail = 0);
    int32_t decode(int32_t token, std::vector<float>* logits = nullptr);
    std::span<const float> score(std::span<const int32_t> tokens);  // one Score Window, ≤ 16 rows, Logits::All
    Generated generate_greedy(std::span<const int32_t> prompt, int n, bool logits = false, std::int64_t tail = 0);
    void reset();  // LayerStack::reset: the next prefill starts at 0, a new session
    ttiom::dense::LayerStack& stack();
    MoeStep& moe();
    MoeStepKit& kit();
    ttnn::MeshDevice& device();

private:
    ttnn::MeshDevice& device_;
    int chunk_tokens_;
    std::unique_ptr<MoeStepKit> kit_;
    std::unique_ptr<ttiom::dense::LayerStack> stack_;
};

}  // namespace ttiom::test::moe
