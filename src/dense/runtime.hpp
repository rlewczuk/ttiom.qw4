// SPDX-License-Identifier: Apache-2.0

// The LayerStack Runtime's seam for a Model's recipe files and test plumbing (src/models/<model>/dense/), defined in
// layer_stack.cpp.

#pragma once

#include <cstddef>
#include <memory>

#include <ttnn/device.hpp>

#include "dense/embedding.hpp"
#include "dense/memory_report.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::models::qwen4 {
class Program;
class Recipe;
}  // namespace ttiom::models::qwen4

namespace ttiom::dense::detail {

// LayerStack::open over `recipe`, with an embedding table already read (null: open reads token_embd.weight itself).
std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice&,
    const GgufSet&,
    const Config&,
    std::unique_ptr<models::qwen4::Recipe> recipe,
    MoeHook&,
    EngramHook*,
    std::shared_ptr<const EmbeddingTable> embedding);

models::qwen4::Recipe& recipe(LayerStack&);
const models::qwen4::Recipe& recipe(const LayerStack&);
models::qwen4::Program& program(LayerStack&, int R);  // std::out_of_range for a shape the stack lacks

// The Runtime's checks of a Config: std::invalid_argument for one the Runtime does not run (chunk_tokens a multiple
// of 32 of at least 32, context_length >= 1, sessions in [1, kMaxSessions], the sweep rules, alternates in
// [0, experts − k]).
void check_config(const Config&, int experts, int k);

// Host-side validity tracker for the device decode position counter (Q4_DPOS).
struct DposState {
    bool valid = false;
    int session = -1;
    std::int64_t next_pos = 0;

    void invalidate() { valid = false; }
    bool can_reuse(int s, std::int64_t pos) const { return valid && session == s && next_pos == pos; }
    void record(int s, std::int64_t pos) {
        valid = true;
        session = s;
        next_pos = pos + 1;
    }
};

// The allocator bytes `f` adds.
template <typename F>
std::size_t measure(ttnn::MeshDevice& device, F&& f) {
    const std::size_t before = allocated_bytes(device);
    f();
    return allocated_bytes(device) - before;
}

}  // namespace ttiom::dense::detail
