// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dense/weights.hpp"
#include "model/dense/args.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::models::qwen4 {

// Builds the dense::GgufUploadPlan for a portable qwen4exp GgufSet: resolves all fused/split variants and tied
// output.weight, ignores nextn MTP blocks (L >= args.num_hidden_layers), and wires per-tensor host page producers
// applying Qwen4's on-the-fly transforms (norm -1, ssm_a -> A_log, V-head un-reorder, TT RoPE permutation,
// down_inject fusion/tile-pad, conv1d transpose, and row-sliced chunking for lm_head.weight).
// Throws std::invalid_argument if any required GGUF tensor is missing or has an incompatible shape.
dense::GgufUploadPlan qwen4_gguf_plan(const GgufSet& set, const Qwen4Args& args, bool engram);

}  // namespace ttiom::models::qwen4
