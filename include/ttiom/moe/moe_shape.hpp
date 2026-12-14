// SPDX-License-Identifier: Apache-2.0

// The Model's MoE shape (docs/MODELS.md § 6.11): what the shared expert machinery (MoeStep, HotExpertFfn,
// ColdExpertFfn, the Host Forms) takes from the Model.

#pragma once

namespace ttiom::moe {

struct MoeShape {
    int layers, experts, k;  // Qwen 40, 256, 8
    int dim, inter;          // 2,048, 512
    float swiglu_limit;      // 0: none
};

}  // namespace ttiom::moe
