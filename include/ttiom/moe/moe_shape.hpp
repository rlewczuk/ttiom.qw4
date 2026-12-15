// SPDX-License-Identifier: Apache-2.0

// The model's MoE shape: what the shared expert machinery (MoeStep, HotExpertFfn,
// the Host Forms) takes from the Model.

#pragma once

namespace ttiom::moe {

struct MoeShape {
    // The Backbone's MoE layers (Qwen 40): the layer loop, traces, Host Form, Host Cache, Expert Cache and
    // Placement. The Drafter's layer (index backbone_layers) is never one of them.
    int backbone_layers;
    int drafter_layers = 0;  // 0 or 1: the Drafter's MoE layer, device-resident outside the tiers (DrafterExperts)
    int experts, k;          // 256, 8
    int dim, inter;          // 2,048, 512
    float swiglu_limit;      // 0: none
};

}  // namespace ttiom::moe
