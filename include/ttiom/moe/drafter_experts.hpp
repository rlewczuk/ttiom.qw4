// SPDX-License-Identifier: Apache-2.0

// The Drafter's routed experts, device-resident outside the Placement Policy (ADR 3; docs/EXPERT-PLACEMENT.md § 1):
// one slot per expert in the Expert Cache's slot layout, filled once from the Drafter layer's GGUF expert slices.

#pragma once

#include <cstdint>
#include <memory>

#include <ttnn/device.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom {

class GgufSet;

class DrafterExperts {
public:
    // Allocates the slot tensors and fills slot e with expert e of source's Drafter layer (GgufSet::drafter_layer())
    // in its Coded Form, blocking until the writes are done. std::invalid_argument when the MoeShape has no Drafter
    // layer, or the source's Drafter layer, experts, hidden or intermediate size differ from the MoeShape's;
    // std::runtime_error on a slice the converters refuse. The device and source outlive the constructor only.
    DrafterExperts(ttnn::MeshDevice&, const GgufSet& source, const moe::MoeShape&);
    ~DrafterExperts();
    DrafterExperts(const DrafterExperts&) = delete;
    DrafterExperts& operator=(const DrafterExperts&) = delete;

    // [1, experts, P, 272] UINT32 per matrix (SlotTensors); count = experts, slot e = expert e.
    const SlotTensors& slots() const { return slots_; }
    // bfp4_b (ops::mxfp4_matmul) iff the Drafter's three expert tensors are MXFP4, else bfp8_b
    // (ops::bfp8_slot_matmul), whatever the Backbone's form: form_of(source).
    moe::DeviceForm form() const { return form_; }
    // The form of source's Drafter layer (host only); std::invalid_argument without one.
    static moe::DeviceForm form_of(const GgufSet& source);
    std::uint64_t bytes() const { return bytes_; }  // the three slot tensors' device bytes
    int layer() const { return layer_; }            // the source's Drafter layer

private:
    SlotTensors slots_;
    moe::DeviceForm form_;
    std::uint64_t bytes_ = 0;
    int layer_ = 0;
};

}  // namespace ttiom
