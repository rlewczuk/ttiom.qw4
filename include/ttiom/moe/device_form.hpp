// SPDX-License-Identifier: Apache-2.0

// The run's device form: the Hot kernel and device slot mode dispatched from a GgufSet (docs/architecture.md § 5).

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/slot_mode.hpp"

namespace ttiom {
class GgufSet;
}  // namespace ttiom

namespace ttiom::moe {

enum class DeviceMode : std::uint8_t { bfp4_b, bfp8_b, bfp4_native };

// A Hot kernel: ops::mxfp4_matmul, ops::bfp8_slot_matmul, or ops::bfp4_slot_matmul.
using HotKernel = void (*)(
    ops::SlotMode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select, const ttnn::Tensor& out);

struct DeviceForm {
    HotKernel hot = nullptr;  // the kernel over the slot pages
    DeviceMode mode = DeviceMode::bfp4_b;
};

// Auto-dispatches from a GgufSet's routed expert tensor types:
// - bfp4_native (ops::bfp4_slot_matmul, LoFi) for Card TTIOM_BFP4_B,
// - bfp4_b (ops::mxfp4_matmul) for portable all-MXFP4 or Card TTIOM_MXFP4_CODED,
// - bfp8_b (ops::bfp8_slot_matmul) otherwise.
DeviceForm make_device_form(const GgufSet& set);

}  // namespace ttiom::moe
