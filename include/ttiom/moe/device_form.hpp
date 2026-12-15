// SPDX-License-Identifier: Apache-2.0

// The run's device form: the Coded Pack whose pages are the Device Variants and the
// Hot kernel over them, made once at startup from host.form beside the Host Form (docs/architecture.md § 5).

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/ops/slot_mode.hpp"

namespace ttiom {
class GgufSet;
class ModelDir;
}  // namespace ttiom

namespace ttiom::moe {

enum class DeviceMode : std::uint8_t { bfp4_b, bfp8_b };

// A Hot kernel: ops::mxfp4_matmul or ops::bfp8_slot_matmul.
using HotKernel = void (*)(
    ops::SlotMode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select, const ttnn::Tensor& out);

struct DeviceForm {
    const CodedPack* pack = nullptr;  // legacy CodedPack (nullptr when constructed from GgufSet)
    HotKernel hot = nullptr;          // the kernel over the slot pages
    DeviceMode mode = DeviceMode::bfp4_b;
};

// host.form's device side, no Model knowledge: mxfp4 → coded-pack.gguf on mxfp4_matmul; bfp8_b →
// coded-pack-bfp8.gguf on bfp8_slot_matmul (ModelDir opens each with its own form). The form refers into dir, which
// must outlive it. Throws ModelDir's LoadError when the pack is missing.
DeviceForm make_device_form(host::FormKind kind, const ModelDir& dir);

// Auto-dispatches from a GgufSet's routed expert tensor types: bfp4_b (ops::mxfp4_matmul) when
// set.all_experts_mxfp4() is true, else bfp8_b (ops::bfp8_slot_matmul).
DeviceForm make_device_form(const GgufSet& set);

}  // namespace ttiom::moe
