// SPDX-License-Identifier: Apache-2.0

#include "ttiom/moe/device_form.hpp"

#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

namespace ttiom::moe {

DeviceForm make_device_form(host::FormKind kind, const ModelDir& dir) {
    if (kind == host::FormKind::bfp8_b) {
        return {.pack = &dir.coded_pack_bfp8(), .hot = &ops::bfp8_slot_matmul, .mode = DeviceMode::bfp8_b};
    }
    return {.pack = &dir.coded_pack(), .hot = &ops::mxfp4_matmul, .mode = DeviceMode::bfp4_b};
}

DeviceForm make_device_form(const GgufSet& set) {
    if (set.all_experts_mxfp4()) {
        return {.pack = nullptr, .hot = &ops::mxfp4_matmul, .mode = DeviceMode::bfp4_b};
    }
    return {.pack = nullptr, .hot = &ops::bfp8_slot_matmul, .mode = DeviceMode::bfp8_b};
}

}  // namespace ttiom::moe
