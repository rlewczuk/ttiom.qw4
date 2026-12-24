// SPDX-License-Identifier: Apache-2.0

#include "ttiom/moe/device_form.hpp"

#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

namespace ttiom::moe {

DeviceForm make_device_form(const GgufSet& set) {
    if (set.layers() > 0) {
        const gguf::Type t0 = set.expert_type(0, Matrix::gate);
        if (t0 == gguf::Type::TTIOM_BFP4_B) {
            return {.hot = static_cast<HotKernel>(&ops::bfp4_slot_matmul), .mode = DeviceMode::bfp4_native};
        }
        if (t0 == gguf::Type::TTIOM_MXFP4_CODED) {
            return {.hot = &ops::mxfp4_matmul, .mode = DeviceMode::bfp4_b};
        }
        if (t0 == gguf::Type::TTIOM_BFP8_B) {
            return {.hot = &ops::bfp8_slot_matmul, .mode = DeviceMode::bfp8_b};
        }
    }
    if (set.all_experts_mxfp4()) {
        return {.hot = &ops::mxfp4_matmul, .mode = DeviceMode::bfp4_b};
    }
    return {.hot = &ops::bfp8_slot_matmul, .mode = DeviceMode::bfp8_b};
}

}  // namespace ttiom::moe
