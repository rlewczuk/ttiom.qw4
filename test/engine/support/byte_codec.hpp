// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/engine/model.hpp"

namespace ttiom::test::engine {

// Qwen4's fake description, through the registry: the fake Model of the engine's tests (ByteCodec's seven specials,
// vocabulary 263).
inline const ttiom::engine::FakeCodec& qwen4_fake() { return ttiom::engine::model_by_id("qwen4").fake_codec(); }

// Its fake logit layout: vocabulary 263, end ids {1, 0}, held {0}, markup '<', '/', '"', <tool_call> and </tool_call>.
inline const ttiom::engine::FakeLogitLayout& qwen4_layout() {
    static const ttiom::engine::FakeLogitLayout layout =
        ttiom::engine::fake_logit_layout(ttiom::engine::model_by_id("qwen4"));
    return layout;
}

}  // namespace ttiom::test::engine
