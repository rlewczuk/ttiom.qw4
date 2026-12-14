// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "models/qwen4/model.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"

namespace ttiom::test::engine {

// Qwen4's fake description: the fake Model of the engine's tests (ByteCodec's seven specials, vocabulary 263).
inline const ttiom::engine::FakeCodec& qwen4_fake() { return ttiom::models::qwen4::fake_codec(); }

// Its fake logit layout: vocabulary 263, end ids {1, 0}, held {0}, markup '<', '/', '"', <tool_call> and </tool_call>.
inline const ttiom::engine::FakeLogitLayout& qwen4_layout() {
    static const ttiom::engine::FakeLogitLayout layout = ttiom::engine::fake_logit_layout();
    return layout;
}

}  // namespace ttiom::test::engine
