// SPDX-License-Identifier: Apache-2.0

// The model registry against docs/MODELS.md § 6.1.

#include <doctest/doctest.h>

#include <stdexcept>
#include <string>

#include "models/qwen4/model.hpp"
#include "ttiom/chat/format.hpp"
#include "ttiom/engine/model.hpp"

namespace {

using ttiom::engine::model_by_id;
using ttiom::engine::model_for_manifest;

std::string error_of(void (*f)()) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST_CASE("registry: both lookups find Qwen4") {
    CHECK(&model_for_manifest("Qwen4-35B-A3B") == &ttiom::models::qwen4::model());
    CHECK(&model_by_id("qwen4") == &ttiom::models::qwen4::model());
}

TEST_CASE("registry: an unknown name or id throws naming it and the known ones") {
    const std::string name = error_of([] { (void)model_for_manifest("Llama-9"); });
    CHECK(name.find("Llama-9") != std::string::npos);
    CHECK(name.find("Qwen4-35B-A3B") != std::string::npos);
    const std::string id = error_of([] { (void)model_by_id("llama"); });
    CHECK(id.find("llama") != std::string::npos);
    CHECK(id.find("qwen4") != std::string::npos);
}

// docs/MODELS.md § 6.1 item 3. Here, not in test_server: the server never links libttiom.
TEST_CASE("registry: every Model's served name has a chat format") {
    CHECK(ttiom::chat::format_for(model_by_id("qwen4").served_name()) != nullptr);
}
