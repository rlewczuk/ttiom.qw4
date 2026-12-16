// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/types.hpp>

namespace ttiom::dense {
struct Config;
}  // namespace ttiom::dense

namespace ttiom::engine {
class Config;
}  // namespace ttiom::engine

namespace ttiom::models::qwen4 {

// qwen4.kv_format (docs/engine.md § Configuration keys): the dtype of QSA's K/V and pooled keys, and the Prompt Cache
// format that goes with it, so the stage and the Prompt Cache never disagree.
struct KvFormat {
    ttnn::DataType dtype;  // BFLOAT8_B (bfp8_b) or BFLOAT16 (bf16)
    std::uint32_t format;  // the Prompt Cache format: 2/3 (no Drafter) or 4/5 (with Drafter)
    bool operator==(const KvFormat&) const = default;
};

// The run's value: from dense::Config::kv_format (default bfp8_b; drafter_fill selects formats 4/5) or from
// engine::Config (with `drafter` true when speculation is on). Both parse the one value string; a value other than
// bfp8_b or bf16 throws std::invalid_argument naming the key.
KvFormat kv_format(const dense::Config&);
KvFormat kv_format(const engine::Config&, bool drafter = false);

}  // namespace ttiom::models::qwen4
