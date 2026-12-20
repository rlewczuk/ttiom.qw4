// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "model/dense/gdn_fuse.hpp"

namespace ttiom::dense {
struct Config;
}  // namespace ttiom::dense

namespace ttiom::models::qwen4 {

// qwen4.gdn_fuse (docs/engine.md § Configuration keys): the fused GDN 32-row parts enabled, from
// dense::Config::gdn_fuse (default proj,gates,norm). "" is GdnFuse{}. A part other than proj, gates or norm, an empty
// part or a repeated one throws std::invalid_argument naming the key and the value.
GdnFuse gdn_fuse(const dense::Config&);

}  // namespace ttiom::models::qwen4
