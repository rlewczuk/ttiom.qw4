// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::host::detail {

// Card-aware HostForm for Card Files whose routed experts are TTIOM_BFP4_B, TTIOM_MXFP4_CODED, or TTIOM_BFP8_B.
// Evaluates pre-tiled Card slices on CPU for Cold Experts while keeping copies_feed_promotions() == true so Host Cache
// copies feed device Promotions without CPU conversion. `source` must outlive the returned HostForm.
std::unique_ptr<HostForm> make_card_host_form(const GgufSet& source, const moe::MoeShape& shape);

}  // namespace ttiom::host::detail
