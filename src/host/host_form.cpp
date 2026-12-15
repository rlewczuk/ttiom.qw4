// SPDX-License-Identifier: Apache-2.0

// make_host_form: the Host Form factory (docs/architecture.md § 10.5).

#include "ttiom/host/host_form.hpp"

#include <memory>

#include "host/gguf_host_form.hpp"

namespace ttiom::host {

std::unique_ptr<HostForm> make_host_form(const GgufSet& source, const moe::MoeShape& shape) {
    return detail::make_gguf_host_form(source, shape);
}

}  // namespace ttiom::host
