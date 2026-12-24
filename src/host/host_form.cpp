// SPDX-License-Identifier: Apache-2.0

// make_host_form: the Host Form factory (docs/architecture.md § 10.5).

#include "ttiom/host/host_form.hpp"

#include <memory>

#include "host/card_host_form.hpp"
#include "host/gguf_host_form.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::host {

std::unique_ptr<HostForm> make_host_form(const GgufSet& source, const moe::MoeShape& shape) {
    if (source.is_card_file() && source.layers() > 0 && gguf::is_card_type(source.expert_type(0, Matrix::gate))) {
        return detail::make_card_host_form(source, shape);
    }
    return detail::make_gguf_host_form(source, shape);
}

}  // namespace ttiom::host
