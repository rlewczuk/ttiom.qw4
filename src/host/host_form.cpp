// SPDX-License-Identifier: Apache-2.0

// make_host_form: the one choice point of the Host Forms (docs/architecture.md § 10.5).

#include "ttiom/host/host_form.hpp"

#include <memory>
#include <stdexcept>

#include "host/bfp8_form.hpp"
#include "host/gguf_host_form.hpp"
#include "host/mxfp4_form.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::host {

std::unique_ptr<HostForm> make_host_form(FormKind kind, const ModelDir& dir, const moe::MoeShape& shape) {
    switch (kind) {
        case FormKind::mxfp4: return detail::make_mxfp4_form(dir.coded_pack(), shape);
        case FormKind::bfp8_b: return detail::make_bfp8_form(dir.coded_pack_bfp8(), shape);
    }
    throw std::invalid_argument("make_host_form: unknown form");
}

std::unique_ptr<HostForm> make_host_form(const GgufSet& source, const moe::MoeShape& shape) {
    return detail::make_gguf_host_form(source, shape);
}

}  // namespace ttiom::host
