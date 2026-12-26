// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_read/plan.hpp"

#include <stdexcept>

namespace ttiom::ops::detail {

GrReadPlan plan_gr_read(
    std::uint32_t k,
    std::uint32_t n_down,
    const DenseStreamDeviceInfo& dev,
    const GrReadConfig& cfg,
    ttnn::DataType w_down_dtype,
    ttnn::DataType w_up_dtype,
    std::optional<ttnn::DataType> mirror_dtype,
    std::optional<ttnn::Shape> up_scales) {
    if (k != kGrDownK) {
        throw std::invalid_argument("gr_read: K must be 8192");
    }

    GrDownConfig down_cfg;
    down_cfg.emit_inject = cfg.emit_inject;
    down_cfg.fidelity = cfg.fidelity;
    down_cfg.weight_format = cfg.down_weight_format;

    GrUpMixConfig up_cfg;
    up_cfg.emit_bf16 = cfg.emit_bf16;
    up_cfg.emit_fp32 = cfg.emit_fp32;
    up_cfg.mirror_dram = cfg.mirror_dram;
    up_cfg.fidelity = cfg.fidelity;
    up_cfg.weight_format = cfg.up_weight_format;

    GrReadPlan p;
    p.down = plan_gr_down(k, n_down, dev, down_cfg, w_down_dtype, 1U);
    p.up = plan_gr_up_mix(dev, up_cfg, w_up_dtype, mirror_dtype, 1U, up_scales);

    if (p.down.total_cores != p.up.total_cores || p.down.cores != p.up.cores) {
        throw std::invalid_argument("gr_read: GrDown and GrUpMix worker grids must match");
    }

    p.cb_bytes = p.down.cb_bytes + p.up.cb_bytes;
    if (p.cb_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("gr_read: circular buffers exceed available L1");
    }

    return p;
}

}  // namespace ttiom::ops::detail
