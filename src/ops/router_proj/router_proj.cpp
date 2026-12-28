// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/router_proj.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/expert_shared/validate.hpp"
#include "ops/route_topk/route_topk_kernel_sources.hpp"
#include "ops/router_proj/router_proj_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

tt::DataFormat to_data_format(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case ttnn::DataType::FLOAT32: return tt::DataFormat::Float32;
        case ttnn::DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        default: throw std::invalid_argument("router_proj: unsupported DataType");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2U) {
        throw std::invalid_argument(std::string("router_proj: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2U < s.rank(); ++i) {
        if (s[i] != 1U) {
            throw std::invalid_argument(std::string("router_proj: ") + name + " leading batch dimensions must be 1");
        }
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
}

struct XShardInfo {
    std::uint32_t mode = 0;  // 0=DRAM interleaved, 1=L1 Direct16c zero-copy, 2=L1 remote NOC_1
    std::uint32_t tiles_per_shard = 0;
    std::vector<CoreCoord> shard_cores;
};

XShardInfo inspect_x(const Tensor& x, const RouterProjPlan& plan) {
    XShardInfo out;
    if (is_dram_interleaved(x)) {
        out.mode = 0U;
        return out;
    }
    if (!is_l1_width_sharded(x) || !x.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument("router_proj: x must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *x.memory_config().shard_spec();
    if (spec.shape[0] != kRouterProjTile || spec.shape[1] == 0U || spec.shape[1] % kRouterProjTile != 0U) {
        throw std::invalid_argument("router_proj: x L1 shard shape must be {32, multiple_of_32}");
    }
    const std::uint32_t tiles_per_shard = spec.shape[1] / kRouterProjTile;
    if (plan.kt % tiles_per_shard != 0U) {
        throw std::invalid_argument("router_proj: x L1 shard width must evenly divide K");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != plan.kt / tiles_per_shard) {
        throw std::invalid_argument("router_proj: x L1 shard core count must equal K / shard_width");
    }
    if (plan.kt_per_worker % tiles_per_shard != 0U && tiles_per_shard % plan.kt_per_worker != 0U) {
        throw std::invalid_argument("router_proj: x L1 tiles_per_shard must divide or be a multiple of kt_per_worker");
    }
    out.tiles_per_shard = tiles_per_shard;
    out.shard_cores = cores;
    if (tiles_per_shard == plan.kt_per_worker && cores == plan.cores) {
        out.mode = 1U;
    } else {
        out.mode = 2U;
    }
    return out;
}

constexpr std::uint32_t kTopkNumLayers = 41U;
constexpr std::uint32_t kTopkK = 8U;
constexpr std::uint32_t kTopkMaxMLiveCap = 16U;
constexpr std::uint32_t kTopkPicksWords = 16U;
constexpr std::uint32_t kTopkPicksBytes = kTopkPicksWords * sizeof(std::uint32_t);
constexpr std::uint32_t kTopkSlotMapRowBytes = kRouterProjExperts * sizeof(std::uint16_t);
constexpr std::uint32_t kTopkEligibilityBytes = kTopkNumLayers * sizeof(std::uint32_t);
constexpr std::uint32_t kTopkFp32TileBytes = 4096U;
constexpr std::array<std::uint32_t, 5> kTopkValidGroups = {8U, 16U, 32U, 64U, 128U};

std::uint32_t topk_noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::uint32_t topk_round_up(std::uint32_t n, std::uint32_t a) { return (n + a - 1U) / a * a; }

bool topk_buffers_overlap(const Buffer* a, const Buffer* b) {
    if (a == b) {
        return true;
    }
    if (a->buffer_type() != b->buffer_type()) {
        return false;
    }
    const std::uint64_t a_lo = a->address();
    const std::uint64_t a_hi = a_lo + a->aligned_size_per_bank();
    const std::uint64_t b_lo = b->address();
    const std::uint64_t b_hi = b_lo + b->aligned_size_per_bank();
    return a_lo < b_hi && b_lo < a_hi;
}

std::uint32_t topk_scratch_cb_bytes(std::uint32_t m_live_cap, bool has_b_tables, std::uint32_t align) {
    // elig (align) + slot_map (512) + picks_l1 (m_live_cap * 64)
    std::uint32_t bytes = align + kTopkSlotMapRowBytes;
    if (!has_b_tables) {
        bytes += m_live_cap * kTopkPicksBytes;
    } else {
        bytes += topk_round_up(m_live_cap * kTopkPicksBytes, align);
        bytes += topk_round_up(128U * sizeof(std::uint16_t), align);
        bytes += topk_round_up(128U * sizeof(std::uint16_t), align);
        bytes += topk_round_up(kRouterProjExperts, align);
        bytes += topk_round_up(kTopkMaxMLiveCap * kTopkK, align);
        bytes += topk_round_up(m_live_cap * kTopkK * 64U, align);
        bytes += kTopkFp32TileBytes;
        bytes += topk_round_up(512U, align);  // L1 handoff wgt_raw staging (up to 32 groups x 4 rows x 4 B)
    }
    return bytes + align;
}

struct RectInfo {
    bool is_rect = false;
    std::uint32_t x0 = 0U;
    std::uint32_t y0 = 0U;
    std::uint32_t w = 1U;
};

RectInfo detect_row_major_rect(const std::vector<CoreCoord>& cores) {
    if (cores.empty()) {
        return {};
    }
    const std::uint32_t x0 = static_cast<std::uint32_t>(cores[0].x);
    const std::uint32_t y0 = static_cast<std::uint32_t>(cores[0].y);
    std::uint32_t w = 1U;
    while (w < cores.size() && cores[w].y == y0 && cores[w].x == x0 + w) {
        ++w;
    }
    if (cores.size() % w != 0U) {
        return {};
    }
    for (std::size_t cid = 0U; cid < cores.size(); ++cid) {
        const std::uint32_t ex = x0 + static_cast<std::uint32_t>(cid % w);
        const std::uint32_t ey = y0 + static_cast<std::uint32_t>(cid / w);
        if (cores[cid].x != ex || cores[cid].y != ey) {
            return {};
        }
    }
    return RectInfo{.is_rect = true, .x0 = x0, .y0 = y0, .w = w};
}

// Selects a single 2x8 contiguous rectangle of 16 cores (1 CoreRange) at columns [x0, x0+1], y=0..7 when it fits
// on the device, dramatically reducing tt-metal fast-dispatch packet count vs 8-range Direct16c.
std::optional<std::vector<CoreCoord>> try_rect_16c(const DenseStreamDeviceInfo& dev_info, std::size_t x0) {
    if (x0 + 1U >= dev_info.grid_x || dev_info.grid_y < 8U) {
        return std::nullopt;
    }
    std::vector<CoreCoord> cores;
    cores.reserve(16U);
    for (std::size_t y = 0U; y < 8U; ++y) {
        cores.emplace_back(x0, y);
        cores.emplace_back(x0 + 1U, y);
    }
    return cores;
}

// Selects a single 8x2 contiguous rectangle of 16 cores (1 CoreRange) at x=0..7, y=[y0, y0+1] when it fits
// (disjoint from 8x8 bfp4_expert_gate_up at x=0..7, y=0..7 and 2x8 expert_shared at x=8..9, y=0..7).
std::optional<std::vector<CoreCoord>> try_rect_8x2_16c(const DenseStreamDeviceInfo& dev_info, std::size_t y0) {
    if (dev_info.grid_x < 8U || y0 + 1U >= dev_info.grid_y) {
        return std::nullopt;
    }
    std::vector<CoreCoord> cores;
    cores.reserve(16U);
    for (std::size_t y = y0; y < y0 + 2U; ++y) {
        for (std::size_t x = 0U; x < 8U; ++x) {
            cores.emplace_back(x, y);
        }
    }
    return cores;
}

enum class RouterRectMode : std::uint8_t {
    None = 0,
    Rect2x8AtX2 = 1,
    Rect8x2AtY8 = 2,
};

RouterProjPlan plan_router_proj_with_rect(
    std::uint32_t k,
    const DenseStreamDeviceInfo& info,
    const RouterProjConfig& pcfg,
    ttnn::DataType w_dtype,
    ttnn::DataType out_dtype,
    RouterRectMode rect_mode) {
    RouterProjPlan p = plan_router_proj(k, kRouterProjN, info, pcfg, w_dtype, out_dtype);
    if (p.total_cores == 16U) {
        std::optional<std::vector<CoreCoord>> rect;
        if (rect_mode == RouterRectMode::Rect2x8AtX2) {
            rect = try_rect_16c(info, 2U);
        } else if (rect_mode == RouterRectMode::Rect8x2AtY8) {
            rect = try_rect_8x2_16c(info, 8U);
        }
        if (rect.has_value()) {
            p.cores = std::move(*rect);
            for (std::uint32_t ni = 0U; ni < p.nt; ++ni) {
                p.reducer_cores[ni] = p.cores[ni];
            }
        }
    }
    return p;
}

struct RouterProjBaseInputs {
    MathFidelity fidelity = MathFidelity::HiFi4;
    std::uint32_t fallback_m_live = 1U;
    std::optional<WeightFormat> weight_format = std::nullopt;
    std::uint32_t k = kRouterProjK;
    RouterRectMode rect_mode = RouterRectMode::None;
    const Tensor* x = nullptr;
    const Tensor* w_packed = nullptr;
    const Tensor* probs_out = nullptr;
    const Tensor* shared_gate_out = nullptr;
    const Tensor* live_rows = nullptr;
    const Tensor* logits_out = nullptr;
};

struct RouterProjTopkFusedInputs {
    std::uint32_t layer = 0U;
    std::uint32_t m_live_cap = 1U;
    bool has_b_tables = false;
    std::uint32_t groups = 0U;
    bool pad_with_last = false;
    bool clear_unused_rows = false;
    const Tensor* slot_map = nullptr;
    const Tensor* eligibility = nullptr;
    const Tensor* picks_out = nullptr;
    const Tensor* idx = nullptr;
    const Tensor* group_weights = nullptr;
    const std::vector<CoreCoord>* signal_shared_cores = nullptr;
    bool signal_gate_up = false;
    bool gate_up_use_mcast = false;
    std::uint32_t gate_up_mcast_start_xy = 0U;
    std::uint32_t gate_up_mcast_end_xy = 0U;
    const std::vector<CoreCoord>* gate_up_cores = nullptr;
};

ProgramDescriptor build_router_proj_descriptor(
    const RouterProjBaseInputs& base, const RouterProjTopkFusedInputs* topk = nullptr) {
    auto* dev = base.x->device();
    const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
    const RouterProjConfig cfg{
        .fidelity = base.fidelity,
        .m_live = base.fallback_m_live,
        .weight_format = base.weight_format,
    };
    const ttnn::DataType out_dtype = base.probs_out != nullptr ? base.probs_out->dtype() : ttnn::DataType::FLOAT32;
    const RouterProjPlan p =
        plan_router_proj_with_rect(base.k, info, cfg, base.w_packed->dtype(), out_dtype, base.rect_mode);
    const XShardInfo x_info = inspect_x(*base.x, p);

    const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores).merge_ranges();
    const bool has_live = base.live_rows != nullptr;
    const bool live_is_dram = has_live && base.live_rows->memory_config().buffer_type() == BufferType::DRAM;
    const bool has_logits_out = base.logits_out != nullptr;

    constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
    constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
    constexpr std::uint32_t cb_part = tt::CBIndex::c_2;
    constexpr std::uint32_t cb_recv = tt::CBIndex::c_3;
    constexpr std::uint32_t cb_max_recv = tt::CBIndex::c_4;
    constexpr std::uint32_t cb_gmax = tt::CBIndex::c_5;
    constexpr std::uint32_t cb_sum_recv = tt::CBIndex::c_6;
    constexpr std::uint32_t cb_inv_sum = tt::CBIndex::c_7;
    constexpr std::uint32_t cb_logits = tt::CBIndex::c_8;
    constexpr std::uint32_t cb_exp = tt::CBIndex::c_9;
    constexpr std::uint32_t cb_local_max = tt::CBIndex::c_10;
    constexpr std::uint32_t cb_local_sum = tt::CBIndex::c_11;
    constexpr std::uint32_t cb_live = tt::CBIndex::c_12;
    constexpr std::uint32_t cb_logits_out = tt::CBIndex::c_13;
    constexpr std::uint32_t cb_bcast = tt::CBIndex::c_14;
    constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
    constexpr std::uint32_t cb_topk_probs = tt::CBIndex::c_17;
    constexpr std::uint32_t cb_topk_scratch = tt::CBIndex::c_18;

    constexpr std::uint32_t sem_recv = 0U;
    constexpr std::uint32_t sem_max_gather = 1U;
    constexpr std::uint32_t sem_gmax = 2U;
    constexpr std::uint32_t sem_sum_gather = 3U;
    constexpr std::uint32_t sem_inv_sum = 4U;
    constexpr std::uint32_t sem_topk_gather = 5U;

    constexpr std::uint32_t fp32_tile = 4096U;
    constexpr std::uint32_t bf16_tile = 2048U;
    constexpr std::uint32_t expert_tiles = 8U;
    const tt::DataFormat w_fmt = to_data_format(base.w_packed->dtype());
    const std::uint32_t w_tile = detail::dense_stream_tile_bytes(base.w_packed->dtype());
    const std::uint32_t align = topk != nullptr ? topk_noc_alignment() : 0U;

    ProgramDescriptor desc;
    auto add_cb = [&](std::uint32_t idx, std::uint32_t total_size, tt::DataFormat fmt, std::uint32_t page) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = total_size,
            .core_ranges = worker_crs,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<std::uint8_t>(idx),
                .data_format = fmt,
                .page_size = page,
                .tile = std::nullopt,
                .face_geometry = std::nullopt}}},
            .remote_format_descriptors = {},
        });
    };

    // Allocate all remote-targeted CBs first on worker_crs with identical sizes so their L1 base addresses
    // are invariant across cores and trace replays.
    add_cb(cb_recv, p.total_cores * fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_max_recv, (expert_tiles - 1U) * fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_gmax, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_sum_recv, (expert_tiles - 1U) * fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_inv_sum, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    if (topk != nullptr) {
        const std::uint32_t topk_probs_bytes = topk->m_live_cap * 1024U;
        add_cb(cb_topk_probs, topk_probs_bytes, tt::DataFormat::Float32, topk_probs_bytes);
    }

    // Local working CBs.
    add_cb(cb_w, p.ring_depth * p.sbw * p.kt_per_worker * w_tile, w_fmt, w_tile);
    add_cb(cb_part, p.nt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_logits, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_exp, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_local_max, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_local_sum, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_bcast, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    add_cb(cb_out, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    if (has_logits_out) {
        add_cb(cb_logits_out, fp32_tile, tt::DataFormat::Float32, fp32_tile);
    }
    if (topk != nullptr) {
        const std::uint32_t topk_scratch_bytes = topk_scratch_cb_bytes(topk->m_live_cap, topk->has_b_tables, align);
        add_cb(cb_topk_scratch, topk_scratch_bytes, tt::DataFormat::UInt32, topk_scratch_bytes);
    }

    // Activation x and optional live_rows scratch last (never shift remote-targeted CB addresses).
    if (x_info.mode == 1U) {
        desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_x, *base.x));
    } else {
        add_cb(cb_x, p.kt_per_worker * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
    }
    if (has_live) {
        add_cb(cb_live, 64U, tt::DataFormat::RawUInt32, 64U);
    }

    for (const std::uint32_t sem_id : {sem_recv, sem_max_gather, sem_gmax, sem_sum_gather, sem_inv_sum}) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_id, .core_ranges = worker_crs, .initial_value = 0});
    }
    if (topk != nullptr) {
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = sem_topk_gather, .core_ranges = worker_crs, .initial_value = 0});
        if (topk->signal_gate_up && topk->gate_up_use_mcast) {
            for (const std::uint32_t sid : {6U, 7U, 8U, 9U}) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sid, .core_ranges = worker_crs, .initial_value = 0});
            }
        }
    }

    const RectInfo rect = detect_row_major_rect(p.cores);

    // Kernel 0: NCRISC (NOC_0) worker-contiguous K-sharded DRAM weight reader.
    KernelDescriptor reader;
    reader.kernel_source = router_proj_kernels::reader;
    reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    reader.core_ranges = worker_crs;
    reader.compile_time_args = {
        cb_w,
        p.ns,
        p.sbw,
        p.kt_per_worker,
        w_tile,
        p.cores_per_bank,
        p.nt,
        rect.is_rect ? 1U : 0U,
        rect.x0,
        rect.y0,
        rect.w,
    };
    reader.emplace_common_runtime_args({base.w_packed->buffer()});
    reader.config = ReaderConfigDescriptor{};

    const bool allow_half_live = (topk == nullptr) ? true : (topk->m_live_cap > 4U);
    const std::string half_live_prefix =
        allow_half_live ? "#define TTIOM_ALLOW_HALF_LIVE 1\n" : "#define TTIOM_ALLOW_HALF_LIVE 0\n";

    const std::size_t n_sig =
        (topk != nullptr && topk->signal_shared_cores != nullptr) ? topk->signal_shared_cores->size() : 0U;
    const std::size_t n_gu_cores =
        (topk != nullptr && topk->signal_gate_up && topk->gate_up_cores != nullptr) ? topk->gate_up_cores->size() : 0U;
    const std::uint32_t gu_cores_common_base =
        6U + p.nt + (topk != nullptr ? (8U + static_cast<std::uint32_t>(n_sig)) : 0U);
    const std::uint32_t x_shard_common_base =
        gu_cores_common_base + ((topk != nullptr && topk->signal_gate_up && !topk->gate_up_use_mcast)
                                    ? static_cast<std::uint32_t>(n_gu_cores)
                                    : 0U);

    // Kernel 1: BRISC (NOC_1) writer (+ optional fused L1 top-8 epilogue and shared_gate semaphore signal).
    KernelDescriptor writer;
    if (topk != nullptr) {
        writer.kernel_source = half_live_prefix + "#define ROUTER_PROJ_FUSE_TOPK 1\n" +
                               route_topk_kernels::route_topk_common + "\n" + router_proj_kernels::writer;
    } else {
        writer.kernel_source = half_live_prefix + router_proj_kernels::writer;
    }
    writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    writer.core_ranges = worker_crs;
    writer.compile_time_args = {
        cb_x,
        cb_part,
        cb_recv,
        cb_max_recv,
        cb_gmax,
        cb_sum_recv,
        cb_inv_sum,
        cb_local_max,
        cb_local_sum,
        cb_bcast,
        cb_out,
        cb_logits_out,
        cb_live,
        p.nt,
        p.sbw,
        p.ns,
        p.kt_per_worker,
        p.total_cores,
        x_info.mode,
        x_info.tiles_per_shard,
        has_live ? 1U : 0U,
        live_is_dram ? 1U : 0U,
        has_logits_out ? 1U : 0U,
        sem_recv,
        sem_max_gather,
        sem_gmax,
        sem_sum_gather,
        sem_inv_sum,
        rect.is_rect ? 1U : 0U,
        rect.x0,
        rect.y0,
        rect.w,
        x_shard_common_base,
    };
    const Buffer& dummy_buf = base.probs_out != nullptr ? *base.probs_out->buffer() : *topk->picks_out->buffer();
    TensorAccessorArgs(x_info.mode == 0U ? *base.x->buffer() : dummy_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(base.probs_out != nullptr ? *base.probs_out->buffer() : dummy_buf)
        .append_to(writer.compile_time_args);
    TensorAccessorArgs(*base.shared_gate_out->buffer()).append_to(writer.compile_time_args);
    TensorAccessorArgs(has_logits_out ? *base.logits_out->buffer() : dummy_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(has_live ? *base.live_rows->buffer() : dummy_buf).append_to(writer.compile_time_args);

    if (topk != nullptr) {
        writer.compile_time_args.push_back(cb_topk_probs);
        writer.compile_time_args.push_back(cb_topk_scratch);
        writer.compile_time_args.push_back(sem_topk_gather);
        writer.compile_time_args.push_back(topk->m_live_cap);
        writer.compile_time_args.push_back(topk->has_b_tables ? 1U : 0U);
        writer.compile_time_args.push_back(topk->groups);
        writer.compile_time_args.push_back(align);
        writer.compile_time_args.push_back(n_sig == 0U ? 0U : 1U);
        writer.compile_time_args.push_back(kExpertSharedGateSem);
        writer.compile_time_args.push_back(static_cast<std::uint32_t>(n_sig));
        writer.compile_time_args.push_back(topk->signal_gate_up ? 1U : 0U);
        writer.compile_time_args.push_back(kBfp4ExpertGateUpRouterSem);
        writer.compile_time_args.push_back(topk->gate_up_use_mcast ? 1U : 0U);
        writer.compile_time_args.push_back(topk->gate_up_mcast_start_xy);
        writer.compile_time_args.push_back(topk->gate_up_mcast_end_xy);
        writer.compile_time_args.push_back(static_cast<std::uint32_t>(n_gu_cores));
        writer.compile_time_args.push_back(gu_cores_common_base);

        TensorAccessorArgs(*topk->slot_map->buffer()).append_to(writer.compile_time_args);
        TensorAccessorArgs(*topk->eligibility->buffer()).append_to(writer.compile_time_args);
        TensorAccessorArgs(*topk->picks_out->buffer()).append_to(writer.compile_time_args);
        TensorAccessorArgs(topk->has_b_tables ? *topk->idx->buffer() : *topk->picks_out->buffer())
            .append_to(writer.compile_time_args);
        TensorAccessorArgs(topk->has_b_tables ? *topk->group_weights->buffer() : *topk->picks_out->buffer())
            .append_to(writer.compile_time_args);
    }
    writer.config = WriterConfigDescriptor{};

    writer.common_runtime_args.reserve(x_shard_common_base + (x_info.mode == 2U ? x_info.shard_cores.size() : 0U));
    writer.common_runtime_args.push_back(base.x->buffer()->address());
    writer.common_runtime_args.push_back(base.probs_out != nullptr ? base.probs_out->buffer()->address() : 0U);
    writer.common_runtime_args.push_back(base.shared_gate_out->buffer()->address());
    writer.common_runtime_args.push_back(has_logits_out ? base.logits_out->buffer()->address() : 0U);
    writer.common_runtime_args.push_back(has_live ? base.live_rows->buffer()->address() : 0U);
    writer.common_runtime_args.push_back(base.fallback_m_live);
    for (std::uint32_t ni = 0U; ni < p.nt; ++ni) {
        writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.reducer_cores[ni])));
    }
    if (topk != nullptr) {
        writer.common_runtime_args.push_back(topk->slot_map->buffer()->address());
        writer.common_runtime_args.push_back(topk->eligibility->buffer()->address());
        writer.common_runtime_args.push_back(topk->picks_out->buffer()->address());
        writer.common_runtime_args.push_back(topk->has_b_tables ? topk->idx->buffer()->address() : 0U);
        writer.common_runtime_args.push_back(topk->has_b_tables ? topk->group_weights->buffer()->address() : 0U);
        writer.common_runtime_args.push_back(topk->layer);
        writer.common_runtime_args.push_back(topk->pad_with_last ? 1U : 0U);
        writer.common_runtime_args.push_back(topk->clear_unused_rows ? 1U : 0U);
        if (topk->signal_shared_cores != nullptr) {
            for (const CoreCoord& sc : *topk->signal_shared_cores) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(sc)));
            }
        }
        if (topk->signal_gate_up && !topk->gate_up_use_mcast && topk->gate_up_cores != nullptr) {
            for (const CoreCoord& gc : *topk->gate_up_cores) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(gc)));
            }
        }
    }
    if (x_info.mode == 2U) {
        for (const CoreCoord& sc : x_info.shard_cores) {
            writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(sc)));
        }
    }

    // Kernel 2: TRISC FP32 split-K matmul + deterministic FP32 reduction + distributed FP32 SFPU softmax.
    KernelDescriptor compute;
    compute.kernel_source = half_live_prefix + router_proj_kernels::compute;
    compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    compute.core_ranges = worker_crs;
    compute.compile_time_args = {
        cb_x,
        cb_w,
        cb_part,
        cb_recv,
        cb_max_recv,
        cb_gmax,
        cb_sum_recv,
        cb_inv_sum,
        cb_logits,
        cb_exp,
        cb_local_max,
        cb_local_sum,
        cb_bcast,
        cb_out,
        cb_logits_out,
        cb_live,
        p.nt,
        p.sbw,
        p.ns,
        p.kt_per_worker,
        p.total_cores,
        has_live ? 1U : 0U,
        has_logits_out ? 1U : 0U,
        rect.is_rect ? 1U : 0U,
        rect.x0,
        rect.y0,
        rect.w,
    };
    compute.common_runtime_args = {base.fallback_m_live};
    ComputeConfigDescriptor cc{
        .math_fidelity = p.fidelity, .fp32_dest_acc_en = true, .unpack_to_dest_mode = {}, .math_approx_mode = false};
    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_max_recv] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_gmax] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_sum_recv] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_inv_sum] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_logits] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_exp] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_local_max] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[cb_local_sum] = UnpackToDestMode::UnpackToDestFp32;
    compute.config = cc;

    if (!rect.is_rect) {
        for (std::uint32_t cid = 0U; cid < p.total_cores; ++cid) {
            const CoreCoord c = p.cores[cid];
            reader.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid});
            writer.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid});
            compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid});
        }
    }

    desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    return desc;
}

void override_router_proj_runtime_args(
    Program& program, const RouterProjBaseInputs& base, const RouterProjTopkFusedInputs* topk = nullptr) {
    constexpr KernelHandle kReaderKernel = 0U;
    constexpr KernelHandle kWriterKernel = 1U;
    constexpr KernelHandle kComputeKernel = 2U;

    auto* dev = base.x->device();
    const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
    const RouterProjConfig cfg{
        .fidelity = base.fidelity,
        .m_live = base.fallback_m_live,
        .weight_format = base.weight_format,
    };
    const ttnn::DataType out_dtype = base.probs_out != nullptr ? base.probs_out->dtype() : ttnn::DataType::FLOAT32;
    const RouterProjPlan p =
        plan_router_proj_with_rect(base.k, info, cfg, base.w_packed->dtype(), out_dtype, base.rect_mode);
    const XShardInfo x_info = inspect_x(*base.x, p);
    const CoreRangeSet router_crs = detail::cores_to_range_set(p.cores);

    if (x_info.mode == 1U) {
        for (const auto& cb : program.circular_buffers()) {
            if (cb->buffer_indices().contains(static_cast<std::uint8_t>(tt::CBIndex::c_0)) &&
                cb->core_ranges().intersects(router_crs)) {
                UpdateDynamicCircularBufferAddress(program, cb->id(), *base.x->buffer());
                break;
            }
        }
    }

    GetCommonRuntimeArgs(program, kReaderKernel)[0] = base.w_packed->buffer()->address();
    GetCommonRuntimeArgs(program, kComputeKernel)[0] = base.fallback_m_live;

    auto& w_common = GetCommonRuntimeArgs(program, kWriterKernel);
    w_common[0] = base.x->buffer()->address();
    w_common[1] = base.probs_out != nullptr ? base.probs_out->buffer()->address() : 0U;
    w_common[2] = base.shared_gate_out->buffer()->address();
    w_common[3] = base.logits_out != nullptr ? base.logits_out->buffer()->address() : 0U;
    w_common[4] = base.live_rows != nullptr ? base.live_rows->buffer()->address() : 0U;
    w_common[5] = base.fallback_m_live;

    if (topk != nullptr) {
        const std::uint32_t topk_base = 6U + p.nt;
        w_common[topk_base + 0U] = topk->slot_map->buffer()->address();
        w_common[topk_base + 1U] = topk->eligibility->buffer()->address();
        w_common[topk_base + 2U] = topk->picks_out->buffer()->address();
        w_common[topk_base + 3U] = topk->has_b_tables ? topk->idx->buffer()->address() : 0U;
        w_common[topk_base + 4U] = topk->has_b_tables ? topk->group_weights->buffer()->address() : 0U;
        w_common[topk_base + 5U] = topk->layer;
        w_common[topk_base + 6U] = topk->pad_with_last ? 1U : 0U;
        w_common[topk_base + 7U] = topk->clear_unused_rows ? 1U : 0U;
    }
}

struct RouterProjDeviceOperation {
    struct operation_attributes_t {
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t fallback_m_live = 1;  // runtime arg only; excluded from compute_program_hash
        std::optional<WeightFormat> weight_format = std::nullopt;
        std::uint32_t k = kRouterProjK;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_packed;
        const Tensor& probs_out;
        const Tensor& shared_gate_out;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> logits_out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static RouterProjBaseInputs make_base_inputs(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return RouterProjBaseInputs{
            .fidelity = attrs.fidelity,
            .fallback_m_live = attrs.fallback_m_live,
            .weight_format = attrs.weight_format,
            .k = attrs.k,
            .rect_mode = RouterRectMode::None,
            .x = &args.x,
            .w_packed = &args.w_packed,
            .probs_out = &args.probs_out,
            .shared_gate_out = &args.shared_gate_out,
            .live_rows = args.live_rows_table.has_value() ? &*args.live_rows_table : nullptr,
            .logits_out = args.logits_out.has_value() ? &*args.logits_out : nullptr,
        };
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*probs_out*/) {
            return build_router_proj_descriptor(make_base_inputs(attrs, args));
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*probs_out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            override_router_proj_runtime_args(program, make_base_inputs(attrs, args));
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (args.x.device() == nullptr || args.w_packed.device() == nullptr || args.probs_out.device() == nullptr ||
            args.shared_gate_out.device() == nullptr || args.x.device() != args.w_packed.device() ||
            args.x.device() != args.probs_out.device() || args.x.device() != args.shared_gate_out.device()) {
            throw std::invalid_argument(
                "router_proj: x, w_packed, probs_out, and shared_gate_out must be on the same device");
        }
        if (args.live_rows_table.has_value() && args.live_rows_table->device() != args.x.device()) {
            throw std::invalid_argument("router_proj: live_rows_table must be on the same device");
        }
        if (args.logits_out.has_value() && args.logits_out->device() != args.x.device()) {
            throw std::invalid_argument("router_proj: logits_out must be on the same device");
        }

        if (args.x.layout() != Layout::TILE || args.w_packed.layout() != Layout::TILE ||
            args.probs_out.layout() != Layout::TILE || args.shared_gate_out.layout() != Layout::TILE) {
            throw std::invalid_argument(
                "router_proj: x, w_packed, probs_out, and shared_gate_out must have TILE layout");
        }
        if (args.logits_out.has_value() && args.logits_out->layout() != Layout::TILE) {
            throw std::invalid_argument("router_proj: logits_out must have TILE layout");
        }

        if (args.x.dtype() != ttnn::DataType::BFLOAT16) {
            throw std::invalid_argument("router_proj: x dtype must be BFLOAT16");
        }
        if (args.probs_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("router_proj: probs_out dtype must be FLOAT32");
        }
        if (args.shared_gate_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("router_proj: shared_gate_out dtype must be FLOAT32");
        }
        if (args.logits_out.has_value() && args.logits_out->dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("router_proj: logits_out dtype must be FLOAT32");
        }

        // Aliasing checks.
        if (args.probs_out.buffer() == args.x.buffer() || args.probs_out.buffer() == args.w_packed.buffer() ||
            args.probs_out.buffer() == args.shared_gate_out.buffer()) {
            throw std::invalid_argument("router_proj: probs_out must not alias x, w_packed, or shared_gate_out");
        }
        if (args.shared_gate_out.buffer() == args.x.buffer() ||
            args.shared_gate_out.buffer() == args.w_packed.buffer()) {
            throw std::invalid_argument("router_proj: shared_gate_out must not alias x or w_packed");
        }
        if (args.logits_out.has_value() &&
            (args.logits_out->buffer() == args.x.buffer() || args.logits_out->buffer() == args.w_packed.buffer() ||
             args.logits_out->buffer() == args.probs_out.buffer() ||
             args.logits_out->buffer() == args.shared_gate_out.buffer())) {
            throw std::invalid_argument("router_proj: logits_out must not alias other tensors");
        }

        const auto& x_shape = args.x.logical_shape();
        const auto& w_shape = args.w_packed.logical_shape();
        const auto& probs_shape = args.probs_out.logical_shape();
        const auto& sg_shape = args.shared_gate_out.logical_shape();
        validate_unit_batch_dims(x_shape, "x");
        validate_unit_batch_dims(w_shape, "w_packed");
        validate_unit_batch_dims(probs_shape, "probs_out");
        validate_unit_batch_dims(sg_shape, "shared_gate_out");

        if (x_shape[-2] != kRouterProjTile || x_shape[-1] != attrs.k) {
            throw std::invalid_argument("router_proj: x shape must be [..., 32, K]");
        }
        if (w_shape[-2] != kRouterProjN || w_shape[-1] != attrs.k) {
            throw std::invalid_argument("router_proj: w_packed shape must be [..., 288, K]");
        }
        if (probs_shape[-2] != kRouterProjTile || probs_shape[-1] != kRouterProjExperts) {
            throw std::invalid_argument("router_proj: probs_out shape must be [..., 32, 256]");
        }
        if (sg_shape[-2] != kRouterProjTile || sg_shape[-1] != 1U) {
            throw std::invalid_argument("router_proj: shared_gate_out shape must be [..., 32, 1]");
        }

        auto* dev = args.x.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        RouterProjConfig cfg{
            .fidelity = attrs.fidelity,
            .m_live = attrs.fallback_m_live,
            .weight_format = attrs.weight_format,
        };
        const RouterProjPlan plan =
            plan_router_proj(attrs.k, kRouterProjN, info, cfg, args.w_packed.dtype(), args.probs_out.dtype());

        const MemoryConfig expected_w_mc = router_proj_weight_memory_config(plan, *dev);
        if (args.w_packed.memory_config() != expected_w_mc) {
            throw std::invalid_argument(
                "router_proj: w_packed memory config does not match router_proj_weight_memory_config");
        }
        (void)inspect_x(args.x, plan);

        if (!is_dram_interleaved(args.probs_out)) {
            throw std::invalid_argument("router_proj: probs_out must be DRAM INTERLEAVED");
        }
        if (!is_dram_interleaved(args.shared_gate_out)) {
            throw std::invalid_argument("router_proj: shared_gate_out must be DRAM INTERLEAVED");
        }
        if (args.logits_out.has_value()) {
            const auto& l_shape = args.logits_out->logical_shape();
            validate_unit_batch_dims(l_shape, "logits_out");
            if (l_shape[-2] != kRouterProjTile || l_shape[-1] != kRouterProjExperts) {
                throw std::invalid_argument("router_proj: logits_out shape must be [..., 32, 256]");
            }
            if (!is_dram_interleaved(*args.logits_out)) {
                throw std::invalid_argument("router_proj: logits_out must be DRAM INTERLEAVED");
            }
        }
        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            if (lr.dtype() != ttnn::DataType::UINT32) {
                throw std::invalid_argument("router_proj: live_rows_table dtype must be UINT32");
            }
            if (lr.layout() != Layout::ROW_MAJOR) {
                throw std::invalid_argument("router_proj: live_rows_table layout must be ROW_MAJOR");
            }
            if (lr.logical_shape().volume() != 1U) {
                throw std::invalid_argument("router_proj: live_rows_table must have volume 1");
            }
            if (lr.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
                throw std::invalid_argument("router_proj: live_rows_table must be INTERLEAVED");
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.probs_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.probs_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        // fallback_m_live is passed as a runtime arg and intentionally excluded from the program hash.
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.fidelity,
            attrs.weight_format,
            attrs.k,
            args.x.dtype(),
            args.x.memory_config(),
            args.w_packed.dtype(),
            args.w_packed.memory_config(),
            args.probs_out.dtype(),
            args.probs_out.memory_config(),
            args.shared_gate_out.dtype(),
            args.shared_gate_out.memory_config(),
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{},
            args.logits_out.has_value(),
            args.logits_out.has_value() ? args.logits_out->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void router_proj(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_packed,
    const ttnn::Tensor& probs_out,
    const ttnn::Tensor& shared_gate_out,
    const RouterProjConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> logits_out) {
    if (x.device() == nullptr || w_packed.device() == nullptr || probs_out.device() == nullptr ||
        shared_gate_out.device() == nullptr) {
        throw std::invalid_argument("router_proj: x, w_packed, probs_out, and shared_gate_out must be on a device");
    }
    if (cfg.m_live == 0U || cfg.m_live > kRouterProjTile) {
        throw std::invalid_argument("router_proj: cfg.m_live must be in [1, 32]");
    }
    const auto& x_shape = x.logical_shape();
    validate_unit_batch_dims(x_shape, "x");
    if (x_shape[-1] != kRouterProjK) {
        throw std::invalid_argument("router_proj: x width K must be 2048");
    }

    RouterProjDeviceOperation::operation_attributes_t attrs{
        .fidelity = cfg.fidelity,
        .fallback_m_live = cfg.m_live,
        .weight_format = cfg.weight_format,
        .k = kRouterProjK,
    };
    RouterProjDeviceOperation::tensor_args_t args{
        .x = x,
        .w_packed = w_packed,
        .probs_out = probs_out,
        .shared_gate_out = shared_gate_out,
        .live_rows_table = std::move(live_rows_table),
        .logits_out = std::move(logits_out),
    };
    (void)ttnn::device_operation::launch<RouterProjDeviceOperation>(attrs, args);
}

namespace {

void validate_topk_dram_interleaved(const Tensor& t, const char* name, IDevice* expected_dev) {
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.device() == nullptr || t.buffer() == nullptr) {
        throw std::invalid_argument(std::string("router_proj_topk: ") + name + " must be a device tensor");
    }
    if (expected_dev != nullptr && t.device() != expected_dev) {
        throw std::invalid_argument(std::string("router_proj_topk: ") + name + " must reside on the same device as x");
    }
    if (t.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED ||
        t.memory_config().buffer_type() != BufferType::DRAM) {
        throw std::invalid_argument(std::string("router_proj_topk: ") + name + " must be DRAM INTERLEAVED");
    }
}

void validate_topk_rm(const Tensor& t, DataType dt, const char* name) {
    if (t.dtype() != dt) {
        throw std::invalid_argument(std::string("router_proj_topk: ") + name + " has wrong dtype");
    }
    if (t.layout() != Layout::ROW_MAJOR) {
        throw std::invalid_argument(std::string("router_proj_topk: ") + name + " must have ROW_MAJOR layout");
    }
    if (t.padded_shape() != t.logical_shape()) {
        throw std::invalid_argument(
            std::string("router_proj_topk: ") + name + " padded_shape must match logical_shape");
    }
}

struct ValidatedRouterProjTopk {
    RouterProjPlan plan;
    XShardInfo x_info;
    std::uint32_t groups = 0U;
};

ValidatedRouterProjTopk validate_router_proj_topk_args(
    const Tensor& x,
    const Tensor& w_packed,
    const Tensor& shared_gate_out,
    const Tensor& live_rows,
    const Tensor& slot_map,
    const Tensor& eligibility,
    const Tensor& picks_out,
    const std::optional<RouteTopkBTable>& b_tables,
    const RouterProjConfig& proj_cfg,
    const RouteTopkConfig& route_cfg) {
    if (proj_cfg.m_live == 0U || proj_cfg.m_live > kRouterProjTile) {
        throw std::invalid_argument("router_proj_topk: proj_cfg.m_live must be in [1, 32]");
    }
    if (route_cfg.layer >= kTopkNumLayers) {
        throw std::invalid_argument("router_proj_topk: route_cfg.layer must be in [0, 40]");
    }
    if (route_cfg.k != kTopkK) {
        throw std::invalid_argument("router_proj_topk: route_cfg.k must be 8");
    }
    if (route_cfg.m_live_cap == 0U || route_cfg.m_live_cap > kTopkMaxMLiveCap) {
        throw std::invalid_argument("router_proj_topk: route_cfg.m_live_cap must be in [1, 16]");
    }

    if (x.storage_type() != ttnn::StorageType::DEVICE || x.device() == nullptr || x.buffer() == nullptr ||
        w_packed.storage_type() != ttnn::StorageType::DEVICE || w_packed.device() == nullptr ||
        w_packed.buffer() == nullptr || shared_gate_out.storage_type() != ttnn::StorageType::DEVICE ||
        shared_gate_out.device() == nullptr || shared_gate_out.buffer() == nullptr) {
        throw std::invalid_argument("router_proj_topk: x, w_packed, and shared_gate_out must be device tensors");
    }
    auto* dev = x.device();
    if (w_packed.device() != dev || shared_gate_out.device() != dev) {
        throw std::invalid_argument("router_proj_topk: x, w_packed, and shared_gate_out must be on the same device");
    }

    if (x.layout() != Layout::TILE || w_packed.layout() != Layout::TILE || shared_gate_out.layout() != Layout::TILE) {
        throw std::invalid_argument("router_proj_topk: x, w_packed, and shared_gate_out must have TILE layout");
    }
    if (x.dtype() != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument("router_proj_topk: x dtype must be BFLOAT16");
    }
    if (shared_gate_out.dtype() != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("router_proj_topk: shared_gate_out dtype must be FLOAT32");
    }
    if (shared_gate_out.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("router_proj_topk: shared_gate_out must be INTERLEAVED");
    }

    const auto& x_shape = x.logical_shape();
    const auto& w_shape = w_packed.logical_shape();
    const auto& sg_shape = shared_gate_out.logical_shape();
    validate_unit_batch_dims(x_shape, "x");
    validate_unit_batch_dims(w_shape, "w_packed");
    validate_unit_batch_dims(sg_shape, "shared_gate_out");
    if (x_shape[-2] != kRouterProjTile || x_shape[-1] != kRouterProjK) {
        throw std::invalid_argument("router_proj_topk: x shape must be [..., 32, 2048]");
    }
    if (w_shape[-2] != kRouterProjN || w_shape[-1] != kRouterProjK) {
        throw std::invalid_argument("router_proj_topk: w_packed shape must be [..., 288, 2048]");
    }
    if (sg_shape[-2] != kRouterProjTile || sg_shape[-1] != 1U) {
        throw std::invalid_argument("router_proj_topk: shared_gate_out shape must be [..., 32, 1]");
    }

    const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
    const RouterProjPlan plan =
        plan_router_proj(kRouterProjK, kRouterProjN, info, proj_cfg, w_packed.dtype(), ttnn::DataType::FLOAT32);
    const std::uint64_t topk_probs_bytes = std::uint64_t{route_cfg.m_live_cap} * 1024ULL;
    const std::uint64_t topk_scratch_bytes =
        topk_scratch_cb_bytes(route_cfg.m_live_cap, b_tables.has_value(), topk_noc_alignment());
    if (plan.cb_bytes - kTopkFp32TileBytes + topk_probs_bytes + topk_scratch_bytes > info.l1_available_bytes) {
        throw std::invalid_argument("router_proj_topk: circular buffers exceed available L1");
    }
    if (w_packed.memory_config() != router_proj_weight_memory_config(plan, *dev)) {
        throw std::invalid_argument(
            "router_proj_topk: w_packed memory config does not match router_proj_weight_memory_config");
    }
    const XShardInfo x_info = inspect_x(x, plan);

    if (live_rows.storage_type() != ttnn::StorageType::DEVICE || live_rows.device() != dev ||
        live_rows.buffer() == nullptr || live_rows.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("router_proj_topk: live_rows must be an INTERLEAVED device tensor on x's device");
    }
    validate_topk_rm(live_rows, DataType::UINT32, "live_rows");
    if (live_rows.logical_shape().rank() != 1U || live_rows.logical_shape()[0] != 1U ||
        live_rows.buffer()->page_size() != sizeof(std::uint32_t)) {
        throw std::invalid_argument("router_proj_topk: live_rows must have shape [1]");
    }

    validate_topk_dram_interleaved(slot_map, "slot_map", dev);
    validate_topk_rm(slot_map, DataType::UINT16, "slot_map");
    if (slot_map.logical_shape().rank() != 2U || slot_map.logical_shape()[0] != kTopkNumLayers ||
        slot_map.logical_shape()[1] != kRouterProjExperts || slot_map.buffer()->page_size() != kTopkSlotMapRowBytes) {
        throw std::invalid_argument("router_proj_topk: slot_map must have shape [41, 256]");
    }

    validate_topk_dram_interleaved(eligibility, "eligibility", dev);
    validate_topk_rm(eligibility, DataType::UINT32, "eligibility");
    if (eligibility.logical_shape().rank() != 1U || eligibility.logical_shape()[0] != kTopkNumLayers ||
        eligibility.buffer()->page_size() != kTopkEligibilityBytes) {
        throw std::invalid_argument("router_proj_topk: eligibility must have shape [41]");
    }

    validate_topk_dram_interleaved(picks_out, "picks_out", dev);
    validate_topk_rm(picks_out, DataType::UINT32, "picks_out");
    if (picks_out.logical_shape().rank() != 3U || picks_out.logical_shape()[0] != kTopkNumLayers ||
        picks_out.logical_shape()[1] != route_cfg.m_live_cap || picks_out.logical_shape()[2] != kTopkPicksWords ||
        picks_out.buffer()->page_size() != kTopkPicksBytes) {
        throw std::invalid_argument("router_proj_topk: picks_out must have shape [41, m_live_cap, 16]");
    }

    std::uint32_t groups = 0U;
    if (b_tables.has_value()) {
        const Tensor& idx = b_tables->idx;
        const Tensor& gw = b_tables->group_weights;
        validate_topk_dram_interleaved(idx, "b_tables.idx", dev);
        validate_topk_dram_interleaved(gw, "b_tables.group_weights", dev);
        validate_topk_rm(idx, DataType::UINT16, "b_tables.idx");
        const auto& is = idx.logical_shape();
        if (is.rank() != 4U || is[0] != 1U || is[1] != 1U || is[2] != 1U ||
            std::find(kTopkValidGroups.begin(), kTopkValidGroups.end(), is[3]) == kTopkValidGroups.end() ||
            idx.buffer()->page_size() != is[3] * sizeof(std::uint16_t)) {
            throw std::invalid_argument(
                "router_proj_topk: b_tables.idx must have shape [1, 1, 1, G] with G in {8, 16, 32, 64, 128}");
        }
        groups = is[3];

        if (gw.dtype() != DataType::FLOAT32 || gw.layout() != Layout::TILE ||
            gw.buffer()->page_size() != kTopkFp32TileBytes) {
            throw std::invalid_argument("router_proj_topk: b_tables.group_weights must be FLOAT32 TILE");
        }
        const auto& gs = gw.logical_shape();
        const auto& gp = gw.padded_shape();
        if (gs.rank() != 4U || gs[0] != 1U || gs[1] != groups || gs[2] != kRouterProjTile || gs[3] != 1U ||
            gp.rank() != 4U || gp[0] != 1U || gp[1] != groups || gp[2] != kRouterProjTile || gp[3] != kRouterProjTile) {
            throw std::invalid_argument(
                "router_proj_topk: b_tables.group_weights must have logical [1, G, 32, 1] and padded [1, G, 32, 32]");
        }
    }

    // Non-aliasing checks: outputs vs inputs and outputs vs outputs.
    const std::array<const Buffer*, 5> in_bufs = {
        x.buffer(), w_packed.buffer(), live_rows.buffer(), slot_map.buffer(), eligibility.buffer()};
    const std::array<const Buffer*, 4> out_bufs = {
        shared_gate_out.buffer(),
        picks_out.buffer(),
        b_tables.has_value() ? b_tables->idx.buffer() : nullptr,
        b_tables.has_value() ? b_tables->group_weights.buffer() : nullptr,
    };
    for (std::size_t i = 0U; i < out_bufs.size(); ++i) {
        if (out_bufs[i] == nullptr) {
            continue;
        }
        for (const Buffer* in : in_bufs) {
            if (topk_buffers_overlap(out_bufs[i], in)) {
                throw std::invalid_argument("router_proj_topk: output buffer must not alias or overlap any input");
            }
        }
        for (std::size_t j = i + 1U; j < out_bufs.size(); ++j) {
            if (out_bufs[j] != nullptr && topk_buffers_overlap(out_bufs[i], out_bufs[j])) {
                throw std::invalid_argument("router_proj_topk: output buffers must not alias or overlap each other");
            }
        }
    }

    return ValidatedRouterProjTopk{.plan = plan, .x_info = x_info, .groups = groups};
}

struct RouterProjTopkAttrs {
    MathFidelity fidelity = MathFidelity::HiFi4;
    std::uint32_t fallback_m_live = 1U;
    std::optional<WeightFormat> weight_format = std::nullopt;
    std::uint32_t layer = 0U;
    std::uint32_t m_live_cap = 1U;
    bool has_b_tables = false;
    std::uint32_t groups = 0U;
    bool pad_with_last = false;
    bool clear_unused_rows = false;
};

struct RouterProjTopkTensorArgs {
    const Tensor& x;
    const Tensor& w_packed;
    const Tensor& shared_gate_out;
    const Tensor& live_rows;
    const Tensor& slot_map;
    const Tensor& eligibility;
    const Tensor& picks_out;
    std::optional<Tensor> idx;
    std::optional<Tensor> group_weights;
};

RouterProjBaseInputs make_topk_base_inputs(
    const RouterProjTopkAttrs& attrs, const RouterProjTopkTensorArgs& args, RouterRectMode rect_mode) {
    return RouterProjBaseInputs{
        .fidelity = attrs.fidelity,
        .fallback_m_live = attrs.fallback_m_live,
        .weight_format = attrs.weight_format,
        .k = kRouterProjK,
        .rect_mode = rect_mode,
        .x = &args.x,
        .w_packed = &args.w_packed,
        .probs_out = nullptr,
        .shared_gate_out = &args.shared_gate_out,
        .live_rows = &args.live_rows,
        .logits_out = nullptr,
    };
}

RouterProjTopkFusedInputs make_topk_fused_inputs(
    const RouterProjTopkAttrs& attrs,
    const RouterProjTopkTensorArgs& args,
    const std::vector<CoreCoord>* signal_shared_cores = nullptr) {
    return RouterProjTopkFusedInputs{
        .layer = attrs.layer,
        .m_live_cap = attrs.m_live_cap,
        .has_b_tables = attrs.has_b_tables,
        .groups = attrs.groups,
        .pad_with_last = attrs.pad_with_last,
        .clear_unused_rows = attrs.clear_unused_rows,
        .slot_map = &args.slot_map,
        .eligibility = &args.eligibility,
        .picks_out = &args.picks_out,
        .idx = attrs.has_b_tables ? &*args.idx : nullptr,
        .group_weights = attrs.has_b_tables ? &*args.group_weights : nullptr,
        .signal_shared_cores = signal_shared_cores,
    };
}

struct RouterProjTopkDeviceOperation {
    using operation_attributes_t = RouterProjTopkAttrs;
    using tensor_args_t = RouterProjTopkTensorArgs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            const RouterProjBaseInputs base = make_topk_base_inputs(attrs, args, RouterRectMode::None);
            const RouterProjTopkFusedInputs topk = make_topk_fused_inputs(attrs, args);
            return build_router_proj_descriptor(base, &topk);
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            const RouterProjBaseInputs base = make_topk_base_inputs(attrs, args, RouterRectMode::None);
            const RouterProjTopkFusedInputs topk = make_topk_fused_inputs(attrs, args);
            override_router_proj_runtime_args(program, base, &topk);
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.picks_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.picks_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto opt_spec = [](const std::optional<Tensor>& t) -> std::optional<TensorSpec> {
            return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
        };
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.fidelity,
            attrs.weight_format,
            attrs.m_live_cap,
            attrs.has_b_tables,
            attrs.groups,
            args.x.tensor_spec(),
            args.w_packed.tensor_spec(),
            args.shared_gate_out.tensor_spec(),
            args.live_rows.tensor_spec(),
            args.slot_map.tensor_spec(),
            args.eligibility.tensor_spec(),
            args.picks_out.tensor_spec(),
            opt_spec(args.idx),
            opt_spec(args.group_weights));
    }
};

}  // namespace

void router_proj_topk(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_packed,
    const ttnn::Tensor& shared_gate_out,
    const ttnn::Tensor& live_rows,
    const ttnn::Tensor& slot_map,
    const ttnn::Tensor& eligibility,
    const ttnn::Tensor& picks_out,
    const std::optional<RouteTopkBTable>& b_tables,
    const RouterProjConfig& proj_cfg,
    const RouteTopkConfig& route_cfg) {
    const ValidatedRouterProjTopk v = validate_router_proj_topk_args(
        x, w_packed, shared_gate_out, live_rows, slot_map, eligibility, picks_out, b_tables, proj_cfg, route_cfg);
    const bool has_b_tables = b_tables.has_value();
    ttnn::device_operation::launch<RouterProjTopkDeviceOperation>(
        RouterProjTopkAttrs{
            .fidelity = proj_cfg.fidelity,
            .fallback_m_live = proj_cfg.m_live,
            .weight_format = proj_cfg.weight_format,
            .layer = route_cfg.layer,
            .m_live_cap = route_cfg.m_live_cap,
            .has_b_tables = has_b_tables,
            .groups = v.groups,
            .pad_with_last = has_b_tables ? b_tables->pad_with_last : false,
            .clear_unused_rows = has_b_tables ? b_tables->clear_unused_rows : false,
        },
        RouterProjTopkTensorArgs{
            .x = x,
            .w_packed = w_packed,
            .shared_gate_out = shared_gate_out,
            .live_rows = live_rows,
            .slot_map = slot_map,
            .eligibility = eligibility,
            .picks_out = picks_out,
            .idx = has_b_tables ? std::optional<Tensor>{b_tables->idx} : std::nullopt,
            .group_weights = has_b_tables ? std::optional<Tensor>{b_tables->group_weights} : std::nullopt,
        });
}

namespace {

ProgramDescriptor merge_disjoint_descriptors(ProgramDescriptor a, ProgramDescriptor b) {
    for (auto& k : b.kernels) {
        a.kernels.push_back(std::move(k));
    }
    for (auto& cb : b.cbs) {
        a.cbs.push_back(std::move(cb));
    }
    for (auto& s : b.semaphores) {
        a.semaphores.push_back(std::move(s));
    }
    return a;
}

std::vector<CoreCoord> select_bank_local_shared_cores(
    const DenseStreamDeviceInfo& dev_info,
    const std::vector<CoreCoord>& /*router_cores*/,
    const CoreRangeSet& router_crs) {
    // Single 2x8 contiguous rectangle at x=0..1, y=0..7 (1 CoreRange): 0..2 hops on NOC_0 from ALL 8 DRAM banks
    // (west banks at x=0, east banks wrapping +x from x=10) and disjoint from router_crs ({2..3, 0..7}),
    // keeping total CoreRanges at 1+1=2 for minimal fast-dispatch overhead.
    if (auto rect = try_rect_16c(dev_info, 0U); rect.has_value()) {
        const CoreRangeSet rect_crs = detail::cores_to_range_set(*rect).merge_ranges();
        if (!rect_crs.intersects(router_crs)) {
            return *rect;
        }
    }
    return select_disjoint_expert_shared_cores(dev_info, router_crs);
}

struct RouterProjTopkWithSharedDeviceOperation {
    struct operation_attributes_t {
        RouterProjTopkAttrs router;
        MathFidelity shared_fidelity = MathFidelity::HiFi4;
        std::uint32_t shared_m_live = 1U;
        std::optional<WeightFormat> shared_weight_format = std::nullopt;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_packed;
        const Tensor& shared_gate_out;
        const Tensor& live_rows;
        const Tensor& slot_map;
        const Tensor& eligibility;
        const Tensor& picks_out;
        std::optional<Tensor> idx;
        std::optional<Tensor> group_weights;
        const Tensor& shared_x;
        const Tensor& w_shared_gate;
        const Tensor& w_shared_up;
        const Tensor& w_shared_down;
        const Tensor& shared_out;
        ExpertSharedScales shared_scales;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static RouterProjTopkTensorArgs router_args(const tensor_args_t& args) {
        return RouterProjTopkTensorArgs{
            .x = args.x,
            .w_packed = args.w_packed,
            .shared_gate_out = args.shared_gate_out,
            .live_rows = args.live_rows,
            .slot_map = args.slot_map,
            .eligibility = args.eligibility,
            .picks_out = args.picks_out,
            .idx = args.idx,
            .group_weights = args.group_weights,
        };
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const RouterProjConfig pcfg{
                .fidelity = attrs.router.fidelity,
                .m_live = attrs.router.fallback_m_live,
                .weight_format = attrs.router.weight_format,
            };
            const RouterProjPlan p = plan_router_proj_with_rect(
                kRouterProjK,
                dev_info,
                pcfg,
                args.w_packed.dtype(),
                ttnn::DataType::FLOAT32,
                RouterRectMode::Rect2x8AtX2);
            const CoreRangeSet router_crs = detail::cores_to_range_set(p.cores).merge_ranges();
            const std::vector<CoreCoord> shared_cores = select_bank_local_shared_cores(dev_info, p.cores, router_crs);

            const RouterProjTopkTensorArgs r_args = router_args(args);
            const RouterProjBaseInputs base = make_topk_base_inputs(attrs.router, r_args, RouterRectMode::Rect2x8AtX2);
            const RouterProjTopkFusedInputs topk = make_topk_fused_inputs(attrs.router, r_args, &shared_cores);
            ProgramDescriptor router_desc = build_router_proj_descriptor(base, &topk);
            ProgramDescriptor shared_desc = make_expert_shared_descriptor(
                args.shared_x,
                args.w_shared_gate,
                args.w_shared_up,
                args.w_shared_down,
                args.shared_gate_out,
                args.shared_out,
                ExpertSharedConfig{
                    .fidelity = attrs.shared_fidelity,
                    .m_live = attrs.shared_m_live == 0U ? 1U : attrs.shared_m_live,
                    .weight_format = attrs.shared_weight_format,
                    .allow_half_live = attrs.router.m_live_cap > 4U,
                },
                args.live_rows,
                shared_cores,
                args.shared_scales,
                /*wait_gate_sem=*/true);
            return merge_disjoint_descriptors(std::move(router_desc), std::move(shared_desc));
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            const RouterProjTopkTensorArgs r_args = router_args(args);
            const RouterProjBaseInputs base = make_topk_base_inputs(attrs.router, r_args, RouterRectMode::Rect2x8AtX2);
            const RouterProjTopkFusedInputs topk = make_topk_fused_inputs(attrs.router, r_args);
            override_router_proj_runtime_args(program, base, &topk);

            auto* dev = args.x.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const RouterProjConfig pcfg{
                .fidelity = attrs.router.fidelity,
                .m_live = attrs.router.fallback_m_live,
                .weight_format = attrs.router.weight_format,
            };
            const RouterProjPlan p = plan_router_proj_with_rect(
                kRouterProjK,
                dev_info,
                pcfg,
                args.w_packed.dtype(),
                ttnn::DataType::FLOAT32,
                RouterRectMode::Rect2x8AtX2);
            const CoreRangeSet router_crs = detail::cores_to_range_set(p.cores).merge_ranges();
            const std::vector<CoreCoord> shared_cores = select_bank_local_shared_cores(dev_info, p.cores, router_crs);
            const CoreRangeSet shared_crs = detail::cores_to_range_set(shared_cores).merge_ranges();

            // Kernels 0..2 = router_proj_topk (reader, writer, compute), 3..5 = expert_shared (reader, compute,
            // writer).
            constexpr KernelHandle kSharedRdIdx = 3U;
            constexpr KernelHandle kSharedWrIdx = 5U;
            const bool is_q8 =
                attrs.shared_weight_format.has_value() && *attrs.shared_weight_format == WeightFormat::Q8Code;

            auto& rd_c = GetCommonRuntimeArgs(program, kSharedRdIdx);
            rd_c[0] = args.w_shared_gate.buffer()->address();
            rd_c[1] = args.w_shared_up.buffer()->address();
            rd_c[2] = args.w_shared_down.buffer()->address();
            if (is_q8) {
                rd_c[3] = args.shared_scales.w_gate_scales->buffer()->address();
                rd_c[4] = args.shared_scales.w_up_scales->buffer()->address();
                rd_c[5] = args.shared_scales.w_down_scales->buffer()->address();
            }

            auto& wr_c = GetCommonRuntimeArgs(program, kSharedWrIdx);
            wr_c[0] = args.shared_x.buffer()->address();
            wr_c[1] = args.shared_gate_out.buffer()->address();
            wr_c[2] = args.shared_out.buffer()->address();
            wr_c[3] = args.live_rows.buffer()->address();

            // Defensively update expert_shared's c_6 (kCbOut) only on shared_crs when out_mode == 1.
            if (args.shared_out.memory_config().buffer_type() == BufferType::L1 &&
                args.shared_out.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
                args.shared_out.memory_config().shard_spec().has_value()) {
                const ShardSpec& spec = *args.shared_out.memory_config().shard_spec();
                const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
                if (corerange_to_cores(spec.grid, std::nullopt, row_wise) == shared_cores) {
                    for (const auto& cb : program.circular_buffers()) {
                        if (cb->buffer_indices().contains(static_cast<std::uint8_t>(tt::CBIndex::c_6)) &&
                            cb->core_ranges().intersects(shared_crs)) {
                            UpdateDynamicCircularBufferAddress(program, cb->id(), *args.shared_out.buffer());
                            break;
                        }
                    }
                }
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.picks_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.picks_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto opt_spec = [](const std::optional<Tensor>& t) -> std::optional<TensorSpec> {
            return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
        };
        const std::uint32_t live_page_bytes = static_cast<std::uint32_t>(args.live_rows.buffer()->aligned_page_size());
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.router.fidelity,
            attrs.router.weight_format,
            attrs.router.m_live_cap,
            attrs.router.has_b_tables,
            attrs.router.groups,
            static_cast<std::uint32_t>(attrs.shared_fidelity),
            attrs.shared_weight_format.has_value() ? static_cast<std::uint32_t>(*attrs.shared_weight_format)
                                                   : 0xFFFFFFFFU,
            args.x.tensor_spec(),
            args.w_packed.tensor_spec(),
            args.shared_gate_out.tensor_spec(),
            args.live_rows.tensor_spec(),
            args.slot_map.tensor_spec(),
            args.eligibility.tensor_spec(),
            args.picks_out.tensor_spec(),
            opt_spec(args.idx),
            opt_spec(args.group_weights),
            args.shared_x.tensor_spec(),
            args.w_shared_gate.tensor_spec(),
            args.w_shared_up.tensor_spec(),
            args.w_shared_down.tensor_spec(),
            args.shared_out.tensor_spec(),
            opt_spec(args.shared_scales.w_gate_scales),
            opt_spec(args.shared_scales.w_up_scales),
            opt_spec(args.shared_scales.w_down_scales),
            live_page_bytes);
    }
};

}  // namespace

void router_proj_topk_with_shared(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_packed,
    const ttnn::Tensor& shared_gate_out,
    const ttnn::Tensor& live_rows,
    const ttnn::Tensor& slot_map,
    const ttnn::Tensor& eligibility,
    const ttnn::Tensor& picks_out,
    const ttnn::Tensor& shared_x,
    const ttnn::Tensor& w_shared_gate,
    const ttnn::Tensor& w_shared_up,
    const ttnn::Tensor& w_shared_down,
    const ttnn::Tensor& shared_out,
    const std::optional<RouteTopkBTable>& b_tables,
    const RouterProjConfig& proj_cfg,
    const RouteTopkConfig& route_cfg,
    const ExpertSharedConfig& shared_cfg,
    const ExpertSharedScales& shared_scales) {
    const ValidatedRouterProjTopk v = validate_router_proj_topk_args(
        x, w_packed, shared_gate_out, live_rows, slot_map, eligibility, picks_out, b_tables, proj_cfg, route_cfg);
    auto* dev = x.device();
    if (shared_x.storage_type() != ttnn::StorageType::DEVICE || shared_x.device() != dev ||
        shared_x.buffer() == nullptr) {
        throw std::invalid_argument("router_proj_topk_with_shared: shared_x must be on the same device as x");
    }
    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const RouterProjPlan rplan = plan_router_proj_with_rect(
        kRouterProjK, dev_info, proj_cfg, w_packed.dtype(), ttnn::DataType::FLOAT32, RouterRectMode::Rect2x8AtX2);
    const CoreRangeSet router_crs = detail::cores_to_range_set(rplan.cores).merge_ranges();
    const std::vector<CoreCoord> shared_cores = select_bank_local_shared_cores(dev_info, rplan.cores, router_crs);
    const ExpertSharedPlan shared_plan = detail::validate_expert_shared_args(
        shared_x,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        shared_gate_out,
        shared_out,
        shared_cfg,
        live_rows,
        shared_cores,
        shared_scales);

    // Cross-op non-aliasing checks (shared_gate_out is the producer->consumer handoff buffer; shared_x may alias x).
    const std::array<const Buffer*, 3> route_out_bufs = {
        picks_out.buffer(),
        b_tables.has_value() ? b_tables->idx.buffer() : nullptr,
        b_tables.has_value() ? b_tables->group_weights.buffer() : nullptr,
    };
    const std::array<const Buffer*, 8> shared_bufs = {
        shared_x.buffer(),
        w_shared_gate.buffer(),
        w_shared_up.buffer(),
        w_shared_down.buffer(),
        shared_out.buffer(),
        shared_scales.w_gate_scales.has_value() ? shared_scales.w_gate_scales->buffer() : nullptr,
        shared_scales.w_up_scales.has_value() ? shared_scales.w_up_scales->buffer() : nullptr,
        shared_scales.w_down_scales.has_value() ? shared_scales.w_down_scales->buffer() : nullptr,
    };
    for (const Buffer* ro : route_out_bufs) {
        if (ro == nullptr) {
            continue;
        }
        for (const Buffer* sb : shared_bufs) {
            if (sb != nullptr && topk_buffers_overlap(ro, sb)) {
                throw std::invalid_argument(
                    "router_proj_topk_with_shared: routing outputs must not alias or overlap expert_shared tensors");
            }
        }
    }
    for (const Buffer* sb : shared_bufs) {
        if (sb != nullptr && topk_buffers_overlap(shared_gate_out.buffer(), sb)) {
            throw std::invalid_argument(
                "router_proj_topk_with_shared: shared_gate_out must not alias or overlap expert_shared tensors");
        }
    }
    const std::array<const Buffer*, 5> router_in_bufs = {
        x.buffer(), w_packed.buffer(), live_rows.buffer(), slot_map.buffer(), eligibility.buffer()};
    const Buffer* const so_buf = shared_out.buffer();
    for (const Buffer* ri : router_in_bufs) {
        if (topk_buffers_overlap(so_buf, ri)) {
            throw std::invalid_argument(
                "router_proj_topk_with_shared: shared_out must not alias or overlap router inputs");
        }
    }

    const bool has_b_tables = b_tables.has_value();
    ttnn::device_operation::launch<RouterProjTopkWithSharedDeviceOperation>(
        RouterProjTopkWithSharedDeviceOperation::operation_attributes_t{
            .router =
                RouterProjTopkAttrs{
                    .fidelity = proj_cfg.fidelity,
                    .fallback_m_live = proj_cfg.m_live,
                    .weight_format = proj_cfg.weight_format,
                    .layer = route_cfg.layer,
                    .m_live_cap = route_cfg.m_live_cap,
                    .has_b_tables = has_b_tables,
                    .groups = v.groups,
                    .pad_with_last = has_b_tables ? b_tables->pad_with_last : false,
                    .clear_unused_rows = has_b_tables ? b_tables->clear_unused_rows : false,
                },
            .shared_fidelity = shared_plan.fidelity,
            .shared_m_live = 0U,
            .shared_weight_format = shared_plan.weight_format,
        },
        RouterProjTopkWithSharedDeviceOperation::tensor_args_t{
            .x = x,
            .w_packed = w_packed,
            .shared_gate_out = shared_gate_out,
            .live_rows = live_rows,
            .slot_map = slot_map,
            .eligibility = eligibility,
            .picks_out = picks_out,
            .idx = has_b_tables ? std::optional<Tensor>{b_tables->idx} : std::nullopt,
            .group_weights = has_b_tables ? std::optional<Tensor>{b_tables->group_weights} : std::nullopt,
            .shared_x = shared_x,
            .w_shared_gate = w_shared_gate,
            .w_shared_up = w_shared_up,
            .w_shared_down = w_shared_down,
            .shared_out = shared_out,
            .shared_scales = shared_scales,
        });
}

namespace {

struct GateUpMcastInfo {
    bool use_mcast = false;
    std::uint32_t start_xy = 0U;
    std::uint32_t end_xy = 0U;
    std::vector<CoreCoord> cores;
};

GateUpMcastInfo inspect_gate_up_mcast(ttnn::MeshDevice* dev, const CoreRangeSet& gate_up_crs) {
    GateUpMcastInfo info;
    info.cores = corerange_to_cores(gate_up_crs, std::nullopt, /*row_wise=*/true);
    if (gate_up_crs.ranges().size() != 1U || info.cores.size() <= 1U) {
        return info;
    }
    const CoreRange& r = gate_up_crs.ranges().front();
    const std::uint32_t w = static_cast<std::uint32_t>(r.end_coord.x - r.start_coord.x + 1U);
    const std::uint32_t h = static_cast<std::uint32_t>(r.end_coord.y - r.start_coord.y + 1U);
    std::vector<std::uint32_t> col_x(w);
    std::vector<std::uint32_t> row_y(h);
    for (std::uint32_t y = 0U; y < h; ++y) {
        for (std::uint32_t x = 0U; x < w; ++x) {
            const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{r.start_coord.x + x, r.start_coord.y + y});
            if (y == 0U) {
                col_x[x] = static_cast<std::uint32_t>(p.x);
                if (x > 0U && col_x[x] <= col_x[x - 1U]) {
                    return info;
                }
            } else if (static_cast<std::uint32_t>(p.x) != col_x[x]) {
                return info;
            }
            if (x == 0U) {
                row_y[y] = static_cast<std::uint32_t>(p.y);
                if (y > 0U && row_y[y] <= row_y[y - 1U]) {
                    return info;
                }
            } else if (static_cast<std::uint32_t>(p.y) != row_y[y]) {
                return info;
            }
        }
    }
    const std::uint32_t min_x = col_x.front();
    const std::uint32_t max_x = col_x.back();
    const std::uint32_t min_y = row_y.front();
    const std::uint32_t max_y = row_y.back();
    const CoreCoord grid = dev->compute_with_storage_grid_size();
    for (std::uint32_t y = 0U; y < grid.y; ++y) {
        for (std::uint32_t x = 0U; x < grid.x; ++x) {
            if (x >= r.start_coord.x && x <= r.end_coord.x && y >= r.start_coord.y && y <= r.end_coord.y) {
                continue;
            }
            const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x, y});
            if (p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y) {
                return info;
            }
        }
    }
    // Writer runs on NOC_1: multicast start is (max_x, max_y), end is (min_x, min_y).
    info.use_mcast = true;
    info.start_xy = pack_xy(CoreCoord{max_x, max_y});
    info.end_xy = pack_xy(CoreCoord{min_x, min_y});
    return info;
}

std::vector<CoreCoord> select_shared_cores_for_gate_up(
    const DenseStreamDeviceInfo& dev_info, const CoreRangeSet& occupied) {
    if (auto rect = try_rect_16c(dev_info, 8U); rect.has_value()) {
        const CoreRangeSet rect_crs = detail::cores_to_range_set(*rect).merge_ranges();
        if (!rect_crs.intersects(occupied)) {
            return *rect;
        }
    }
    return select_disjoint_expert_shared_cores(dev_info, occupied);
}

struct RouterProjTopkWithGateUpDeviceOperation {
    struct operation_attributes_t {
        RouterProjTopkAttrs router;
        std::uint32_t swiglu_limit_bits = 0U;
        MathFidelity gate_up_fidelity = MathFidelity::LoFi;
        bool has_shared = false;
        MathFidelity shared_fidelity = MathFidelity::HiFi4;
        std::uint32_t shared_m_live = 1U;
        std::optional<WeightFormat> shared_weight_format = std::nullopt;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_packed;
        const Tensor& shared_gate_out;
        const Tensor& live_rows;
        const Tensor& slot_map;
        const Tensor& eligibility;
        const Tensor& picks_out;
        const Tensor& idx;
        const Tensor& group_weights;
        const Tensor& gate_up_x;
        const Tensor& w_routed_gate;
        const Tensor& w_routed_up;
        const Tensor& h_out;
        std::optional<Tensor> shared_x;
        std::optional<Tensor> w_shared_gate;
        std::optional<Tensor> w_shared_up;
        std::optional<Tensor> w_shared_down;
        std::optional<Tensor> shared_out;
        ExpertSharedScales shared_scales;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static RouterProjTopkTensorArgs router_args(const tensor_args_t& args) {
        return RouterProjTopkTensorArgs{
            .x = args.x,
            .w_packed = args.w_packed,
            .shared_gate_out = args.shared_gate_out,
            .live_rows = args.live_rows,
            .slot_map = args.slot_map,
            .eligibility = args.eligibility,
            .picks_out = args.picks_out,
            .idx = args.idx,
            .group_weights = args.group_weights,
        };
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const RouterProjConfig pcfg{
                .fidelity = attrs.router.fidelity,
                .m_live = attrs.router.fallback_m_live,
                .weight_format = attrs.router.weight_format,
            };
            const RouterProjPlan p = plan_router_proj_with_rect(
                kRouterProjK,
                dev_info,
                pcfg,
                args.w_packed.dtype(),
                ttnn::DataType::FLOAT32,
                RouterRectMode::Rect8x2AtY8);
            const CoreRangeSet router_crs = detail::cores_to_range_set(p.cores).merge_ranges();

            const std::uint32_t router_r0_xy = pack_xy(dev->worker_core_from_logical_core(p.reducer_cores[0]));

            ProgramDescriptor gate_up_desc = make_bfp4_expert_gate_up_descriptor(
                args.gate_up_x,
                args.w_routed_gate,
                args.w_routed_up,
                args.idx,
                args.group_weights,
                args.h_out,
                Bfp4ExpertGateUpConfig{
                    .swiglu_limit = std::bit_cast<float>(attrs.swiglu_limit_bits),
                    .fidelity = attrs.gate_up_fidelity,
                    .m_live = 1U,
                },
                args.live_rows,
                /*wait_router_sem=*/true,
                router_r0_xy);
            const CoreRangeSet gate_up_crs = gate_up_desc.kernels.front().core_ranges;
            if (router_crs.intersects(gate_up_crs)) {
                throw std::invalid_argument(
                    "router_proj_topk_with_gate_up: router cores overlap bfp4_expert_gate_up worker grid");
            }
            const GateUpMcastInfo gu_mcast = inspect_gate_up_mcast(dev, gate_up_crs);
            if (!gu_mcast.use_mcast) {
                gate_up_desc = make_bfp4_expert_gate_up_descriptor(
                    args.gate_up_x,
                    args.w_routed_gate,
                    args.w_routed_up,
                    args.idx,
                    args.group_weights,
                    args.h_out,
                    Bfp4ExpertGateUpConfig{
                        .swiglu_limit = std::bit_cast<float>(attrs.swiglu_limit_bits),
                        .fidelity = attrs.gate_up_fidelity,
                        .m_live = 1U,
                    },
                    args.live_rows,
                    /*wait_router_sem=*/true,
                    /*router_r0_xy=*/0U);
            }

            std::vector<CoreCoord> shared_cores;
            if (attrs.has_shared) {
                const CoreRangeSet occupied = router_crs.merge(gate_up_crs);
                shared_cores = select_shared_cores_for_gate_up(dev_info, occupied);
            }

            const RouterProjTopkTensorArgs r_args = router_args(args);
            const RouterProjBaseInputs base = make_topk_base_inputs(attrs.router, r_args, RouterRectMode::Rect8x2AtY8);
            RouterProjTopkFusedInputs topk =
                make_topk_fused_inputs(attrs.router, r_args, attrs.has_shared ? &shared_cores : nullptr);
            topk.signal_gate_up = true;
            topk.gate_up_use_mcast = gu_mcast.use_mcast;
            topk.gate_up_mcast_start_xy = gu_mcast.start_xy;
            topk.gate_up_mcast_end_xy = gu_mcast.end_xy;
            topk.gate_up_cores = &gu_mcast.cores;

            ProgramDescriptor merged =
                merge_disjoint_descriptors(build_router_proj_descriptor(base, &topk), std::move(gate_up_desc));

            if (attrs.has_shared) {
                ProgramDescriptor shared_desc = make_expert_shared_descriptor(
                    *args.shared_x,
                    *args.w_shared_gate,
                    *args.w_shared_up,
                    *args.w_shared_down,
                    args.shared_gate_out,
                    *args.shared_out,
                    ExpertSharedConfig{
                        .fidelity = attrs.shared_fidelity,
                        .m_live = attrs.shared_m_live == 0U ? 1U : attrs.shared_m_live,
                        .weight_format = attrs.shared_weight_format,
                        .allow_half_live = attrs.router.m_live_cap > 4U,
                    },
                    args.live_rows,
                    shared_cores,
                    args.shared_scales,
                    /*wait_gate_sem=*/true);
                merged = merge_disjoint_descriptors(std::move(merged), std::move(shared_desc));
            }
            return merged;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            const RouterProjTopkTensorArgs r_args = router_args(args);
            const RouterProjBaseInputs base = make_topk_base_inputs(attrs.router, r_args, RouterRectMode::Rect8x2AtY8);
            const RouterProjTopkFusedInputs topk = make_topk_fused_inputs(attrs.router, r_args);
            override_router_proj_runtime_args(program, base, &topk);

            // Kernels 0..2 = router_proj_topk (reader, writer, compute),
            // Kernels 3..5 = bfp4_expert_gate_up (reader, writer, compute),
            // Kernels 6..8 = expert_shared (reader, compute, writer) when attrs.has_shared.
            override_bfp4_expert_gate_up_runtime_args(
                program,
                /*reader_kernel_idx=*/3U,
                /*writer_kernel_idx=*/4U,
                args.gate_up_x,
                args.w_routed_gate,
                args.w_routed_up,
                args.idx,
                args.group_weights,
                args.h_out,
                args.live_rows);

            if (attrs.has_shared) {
                constexpr KernelHandle kSharedRdIdx = 6U;
                constexpr KernelHandle kSharedWrIdx = 8U;
                const bool is_q8 =
                    attrs.shared_weight_format.has_value() && *attrs.shared_weight_format == WeightFormat::Q8Code;

                auto& rd_c = GetCommonRuntimeArgs(program, kSharedRdIdx);
                rd_c[0] = args.w_shared_gate->buffer()->address();
                rd_c[1] = args.w_shared_up->buffer()->address();
                rd_c[2] = args.w_shared_down->buffer()->address();
                if (is_q8) {
                    rd_c[3] = args.shared_scales.w_gate_scales->buffer()->address();
                    rd_c[4] = args.shared_scales.w_up_scales->buffer()->address();
                    rd_c[5] = args.shared_scales.w_down_scales->buffer()->address();
                }

                auto& wr_c = GetCommonRuntimeArgs(program, kSharedWrIdx);
                wr_c[0] = args.shared_x->buffer()->address();
                wr_c[1] = args.shared_gate_out.buffer()->address();
                wr_c[2] = args.shared_out->buffer()->address();
                wr_c[3] = args.live_rows.buffer()->address();

                if (args.shared_out->memory_config().buffer_type() == BufferType::L1 &&
                    args.shared_out->memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
                    args.shared_out->memory_config().shard_spec().has_value()) {
                    auto* dev = args.x.device();
                    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
                    const RouterProjConfig pcfg{
                        .fidelity = attrs.router.fidelity,
                        .m_live = attrs.router.fallback_m_live,
                        .weight_format = attrs.router.weight_format,
                    };
                    const RouterProjPlan p = plan_router_proj_with_rect(
                        kRouterProjK,
                        dev_info,
                        pcfg,
                        args.w_packed.dtype(),
                        ttnn::DataType::FLOAT32,
                        RouterRectMode::Rect8x2AtY8);
                    const Bfp4ExpertGateUpPlan gu_plan = plan_bfp4_expert_gate_up(
                        args.idx.logical_shape()[3],
                        args.gate_up_x.logical_shape()[3],
                        args.h_out.logical_shape()[3],
                        dev_info,
                        Bfp4ExpertGateUpConfig{
                            .swiglu_limit = std::bit_cast<float>(attrs.swiglu_limit_bits),
                            .fidelity = attrs.gate_up_fidelity,
                            .m_live = 1U},
                        is_l1_width_sharded(args.gate_up_x));
                    const CoreRangeSet occupied =
                        detail::cores_to_range_set(p.cores).merge_ranges().merge(gu_plan.worker_grid);
                    const std::vector<CoreCoord> shared_cores = select_shared_cores_for_gate_up(dev_info, occupied);
                    const CoreRangeSet shared_crs = detail::cores_to_range_set(shared_cores).merge_ranges();
                    const ShardSpec& spec = *args.shared_out->memory_config().shard_spec();
                    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
                    if (corerange_to_cores(spec.grid, std::nullopt, row_wise) == shared_cores) {
                        for (const auto& cb : program.circular_buffers()) {
                            if (cb->buffer_indices().contains(static_cast<std::uint8_t>(tt::CBIndex::c_6)) &&
                                cb->core_ranges().intersects(shared_crs)) {
                                UpdateDynamicCircularBufferAddress(program, cb->id(), *args.shared_out->buffer());
                                break;
                            }
                        }
                    }
                }
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.h_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.h_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto opt_spec = [](const std::optional<Tensor>& t) -> std::optional<TensorSpec> {
            return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
        };
        const std::uint32_t live_page_bytes = static_cast<std::uint32_t>(args.live_rows.buffer()->aligned_page_size());
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.router.fidelity,
            attrs.router.weight_format,
            attrs.router.m_live_cap,
            attrs.router.groups,
            attrs.swiglu_limit_bits,
            attrs.gate_up_fidelity,
            attrs.has_shared,
            static_cast<std::uint32_t>(attrs.shared_fidelity),
            attrs.shared_weight_format.has_value() ? static_cast<std::uint32_t>(*attrs.shared_weight_format)
                                                   : 0xFFFFFFFFU,
            args.x.tensor_spec(),
            args.w_packed.tensor_spec(),
            args.shared_gate_out.tensor_spec(),
            args.live_rows.tensor_spec(),
            args.slot_map.tensor_spec(),
            args.eligibility.tensor_spec(),
            args.picks_out.tensor_spec(),
            args.idx.tensor_spec(),
            args.group_weights.tensor_spec(),
            args.gate_up_x.tensor_spec(),
            args.w_routed_gate.tensor_spec(),
            args.w_routed_up.tensor_spec(),
            args.h_out.tensor_spec(),
            opt_spec(args.shared_x),
            opt_spec(args.w_shared_gate),
            opt_spec(args.w_shared_up),
            opt_spec(args.w_shared_down),
            opt_spec(args.shared_out),
            opt_spec(args.shared_scales.w_gate_scales),
            opt_spec(args.shared_scales.w_up_scales),
            opt_spec(args.shared_scales.w_down_scales),
            live_page_bytes);
    }
};

}  // namespace

void router_proj_topk_with_gate_up(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_packed,
    const ttnn::Tensor& shared_gate_out,
    const ttnn::Tensor& live_rows,
    const ttnn::Tensor& slot_map,
    const ttnn::Tensor& eligibility,
    const ttnn::Tensor& picks_out,
    const RouteTopkBTable& b_tables,
    const ttnn::Tensor& gate_up_x,
    const ttnn::Tensor& w_routed_gate,
    const ttnn::Tensor& w_routed_up,
    const ttnn::Tensor& h_out,
    const RouterProjConfig& proj_cfg,
    const RouteTopkConfig& route_cfg,
    const Bfp4ExpertGateUpConfig& gate_up_cfg,
    const RouterProjSharedInputs* shared) {
    const std::optional<RouteTopkBTable> b_opt(b_tables);
    const ValidatedRouterProjTopk v = validate_router_proj_topk_args(
        x, w_packed, shared_gate_out, live_rows, slot_map, eligibility, picks_out, b_opt, proj_cfg, route_cfg);
    auto* dev = x.device();
    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const RouterProjPlan rplan = plan_router_proj_with_rect(
        kRouterProjK, dev_info, proj_cfg, w_packed.dtype(), ttnn::DataType::FLOAT32, RouterRectMode::Rect8x2AtY8);
    const CoreRangeSet router_crs = detail::cores_to_range_set(rplan.cores).merge_ranges();
    const Bfp4ExpertGateUpPlan gu_plan = plan_bfp4_expert_gate_up(
        b_tables.idx.logical_shape()[3],
        gate_up_x.logical_shape()[3],
        h_out.logical_shape()[3],
        dev_info,
        gate_up_cfg,
        is_l1_width_sharded(gate_up_x));
    if (router_crs.intersects(gu_plan.worker_grid)) {
        throw std::invalid_argument(
            "router_proj_topk_with_gate_up: device grid too small for disjoint 8x2 router + 8x8 gate_up");
    }

    MathFidelity shared_fidelity = MathFidelity::HiFi4;
    std::optional<WeightFormat> shared_weight_format = std::nullopt;
    const bool has_shared = (shared != nullptr);
    if (has_shared) {
        if (shared->x == nullptr || shared->w_gate == nullptr || shared->w_up == nullptr || shared->w_down == nullptr ||
            shared->out == nullptr) {
            throw std::invalid_argument("router_proj_topk_with_gate_up: shared tensor pointers must be non-null");
        }
        const CoreRangeSet occupied = router_crs.merge(gu_plan.worker_grid);
        const std::vector<CoreCoord> shared_cores = select_shared_cores_for_gate_up(dev_info, occupied);
        const ExpertSharedPlan shared_plan = detail::validate_expert_shared_args(
            *shared->x,
            *shared->w_gate,
            *shared->w_up,
            *shared->w_down,
            shared_gate_out,
            *shared->out,
            shared->cfg,
            live_rows,
            shared_cores,
            shared->scales);
        shared_fidelity = shared_plan.fidelity;
        shared_weight_format = shared_plan.weight_format;
    }

    ttnn::device_operation::launch<RouterProjTopkWithGateUpDeviceOperation>(
        RouterProjTopkWithGateUpDeviceOperation::operation_attributes_t{
            .router =
                RouterProjTopkAttrs{
                    .fidelity = proj_cfg.fidelity,
                    .fallback_m_live = proj_cfg.m_live,
                    .weight_format = proj_cfg.weight_format,
                    .layer = route_cfg.layer,
                    .m_live_cap = route_cfg.m_live_cap,
                    .has_b_tables = true,
                    .groups = v.groups,
                    .pad_with_last = b_tables.pad_with_last,
                    .clear_unused_rows = b_tables.clear_unused_rows,
                },
            .swiglu_limit_bits =
                (gate_up_cfg.swiglu_limit == 0.0f) ? 0U : std::bit_cast<std::uint32_t>(gate_up_cfg.swiglu_limit),
            .gate_up_fidelity = gate_up_cfg.fidelity,
            .has_shared = has_shared,
            .shared_fidelity = shared_fidelity,
            .shared_m_live = 0U,
            .shared_weight_format = shared_weight_format,
        },
        RouterProjTopkWithGateUpDeviceOperation::tensor_args_t{
            .x = x,
            .w_packed = w_packed,
            .shared_gate_out = shared_gate_out,
            .live_rows = live_rows,
            .slot_map = slot_map,
            .eligibility = eligibility,
            .picks_out = picks_out,
            .idx = b_tables.idx,
            .group_weights = b_tables.group_weights,
            .gate_up_x = gate_up_x,
            .w_routed_gate = w_routed_gate,
            .w_routed_up = w_routed_up,
            .h_out = h_out,
            .shared_x = has_shared ? std::optional<Tensor>{*shared->x} : std::nullopt,
            .w_shared_gate = has_shared ? std::optional<Tensor>{*shared->w_gate} : std::nullopt,
            .w_shared_up = has_shared ? std::optional<Tensor>{*shared->w_up} : std::nullopt,
            .w_shared_down = has_shared ? std::optional<Tensor>{*shared->w_down} : std::nullopt,
            .shared_out = has_shared ? std::optional<Tensor>{*shared->out} : std::nullopt,
            .shared_scales = has_shared ? shared->scales : ExpertSharedScales{},
        });
}

}  // namespace ttiom::ops
