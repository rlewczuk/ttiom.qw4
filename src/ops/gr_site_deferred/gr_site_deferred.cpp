// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_site_deferred.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/gr_site_deferred/gr_site_deferred_kernel_sources.hpp"
#include "ops/gr_site_deferred/plan.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_write_norm.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

tt::DataFormat to_data_format(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case ttnn::DataType::FLOAT32: return tt::DataFormat::Float32;
        case ttnn::DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        case ttnn::DataType::BFLOAT4_B: return tt::DataFormat::Bfp4_b;
        default: throw std::invalid_argument("gr_site_deferred: unsupported DataType");
    }
}

std::uint32_t y_tile_bytes_of(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return 2048U;
        case ttnn::DataType::FLOAT32: return 4096U;
        default: throw std::invalid_argument("gr_site_deferred: unsupported y/shared_y DataType");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("gr_site_deferred: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(
                std::string("gr_site_deferred: ") + name + " leading batch dimensions must be 1");
        }
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

bool is_l1_height_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | static_cast<std::uint32_t>(phys.y);
}

struct Input16cInfo {
    bool is_l1 = false;
    std::vector<CoreCoord> shard_cores;
};

Input16cInfo inspect_16c_input(const Tensor& t, const char* name) {
    Input16cInfo out;
    if (is_dram_interleaved(t)) {
        out.is_l1 = false;
        return out;
    }
    if (!is_l1_width_sharded(t) || !t.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument(
            std::string("gr_site_deferred: ") + name + " must be DRAM INTERLEAVED or 16-core L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *t.memory_config().shard_spec();
    if (spec.shape[0] != detail::kGrSiteDeferredTile ||
        spec.shape[1] != detail::kGrSiteDeferredChunkTiles * detail::kGrSiteDeferredTile) {
        throw std::invalid_argument(std::string("gr_site_deferred: ") + name + " L1 shard shape must be {32, 128}");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != 16U) {
        throw std::invalid_argument(std::string("gr_site_deferred: ") + name + " L1 shard must span 16 cores");
    }
    out.is_l1 = true;
    out.shard_cores = cores;
    return out;
}

struct XnOutInfo {
    std::uint32_t mode = 0;  // 0=DRAM interleaved, 1=L1 16c zero-copy, 2=L1 remote NOC_1
    std::uint32_t tiles_per_shard = 0;
    std::vector<CoreCoord> shard_cores;
};

XnOutInfo inspect_xn_out(const Tensor& xn, const detail::GrSiteDeferredPlan& plan) {
    XnOutInfo out;
    if (is_dram_interleaved(xn)) {
        out.mode = 0;
        return out;
    }
    if (!is_l1_width_sharded(xn) || !xn.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument("gr_site_deferred: xn_out must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *xn.memory_config().shard_spec();
    if (spec.shape[0] != detail::kGrSiteDeferredTile || spec.shape[1] == 0 ||
        spec.shape[1] % detail::kGrSiteDeferredTile != 0) {
        throw std::invalid_argument("gr_site_deferred: xn_out L1 shard shape must be {32, multiple_of_32}");
    }
    const std::uint32_t tiles_per_shard = spec.shape[1] / detail::kGrSiteDeferredTile;
    if (plan.kt % tiles_per_shard != 0) {
        throw std::invalid_argument("gr_site_deferred: xn_out L1 shard width must evenly divide K");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != plan.kt / tiles_per_shard) {
        throw std::invalid_argument("gr_site_deferred: xn_out L1 shard core count must equal K / shard_width");
    }
    if (plan.kt_per_worker % tiles_per_shard != 0 && tiles_per_shard % plan.kt_per_worker != 0) {
        throw std::invalid_argument(
            "gr_site_deferred: xn_out L1 tiles_per_shard must divide or be a multiple of kt_per_worker");
    }
    out.tiles_per_shard = tiles_per_shard;
    out.shard_cores = cores;
    if (tiles_per_shard == plan.kt_per_worker && cores == plan.cores) {
        out.mode = 1;  // exact 1:1 Direct16c zero-copy
    } else {
        out.mode = 2;  // remote NOC_1 L1 write (handles ROW_MAJOR Sharded16c and Sharded64c)
    }
    return out;
}

struct GrSiteDeferredDeviceOperation {
    struct operation_attributes_t {
        GrSiteDeferredMode mode = GrSiteDeferredMode::WriteNormDown;
        bool emit_inject = true;
        std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(1e-6f);
        bool zero_centred = true;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t k = 0;
        std::uint32_t n = 0;
    };
    struct tensor_args_t {
        const Tensor& residual;
        std::optional<Tensor> y;
        std::optional<Tensor> shared_y;
        std::optional<Tensor> post_in;
        const Tensor& norm_w;
        const Tensor& w_down_inject;
        std::optional<Tensor> residual_out;
        const Tensor& xn_out;
        const Tensor& act_out;
        std::optional<Tensor> post_out;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*act_out*/) {
            auto* dev = args.residual.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            GrSiteDeferredConfig cfg{
                .mode = attrs.mode,
                .emit_inject = attrs.emit_inject,
                .eps = std::bit_cast<float>(attrs.eps_bits),
                .zero_centred = attrs.zero_centred,
                .fidelity = attrs.fidelity,
                .weight_format = std::nullopt,
            };
            const detail::GrSiteDeferredPlan p =
                detail::plan_gr_site_deferred(attrs.k, attrs.n, info, cfg, args.w_down_inject.dtype());

            const bool has_write = detail::gr_site_deferred_has_write(attrs.mode);
            const bool has_combine = detail::gr_site_deferred_has_ffn_combine(attrs.mode);
            const bool has_live = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;

            const Input16cInfo y_info = has_write ? inspect_16c_input(*args.y, "y") : Input16cInfo{};
            const Input16cInfo sh_info = has_combine ? inspect_16c_input(*args.shared_y, "shared_y") : Input16cInfo{};
            const bool post_in_is_l1 = has_write && args.post_in->memory_config().buffer_type() == BufferType::L1;
            const XnOutInfo xn_info = inspect_xn_out(args.xn_out, p);
            const bool act_l1 = is_l1_width_sharded(args.act_out);
            const bool post_out_l1 =
                attrs.emit_inject && args.post_out.has_value() && is_l1_height_sharded(*args.post_out);

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores).merge_ranges();

            constexpr std::uint32_t cb_w = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_hm = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_res = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_wraw = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_norm_w = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_ss_part = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_ss_acc = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_ss_recv = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_rs_out = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_rs_self = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_rs_all = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_y = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_post = tt::CBIndex::c_14;
            constexpr std::uint32_t cb_post_raw = tt::CBIndex::c_15;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_17;
            constexpr std::uint32_t cb_rprime = tt::CBIndex::c_18;
            constexpr std::uint32_t cb_shared = tt::CBIndex::c_19;
            constexpr std::uint32_t cb_live_scratch = tt::CBIndex::c_20;
            constexpr std::uint32_t cb_hm_fp32 = tt::CBIndex::c_21;
            constexpr std::uint32_t cb_half1_out = tt::CBIndex::c_22;
            constexpr std::uint32_t cb_half1_in = tt::CBIndex::c_23;

            constexpr std::uint32_t sem_ss = 0;
            constexpr std::uint32_t sem_rs_self = 1;
            constexpr std::uint32_t sem_rs_all = 2;
            constexpr std::uint32_t sem_recv = 3;
            constexpr std::uint32_t sem_half1 = 4;

            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;
            const tt::DataFormat w_fmt = to_data_format(args.w_down_inject.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w_down_inject.dtype());
            const std::uint32_t y_tile = has_write ? y_tile_bytes_of(args.y->dtype()) : fp32_tile;
            const tt::DataFormat y_fmt = has_write ? to_data_format(args.y->dtype()) : tt::DataFormat::Float32;
            const std::uint32_t sh_tile = has_combine ? y_tile_bytes_of(args.shared_y->dtype()) : fp32_tile;
            const tt::DataFormat sh_fmt =
                has_combine ? to_data_format(args.shared_y->dtype()) : tt::DataFormat::Float32;

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t idx, tt::DataFormat fmt, std::uint32_t total_bytes, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = total_bytes,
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

            // All uniform worker_crs CBs allocated first so CB_SS_RECV, CB_RS_SELF, CB_RS_ALL, CB_RECV
            // have identical L1 base addresses across all 16 cores.
            add_cb(cb_w, w_fmt, p.ring_depth * p.blk_k * w_tile, w_tile);
            add_cb(cb_hm, tt::DataFormat::Float32, p.kt_per_worker * fp32_tile, fp32_tile);
            add_cb(cb_hm_fp32, tt::DataFormat::Float32, p.kt_per_worker * fp32_tile, fp32_tile);
            add_cb(cb_res, tt::DataFormat::Float32, p.kt_per_worker * fp32_tile, fp32_tile);
            add_cb(cb_wraw, tt::DataFormat::Float16_b, p.kt_per_worker * bf16_tile, bf16_tile);
            add_cb(cb_norm_w, tt::DataFormat::Float32, p.kt_per_worker * fp32_tile, fp32_tile);
            add_cb(cb_ss_part, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            if (p.chunks_per_worker > 1U) {
                add_cb(cb_ss_acc, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            }
            add_cb(cb_ss_recv, tt::DataFormat::Float32, p.workers_per_stream * fp32_tile, fp32_tile);
            add_cb(cb_rs_out, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_rs_self, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_rs_all, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_part, tt::DataFormat::Float32, p.nt * fp32_tile, fp32_tile);
            add_cb(cb_recv, tt::DataFormat::Float32, p.workers_per_stream * fp32_tile, fp32_tile);
            add_cb(cb_half1_out, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_half1_in, tt::DataFormat::Float32, 3U * fp32_tile, fp32_tile);

            if (has_write) {
                add_cb(cb_y, y_fmt, p.kt_per_worker * y_tile, y_tile);
                add_cb(cb_post, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                add_cb(cb_post_raw, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                add_cb(cb_rprime, tt::DataFormat::Float32, p.kt_per_worker * fp32_tile, fp32_tile);
            }
            if (has_combine) {
                add_cb(cb_shared, sh_fmt, p.kt_per_worker * sh_tile, sh_tile);
            }
            if (has_live) {
                add_cb(cb_live_scratch, tt::DataFormat::RawUInt32, 64U, 64U);
            }

            // Subset / sharded output CBs last.
            if (act_l1) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out, args.act_out));
                if (p.emit_inject) {
                    const CoreRangeSet inj_crs(CoreRange(p.down_reducer_cores[8], p.down_reducer_cores[8]));
                    desc.cbs.push_back(CBDescriptor{
                        .total_size = fp32_tile,
                        .core_ranges = inj_crs,
                        .format_descriptors = {{CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_out),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt}}},
                        .remote_format_descriptors = {},
                    });
                }
            } else {
                add_cb(cb_out, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            }

            if (xn_info.mode == 1) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_xn, args.xn_out));
            } else {
                add_cb(cb_xn, tt::DataFormat::Float32, p.kt_per_worker * fp32_tile, fp32_tile);
            }

            desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_ss, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_rs_self, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_rs_all, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_half1, .core_ranges = worker_crs, .initial_value = 0});

            // NCRISC (NOC_0): K-sharded DRAM weight reader.
            KernelDescriptor reader;
            reader.kernel_source = gr_site_deferred_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {cb_w, p.nt, p.kt_per_bank, p.kt_per_worker, p.blk_k, w_tile, p.ring_depth};
            reader.common_runtime_args = {args.w_down_inject.buffer()->address()};
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): input chunk streamer + r_s exchange + r' DRAM write + partial tx + output writes.
            KernelDescriptor writer;
            writer.kernel_source = gr_site_deferred_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            const bool xn_common_16c = (xn_info.mode == 2U && xn_info.tiles_per_shard >= p.kt_per_worker);
            writer.compile_time_args = {
                cb_res,
                cb_wraw,
                cb_norm_w,
                cb_ss_part,
                cb_ss_recv,
                cb_rs_out,
                cb_rs_self,
                cb_rs_all,
                cb_part,
                cb_recv,
                cb_y,
                cb_post,
                cb_post_raw,
                cb_rprime,
                cb_shared,
                cb_out,
                cb_xn,
                cb_live_scratch,
                cb_half1_out,
                cb_half1_in,
                p.nt,
                p.kt_per_worker,
                p.chunks_per_worker,
                p.total_cores,
                p.workers_per_stream,
                has_write ? 1U : 0U,
                has_combine ? 1U : 0U,
                y_info.is_l1 ? 1U : 0U,
                y_tile,
                sh_info.is_l1 ? 1U : 0U,
                sh_tile,
                post_in_is_l1 ? 1U : 0U,
                xn_info.mode,
                xn_info.tiles_per_shard,
                act_l1 ? 1U : 0U,
                p.emit_inject ? 1U : 0U,
                post_out_l1 ? 1U : 0U,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                sem_ss,
                sem_rs_self,
                sem_rs_all,
                sem_recv,
                sem_half1,
                p.compact_row_banks ? 1U : 0U,
                xn_common_16c ? 1U : 0U,
            };
            const Buffer& fallback = *args.residual.buffer();
            TensorAccessorArgs(*args.residual.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs((has_write && !y_info.is_l1) ? *args.y->buffer() : fallback)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs((has_combine && !sh_info.is_l1) ? *args.shared_y->buffer() : fallback)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs((has_write && !post_in_is_l1) ? *args.post_in->buffer() : fallback)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.norm_w.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(has_write ? *args.residual_out->buffer() : fallback).append_to(writer.compile_time_args);
            TensorAccessorArgs(xn_info.mode == 0 ? *args.xn_out.buffer() : fallback)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(!act_l1 ? *args.act_out.buffer() : fallback).append_to(writer.compile_time_args);
            TensorAccessorArgs(
                (p.emit_inject && !post_out_l1 && args.post_out.has_value()) ? *args.post_out->buffer() : fallback)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : fallback)
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // Common runtime args:
            //   [0..9]: shared buffer addresses (res, y, shared_y, post_in, norm_w, res_out, xn, act, post_out, live)
            //   [10..10+4*NT-1]: stream_down_reducers[s][n] at 10 + s * NT + n
            //   [10+4*NT..10+4*NT+3]: post_cores
            //   [10+4*NT+4..10+4*NT+7]: stream_reducer_cores
            //   [10+4*NT+8..10+4*NT+11]: rs_all_mask[0..3] (bit n set iff stream_down_reducers[s][n] is outside stream
            //   s) If compact_row_banks: [10+4*NT+12..10+4*NT+27]: 8 pairs of (mcast_start_xy, mcast_end_xy) for NOC_1
            //   Else:                 [10+4*NT+12..10+4*NT+12+TOTAL_CORES-1]: all worker cores
            writer.common_runtime_args.reserve(
                10U + detail::kGrSiteDeferredStreams * p.nt + detail::kGrSiteDeferredPostReplicas +
                detail::kGrSiteDeferredStreams * 2U + (p.compact_row_banks ? 16U : p.total_cores));
            writer.common_runtime_args.push_back(args.residual.buffer()->address());
            writer.common_runtime_args.push_back(has_write ? args.y->buffer()->address() : 0U);
            writer.common_runtime_args.push_back(has_combine ? args.shared_y->buffer()->address() : 0U);
            writer.common_runtime_args.push_back(has_write ? args.post_in->buffer()->address() : 0U);
            writer.common_runtime_args.push_back(args.norm_w.buffer()->address());
            writer.common_runtime_args.push_back(has_write ? args.residual_out->buffer()->address() : 0U);
            writer.common_runtime_args.push_back(args.xn_out.buffer()->address());
            writer.common_runtime_args.push_back(args.act_out.buffer()->address());
            writer.common_runtime_args.push_back(
                (p.emit_inject && args.post_out.has_value()) ? args.post_out->buffer()->address() : 0U);
            writer.common_runtime_args.push_back(has_live ? args.live_rows_table->buffer()->address() : 0U);
            for (std::uint32_t s = 0; s < detail::kGrSiteDeferredStreams; ++s) {
                for (std::uint32_t ni = 0; ni < p.nt; ++ni) {
                    writer.common_runtime_args.push_back(
                        pack_xy(dev->worker_core_from_logical_core(p.stream_down_reducers[s][ni])));
                }
            }
            for (std::uint32_t pi = 0; pi < detail::kGrSiteDeferredPostReplicas; ++pi) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.post_cores[pi])));
            }
            for (std::uint32_t s = 0; s < detail::kGrSiteDeferredStreams; ++s) {
                writer.common_runtime_args.push_back(
                    pack_xy(dev->worker_core_from_logical_core(p.stream_reducer_cores[s])));
            }
            for (std::uint32_t s = 0; s < detail::kGrSiteDeferredStreams; ++s) {
                std::uint32_t mask = 0;
                for (std::uint32_t ni = 0; ni < p.nt; ++ni) {
                    const CoreCoord rc = p.stream_down_reducers[s][ni];
                    for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                        if (p.cores[cid] == rc) {
                            if (p.core_stream[cid] != s) {
                                mask |= (1U << ni);
                            }
                            break;
                        }
                    }
                }
                writer.common_runtime_args.push_back(mask);
            }
            if (p.compact_row_banks) {
                for (std::uint32_t b = 0; b < 8U; ++b) {
                    const CoreCoord p0 = dev->worker_core_from_logical_core(p.cores[b * p.cores_per_bank]);
                    const CoreCoord p7 = dev->worker_core_from_logical_core(p.cores[b * p.cores_per_bank + 7U]);
                    // NOC_1 (BRISC) multicast requires start >= end in physical coordinates.
                    const CoreCoord mstart{std::max(p0.x, p7.x), std::max(p0.y, p7.y)};
                    const CoreCoord mend{std::min(p0.x, p7.x), std::min(p0.y, p7.y)};
                    writer.common_runtime_args.push_back(pack_xy(mstart));
                    writer.common_runtime_args.push_back(pack_xy(mend));
                }
            } else {
                for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.cores[cid])));
                }
            }
            if (has_write && y_info.is_l1) {
                for (const CoreCoord& yc : y_info.shard_cores) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(yc)));
                }
            }
            if (has_combine && sh_info.is_l1) {
                for (const CoreCoord& sc : sh_info.shard_cores) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(sc)));
                }
            }
            if (xn_common_16c) {
                for (const CoreCoord& xc : xn_info.shard_cores) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(xc)));
                }
            }

            // TRISC: fused Phase 0+1 + stream r_s reduce + split-K matmul + deferred-norm down reduce + xn emit.
            const std::uint32_t inv_g_bits = std::bit_cast<std::uint32_t>(1.0f / static_cast<float>(p.stream_width));
            KernelDescriptor compute;
            compute.kernel_source = gr_site_deferred_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_w,
                cb_hm,
                cb_hm_fp32,
                cb_res,
                cb_norm_w,
                cb_ss_part,
                cb_ss_acc,
                cb_ss_recv,
                cb_rs_out,
                cb_rs_self,
                cb_rs_all,
                cb_part,
                cb_recv,
                cb_y,
                cb_post,
                cb_rprime,
                cb_shared,
                cb_out,
                cb_xn,
                cb_live_scratch,
                cb_half1_out,
                cb_half1_in,
                p.nt,
                p.kt_per_worker,
                p.chunks_per_worker,
                p.blk_k,
                p.total_cores,
                p.workers_per_stream,
                has_write ? 1U : 0U,
                has_combine ? 1U : 0U,
                attrs.zero_centred ? 1U : 0U,
                attrs.eps_bits,
                inv_g_bits,
                has_live ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_res] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_norm_w] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_ss_acc] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_ss_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_rs_self] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_rs_all] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_hm_fp32] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_half1_in] = UnpackToDestMode::UnpackToDestFp32;
            if (has_write) {
                if (args.y->dtype() == ttnn::DataType::FLOAT32) {
                    cc.unpack_to_dest_mode[cb_y] = UnpackToDestMode::UnpackToDestFp32;
                }
                cc.unpack_to_dest_mode[cb_post] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_rprime] = UnpackToDestMode::UnpackToDestFp32;
            }
            if (has_combine && args.shared_y->dtype() == ttnn::DataType::FLOAT32) {
                cc.unpack_to_dest_mode[cb_shared] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                const std::uint32_t stream = p.core_stream[cid];
                const std::uint32_t stream_slot = p.core_stream_slot[cid];
                const bool is_sr = (stream_slot == p.stream_reducer_slots[stream]);
                const std::uint32_t reduce_n =
                    p.core_reduce_n[cid] >= 0 ? static_cast<std::uint32_t>(p.core_reduce_n[cid]) : 0xFFU;
                const std::uint32_t reduce_s =
                    p.core_reduce_s[cid] >= 0 ? static_cast<std::uint32_t>(p.core_reduce_s[cid]) : 0xFFU;

                const std::uint32_t r_packed = (p.core_bank[cid] << 16U) | (p.core_bank_k_start[cid] & 0xFFFFU);
                reader.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{r_packed});

                const std::uint32_t w_packed =
                    ((is_sr ? 1U : 0U) << 31U) | (cid << 16U) | ((reduce_n & 0xFFU) << 8U) | (reduce_s & 0xFFU);
                KernelDescriptor::CoreRuntimeArgs w_args;
                w_args.push_back(w_packed);

                if (xn_info.mode == 2 && !xn_common_16c) {
                    const std::uint32_t first_shard = p.core_k_start[cid] / xn_info.tiles_per_shard;
                    const std::uint32_t first_tile_in_shard = p.core_k_start[cid] % xn_info.tiles_per_shard;
                    const std::uint32_t num_shards =
                        (xn_info.tiles_per_shard < p.kt_per_worker) ? (p.kt_per_worker / xn_info.tiles_per_shard) : 1U;
                    w_args.push_back(num_shards);
                    w_args.push_back(first_tile_in_shard);
                    for (std::uint32_t s = 0; s < num_shards; ++s) {
                        const CoreCoord phys = dev->worker_core_from_logical_core(xn_info.shard_cores[first_shard + s]);
                        w_args.push_back(pack_xy(phys));
                    }
                }
                writer.runtime_args.emplace_back(c, std::move(w_args));
                const bool use_rs_self_for_reduce =
                    (p.core_reduce_n[cid] >= 0 && p.core_reduce_s[cid] == static_cast<std::int32_t>(stream));
                const std::uint32_t c_packed = ((is_sr ? 1U : 0U) << 24U) |
                                               ((use_rs_self_for_reduce ? 1U : 0U) << 25U) | (stream_slot << 16U) |
                                               ((reduce_n & 0xFFU) << 8U) | (reduce_s & 0xFFU);
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{c_packed});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        auto* dev = args.residual.device();
        if (dev == nullptr || args.norm_w.device() != dev || args.w_down_inject.device() != dev ||
            args.xn_out.device() != dev || args.act_out.device() != dev) {
            throw std::invalid_argument(
                "gr_site_deferred: residual, norm_w, w_down_inject, xn_out, and act_out must be on the same device");
        }

        const bool has_write = detail::gr_site_deferred_has_write(attrs.mode);
        const bool has_combine = detail::gr_site_deferred_has_ffn_combine(attrs.mode);

        if (has_write) {
            if (!args.y.has_value() || !args.post_in.has_value() || !args.residual_out.has_value()) {
                throw std::invalid_argument(
                    "gr_site_deferred: y, post_in, and residual_out are required for write modes");
            }
        } else {
            if (args.y.has_value() || args.post_in.has_value() || args.residual_out.has_value()) {
                throw std::invalid_argument(
                    "gr_site_deferred: y, post_in, and residual_out must be omitted in NormDownOnly mode");
            }
        }
        if (has_combine && !args.shared_y.has_value()) {
            throw std::invalid_argument("gr_site_deferred: shared_y is required in WriteNormDownFfnCombine mode");
        }
        if (!has_combine && args.shared_y.has_value()) {
            throw std::invalid_argument("gr_site_deferred: shared_y must be omitted outside WriteNormDownFfnCombine");
        }
        if (attrs.emit_inject && !args.post_out.has_value()) {
            throw std::invalid_argument("gr_site_deferred: post_out is required when emit_inject=true");
        }
        if (!attrs.emit_inject && args.post_out.has_value()) {
            throw std::invalid_argument("gr_site_deferred: post_out must be omitted when emit_inject=false");
        }

        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        GrSiteDeferredConfig cfg{
            .mode = attrs.mode,
            .emit_inject = attrs.emit_inject,
            .eps = std::bit_cast<float>(attrs.eps_bits),
            .zero_centred = attrs.zero_centred,
            .fidelity = attrs.fidelity,
            .weight_format = std::nullopt,
        };
        const detail::GrSiteDeferredPlan plan =
            detail::plan_gr_site_deferred(attrs.k, attrs.n, info, cfg, args.w_down_inject.dtype());

        // Validate residual.
        if (args.residual.layout() != Layout::TILE || args.residual.dtype() != ttnn::DataType::FLOAT32 ||
            !is_dram_interleaved(args.residual)) {
            throw std::invalid_argument("gr_site_deferred: residual must be FLOAT32 TILE DRAM INTERLEAVED");
        }
        const auto& res_shape = args.residual.logical_shape();
        validate_unit_batch_dims(res_shape, "residual");
        if (res_shape[-2] != detail::kGrSiteDeferredTile || res_shape[-1] != plan.k) {
            throw std::invalid_argument("gr_site_deferred: residual shape must be [..., 32, 8192]");
        }

        // Validate norm_w.
        if (args.norm_w.layout() != Layout::TILE || args.norm_w.dtype() != ttnn::DataType::BFLOAT16 ||
            !is_interleaved(args.norm_w)) {
            throw std::invalid_argument("gr_site_deferred: norm_w must be BFLOAT16 TILE INTERLEAVED");
        }
        const auto& nw_shape = args.norm_w.logical_shape();
        validate_unit_batch_dims(nw_shape, "norm_w");
        if ((nw_shape[-2] != 1 && nw_shape[-2] != detail::kGrSiteDeferredTile) || nw_shape[-1] != plan.k) {
            throw std::invalid_argument("gr_site_deferred: norm_w shape must be [..., 1|32, 8192]");
        }

        // Validate w_down_inject.
        if (args.w_down_inject.layout() != Layout::TILE) {
            throw std::invalid_argument("gr_site_deferred: w_down_inject must have TILE layout");
        }
        const auto& w_shape = args.w_down_inject.logical_shape();
        validate_unit_batch_dims(w_shape, "w_down_inject");
        if (w_shape[-2] != plan.n || w_shape[-1] != plan.k) {
            throw std::invalid_argument("gr_site_deferred: w_down_inject shape must be [..., N, K]");
        }
        if (args.w_down_inject.memory_config() !=
            gr_down_weight_memory_config(plan.k, plan.n, args.w_down_inject.dtype(), *dev)) {
            throw std::invalid_argument(
                "gr_site_deferred: w_down_inject memory config does not match gr_down_weight_memory_config");
        }

        // Validate write inputs and residual_out.
        if (has_write) {
            const Tensor& y = *args.y;
            if (y.device() != dev || y.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_site_deferred: y must be TILE on the same device");
            }
            if (has_combine) {
                if (y.dtype() != ttnn::DataType::FLOAT32 && y.dtype() != ttnn::DataType::BFLOAT16) {
                    throw std::invalid_argument(
                        "gr_site_deferred: y dtype must be FLOAT32 or BFLOAT16 in FfnCombine mode");
                }
            } else if (y.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_site_deferred: y dtype must be FLOAT32");
            }
            const auto& y_shape = y.logical_shape();
            validate_unit_batch_dims(y_shape, "y");
            if (y_shape[-2] != detail::kGrSiteDeferredTile || y_shape[-1] != plan.stream_width) {
                throw std::invalid_argument("gr_site_deferred: y shape must be [..., 32, 2048]");
            }
            (void)inspect_16c_input(y, "y");

            const Tensor& pi = *args.post_in;
            if (pi.device() != dev || pi.layout() != Layout::TILE || pi.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_site_deferred: post_in must be FLOAT32 TILE on the same device");
            }
            const auto& pi_shape = pi.logical_shape();
            validate_unit_batch_dims(pi_shape, "post_in");
            if (is_dram_interleaved(pi)) {
                if (pi_shape[-2] != detail::kGrSiteDeferredTile || pi_shape[-1] != detail::kGrSiteDeferredTile) {
                    throw std::invalid_argument("gr_site_deferred: DRAM post_in shape must be [..., 32, 32]");
                }
            } else if (pi.memory_config() == gr_write_norm_post_l1_memory_config(info)) {
                if (pi_shape[-2] != detail::kGrSiteDeferredPostReplicas * detail::kGrSiteDeferredTile ||
                    pi_shape[-1] != detail::kGrSiteDeferredTile) {
                    throw std::invalid_argument("gr_site_deferred: L1 post_in shape must be [..., 128, 32]");
                }
            } else {
                throw std::invalid_argument(
                    "gr_site_deferred: post_in must be DRAM INTERLEAVED or match gr_write_norm_post_l1_memory_config");
            }

            const Tensor& ro = *args.residual_out;
            if (ro.device() != dev || ro.layout() != Layout::TILE || ro.dtype() != ttnn::DataType::FLOAT32 ||
                !is_dram_interleaved(ro)) {
                throw std::invalid_argument("gr_site_deferred: residual_out must be FLOAT32 TILE DRAM INTERLEAVED");
            }
            const auto& ro_shape = ro.logical_shape();
            validate_unit_batch_dims(ro_shape, "residual_out");
            if (ro_shape[-2] != detail::kGrSiteDeferredTile || ro_shape[-1] != plan.k) {
                throw std::invalid_argument("gr_site_deferred: residual_out shape must be [..., 32, 8192]");
            }
            if (ro.buffer() == args.residual.buffer() || ro.buffer() == y.buffer() || ro.buffer() == pi.buffer()) {
                throw std::invalid_argument("gr_site_deferred: residual_out must not alias residual, y, or post_in");
            }
        }

        if (has_combine) {
            const Tensor& sh = *args.shared_y;
            if (sh.device() != dev || sh.layout() != Layout::TILE ||
                (sh.dtype() != ttnn::DataType::FLOAT32 && sh.dtype() != ttnn::DataType::BFLOAT16)) {
                throw std::invalid_argument(
                    "gr_site_deferred: shared_y must be FLOAT32 or BFLOAT16 TILE on the same device");
            }
            const auto& sh_shape = sh.logical_shape();
            validate_unit_batch_dims(sh_shape, "shared_y");
            if (sh_shape[-2] != detail::kGrSiteDeferredTile || sh_shape[-1] != plan.stream_width) {
                throw std::invalid_argument("gr_site_deferred: shared_y shape must be [..., 32, 2048]");
            }
            (void)inspect_16c_input(sh, "shared_y");
            if (args.residual_out->buffer() == sh.buffer()) {
                throw std::invalid_argument("gr_site_deferred: residual_out must not alias shared_y");
            }
        }

        // Validate xn_out.
        if (args.xn_out.layout() != Layout::TILE || args.xn_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_site_deferred: xn_out must be FLOAT32 TILE");
        }
        const auto& xn_shape = args.xn_out.logical_shape();
        validate_unit_batch_dims(xn_shape, "xn_out");
        if (xn_shape[-2] != detail::kGrSiteDeferredTile || xn_shape[-1] != plan.k) {
            throw std::invalid_argument("gr_site_deferred: xn_out shape must be [..., 32, 8192]");
        }
        (void)inspect_xn_out(args.xn_out, plan);
        if (args.xn_out.buffer() == args.residual.buffer() || args.xn_out.buffer() == args.w_down_inject.buffer() ||
            (has_write && args.xn_out.buffer() == args.residual_out->buffer())) {
            throw std::invalid_argument("gr_site_deferred: xn_out must not alias inputs or residual_out");
        }

        // Validate act_out.
        if (args.act_out.layout() != Layout::TILE || args.act_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_site_deferred: act_out must be FLOAT32 TILE");
        }
        const auto& act_shape = args.act_out.logical_shape();
        validate_unit_batch_dims(act_shape, "act_out");
        if (act_shape[-2] != detail::kGrSiteDeferredTile || act_shape[-1] != detail::kGrSiteDeferredActN) {
            throw std::invalid_argument("gr_site_deferred: act_out shape must be [..., 32, 256]");
        }
        if (!is_dram_interleaved(args.act_out) && args.act_out.memory_config() != gr_down_act_l1_memory_config(info)) {
            throw std::invalid_argument(
                "gr_site_deferred: act_out must be DRAM INTERLEAVED or match gr_down_act_l1_memory_config(dev)");
        }
        if (args.act_out.buffer() == args.xn_out.buffer() || args.act_out.buffer() == args.residual.buffer() ||
            args.act_out.buffer() == args.w_down_inject.buffer()) {
            throw std::invalid_argument("gr_site_deferred: act_out must not alias other tensors");
        }

        // Validate post_out.
        if (args.post_out.has_value()) {
            const Tensor& po = *args.post_out;
            if (po.device() != dev || po.layout() != Layout::TILE || po.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_site_deferred: post_out must be FLOAT32 TILE on the same device");
            }
            const auto& po_shape = po.logical_shape();
            validate_unit_batch_dims(po_shape, "post_out");
            if (is_dram_interleaved(po)) {
                if (po_shape[-2] != detail::kGrSiteDeferredTile || po_shape[-1] != detail::kGrSiteDeferredTile) {
                    throw std::invalid_argument("gr_site_deferred: DRAM post_out shape must be [..., 32, 32]");
                }
            } else if (po.memory_config() == gr_down_post_l1_memory_config(info)) {
                if (po_shape[-2] != detail::kGrSiteDeferredPostReplicas * detail::kGrSiteDeferredTile ||
                    po_shape[-1] != detail::kGrSiteDeferredTile) {
                    throw std::invalid_argument(
                        "gr_site_deferred: L1-replicated post_out shape must be [..., 128, 32]");
                }
            } else {
                throw std::invalid_argument(
                    "gr_site_deferred: post_out must be DRAM INTERLEAVED or match gr_down_post_l1_memory_config(dev)");
            }
            if (po.buffer() == args.act_out.buffer() || po.buffer() == args.xn_out.buffer() ||
                (has_write && po.buffer() == args.post_in->buffer())) {
                throw std::invalid_argument("gr_site_deferred: post_out must not alias post_in, xn_out, or act_out");
            }
        }

        // Validate live_rows_table.
        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            if (lr.device() != dev || lr.dtype() != ttnn::DataType::UINT32 || lr.layout() != Layout::ROW_MAJOR ||
                lr.logical_shape().volume() != 1 ||
                lr.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
                throw std::invalid_argument(
                    "gr_site_deferred: live_rows_table must be UINT32 ROW_MAJOR INTERLEAVED of volume 1");
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.act_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.act_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.mode,
            attrs.emit_inject,
            attrs.eps_bits,
            attrs.zero_centred,
            attrs.fidelity,
            attrs.k,
            attrs.n,
            args.residual.memory_config(),
            args.y.has_value(),
            args.y.has_value() ? args.y->dtype() : ttnn::DataType::INVALID,
            args.y.has_value() ? args.y->memory_config() : MemoryConfig{},
            args.shared_y.has_value(),
            args.shared_y.has_value() ? args.shared_y->dtype() : ttnn::DataType::INVALID,
            args.shared_y.has_value() ? args.shared_y->memory_config() : MemoryConfig{},
            args.post_in.has_value(),
            args.post_in.has_value() ? args.post_in->memory_config() : MemoryConfig{},
            args.norm_w.memory_config(),
            args.w_down_inject.dtype(),
            args.w_down_inject.memory_config(),
            args.residual_out.has_value(),
            args.residual_out.has_value() ? args.residual_out->memory_config() : MemoryConfig{},
            args.xn_out.memory_config(),
            args.act_out.memory_config(),
            args.post_out.has_value(),
            args.post_out.has_value() ? args.post_out->memory_config() : MemoryConfig{},
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void gr_site_deferred(
    const ttnn::Tensor& residual,
    std::optional<ttnn::Tensor> y,
    std::optional<ttnn::Tensor> shared_y,
    std::optional<ttnn::Tensor> post_in,
    const ttnn::Tensor& norm_w,
    const ttnn::Tensor& w_down_inject,
    std::optional<ttnn::Tensor> residual_out,
    const ttnn::Tensor& xn_out,
    const ttnn::Tensor& act_out,
    std::optional<ttnn::Tensor> post_out,
    const GrSiteDeferredConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> scales) {
    if (residual.device() == nullptr || norm_w.device() == nullptr || w_down_inject.device() == nullptr ||
        xn_out.device() == nullptr || act_out.device() == nullptr) {
        throw std::invalid_argument(
            "gr_site_deferred: residual, norm_w, w_down_inject, xn_out, and act_out must be on a device");
    }

    const std::uint32_t k = detail::kGrSiteDeferredK;
    const std::uint32_t n = cfg.emit_inject ? detail::kGrSiteDeferredInjectN : detail::kGrSiteDeferredActN;

    if (cfg.weight_format.has_value()) {
        if (*cfg.weight_format == WeightFormat::Q8Code) {
            const auto info = dense_stream_device_info(*residual.device());
            (void)detail::plan_gr_site_deferred(k, n, info, cfg, w_down_inject.dtype());
            if (!scales.has_value()) {
                throw std::invalid_argument("gr_site_deferred: WeightFormat::Q8Code requires a scale tensor");
            }
            throw std::invalid_argument(
                "gr_site_deferred: WeightFormat::Q8Code kernel decode is deferred to OP-Q8-CODE-MATMUL");
        }
        if (*cfg.weight_format != detail::weight_format_from_dtype(w_down_inject.dtype())) {
            throw std::invalid_argument("gr_site_deferred: cfg.weight_format does not match w_down_inject dtype");
        }
    }

    GrSiteDeferredDeviceOperation::operation_attributes_t attrs{
        .mode = cfg.mode,
        .emit_inject = cfg.emit_inject,
        .eps_bits = std::bit_cast<std::uint32_t>(cfg.eps),
        .zero_centred = cfg.zero_centred,
        .fidelity = cfg.fidelity,
        .k = k,
        .n = n,
    };
    GrSiteDeferredDeviceOperation::tensor_args_t args{
        .residual = residual,
        .y = std::move(y),
        .shared_y = std::move(shared_y),
        .post_in = std::move(post_in),
        .norm_w = norm_w,
        .w_down_inject = w_down_inject,
        .residual_out = std::move(residual_out),
        .xn_out = xn_out,
        .act_out = act_out,
        .post_out = std::move(post_out),
        .live_rows_table = std::move(live_rows_table),
    };
    ttnn::device_operation::launch<GrSiteDeferredDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
