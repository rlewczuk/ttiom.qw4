// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_write_norm.hpp"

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

#include "ops/gr_write_norm/gr_write_norm_kernel_sources.hpp"
#include "ops/gr_write_norm/plan.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

tt::DataFormat to_data_format(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case ttnn::DataType::FLOAT32: return tt::DataFormat::Float32;
        default: throw std::invalid_argument("gr_write_norm: unsupported DataType");
    }
}

std::uint32_t tile_bytes_of(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return 2048U;
        case ttnn::DataType::FLOAT32: return 4096U;
        default: throw std::invalid_argument("gr_write_norm: unsupported DataType");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("gr_write_norm: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("gr_write_norm: ") + name + " leading batch dimensions must be 1");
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
            std::string("gr_write_norm: ") + name + " must be DRAM INTERLEAVED or 16-core L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *t.memory_config().shard_spec();
    if (spec.shape[0] != detail::kGrWriteNormTile ||
        spec.shape[1] != detail::kGrWriteNormTilesPerWorker * detail::kGrWriteNormTile) {
        throw std::invalid_argument(std::string("gr_write_norm: ") + name + " L1 shard shape must be {32, 128}");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != detail::kGrWriteNormChunksPerStream) {
        throw std::invalid_argument(std::string("gr_write_norm: ") + name + " L1 shard must span 16 cores");
    }
    out.is_l1 = true;
    out.shard_cores = cores;
    return out;
}

struct XnOutInfo {
    std::uint32_t mode = 0;  // 0=DRAM, 1=L1 64c zero-copy, 2=L1 16c
    std::vector<CoreCoord> shard_cores_16c;
};

XnOutInfo inspect_xn_out(const Tensor& xn, const DenseStreamDeviceInfo& info) {
    XnOutInfo out;
    if (is_dram_interleaved(xn)) {
        out.mode = 0;
        return out;
    }
    if (!is_l1_width_sharded(xn) || !xn.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument("gr_write_norm: xn_out must be DRAM INTERLEAVED or L1 WIDTH_SHARDED (64c or 16c)");
    }
    if (xn.memory_config() == gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c)) {
        out.mode = 1;
        return out;
    }
    const ShardSpec& spec = *xn.memory_config().shard_spec();
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (spec.shape[0] == detail::kGrWriteNormTile &&
        spec.shape[1] == detail::kGrWriteNormTotalWidth / detail::kGrWriteNormChunksPerStream &&
        cores.size() == detail::kGrWriteNormChunksPerStream) {
        out.mode = 2;
        out.shard_cores_16c = cores;
        return out;
    }
    throw std::invalid_argument(
        "gr_write_norm: xn_out L1 memory config must match 64c ({0,0}..{7,7} {32,128}) or 16c ({32,512})");
}

struct GrWriteNormDeviceOperation {
    struct operation_attributes_t {
        GrWriteNormMode mode = GrWriteNormMode::WriteNorm;
        std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(1e-6f);
        bool zero_centred = true;
        bool allow_half_live = true;
    };
    struct tensor_args_t {
        const Tensor& residual;
        std::optional<Tensor> y;
        std::optional<Tensor> shared_y;
        std::optional<Tensor> post;
        std::optional<Tensor> norm_w;
        std::optional<Tensor> residual_out;
        std::optional<Tensor> xn_out;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.residual.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const GrWriteNormConfig cfg{
                .mode = attrs.mode,
                .eps = std::bit_cast<float>(attrs.eps_bits),
                .zero_centred = attrs.zero_centred,
            };
            const detail::GrWriteNormPlan p = detail::plan_gr_write_norm(info, cfg);

            const bool has_write = detail::gr_write_norm_has_write(attrs.mode);
            const bool has_norm = detail::gr_write_norm_has_norm(attrs.mode);
            const bool has_combine = detail::gr_write_norm_has_ffn_combine(attrs.mode);
            const bool has_live = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;

            const Input16cInfo y_info = has_write ? inspect_16c_input(*args.y, "y") : Input16cInfo{};
            const Input16cInfo sh_info = has_combine ? inspect_16c_input(*args.shared_y, "shared_y") : Input16cInfo{};
            const bool post_is_l1 = has_write && args.post->memory_config().buffer_type() == BufferType::L1;
            const XnOutInfo xn_info = has_norm ? inspect_xn_out(*args.xn_out, info) : XnOutInfo{};

            const CoreRangeSet worker_crs(
                CoreRange({0, 0}, {detail::kGrWriteNormGridX - 1, detail::kGrWriteNormGridY - 1}));

            constexpr std::uint32_t cb_res = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_y = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_shared = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_post = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_post_raw = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_wraw = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_rprime = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_s = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_scale = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_live_scratch = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_live_brisc = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_16;

            constexpr std::uint32_t sem_partials = 0;
            constexpr std::uint32_t sem_scales = 1;
            constexpr std::uint32_t sem_one = 2;

            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;
            const std::uint32_t y_tile = has_write ? tile_bytes_of(args.y->dtype()) : fp32_tile;
            const tt::DataFormat y_fmt = has_write ? to_data_format(args.y->dtype()) : tt::DataFormat::Float32;
            const std::uint32_t sh_tile = has_combine ? tile_bytes_of(args.shared_y->dtype()) : fp32_tile;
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

            add_cb(cb_res, tt::DataFormat::Float32, detail::kGrWriteNormTilesPerWorker * fp32_tile, fp32_tile);
            if (has_write) {
                add_cb(cb_y, y_fmt, detail::kGrWriteNormTilesPerWorker * y_tile, y_tile);
                add_cb(cb_post, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                add_cb(cb_post_raw, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                add_cb(cb_rprime, tt::DataFormat::Float32, detail::kGrWriteNormTilesPerWorker * fp32_tile, fp32_tile);
            }
            if (has_combine) {
                add_cb(cb_shared, sh_fmt, detail::kGrWriteNormTilesPerWorker * sh_tile, sh_tile);
            }
            if (has_norm) {
                add_cb(cb_wraw, tt::DataFormat::Float16_b, detail::kGrWriteNormTilesPerWorker * bf16_tile, bf16_tile);
                add_cb(cb_w, tt::DataFormat::Float32, detail::kGrWriteNormTilesPerWorker * fp32_tile, fp32_tile);
                add_cb(cb_part, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                add_cb(cb_recv, tt::DataFormat::Float32, detail::kGrWriteNormChunksPerStream * fp32_tile, fp32_tile);
                add_cb(cb_s, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                add_cb(cb_scale, tt::DataFormat::Float32, fp32_tile, fp32_tile);
                if (xn_info.mode == 1) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_xn, *args.xn_out));
                } else {
                    add_cb(cb_xn, tt::DataFormat::Float32, detail::kGrWriteNormTilesPerWorker * fp32_tile, fp32_tile);
                }
            }
            if (has_live) {
                add_cb(cb_live_scratch, tt::DataFormat::RawUInt32, 64U, 64U);
                add_cb(cb_live_brisc, tt::DataFormat::RawUInt32, 64U, 64U);
            }

            if (has_norm) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_partials, .core_ranges = worker_crs, .initial_value = 0});
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_scales, .core_ranges = worker_crs, .initial_value = 0});
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1});
            }

            const Buffer& fallback_buf = *args.residual.buffer();
            const std::string half_live_prefix =
                attrs.allow_half_live ? "#define TTIOM_ALLOW_HALF_LIVE 1\n" : "#define TTIOM_ALLOW_HALF_LIVE 0\n";

            // NCRISC (NOC_0): reader.
            KernelDescriptor reader;
            reader.kernel_source = half_live_prefix + gr_write_norm_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_res,
                cb_y,
                cb_shared,
                cb_post,
                cb_post_raw,
                cb_wraw,
                cb_w,
                cb_recv,
                cb_scale,
                cb_live_scratch,
                has_write ? 1U : 0U,
                has_norm ? 1U : 0U,
                has_combine ? 1U : 0U,
                y_info.is_l1 ? 1U : 0U,
                y_tile,
                sh_info.is_l1 ? 1U : 0U,
                sh_tile,
                post_is_l1 ? 1U : 0U,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                sem_partials,
                sem_scales,
            };
            TensorAccessorArgs(*args.residual.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs((has_write && !y_info.is_l1) ? *args.y->buffer() : fallback_buf)
                .append_to(reader.compile_time_args);
            TensorAccessorArgs((has_combine && !sh_info.is_l1) ? *args.shared_y->buffer() : fallback_buf)
                .append_to(reader.compile_time_args);
            TensorAccessorArgs((has_write && !post_is_l1) ? *args.post->buffer() : fallback_buf)
                .append_to(reader.compile_time_args);
            TensorAccessorArgs(has_norm ? *args.norm_w->buffer() : fallback_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : fallback_buf)
                .append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): writer.
            KernelDescriptor writer;
            writer.kernel_source = half_live_prefix + gr_write_norm_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_rprime,
                cb_part,
                cb_recv,
                cb_s,
                cb_scale,
                cb_xn,
                cb_live_brisc,
                has_write ? 1U : 0U,
                has_norm ? 1U : 0U,
                xn_info.mode,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                sem_partials,
                sem_scales,
                sem_one,
            };
            TensorAccessorArgs(has_write ? *args.residual_out->buffer() : fallback_buf)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs((has_norm && xn_info.mode == 0) ? *args.xn_out->buffer() : fallback_buf)
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : fallback_buf)
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // TRISC: compute.
            constexpr float inv_g = 1.0f / static_cast<float>(detail::kGrWriteNormStreamWidth);
            KernelDescriptor compute;
            compute.kernel_source = half_live_prefix + gr_write_norm_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            const bool y_is_bf16 = has_write && args.y->dtype() == ttnn::DataType::BFLOAT16;
            const bool sh_is_bf16 = has_combine && args.shared_y->dtype() == ttnn::DataType::BFLOAT16;
            compute.compile_time_args = {
                cb_res,
                cb_y,
                cb_shared,
                cb_post,
                cb_w,
                cb_rprime,
                cb_part,
                cb_recv,
                cb_s,
                cb_scale,
                cb_xn,
                cb_live_scratch,
                has_write ? 1U : 0U,
                has_norm ? 1U : 0U,
                has_combine ? 1U : 0U,
                attrs.zero_centred ? 1U : 0U,
                attrs.eps_bits,
                std::bit_cast<std::uint32_t>(inv_g),
                has_live ? 1U : 0U,
                y_is_bf16 ? 1U : 0U,
                sh_is_bf16 ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_res] = UnpackToDestMode::UnpackToDestFp32;
            if (has_write) {
                cc.unpack_to_dest_mode[cb_y] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_post] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_rprime] = UnpackToDestMode::UnpackToDestFp32;
            }
            if (has_combine) {
                cc.unpack_to_dest_mode[cb_shared] = UnpackToDestMode::UnpackToDestFp32;
            }
            if (has_norm) {
                cc.unpack_to_dest_mode[cb_w] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_scale] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            // Precompute per-stream physical reducer, multicast box (NOC_1: max -> min), and post L1 coords.
            std::array<std::uint32_t, detail::kGrWriteNormStreams> reducer_xy{};
            std::array<std::uint32_t, detail::kGrWriteNormStreams> mcast_start_xy{};
            std::array<std::uint32_t, detail::kGrWriteNormStreams> mcast_end_xy{};
            std::array<std::uint32_t, detail::kGrWriteNormStreams> post_xy{};
            for (std::uint32_t s = 0; s < detail::kGrWriteNormStreams; ++s) {
                reducer_xy[s] = pack_xy(dev->worker_core_from_logical_core(p.reducer_cores[s]));
                const CoreCoord phys_min = dev->worker_core_from_logical_core(p.stream_mcast_boxes[s].start_coord);
                const CoreCoord phys_max = dev->worker_core_from_logical_core(p.stream_mcast_boxes[s].end_coord);
                // Writer runs on NOC_1: multicast start is (max_x, max_y), end is (min_x, min_y).
                mcast_start_xy[s] = pack_xy(phys_max);
                mcast_end_xy[s] = pack_xy(phys_min);
                post_xy[s] = pack_xy(dev->worker_core_from_logical_core(p.post_l1_cores[s]));
            }

            const auto opt_buf = [](const std::optional<Tensor>& t) -> std::variant<std::uint32_t, Buffer*> {
                if (t.has_value()) {
                    return t->buffer();
                }
                return std::uint32_t{0};
            };

            for (std::uint32_t s = 0; s < detail::kGrWriteNormStreams; ++s) {
                for (std::uint32_t c = 0; c < detail::kGrWriteNormChunksPerStream; ++c) {
                    const CoreCoord core = p.worker_cores[s * detail::kGrWriteNormChunksPerStream + c];
                    const std::uint32_t y_xy =
                        y_info.is_l1 ? pack_xy(dev->worker_core_from_logical_core(y_info.shard_cores[c])) : 0U;
                    const std::uint32_t sh_xy =
                        sh_info.is_l1 ? pack_xy(dev->worker_core_from_logical_core(sh_info.shard_cores[c])) : 0U;
                    const std::uint32_t p_xy = post_is_l1 ? post_xy[s] : 0U;

                    reader.emplace_runtime_args(
                        core,
                        {args.residual.buffer(),
                         opt_buf(args.y),
                         opt_buf(args.shared_y),
                         opt_buf(args.post),
                         opt_buf(args.norm_w),
                         opt_buf(args.live_rows_table),
                         s,
                         c,
                         y_xy,
                         sh_xy,
                         p_xy});

                    const std::uint32_t xn16_idx = s * 4U + (c / 4U);
                    const std::uint32_t xn16_xy =
                        (xn_info.mode == 2)
                            ? pack_xy(dev->worker_core_from_logical_core(xn_info.shard_cores_16c[xn16_idx]))
                            : 0U;
                    const std::uint32_t xn16_tile_off = (xn_info.mode == 2) ? ((c % 4U) * 4U) : 0U;

                    writer.emplace_runtime_args(
                        core,
                        {opt_buf(args.residual_out),
                         opt_buf(args.xn_out),
                         opt_buf(args.live_rows_table),
                         s,
                         c,
                         reducer_xy[s],
                         mcast_start_xy[s],
                         mcast_end_xy[s],
                         xn16_xy,
                         xn16_tile_off});

                    compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{c == 0 ? 1U : 0U});
                }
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
        if (args.residual.device() == nullptr) {
            throw std::invalid_argument("gr_write_norm: residual must be on a device");
        }
        auto* dev = args.residual.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        const GrWriteNormConfig cfg{
            .mode = attrs.mode,
            .eps = std::bit_cast<float>(attrs.eps_bits),
            .zero_centred = attrs.zero_centred,
        };
        (void)detail::plan_gr_write_norm(info, cfg);

        const bool has_write = detail::gr_write_norm_has_write(attrs.mode);
        const bool has_norm = detail::gr_write_norm_has_norm(attrs.mode);
        const bool has_combine = detail::gr_write_norm_has_ffn_combine(attrs.mode);

        // Residual validation.
        if (args.residual.layout() != Layout::TILE) {
            throw std::invalid_argument("gr_write_norm: residual must have TILE layout");
        }
        if (args.residual.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_write_norm: residual dtype must be FLOAT32");
        }
        if (!is_dram_interleaved(args.residual)) {
            throw std::invalid_argument("gr_write_norm: residual must be DRAM INTERLEAVED");
        }
        const auto& res_shape = args.residual.logical_shape();
        validate_unit_batch_dims(res_shape, "residual");
        if (res_shape[-2] != detail::kGrWriteNormTile || res_shape[-1] != detail::kGrWriteNormTotalWidth) {
            throw std::invalid_argument("gr_write_norm: residual shape must be [..., 32, 8192]");
        }

        // Presence checks for mode-required tensors.
        if (has_write) {
            if (!args.y.has_value()) {
                throw std::invalid_argument("gr_write_norm: y is required for this mode");
            }
            if (!args.post.has_value()) {
                throw std::invalid_argument("gr_write_norm: post is required for this mode");
            }
            if (!args.residual_out.has_value()) {
                throw std::invalid_argument("gr_write_norm: residual_out is required for this mode");
            }
        }
        if (has_combine && !args.shared_y.has_value()) {
            throw std::invalid_argument("gr_write_norm: shared_y is required for FfnCombine modes");
        }
        if (has_norm) {
            if (!args.norm_w.has_value()) {
                throw std::invalid_argument("gr_write_norm: norm_w is required for this mode");
            }
            if (!args.xn_out.has_value()) {
                throw std::invalid_argument("gr_write_norm: xn_out is required for this mode");
            }
        }

        if (has_write) {
            const Tensor& y = *args.y;
            if (y.device() != dev) {
                throw std::invalid_argument("gr_write_norm: y must be on the same device as residual");
            }
            if (y.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_write_norm: y must have TILE layout");
            }
            if (has_combine) {
                if (y.dtype() != ttnn::DataType::FLOAT32 && y.dtype() != ttnn::DataType::BFLOAT16) {
                    throw std::invalid_argument(
                        "gr_write_norm: y dtype must be FLOAT32 or BFLOAT16 in FfnCombine mode");
                }
            } else if (y.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_write_norm: y dtype must be FLOAT32");
            }
            const auto& y_shape = y.logical_shape();
            validate_unit_batch_dims(y_shape, "y");
            if (y_shape[-2] != detail::kGrWriteNormTile || y_shape[-1] != detail::kGrWriteNormStreamWidth) {
                throw std::invalid_argument("gr_write_norm: y shape must be [..., 32, 2048]");
            }
            (void)inspect_16c_input(y, "y");

            const Tensor& post = *args.post;
            if (post.device() != dev) {
                throw std::invalid_argument("gr_write_norm: post must be on the same device as residual");
            }
            if (post.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_write_norm: post must have TILE layout");
            }
            if (post.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_write_norm: post dtype must be FLOAT32");
            }
            const auto& post_shape = post.logical_shape();
            validate_unit_batch_dims(post_shape, "post");
            if (is_dram_interleaved(post)) {
                if (post_shape[-2] != detail::kGrWriteNormTile || post_shape[-1] != detail::kGrWriteNormTile) {
                    throw std::invalid_argument("gr_write_norm: DRAM post shape must be [..., 32, 32]");
                }
            } else if (post.memory_config() == gr_write_norm_post_l1_memory_config(info)) {
                if (post_shape[-2] != detail::kGrWriteNormPostReplicas * detail::kGrWriteNormTile ||
                    post_shape[-1] != detail::kGrWriteNormTile) {
                    throw std::invalid_argument("gr_write_norm: L1-replicated post shape must be [..., 128, 32]");
                }
            } else {
                throw std::invalid_argument(
                    "gr_write_norm: post must be DRAM INTERLEAVED or match gr_write_norm_post_l1_memory_config(dev)");
            }

            const Tensor& ro = *args.residual_out;
            if (ro.device() != dev) {
                throw std::invalid_argument("gr_write_norm: residual_out must be on the same device as residual");
            }
            if (ro.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_write_norm: residual_out must have TILE layout");
            }
            if (ro.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_write_norm: residual_out dtype must be FLOAT32");
            }
            if (!is_dram_interleaved(ro)) {
                throw std::invalid_argument("gr_write_norm: residual_out must be DRAM INTERLEAVED");
            }
            const auto& ro_shape = ro.logical_shape();
            validate_unit_batch_dims(ro_shape, "residual_out");
            if (ro_shape[-2] != detail::kGrWriteNormTile || ro_shape[-1] != detail::kGrWriteNormTotalWidth) {
                throw std::invalid_argument("gr_write_norm: residual_out shape must be [..., 32, 8192]");
            }
            if (ro.buffer() == args.residual.buffer() || ro.buffer() == y.buffer() || ro.buffer() == post.buffer()) {
                throw std::invalid_argument("gr_write_norm: residual_out must not alias residual, y, or post");
            }
        }

        if (has_combine) {
            const Tensor& sh = *args.shared_y;
            if (sh.device() != dev) {
                throw std::invalid_argument("gr_write_norm: shared_y must be on the same device as residual");
            }
            if (sh.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_write_norm: shared_y must have TILE layout");
            }
            if (sh.dtype() != ttnn::DataType::FLOAT32 && sh.dtype() != ttnn::DataType::BFLOAT16) {
                throw std::invalid_argument("gr_write_norm: shared_y dtype must be FLOAT32 or BFLOAT16");
            }
            const auto& sh_shape = sh.logical_shape();
            validate_unit_batch_dims(sh_shape, "shared_y");
            if (sh_shape[-2] != detail::kGrWriteNormTile || sh_shape[-1] != detail::kGrWriteNormStreamWidth) {
                throw std::invalid_argument("gr_write_norm: shared_y shape must be [..., 32, 2048]");
            }
            (void)inspect_16c_input(sh, "shared_y");
            if (args.residual_out->buffer() == sh.buffer()) {
                throw std::invalid_argument("gr_write_norm: residual_out must not alias shared_y");
            }
        }

        if (has_norm) {
            const Tensor& w = *args.norm_w;
            if (w.device() != dev) {
                throw std::invalid_argument("gr_write_norm: norm_w must be on the same device as residual");
            }
            if (w.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_write_norm: norm_w must have TILE layout");
            }
            if (w.dtype() != ttnn::DataType::BFLOAT16) {
                throw std::invalid_argument("gr_write_norm: norm_w dtype must be BFLOAT16");
            }
            if (!is_interleaved(w)) {
                throw std::invalid_argument("gr_write_norm: norm_w must be DRAM or L1 INTERLEAVED");
            }
            const auto& w_shape = w.logical_shape();
            validate_unit_batch_dims(w_shape, "norm_w");
            if ((w_shape[-2] != 1 && w_shape[-2] != detail::kGrWriteNormTile) ||
                w_shape[-1] != detail::kGrWriteNormTotalWidth) {
                throw std::invalid_argument("gr_write_norm: norm_w shape must be [..., 1|32, 8192]");
            }

            const Tensor& xn = *args.xn_out;
            if (xn.device() != dev) {
                throw std::invalid_argument("gr_write_norm: xn_out must be on the same device as residual");
            }
            if (xn.layout() != Layout::TILE) {
                throw std::invalid_argument("gr_write_norm: xn_out must have TILE layout");
            }
            if (xn.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_write_norm: xn_out dtype must be FLOAT32");
            }
            const auto& xn_shape = xn.logical_shape();
            validate_unit_batch_dims(xn_shape, "xn_out");
            if (xn_shape[-2] != detail::kGrWriteNormTile || xn_shape[-1] != detail::kGrWriteNormTotalWidth) {
                throw std::invalid_argument("gr_write_norm: xn_out shape must be [..., 32, 8192]");
            }
            (void)inspect_xn_out(xn, info);
            if (xn.buffer() == args.residual.buffer() || xn.buffer() == w.buffer() ||
                (has_write && (xn.buffer() == args.residual_out->buffer() || xn.buffer() == args.y->buffer() ||
                               xn.buffer() == args.post->buffer())) ||
                (has_combine && xn.buffer() == args.shared_y->buffer())) {
                throw std::invalid_argument("gr_write_norm: xn_out must not alias any input or residual_out");
            }
            if (has_write && args.residual_out->buffer() == w.buffer()) {
                throw std::invalid_argument("gr_write_norm: residual_out must not alias norm_w");
            }
        }

        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            if (lr.device() != dev) {
                throw std::invalid_argument("gr_write_norm: live_rows_table must be on the same device as residual");
            }
            if (lr.dtype() != ttnn::DataType::UINT32) {
                throw std::invalid_argument("gr_write_norm: live_rows_table dtype must be UINT32");
            }
            if (lr.layout() != Layout::ROW_MAJOR) {
                throw std::invalid_argument("gr_write_norm: live_rows_table layout must be ROW_MAJOR");
            }
            if (lr.logical_shape().volume() != 1) {
                throw std::invalid_argument("gr_write_norm: live_rows_table must have volume 1");
            }
            if (!is_interleaved(lr)) {
                throw std::invalid_argument("gr_write_norm: live_rows_table must be INTERLEAVED");
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (detail::gr_write_norm_has_norm(attrs.mode)) {
            if (!args.xn_out.has_value()) {
                throw std::invalid_argument("gr_write_norm: xn_out is required for this mode");
            }
            return args.xn_out->tensor_spec();
        }
        if (!args.residual_out.has_value()) {
            throw std::invalid_argument("gr_write_norm: residual_out is required for this mode");
        }
        return args.residual_out->tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (detail::gr_write_norm_has_norm(attrs.mode)) {
            if (!args.xn_out.has_value()) {
                throw std::invalid_argument("gr_write_norm: xn_out is required for this mode");
            }
            return *args.xn_out;
        }
        if (!args.residual_out.has_value()) {
            throw std::invalid_argument("gr_write_norm: residual_out is required for this mode");
        }
        return *args.residual_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.mode,
            attrs.eps_bits,
            attrs.zero_centred,
            attrs.allow_half_live,
            args.residual.memory_config(),
            args.y.has_value(),
            args.y.has_value() ? args.y->dtype() : ttnn::DataType::INVALID,
            args.y.has_value() ? args.y->memory_config() : MemoryConfig{},
            args.shared_y.has_value(),
            args.shared_y.has_value() ? args.shared_y->dtype() : ttnn::DataType::INVALID,
            args.shared_y.has_value() ? args.shared_y->memory_config() : MemoryConfig{},
            args.post.has_value(),
            args.post.has_value() ? args.post->memory_config() : MemoryConfig{},
            args.norm_w.has_value(),
            args.norm_w.has_value() ? args.norm_w->memory_config() : MemoryConfig{},
            args.residual_out.has_value(),
            args.residual_out.has_value() ? args.residual_out->memory_config() : MemoryConfig{},
            args.xn_out.has_value(),
            args.xn_out.has_value() ? args.xn_out->memory_config() : MemoryConfig{},
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void gr_write_norm(
    const ttnn::Tensor& residual,
    std::optional<ttnn::Tensor> y,
    std::optional<ttnn::Tensor> shared_y,
    std::optional<ttnn::Tensor> post,
    std::optional<ttnn::Tensor> norm_w,
    std::optional<ttnn::Tensor> residual_out,
    std::optional<ttnn::Tensor> xn_out,
    const GrWriteNormConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    GrWriteNormDeviceOperation::operation_attributes_t attrs{
        .mode = cfg.mode,
        .eps_bits = std::bit_cast<std::uint32_t>(cfg.eps),
        .zero_centred = cfg.zero_centred,
        .allow_half_live = cfg.allow_half_live,
    };
    GrWriteNormDeviceOperation::tensor_args_t args{
        .residual = residual,
        .y = std::move(y),
        .shared_y = std::move(shared_y),
        .post = std::move(post),
        .norm_w = std::move(norm_w),
        .residual_out = std::move(residual_out),
        .xn_out = std::move(xn_out),
        .live_rows_table = std::move(live_rows_table),
    };
    ttnn::device_operation::launch<GrWriteNormDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
