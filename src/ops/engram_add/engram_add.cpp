// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/engram_add.hpp"

#include <array>
#include <bit>
#include <cmath>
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

#include "ops/engram_add/engram_add_kernel_sources.hpp"
#include "ops/engram_add/plan.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("engram_add: ") + name + " leading batch dimensions must be 1");
        }
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | static_cast<std::uint32_t>(phys.y);
}

void validate_norm_weight(const Tensor& w, IDevice* dev, const char* name) {
    if (w.device() != dev) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must be on the same device as key");
    }
    if (w.layout() != Layout::TILE) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must have TILE layout");
    }
    if (w.dtype() != ttnn::DataType::BFLOAT16 && w.dtype() != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " dtype must be BFLOAT16 or FLOAT32");
    }
    if (!is_interleaved(w)) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must be DRAM or L1 INTERLEAVED");
    }
    const auto& s = w.logical_shape();
    validate_unit_batch_dims(s, name);
    if ((s[-2] != 1 && s[-2] != detail::kEngramAddTile) || s[-1] != detail::kEngramAddTotalWidth) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " shape must be [..., 1|32, 8192]");
    }
}

void validate_u32_table(const Tensor& t, IDevice* dev, std::uint32_t expected_len, const char* name) {
    if (t.device() != dev) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must be on the same device as key");
    }
    if (t.dtype() != ttnn::DataType::UINT32) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " dtype must be UINT32");
    }
    if (t.layout() != Layout::ROW_MAJOR) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must have ROW_MAJOR layout");
    }
    if (!is_interleaved(t)) {
        throw std::invalid_argument(std::string("engram_add: ") + name + " must be INTERLEAVED");
    }
    if (t.logical_shape().rank() == 0 || t.logical_shape().volume() != expected_len ||
        t.logical_shape()[-1] != expected_len) {
        throw std::invalid_argument(
            std::string("engram_add: ") + name + " must be a single row of length " + std::to_string(expected_len) +
            " (got volume " + std::to_string(t.logical_shape().volume()) + ")");
    }
}

struct EngramAddDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(1e-6f);
        bool zero_centred = true;
    };
    struct tensor_args_t {
        const Tensor& key;
        const Tensor& value;
        const Tensor& streams;
        const Tensor& norm_key_w;
        const Tensor& norm_query_w;
        const Tensor& norm_conv_w;
        const Tensor& conv_w;
        const Tensor& history;
        const Tensor& tap0;
        const Tensor& tap1;
        const Tensor& tap2;
        const Tensor& hist0;
        const Tensor& hist1;
        const Tensor& hist2;
        const Tensor& write;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.key.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const std::uint32_t R = args.key.logical_shape()[-2];
            const std::uint32_t H_total = args.history.logical_shape()[-2];
            const EngramAddConfig cfg{
                .eps = std::bit_cast<float>(attrs.eps_bits),
                .zero_centred = attrs.zero_centred,
            };
            const detail::EngramAddPlan p = detail::plan_engram_add(info, R, H_total, cfg);

            const bool has_live = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;

            const CoreRangeSet worker_crs(
                CoreRange({0, 0}, {detail::kEngramAddGridX - 1, detail::kEngramAddGridY - 1}));
            CoreRangeSet all_crs = worker_crs;
            if (p.dedicated_reducers) {
                std::vector<CoreRange> ranges = {
                    CoreRange({0, 0}, {detail::kEngramAddGridX - 1, detail::kEngramAddGridY - 1})};
                for (std::uint32_t s = 0; s < detail::kEngramAddStreams; ++s) {
                    ranges.emplace_back(p.reducer_cores[s], p.reducer_cores[s]);
                }
                all_crs = CoreRangeSet(std::move(ranges));
            }

            constexpr std::uint32_t cb_key = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_streams = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_val = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_wk = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_wq = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_wc = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_wraw = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_conv_w = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_s = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_scale = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_gate = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_scale_n = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_gated = tt::CBIndex::c_14;
            constexpr std::uint32_t cb_n = tt::CBIndex::c_15;
            constexpr std::uint32_t cb_c_init = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_tap = tt::CBIndex::c_17;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_18;
            constexpr std::uint32_t cb_live_scratch = tt::CBIndex::c_19;
            constexpr std::uint32_t cb_live_brisc = tt::CBIndex::c_20;
            constexpr std::uint32_t cb_ncrisc_scratch = tt::CBIndex::c_21;
            constexpr std::uint32_t cb_streams_alt = tt::CBIndex::c_22;

            constexpr std::uint32_t sem_partials = 0;
            constexpr std::uint32_t sem_scales = 1;
            constexpr std::uint32_t sem_one = 2;

            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t tw = detail::kEngramAddTilesPerWorker;

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t idx, tt::DataFormat fmt, std::uint32_t total_bytes, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = total_bytes,
                    .core_ranges = all_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(idx),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };

            add_cb(cb_key, tt::DataFormat::Float32, p.stream_cb_slots * tw * fp32_tile, fp32_tile);
            add_cb(cb_streams, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            if (p.stream_cb_slots == 2U) {
                add_cb(cb_streams_alt, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            }
            add_cb(cb_val, tt::DataFormat::Float32, p.stream_cb_slots * tw * fp32_tile, fp32_tile);
            add_cb(cb_wk, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            add_cb(cb_wq, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            add_cb(cb_wc, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            add_cb(cb_wraw, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            add_cb(cb_conv_w, tt::DataFormat::Float32, 4U * tw * fp32_tile, fp32_tile);
            add_cb(cb_part, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_recv, tt::DataFormat::Float32, detail::kEngramAddChunksPerStream * fp32_tile, fp32_tile);
            add_cb(cb_s, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_scale, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_gate, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_scale_n, tt::DataFormat::Float32, fp32_tile, fp32_tile);
            add_cb(cb_gated, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            add_cb(cb_n, tt::DataFormat::Float32, p.cb_n_slots * tw * fp32_tile, fp32_tile);
            add_cb(cb_c_init, tt::DataFormat::Float32, tw * fp32_tile, fp32_tile);
            add_cb(cb_tap, tt::DataFormat::Float32, 3U * tw * fp32_tile, fp32_tile);
            add_cb(cb_out, tt::DataFormat::Float32, p.stream_cb_slots * tw * fp32_tile, fp32_tile);
            if (has_live) {
                add_cb(cb_live_scratch, tt::DataFormat::RawUInt32, 64U, 64U);
                add_cb(cb_live_brisc, tt::DataFormat::RawUInt32, 64U, 64U);
            }
            add_cb(cb_ncrisc_scratch, tt::DataFormat::RawUInt32, p.ncrisc_scratch_bytes, p.ncrisc_scratch_bytes);

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_partials, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_scales, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_one, .core_ranges = all_crs, .initial_value = 1});

            const Buffer& fallback_buf = *args.key.buffer();

            // NCRISC (NOC_0): reader.
            KernelDescriptor reader;
            reader.kernel_source = engram_add_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = all_crs;
            reader.compile_time_args = {
                cb_key,
                cb_streams,
                cb_val,
                cb_wk,
                cb_wq,
                cb_wc,
                cb_wraw,
                cb_conv_w,
                cb_recv,
                cb_scale,
                cb_gate,
                cb_scale_n,
                cb_n,
                cb_tap,
                cb_live_scratch,
                cb_ncrisc_scratch,
                p.R,
                p.num_tile_rows,
                p.H_total,
                p.max_hist_writes,
                args.norm_key_w.dtype() == ttnn::DataType::FLOAT32 ? 1U : 0U,
                args.norm_query_w.dtype() == ttnn::DataType::FLOAT32 ? 1U : 0U,
                args.norm_conv_w.dtype() == ttnn::DataType::FLOAT32 ? 1U : 0U,
                args.conv_w.dtype() == ttnn::DataType::FLOAT32 ? 1U : 0U,
                args.conv_w.layout() == Layout::ROW_MAJOR ? 1U : 0U,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                sem_partials,
                sem_scales,
                p.zero_slab_off,
                p.hist_tmp_off,
                p.tap_src_off,
                p.write_tbl_off,
                p.raw_tbl_off,
                p.hist_write_data_off,
                p.hist_write_slot_off,
                cb_streams_alt,
                p.stream_cb_slots == 2U ? 1U : 0U,
                p.dedicated_reducers ? 1U : 0U,
                attrs.zero_centred ? 1U : 0U,
            };
            TensorAccessorArgs(*args.key.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.streams.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.value.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.norm_key_w.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.norm_query_w.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.norm_conv_w.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.conv_w.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.history.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.tap0.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.tap1.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.tap2.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.hist0.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.hist1.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.hist2.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.write.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : fallback_buf)
                .append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): writer.
            KernelDescriptor writer;
            writer.kernel_source = engram_add_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = all_crs;
            writer.compile_time_args = {
                cb_part,
                cb_recv,
                cb_s,
                cb_scale,
                cb_out,
                cb_live_brisc,
                p.num_tile_rows,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                sem_partials,
                sem_scales,
                sem_one,
                p.stream_cb_slots == 2U ? 1U : 0U,
                p.dedicated_reducers ? 1U : 0U,
            };
            TensorAccessorArgs(*args.streams.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : fallback_buf)
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // TRISC: compute.
            constexpr float inv_w = 1.0f / static_cast<float>(detail::kEngramAddStreamWidth);
            const float inv_sqrt_w = 1.0f / std::sqrt(static_cast<float>(detail::kEngramAddStreamWidth));
            KernelDescriptor compute;
            compute.kernel_source = engram_add_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = all_crs;
            compute.compile_time_args = {
                cb_key,
                cb_streams,
                cb_val,
                cb_wk,
                cb_wq,
                cb_wc,
                cb_conv_w,
                cb_part,
                cb_recv,
                cb_s,
                cb_gate,
                cb_scale_n,
                cb_gated,
                cb_n,
                cb_c_init,
                cb_tap,
                cb_out,
                cb_live_scratch,
                p.num_tile_rows,
                attrs.zero_centred ? 1U : 0U,
                attrs.eps_bits,
                std::bit_cast<std::uint32_t>(inv_w),
                std::bit_cast<std::uint32_t>(inv_sqrt_w),
                has_live ? 1U : 0U,
                p.stream_cb_slots == 2U ? 1U : 0U,
                cb_streams_alt,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (const std::uint32_t cb :
                 {cb_key,
                  cb_streams,
                  cb_streams_alt,
                  cb_val,
                  cb_wk,
                  cb_wq,
                  cb_wc,
                  cb_conv_w,
                  cb_recv,
                  cb_gate,
                  cb_scale_n,
                  cb_gated,
                  cb_c_init,
                  cb_tap}) {
                cc.unpack_to_dest_mode[cb] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            // Precompute per-stream physical reducer and multicast box coords (NOC_1: max -> min).
            std::array<std::uint32_t, detail::kEngramAddStreams> reducer_xy{};
            std::array<std::uint32_t, detail::kEngramAddStreams> mcast_start_xy{};
            std::array<std::uint32_t, detail::kEngramAddStreams> mcast_end_xy{};
            for (std::uint32_t s = 0; s < detail::kEngramAddStreams; ++s) {
                reducer_xy[s] = pack_xy(dev->worker_core_from_logical_core(p.reducer_cores[s]));
                const CoreCoord phys_min = dev->worker_core_from_logical_core(p.stream_mcast_boxes[s].start_coord);
                const CoreCoord phys_max = dev->worker_core_from_logical_core(p.stream_mcast_boxes[s].end_coord);
                mcast_start_xy[s] = pack_xy(phys_max);
                mcast_end_xy[s] = pack_xy(phys_min);
            }

            const auto opt_buf = [](const std::optional<Tensor>& t) -> std::variant<std::uint32_t, Buffer*> {
                if (t.has_value()) {
                    return t->buffer();
                }
                return std::uint32_t{0};
            };

            for (std::uint32_t s = 0; s < detail::kEngramAddStreams; ++s) {
                for (std::uint32_t c = 0; c < detail::kEngramAddChunksPerStream; ++c) {
                    const CoreCoord core = p.worker_cores[s * detail::kEngramAddChunksPerStream + c];
                    reader.emplace_runtime_args(
                        core,
                        {args.key.buffer(),
                         args.streams.buffer(),
                         args.value.buffer(),
                         args.norm_key_w.buffer(),
                         args.norm_query_w.buffer(),
                         args.norm_conv_w.buffer(),
                         args.conv_w.buffer(),
                         args.history.buffer(),
                         args.tap0.buffer(),
                         args.tap1.buffer(),
                         args.tap2.buffer(),
                         args.hist0.buffer(),
                         args.hist1.buffer(),
                         args.hist2.buffer(),
                         args.write.buffer(),
                         opt_buf(args.live_rows_table),
                         s,
                         c,
                         0U});

                    writer.emplace_runtime_args(
                        core,
                        {args.streams.buffer(),
                         opt_buf(args.live_rows_table),
                         s,
                         c,
                         reducer_xy[s],
                         mcast_start_xy[s],
                         mcast_end_xy[s],
                         0U});

                    const std::uint32_t compute_role = (!p.dedicated_reducers && c == 0) ? 1U : 0U;
                    compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{compute_role});
                }
            }

            if (p.dedicated_reducers) {
                for (std::uint32_t s = 0; s < detail::kEngramAddStreams; ++s) {
                    const CoreCoord core = p.reducer_cores[s];
                    reader.emplace_runtime_args(
                        core,
                        {args.key.buffer(),
                         args.streams.buffer(),
                         args.value.buffer(),
                         args.norm_key_w.buffer(),
                         args.norm_query_w.buffer(),
                         args.norm_conv_w.buffer(),
                         args.conv_w.buffer(),
                         args.history.buffer(),
                         args.tap0.buffer(),
                         args.tap1.buffer(),
                         args.tap2.buffer(),
                         args.hist0.buffer(),
                         args.hist1.buffer(),
                         args.hist2.buffer(),
                         args.write.buffer(),
                         opt_buf(args.live_rows_table),
                         s,
                         0U,
                         1U});

                    writer.emplace_runtime_args(
                        core,
                        {args.streams.buffer(),
                         opt_buf(args.live_rows_table),
                         s,
                         0U,
                         reducer_xy[s],
                         mcast_start_xy[s],
                         mcast_end_xy[s],
                         1U});

                    compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{2U});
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
        if (args.key.device() == nullptr) {
            throw std::invalid_argument("engram_add: key must be on a device");
        }
        auto* dev = args.key.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);

        // key: [..., R, 8192] FLOAT32 TILE DRAM INTERLEAVED
        if (args.key.layout() != Layout::TILE) {
            throw std::invalid_argument("engram_add: key must have TILE layout");
        }
        if (args.key.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("engram_add: key dtype must be FLOAT32");
        }
        if (!is_dram_interleaved(args.key)) {
            throw std::invalid_argument("engram_add: key must be DRAM INTERLEAVED");
        }
        const auto& key_shape = args.key.logical_shape();
        validate_unit_batch_dims(key_shape, "key");
        const std::uint32_t R = key_shape[-2];
        if (R == 0 || (R % detail::kEngramAddTile) != 0 || key_shape[-1] != detail::kEngramAddTotalWidth) {
            throw std::invalid_argument("engram_add: key shape must be [..., R (multiple of 32), 8192]");
        }

        // value: [..., R, 2048] FLOAT32 TILE DRAM INTERLEAVED
        if (args.value.device() != dev) {
            throw std::invalid_argument("engram_add: value must be on the same device as key");
        }
        if (args.value.layout() != Layout::TILE) {
            throw std::invalid_argument("engram_add: value must have TILE layout");
        }
        if (args.value.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("engram_add: value dtype must be FLOAT32");
        }
        if (!is_dram_interleaved(args.value)) {
            throw std::invalid_argument("engram_add: value must be DRAM INTERLEAVED");
        }
        const auto& val_shape = args.value.logical_shape();
        validate_unit_batch_dims(val_shape, "value");
        if (val_shape[-2] != R || val_shape[-1] != detail::kEngramAddStreamWidth) {
            throw std::invalid_argument("engram_add: value shape must be [..., R, 2048]");
        }

        // streams: [..., R, 8192] FLOAT32 TILE DRAM INTERLEAVED
        if (args.streams.device() != dev) {
            throw std::invalid_argument("engram_add: streams must be on the same device as key");
        }
        if (args.streams.layout() != Layout::TILE) {
            throw std::invalid_argument("engram_add: streams must have TILE layout");
        }
        if (args.streams.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("engram_add: streams dtype must be FLOAT32");
        }
        if (!is_dram_interleaved(args.streams)) {
            throw std::invalid_argument("engram_add: streams must be DRAM INTERLEAVED");
        }
        const auto& str_shape = args.streams.logical_shape();
        validate_unit_batch_dims(str_shape, "streams");
        if (str_shape[-2] != R || str_shape[-1] != detail::kEngramAddTotalWidth) {
            throw std::invalid_argument("engram_add: streams shape must be [..., R, 8192]");
        }
        if (args.streams.buffer() == args.key.buffer() || args.streams.buffer() == args.value.buffer()) {
            throw std::invalid_argument("engram_add: streams must not alias key or value");
        }

        // norm_*_w
        validate_norm_weight(args.norm_key_w, dev, "norm_key_w");
        validate_norm_weight(args.norm_query_w, dev, "norm_query_w");
        validate_norm_weight(args.norm_conv_w, dev, "norm_conv_w");

        // conv_w: [..., 4, 8192] BF16 or FP32, TILE or ROW_MAJOR INTERLEAVED
        if (args.conv_w.device() != dev) {
            throw std::invalid_argument("engram_add: conv_w must be on the same device as key");
        }
        if (args.conv_w.layout() != Layout::TILE && args.conv_w.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("engram_add: conv_w must have TILE or ROW_MAJOR layout");
        }
        if (args.conv_w.dtype() != ttnn::DataType::BFLOAT16 && args.conv_w.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("engram_add: conv_w dtype must be BFLOAT16 or FLOAT32");
        }
        if (!is_interleaved(args.conv_w)) {
            throw std::invalid_argument("engram_add: conv_w must be DRAM or L1 INTERLEAVED");
        }
        const auto& cw_shape = args.conv_w.logical_shape();
        validate_unit_batch_dims(cw_shape, "conv_w");
        if (cw_shape[-2] != detail::kEngramAddTaps || cw_shape[-1] != detail::kEngramAddTotalWidth) {
            throw std::invalid_argument("engram_add: conv_w shape must be [..., 4, 8192]");
        }

        // history: [..., H_total, 8192] FLOAT32 ROW_MAJOR DRAM INTERLEAVED
        if (args.history.device() != dev) {
            throw std::invalid_argument("engram_add: history must be on the same device as key");
        }
        if (args.history.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("engram_add: history must have ROW_MAJOR layout");
        }
        if (args.history.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("engram_add: history dtype must be FLOAT32");
        }
        if (!is_dram_interleaved(args.history)) {
            throw std::invalid_argument("engram_add: history must be DRAM INTERLEAVED");
        }
        const auto& hist_shape = args.history.logical_shape();
        validate_unit_batch_dims(hist_shape, "history");
        const std::uint32_t H_total = hist_shape[-2];
        if (H_total < detail::kEngramAddMinHistorySlots || hist_shape[-1] != detail::kEngramAddTotalWidth) {
            throw std::invalid_argument("engram_add: history shape must be [..., H_total (>= 9), 8192]");
        }
        if (args.history.buffer() == args.streams.buffer() || args.history.buffer() == args.key.buffer() ||
            args.history.buffer() == args.value.buffer()) {
            throw std::invalid_argument("engram_add: history must not alias streams, key, or value");
        }

        // tables
        validate_u32_table(args.tap0, dev, R, "tables.tap[0]");
        validate_u32_table(args.tap1, dev, R, "tables.tap[1]");
        validate_u32_table(args.tap2, dev, R, "tables.tap[2]");
        validate_u32_table(args.hist0, dev, H_total, "tables.hist[0]");
        validate_u32_table(args.hist1, dev, H_total, "tables.hist[1]");
        validate_u32_table(args.hist2, dev, H_total, "tables.hist[2]");
        validate_u32_table(args.write, dev, R, "tables.write");

        if (args.live_rows_table.has_value()) {
            validate_u32_table(*args.live_rows_table, dev, 1U, "live_rows_table");
        }

        const EngramAddConfig cfg{
            .eps = std::bit_cast<float>(attrs.eps_bits),
            .zero_centred = attrs.zero_centred,
        };
        (void)detail::plan_engram_add(info, R, H_total, cfg);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.streams.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.streams;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.eps_bits,
            attrs.zero_centred,
            args.key.logical_shape()[-2],
            args.history.logical_shape()[-2],
            args.key.memory_config(),
            args.value.memory_config(),
            args.streams.memory_config(),
            args.norm_key_w.dtype(),
            args.norm_key_w.memory_config(),
            args.norm_query_w.dtype(),
            args.norm_query_w.memory_config(),
            args.norm_conv_w.dtype(),
            args.norm_conv_w.memory_config(),
            args.conv_w.dtype(),
            args.conv_w.layout(),
            args.conv_w.memory_config(),
            args.history.memory_config(),
            args.tap0.memory_config(),
            args.tap1.memory_config(),
            args.tap2.memory_config(),
            args.hist0.memory_config(),
            args.hist1.memory_config(),
            args.hist2.memory_config(),
            args.write.memory_config(),
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void engram_add(
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& streams,
    const ttnn::Tensor& norm_key_w,
    const ttnn::Tensor& norm_query_w,
    const ttnn::Tensor& norm_conv_w,
    const ttnn::Tensor& conv_w,
    const ttnn::Tensor& history,
    const EngramAddTables& tables,
    const EngramAddConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    EngramAddDeviceOperation::operation_attributes_t attrs{
        .eps_bits = std::bit_cast<std::uint32_t>(cfg.eps),
        .zero_centred = cfg.zero_centred,
    };
    EngramAddDeviceOperation::tensor_args_t args{
        .key = key,
        .value = value,
        .streams = streams,
        .norm_key_w = norm_key_w,
        .norm_query_w = norm_query_w,
        .norm_conv_w = norm_conv_w,
        .conv_w = conv_w,
        .history = history,
        .tap0 = tables.tap[0],
        .tap1 = tables.tap[1],
        .tap2 = tables.tap[2],
        .hist0 = tables.hist[0],
        .hist1 = tables.hist[1],
        .hist2 = tables.hist[2],
        .write = tables.write,
        .live_rows_table = std::move(live_rows_table),
    };
    ttnn::device_operation::launch<EngramAddDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
