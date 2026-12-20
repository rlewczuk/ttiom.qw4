// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/bfp4_expert_down.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/bfp4_expert_down/bfp4_expert_down_kernel_sources.hpp"
#include "ops/bfp4_expert_down/plan.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("bfp4_expert_down: " + what);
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
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
}

bool buffers_overlap(const Tensor& a, const Tensor& b) {
    const Buffer* ab = a.buffer();
    const Buffer* bb = b.buffer();
    if (ab == bb) {
        return true;
    }
    if (ab->buffer_type() != bb->buffer_type()) {
        return false;
    }
    const std::uint64_t a_lo = ab->address();
    const std::uint64_t a_hi = a_lo + ab->aligned_size_per_bank();
    const std::uint64_t b_lo = bb->address();
    const std::uint64_t b_hi = b_lo + bb->aligned_size_per_bank();
    return a_lo < b_hi && b_lo < a_hi;
}

struct OutLayoutInfo {
    bool is_l1_sharded = false;
    std::uint32_t shard_tiles = 0;
    std::vector<CoreCoord> shard_cores;
};

OutLayoutInfo inspect_out_layout(const Tensor& out, std::uint32_t nt) {
    OutLayoutInfo info;
    if (is_dram_interleaved(out)) {
        return info;
    }
    require(
        is_l1_width_sharded(out) && out.memory_config().shard_spec().has_value(),
        "out must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    const ShardSpec& spec = *out.memory_config().shard_spec();
    require(
        spec.shape[0] == detail::kBfp4ExpertDownTile && spec.shape[1] >= detail::kBfp4ExpertDownTile &&
            (spec.shape[1] % detail::kBfp4ExpertDownTile) == 0U,
        "out L1 shard shape must be {32, shard_tiles * 32}");
    const std::uint32_t shard_tiles = spec.shape[1] / detail::kBfp4ExpertDownTile;
    require((nt % shard_tiles) == 0U, "out L1 shard_tiles must divide N / 32");
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    require(cores.size() == (nt / shard_tiles), "out L1 shard core count must equal (N / 32) / shard_tiles");
    require(cores.size() <= 64U, "out L1 shard core count exceeds supported maximum (64)");
    info.is_l1_sharded = true;
    info.shard_tiles = shard_tiles;
    info.shard_cores = cores;
    return info;
}

bool physical_rect_is_monotonic(ttnn::MeshDevice& dev, std::uint32_t rect_w, std::uint32_t rect_h) {
    if (rect_w * rect_h <= 1U) {
        return false;
    }
    std::vector<std::uint32_t> xs(rect_w);
    std::vector<std::uint32_t> ys(rect_h);
    for (std::uint32_t x = 0; x < rect_w; ++x) {
        xs[x] = static_cast<std::uint32_t>(dev.worker_core_from_logical_core(CoreCoord{x, 0}).x);
        if (x > 0U && xs[x] <= xs[x - 1U]) {
            return false;
        }
    }
    for (std::uint32_t y = 0; y < rect_h; ++y) {
        ys[y] = static_cast<std::uint32_t>(dev.worker_core_from_logical_core(CoreCoord{0, y}).y);
        if (y > 0U && ys[y] <= ys[y - 1U]) {
            return false;
        }
    }
    for (std::uint32_t y = 0; y < rect_h; ++y) {
        for (std::uint32_t x = 0; x < rect_w; ++x) {
            const CoreCoord p = dev.worker_core_from_logical_core(CoreCoord{x, y});
            if (static_cast<std::uint32_t>(p.x) != xs[x] || static_cast<std::uint32_t>(p.y) != ys[y]) {
                return false;
            }
        }
    }
    return true;
}

struct Bfp4ExpertDownDeviceOperation {
    struct operation_attributes_t {
        MathFidelity fidelity = MathFidelity::LoFi;
        std::uint32_t m_live = 1U;
    };
    struct tensor_args_t {
        const Tensor& h;
        const Tensor& w_down;
        const Tensor& idx;
        std::optional<Tensor> out;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "bfp4_expert_down: out tensor is missing");
        return *args.out;
    }

    static void validate_args(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const Tensor& h = args.h;
        const Tensor& w = args.w_down;
        const Tensor& idx = args.idx;
        require(args.out.has_value(), "out is missing");
        const Tensor& out = *args.out;

        require(
            h.storage_type() == ttnn::StorageType::DEVICE && h.device() != nullptr && h.buffer() != nullptr,
            "h must be on a device");
        auto* dev = h.device();
        for (const auto& [name, t] : {std::pair{"w_down", &w}, {"idx", &idx}, {"out", &out}}) {
            require(
                t->storage_type() == ttnn::StorageType::DEVICE && t->device() != nullptr && t->buffer() != nullptr,
                std::string(name) + " must be on a device");
            require(t->device() == dev, std::string(name) + " must be on the same device as h");
        }

        require(h.dtype() == DataType::BFLOAT16 && h.layout() == Layout::TILE, "h must be BFLOAT16 TILE");
        require(is_dram_interleaved(h), "h must be DRAM INTERLEAVED");
        require(w.dtype() == DataType::UINT32 && w.layout() == Layout::ROW_MAJOR, "w_down must be UINT32 ROW_MAJOR");
        require(is_dram_interleaved(w), "w_down must be DRAM INTERLEAVED");
        require(idx.dtype() == DataType::UINT16 && idx.layout() == Layout::ROW_MAJOR, "idx must be UINT16 ROW_MAJOR");
        require(is_dram_interleaved(idx), "idx must be DRAM INTERLEAVED");
        require(out.dtype() == DataType::FLOAT32 && out.layout() == Layout::TILE, "out must be FLOAT32 TILE");

        const auto& hs = h.logical_shape();
        const auto& ws = w.logical_shape();
        const auto& is = idx.logical_shape();
        const auto& os = out.logical_shape();
        require(hs.rank() == 4, "h must have rank 4");
        require(ws.rank() == 4, "w_down must have rank 4");
        require(is.rank() == 4, "idx must have rank 4");
        require(os.rank() == 4, "out must have rank 4");
        require(h.padded_shape() == hs, "h padded_shape must match logical_shape");
        require(w.padded_shape() == ws, "w_down padded_shape must match logical_shape");
        require(idx.padded_shape() == is, "idx padded_shape must match logical_shape");
        require(out.padded_shape() == os, "out padded_shape must match logical_shape");

        const std::uint32_t g = hs[1];
        const std::uint32_t k = hs[3];
        const std::uint32_t n = os[3];
        require(hs[0] == 1U && hs[2] == detail::kBfp4ExpertDownTile, "h shape must be [1, G, 32, K]");
        require(is_supported_bfp4_expert_down_g(g), "h G must be one of {8, 16, 32, 64, 128}");
        require(
            k >= detail::kBfp4ExpertDownTile && (k % detail::kBfp4ExpertDownTile) == 0U, "h K must be multiple of 32");
        require(
            os[0] == 1U && os[1] == 1U && os[2] == detail::kBfp4ExpertDownTile && n >= detail::kBfp4ExpertDownTile &&
                (n % detail::kBfp4ExpertDownTile) == 0U,
            "out shape must be [1, 1, 32, N] with N positive multiple of 32");
        require(is[0] == 1U && is[1] == 1U && is[2] == 1U && is[3] == g, "idx shape must be [1, 1, 1, G] matching h");

        const std::uint32_t kt = k / detail::kBfp4ExpertDownTile;
        const std::uint32_t nt = n / detail::kBfp4ExpertDownTile;
        require(ws[0] == 1U && ws[1] >= 1U, "w_down must have shape [1, S, kt*nt, 144] with S >= 1");
        require(ws[3] == kBfp4ExpertDownPageWords, "w_down width must be 144 uint32 words (576 B)");
        require(std::uint64_t{ws[2]} == std::uint64_t{kt} * nt, "w_down page count P must equal (K/32)*(N/32)");

        const OutLayoutInfo out_info = inspect_out_layout(out, nt);

        require(!buffers_overlap(out, h), "out must not alias h");
        require(!buffers_overlap(out, w), "out must not alias w_down");
        require(!buffers_overlap(out, idx), "out must not alias idx");

        if (args.live_rows_table.has_value()) {
            const Tensor& lt = *args.live_rows_table;
            require(
                lt.storage_type() == ttnn::StorageType::DEVICE && lt.device() == dev && lt.buffer() != nullptr,
                "live_rows_table must be on the same device as h");
            require(lt.dtype() == DataType::UINT32, "live_rows_table must be UINT32");
            require(lt.layout() == Layout::ROW_MAJOR, "live_rows_table must have ROW_MAJOR layout");
            require(lt.logical_volume() == 1U, "live_rows_table must have volume 1");
            require(is_interleaved(lt), "live_rows_table must be DRAM or L1 INTERLEAVED");
            require(!buffers_overlap(out, lt), "out must not alias live_rows_table");
        }

        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
        const Bfp4ExpertDownConfig cfg{.fidelity = attrs.fidelity, .m_live = attrs.m_live};
        const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(g, k, n, dev_info, cfg, out_info.is_l1_sharded);
        const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(idx.buffer()->aligned_page_size());
        const auto cb_layout =
            detail::bfp4_expert_down_cb_layout(p.kb, p.g, idx_page_bytes, p.ring_w_slots, p.ring_h_slots);
        require(cb_layout.total() <= dev_info.l1_available_bytes, "circular buffers exceed available L1");
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.h.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const std::uint32_t g = args.h.logical_shape()[1];
            const std::uint32_t k = args.h.logical_shape()[3];
            const std::uint32_t n = out.logical_shape()[3];
            const std::uint32_t nt = n / detail::kBfp4ExpertDownTile;
            const OutLayoutInfo out_info = inspect_out_layout(out, nt);
            const Bfp4ExpertDownConfig cfg{.fidelity = attrs.fidelity, .m_live = attrs.m_live};
            const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(g, k, n, dev_info, cfg, out_info.is_l1_sharded);

            const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(args.idx.buffer()->aligned_page_size());
            const bool has_live_rows = args.live_rows_table.has_value();
            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            const auto cb =
                detail::bfp4_expert_down_cb_layout(p.kb, p.g, idx_page_bytes, p.ring_w_slots, p.ring_h_slots);
            const CoreRangeSet& worker_crs = p.worker_grid;

            constexpr std::uint32_t cb_w = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_h = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_idx_r = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_idx_w = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_meta = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

            constexpr std::uint32_t sem_ready = 0;
            constexpr std::uint32_t sem_valid = 1;
            constexpr std::uint32_t sem_one = 2;

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t total_size, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = total_size,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            add_cb(cb_w, tt::DataFormat::Bfp4_b, cb.w, kBfp4ExpertDownPageBytes);
            add_cb(cb_h, tt::DataFormat::Float16_b, cb.h, detail::kBfp4ExpertDownBf16TileBytes);
            add_cb(cb_idx_r, tt::DataFormat::UInt32, cb.idx_r, cb.idx_r);
            add_cb(cb_idx_w, tt::DataFormat::UInt32, cb.idx_w, cb.idx_w);
            add_cb(cb_meta, tt::DataFormat::UInt32, cb.meta, cb.meta);
            add_cb(cb_out, tt::DataFormat::Float32, cb.out, detail::kBfp4ExpertDownFp32TileBytes);

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ready, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_valid, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1});

            const bool use_mcast = physical_rect_is_monotonic(*dev, p.rect_w, p.rect_h);
            const CoreCoord phys_min = dev->worker_core_from_logical_core(CoreCoord{0, 0});
            const CoreCoord phys_max = dev->worker_core_from_logical_core(CoreCoord{p.rect_w - 1U, p.rect_h - 1U});

            Buffer* h_buf = args.h.buffer();
            Buffer* w_buf = args.w_down.buffer();
            Buffer* idx_buf = args.idx.buffer();
            Buffer* out_buf = out.buffer();
            Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : idx_buf;

            const std::uint32_t w_page_bytes = static_cast<std::uint32_t>(w_buf->aligned_page_size());
            const bool fast_dram_8b = (dev_info.banks == 8U) && (w_page_bytes == kBfp4ExpertDownPageBytes);
            // NCRISC (NOC_0): w_down reader.
            KernelDescriptor reader;
            reader.kernel_source = bfp4_expert_down_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_w,
                cb_idx_r,
                p.g,
                p.kt,
                p.nt,
                p.kb,
                p.nb,
                p.slot_pages,
                idx_page_bytes,
                p.rect_w,
                p.total_cores,
                fast_dram_8b ? 1U : 0U,
                w_page_bytes,
            };
            TensorAccessorArgs(*w_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(reader.compile_time_args);
            reader.emplace_common_runtime_args({w_buf, idx_buf});
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): h multicast + out writer.
            // Writer runs on NOC_1: multicast start is (max_x, max_y), end is (min_x, min_y).
            KernelDescriptor writer;
            writer.kernel_source = bfp4_expert_down_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_h,
                cb_out,
                cb_idx_w,
                cb_meta,
                p.g,
                p.kt,
                p.nt,
                p.kb,
                p.nb,
                idx_page_bytes,
                p.rect_w,
                p.total_cores,
                p.max_cols_per_core,
                p.m_live,
                has_live_rows ? 1U : 0U,
                live_page_bytes,
                use_mcast ? 1U : 0U,
                static_cast<std::uint32_t>(phys_min.x),
                static_cast<std::uint32_t>(phys_min.y),
                static_cast<std::uint32_t>(phys_max.x),
                static_cast<std::uint32_t>(phys_max.y),
                static_cast<std::uint32_t>(phys_min.x),
                static_cast<std::uint32_t>(phys_min.y),
                sem_ready,
                sem_valid,
                sem_one,
                out_info.is_l1_sharded ? 1U : 0U,
                out_info.is_l1_sharded ? out_info.shard_tiles : 1U,
                static_cast<std::uint32_t>(out_info.shard_cores.size()),
                p.ring_h_slots,
            };
            TensorAccessorArgs(*h_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(out_info.is_l1_sharded ? *h_buf : *out_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            for (const CoreCoord& c : out_info.shard_cores) {
                writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
            }
            writer.emplace_common_runtime_args({h_buf, idx_buf, out_buf, live_buf});
            writer.config = WriterConfigDescriptor{};

            // TRISC: compute (zero runtime args).
            KernelDescriptor compute;
            compute.kernel_source = bfp4_expert_down_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_w,
                cb_h,
                cb_out,
                cb_meta,
                p.kb,
                p.nb,
                p.rect_w,
                p.total_cores,
                p.nt,
                p.max_cols_per_core,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = attrs.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            compute.config = cc;

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const std::uint32_t w_page_bytes = args.w_down.buffer() != nullptr
                                               ? static_cast<std::uint32_t>(args.w_down.buffer()->aligned_page_size())
                                               : 0U;
        const std::uint32_t idx_page_bytes =
            args.idx.buffer() != nullptr ? static_cast<std::uint32_t>(args.idx.buffer()->aligned_page_size()) : 0U;
        const std::uint32_t live_page_bytes =
            (args.live_rows_table.has_value() && args.live_rows_table->buffer() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        const std::optional<TensorSpec> live_spec = args.live_rows_table.has_value()
                                                        ? std::optional<TensorSpec>(args.live_rows_table->tensor_spec())
                                                        : std::nullopt;
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.fidelity,
            attrs.m_live,
            args.h.tensor_spec(),
            args.w_down.tensor_spec(),
            args.idx.tensor_spec(),
            out_of(args).tensor_spec(),
            args.live_rows_table.has_value(),
            live_spec,
            w_page_bytes,
            idx_page_bytes,
            live_page_bytes);
    }
};

}  // namespace

void bfp4_expert_down(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    Bfp4ExpertDownDeviceOperation::operation_attributes_t attrs{
        .fidelity = cfg.fidelity,
        .m_live = cfg.m_live,
    };
    Bfp4ExpertDownDeviceOperation::tensor_args_t args{
        .h = h,
        .w_down = w_down,
        .idx = idx,
        .out = out,
        .live_rows_table = std::move(live_rows_table),
    };
    Bfp4ExpertDownDeviceOperation::validate_args(attrs, args);
    ttnn::device_operation::launch<Bfp4ExpertDownDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
