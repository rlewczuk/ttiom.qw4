// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_topk.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>

#include "ops/qsa_topk/plan.hpp"
#include "ops/qsa_topk/qsa_topk_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

std::uint64_t device_l1_available(IDevice& dev) {
    return dev.allocator()->get_statistics(BufferType::L1).total_allocatable_size_bytes;
}

struct QsaTopkDeviceOperation {
    struct operation_attributes_t {
        QsaTopkOrder order = QsaTopkOrder::AscendingId;
        bool allow_all_visible_shortcut = true;
    };

    struct tensor_args_t {
        const Tensor& scores;
        const Tensor& windows;
        const Tensor& picks_out;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> stats_out;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static void append_tensor_accessor_args(
        const tensor_args_t& args, std::vector<std::uint32_t>* ct_args, std::vector<std::uint32_t>& rt_args) {
        Buffer* scores_buf = args.scores.buffer();
        Buffer* live_buf = args.live_rows_table.has_value() ? args.live_rows_table->buffer() : scores_buf;
        Buffer* stats_buf = args.stats_out.has_value() ? args.stats_out->buffer() : scores_buf;
        for (Buffer* buf : {scores_buf, args.windows.buffer(), args.picks_out.buffer(), live_buf, stats_buf}) {
            const TensorAccessorArgs ta(*buf, tensor_accessor::ArgConfig::RuntimePageSize);
            if (ct_args != nullptr) {
                ta.append_to(*ct_args, rt_args);
            } else {
                const auto crta = ta.get_common_runtime_args();
                rt_args.insert(rt_args.end(), crta.begin(), crta.end());
            }
        }
    }

    static std::vector<std::uint32_t> build_common_rt_args_prefix(
        const operation_attributes_t& attrs, const tensor_args_t& args) {
        Buffer* scores_buf = args.scores.buffer();
        Buffer* windows_buf = args.windows.buffer();
        Buffer* picks_buf = args.picks_out.buffer();
        const bool has_live = args.live_rows_table.has_value();
        const bool has_stats = args.stats_out.has_value();
        Buffer* live_buf = has_live ? args.live_rows_table->buffer() : nullptr;
        Buffer* stats_buf = has_stats ? args.stats_out->buffer() : nullptr;

        return {
            static_cast<std::uint32_t>(scores_buf->address()),
            static_cast<std::uint32_t>(windows_buf->address()),
            static_cast<std::uint32_t>(picks_buf->address()),
            has_live ? static_cast<std::uint32_t>(live_buf->address()) : 0U,
            has_stats ? static_cast<std::uint32_t>(stats_buf->address()) : 0U,
            static_cast<std::uint32_t>(args.scores.logical_shape()[3]),
            static_cast<std::uint32_t>(scores_buf->aligned_page_size()),
            static_cast<std::uint32_t>(windows_buf->aligned_page_size()),
            static_cast<std::uint32_t>(picks_buf->aligned_page_size()),
            has_live ? static_cast<std::uint32_t>(live_buf->aligned_page_size()) : 64U,
            has_stats ? static_cast<std::uint32_t>(stats_buf->aligned_page_size()) : 64U,
            attrs.allow_all_visible_shortcut ? 1U : 0U,
            has_live ? 1U : 0U,
            has_stats ? 1U : 0U,
        };
    }

    static std::vector<std::uint32_t> build_common_rt_args(
        const operation_attributes_t& attrs, const tensor_args_t& args) {
        std::vector<std::uint32_t> rt = build_common_rt_args_prefix(attrs, args);
        append_tensor_accessor_args(args, /*ct_args=*/nullptr, rt);
        return rt;
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.scores.device();
            const CoreCoord grid = dev->compute_with_storage_grid_size();
            const detail::QsaTopkPlan plan = detail::plan_qsa_topk(
                static_cast<std::uint32_t>(grid.x),
                static_cast<std::uint32_t>(grid.y),
                device_l1_available(*dev),
                args.scores.dtype(),
                attrs.order);

            const CoreRangeSet& worker_crs = plan.worker_grid;
            const detail::QsaTopkL1Layout& l1 = plan.l1;

            // Verify separable, monotonically ordered physical coordinates for NOC_0 rectangular multicast.
            std::vector<std::uint32_t> phys_x(plan.grid_w);
            std::vector<std::uint32_t> phys_y(plan.grid_h);
            for (std::uint32_t x = 0; x < plan.grid_w; ++x) {
                phys_x[x] = static_cast<std::uint32_t>(dev->worker_core_from_logical_core(CoreCoord{x, 0}).x);
                if (x > 0U && phys_x[x] <= phys_x[x - 1U]) {
                    throw std::runtime_error("qsa_topk: non-monotonic worker physical X coordinates");
                }
            }
            for (std::uint32_t y = 0; y < plan.grid_h; ++y) {
                phys_y[y] = static_cast<std::uint32_t>(dev->worker_core_from_logical_core(CoreCoord{0, y}).y);
                if (y > 0U && phys_y[y] <= phys_y[y - 1U]) {
                    throw std::runtime_error("qsa_topk: non-monotonic worker physical Y coordinates");
                }
            }
            for (std::uint32_t y = 0; y < plan.grid_h; ++y) {
                for (std::uint32_t x = 0; x < plan.grid_w; ++x) {
                    const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x, y});
                    if (p.x != phys_x[x] || p.y != phys_y[y]) {
                        throw std::runtime_error("qsa_topk: non-separable worker physical grid");
                    }
                }
            }

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            constexpr std::uint32_t sem_init = 0;
            constexpr std::uint32_t sem_row_gather = 1;
            constexpr std::uint32_t sem_col_gather = 2;
            constexpr std::uint32_t sem_bcast = 3;
            constexpr std::uint32_t sem_m2h = 4;
            constexpr std::uint32_t sem_h2m = 5;

            ProgramDescriptor desc;
            desc.cbs.push_back(CBDescriptor{
                .total_size = l1.cb_alloc_bytes,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = l1.cb_alloc_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            for (const std::uint32_t sid : {sem_init, sem_row_gather, sem_col_gather, sem_bcast, sem_m2h, sem_h2m}) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sid, .core_ranges = worker_crs, .initial_value = 0});
            }

            // Master kernel on RISCV_0 / NOC_0 (zero per-core runtime args).
            KernelDescriptor master;
            master.kernel_source = qsa_topk_kernels::radix_topk_master;
            master.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            master.core_ranges = worker_crs;
            master.compile_time_args = {
                cb_scratch,
                plan.is_fp32 ? 1U : 0U,
                static_cast<std::uint32_t>(plan.order),
                plan.grid_w,
                plan.grid_h,
                sem_init,
                sem_row_gather,
                sem_col_gather,
                sem_bcast,
                sem_m2h,
                sem_h2m,
                l1.scores_off,
                l1.active_off,
                l1.hist_row_off,
                l1.hist_col_off,
                l1.nc_hist_off,
                l1.counts_all_off,
                l1.bcast_off,
                l1.out_ids_off,
                l1.split_hist_off,
                l1.meta_off,
                l1.win_stage_off,
                l1.sync_off,
                l1.my_hist_off,
            };
            std::vector<std::uint32_t> rt = build_common_rt_args_prefix(attrs, args);
            append_tensor_accessor_args(args, &master.compile_time_args, rt);
            master.compile_time_args.insert(master.compile_time_args.end(), phys_x.begin(), phys_x.end());
            master.compile_time_args.insert(master.compile_time_args.end(), phys_y.begin(), phys_y.end());

            master.common_runtime_args.assign(rt.begin(), rt.end());
            master.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};

            // Helper kernel on RISCV_1 / NOC_1 (zero runtime args).
            KernelDescriptor helper;
            helper.kernel_source = qsa_topk_kernels::radix_topk_helper;
            helper.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            helper.core_ranges = worker_crs;
            helper.compile_time_args = {
                cb_scratch,
                plan.is_fp32 ? 1U : 0U,
                static_cast<std::uint32_t>(plan.order),
                sem_m2h,
                sem_h2m,
                l1.scores_off,
                l1.active_off,
                l1.hist_row_off,
                l1.nc_hist_off,
                l1.out_ids_off,
                l1.sync_off,
            };
            helper.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};

            desc.kernels = {std::move(master), std::move(helper)};
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t&,
            const std::optional<ttnn::MeshCoordinate>&) {
            const std::vector<std::uint32_t> rt = build_common_rt_args(attrs, args);
            auto& dst = GetCommonRuntimeArgs(program, /*kernel_id=*/0);
            for (std::size_t i = 0; i < rt.size(); ++i) {
                dst[i] = rt[i];
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_args(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (attrs.order != QsaTopkOrder::AscendingId && attrs.order != QsaTopkOrder::DescendingScore &&
            attrs.order != QsaTopkOrder::FusedBf16) {
            throw std::invalid_argument("qsa_topk: invalid QsaTopkOrder");
        }

        auto* dev = args.scores.device();
        if (dev == nullptr) {
            throw std::invalid_argument("qsa_topk: scores must be on a device");
        }
        if (args.windows.device() == nullptr || args.windows.device() != dev) {
            throw std::invalid_argument("qsa_topk: windows must be on the same device as scores");
        }
        if (args.picks_out.device() == nullptr || args.picks_out.device() != dev) {
            throw std::invalid_argument("qsa_topk: picks_out must be on the same device as scores");
        }

        // Layout checks.
        if (args.scores.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("qsa_topk: scores must have ROW_MAJOR layout");
        }
        if (args.windows.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("qsa_topk: windows must have ROW_MAJOR layout");
        }
        if (args.picks_out.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("qsa_topk: picks_out must have ROW_MAJOR layout");
        }

        // Dtype checks.
        if (args.scores.dtype() != DataType::BFLOAT16 && args.scores.dtype() != DataType::FLOAT32) {
            throw std::invalid_argument("qsa_topk: scores must be BFLOAT16 or FLOAT32");
        }
        if (args.windows.dtype() != DataType::UINT32) {
            throw std::invalid_argument("qsa_topk: windows must be UINT32");
        }
        if (args.picks_out.dtype() != DataType::UINT32) {
            throw std::invalid_argument("qsa_topk: picks_out must be UINT32");
        }

        // Memory config checks (DRAM interleaved).
        if (!is_dram_interleaved(args.scores)) {
            throw std::invalid_argument("qsa_topk: scores must be DRAM INTERLEAVED");
        }
        if (!is_dram_interleaved(args.windows)) {
            throw std::invalid_argument("qsa_topk: windows must be DRAM INTERLEAVED");
        }
        if (!is_dram_interleaved(args.picks_out)) {
            throw std::invalid_argument("qsa_topk: picks_out must be DRAM INTERLEAVED");
        }

        // Shape checks.
        const auto& ss = args.scores.logical_shape();
        if (ss.rank() != 4 || ss[0] != 1U || ss[1] != 1U || ss[2] != detail::kQsaTopkRows || ss[3] == 0U) {
            throw std::invalid_argument("qsa_topk: scores shape must be [1, 1, 32, T] with T >= 1");
        }
        const auto& ws = args.windows.logical_shape();
        if (ws.rank() != 2 || ws[0] != detail::kQsaTopkRows || ws[1] != 2U) {
            throw std::invalid_argument("qsa_topk: windows shape must be [32, 2]");
        }
        const auto& ps = args.picks_out.logical_shape();
        if (ps.rank() != 4 || ps[0] != 1U || ps[1] != 1U || ps[2] != detail::kQsaTopkRows ||
            ps[3] != detail::kQsaTopkK) {
            throw std::invalid_argument("qsa_topk: picks_out shape must be [1, 1, 32, 512]");
        }

        // Aliasing checks.
        if (args.picks_out.buffer() == args.scores.buffer()) {
            throw std::invalid_argument("qsa_topk: picks_out must not alias scores");
        }
        if (args.picks_out.buffer() == args.windows.buffer()) {
            throw std::invalid_argument("qsa_topk: picks_out must not alias windows");
        }

        // Optional live_rows_table validation.
        if (args.live_rows_table.has_value()) {
            const Tensor& lt = *args.live_rows_table;
            if (lt.device() == nullptr || lt.device() != dev) {
                throw std::invalid_argument("qsa_topk: live_rows_table must be on the same device as scores");
            }
            if (lt.layout() != Layout::ROW_MAJOR) {
                throw std::invalid_argument("qsa_topk: live_rows_table must have ROW_MAJOR layout");
            }
            if (lt.dtype() != DataType::UINT32) {
                throw std::invalid_argument("qsa_topk: live_rows_table must be UINT32");
            }
            if (!is_dram_interleaved(lt)) {
                throw std::invalid_argument("qsa_topk: live_rows_table must be DRAM INTERLEAVED");
            }
            const auto& ls = lt.logical_shape();
            if (ls.rank() != 1 || ls[0] != 1U) {
                throw std::invalid_argument("qsa_topk: live_rows_table shape must be [1]");
            }
            if (lt.buffer() == args.picks_out.buffer()) {
                throw std::invalid_argument("qsa_topk: picks_out must not alias live_rows_table");
            }
        }

        // Optional stats_out validation.
        if (args.stats_out.has_value()) {
            const Tensor& st = *args.stats_out;
            if (st.device() == nullptr || st.device() != dev) {
                throw std::invalid_argument("qsa_topk: stats_out must be on the same device as scores");
            }
            if (st.layout() != Layout::ROW_MAJOR) {
                throw std::invalid_argument("qsa_topk: stats_out must have ROW_MAJOR layout");
            }
            if (st.dtype() != DataType::UINT32) {
                throw std::invalid_argument("qsa_topk: stats_out must be UINT32");
            }
            if (!is_dram_interleaved(st)) {
                throw std::invalid_argument("qsa_topk: stats_out must be DRAM INTERLEAVED");
            }
            const auto& sts = st.logical_shape();
            if (sts.rank() != 1 || sts[0] != 2U) {
                throw std::invalid_argument("qsa_topk: stats_out shape must be [2]");
            }
            if (st.buffer() == args.scores.buffer() || st.buffer() == args.windows.buffer() ||
                st.buffer() == args.picks_out.buffer() ||
                (args.live_rows_table.has_value() && st.buffer() == args.live_rows_table->buffer())) {
                throw std::invalid_argument("qsa_topk: stats_out must not alias other tensors");
            }
        }

        const CoreCoord grid = dev->compute_with_storage_grid_size();
        (void)detail::plan_qsa_topk(
            static_cast<std::uint32_t>(grid.x),
            static_cast<std::uint32_t>(grid.y),
            device_l1_available(*dev),
            args.scores.dtype(),
            attrs.order);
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
        const CoreCoord grid = args.scores.device()->compute_with_storage_grid_size();
        return ttsl::hash::hash_objects_with_default_seed(args.scores.dtype(), attrs.order, grid.x, grid.y);
    }
};

}  // namespace

void qsa_topk(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& windows,
    const ttnn::Tensor& picks_out,
    const QsaTopkConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> stats_out) {
    QsaTopkDeviceOperation::operation_attributes_t attrs{
        .order = cfg.order,
        .allow_all_visible_shortcut = cfg.allow_all_visible_shortcut,
    };
    QsaTopkDeviceOperation::tensor_args_t args{
        .scores = scores,
        .windows = windows,
        .picks_out = picks_out,
        .live_rows_table = std::move(live_rows_table),
        .stats_out = std::move(stats_out),
    };
    QsaTopkDeviceOperation::validate_args(attrs, args);
    ttnn::device_operation::launch<QsaTopkDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
