// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gdn_proj.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/gdn_proj/gdn_proj_kernel_sources.hpp"
#include "ops/gdn_proj/plan.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kCbIn0 = tt::CBIndex::c_0;
constexpr std::uint32_t kCbWBf16 = tt::CBIndex::c_1;
constexpr std::uint32_t kCbWBfp8 = tt::CBIndex::c_2;
constexpr std::uint32_t kCbWBfp4 = tt::CBIndex::c_3;
constexpr std::uint32_t kCbCtrlPart = tt::CBIndex::c_4;
constexpr std::uint32_t kCbOutBf16 = tt::CBIndex::c_16;
constexpr std::uint32_t kCbOutFp32 = tt::CBIndex::c_17;
constexpr std::uint32_t kSemIn0 = 0;

std::string block_err(std::size_t idx, const std::string& msg) {
    return "gdn_proj: block " + std::to_string(idx) + ": " + msg;
}

std::uint32_t weight_fmt_code(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Bf16: return 0U;
        case WeightFormat::Bfp8B: return 1U;
        case WeightFormat::Q8Code: return 3U;
        case WeightFormat::Bfp4B: return 2U;
    }
    throw std::invalid_argument("gdn_proj: unknown WeightFormat");
}

std::uint32_t weight_layout_code(detail::GdnProjWeightLayout layout) {
    switch (layout) {
        case detail::GdnProjWeightLayout::DsKMajor: return 0U;
        case detail::GdnProjWeightLayout::BankLocalNMajor: return 1U;
        case detail::GdnProjWeightLayout::Interleaved: return 2U;
    }
    throw std::invalid_argument("gdn_proj: unknown GdnProjWeightLayout");
}

std::uint32_t pack_xy(const CoreCoord& c) {
    return (static_cast<std::uint32_t>(c.x) << 16U) | (static_cast<std::uint32_t>(c.y) & 0xFFFFU);
}

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

// 2-level fanout tree over [0, n_cores): returns dst core indices for each cid.
std::vector<std::vector<std::uint32_t>> build_fanout_tree(std::uint32_t n_cores) {
    std::vector<std::vector<std::uint32_t>> dsts(n_cores);
    if (n_cores <= 1) {
        return dsts;
    }
    const std::uint32_t stride =
        std::max<std::uint32_t>(2U, static_cast<std::uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_cores)))));
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        dsts[0].push_back(r);
    }
    for (std::uint32_t l = 1; l < std::min(stride, n_cores); ++l) {
        dsts[0].push_back(l);
    }
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        for (std::uint32_t l = r + 1; l < std::min(r + stride, n_cores); ++l) {
            dsts[r].push_back(l);
        }
    }
    return dsts;
}

void add_cb(
    ProgramDescriptor& desc,
    std::uint32_t cb_idx,
    std::uint32_t total_size,
    const CoreRangeSet& crs,
    tt::DataFormat fmt,
    std::uint32_t page_size) {
    desc.cbs.push_back(CBDescriptor{
        .total_size = total_size,
        .core_ranges = crs,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<std::uint8_t>(cb_idx),
            .data_format = fmt,
            .page_size = page_size,
            .tile = std::nullopt,
            .face_geometry = std::nullopt}}},
        .remote_format_descriptors = {},
    });
}

detail::InterleavedBufferSpan buffer_span(const Tensor& t) {
    const auto* buf = t.buffer();
    auto* dev = t.device();
    const std::uint32_t banks = dev->allocator()->get_num_banks(buf->buffer_type());
    return detail::InterleavedBufferSpan{
        .buffer_type = buf->buffer_type(),
        .address = buf->address(),
        .pages = buf->num_pages(),
        .aligned_page_size = buf->aligned_page_size(),
        .num_banks = banks,
    };
}

void validate_unit_batch_dims(const ttnn::Shape& s, std::size_t block_idx, const char* what) {
    if (s.rank() < 2) {
        throw std::invalid_argument(block_err(block_idx, std::string(what) + " must have rank >= 2"));
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(block_err(block_idx, std::string(what) + " leading batch dims must be 1"));
        }
    }
}

struct BlockAttr {
    std::uint32_t w_k_tiles = 0;
    std::uint32_t w_n_tiles = 0;
    std::uint32_t shard_n_tiles = 0;
    std::uint32_t first_col = 0;
    std::uint32_t cols = 0;
    std::uint32_t in0_block_w = 0;
    detail::GdnProjWeightLayout w_layout = detail::GdnProjWeightLayout::DsKMajor;
    WeightFormat weight_format = WeightFormat::Bf16;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    BufferType out_buffer_type = BufferType::DRAM;
    std::optional<MathFidelity> fidelity = std::nullopt;
};

struct GdnProjDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t k = 0;
        std::uint32_t num_blocks = 0;
        std::uint32_t m_live = 32;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::array<BlockAttr, kMaxGdnProjBlocks> block_attrs{};
    };
    struct tensor_args_t {
        const Tensor& x;
        std::vector<Tensor> weights;
        std::vector<Tensor> outs;
        std::vector<std::optional<Tensor>> scales;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);

            std::vector<detail::GdnProjBlockSpec> specs;
            specs.reserve(attrs.num_blocks);
            for (std::uint32_t bi = 0; bi < attrs.num_blocks; ++bi) {
                const auto& ba = attrs.block_attrs[bi];
                specs.push_back(detail::GdnProjBlockSpec{
                    .w_k_tiles = ba.w_k_tiles,
                    .w_n_tiles = ba.w_n_tiles,
                    .shard_n_tiles = ba.shard_n_tiles,
                    .first_col = ba.first_col,
                    .cols = ba.cols,
                    .in0_block_w = ba.in0_block_w,
                    .w_layout = ba.w_layout,
                    .w_dtype = ba.w_dtype,
                    .out_dtype = ba.out_dtype,
                    .out_buffer_type = ba.out_buffer_type,
                    .weight_format = ba.weight_format,
                    .has_scales = args.scales[bi].has_value(),
                    .scale_bytes = args.scales[bi] ? args.scales[bi]->buffer()->size() : 0,
                    .fidelity = ba.fidelity});
            }

            const detail::GdnProjPlan plan = detail::plan_gdn_proj(attrs.k, specs, info, attrs.fidelity, attrs.m_live);
            const CoreRangeSet all_crs = detail::cores_to_range_set(plan.all_cores);
            const bool has_ctrl = !plan.ctrl_cores.empty();
            const bool has_stream = !plan.stream_cores.empty();
            const bool in0_l1_sharded = is_l1_width_sharded(args.x);
            const CoreRangeSet ctrl_crs = detail::cores_to_range_set(plan.ctrl_cores);
            const CoreRangeSet stream_crs = detail::cores_to_range_set(plan.stream_cores);

            ProgramDescriptor desc;

            // CB 0: activation x (bf16, kt tiles) on all cores.
            add_cb(desc, kCbIn0, plan.kt * 2048U, all_crs, tt::DataFormat::Float16_b, 2048U);

            // Stream core CBs.
            if (has_stream) {
                const std::uint32_t w_tiles = plan.stream_weight_tiles;
                if (plan.stream_has_bf16_w) {
                    add_cb(desc, kCbWBf16, w_tiles * 2048U, stream_crs, tt::DataFormat::Float16_b, 2048U);
                }
                if (plan.stream_has_bfp8_w) {
                    add_cb(desc, kCbWBfp8, w_tiles * 1088U, stream_crs, tt::DataFormat::Bfp8_b, 1088U);
                }
                if (plan.stream_has_q8) {
                    add_cb(desc, 5, w_tiles * 4096U, stream_crs, tt::DataFormat::Float32, 4096U);
                    add_cb(desc, 6, plan.nm_blk_k * 64U, stream_crs, tt::DataFormat::UInt16, 64U);
                }
                if (plan.stream_has_bfp4_w) {
                    add_cb(desc, kCbWBfp4, w_tiles * 576U, stream_crs, tt::DataFormat::Bfp4_b, 576U);
                }
                if (plan.stream_has_bf16_out) {
                    add_cb(
                        desc,
                        kCbOutBf16,
                        plan.stream_output_tiles * 2048U,
                        stream_crs,
                        tt::DataFormat::Float16_b,
                        2048U);
                }
                if (plan.stream_has_fp32_out) {
                    add_cb(
                        desc, kCbOutFp32, plan.stream_output_tiles * 4096U, stream_crs, tt::DataFormat::Float32, 4096U);
                }
            }

            // Control core CBs.
            if (has_ctrl) {
                const std::uint32_t w_tiles = plan.ctrl_weight_tiles;
                if (plan.ctrl_has_bf16_w) {
                    add_cb(desc, kCbWBf16, w_tiles * 2048U, ctrl_crs, tt::DataFormat::Float16_b, 2048U);
                }
                if (plan.ctrl_has_bfp8_w) {
                    add_cb(desc, kCbWBfp8, w_tiles * 1088U, ctrl_crs, tt::DataFormat::Bfp8_b, 1088U);
                }
                if (plan.ctrl_has_bfp4_w) {
                    add_cb(desc, kCbWBfp4, w_tiles * 576U, ctrl_crs, tt::DataFormat::Bfp4_b, 576U);
                }
                add_cb(desc, kCbCtrlPart, plan.ctrl_output_tiles * 4096U, ctrl_crs, tt::DataFormat::Float32, 4096U);
                if (plan.ctrl_has_bf16_out) {
                    add_cb(
                        desc, kCbOutBf16, plan.ctrl_output_tiles * 2048U, ctrl_crs, tt::DataFormat::Float16_b, 2048U);
                }
                if (plan.ctrl_has_fp32_out) {
                    add_cb(desc, kCbOutFp32, plan.ctrl_output_tiles * 4096U, ctrl_crs, tt::DataFormat::Float32, 4096U);
                }
            }

            if (!in0_l1_sharded) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = kSemIn0, .core_ranges = all_crs, .initial_value = 0});
            }

            // Unified BRISC writer (NOC_1) on all_cores: x gather/fanout + output writes.
            KernelDescriptor writer;
            writer.kernel_source = gdn_proj_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = all_crs;
            writer.compile_time_args = {plan.kt, plan.m_live, kSemIn0, in0_l1_sharded ? 1U : 0U};
            TensorAccessorArgs(in0_l1_sharded ? *args.outs[0].buffer() : *args.x.buffer())
                .append_to(writer.compile_time_args);
            for (std::uint32_t bi = 0; bi < kMaxGdnProjBlocks; ++bi) {
                const std::uint32_t idx = bi < attrs.num_blocks ? bi : 0U;
                TensorAccessorArgs(*args.outs[idx].buffer()).append_to(writer.compile_time_args);
            }
            if (in0_l1_sharded) {
                const auto& spec = *args.x.memory_config().shard_spec();
                const auto shard_cores =
                    corerange_to_cores(spec.grid, std::nullopt, spec.orientation == ShardOrientation::ROW_MAJOR);
                for (const CoreCoord& sc : shard_cores) {
                    writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(sc)));
                }
            }
            writer.config = WriterConfigDescriptor{};

            const std::uint32_t total_cores = static_cast<std::uint32_t>(plan.all_cores.size());
            std::vector<CoreCoord> phys(total_cores);
            for (std::uint32_t i = 0; i < total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(plan.all_cores[i]);
            }
            const auto tree =
                in0_l1_sharded ? std::vector<std::vector<std::uint32_t>>(total_cores) : build_fanout_tree(total_cores);

            for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
                const CoreCoord c = plan.all_cores[cid];
                const auto& strips = plan.core_strips[cid];
                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.reserve(4 + tree[cid].size() * 2 + strips.size() * 6);
                w_args.emplace_back(args.x.buffer());
                w_args.emplace_back(cid);
                w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
                for (const std::uint32_t dst_id : tree[cid]) {
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].x));
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].y));
                }
                w_args.emplace_back(static_cast<std::uint32_t>(strips.size()));
                for (const auto& s : strips) {
                    const auto& pb = plan.blocks[s.block_idx];
                    const std::uint32_t write_chunk =
                        (pb.group == detail::GdnProjGroup::Control)
                            ? s.col_count
                            : (pb.w_layout == detail::GdnProjWeightLayout::BankLocalNMajor ? 1U : plan.ds_pass_w);
                    w_args.emplace_back(args.outs[s.block_idx].buffer());
                    w_args.emplace_back(s.block_idx);
                    w_args.emplace_back(pb.out_dtype == ttnn::DataType::FLOAT32 ? 1U : 0U);
                    w_args.emplace_back(s.out_tile_base);
                    w_args.emplace_back(s.col_count);
                    w_args.emplace_back(write_chunk);
                }
                writer.emplace_runtime_args(c, w_args);
            }
            desc.kernels.push_back(std::move(writer));

            // Stream cores: NCRISC reader + TRISC compute.
            if (has_stream) {
                KernelDescriptor s_reader;
                s_reader.kernel_source = gdn_proj_kernels::stream_reader;
                if (plan.stream_has_q8) {
                    s_reader.kernel_source = std::string(q8_code_matmul_kernels::scale_read_helper) +
                                             "\n#define GDN_Q8 1\n" + gdn_proj_kernels::stream_reader;
                }
                s_reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                s_reader.core_ranges = stream_crs;
                s_reader.compile_time_args = {plan.kt, plan.ds_pass_w, plan.ds_blk_k, plan.nm_blk_k};
                for (std::uint32_t bi = 0; bi < kMaxGdnProjBlocks; ++bi) {
                    if (bi < attrs.num_blocks && plan.blocks[bi].w_layout == detail::GdnProjWeightLayout::Interleaved) {
                        TensorAccessorArgs(*args.weights[bi].buffer()).append_to(s_reader.compile_time_args);
                    } else {
                        TensorAccessorArgs(*args.outs[0].buffer()).append_to(s_reader.compile_time_args);
                    }
                }
                s_reader.config = ReaderConfigDescriptor{};

                const std::uint32_t init_cb_w =
                    plan.stream_has_bf16_w ? kCbWBf16 : (plan.stream_has_bfp8_w ? kCbWBfp8 : kCbWBfp4);
                const std::uint32_t init_cb_out = plan.stream_has_bf16_out ? kCbOutBf16 : kCbOutFp32;

                KernelDescriptor s_compute;
                s_compute.kernel_source = gdn_proj_kernels::stream_compute;
                if (plan.stream_has_q8) {
                    s_compute.kernel_source = std::string(q8_code_matmul_kernels::scale_apply_helper) +
                                              "\n#define GDN_Q8 1\n" + gdn_proj_kernels::stream_compute;
                }
                s_compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                s_compute.core_ranges = stream_crs;
                s_compute.compile_time_args = {
                    plan.kt, plan.ds_pass_w, plan.ds_blk_k, plan.nm_blk_k, init_cb_w, init_cb_out};
                ComputeConfigDescriptor cc{
                    .math_fidelity = plan.stream_fidelity,
                    .fp32_dest_acc_en = true,
                    .dst_full_sync_en = (plan.ds_pass_w > 4U),
                    .unpack_to_dest_mode = {},
                    .math_approx_mode = false};

                if (plan.stream_has_q8) {
                    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                    cc.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
                }
                s_compute.config = cc;
                const std::uint32_t stream_off = static_cast<std::uint32_t>(plan.ctrl_cores.size());
                for (std::uint32_t scid = 0; scid < plan.stream_cores.size(); ++scid) {
                    const CoreCoord c = plan.stream_cores[scid];
                    const auto& strips = plan.core_strips[stream_off + scid];

                    std::vector<std::variant<std::uint32_t, Buffer*>> r_args;
                    r_args.reserve(1 + strips.size() * 10);
                    r_args.emplace_back(static_cast<std::uint32_t>(strips.size()));

                    KernelDescriptor::CoreRuntimeArgs c_args;
                    c_args.reserve(1 + strips.size() * 5);
                    c_args.push_back(static_cast<std::uint32_t>(strips.size()));

                    for (const auto& s : strips) {
                        const auto& pb = plan.blocks[s.block_idx];
                        const std::uint32_t lcode = weight_layout_code(pb.w_layout);
                        const std::uint32_t fcode = weight_fmt_code(pb.weight_format);
                        const std::uint32_t shard_or_wn =
                            (pb.w_layout == detail::GdnProjWeightLayout::Interleaved) ? pb.w_n_tiles : pb.shard_n_tiles;
                        r_args.emplace_back(args.weights[s.block_idx].buffer());
                        r_args.emplace_back(s.block_idx);
                        r_args.emplace_back(lcode);
                        r_args.emplace_back(fcode);
                        r_args.emplace_back(s.bank_id);
                        r_args.emplace_back(shard_or_wn);
                        r_args.emplace_back(s.col_start);
                        r_args.emplace_back(s.col_count);
                        r_args.emplace_back(s.k_start);
                        if (args.scales[s.block_idx]) {
                            r_args.emplace_back(args.scales[s.block_idx]->buffer());
                        } else {
                            r_args.emplace_back(0U);
                        }

                        c_args.push_back(lcode);
                        c_args.push_back(fcode);
                        c_args.push_back(pb.out_dtype == ttnn::DataType::FLOAT32 ? 1U : 0U);
                        c_args.push_back(s.col_count);
                        c_args.push_back(s.k_start);
                    }
                    s_reader.emplace_runtime_args(c, r_args);
                    s_compute.runtime_args.emplace_back(c, std::move(c_args));
                }
                desc.kernels.push_back(std::move(s_reader));
                desc.kernels.push_back(std::move(s_compute));
            }

            // Control cores: NCRISC reader + TRISC compute.
            if (has_ctrl) {
                KernelDescriptor c_reader;
                c_reader.kernel_source = gdn_proj_kernels::ctrl_reader;
                c_reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                c_reader.core_ranges = ctrl_crs;
                c_reader.compile_time_args = {plan.kt, plan.ctrl_blk_k};
                for (std::uint32_t bi = 0; bi < kMaxGdnProjBlocks; ++bi) {
                    if (bi < attrs.num_blocks && plan.blocks[bi].w_layout == detail::GdnProjWeightLayout::Interleaved) {
                        TensorAccessorArgs(*args.weights[bi].buffer()).append_to(c_reader.compile_time_args);
                    } else {
                        TensorAccessorArgs(*args.outs[0].buffer()).append_to(c_reader.compile_time_args);
                    }
                }
                c_reader.config = ReaderConfigDescriptor{};

                const std::uint32_t init_cb_w =
                    plan.ctrl_has_bf16_w ? kCbWBf16 : (plan.ctrl_has_bfp8_w ? kCbWBfp8 : kCbWBfp4);
                const std::uint32_t init_cb_out = plan.ctrl_has_fp32_out ? kCbOutFp32 : kCbOutBf16;

                KernelDescriptor c_compute;
                c_compute.kernel_source = gdn_proj_kernels::ctrl_compute;
                c_compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                c_compute.core_ranges = ctrl_crs;
                c_compute.compile_time_args = {plan.kt, plan.ctrl_blk_k, init_cb_w, init_cb_out};
                ComputeConfigDescriptor ctrl_cc{
                    .math_fidelity = plan.ctrl_fidelity,
                    .fp32_dest_acc_en = true,
                    .dst_full_sync_en = false,
                    .unpack_to_dest_mode = {},
                    .math_approx_mode = false};
                ctrl_cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                ctrl_cc.unpack_to_dest_mode[kCbCtrlPart] = UnpackToDestMode::UnpackToDestFp32;
                c_compute.config = ctrl_cc;

                for (std::uint32_t ccid = 0; ccid < plan.ctrl_cores.size(); ++ccid) {
                    const CoreCoord c = plan.ctrl_cores[ccid];
                    const auto& s = plan.core_strips[ccid][0];
                    const auto& pb = plan.blocks[s.block_idx];
                    const std::uint32_t fcode = weight_fmt_code(pb.weight_format);

                    c_reader.emplace_runtime_args(
                        c,
                        {args.weights[s.block_idx].buffer(),
                         s.block_idx,
                         fcode,
                         pb.w_n_tiles,
                         s.col_start,
                         s.col_count,
                         pb.ctrl_chunk_tiles});
                    c_compute.runtime_args.emplace_back(
                        c,
                        KernelDescriptor::CoreRuntimeArgs{
                            fcode,
                            pb.out_dtype == ttnn::DataType::FLOAT32 ? 1U : 0U,
                            s.col_count,
                            pb.in0_block_w,
                            pb.ctrl_chunk_tiles});
                }
                desc.kernels.push_back(std::move(c_reader));
                desc.kernels.push_back(std::move(c_compute));
            }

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
        return args.outs[0].tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.outs[0];
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        std::size_t h = ttsl::hash::hash_objects_with_default_seed(
            attrs.k, attrs.num_blocks, attrs.m_live, attrs.fidelity, args.x.dtype(), args.x.memory_config());
        for (std::uint32_t bi = 0; bi < attrs.num_blocks; ++bi) {
            const auto& ba = attrs.block_attrs[bi];
            if (args.scales[bi]) {
                h = ttsl::hash::hash_objects(h, args.scales[bi]->tensor_spec(), args.weights[bi].tensor_spec());
            }
            h = ttsl::hash::hash_objects(
                h,
                ba.w_k_tiles,
                ba.w_n_tiles,
                ba.shard_n_tiles,
                ba.first_col,
                ba.cols,
                ba.in0_block_w,
                ba.w_layout,
                ba.weight_format,
                ba.w_dtype,
                ba.out_dtype,
                ba.out_buffer_type,
                ba.fidelity,
                args.weights[bi].memory_config(),
                args.outs[bi].memory_config());
        }
        return h;
    }
};

}  // namespace

void gdn_proj(
    const ttnn::Tensor& x,
    std::span<const GdnProjBlock> blocks,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t m_live) {
    gdn_proj(x, blocks, fidelity, m_live, {});
}

void gdn_proj(
    const ttnn::Tensor& x,
    std::span<const GdnProjBlock> blocks,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t m_live,
    std::span<const std::uint32_t> logical_tiles) {
    if (!logical_tiles.empty() && logical_tiles.size() != blocks.size()) {
        throw std::invalid_argument("gdn_proj: expected one logical width per block");
    }
    if (blocks.empty() || blocks.size() > kMaxGdnProjBlocks) {
        throw std::invalid_argument("gdn_proj: blocks count must be in [1, 8]");
    }
    if (m_live == 0 || m_live > 32) {
        throw std::invalid_argument("gdn_proj: m_live must be in [1, 32]");
    }
    if (x.device() == nullptr) {
        throw std::invalid_argument("gdn_proj: x must be on a device");
    }
    if (x.layout() != Layout::TILE) {
        throw std::invalid_argument("gdn_proj: x must have TILE layout");
    }
    if (x.dtype() != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument("gdn_proj: x must be bf16");
    }
    const auto& x_shape = x.logical_shape();
    if (x_shape.rank() != 4 || x_shape[0] != 1 || x_shape[1] != 1 || x_shape[2] != 32 || x_shape[3] == 0 ||
        x_shape[3] % 32 != 0) {
        throw std::invalid_argument("gdn_proj: x shape must be [1, 1, 32, K] with K a positive multiple of 32");
    }

    auto* dev = x.device();
    const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
    const std::uint32_t k = x_shape[3];
    const std::uint32_t kt = k / 32;

    const auto& x_mc = x.memory_config();
    const bool x_interleaved = x_mc.memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                               (x_mc.buffer_type() == BufferType::DRAM || x_mc.buffer_type() == BufferType::L1);
    const bool x_l1_sharded =
        !x_interleaved && k == 2048U && (x_mc == gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
    if (!x_interleaved && !x_l1_sharded) {
        throw std::invalid_argument(
            "gdn_proj: x must be DRAM/L1 interleaved or Direct16c WIDTH_SHARDED L1 "
            "(gr_up_mix_output_l1_memory_config, K == 2048)");
    }

    std::vector<detail::GdnProjBlockSpec> specs;
    specs.reserve(blocks.size());
    std::vector<detail::InterleavedBufferSpan> out_spans;
    out_spans.reserve(blocks.size());
    const std::optional<detail::InterleavedBufferSpan> x_span =
        x_l1_sharded ? std::nullopt : std::optional<detail::InterleavedBufferSpan>(buffer_span(x));

    GdnProjDeviceOperation::operation_attributes_t attrs;
    attrs.k = k;
    attrs.num_blocks = static_cast<std::uint32_t>(blocks.size());
    attrs.m_live = m_live;
    attrs.fidelity = fidelity;

    std::vector<Tensor> weights;
    std::vector<Tensor> outs;
    std::vector<std::optional<Tensor>> scales(blocks.size());
    weights.reserve(blocks.size());
    outs.reserve(blocks.size());

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];
        if (b.weight.device() != dev) {
            throw std::invalid_argument(block_err(i, "weight must be on the same device as x"));
        }
        if (b.out.device() != dev) {
            throw std::invalid_argument(block_err(i, "out must be on the same device as x"));
        }
        if (b.weight.layout() != Layout::TILE) {
            throw std::invalid_argument(block_err(i, "weight must have TILE layout"));
        }
        if (b.out.layout() != Layout::TILE) {
            throw std::invalid_argument(block_err(i, "out must have TILE layout"));
        }

        const auto& out_mc = b.out.memory_config();
        if (out_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            (out_mc.buffer_type() != BufferType::DRAM && out_mc.buffer_type() != BufferType::L1)) {
            throw std::invalid_argument(block_err(i, "out must be DRAM or L1 interleaved"));
        }
        const auto& out_shape = b.out.logical_shape();
        if (b.cols == 0 || out_shape.rank() != 4 || out_shape[0] != 1 || out_shape[1] != 1 || out_shape[2] != 32 ||
            out_shape[3] != b.cols * 32) {
            throw std::invalid_argument(block_err(i, "out shape must be [1, 1, 32, cols * 32] with cols > 0"));
        }

        const auto& w_shape = b.weight.logical_shape();
        validate_unit_batch_dims(w_shape, i, "weight");
        const auto& w_mc = b.weight.memory_config();

        detail::GdnProjWeightLayout w_layout = detail::GdnProjWeightLayout::Interleaved;
        std::uint32_t w_k_tiles = 0;
        std::uint32_t w_n_tiles = 0;
        std::uint32_t shard_n_tiles = 0;

        if (w_mc.buffer_type() == BufferType::DRAM && w_mc.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
            if (b.weight_layout.has_value() && *b.weight_layout != GdnProjWeightLayout::Interleaved) {
                throw std::invalid_argument(block_err(i, "weight_layout does not match DRAM INTERLEAVED weight"));
            }
            if (w_shape[-2] % 32 != 0 || w_shape[-1] == 0 || w_shape[-1] % 32 != 0) {
                throw std::invalid_argument(block_err(i, "interleaved weight shape must be whole tiles [K, N_w]"));
            }
            w_layout = GdnProjWeightLayout::Interleaved;
            w_k_tiles = w_shape[-2] / 32;
            w_n_tiles = w_shape[-1] / 32;
        } else if (
            w_mc.buffer_type() == BufferType::DRAM && w_mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
            if (!w_mc.shard_spec().has_value()) {
                throw std::invalid_argument(block_err(i, "WIDTH_SHARDED weight missing shard_spec"));
            }
            const auto& ss = *w_mc.shard_spec();
            if (ss.grid.num_cores() != info.banks || ss.orientation != ShardOrientation::ROW_MAJOR) {
                throw std::invalid_argument(
                    block_err(i, "WIDTH_SHARDED weight must be ROW_MAJOR sharded across all DRAM banks"));
            }
            const bool matches_ds = w_shape[-2] == k && ss.shape[0] == k && ss.shape[1] > 0 && ss.shape[1] % 32 == 0 &&
                                    w_shape[-1] == info.banks * ss.shape[1];
            const bool matches_nm = w_shape[-1] == info.banks * k && ss.shape[1] == k && ss.shape[0] > 0 &&
                                    ss.shape[0] % 32 == 0 && w_shape[-2] == ss.shape[0];
            if (b.weight_layout.has_value()) {
                if (*b.weight_layout == GdnProjWeightLayout::DsKMajor) {
                    if (!matches_ds) {
                        throw std::invalid_argument(
                            block_err(i, "WIDTH_SHARDED weight shard shape does not match DsKMajor layout"));
                    }
                    w_layout = GdnProjWeightLayout::DsKMajor;
                } else if (*b.weight_layout == GdnProjWeightLayout::BankLocalNMajor) {
                    if (!matches_nm) {
                        throw std::invalid_argument(
                            block_err(i, "WIDTH_SHARDED weight shard shape does not match BankLocalNMajor layout"));
                    }
                    w_layout = GdnProjWeightLayout::BankLocalNMajor;
                } else {
                    throw std::invalid_argument(
                        block_err(i, "weight_layout Interleaved does not match DRAM WIDTH_SHARDED weight"));
                }
            } else if (matches_ds && matches_nm) {
                throw std::invalid_argument(block_err(
                    i,
                    "WIDTH_SHARDED weight shape is ambiguous between DsKMajor and BankLocalNMajor "
                    "(nt_per_bank == kt); set weight_layout explicitly"));
            } else if (matches_ds) {
                w_layout = GdnProjWeightLayout::DsKMajor;
            } else if (matches_nm) {
                w_layout = GdnProjWeightLayout::BankLocalNMajor;
            } else {
                throw std::invalid_argument(
                    block_err(i, "WIDTH_SHARDED weight shard shape matches neither ds nor BankLocalNMajor layout"));
            }
            w_k_tiles = kt;
            shard_n_tiles = (w_layout == GdnProjWeightLayout::DsKMajor ? ss.shape[1] : ss.shape[0]) / 32;
            w_n_tiles = info.banks * shard_n_tiles;
        } else {
            throw std::invalid_argument(block_err(i, "weight must be DRAM WIDTH_SHARDED or DRAM INTERLEAVED"));
        }

        const std::uint32_t logical_width = logical_tiles.empty() ? 0U : logical_tiles[i];
        if (logical_width != 0) {
            if (w_layout != GdnProjWeightLayout::BankLocalNMajor) {
                throw std::invalid_argument(block_err(i, "logical_tiles override requires BankLocalNMajor weight"));
            }
            w_n_tiles = logical_width;
            if ((w_n_tiles - 1) / info.banks + 1 != shard_n_tiles) {
                throw std::invalid_argument(block_err(i, "invalid BankLocalNMajor logical width"));
            }
        }
        if (b.weight_format == WeightFormat::Q8Code) {
            if (b.weight_layout != GdnProjWeightLayout::BankLocalNMajor || !b.scales) {
                throw std::invalid_argument(block_err(i, "Q8Code requires explicit BankLocalNMajor and scales"));
            }
            if (!w_n_tiles || (w_n_tiles - 1) / info.banks + 1 != shard_n_tiles) {
                throw std::invalid_argument(block_err(i, "invalid Q8Code logical width"));
            }
            const auto qp = plan_q8_code_matmul(k, w_n_tiles * 32, info);
            const TensorSpec code_spec(
                w_shape,
                TensorLayout(
                    ttnn::DataType::BFLOAT8_B, PageConfig(Layout::TILE), q8_code_weight_memory_config(qp, *dev)));
            const TensorSpec scale_spec(
                ttnn::Shape({1, 1, shard_n_tiles, info.banks * k}),
                TensorLayout(
                    ttnn::DataType::UINT16, PageConfig(Layout::ROW_MAJOR), q8_code_scale_memory_config(qp, *dev)));
            if (b.weight.tensor_spec() != code_spec || b.weight.buffer()->size() != qp.geometry.padded_code_bytes) {
                throw std::invalid_argument(block_err(i, "invalid Q8Code weight"));
            }
            if (b.scales->device() != dev || b.scales->tensor_spec() != scale_spec ||
                b.scales->buffer()->size() != qp.geometry.padded_scale_bytes ||
                b.scales->buffer() == b.weight.buffer() || b.scales->buffer() == x.buffer()) {
                throw std::invalid_argument(block_err(i, "invalid Q8Code scale tensor"));
            }
            scales[i] = *b.scales;
        } else if (b.scales) {
            throw std::invalid_argument(block_err(i, "scales require explicit Q8Code"));
        }

        const detail::InterleavedBufferSpan ospan = buffer_span(b.out);
        if (x_l1_sharded) {
            if (b.out.buffer() == x.buffer()) {
                throw std::invalid_argument(block_err(i, "out aliases x"));
            }
        } else if (detail::interleaved_spans_overlap(ospan, *x_span)) {
            throw std::invalid_argument(block_err(i, "out aliases x"));
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (detail::interleaved_spans_overlap(ospan, out_spans[j])) {
                throw std::invalid_argument(block_err(i, "out aliases block " + std::to_string(j) + " out"));
            }
        }
        out_spans.push_back(ospan);

        specs.push_back(detail::GdnProjBlockSpec{
            .w_k_tiles = w_k_tiles,
            .w_n_tiles = w_n_tiles,
            .shard_n_tiles = shard_n_tiles,
            .first_col = b.first_col,
            .cols = b.cols,
            .in0_block_w = b.in0_block_w,
            .w_layout = w_layout,
            .w_dtype = b.weight.dtype(),
            .out_dtype = b.out.dtype(),
            .out_buffer_type = out_mc.buffer_type(),
            .weight_format = b.weight_format,
            .has_scales = (b.scales != nullptr),
            .scale_bytes = b.scales ? b.scales->buffer()->size() : 0,
            .fidelity = b.fidelity});

        weights.push_back(b.weight);
        outs.push_back(b.out);
    }

    // Check output vs weight aliasing across all blocks.
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            if (blocks[j].scales && blocks[i].out.buffer() == blocks[j].scales->buffer()) {
                throw std::invalid_argument(block_err(i, "out aliases scale"));
            }
            if (blocks[j].weight.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED) {
                if (detail::interleaved_spans_overlap(out_spans[i], buffer_span(blocks[j].weight))) {
                    throw std::invalid_argument(block_err(i, "out aliases block " + std::to_string(j) + " weight"));
                }
            } else if (blocks[i].out.buffer() == blocks[j].weight.buffer()) {
                throw std::invalid_argument(block_err(i, "out aliases block " + std::to_string(j) + " weight"));
            }
        }
    }

    // Validate full plan (throws std::invalid_argument naming offending block on any contract violation).
    const detail::GdnProjPlan plan = detail::plan_gdn_proj(k, specs, info, fidelity, m_live);

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        attrs.block_attrs[i] = BlockAttr{
            .w_k_tiles = specs[i].w_k_tiles,
            .w_n_tiles = specs[i].w_n_tiles,
            .shard_n_tiles = specs[i].shard_n_tiles,
            .first_col = specs[i].first_col,
            .cols = specs[i].cols,
            .in0_block_w = specs[i].in0_block_w,
            .w_layout = specs[i].w_layout,
            .weight_format = plan.blocks[i].weight_format,
            .w_dtype = specs[i].w_dtype,
            .out_dtype = specs[i].out_dtype,
            .out_buffer_type = specs[i].out_buffer_type,
            .fidelity = specs[i].fidelity};
    }

    GdnProjDeviceOperation::tensor_args_t args{
        .x = x, .weights = std::move(weights), .outs = std::move(outs), .scales = std::move(scales)};
    ttnn::device_operation::launch<GdnProjDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
