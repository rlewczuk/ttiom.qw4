// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/gdn_step/gdn_step_kernel_sources.hpp"
#include "ops/gdn_step/partition.hpp"
#include "ops/mxfp4_matmul/partition.hpp"
#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kTile = 4096;  // an fp32 tile

// Core i of the program: logical (i / grid.y, i % grid.y).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

// CB indices and pages (fp32 tiles unless raw); the counts are the largest any table needs (S = 1: 4 V tiles a row,
// 16 state tiles a unit). Inputs are double-buffered: cb_s0 holds two units' state, cb_wqk two key heads' weights.
enum Cb : std::uint32_t {
    cb_tqk = 0,
    cb_tv,
    cb_wqk,
    cb_wv,
    cb_s0,
    cb_ring,
    cb_qk,
    cb_vrep,
    cb_out = 16,
    cb_state_out,
    cb_units_c,
    cb_units_w,
    cb_scratch,
    cb_wscratch,
    cb_qk_tx,
    cb_qk_rx,
    cb_zw,
    cb_o_head,
    cb_o_in,
    cb_part_tx,
};
struct CbPages {
    Cb cb;
    std::uint32_t pages;
};
constexpr CbPages kTileCbs[] = {
    {cb_tqk, 4},
    {cb_tv, 2},
    {cb_wqk, 4},
    {cb_wv, 2},
    {cb_s0, 32},
    {cb_ring, 16},
    {cb_qk, 2},
    {cb_vrep, 1},
    {cb_out, 2},
    {cb_state_out, 8},
};
constexpr std::uint32_t kComputeInputs = cb_vrep + 1;  // cb_tqk … cb_vrep: read by compute, unpacked to Dest fp32

// Byte offset of o_inbox inside cb_scratch (matches kernels/reader.cpp's off_o_inbox, verified via static_assert).
std::uint32_t scratch_o_inbox_off(std::uint32_t max_units, bool fold_gates) {
    constexpr std::uint32_t row = 384 * 4;
    const std::uint32_t gates = fold_gates ? 256U : 0U;
    // table (640), g/beta + 12 qkv tiles (14 * kTile), 4 conv_w rows, 35-row window, max_units * 3 history rows,
    // optional gates constants (256), norm_w (1024), z_tiles (8192).
    return 640 + (14 * kTile) + (4 * row) + (35 * row) + (max_units * 3 * row) + gates + 1024 + 8192;
}

// The reader's scratch (kernels/reader.cpp: table, g and β, 12 qkv tiles, 4 conv_w rows, a 35-row window of 384 fp32
// channels, then one 3-row history slot a unit), with 64 B for the alignment.
std::uint32_t scratch_bytes(std::uint32_t max_units, bool fold_gates = false, bool fold_norm = false) {
    if (fold_norm) {
        // o_inbox (32 * 4 * 128 = 16384 B) + part_inbox (2 * 512 = 1024 B) + 64 B alignment.
        return scratch_o_inbox_off(max_units, fold_gates) + 16384 + 1024 + 64;
    }
    constexpr std::uint32_t row = 384 * 4;
    const std::uint32_t gates = fold_gates ? 256U : 0U;
    return 640 + (14 * kTile) + (4 * row) + (35 * row) + (max_units * 3 * row) + gates + 64;
}
std::uint32_t units_bytes(std::uint32_t max_units) { return ((16 + (32 * max_units) + 63) / 64) * 64; }

// The writer's scratch: 4 × 64 B of bf16 rows (256 B), 4 KiB of q, k conv_w slices, a tile of zeros, 64 B alignment.
constexpr std::uint32_t kWscratchBytes = 256 + 4096 + 4096 + 64;

std::uint32_t l1_bytes(
    std::uint32_t max_units, bool fold_gates = false, bool dedup_qk = false, bool fold_norm = false) {
    std::uint32_t tiles = 0;
    for (const CbPages& c : kTileCbs) {
        tiles += c.pages;
    }
    if (dedup_qk) {
        tiles += 6 + 2 + 8;  // cb_qk: 2 -> 8 tiles, cb_qk_tx: 2 tiles, cb_qk_rx: 8 tiles
    }
    if (fold_norm) {
        tiles += 2 + 4 + 2 + 2;  // cb_zw (2), cb_o_head (4), cb_o_in (2), cb_part_tx (2)
    }
    return (tiles * kTile) + scratch_bytes(max_units, fold_gates, fold_norm) + (2 * units_bytes(max_units)) +
           kWscratchBytes;
}

CoreCoord grid_of(const Tensor& t, std::uint32_t hv, std::uint32_t max_strips) {
    const CoreCoord full = t.device()->compute_with_storage_grid_size();
    const detail::GdnGrid g =
        detail::gdn_grid(static_cast<std::uint32_t>(full.x), static_cast<std::uint32_t>(full.y), hv, max_strips);
    return {g.x, g.y};
}

struct GdnStepDeviceOperation {
    struct operation_attributes_t {
        int key_heads = 1;
        bool fold_gates = false;
        bool fold_norm = false;
        detail::GdnNormLayout norm_layout = detail::GdnNormLayout::Default;
        std::uint32_t norm_eps_bits = 0;
    };
    struct tensor_args_t {
        const Tensor& qkv;
        const Tensor& g;     // g (no-fold) or a (fold_gates)
        const Tensor& beta;  // beta (no-fold) or b (fold_gates)
        const Tensor& conv_w;
        const Tensor& parts;
        const Tensor& state;
        const Tensor& conv_state;
        std::optional<Tensor> out;      // preallocated, written in place
        std::optional<Tensor> neg_a;    // fold_gates
        std::optional<Tensor> dt_bias;  // fold_gates
        std::optional<Tensor> z;        // fold_norm
        std::optional<Tensor> norm_w;   // fold_norm
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.qkv.device();
            const auto hk = static_cast<std::uint32_t>(attrs.key_heads);
            const std::uint32_t hv = out.logical_shape()[3] / 128;
            const std::uint32_t channels = args.qkv.logical_shape()[3];
            const std::uint32_t max_strips =
                (attrs.fold_norm && attrs.norm_layout == detail::GdnNormLayout::Single)     ? 1U
                : (attrs.fold_norm && attrs.norm_layout == detail::GdnNormLayout::SplitCol) ? 2U
                                                                                            : 4U;
            const CoreCoord grid = grid_of(args.qkv, hv, max_strips);
            const std::uint32_t cores = static_cast<std::uint32_t>(grid.x * grid.y);
            const std::uint32_t max_units = detail::gdn_max_units(hv, cores, max_strips);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> coords;
            for (std::uint32_t i = 0; i < cores; ++i) {
                const CoreCoord v = dev->worker_core_from_logical_core(core_at(i, grid));
                coords.emplace_back(static_cast<std::uint32_t>(v.x), static_cast<std::uint32_t>(v.y));
            }
            const detail::Mxfp4Rect rect = detail::mxfp4_mcast_rect(coords, static_cast<std::uint32_t>(grid.y));
            const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));  // every core: one range, multicast

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t size, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = size,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            const bool dedup_qk = attrs.fold_gates || attrs.fold_norm;
            std::array<std::uint32_t, 4> noc_x_pack{}, noc_y_pack{};
            if (dedup_qk) {
                TT_FATAL(grid.x <= 16 && grid.y <= 16, "gdn_step: grid exceeds 16x16");
                for (std::uint32_t gx = 0; gx < grid.x; ++gx) {
                    const CoreCoord v = dev->worker_core_from_logical_core({gx, 0});
                    noc_x_pack[gx >> 2] |= static_cast<std::uint32_t>(v.x) << ((gx & 3) * 8);
                }
                for (std::uint32_t gy = 0; gy < grid.y; ++gy) {
                    const CoreCoord v = dev->worker_core_from_logical_core({0, gy});
                    noc_y_pack[gy >> 2] |= static_cast<std::uint32_t>(v.y) << ((gy & 3) * 8);
                }
            }
            for (const CbPages& c : kTileCbs) {
                const std::uint32_t pages = (dedup_qk && c.cb == cb_qk) ? 8U : c.pages;
                add_cb(c.cb, tt::DataFormat::Float32, pages * kTile, kTile);
            }
            if (dedup_qk) {
                add_cb(cb_qk_tx, tt::DataFormat::Float32, 2 * kTile, kTile);
                add_cb(cb_qk_rx, tt::DataFormat::Float32, 8 * kTile, kTile);
            }
            if (attrs.fold_norm) {
                add_cb(cb_zw, tt::DataFormat::Float32, 2 * kTile, kTile);
                add_cb(cb_o_head, tt::DataFormat::Float32, 4 * kTile, kTile);
                add_cb(cb_o_in, tt::DataFormat::Float32, 2 * kTile, kTile);
                add_cb(cb_part_tx, tt::DataFormat::Float32, 2 * kTile, kTile);
            }
            // Raw bytes, never touched by an unpacker or packer: the format only sizes the page.
            add_cb(cb_units_c, tt::DataFormat::UInt32, units_bytes(max_units), units_bytes(max_units));
            add_cb(cb_units_w, tt::DataFormat::UInt32, units_bytes(max_units), units_bytes(max_units));
            const std::uint32_t scratch_sz = scratch_bytes(max_units, attrs.fold_gates, attrs.fold_norm);
            add_cb(cb_scratch, tt::DataFormat::UInt32, scratch_sz, scratch_sz);
            add_cb(cb_wscratch, tt::DataFormat::UInt32, kWscratchBytes, kWscratchBytes);
            constexpr std::uint32_t sem_count = 0, sem_go = 1, sem_one = 2, sem_fed = 3, sem_qk_rx = 4, sem_o_rx = 5,
                                    sem_o_rx2 = 6;
            for (const std::uint32_t id : {sem_count, sem_go, sem_one, sem_fed}) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all, .initial_value = 0});
            }
            if (dedup_qk) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_qk_rx, .core_ranges = all, .initial_value = 0});
            }
            if (attrs.fold_norm) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_o_rx, .core_ranges = all, .initial_value = 0});
                desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_o_rx2, .core_ranges = all, .initial_value = 0});
            }

            const auto kernel = [&](const char* source) {
                KernelDescriptor k;
                k.kernel_source = source;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            const auto page = [](const Tensor& t) {
                return static_cast<std::uint32_t>(t.buffer()->aligned_page_size());
            };
            KernelDescriptor reader = kernel(gdn_step_kernels::reader);
            reader.compile_time_args = {
                hk,
                hv,
                channels,
                cores,
                max_units,
                args.qkv.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                args.conv_w.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                cb_tqk,
                cb_tv,
                cb_wqk,
                cb_wv,
                cb_s0,
                cb_units_c,
                cb_units_w,
                cb_scratch,
                sem_count,
                sem_go,
                sem_one,
                sem_fed,
                page(args.conv_w),
                page(args.parts),
                page(args.conv_state)};
            for (const Tensor* t :
                 {&args.qkv, &args.g, &args.beta, &args.conv_w, &args.parts, &args.state, &args.conv_state}) {
                TensorAccessorArgs(*t->buffer()).append_to(reader.compile_time_args);
            }
            if (attrs.fold_gates) {
                TensorAccessorArgs(*args.neg_a->buffer()).append_to(reader.compile_time_args);
                TensorAccessorArgs(*args.dt_bias->buffer()).append_to(reader.compile_time_args);
                reader.defines.emplace_back("FOLD_GATES", "1");
            }
            if (dedup_qk) {
                reader.compile_time_args.push_back(cb_qk_rx);
                reader.compile_time_args.push_back(sem_qk_rx);
                reader.defines.emplace_back("DEDUP_QK", "1");
            }
            if (attrs.fold_norm) {
                reader.compile_time_args.push_back(cb_zw);
                reader.compile_time_args.push_back(cb_o_in);
                reader.compile_time_args.push_back(sem_o_rx);
                reader.compile_time_args.push_back(sem_o_rx2);
                reader.compile_time_args.push_back(scratch_o_inbox_off(max_units, attrs.fold_gates));
                TensorAccessorArgs(*args.z->buffer()).append_to(reader.compile_time_args);
                TensorAccessorArgs(*args.norm_w->buffer()).append_to(reader.compile_time_args);
                reader.defines.emplace_back("FOLD_NORM", std::to_string(static_cast<std::uint32_t>(attrs.norm_layout)));
                reader.defines.emplace_back("MAX_STRIPS", std::to_string(max_strips));
            }
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer = kernel(gdn_step_kernels::writer);
            writer.compile_time_args = {
                hv,
                cores,
                out.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                cb_out,
                cb_state_out,
                cb_units_w,
                cb_wscratch,
                hk,
                args.conv_w.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                cb_wqk,
                page(args.conv_w),
                cb_s0,
                sem_fed};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.state.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.conv_w.buffer()).append_to(writer.compile_time_args);
            if (dedup_qk) {
                writer.compile_time_args.push_back(cb_qk_rx);
                writer.compile_time_args.push_back(cb_qk_tx);
                writer.compile_time_args.push_back(sem_qk_rx);
                writer.compile_time_args.push_back(static_cast<std::uint32_t>(grid.y));
                for (std::uint32_t w : noc_x_pack) {
                    writer.compile_time_args.push_back(w);
                }
                for (std::uint32_t w : noc_y_pack) {
                    writer.compile_time_args.push_back(w);
                }
                writer.defines.emplace_back("DEDUP_QK", "1");
            }
            if (attrs.fold_norm) {
                writer.compile_time_args.push_back(cb_scratch);
                writer.compile_time_args.push_back(cb_part_tx);
                writer.compile_time_args.push_back(sem_o_rx);
                writer.compile_time_args.push_back(sem_o_rx2);
                writer.compile_time_args.push_back(scratch_o_inbox_off(max_units, attrs.fold_gates));
                writer.defines.emplace_back("FOLD_NORM", std::to_string(static_cast<std::uint32_t>(attrs.norm_layout)));
            }
            writer.config = WriterConfigDescriptor{};

            KernelDescriptor compute = kernel(gdn_step_kernels::compute);
            compute.compile_time_args = {
                cb_tqk, cb_tv, cb_wqk, cb_wv, cb_s0, cb_ring, cb_qk, cb_vrep, cb_out, cb_state_out, cb_units_c};
            if (attrs.fold_gates) {
                compute.defines.emplace_back("FOLD_GATES", "1");
                compute.defines.emplace_back("INP_FLOAT32", "1");
            }
            if (dedup_qk) {
                compute.compile_time_args.push_back(cb_qk_tx);
                compute.compile_time_args.push_back(cb_qk_rx);
                compute.defines.emplace_back("DEDUP_QK", "1");
            }
            if (attrs.fold_norm) {
                compute.compile_time_args.push_back(cb_zw);
                compute.compile_time_args.push_back(cb_o_head);
                compute.compile_time_args.push_back(cb_o_in);
                compute.compile_time_args.push_back(cb_part_tx);
                compute.compile_time_args.push_back(attrs.norm_eps_bits);
                compute.defines.emplace_back(
                    "FOLD_NORM", std::to_string(static_cast<std::uint32_t>(attrs.norm_layout)));
            }
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (std::uint32_t c = 0; c < kComputeInputs; ++c) {
                cc.unpack_to_dest_mode[c] = UnpackToDestMode::UnpackToDestFp32;
            }
            if (dedup_qk) {
                cc.unpack_to_dest_mode[cb_qk_rx] = UnpackToDestMode::UnpackToDestFp32;
            }
            if (attrs.fold_norm) {
                cc.unpack_to_dest_mode[cb_zw] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_o_head] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_o_in] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            const CoreCoord sender = dev->worker_core_from_logical_core(core_at(0, grid));
            KernelDescriptor::RTArgList r_common;
            r_common.reserve(16);
            r_common.push_back(args.qkv.buffer());
            r_common.push_back(args.g.buffer());
            r_common.push_back(args.beta.buffer());
            r_common.push_back(args.conv_w.buffer());
            r_common.push_back(args.parts.buffer());
            r_common.push_back(args.conv_state.buffer());
            r_common.push_back(static_cast<std::uint32_t>(sender.x));
            r_common.push_back(static_cast<std::uint32_t>(sender.y));
            r_common.push_back(rect.x0);
            r_common.push_back(rect.y0);
            r_common.push_back(rect.x1);
            r_common.push_back(rect.y1);
            if (attrs.fold_gates) {
                r_common.push_back(args.neg_a->buffer());
                r_common.push_back(args.dt_bias->buffer());
            }
            if (attrs.fold_norm) {
                r_common.push_back(args.z->buffer());
                r_common.push_back(args.norm_w->buffer());
            }
            reader.emplace_common_runtime_args(r_common);
            writer.emplace_common_runtime_args({out.buffer(), args.state.buffer(), args.conv_w.buffer()});
            for (std::uint32_t i = 0; i < cores; ++i) {
                const CoreCoord c = core_at(i, grid);
                reader.emplace_runtime_args(c, {i});
                writer.emplace_runtime_args(c, {i});
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "gdn_step: the out tensor is missing");
        return *args.out;
    }

    // key_heads and the tensors' specs; never the table values or the buffer addresses.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (!attrs.fold_gates && !attrs.fold_norm) {
            return ttsl::hash::hash_objects_with_default_seed(
                attrs.key_heads,
                args.qkv.tensor_spec(),
                args.g.tensor_spec(),
                args.beta.tensor_spec(),
                args.conv_w.tensor_spec(),
                args.parts.tensor_spec(),
                args.state.tensor_spec(),
                args.conv_state.tensor_spec(),
                out_of(args).tensor_spec());
        }
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.key_heads,
            attrs.fold_gates,
            attrs.fold_norm,
            static_cast<std::uint32_t>(attrs.norm_layout),
            attrs.norm_eps_bits,
            args.qkv.tensor_spec(),
            args.g.tensor_spec(),
            args.beta.tensor_spec(),
            args.conv_w.tensor_spec(),
            args.parts.tensor_spec(),
            args.state.tensor_spec(),
            args.conv_state.tensor_spec(),
            out_of(args).tensor_spec(),
            attrs.fold_gates ? std::optional<TensorSpec>(args.neg_a->tensor_spec()) : std::nullopt,
            attrs.fold_gates ? std::optional<TensorSpec>(args.dt_bias->tensor_spec()) : std::nullopt,
            attrs.fold_norm ? std::optional<TensorSpec>(args.z->tensor_spec()) : std::nullopt,
            attrs.fold_norm ? std::optional<TensorSpec>(args.norm_w->tensor_spec()) : std::nullopt);
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // gdn_step() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("gdn_step: " + what);
    }
}

std::string shape_str(const ttnn::Shape& s) {
    std::string r = "[";
    for (std::int32_t i = 0; std::cmp_less(i, s.rank()); ++i) {
        r += (i != 0 ? ", " : "") + std::to_string(s[i]);
    }
    return r + "]";
}

std::string dtype_str(DataType d) {
    switch (d) {
        case DataType::BFLOAT16: return "BFLOAT16";
        case DataType::FLOAT32: return "FLOAT32";
        case DataType::UINT32: return "UINT32";
        default: return "another dtype";
    }
}

void validate_fold(
    const Tensor& qkv,
    const std::variant<GdnDecay, GdnGates>& gates,
    const Tensor& conv_w,
    const Tensor& parts,
    const Tensor& state,
    const Tensor& conv_state,
    const Tensor& out,
    int key_heads,
    const std::optional<GdnNorm>& norm,
    detail::GdnNormLayout layout) {
    const bool fold_gates = std::holds_alternative<GdnGates>(gates);
    const bool fold_norm = norm.has_value();
    struct Named {
        const char* name;
        const Tensor* t;
        std::vector<DataType> dtypes;
        Layout layout;
        int rank;
        bool dram_only;
        bool allow_l1_width_sharded;
    };
    std::vector<Named> tensors = {
        {"qkv", &qkv, {DataType::BFLOAT16, DataType::FLOAT32}, Layout::TILE, 4, false, false},
        {"conv_w", &conv_w, {DataType::BFLOAT16, DataType::FLOAT32}, Layout::ROW_MAJOR, 4, false, false},
        {"parts", &parts, {DataType::UINT32}, Layout::ROW_MAJOR, 4, false, false},
        {"state", &state, {DataType::FLOAT32}, Layout::TILE, 4, true, false},
        {"conv_state", &conv_state, {DataType::FLOAT32}, Layout::ROW_MAJOR, 4, true, false},
    };
    if (fold_gates) {
        const auto& gt = std::get<GdnGates>(gates);
        tensors.push_back({"a", &gt.a, {DataType::FLOAT32}, Layout::TILE, 4, false, false});
        tensors.push_back({"b", &gt.b, {DataType::FLOAT32}, Layout::TILE, 4, false, false});
        tensors.push_back({"neg_a", &gt.neg_a, {DataType::FLOAT32}, Layout::TILE, 4, false, false});
        tensors.push_back({"dt_bias", &gt.dt_bias, {DataType::FLOAT32}, Layout::TILE, 4, false, false});
    } else {
        const auto& d = std::get<GdnDecay>(gates);
        tensors.push_back({"g", &d.g, {DataType::FLOAT32}, Layout::TILE, 4, false, false});
        tensors.push_back({"beta", &d.beta, {DataType::FLOAT32}, Layout::TILE, 4, false, false});
    }
    if (fold_norm) {
        require(std::isfinite(norm->eps) && norm->eps >= 0.0f, "norm eps must be finite and >= 0");
        tensors.push_back({"z", &norm->z, {DataType::BFLOAT16}, Layout::TILE, 4, false, false});
        tensors.push_back({"norm weight", &norm->weight, {DataType::BFLOAT16}, Layout::TILE, 1, false, false});
        tensors.push_back({"out", &out, {DataType::BFLOAT16}, Layout::TILE, 4, false, true});
    } else {
        tensors.push_back({"out", &out, {DataType::BFLOAT16, DataType::FLOAT32}, Layout::TILE, 4, false, false});
    }
    for (const Named& n : tensors) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    for (const Named& n : tensors) {
        const std::string name = n.name;
        require(n.t->device() == qkv.device(), name + " is on another device");
        require(
            static_cast<int>(n.t->logical_shape().rank()) == n.rank,
            name + " " + shape_str(n.t->logical_shape()) + " is not of rank " + std::to_string(n.rank));
        bool dtype_ok = false;
        std::string allowed;
        for (const DataType d : n.dtypes) {
            dtype_ok = dtype_ok || n.t->dtype() == d;
            allowed += (allowed.empty() ? "" : " or ") + dtype_str(d);
        }
        require(dtype_ok, name + " is not " + allowed);
        require(
            n.t->layout() == n.layout,
            name + (n.layout == Layout::TILE ? " is not in TILE layout" : " is not in ROW_MAJOR layout"));
        const auto& mc = n.t->memory_config();
        if (n.allow_l1_width_sharded && mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
            require(mc.buffer_type() == BufferType::L1, name + " width-sharded must be in L1");
            require(mc.shard_spec().has_value(), name + " is missing shard_spec");
            const auto& ss = *mc.shard_spec();
            require(ss.shape[0] == 32 && ss.shape[1] >= 32 && ss.shape[1] % 32 == 0, name + " shard shape invalid");
            require(ss.orientation == ShardOrientation::ROW_MAJOR, name + " shard orientation is not ROW_MAJOR");
        } else {
            require(mc.memory_layout() == TensorMemoryLayout::INTERLEAVED, name + " is not interleaved");
            if (n.allow_l1_width_sharded) {
                require(mc.buffer_type() == BufferType::DRAM, name + " interleaved must be in DRAM");
            } else {
                require(
                    mc.buffer_type() == BufferType::DRAM || (!n.dram_only && mc.buffer_type() == BufferType::L1),
                    name + (n.dram_only ? " is not in DRAM" : " is not in DRAM or L1"));
            }
        }
    }
    for (const Named& n : tensors) {
        for (const Named& w : tensors) {
            const std::string a = n.name, b = w.name;
            if (&n != &w && (a == "out" || a == "state" || a == "conv_state")) {
                require(n.t->buffer() != w.t->buffer(), a + " and " + b + " are the same buffer");
            }
        }
    }
    const auto& os = out.logical_shape();
    require(key_heads >= 1, "key_heads " + std::to_string(key_heads) + " is not >= 1");
    require(
        os[0] == 1 && os[1] == 1 && os[2] == 32 && os[3] >= 128 && os[3] % 128 == 0,
        "out " + shape_str(os) + " is not [1, 1, 32, H_v · 128]");
    const std::uint32_t hv = os[3] / 128;
    const auto hk = static_cast<std::uint32_t>(key_heads);
    require(hv % hk == 0, "out's H_v " + std::to_string(hv) + " is not a multiple of key_heads " + std::to_string(hk));
    const std::uint32_t c = ((2 * hk) + hv) * 128;
    const auto check = [](const char* name, const Tensor& t, std::vector<std::uint32_t> want) {
        const auto& s = t.logical_shape();
        bool ok = true;
        std::string w = "[";
        for (std::size_t i = 0; i < want.size(); ++i) {
            ok = ok && s[static_cast<int>(i)] == want[i];
            w += (i != 0 ? ", " : "") + std::to_string(want[i]);
        }
        require(ok, std::string(name) + " " + shape_str(s) + " is not " + w + "]");
    };
    check("qkv", qkv, {1, 1, 32, c});
    if (fold_gates) {
        const auto& gt = std::get<GdnGates>(gates);
        check("a", gt.a, {1, 1, 32, hv});
        check("b", gt.b, {1, 1, 32, hv});
        check("neg_a", gt.neg_a, {1, 1, 1, hv});
        check("dt_bias", gt.dt_bias, {1, 1, 1, hv});
    } else {
        const auto& d = std::get<GdnDecay>(gates);
        check("g", d.g, {1, 1, 32, hv});
        check("beta", d.beta, {1, 1, 32, hv});
    }
    if (fold_norm) {
        check("z", norm->z, {1, 1, 32, hv * 128});
        check("norm weight", norm->weight, {128});
    }
    check("conv_w", conv_w, {1, 1, 4, c});
    check("parts", parts, {1, 1, 1, kGdnTableWords});
    const std::uint32_t sets = state.logical_shape()[0];
    require(sets >= 1, "state " + shape_str(state.logical_shape()) + " has no set");
    check("state", state, {sets, hv, 128, 128});
    check("conv_state", conv_state, {1, 1, 3 * sets, c});
    const std::uint32_t max_strips = (fold_norm && layout == detail::GdnNormLayout::Single)     ? 1U
                                     : (fold_norm && layout == detail::GdnNormLayout::SplitCol) ? 2U
                                                                                                : 4U;
    const std::uint64_t l1 =
        qkv.device()->l1_size_per_core() - qkv.device()->allocator()->get_base_allocator_addr(HalMemType::L1);
    const CoreCoord grid = grid_of(qkv, hv, max_strips);
    const std::uint32_t cores = static_cast<std::uint32_t>(grid.x * grid.y);
    const std::uint32_t need =
        l1_bytes(detail::gdn_max_units(hv, cores, max_strips), fold_gates, fold_gates || fold_norm, fold_norm);
    require(
        need <= l1,
        "H_v " + std::to_string(hv) + " needs " + std::to_string(need) + " B of L1 a core, over " + std::to_string(l1));
}

}  // namespace

void gdn_step(
    const Tensor& qkv,
    const Tensor& g,
    const Tensor& beta,
    const Tensor& conv_w,
    const Tensor& parts,
    const Tensor& state,
    const Tensor& conv_state,
    const Tensor& out,
    int key_heads) {
    validate_fold(
        qkv,
        GdnDecay{g, beta},
        conv_w,
        parts,
        state,
        conv_state,
        out,
        key_heads,
        std::nullopt,
        detail::GdnNormLayout::Default);
    ttnn::device_operation::launch<GdnStepDeviceOperation>(
        GdnStepDeviceOperation::operation_attributes_t{.key_heads = key_heads},
        GdnStepDeviceOperation::tensor_args_t{qkv, g, beta, conv_w, parts, state, conv_state, out});
}

void gdn_step(
    const Tensor& qkv,
    const std::variant<GdnDecay, GdnGates>& gates,
    const Tensor& conv_w,
    const Tensor& parts,
    const Tensor& state,
    const Tensor& conv_state,
    const Tensor& out,
    int key_heads,
    const std::optional<GdnNorm>& norm) {
    detail::gdn_step_with_layout(
        qkv, gates, conv_w, parts, state, conv_state, out, key_heads, norm, detail::GdnNormLayout::Default);
}

namespace detail {

void gdn_step_with_layout(
    const Tensor& qkv,
    const std::variant<GdnDecay, GdnGates>& gates,
    const Tensor& conv_w,
    const Tensor& parts,
    const Tensor& state,
    const Tensor& conv_state,
    const Tensor& out,
    int key_heads,
    const std::optional<GdnNorm>& norm,
    GdnNormLayout layout) {
    const bool fold_gates = std::holds_alternative<GdnGates>(gates);
    const bool fold_norm = norm.has_value();
    if (!fold_gates && !fold_norm) {
        const auto& d = std::get<GdnDecay>(gates);
        gdn_step(qkv, d.g, d.beta, conv_w, parts, state, conv_state, out, key_heads);
        return;
    }
    const GdnNormLayout resolved = (layout == GdnNormLayout::Default) ? GdnNormLayout::SplitCol : layout;
    validate_fold(qkv, gates, conv_w, parts, state, conv_state, out, key_heads, norm, resolved);
    const Tensor& g_or_a = fold_gates ? std::get<GdnGates>(gates).a : std::get<GdnDecay>(gates).g;
    const Tensor& b_or_b = fold_gates ? std::get<GdnGates>(gates).b : std::get<GdnDecay>(gates).beta;
    ttnn::device_operation::launch<GdnStepDeviceOperation>(
        GdnStepDeviceOperation::operation_attributes_t{
            .key_heads = key_heads,
            .fold_gates = fold_gates,
            .fold_norm = fold_norm,
            .norm_layout = resolved,
            .norm_eps_bits = fold_norm ? std::bit_cast<std::uint32_t>(norm->eps) : 0U},
        GdnStepDeviceOperation::tensor_args_t{
            qkv,
            g_or_a,
            b_or_b,
            conv_w,
            parts,
            state,
            conv_state,
            out,
            fold_gates ? std::optional<Tensor>(std::get<GdnGates>(gates).neg_a) : std::nullopt,
            fold_gates ? std::optional<Tensor>(std::get<GdnGates>(gates).dt_bias) : std::nullopt,
            fold_norm ? std::optional<Tensor>(norm->z) : std::nullopt,
            fold_norm ? std::optional<Tensor>(norm->weight) : std::nullopt});
}

}  // namespace detail

}  // namespace ttiom::ops
