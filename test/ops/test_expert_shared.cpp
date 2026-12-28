// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "coded.hpp"
#include "dense/compute_config.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_down.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;
namespace ops = ttiom::ops;
namespace trace = ttnn::operations::trace;

constexpr std::uint32_t kR = 32U;
constexpr std::uint32_t kH = ops::kExpertSharedK;
constexpr std::uint32_t kI = ops::kExpertSharedInter;
const MemoryConfig kDram(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);

ops::DenseStreamDeviceInfo make_blackhole_p150a_info() {
    ops::DenseStreamDeviceInfo info;
    info.banks = 8U;
    info.grid_x = 11U;
    info.grid_y = 10U;
    info.l1_available_bytes = 1400ULL << 10;
    info.optimal_dram_workers = {{0U, 0U}, {0U, 1U}, {0U, 2U}, {0U, 3U}, {0U, 4U}, {0U, 5U}, {0U, 6U}, {0U, 7U}};
    return info;
}

void finish(ttnn::MeshDevice& dev) { tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0)); }

TensorSpec make_spec(
    DataType dt,
    std::initializer_list<std::uint32_t> dims,
    Layout layout = Layout::TILE,
    const MemoryConfig& mc = kDram) {
    return TensorSpec(ttnn::Shape(dims), TensorLayout(dt, tt::tt_metal::PageConfig(layout), mc));
}

Tensor make_empty_dev(
    ttnn::MeshDevice& dev,
    DataType dt,
    std::initializer_list<std::uint32_t> dims,
    Layout layout = Layout::TILE,
    const MemoryConfig& mc = kDram) {
    return ttnn::empty(ttnn::Shape(dims), dt, layout, &dev, mc);
}

Tensor make_tile_tensor(
    ttnn::MeshDevice& dev,
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = kDram) {
    Tensor t = Tensor::from_vector(vals, make_spec(DataType::FLOAT32, {1U, 1U, rows, cols}), &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (mc != kDram) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

std::vector<float> read_rm_fp32(const Tensor& t) {
    Tensor rm = ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR);
    return rm.to_vector<float>();
}

Tensor upload_live_rows(ttnn::MeshDevice& dev, std::uint32_t m_live) {
    return Tensor::from_vector(
        std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1U}, Layout::ROW_MAJOR), &dev);
}

void overwrite_live_rows(ttnn::MeshDevice& /*dev*/, Tensor& live_dev, std::uint32_t m_live) {
    ttnn::copy_to_device(
        Tensor::from_vector(std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1U}, Layout::ROW_MAJOR)),
        live_dev,
        ttnn::QueueId(0));
}

std::vector<std::byte> extract_raw_tile_bytes(const Tensor& t) {
    const Tensor cpu_t = t.cpu();
    if (t.dtype() == DataType::BFLOAT16) {
        const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t);
        const auto bytes = std::as_bytes(span);
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    const auto span = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu_t);
    const auto bytes = std::as_bytes(span);
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

Tensor upload_raw_tile_bytes(
    ttnn::MeshDevice& dev,
    std::vector<std::byte> raw_bytes,
    const ttnn::Shape& shape,
    DataType dt,
    const MemoryConfig& mc) {
    const TensorSpec spec(shape, TensorLayout(dt, tt::tt_metal::PageConfig(Layout::TILE), mc));
    if (dt == DataType::BFLOAT16) {
        std::vector<bfloat16> typed(raw_bytes.size() / sizeof(bfloat16));
        std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
        return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
    }
    std::vector<std::uint32_t> typed(raw_bytes.size() / sizeof(std::uint32_t));
    std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
    return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
}

Tensor pack_nmajor(ttnn::MeshDevice& dev, const Tensor& w_interleaved, std::uint32_t k, std::uint32_t n) {
    const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
    const ops::DenseStreamPlan plan =
        ops::plan_dense_stream(k, n, info, ops::DenseStreamConfig{}, DataType::BFLOAT16, w_interleaved.dtype());
    const std::size_t tile_bytes = ops::detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    raw.resize(std::size_t{plan.kt} * plan.banks * plan.nt_per_bank * tile_bytes, std::byte{0});
    ops::pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = ops::weight_memory_config(plan, dev);
    const ttnn::Shape packed_shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k});
    return upload_raw_tile_bytes(dev, std::move(raw), packed_shape, w_interleaved.dtype(), w_mc);
}

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

struct PackedQ8Matrix {
    Tensor code;
    Tensor scale;
    std::vector<float> dequant_kn;
};

// Packs deterministic Q8_0 blocks [N, K] into bank-local code + scale tensors and returns the exact FP32 dequant
// oracle via Q8CodeReader::dequantize(). Mixes normal scales, binary16 subnormals, and zero groups (or subnormals
// only when `subnormal_only` is true).
PackedQ8Matrix make_q8_matrix(
    ttnn::MeshDevice& dev, std::uint32_t k, std::uint32_t n, std::uint64_t seed, bool subnormal_only = false) {
    const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
    const ops::Q8CodeMatmulPlan plan = ops::plan_q8_code_matmul(k, n, info);
    const ops::Q8CodeGeometry& g = plan.geometry;
    const std::uint32_t kt = k / 32U;
    std::vector<std::byte> raw(std::size_t{n} * kt * ops::kQ8BlockBytes);
    for (std::uint32_t col = 0; col < n; ++col) {
        for (std::uint32_t ki = 0; ki < kt; ++ki) {
            std::byte* blk = raw.data() + ((std::size_t{col} * kt + ki) * ops::kQ8BlockBytes);
            const std::uint64_t h = mix64(
                seed ^ (std::uint64_t{col} * 0x9E3779B97F4A7C15ULL) ^ (std::uint64_t{ki} * 0xD1B54A32D192ED03ULL));
            std::uint16_t d_bits = 0U;
            if (subnormal_only) {
                const std::uint16_t mag = static_cast<std::uint16_t>(1U + ((h >> 16U) % 0x3FFU));
                const std::uint16_t sign = ((h >> 8U) & 1U) != 0U ? 0x8000U : 0U;
                d_bits = static_cast<std::uint16_t>(sign | mag);
            } else {
                const std::uint32_t mode = static_cast<std::uint32_t>(h % 1024U);
                if (mode != 0U) {
                    if (mode <= 16U) {
                        d_bits = static_cast<std::uint16_t>(1U + ((h >> 16U) % 0x3FFU));
                    } else {
                        const float d = 0.0005F + static_cast<float>((h >> 24U) % 1000U) * 0.00001F;
                        d_bits = ops::q8_narrow_binary16_rne(d);
                    }
                }
            }
            blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
            blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
            for (std::uint32_t i = 0; i < 32U; ++i) {
                int q = 0;
                if (d_bits != 0U) {
                    const std::uint64_t hq = mix64(h + (std::uint64_t{i} + 1U) * 0x9E3779B97F4A7C15ULL);
                    q = static_cast<int>(hq % 255U) - 127;
                }
                blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    std::vector<std::byte> code_bytes(g.padded_code_bytes);
    std::vector<std::byte> scale_bytes(g.padded_scale_bytes);
    REQUIRE(!ops::pack_q8_0_bank_local(raw, k, n, g.banks, code_bytes, scale_bytes).has_value());

    ops::Q8CodeReader reader(code_bytes, scale_bytes, g);
    std::vector<float> dequant = reader.dequantize();

    const MemoryConfig code_mc = ops::q8_code_weight_memory_config(plan, dev);
    const ttnn::Shape code_shape({1U, 1U, g.nt_per_bank * 32U, g.banks * k});
    Tensor code_t = upload_raw_tile_bytes(dev, std::move(code_bytes), code_shape, DataType::BFLOAT8_B, code_mc);

    const MemoryConfig scale_mc = ops::q8_code_scale_memory_config(plan, dev);
    const ttnn::Shape scale_shape({1U, 1U, g.nt_per_bank, g.banks * g.kt * 32U});
    std::vector<std::uint16_t> scale_words(scale_bytes.size() / sizeof(std::uint16_t));
    std::memcpy(scale_words.data(), scale_bytes.data(), scale_bytes.size());
    const TensorSpec scale_spec(
        scale_shape, TensorLayout(DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), scale_mc));
    Tensor scale_t = Tensor(HostBuffer(std::move(scale_words)), scale_spec).to_device(&dev, scale_mc);

    return PackedQ8Matrix{.code = std::move(code_t), .scale = std::move(scale_t), .dequant_kn = std::move(dequant)};
}

std::vector<float> make_random_floats(std::size_t n, std::uint64_t seed, float stddev) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

struct Metrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double pcc = 0.0;
    bool bitwise = true;
};

Metrics compare_rows(
    const std::vector<float>& a, const std::vector<float>& b, std::uint32_t m_live, std::uint32_t cols) {
    const std::size_t n = std::size_t{m_live} * cols;
    double max_abs = 0.0;
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double sum_a = 0.0;
    double sum_b = 0.0;
    bool bw = true;
    for (std::size_t i = 0; i < n; ++i) {
        const double va = a[i];
        const double vb = b[i];
        max_abs = std::max(max_abs, std::abs(va - vb));
        diff_sq += (va - vb) * (va - vb);
        ref_sq += vb * vb;
        sum_a += va;
        sum_b += vb;
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            bw = false;
        }
    }
    const double mean_a = sum_a / static_cast<double>(n);
    const double mean_b = sum_b / static_cast<double>(n);
    double cov = 0.0;
    double var_a = 0.0;
    double var_b = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double da = a[i] - mean_a;
        const double db = b[i] - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    const double pcc = (var_a > 0.0 && var_b > 0.0) ? (cov / std::sqrt(var_a * var_b)) : 1.0;
    const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return Metrics{.max_abs = max_abs, .rel_l2 = rel_l2, .pcc = pcc, .bitwise = bw};
}

// Independent FP64 reference matching SharedExpert: down(silu(gate(x)) * up(x)) * sigmoid(shared_gate).
std::vector<float> fp64_shared_ref(
    const std::vector<float>& x,
    const std::vector<float>& wg,
    const std::vector<float>& wu,
    const std::vector<float>& wd,
    const std::vector<float>& g_scalar,
    std::uint32_t m_live) {
    std::vector<float> out(std::size_t{m_live} * kH, 0.0f);
    std::vector<double> h(kI, 0.0);
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t j = 0; j < kI; ++j) {
            double ag = 0.0;
            double au = 0.0;
            for (std::uint32_t k = 0; k < kH; ++k) {
                const double xv = static_cast<double>(x[(std::size_t{r} * kH) + k]);
                ag += xv * static_cast<double>(wg[(std::size_t{k} * kI) + j]);
                au += xv * static_cast<double>(wu[(std::size_t{k} * kI) + j]);
            }
            const double silu = ag / (1.0 + std::exp(-ag));
            h[j] = silu * au;
        }
        const double g_val = static_cast<double>(g_scalar[r]);
        const double sig = 1.0 / (1.0 + std::exp(-g_val));
        for (std::uint32_t j = 0; j < kH; ++j) {
            double acc = 0.0;
            for (std::uint32_t k = 0; k < kI; ++k) {
                acc += h[k] * static_cast<double>(wd[(std::size_t{k} * kH) + j]);
            }
            out[(std::size_t{r} * kH) + j] = static_cast<float>(acc * sig);
        }
    }
    return out;
}

// TTNN SharedExpert baseline matching src/model/dense/shared_expert.cpp.
std::vector<float> run_baseline_shared_expert(
    ttnn::MeshDevice& dev,
    const Tensor& x_dram,
    const Tensor& w_gate_interleaved,
    const Tensor& w_up_interleaved,
    const Tensor& w_down_interleaved,
    const Tensor& shared_gate_1col) {
    const MathFidelity fid =
        w_gate_interleaved.dtype() == DataType::BFLOAT16 ? MathFidelity::HiFi4 : MathFidelity::HiFi2;
    const auto cfg = ttiom::dense::matmul_config(fid);
    Tensor gate_buf = make_empty_dev(dev, DataType::BFLOAT16, {1U, 1U, kR, kI});
    Tensor up_buf = make_empty_dev(dev, DataType::BFLOAT16, {1U, 1U, kR, kI});
    Tensor out_buf = make_empty_dev(dev, DataType::BFLOAT16, {1U, 1U, kR, kH});
    Tensor g_buf = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, 1U});
    Tensor shared_y = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});

    ttnn::matmul(
        x_dram,
        w_gate_interleaved,
        false,
        false,
        std::nullopt,
        DataType::BFLOAT16,
        std::nullopt,
        std::nullopt,
        cfg,
        std::nullopt,
        std::nullopt,
        gate_buf);
    ttnn::matmul(
        x_dram,
        w_up_interleaved,
        false,
        false,
        std::nullopt,
        DataType::BFLOAT16,
        std::nullopt,
        std::nullopt,
        cfg,
        std::nullopt,
        std::nullopt,
        up_buf);
    const ttnn::operations::unary::EltwiseUnaryWithParam silu[] = {{ttnn::operations::unary::UnaryOpType::SILU}};
    ttnn::multiply(gate_buf, up_buf, DataType::BFLOAT16, std::nullopt, gate_buf, {}, silu, {});
    ttnn::matmul(
        gate_buf,
        w_down_interleaved,
        false,
        false,
        std::nullopt,
        DataType::BFLOAT16,
        std::nullopt,
        std::nullopt,
        cfg,
        std::nullopt,
        std::nullopt,
        out_buf);
    ttnn::sigmoid(
        shared_gate_1col,
        static_cast<int>(ttnn::operations::unary::VecMode::RC),
        ttnn::operations::unary::SigmoidMode::ACCURATE,
        std::nullopt,
        g_buf);
    ttnn::multiply(out_buf, g_buf, DataType::FLOAT32, std::nullopt, shared_y);
    return read_rm_fp32(shared_y);
}

Tensor make_coded_routed_down(ttnn::MeshDevice& dev, std::uint32_t slots, std::uint64_t seed) {
    const std::uint32_t pages = (kH / 32U) * (kI / 64U);
    const std::size_t slot_words = std::size_t{pages} * ops::kExpertDownCodedPageWords;
    std::vector<std::uint32_t> words(std::size_t{slots} * slot_words);
    for (std::uint32_t s = 0; s < slots; ++s) {
        const std::vector<std::byte> packed =
            ttiom::test::devexp::make_coded_pages(static_cast<int>(kH), static_cast<int>(kI), seed + (s * 1009ULL));
        REQUIRE(packed.size() == slot_words * sizeof(std::uint32_t));
        std::memcpy(words.data() + (std::size_t{s} * slot_words), packed.data(), packed.size());
    }
    return Tensor(
               HostBuffer(std::move(words)),
               make_spec(DataType::UINT32, {1U, slots, pages, ops::kExpertDownCodedPageWords}, Layout::ROW_MAJOR))
        .to_device(&dev, kDram);
}

Tensor make_buffer_view(const Tensor& base, const TensorSpec& view_spec) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<tt::tt_metal::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = view_spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = view_spec.compute_page_size_bytes();
    auto part = tt::tt_metal::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address());
    return Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        tt::tt_metal::mesh_tensor_from_buffer_with_topology(std::move(*part), view_spec, base.tensor_topology())));
}

struct SharedFixture {
    std::vector<float> x_vals;
    std::vector<float> wg_vals;
    std::vector<float> wu_vals;
    std::vector<float> wd_vals;
    std::vector<float> g_vals;
    Tensor x_dram;
    Tensor x_l1;
    Tensor gate_1col;
    Tensor gate_32col;
    Tensor wg_bf16_interleaved, wu_bf16_interleaved, wd_bf16_interleaved;
    Tensor wg_bf16_packed, wu_bf16_packed, wd_bf16_packed;
    Tensor wg_bfp8_interleaved, wu_bfp8_interleaved, wd_bfp8_interleaved;
    Tensor wg_bfp8_packed, wu_bfp8_packed, wd_bfp8_packed;
    MemoryConfig l1_bf16_mc;
    MemoryConfig l1_fp32_mc;

    explicit SharedFixture(ttnn::MeshDevice& dev) :
        x_vals(make_random_floats(std::size_t{kR} * kH, 0x10101ULL, 0.5f)),
        wg_vals(make_random_floats(std::size_t{kH} * kI, 0x20202ULL, 0.04f)),
        wu_vals(make_random_floats(std::size_t{kH} * kI, 0x30303ULL, 0.04f)),
        wd_vals(make_random_floats(std::size_t{kI} * kH, 0x40404ULL, 0.04f)),
        g_vals(make_random_floats(kR, 0x50505ULL, 1.0f)),
        l1_bf16_mc(ops::gr_up_mix_output_l1_memory_config(ops::dense_stream_device_info(dev), DataType::BFLOAT16)),
        l1_fp32_mc(ops::gr_up_mix_output_l1_memory_config(ops::dense_stream_device_info(dev), DataType::FLOAT32)) {
        x_dram = make_tile_tensor(dev, x_vals, kR, kH, DataType::BFLOAT16);
        x_l1 = ttnn::to_memory_config(x_dram, l1_bf16_mc);
        gate_1col = Tensor::from_vector(g_vals, make_spec(DataType::FLOAT32, {1U, 1U, kR, 1U}), &dev);
        std::vector<float> g_32(std::size_t{kR} * 32U, 0.0f);
        for (std::uint32_t r = 0; r < kR; ++r) {
            g_32[std::size_t{r} * 32U] = g_vals[r];
        }
        gate_32col = Tensor::from_vector(g_32, make_spec(DataType::FLOAT32, {1U, 1U, kR, 32U}), &dev);

        wg_bf16_interleaved = make_tile_tensor(dev, wg_vals, kH, kI, DataType::BFLOAT16);
        wu_bf16_interleaved = make_tile_tensor(dev, wu_vals, kH, kI, DataType::BFLOAT16);
        wd_bf16_interleaved = make_tile_tensor(dev, wd_vals, kI, kH, DataType::BFLOAT16);
        wg_bf16_packed = pack_nmajor(dev, wg_bf16_interleaved, kH, kI);
        wu_bf16_packed = pack_nmajor(dev, wu_bf16_interleaved, kH, kI);
        wd_bf16_packed = pack_nmajor(dev, wd_bf16_interleaved, kI, kH);

        wg_bfp8_interleaved = make_tile_tensor(dev, wg_vals, kH, kI, DataType::BFLOAT8_B);
        wu_bfp8_interleaved = make_tile_tensor(dev, wu_vals, kH, kI, DataType::BFLOAT8_B);
        wd_bfp8_interleaved = make_tile_tensor(dev, wd_vals, kI, kH, DataType::BFLOAT8_B);
        wg_bfp8_packed = pack_nmajor(dev, wg_bfp8_interleaved, kH, kI);
        wu_bfp8_packed = pack_nmajor(dev, wu_bfp8_interleaved, kH, kI);
        wd_bfp8_packed = pack_nmajor(dev, wd_bfp8_interleaved, kI, kH);
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_expert_shared defaults and CB budget for bf16 and bfp8_b") {
        const auto dev = make_blackhole_p150a_info();

        const auto p_bf16 = ops::plan_expert_shared(dev, DataType::BFLOAT16);
        CHECK(p_bf16.k == 2048U);
        CHECK(p_bf16.inter == 512U);
        CHECK(p_bf16.kt == 64U);
        CHECK(p_bf16.nt_inter == 16U);
        CHECK(p_bf16.nt_out == 64U);
        CHECK(p_bf16.total_cores == 16U);
        CHECK(p_bf16.cores.size() == 16U);
        CHECK(p_bf16.weight_format == ops::WeightFormat::Bf16);
        CHECK(p_bf16.fidelity == MathFidelity::HiFi4);
        CHECK(p_bf16.m_live == 1U);
        // 64*2048 + 3*16*2048 + 2048 + 16*2048 + 4096 + 4096 + 4*4096 + 64 = 288,832 B
        CHECK(p_bf16.cb_bytes == 288832ULL);
        for (std::uint32_t cid = 0U; cid < 16U; ++cid) {
            CHECK(p_bf16.core_bank[cid] == cid / 2U);
            CHECK(p_bf16.core_sub[cid] == cid % 2U);
        }

        const auto p_bfp8 = ops::plan_expert_shared(dev, DataType::BFLOAT8_B, ops::ExpertSharedConfig{.m_live = 4U});
        CHECK(p_bfp8.weight_format == ops::WeightFormat::Bfp8B);
        CHECK(p_bfp8.fidelity == MathFidelity::HiFi2);
        CHECK(p_bfp8.m_live == 4U);
        // 64*2048 + 3*16*1088 + 2048 + 16*2048 + 4096 + 4096 + 4*4096 + 64 = 242,752 B
        CHECK(p_bfp8.cb_bytes == 242752ULL);

        const auto p_q8 = ops::plan_expert_shared(
            dev,
            DataType::BFLOAT8_B,
            ops::ExpertSharedConfig{.m_live = 2U, .weight_format = ops::WeightFormat::Q8Code});
        CHECK(p_q8.weight_format == ops::WeightFormat::Q8Code);
        CHECK(p_q8.fidelity == MathFidelity::HiFi4);
        CHECK(p_q8.m_live == 2U);
        // 242,752 B + CB_S (3*4096 = 12,288 B) + CB_SCR (2*16*64 = 2,048 B) = 257,088 B
        CHECK(p_q8.cb_bytes == 257088ULL);

        const auto p_q8_hifi4 = ops::plan_expert_shared(
            dev,
            DataType::BFLOAT8_B,
            ops::ExpertSharedConfig{.fidelity = MathFidelity::HiFi4, .weight_format = ops::WeightFormat::Q8Code});
        CHECK(p_q8_hifi4.weight_format == ops::WeightFormat::Q8Code);
        CHECK(p_q8_hifi4.fidelity == MathFidelity::HiFi4);
    }

    TEST_CASE("plan_expert_shared rejects unsupported formats, m_live, banks, L1, and override_cores") {
        const auto dev = make_blackhole_p150a_info();

        // Extension hook format Bfp4B is rejected cleanly.
        CHECK_THROWS_AS(
            ops::plan_expert_shared(
                dev, DataType::BFLOAT4_B, ops::ExpertSharedConfig{.weight_format = ops::WeightFormat::Bfp4B}),
            std::invalid_argument);
        CHECK_THROWS_AS(ops::plan_expert_shared(dev, DataType::BFLOAT4_B), std::invalid_argument);
        CHECK_THROWS_AS(ops::plan_expert_shared(dev, DataType::FLOAT32), std::invalid_argument);

        // Q8Code requires BFLOAT8_B storage and HiFi4 fidelity.
        CHECK_THROWS_AS(
            ops::plan_expert_shared(
                dev, DataType::BFLOAT16, ops::ExpertSharedConfig{.weight_format = ops::WeightFormat::Q8Code}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::plan_expert_shared(
                dev,
                DataType::BFLOAT8_B,
                ops::ExpertSharedConfig{.fidelity = MathFidelity::HiFi2, .weight_format = ops::WeightFormat::Q8Code}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::plan_expert_shared(
                dev,
                DataType::BFLOAT8_B,
                ops::ExpertSharedConfig{.fidelity = MathFidelity::LoFi, .weight_format = ops::WeightFormat::Q8Code}),
            std::invalid_argument);

        // Mismatched weight_format vs w_dtype.
        CHECK_THROWS_AS(
            ops::plan_expert_shared(
                dev, DataType::BFLOAT16, ops::ExpertSharedConfig{.weight_format = ops::WeightFormat::Bfp8B}),
            std::invalid_argument);

        // Out-of-range m_live.
        CHECK_THROWS_AS(
            ops::plan_expert_shared(dev, DataType::BFLOAT16, ops::ExpertSharedConfig{.m_live = 0U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::plan_expert_shared(dev, DataType::BFLOAT16, ops::ExpertSharedConfig{.m_live = 33U}),
            std::invalid_argument);

        // Wrong bank count or insufficient L1.
        auto dev_bad_banks = dev;
        dev_bad_banks.banks = 4U;
        CHECK_THROWS_AS(ops::plan_expert_shared(dev_bad_banks, DataType::BFLOAT16), std::invalid_argument);

        auto dev_small_l1 = dev;
        dev_small_l1.l1_available_bytes = 128ULL << 10;
        CHECK_THROWS_AS(ops::plan_expert_shared(dev_small_l1, DataType::BFLOAT16), std::invalid_argument);

        auto dev_mid_l1 = dev;
        dev_mid_l1.l1_available_bytes = 250000ULL;  // fits Bfp8B (242,752 B), not Q8Code (257,088 B)
        CHECK_NOTHROW(ops::plan_expert_shared(dev_mid_l1, DataType::BFLOAT8_B));
        CHECK_THROWS_AS(
            ops::plan_expert_shared(
                dev_mid_l1, DataType::BFLOAT8_B, ops::ExpertSharedConfig{.weight_format = ops::WeightFormat::Q8Code}),
            std::invalid_argument);

        // Bad override_cores: wrong count, out-of-bounds, duplicate.
        CHECK_THROWS_AS(
            ops::plan_expert_shared(dev, DataType::BFLOAT16, {}, std::vector<CoreCoord>{{0U, 0U}}),
            std::invalid_argument);
        std::vector<CoreCoord> dup_cores(16U, CoreCoord{0U, 0U});
        CHECK_THROWS_AS(ops::plan_expert_shared(dev, DataType::BFLOAT16, {}, dup_cores), std::invalid_argument);
        std::vector<CoreCoord> oob_cores;
        for (std::uint32_t i = 0U; i < 16U; ++i) {
            oob_cores.emplace_back(i, 0U);  // x >= 11 is out of bounds
        }
        CHECK_THROWS_AS(ops::plan_expert_shared(dev, DataType::BFLOAT16, {}, oob_cores), std::invalid_argument);
    }

    TEST_CASE("select_disjoint_expert_shared_cores yields 16 cores disjoint from 64 Spread10 expert_down cores") {
        const auto dev = make_blackhole_p150a_info();
        const auto dn_plan = ops::plan_expert_down(8U, 512U, 2048U, dev, {}, true);
        REQUIRE(dn_plan.total_cores == 64U);

        const std::vector<CoreCoord> sh_cores = ops::select_disjoint_expert_shared_cores(dev, dn_plan.worker_grid);
        REQUIRE(sh_cores.size() == 16U);

        std::set<std::pair<std::size_t, std::size_t>> occupied;
        for (const CoreCoord& c : dn_plan.cores) {
            occupied.emplace(c.x, c.y);
        }
        std::set<std::pair<std::size_t, std::size_t>> picked;
        for (const CoreCoord& c : sh_cores) {
            CHECK(c.x < dev.grid_x);
            CHECK(c.y < dev.grid_y);
            CHECK(occupied.count({c.x, c.y}) == 0U);
            CHECK(picked.emplace(c.x, c.y).second);
        }

        // Valid when passed as override_cores to plan_expert_shared.
        const auto sh_plan = ops::plan_expert_shared(dev, DataType::BFLOAT8_B, {}, sh_cores);
        CHECK(sh_plan.cores == sh_cores);

        // Throws when fewer than 16 cores are free.
        ops::DenseStreamDeviceInfo tiny = dev;
        tiny.grid_x = 4U;
        tiny.grid_y = 4U;
        const CoreRangeSet one_occupied(tt::tt_metal::CoreRange({0U, 0U}, {0U, 0U}));
        CHECK_THROWS_AS(ops::select_disjoint_expert_shared_cores(tiny, one_occupied), std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("expert_shared: bf16 and bfp8_b accuracy vs FP64 and SharedExpert baseline across M_live {1, 2, 4}") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);

        const std::vector<float> x_bf16 = read_rm_fp32(fx.x_dram);
        const std::vector<float> ref16_bf16 = fp64_shared_ref(
            x_bf16,
            read_rm_fp32(fx.wg_bf16_interleaved),
            read_rm_fp32(fx.wu_bf16_interleaved),
            read_rm_fp32(fx.wd_bf16_interleaved),
            fx.g_vals,
            16U);
        const std::vector<float> ref16_bfp8 = fp64_shared_ref(
            x_bf16,
            read_rm_fp32(fx.wg_bfp8_interleaved),
            read_rm_fp32(fx.wu_bfp8_interleaved),
            read_rm_fp32(fx.wd_bfp8_interleaved),
            fx.g_vals,
            16U);
        const std::vector<float> base_bfp8 = run_baseline_shared_expert(
            dev, fx.x_dram, fx.wg_bfp8_interleaved, fx.wu_bfp8_interleaved, fx.wd_bfp8_interleaved, fx.gate_1col);

        Tensor out_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});

        for (const std::uint32_t m_live : {1U, 2U, 4U, 6U, 8U, 16U}) {
            CAPTURE(m_live);
            const Tensor live_dev = upload_live_rows(dev, m_live);

            // bf16 via live_rows_table (gate_1col) and static cfg.m_live (gate_32col).
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bf16_packed,
                fx.wu_bf16_packed,
                fx.wd_bf16_packed,
                fx.gate_1col,
                out_dram,
                {},
                live_dev);
            const std::vector<float> got_bf16_dyn = read_rm_fp32(out_dram);
            const Metrics m_bf16 = compare_rows(got_bf16_dyn, ref16_bf16, m_live, kH);
            INFO("bf16 m_live=" << m_live << " pcc=" << m_bf16.pcc << " rel_l2=" << m_bf16.rel_l2);
            CHECK(m_bf16.pcc >= 0.99999);
            CHECK(m_bf16.rel_l2 <= 5e-3);

            ops::expert_shared(
                fx.x_dram,
                fx.wg_bf16_packed,
                fx.wu_bf16_packed,
                fx.wd_bf16_packed,
                fx.gate_32col,
                out_dram,
                ops::ExpertSharedConfig{.m_live = m_live},
                std::nullopt);
            const std::vector<float> got_bf16_static = read_rm_fp32(out_dram);
            const Metrics m_static_parity = compare_rows(got_bf16_static, got_bf16_dyn, m_live, kH);
            CHECK(m_static_parity.max_abs == 0.0);
            CHECK(m_static_parity.bitwise);

            // bfp8_b via live_rows_table vs FP64 and vs SharedExpert TTNN baseline.
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bfp8_packed,
                fx.wu_bfp8_packed,
                fx.wd_bfp8_packed,
                fx.gate_1col,
                out_dram,
                {},
                live_dev);
            const std::vector<float> got_bfp8 = read_rm_fp32(out_dram);
            const Metrics m_bfp8_fp64 = compare_rows(got_bfp8, ref16_bfp8, m_live, kH);
            const Metrics m_bfp8_base = compare_rows(got_bfp8, base_bfp8, m_live, kH);
            INFO(
                "bfp8 m_live=" << m_live << " vs_fp64(pcc=" << m_bfp8_fp64.pcc << ", rel_l2=" << m_bfp8_fp64.rel_l2
                               << ") vs_base(pcc=" << m_bfp8_base.pcc << ", rel_l2=" << m_bfp8_base.rel_l2 << ")");
            CHECK(m_bfp8_fp64.pcc >= 0.9999);
            CHECK(m_bfp8_fp64.rel_l2 <= 1.5e-2);
            CHECK(m_bfp8_base.pcc >= 0.9999);
            CHECK(m_bfp8_base.rel_l2 <= 1e-2);
        }
    }

    TEST_CASE("expert_shared and expert_down_with_shared: L1, DRAM, and Layout 2b (G=8, 32) bitwise parity") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);

        constexpr std::uint32_t kSlots = 12U;
        const Tensor w_routed_down = make_coded_routed_down(dev, kSlots, 0x60606ULL);

        Tensor sh_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor sh_l1 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor dn_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor dn_l1 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor dn_l2_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor dn_l2_l1 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor sh_l2_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor sh_l2_l1 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);

        struct Case {
            std::uint32_t g;
            std::uint32_t m_live;
            bool bfp8;
        };
        for (const Case& c : {Case{8U, 1U, false}, Case{32U, 4U, false}, Case{8U, 1U, true}, Case{32U, 4U, true}}) {
            CAPTURE(c.g);
            CAPTURE(c.m_live);
            CAPTURE(c.bfp8);
            const Tensor& wg = c.bfp8 ? fx.wg_bfp8_packed : fx.wg_bf16_packed;
            const Tensor& wu = c.bfp8 ? fx.wu_bfp8_packed : fx.wu_bf16_packed;
            const Tensor& wd = c.bfp8 ? fx.wd_bfp8_packed : fx.wd_bf16_packed;

            const std::vector<float> h_vals = make_random_floats(std::size_t{c.g} * kR * kI, 0x70000ULL + c.g, 0.25f);
            const Tensor h_dev = ttnn::typecast(
                Tensor::from_vector(h_vals, make_spec(DataType::FLOAT32, {1U, c.g, kR, kI}), &dev), DataType::BFLOAT16);
            std::vector<std::uint16_t> idx_vals(c.g, ops::kExpertDownPad);
            for (std::uint32_t i = 0; i < c.g; ++i) {
                if ((i % 4U) != 3U) {
                    idx_vals[i] = static_cast<std::uint16_t>((i * 5U) % kSlots);
                }
            }
            const Tensor idx_dev =
                Tensor::from_vector(idx_vals, make_spec(DataType::UINT16, {1U, 1U, 1U, c.g}, Layout::ROW_MAJOR), &dev);
            const Tensor live_dev = upload_live_rows(dev, c.m_live);

            // Standalone Layout 1 DRAM vs Direct16c L1.
            ops::expert_shared(fx.x_dram, wg, wu, wd, fx.gate_1col, sh_dram, {}, live_dev);
            ops::expert_shared(fx.x_l1, wg, wu, wd, fx.gate_1col, sh_l1, {}, live_dev);
            const std::vector<float> ref_sh_dram = read_rm_fp32(sh_dram);
            const std::vector<float> got_sh_l1 = read_rm_fp32(sh_l1);
            const Metrics m_l1_dram = compare_rows(got_sh_l1, ref_sh_dram, c.m_live, kH);
            CHECK(m_l1_dram.max_abs == 0.0);
            CHECK(m_l1_dram.bitwise);

            // Standalone expert_down (DRAM and Direct16c L1).
            ops::expert_down(h_dev, w_routed_down, idx_dev, dn_dram, {}, live_dev);
            ops::expert_down(h_dev, w_routed_down, idx_dev, dn_l1, {}, live_dev);
            const std::vector<float> ref_dn_dram = read_rm_fp32(dn_dram);
            const std::vector<float> ref_dn_l1 = read_rm_fp32(dn_l1);

            // Layout 2b DRAM and Direct16c L1.
            ops::expert_down_with_shared(
                h_dev,
                w_routed_down,
                idx_dev,
                dn_l2_dram,
                fx.x_dram,
                wg,
                wu,
                wd,
                fx.gate_1col,
                sh_l2_dram,
                {},
                {},
                live_dev);
            ops::expert_down_with_shared(
                h_dev, w_routed_down, idx_dev, dn_l2_l1, fx.x_l1, wg, wu, wd, fx.gate_1col, sh_l2_l1, {}, {}, live_dev);

            const Metrics m_l2_sh_dram = compare_rows(read_rm_fp32(sh_l2_dram), ref_sh_dram, c.m_live, kH);
            const Metrics m_l2_sh_l1 = compare_rows(read_rm_fp32(sh_l2_l1), ref_sh_dram, c.m_live, kH);
            const Metrics m_l2_dn_dram = compare_rows(read_rm_fp32(dn_l2_dram), ref_dn_dram, c.m_live, kH);
            const Metrics m_l2_dn_l1 = compare_rows(read_rm_fp32(dn_l2_l1), ref_dn_l1, c.m_live, kH);

            CHECK(m_l2_sh_dram.max_abs == 0.0);
            CHECK(m_l2_sh_dram.bitwise);
            CHECK(m_l2_sh_l1.max_abs == 0.0);
            CHECK(m_l2_sh_l1.bitwise);
            CHECK(m_l2_dn_dram.max_abs == 0.0);
            CHECK(m_l2_dn_dram.bitwise);
            CHECK(m_l2_dn_l1.max_abs == 0.0);
            CHECK(m_l2_dn_l1.bitwise);
        }
    }

    TEST_CASE("expert_shared and expert_down_with_shared: trace replay and program-cache reuse") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);

        constexpr std::uint32_t kG = 8U;
        constexpr std::uint32_t kSlots = 8U;
        const Tensor w_routed_down = make_coded_routed_down(dev, kSlots, 0x80808ULL);
        const std::vector<float> h_vals = make_random_floats(std::size_t{kG} * kR * kI, 0x90909ULL, 0.25f);
        const Tensor h_dev = ttnn::typecast(
            Tensor::from_vector(h_vals, make_spec(DataType::FLOAT32, {1U, kG, kR, kI}), &dev), DataType::BFLOAT16);
        const std::vector<std::uint16_t> idx_vals = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
        const Tensor idx_dev =
            Tensor::from_vector(idx_vals, make_spec(DataType::UINT16, {1U, 1U, 1U, kG}, Layout::ROW_MAJOR), &dev);

        // Two distinct L1 output tensors and two distinct DRAM input/output tensors to test address-independent
        // caching.
        Tensor x_l1_b = ttnn::to_memory_config(
            make_tile_tensor(
                dev, make_random_floats(std::size_t{kR} * kH, 0xA0A0AULL, 0.5f), kR, kH, DataType::BFLOAT16),
            fx.l1_bf16_mc);
        Tensor sh_l1_a = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor sh_l1_b = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor dn_l1_a = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor dn_l1_b = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor live_a = upload_live_rows(dev, 1U);
        Tensor live_b = upload_live_rows(dev, 4U);

        // Ensure distinct addresses.
        REQUIRE(sh_l1_a.buffer()->address() != sh_l1_b.buffer()->address());
        REQUIRE(dn_l1_a.buffer()->address() != dn_l1_b.buffer()->address());
        REQUIRE(live_a.buffer()->address() != live_b.buffer()->address());

        // 1. Warm program cache for Layout 1 L1 (out_mode == 1) and Layout 2b L1 (out_mode == 2).
        ops::expert_shared(
            fx.x_l1, fx.wg_bfp8_packed, fx.wu_bfp8_packed, fx.wd_bfp8_packed, fx.gate_1col, sh_l1_a, {}, live_a);
        ops::expert_down_with_shared(
            h_dev,
            w_routed_down,
            idx_dev,
            dn_l1_a,
            fx.x_l1,
            fx.wg_bfp8_packed,
            fx.wu_bfp8_packed,
            fx.wd_bfp8_packed,
            fx.gate_1col,
            sh_l1_a,
            {},
            {},
            live_a);
        finish(dev);

        const std::size_t entries_after_warm = dev.num_program_cache_entries();

        // 2. Call both again with distinct tensor buffers and different live_rows_table value (4 vs 1):
        //    must hit program cache (no new entries) and write exact expected values to the new L1 buffers!
        ttiom::test::dense::expect_no_allocation(dev, [&] {
            ops::expert_shared(
                x_l1_b, fx.wg_bfp8_packed, fx.wu_bfp8_packed, fx.wd_bfp8_packed, fx.gate_1col, sh_l1_b, {}, live_b);
            ops::expert_down_with_shared(
                h_dev,
                w_routed_down,
                idx_dev,
                dn_l1_b,
                x_l1_b,
                fx.wg_bfp8_packed,
                fx.wu_bfp8_packed,
                fx.wd_bfp8_packed,
                fx.gate_1col,
                sh_l1_b,
                {},
                {},
                live_b);
        });
        CHECK(dev.num_program_cache_entries() == entries_after_warm);

        // Verify sh_l1_b and dn_l1_b received the exact output for x_l1_b and live_b (m_live=4).
        Tensor ref_sh_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor ref_dn_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        ops::expert_shared(
            x_l1_b, fx.wg_bfp8_packed, fx.wu_bfp8_packed, fx.wd_bfp8_packed, fx.gate_1col, ref_sh_dram, {}, live_b);
        ops::expert_down(h_dev, w_routed_down, idx_dev, ref_dn_dram, {}, live_b);
        const std::vector<float> expected_sh_b = read_rm_fp32(ref_sh_dram);
        const std::vector<float> expected_dn_b = read_rm_fp32(ref_dn_dram);
        CHECK(compare_rows(read_rm_fp32(sh_l1_b), expected_sh_b, 4U, kH).bitwise);
        CHECK(compare_rows(read_rm_fp32(dn_l1_b), expected_dn_b, 4U, kH).bitwise);

        // Also explicitly verify Layout 1 L1 (out_mode == 1) wrote to sh_l1_b on cache hit (not stale sh_l1_a).
        Tensor sh_l1_c = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        REQUIRE(sh_l1_c.buffer()->address() != sh_l1_a.buffer()->address());
        REQUIRE(sh_l1_c.buffer()->address() != sh_l1_b.buffer()->address());
        const std::size_t entries_before_l1_hit = dev.num_program_cache_entries();
        ops::expert_shared(
            x_l1_b, fx.wg_bfp8_packed, fx.wu_bfp8_packed, fx.wd_bfp8_packed, fx.gate_1col, sh_l1_c, {}, live_b);
        finish(dev);
        CHECK(dev.num_program_cache_entries() == entries_before_l1_hit);
        CHECK(compare_rows(read_rm_fp32(sh_l1_c), expected_sh_b, 4U, kH).bitwise);

        // 3. Trace capture and replay with dynamic live_rows_table mutation (1 -> 4).
        overwrite_live_rows(dev, live_a, 1U);
        const auto tid = trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        ops::expert_down_with_shared(
            h_dev,
            w_routed_down,
            idx_dev,
            dn_l1_a,
            fx.x_l1,
            fx.wg_bfp8_packed,
            fx.wu_bfp8_packed,
            fx.wd_bfp8_packed,
            fx.gate_1col,
            sh_l1_a,
            {},
            {},
            live_a);
        trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        // Replay with m_live = 1.
        trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
        ops::expert_shared(
            fx.x_l1, fx.wg_bfp8_packed, fx.wu_bfp8_packed, fx.wd_bfp8_packed, fx.gate_1col, ref_sh_dram, {}, live_a);
        ops::expert_down(h_dev, w_routed_down, idx_dev, ref_dn_dram, {}, live_a);
        CHECK(compare_rows(read_rm_fp32(sh_l1_a), read_rm_fp32(ref_sh_dram), 1U, kH).bitwise);
        CHECK(compare_rows(read_rm_fp32(dn_l1_a), read_rm_fp32(ref_dn_dram), 1U, kH).bitwise);

        // Mutate live_rows_table in place to 4 and replay the exact same trace.
        overwrite_live_rows(dev, live_a, 4U);
        trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
        ops::expert_shared(
            fx.x_l1, fx.wg_bfp8_packed, fx.wu_bfp8_packed, fx.wd_bfp8_packed, fx.gate_1col, ref_sh_dram, {}, live_a);
        ops::expert_down(h_dev, w_routed_down, idx_dev, ref_dn_dram, {}, live_a);
        CHECK(compare_rows(read_rm_fp32(sh_l1_a), read_rm_fp32(ref_sh_dram), 4U, kH).bitwise);
        CHECK(compare_rows(read_rm_fp32(dn_l1_a), read_rm_fp32(ref_dn_dram), 4U, kH).bitwise);

        trace::release_trace(&dev, tid);
    }

    TEST_CASE("expert_shared and expert_down_with_shared: device validation rejects invalid inputs and aliasing") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);

        Tensor out_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor bad_x_fp32 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor bad_out_bf16 = make_empty_dev(dev, DataType::BFLOAT16, {1U, 1U, kR, kH});
        Tensor bad_gate_bf16 = make_empty_dev(dev, DataType::BFLOAT16, {1U, 1U, kR, 1U});
        Tensor bad_x_shape = make_empty_dev(dev, DataType::BFLOAT16, {1U, 1U, 64U, kH});
        Tensor bad_live = make_empty_dev(dev, DataType::UINT32, {2U}, Layout::ROW_MAJOR);

        // Invalid dtypes / shapes / layouts / formats.
        CHECK_THROWS_AS(
            ops::expert_shared(
                bad_x_fp32, fx.wg_bf16_packed, fx.wu_bf16_packed, fx.wd_bf16_packed, fx.gate_1col, out_dram),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram, fx.wg_bf16_packed, fx.wu_bf16_packed, fx.wd_bf16_packed, fx.gate_1col, bad_out_bf16),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram, fx.wg_bf16_packed, fx.wu_bf16_packed, fx.wd_bf16_packed, bad_gate_bf16, out_dram),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram, fx.wg_bf16_packed, fx.wu_bfp8_packed, fx.wd_bf16_packed, fx.gate_1col, out_dram),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram, fx.wg_bf16_interleaved, fx.wu_bf16_packed, fx.wd_bf16_packed, fx.gate_1col, out_dram),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                bad_x_shape, fx.wg_bf16_packed, fx.wu_bf16_packed, fx.wd_bf16_packed, fx.gate_1col, out_dram),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bf16_packed,
                fx.wu_bf16_packed,
                fx.wd_bf16_packed,
                fx.gate_1col,
                out_dram,
                {},
                bad_live),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bfp8_packed,
                fx.wu_bfp8_packed,
                fx.wd_bfp8_packed,
                fx.gate_1col,
                out_dram,
                ops::ExpertSharedConfig{.weight_format = ops::WeightFormat::Q8Code}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bfp8_packed,
                fx.wu_bfp8_packed,
                fx.wd_bfp8_packed,
                fx.gate_1col,
                out_dram,
                ops::ExpertSharedConfig{.weight_format = ops::WeightFormat::Bfp4B}),
            std::invalid_argument);

        // Output aliasing on expert_shared.
        const TensorSpec out_spec = make_spec(DataType::FLOAT32, {1U, 1U, kR, kH});
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bf16_packed,
                fx.wu_bf16_packed,
                fx.wd_bf16_packed,
                fx.gate_1col,
                make_buffer_view(fx.x_dram, out_spec)),
            std::invalid_argument);

        // Cross-op output aliasing on expert_down_with_shared (routed_out == shared_out).
        const Tensor w_routed_down = make_coded_routed_down(dev, 4U, 0xB0B0BULL);
        const Tensor h_dev = make_empty_dev(dev, DataType::BFLOAT16, {1U, 8U, kR, kI});
        const Tensor idx_dev = make_empty_dev(dev, DataType::UINT16, {1U, 1U, 1U, 8U}, Layout::ROW_MAJOR);
        CHECK_THROWS_AS(
            ops::expert_down_with_shared(
                h_dev,
                w_routed_down,
                idx_dev,
                out_dram,
                fx.x_dram,
                fx.wg_bf16_packed,
                fx.wu_bf16_packed,
                fx.wd_bf16_packed,
                fx.gate_1col,
                out_dram),
            std::invalid_argument);

        // Q8Code scale validation: missing scales, malformed scales, scales with Bf16/Bfp8B, non-HiFi4, aliasing.
        const PackedQ8Matrix q8g = make_q8_matrix(dev, kH, kI, 0xC1001ULL);
        const PackedQ8Matrix q8u = make_q8_matrix(dev, kH, kI, 0xC1002ULL);
        const PackedQ8Matrix q8d = make_q8_matrix(dev, kI, kH, 0xC1003ULL);
        const ops::ExpertSharedConfig q8_cfg{.weight_format = ops::WeightFormat::Q8Code};
        const ops::ExpertSharedScales valid_scales{
            .w_gate_scales = q8g.scale, .w_up_scales = q8u.scale, .w_down_scales = q8d.scale};

        // Missing any scale tensor.
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                q8g.code,
                q8u.code,
                q8d.code,
                fx.gate_1col,
                out_dram,
                q8_cfg,
                std::nullopt,
                ops::ExpertSharedScales{.w_gate_scales = q8g.scale, .w_up_scales = q8u.scale}),
            std::invalid_argument);
        // Accidental scales with Bf16 or Bfp8B.
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bf16_packed,
                fx.wu_bf16_packed,
                fx.wd_bf16_packed,
                fx.gate_1col,
                out_dram,
                {},
                std::nullopt,
                valid_scales),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                fx.wg_bfp8_packed,
                fx.wu_bfp8_packed,
                fx.wd_bfp8_packed,
                fx.gate_1col,
                out_dram,
                {},
                std::nullopt,
                valid_scales),
            std::invalid_argument);
        // Non-HiFi4 fidelity with Q8Code.
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                q8g.code,
                q8u.code,
                q8d.code,
                fx.gate_1col,
                out_dram,
                ops::ExpertSharedConfig{.fidelity = MathFidelity::HiFi2, .weight_format = ops::WeightFormat::Q8Code},
                std::nullopt,
                valid_scales),
            std::invalid_argument);
        // Malformed scale (swapped down_scales into gate_scales -> wrong shape, and interleaved scale).
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                q8g.code,
                q8u.code,
                q8d.code,
                fx.gate_1col,
                out_dram,
                q8_cfg,
                std::nullopt,
                ops::ExpertSharedScales{
                    .w_gate_scales = q8d.scale, .w_up_scales = q8u.scale, .w_down_scales = q8d.scale}),
            std::invalid_argument);
        Tensor bad_scale_interleaved =
            make_empty_dev(dev, DataType::UINT16, {1U, 1U, 2U, 16384U}, Layout::ROW_MAJOR, kDram);
        CHECK_THROWS_AS(
            ops::expert_shared(
                fx.x_dram,
                q8g.code,
                q8u.code,
                q8d.code,
                fx.gate_1col,
                out_dram,
                q8_cfg,
                std::nullopt,
                ops::ExpertSharedScales{
                    .w_gate_scales = bad_scale_interleaved, .w_up_scales = q8u.scale, .w_down_scales = q8d.scale}),
            std::invalid_argument);
    }

    TEST_CASE("expert_shared and expert_down_with_shared: Q8Code accuracy, subnormals, L1/DRAM, Layout 2b") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);

        const PackedQ8Matrix q8g = make_q8_matrix(dev, kH, kI, 0xD1001ULL);
        const PackedQ8Matrix q8u = make_q8_matrix(dev, kH, kI, 0xD1002ULL);
        const PackedQ8Matrix q8d = make_q8_matrix(dev, kI, kH, 0xD1003ULL);
        const ops::ExpertSharedConfig q8_cfg{.weight_format = ops::WeightFormat::Q8Code};
        const ops::ExpertSharedScales q8_scales{
            .w_gate_scales = q8g.scale, .w_up_scales = q8u.scale, .w_down_scales = q8d.scale};

        const std::vector<float> x_bf16 = read_rm_fp32(fx.x_dram);
        const std::vector<float> ref4 =
            fp64_shared_ref(x_bf16, q8g.dequant_kn, q8u.dequant_kn, q8d.dequant_kn, fx.g_vals, 4U);

        Tensor out_dram = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor out_l1 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
            CAPTURE(m_live);
            const Tensor live_dev = upload_live_rows(dev, m_live);

            ops::expert_shared(
                fx.x_dram, q8g.code, q8u.code, q8d.code, fx.gate_1col, out_dram, q8_cfg, live_dev, q8_scales);
            ops::expert_shared(
                fx.x_l1, q8g.code, q8u.code, q8d.code, fx.gate_1col, out_l1, q8_cfg, live_dev, q8_scales);
            const std::vector<float> got_dram = read_rm_fp32(out_dram);
            const std::vector<float> got_l1 = read_rm_fp32(out_l1);

            const Metrics m_oracle = compare_rows(got_dram, ref4, m_live, kH);
            INFO("Q8Code m_live=" << m_live << " pcc=" << m_oracle.pcc << " rel_l2=" << m_oracle.rel_l2);
            CHECK(m_oracle.pcc >= 0.99999);
            CHECK(m_oracle.rel_l2 <= 5e-3);

            const Metrics m_l1 = compare_rows(got_l1, got_dram, m_live, kH);
            CHECK(m_l1.max_abs == 0.0);
            CHECK(m_l1.bitwise);
        }

        // Subnormal-only binary16 scales: verify exact subnormal widening (non-zero, matches FP64 oracle).
        const PackedQ8Matrix sub_g = make_q8_matrix(dev, kH, kI, 0xD2001ULL, /*subnormal_only=*/true);
        const PackedQ8Matrix sub_u = make_q8_matrix(dev, kH, kI, 0xD2002ULL, /*subnormal_only=*/true);
        const PackedQ8Matrix sub_d = make_q8_matrix(dev, kI, kH, 0xD2003ULL, /*subnormal_only=*/true);
        const std::vector<float> x_big = make_random_floats(std::size_t{kR} * kH, 0xD2004ULL, 64.0f);
        const Tensor x_big_dev = make_tile_tensor(dev, x_big, kR, kH, DataType::BFLOAT16);
        const std::vector<float> ref_sub = fp64_shared_ref(
            read_rm_fp32(x_big_dev), sub_g.dequant_kn, sub_u.dequant_kn, sub_d.dequant_kn, fx.g_vals, 2U);
        const Tensor live2 = upload_live_rows(dev, 2U);
        ops::expert_shared(
            x_big_dev,
            sub_g.code,
            sub_u.code,
            sub_d.code,
            fx.gate_1col,
            out_dram,
            q8_cfg,
            live2,
            ops::ExpertSharedScales{
                .w_gate_scales = sub_g.scale, .w_up_scales = sub_u.scale, .w_down_scales = sub_d.scale});
        const std::vector<float> got_sub = read_rm_fp32(out_dram);
        const Metrics m_sub = compare_rows(got_sub, ref_sub, 2U, kH);
        INFO("Q8Code subnormal-only pcc=" << m_sub.pcc << " rel_l2=" << m_sub.rel_l2);
        CHECK(m_sub.pcc >= 0.99999);
        CHECK(m_sub.rel_l2 <= 5e-3);

        // Layout 2b (expert_down_with_shared) with Q8Code: bitwise parity with standalone expert_shared & expert_down.
        constexpr std::uint32_t kSlots = 8U;
        const Tensor w_routed_down = make_coded_routed_down(dev, kSlots, 0xD3001ULL);
        const std::vector<float> h_vals = make_random_floats(std::size_t{8U} * kR * kI, 0xD3002ULL, 0.25f);
        const Tensor h_dev = ttnn::typecast(
            Tensor::from_vector(h_vals, make_spec(DataType::FLOAT32, {1U, 8U, kR, kI}), &dev), DataType::BFLOAT16);
        const std::vector<std::uint16_t> idx_vals = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
        const Tensor idx_dev =
            Tensor::from_vector(idx_vals, make_spec(DataType::UINT16, {1U, 1U, 1U, 8U}, Layout::ROW_MAJOR), &dev);
        const Tensor live4 = upload_live_rows(dev, 4U);

        Tensor dn_ref = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor sh_ref = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH});
        Tensor dn_l2 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor sh_l2 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);

        ops::expert_down(h_dev, w_routed_down, idx_dev, dn_ref, {}, live4);
        ops::expert_shared(fx.x_dram, q8g.code, q8u.code, q8d.code, fx.gate_1col, sh_ref, q8_cfg, live4, q8_scales);
        ops::expert_down_with_shared(
            h_dev,
            w_routed_down,
            idx_dev,
            dn_l2,
            fx.x_l1,
            q8g.code,
            q8u.code,
            q8d.code,
            fx.gate_1col,
            sh_l2,
            {},
            q8_cfg,
            live4,
            q8_scales);
        CHECK(compare_rows(read_rm_fp32(sh_l2), read_rm_fp32(sh_ref), 4U, kH).bitwise);
        CHECK(compare_rows(read_rm_fp32(dn_l2), read_rm_fp32(dn_ref), 4U, kH).bitwise);
    }

    TEST_CASE(
        "expert_shared and expert_down_with_shared: Q8Code trace replay and cache hit with swapped scale buffers") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);

        const PackedQ8Matrix q8g_a = make_q8_matrix(dev, kH, kI, 0xE1001ULL);
        const PackedQ8Matrix q8u_a = make_q8_matrix(dev, kH, kI, 0xE1002ULL);
        const PackedQ8Matrix q8d_a = make_q8_matrix(dev, kI, kH, 0xE1003ULL);
        const PackedQ8Matrix q8g_b = make_q8_matrix(dev, kH, kI, 0xE2001ULL);
        const PackedQ8Matrix q8u_b = make_q8_matrix(dev, kH, kI, 0xE2002ULL);
        const PackedQ8Matrix q8d_b = make_q8_matrix(dev, kI, kH, 0xE2003ULL);
        REQUIRE(q8g_a.scale.buffer()->address() != q8g_b.scale.buffer()->address());
        REQUIRE(q8u_a.scale.buffer()->address() != q8u_b.scale.buffer()->address());
        REQUIRE(q8d_a.scale.buffer()->address() != q8d_b.scale.buffer()->address());

        const ops::ExpertSharedConfig q8_cfg{.weight_format = ops::WeightFormat::Q8Code};
        const ops::ExpertSharedScales scales_a{
            .w_gate_scales = q8g_a.scale, .w_up_scales = q8u_a.scale, .w_down_scales = q8d_a.scale};
        const ops::ExpertSharedScales scales_b{
            .w_gate_scales = q8g_b.scale, .w_up_scales = q8u_b.scale, .w_down_scales = q8d_b.scale};

        constexpr std::uint32_t kG = 8U;
        const Tensor w_routed_down = make_coded_routed_down(dev, kG, 0xE3001ULL);
        const Tensor h_dev = ttnn::typecast(
            Tensor::from_vector(
                make_random_floats(std::size_t{kG} * kR * kI, 0xE3002ULL, 0.25f),
                make_spec(DataType::FLOAT32, {1U, kG, kR, kI}),
                &dev),
            DataType::BFLOAT16);
        const Tensor idx_dev = Tensor::from_vector(
            std::vector<std::uint16_t>{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U},
            make_spec(DataType::UINT16, {1U, 1U, 1U, kG}, Layout::ROW_MAJOR),
            &dev);

        Tensor x_l1_b = ttnn::to_memory_config(
            make_tile_tensor(
                dev, make_random_floats(std::size_t{kR} * kH, 0xE3003ULL, 0.5f), kR, kH, DataType::BFLOAT16),
            fx.l1_bf16_mc);
        Tensor sh_l1_a = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor sh_l1_b = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor dn_l1_a = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor dn_l1_b = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor live_a = upload_live_rows(dev, 1U);
        Tensor live_b = upload_live_rows(dev, 4U);

        // Warm cache with set A.
        ops::expert_shared(
            fx.x_l1, q8g_a.code, q8u_a.code, q8d_a.code, fx.gate_1col, sh_l1_a, q8_cfg, live_a, scales_a);
        ops::expert_down_with_shared(
            h_dev,
            w_routed_down,
            idx_dev,
            dn_l1_a,
            fx.x_l1,
            q8g_a.code,
            q8u_a.code,
            q8d_a.code,
            fx.gate_1col,
            sh_l1_a,
            {},
            q8_cfg,
            live_a,
            scales_a);
        finish(dev);
        const std::size_t entries_after_warm = dev.num_program_cache_entries();

        // Hit cache with swapped set B (new codes, new scale buffers, new input/output/live): zero new allocations.
        ttiom::test::dense::expect_no_allocation(dev, [&] {
            ops::expert_shared(
                x_l1_b, q8g_b.code, q8u_b.code, q8d_b.code, fx.gate_1col, sh_l1_b, q8_cfg, live_b, scales_b);
            ops::expert_down_with_shared(
                h_dev,
                w_routed_down,
                idx_dev,
                dn_l1_b,
                x_l1_b,
                q8g_b.code,
                q8u_b.code,
                q8d_b.code,
                fx.gate_1col,
                sh_l1_b,
                {},
                q8_cfg,
                live_b,
                scales_b);
        });
        CHECK(dev.num_program_cache_entries() == entries_after_warm);

        // Compare sh_l1_b against independent FP64 oracle for set B.
        const std::vector<float> ref_b =
            fp64_shared_ref(read_rm_fp32(x_l1_b), q8g_b.dequant_kn, q8u_b.dequant_kn, q8d_b.dequant_kn, fx.g_vals, 4U);
        const Metrics m_b = compare_rows(read_rm_fp32(sh_l1_b), ref_b, 4U, kH);
        CHECK(m_b.pcc >= 0.99999);
        CHECK(m_b.rel_l2 <= 5e-3);

        // Trace capture + replay with dynamic live_rows_table mutation (1 -> 4).
        overwrite_live_rows(dev, live_a, 1U);
        const auto tid = trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        ops::expert_down_with_shared(
            h_dev,
            w_routed_down,
            idx_dev,
            dn_l1_a,
            fx.x_l1,
            q8g_a.code,
            q8u_a.code,
            q8d_a.code,
            fx.gate_1col,
            sh_l1_a,
            {},
            q8_cfg,
            live_a,
            scales_a);
        trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        const std::vector<float> ref_a4 =
            fp64_shared_ref(read_rm_fp32(fx.x_l1), q8g_a.dequant_kn, q8u_a.dequant_kn, q8d_a.dequant_kn, fx.g_vals, 4U);

        trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
        const Metrics m_tr1 = compare_rows(read_rm_fp32(sh_l1_a), ref_a4, 1U, kH);
        CHECK(m_tr1.pcc >= 0.99999);
        CHECK(m_tr1.rel_l2 <= 5e-3);

        overwrite_live_rows(dev, live_a, 4U);
        trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
        const Metrics m_tr4 = compare_rows(read_rm_fp32(sh_l1_a), ref_a4, 4U, kH);
        CHECK(m_tr4.pcc >= 0.99999);
        CHECK(m_tr4.rel_l2 <= 5e-3);

        trace::release_trace(&dev, tid);
    }

    TEST_CASE("make_expert_shared_descriptor wait_gate_sem adds kSemGate semaphore and compile-time arg") {
        auto& dev = ttiom::test::dense::device();
        SharedFixture fx(dev);
        Tensor out_l1 = make_empty_dev(dev, DataType::FLOAT32, {1U, 1U, kR, kH}, Layout::TILE, fx.l1_fp32_mc);
        Tensor live = upload_live_rows(dev, 1U);

        const auto desc_default = ops::make_expert_shared_descriptor(
            fx.x_l1, fx.wg_bf16_packed, fx.wu_bf16_packed, fx.wd_bf16_packed, fx.gate_1col, out_l1, {}, live);
        CHECK(desc_default.semaphores.size() == 2U);
        REQUIRE(desc_default.kernels.size() == 3U);
        REQUIRE(desc_default.kernels[2].compile_time_args.size() > 14U);
        CHECK(desc_default.kernels[2].compile_time_args[13] == 0U);

        const auto desc_wait = ops::make_expert_shared_descriptor(
            fx.x_l1,
            fx.wg_bf16_packed,
            fx.wu_bf16_packed,
            fx.wd_bf16_packed,
            fx.gate_1col,
            out_l1,
            {},
            live,
            std::nullopt,
            {},
            /*wait_gate_sem=*/true);
        REQUIRE(desc_wait.semaphores.size() == 3U);
        CHECK(desc_wait.semaphores[2].id == ops::kExpertSharedGateSem);
        CHECK(desc_wait.semaphores[2].initial_value == 0U);
        REQUIRE(desc_wait.kernels.size() == 3U);
        REQUIRE(desc_wait.kernels[2].compile_time_args.size() > 14U);
        CHECK(desc_wait.kernels[2].compile_time_args[13] == 1U);
        CHECK(desc_wait.kernels[2].compile_time_args[14] == ops::kExpertSharedGateSem);
    }
}
