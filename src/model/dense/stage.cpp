// SPDX-License-Identifier: Apache-2.0

#include "model/dense/stage.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/work_split.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/tilize.hpp"
#include "model/dense/dense_stream_table.hpp"
#include "model/dense/dram_sharded_table.hpp"

namespace ttiom::models::qwen4 {

ttnn::Tensor scratch(StageEnv& env, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

tt::tt_metal::TensorSpec spec(ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout) {
    return {
        std::move(shape),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{})};
}

void mul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::multiply(a, b, std::nullopt, std::nullopt, out, {}, {}, {}, /*fast_and_approximate_mode=*/false);
}

void add(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::add(a, b, std::nullopt, std::nullopt, out);
}

std::vector<bfloat16> bf16_values(
    const StageEnv& env, int layer, const std::string& name, std::size_t n, std::string_view stage) {
    const ttnn::Tensor& w = env.weight(layer, name);
    const std::string what = "qwen4 " + std::string(stage) + ": layers." + std::to_string(layer) + "." + name;
    if (w.dtype() != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(what + " is not bf16");
    }
    std::vector<bfloat16> v = w.to_vector<bfloat16>();
    if (v.size() != n) {
        throw std::invalid_argument(what + " has " + std::to_string(v.size()) + " values, not " + std::to_string(n));
    }
    return v;
}

namespace {

constexpr std::array<std::uint32_t, 7> kDecodeLiveBuckets{1U, 2U, 3U, 4U, 8U, 16U, 32U};

struct BindingKey {
    dense::LayoutKind kind = dense::LayoutKind::Interleaved;
    dense::LogicalFormat logical = dense::LogicalFormat::Bf16;
    ttnn::DataType storage = ttnn::DataType::BFLOAT16;
    dense::Fidelity fidelity = dense::Fidelity::HiFi4;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t banks = 0;
    std::uint32_t readers = 0;
    std::uint32_t chunks = 1;
    std::uint32_t chunk_tiles = 0;
    std::uint32_t nt_per_bank = 0;
    dense::KOrder k_order = dense::KOrder::Standard;
    bool operator==(const BindingKey&) const = default;
};

BindingKey binding_key_of(const dense::MatrixPlan& p) {
    return BindingKey{
        .kind = p.layout.kind,
        .logical = p.logical,
        .storage = p.storage,
        .fidelity = p.fidelity,
        .rows = p.rows,
        .cols = p.cols,
        .banks = p.layout.banks,
        .readers = p.layout.readers,
        .chunks = p.layout.chunks,
        .chunk_tiles = p.layout.chunk_tiles,
        .nt_per_bank = p.layout.nt_per_bank,
        .k_order = p.layout.k_order};
}

tt::tt_metal::MathFidelity math_fidelity_of(dense::Fidelity f) {
    switch (f) {
        case dense::Fidelity::HiFi4: return tt::tt_metal::MathFidelity::HiFi4;
        case dense::Fidelity::HiFi2: return tt::tt_metal::MathFidelity::HiFi2;
        case dense::Fidelity::LoFi: return tt::tt_metal::MathFidelity::LoFi;
    }
    throw std::invalid_argument("qwen4 WeightMatmul: unknown fidelity");
}

dense::Fidelity dense_fidelity_of(tt::tt_metal::MathFidelity f) {
    switch (f) {
        case tt::tt_metal::MathFidelity::HiFi4: return dense::Fidelity::HiFi4;
        case tt::tt_metal::MathFidelity::HiFi2: return dense::Fidelity::HiFi2;
        case tt::tt_metal::MathFidelity::LoFi: return dense::Fidelity::LoFi;
        default: throw std::invalid_argument("qwen4 WeightMatmul: unsupported math fidelity");
    }
}

ops::WeightFormat weight_format_of(dense::LogicalFormat logical, std::string_view name) {
    switch (logical) {
        case dense::LogicalFormat::Bf16: return ops::WeightFormat::Bf16;
        case dense::LogicalFormat::Bfp8B: return ops::WeightFormat::Bfp8B;
        case dense::LogicalFormat::Bfp4B: return ops::WeightFormat::Bfp4B;
        case dense::LogicalFormat::Fp32:
        case dense::LogicalFormat::Q8Code:
            throw std::invalid_argument(
                "qwen4 WeightMatmul: unsupported BankOrder logical format for " + std::string(name));
    }
    throw std::invalid_argument("qwen4 WeightMatmul: unknown logical format for " + std::string(name));
}

const ttnn::Tensor& loaded_weight_for(const StageEnv& env, int layer, std::string_view name, std::uint32_t chunks) {
    if (layer == kTopLayer) {
        return chunks > 1U ? env.weights.top_chunks(name).front() : env.weights.top(name);
    }
    return env.weights.at(layer, name);
}

const ttnn::Tensor& loaded_scale_for(const StageEnv& env, int layer, std::string_view name) {
    if (layer == kTopLayer) {
        return env.weights.scale_top(name);
    }
    return env.weights.scale_at(layer, name);
}

void validate_q8_tensors(
    const StageEnv& env,
    const dense::MatrixPlan& p,
    const ttnn::Tensor& w_tensor,
    const ttnn::Tensor& s_tensor,
    const ops::Q8CodeMatmulPlan& q8_plan) {
    const auto& g = q8_plan.geometry;
    const auto shape_matches_2d = [](const ttnn::Shape& s, std::uint32_t rows, std::uint32_t cols) {
        if (s.rank() < 2U || s[-2] != rows || s[-1] != cols) {
            return false;
        }
        for (std::uint32_t i = 0; i + 2U < s.rank(); ++i) {
            if (s[i] != 1U) {
                return false;
            }
        }
        return true;
    };
    const ttnn::Shape want_s({1U, 1U, g.nt_per_bank, g.banks * g.k});
    if (w_tensor.dtype() != ttnn::DataType::BFLOAT8_B || w_tensor.layout() != ttnn::Layout::TILE ||
        !shape_matches_2d(w_tensor.logical_shape(), g.nt_per_bank * ops::kQ8CodeTile, g.banks * g.k) ||
        w_tensor.memory_config() != ops::q8_code_weight_memory_config(q8_plan, env.device)) {
        throw std::invalid_argument("qwen4 WeightMatmul: Q8Code weight tensor mismatch for " + p.internal_name);
    }
    if (s_tensor.dtype() != ttnn::DataType::UINT16 || s_tensor.layout() != ttnn::Layout::ROW_MAJOR ||
        s_tensor.logical_shape() != want_s ||
        s_tensor.memory_config() != ops::q8_code_scale_memory_config(q8_plan, env.device)) {
        throw std::invalid_argument("qwen4 WeightMatmul: Q8Code scale tensor mismatch for " + p.internal_name);
    }
}

}  // namespace

WeightMatmul::WeightMatmul(
    StageEnv& env,
    std::string_view name,
    const ttnn::Tensor* weight,
    tt::tt_metal::MathFidelity fidelity,
    ttnn::DataType out,
    ttnn::DataType in0,
    bool qsa_unpacked) :
    env_(&env),
    name_(name),
    default_fidelity_(dense_fidelity_of(fidelity)),
    compute_(dense::matmul_config(fidelity)),
    out_(out) {
    std::vector<BindingKey> keys;
    std::optional<ops::DenseStreamDeviceInfo> dev_info;
    const auto get_dev_info = [&]() -> const ops::DenseStreamDeviceInfo& {
        if (!dev_info) {
            dev_info = ops::dense_stream_device_info(env.device);
        }
        return *dev_info;
    };

    for (const dense::MatrixPlan& p : env.dense_plans()) {
        const auto parsed = dense::pack_layer(p.internal_name);
        const std::string_view suffix = parsed ? parsed->second : std::string_view(p.internal_name);
        if (suffix != name) {
            continue;
        }
        const int layer = parsed ? parsed->first : kTopLayer;
        const BindingKey key = binding_key_of(p);
        const auto it = std::find(keys.begin(), keys.end(), key);
        std::size_t idx = 0;
        const ttnn::Tensor* q8_scale = nullptr;
        if (p.logical == dense::LogicalFormat::Q8Code) {
            if (p.layout.kind != dense::LayoutKind::BankOrder || p.layout.chunks != 1U) {
                throw std::invalid_argument(
                    "qwen4 WeightMatmul: Q8Code matrix " + p.internal_name + " requires unchunked BankOrder layout");
            }
            if (fidelity != tt::tt_metal::MathFidelity::HiFi4 || p.fidelity != dense::Fidelity::HiFi4) {
                throw std::invalid_argument(
                    "qwen4 WeightMatmul: Q8Code matrix " + p.internal_name + " requires HiFi4 fidelity");
            }
            if (p.storage != ttnn::DataType::BFLOAT8_B) {
                throw std::invalid_argument(
                    "qwen4 WeightMatmul: Q8Code matrix " + p.internal_name + " requires BFLOAT8_B storage");
            }
            const ttnn::Tensor& w_tensor = loaded_weight_for(env, layer, name, p.layout.chunks);
            const ttnn::Tensor& s_tensor = loaded_scale_for(env, layer, name);
            const ops::DenseStreamDeviceInfo& info = get_dev_info();
            ops::Q8CodeMatmulConfig check_cfg;
            check_cfg.m_live = env.R > static_cast<int>(dense::kTileDim) ? 32U : kDecodeLiveBuckets[0];
            check_cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            const ops::Q8CodeMatmulPlan q8_plan = ops::plan_q8_code_matmul(p.rows, p.cols, info, check_cfg, in0, out);
            validate_q8_tensors(env, p, w_tensor, s_tensor, q8_plan);
            q8_scale = &s_tensor;
        }
        if (it != keys.end()) {
            idx = static_cast<std::size_t>(it - keys.begin());
        } else {
            const ttnn::Tensor& w_tensor = loaded_weight_for(env, layer, name, p.layout.chunks);
            const tt::tt_metal::MathFidelity plan_fidelity = math_fidelity_of(p.fidelity);
            Binding b;
            b.kind = p.layout.kind;
            b.fidelity = p.fidelity;
            b.compute = dense::matmul_config(plan_fidelity);
            if (p.logical == dense::LogicalFormat::Q8Code) {
                const ops::DenseStreamDeviceInfo& info = get_dev_info();
                Q8CodeBinding q8;
                if (env.R > static_cast<int>(dense::kTileDim)) {
                    q8.is_chunk = true;
                    q8.chunk_config.m_live = 32U;
                    q8.chunk_config.fidelity = tt::tt_metal::MathFidelity::HiFi4;
                    (void)ops::plan_q8_code_matmul(p.rows, p.cols, info, q8.chunk_config, in0, out);
                } else {
                    for (std::size_t bi = 0; bi < kDecodeLiveBuckets.size(); ++bi) {
                        ops::Q8CodeMatmulConfig cfg;
                        cfg.m_live = kDecodeLiveBuckets[bi];
                        cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
                        (void)ops::plan_q8_code_matmul(p.rows, p.cols, info, cfg, in0, out);
                        q8.decode_buckets[bi] = cfg;
                    }
                }
                b.q8_code = std::move(q8);
            } else {
                switch (p.layout.kind) {
                    case dense::LayoutKind::Interleaved:
                        if (w_tensor.memory_config().is_sharded()) {
                            throw std::invalid_argument(
                                "qwen4 WeightMatmul: Interleaved plan " + p.internal_name + " has sharded tensor");
                        }
                        break;
                    case dense::LayoutKind::WidthSharded:
                        b.linear.emplace(dense::ds::Linear::of(
                            env.device,
                            dram_sharded_table(w_tensor.dtype()),
                            name,
                            w_tensor,
                            static_cast<std::uint32_t>(env.R),
                            plan_fidelity,
                            out,
                            in0));
                        sharded_width_ = std::max(sharded_width_, b.linear->plan().chunk_tiles * dense::kTileDim);
                        if (!x_mc_) {
                            x_mc_ = b.linear->x_memory_config();
                        }
                        break;
                    case dense::LayoutKind::BankOrder: {
                        const ops::WeightFormat wf = weight_format_of(p.logical, p.internal_name);
                        const auto site = standalone_dense_stream_site(
                            name,
                            /*gdn_proj=*/false,
                            env.gdn_fuse.norm,
                            env.gr_fused,
                            qsa_unpacked ? false : env.qsa_fused,
                            env.precision);
                        const bool is_shared_expert_weight = name == "mlp.shared_expert.gate_proj.weight" ||
                                                             name == "mlp.shared_expert.up_proj.weight" ||
                                                             name == "mlp.shared_expert.down_proj.weight";
                        if (!site && !is_shared_expert_weight) {
                            throw std::invalid_argument(
                                "qwen4 WeightMatmul: no dense_stream site for BankOrder " + p.internal_name);
                        }
                        const ops::DenseStreamDeviceInfo& info = get_dev_info();
                        BankOrderBinding bo;
                        const auto& w_shape = w_tensor.logical_shape();
                        const std::uint32_t w_rows = w_shape[-2];
                        const std::uint32_t w_cols = w_shape[-1];
                        if (!site) {
                            // Shared Expert BankLocalNMajor fallback for prefill chunks (R > 32) and eager probes.
                            if (env.R > static_cast<int>(dense::kTileDim)) {
                                bo.is_chunk = true;
                                ops::DenseStreamConfig cfg;
                                cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
                                cfg.placement = ops::DenseStreamPlacement::Direct16c;
                                cfg.fidelity = plan_fidelity;
                                cfg.m_live = 32U;
                                cfg.weight_format = wf;
                                const auto rows_u32 = static_cast<std::uint32_t>(env.R);
                                if (!ops::dense_stream_supported(cfg, in0, p.storage, out, rows_u32)) {
                                    throw std::invalid_argument(
                                        "qwen4 WeightMatmul: dense_stream unsupported at R=" + std::to_string(env.R) +
                                        " for " + p.internal_name);
                                }
                                (void)ops::plan_dense_stream(p.rows, p.cols, info, cfg, in0, p.storage, out, rows_u32);
                                ops::validate_dense_stream_weight_shape(
                                    cfg, p.rows, p.cols, info, p.storage, w_rows, w_cols, rows_u32);
                                bo.chunk_config = cfg;
                            } else {
                                for (std::size_t bi = 0; bi < kDecodeLiveBuckets.size(); ++bi) {
                                    const std::uint32_t m_live = kDecodeLiveBuckets[bi];
                                    ops::DenseStreamConfig cfg;
                                    cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
                                    cfg.placement = ops::DenseStreamPlacement::Direct16c;
                                    cfg.fidelity = plan_fidelity;
                                    cfg.m_live = m_live;
                                    cfg.weight_format = wf;
                                    (void)ops::plan_dense_stream(
                                        p.rows, p.cols, info, cfg, in0, p.storage, out, m_live);
                                    if (bi == 0U) {
                                        ops::validate_dense_stream_weight_shape(
                                            cfg, p.rows, p.cols, info, p.storage, w_rows, w_cols, m_live);
                                    }
                                    bo.decode_buckets[bi] = StreamBucket{.config = cfg, .stream_x = false};
                                }
                            }
                            b.bank_order = std::move(bo);
                            break;
                        }
                        if (env.R > static_cast<int>(dense::kTileDim)) {
                            bo.is_chunk = true;
                            const auto choice = select_dense_stream_choice(
                                info,
                                p.rows,
                                p.cols,
                                wf,
                                in0,
                                out,
                                plan_fidelity,
                                *site,
                                /*rows=*/2048U,
                                DenseStreamRowRegime::Prefill,
                                /*allow_reordered=*/false);
                            if (!choice) {
                                throw std::invalid_argument(
                                    "qwen4 WeightMatmul: unsupported BankOrder Chunk configuration for " +
                                    p.internal_name);
                            }
                            const auto rows_u32 = static_cast<std::uint32_t>(env.R);
                            if (!ops::dense_stream_supported(choice->config, in0, p.storage, out, rows_u32)) {
                                throw std::invalid_argument(
                                    "qwen4 WeightMatmul: dense_stream unsupported at R=" + std::to_string(env.R) +
                                    " for " + p.internal_name);
                            }
                            (void)ops::plan_dense_stream(
                                p.rows, p.cols, info, choice->config, in0, p.storage, out, rows_u32);
                            ops::validate_dense_stream_weight_shape(
                                choice->config, p.rows, p.cols, info, p.storage, w_rows, w_cols, rows_u32);
                            bo.chunk_config = choice->config;
                        } else {
                            const bool allow_reordered = p.layout.k_order == dense::KOrder::Reordered;
                            std::optional<tt::tt_metal::MemoryConfig> common_ws_mc;
                            bool all_width_sharded = true;
                            for (std::size_t bi = 0; bi < kDecodeLiveBuckets.size(); ++bi) {
                                const std::uint32_t m_live = kDecodeLiveBuckets[bi];
                                const auto choice = select_dense_stream_choice(
                                    info,
                                    p.rows,
                                    p.cols,
                                    wf,
                                    in0,
                                    out,
                                    plan_fidelity,
                                    *site,
                                    m_live,
                                    DenseStreamRowRegime::Decode,
                                    allow_reordered);
                                if (!choice || choice->k_order != p.layout.k_order) {
                                    throw std::invalid_argument(
                                        "qwen4 WeightMatmul: unsupported BankOrder decode configuration for " +
                                        p.internal_name + " (m_live=" + std::to_string(m_live) + ")");
                                }
                                if (bi == 0U) {
                                    ops::validate_dense_stream_weight_shape(
                                        choice->config, p.rows, p.cols, info, p.storage, w_rows, w_cols, m_live);
                                }
                                StreamBucket bucket{
                                    .config = choice->config,
                                    .stream_x = choice->plan.stream_x,
                                };
                                if (site->io.l1_input && !choice->plan.stream_x) {
                                    bucket.replicate_x_mc = ops::input_l1_memory_config(choice->plan);
                                    bucket.replicate_x_cores = choice->plan.total_cores;
                                }
                                if (!choice->plan.stream_x && choice->plan.split_k == 1U &&
                                    choice->plan.kt % choice->plan.total_cores == 0U) {
                                    const tt::tt_metal::MemoryConfig ws_mc =
                                        ops::input_width_sharded_l1_memory_config(choice->plan);
                                    if (!common_ws_mc) {
                                        common_ws_mc = ws_mc;
                                    } else if (*common_ws_mc != ws_mc) {
                                        all_width_sharded = false;
                                    }
                                } else {
                                    all_width_sharded = false;
                                }
                                bo.decode_buckets[bi] = std::move(bucket);
                            }
                            if (bo.decode_buckets[0].stream_x) {
                                const std::uint32_t banks = p.layout.banks;
                                bo.x_mc = tt::tt_metal::MemoryConfig(
                                    tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
                                    tt::tt_metal::BufferType::L1,
                                    tt::tt_metal::ShardSpec(
                                        tt::tt_metal::num_cores_to_corerangeset(
                                            banks, env.device.compute_with_storage_grid_size(), true),
                                        {dense::kTileDim, p.rows / banks},
                                        tt::tt_metal::ShardOrientation::ROW_MAJOR));
                                if (!x_mc_) {
                                    x_mc_ = bo.x_mc;
                                }
                            } else if (all_width_sharded && common_ws_mc) {
                                for (StreamBucket& bucket : bo.decode_buckets) {
                                    bucket.width_sharded_x = true;
                                }
                                bo.x_mc = *common_ws_mc;
                                if (!x_mc_) {
                                    x_mc_ = bo.x_mc;
                                }
                            }
                        }
                        b.bank_order = std::move(bo);
                        break;
                    }
                    case dense::LayoutKind::FusedGrDown:
                        throw std::invalid_argument(
                            "qwen4 WeightMatmul: FusedGrDown matrix " + p.internal_name + " is not supported");
                }
            }
            idx = bindings_.size();
            keys.push_back(key);
            bindings_.push_back(std::move(b));
        }
        layer_binding_[layer] = idx;
        if (q8_scale != nullptr) {
            layer_scale_[layer] = q8_scale;
        }
        if (!default_binding_) {
            default_binding_ = idx;
            default_scale_ = q8_scale;
        }
    }
    if (layer_scale_.size() > 1U) {
        default_scale_ = nullptr;
    }

    // Fallback for synthetic callers without a matching dense_plans() entry (e.g. no layers loaded).
    if (bindings_.empty() && weight != nullptr && weight->memory_config().is_sharded()) {
        Binding b;
        b.kind = dense::LayoutKind::WidthSharded;
        b.fidelity = default_fidelity_;
        b.compute = compute_;
        b.linear.emplace(dense::ds::Linear::of(
            env.device,
            dram_sharded_table(weight->dtype()),
            name,
            *weight,
            static_cast<std::uint32_t>(env.R),
            fidelity,
            out,
            in0));
        sharded_width_ = b.linear->plan().chunk_tiles * dense::kTileDim;
        x_mc_ = b.linear->x_memory_config();
        default_binding_ = 0U;
        bindings_.push_back(std::move(b));
    }
}

std::uint32_t WeightMatmul::width(std::uint32_t n) const {
    return sharded_width_ != 0U ? std::max(sharded_width_, n) : n;
}

const tt::tt_metal::MemoryConfig& WeightMatmul::x_memory_config() const {
    if (!x_mc_) {
        throw std::logic_error("qwen4 WeightMatmul: x_memory_config requires a sharded or stream_x weight");
    }
    return *x_mc_;
}

dense::LayoutKind WeightMatmul::layout_for(int layer) const {
    const auto it = layer_binding_.find(layer);
    if (it != layer_binding_.end()) {
        return bindings_[it->second].kind;
    }
    if (default_binding_) {
        return bindings_[*default_binding_].kind;
    }
    return dense::LayoutKind::Interleaved;
}

dense::Fidelity WeightMatmul::fidelity_for(int layer) const {
    const auto it = layer_binding_.find(layer);
    if (it != layer_binding_.end()) {
        return bindings_[it->second].fidelity;
    }
    if (default_binding_) {
        return bindings_[*default_binding_].fidelity;
    }
    return default_fidelity_;
}

const WeightMatmul::Binding& WeightMatmul::binding_for(int layer) const {
    const auto it = layer_binding_.find(layer);
    if (it != layer_binding_.end()) {
        return bindings_[it->second];
    }
    return default_binding();
}

const WeightMatmul::Binding& WeightMatmul::default_binding() const {
    static const Binding kInterleaved{};
    if (!default_binding_) {
        return kInterleaved;
    }
    return bindings_[*default_binding_];
}

const ttnn::Tensor* WeightMatmul::scale_for(int layer) const {
    const auto it = layer_scale_.find(layer);
    if (it != layer_scale_.end()) {
        return it->second;
    }
    return nullptr;
}

std::size_t WeightMatmul::decode_bucket_index() const {
    const int rows = env_->live_rows_override.value_or(env_->shape.rows);
    if (rows >= 1 && rows <= 4) {
        return static_cast<std::size_t>(rows - 1);
    }
    if (rows >= 5 && rows <= 8) {
        return 4U;  // m_live = 8
    }
    if (rows >= 9 && rows <= 16) {
        return 5U;  // m_live = 16
    }
    return 6U;  // 0 (unknown / A_L / D_A capture) or 17..32 -> m_live = 32
}

const WeightMatmul::StreamBucket& WeightMatmul::decode_bucket(const BankOrderBinding& b) const {
    return b.decode_buckets[decode_bucket_index()];
}

const ops::Q8CodeMatmulConfig& WeightMatmul::q8_decode_bucket(const Q8CodeBinding& b) const {
    return b.decode_buckets[decode_bucket_index()];
}

void WeightMatmul::run_binding(
    const Binding& b,
    const ttnn::Tensor* scale,
    const ttnn::Tensor& x,
    std::span<const ttnn::Tensor> ws,
    std::span<const ttnn::Tensor> outs) const {
    if (ws.size() != outs.size()) {
        throw std::invalid_argument("qwen4 WeightMatmul: weights and outputs differ in count");
    }
    switch (b.kind) {
        case dense::LayoutKind::WidthSharded: b.linear->run(x, ws, outs); return;
        case dense::LayoutKind::BankOrder: {
            if (b.q8_code) {
                if (ws.size() != 1U || scale == nullptr) {
                    throw std::invalid_argument(
                        "qwen4 WeightMatmul: Q8Code dispatch requires one weight and its scale (" + name_ + ")");
                }
                const Q8CodeBinding& q8 = *b.q8_code;
                const ops::Q8CodeMatmulConfig& cfg = q8.is_chunk ? q8.chunk_config : q8_decode_bucket(q8);
                ops::q8_code_matmul(x, ws[0], *scale, outs[0], cfg);
                return;
            }
            const BankOrderBinding& bo = *b.bank_order;
            if (bo.is_chunk) {
                for (std::size_t i = 0; i < ws.size(); ++i) {
                    ops::dense_stream(x, ws[i], outs[i], bo.chunk_config);
                }
                return;
            }
            const StreamBucket& bucket = decode_bucket(bo);
            if (bucket.replicate_x_mc) {
                ttsl::SmallVector<std::uint32_t> reps(x.logical_shape().rank(), 1U);
                reps[reps.size() - 2U] = bucket.replicate_x_cores;
                const ttnn::Tensor x_l1 = ttnn::repeat(x, reps, *bucket.replicate_x_mc);
                for (std::size_t i = 0; i < ws.size(); ++i) {
                    ops::dense_stream(x_l1, ws[i], outs[i], bucket.config);
                }
                return;
            }
            for (std::size_t i = 0; i < ws.size(); ++i) {
                ops::dense_stream(x, ws[i], outs[i], bucket.config);
            }
            return;
        }
        case dense::LayoutKind::Interleaved:
            for (std::size_t i = 0; i < ws.size(); ++i) {
                if (ws[i].memory_config().is_sharded()) {
                    throw std::invalid_argument(
                        "qwen4 WeightMatmul: refusing to pass sharded/bank-order weight to interleaved matmul (" +
                        name_ + ")");
                }
                ttnn::matmul(
                    x,
                    ws[i],
                    false,
                    false,
                    std::nullopt,
                    out_,
                    std::nullopt,
                    std::nullopt,
                    b.kind == dense::LayoutKind::Interleaved && default_binding_ ? b.compute : compute_,
                    std::nullopt,
                    std::nullopt,
                    outs[i]);
            }
            return;
        case dense::LayoutKind::FusedGrDown:
            throw std::logic_error("qwen4 WeightMatmul: unexpected FusedGrDown binding");
    }
}

void WeightMatmul::run_sharded_binding(
    const Binding& b,
    const ttnn::Tensor* scale,
    const ttnn::Tensor& xs,
    std::span<const ttnn::Tensor> ws,
    std::span<const ttnn::Tensor> outs) const {
    if (ws.size() != outs.size()) {
        throw std::invalid_argument("qwen4 WeightMatmul: weights and outputs differ in count");
    }
    switch (b.kind) {
        case dense::LayoutKind::WidthSharded:
            if (xs.memory_config() == b.linear->x_memory_config()) {
                b.linear->run_sharded(xs, ws, outs);
            } else {
                const ttnn::Tensor x_dram = ttnn::to_memory_config(xs, tt::tt_metal::MemoryConfig{});
                b.linear->run(x_dram, ws, outs);
            }
            return;
        case dense::LayoutKind::BankOrder: {
            if (b.q8_code) {
                const Q8CodeBinding& q8 = *b.q8_code;
                if (q8.is_chunk) {
                    throw std::logic_error("qwen4 WeightMatmul: run_sharded is R == 32 only");
                }
                if (ws.size() != 1U || scale == nullptr) {
                    throw std::invalid_argument(
                        "qwen4 WeightMatmul: Q8Code dispatch requires one weight and its scale (" + name_ + ")");
                }
                const ttnn::Tensor x_dram = ttnn::to_memory_config(xs, tt::tt_metal::MemoryConfig{});
                ops::q8_code_matmul(x_dram, ws[0], *scale, outs[0], q8_decode_bucket(q8));
                return;
            }
            const BankOrderBinding& bo = *b.bank_order;
            if (bo.is_chunk) {
                throw std::logic_error("qwen4 WeightMatmul: run_sharded is R == 32 only");
            }
            const StreamBucket& bucket = decode_bucket(bo);
            if ((bucket.stream_x || bucket.width_sharded_x) && (!bo.x_mc || xs.memory_config() == *bo.x_mc)) {
                for (std::size_t i = 0; i < ws.size(); ++i) {
                    ops::dense_stream(xs, ws[i], outs[i], bucket.config);
                }
            } else {
                const ttnn::Tensor x_dram = ttnn::to_memory_config(xs, tt::tt_metal::MemoryConfig{});
                run_binding(b, scale, x_dram, ws, outs);
            }
            return;
        }
        case dense::LayoutKind::Interleaved: {
            const ttnn::Tensor x_dram = ttnn::to_memory_config(xs, tt::tt_metal::MemoryConfig{});
            run_binding(b, scale, x_dram, ws, outs);
            return;
        }
        case dense::LayoutKind::FusedGrDown:
            throw std::logic_error("qwen4 WeightMatmul: unexpected FusedGrDown binding");
    }
}

void WeightMatmul::run(const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& out) const {
    run(x, std::span(&w, 1), std::span(&out, 1));
}

void WeightMatmul::run(int layer, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& out) const {
    run_binding(binding_for(layer), scale_for(layer), x, std::span(&w, 1), std::span(&out, 1));
}

void WeightMatmul::run(
    const ttnn::Tensor& x, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const {
    run_binding(default_binding(), default_scale_, x, ws, outs);
}

void WeightMatmul::run(
    int layer, const ttnn::Tensor& x, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const {
    run_binding(binding_for(layer), scale_for(layer), x, ws, outs);
}

void WeightMatmul::run_sharded(const ttnn::Tensor& xs, const ttnn::Tensor& w, const ttnn::Tensor& out) const {
    run_sharded(xs, std::span(&w, 1), std::span(&out, 1));
}

void WeightMatmul::run_sharded(
    int layer, const ttnn::Tensor& xs, const ttnn::Tensor& w, const ttnn::Tensor& out) const {
    run_sharded_binding(binding_for(layer), scale_for(layer), xs, std::span(&w, 1), std::span(&out, 1));
}

void WeightMatmul::run_sharded(
    const ttnn::Tensor& xs, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const {
    run_sharded_binding(default_binding(), default_scale_, xs, ws, outs);
}

const ttnn::Tensor& StageEnv::weight(int layer, std::string_view name) const {
    if (options.layers && std::find(options.layers->begin(), options.layers->end(), layer) == options.layers->end()) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of layer " + std::to_string(layer) +
            ", which RecipeOptions::layers left out");
    }
    return weights.at(layer, name);
}

const ttnn::Tensor& StageEnv::top(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.top(name);
}

const ttnn::Tensor* StageEnv::first_loaded(std::string_view name, std::span<const int> layers) const {
    const auto loaded = [&](int L) {
        return !options.layers || std::find(options.layers->begin(), options.layers->end(), L) != options.layers->end();
    };
    if (!layers.empty()) {
        for (const int L : layers) {
            if (loaded(L)) {
                return &weights.at(L, name);
            }
        }
        return nullptr;
    }
    if (options.layers) {
        for (const int L : *options.layers) {
            return &weights.at(L, name);
        }
        return nullptr;
    }
    for (int L = 0; L < args.num_hidden_layers; ++L) {
        if (loaded(L)) {
            return &weights.at(L, name);
        }
    }
    return nullptr;
}

std::span<const ttnn::Tensor> StageEnv::top_chunks(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.top_chunks(name);
}

const ttnn::Tensor& StageEnv::scale(int layer, std::string_view name) const {
    if (options.layers && std::find(options.layers->begin(), options.layers->end(), layer) == options.layers->end()) {
        throw std::logic_error(
            "qwen4: a stage asked for scale of " + std::string(name) + " of layer " + std::to_string(layer) +
            ", which RecipeOptions::layers left out");
    }
    return weights.scale_at(layer, name);
}

const ttnn::Tensor& StageEnv::scale_top(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for scale of " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.scale_top(name);
}

std::span<const ttnn::Tensor> StageEnv::top_scale_chunks(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for scale of " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.top_scale_chunks(name);
}

}  // namespace ttiom::models::qwen4
