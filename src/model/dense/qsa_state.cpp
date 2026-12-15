// SPDX-License-Identifier: Apache-2.0

#include "model/dense/qsa_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include <ttnn/operations/creation/creation.hpp>

#include "model/dense/qsa_tables.hpp"

namespace ttiom::models::qwen4 {

namespace {

using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;

constexpr std::uint32_t kHeads = 2, kDim = 256, kIndexDim = 128, kRatio = 4;
// Pooled-key rows past the last set, for the scorer's tile tail; never written here (any bits, masked by kv_len).
constexpr std::uint32_t kPooledPad = 32;
constexpr std::size_t kTailRowBytes = std::size_t{kIndexDim} * sizeof(float);  // 512

TensorSpec spec(ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
    return {std::move(shape), TensorLayout(dtype, PageConfig(layout), MemoryConfig{})};
}

bool supported(ttnn::DataType d) { return d == ttnn::DataType::BFLOAT8_B || d == ttnn::DataType::BFLOAT16; }

void check(const Qwen4Args& a, const QsaShape& shape, int sets) {
    if (sets < 1 || shape.context_length < 1 || shape.tail_slots < 4 || !supported(shape.format.dtype) ||
        a.qsa_layers.size() != static_cast<std::size_t>(kQsaLayers) ||
        a.num_key_value_heads != static_cast<int>(kHeads) || a.head_dim != static_cast<int>(kDim) ||
        a.indexer_head_dim != static_cast<int>(kIndexDim) || a.indexer_compress_ratio != static_cast<int>(kRatio)) {
        throw std::invalid_argument(
            "qwen4 QsaState: " + std::to_string(sets) + " sets, context_length " +
            std::to_string(shape.context_length) + ", tail_slots " + std::to_string(shape.tail_slots) + ", " +
            std::to_string(a.qsa_layers.size()) + " QSA layers, KV heads " + std::to_string(a.num_key_value_heads) +
            " of " + std::to_string(a.head_dim) + ", indexer head dim " + std::to_string(a.indexer_head_dim) +
            ", ratio " + std::to_string(a.indexer_compress_ratio) +
            ": the state is laid out for >= 1 set, C >= 1, tail_slots >= 4, bfp8_b or bf16, 10 layers, 2 KV heads of "
            "256, indexer dim 128, ratio 4");
    }
}

}  // namespace

QsaState::QsaState(const Qwen4Args& args, ttnn::MeshDevice& device, const QsaShape& shape, int sets) :
    shape_(shape), S_(0), sets_(sets) {
    check(args, shape, sets);
    S_ = qsa_rows(shape.context_length);
    const auto n = static_cast<std::uint32_t>(sets);
    const auto s = static_cast<std::uint32_t>(S_);
    const ttnn::DataType dtype = shape.format.dtype;
    const TensorSpec kv = spec(dtype, ttnn::Layout::TILE, ttnn::Shape({n, kHeads, s, kDim}));
    const TensorSpec pooled =
        spec(dtype, ttnn::Layout::TILE, ttnn::Shape({1, 1, (n * s / kRatio) + kPooledPad, kIndexDim}));
    const auto slots = static_cast<std::uint32_t>(shape.tail_slots);
    const TensorSpec tail =
        spec(ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, slots * n, kIndexDim}));
    for (int i = 0; i < kQsaLayers + (shape.drafter ? 1 : 0); ++i) {
        k_.push_back(ttnn::create_device_tensor(kv, &device));
        v_.push_back(ttnn::create_device_tensor(kv, &device));
        pooled_.push_back(ttnn::create_device_tensor(pooled, &device));
        tail_.push_back(ttnn::create_device_tensor(tail, &device));
    }
}

std::size_t QsaState::at(int i) const {
    if (i < 0 || static_cast<std::size_t>(i) >= k_.size()) {
        throw std::invalid_argument(
            "qwen4 QsaState: QSA index " + std::to_string(i) + " outside [0, " + std::to_string(k_.size()) + ")");
    }
    return static_cast<std::size_t>(i);
}

const ttnn::Tensor& QsaState::k(int i) const { return k_[at(i)]; }
const ttnn::Tensor& QsaState::v(int i) const { return v_[at(i)]; }
const ttnn::Tensor& QsaState::pooled(int i) const { return pooled_[at(i)]; }
const ttnn::Tensor& QsaState::tail(int i) const { return tail_[at(i)]; }

void QsaState::reset(int set) {
    if (set < 0 || set >= sets_) {
        throw std::invalid_argument(
            "qwen4 QsaState::reset: set " + std::to_string(set) + " outside [0, " + std::to_string(sets_) + ")");
    }
}

std::size_t QsaState::bytes_for(const QsaShape& shape) {
    if (!supported(shape.format.dtype)) {
        throw std::invalid_argument("qwen4 QsaState::bytes_for: a KV dtype other than bfp8_b or bf16");
    }
    if (shape.tail_slots < 4) {
        throw std::invalid_argument(
            "qwen4 QsaState::bytes_for: tail_slots " + std::to_string(shape.tail_slots) + " < 4");
    }
    const auto S = static_cast<std::size_t>(qsa_rows(shape.context_length));
    // Values a set holds per layer: K and V (2 · 2 · S · 256) and pooled keys (S/4 · 128); bfp8_b stores 17 bytes
    // per 16 values (a shared exponent per 16), bf16 2 per value.
    const std::size_t values = (std::size_t{2} * kHeads * S * kDim) + (S / kRatio * kIndexDim);
    const std::size_t bytes = shape.format.dtype == ttnn::DataType::BFLOAT8_B ? values / 16 * 17 : values * 2;
    const std::size_t tail_bytes = static_cast<std::size_t>(shape.tail_slots) * kTailRowBytes;
    return static_cast<std::size_t>(kQsaLayers + (shape.drafter ? 1 : 0)) * (bytes + tail_bytes);
}

std::unique_ptr<QsaState> make_qsa_state(
    const Qwen4Args& args,
    ttnn::MeshDevice& device,
    const QsaShape& shape,
    int sets,
    const std::optional<std::vector<int>>& layers) {
    if (layers && std::none_of(layers->begin(), layers->end(), [&](int L) {
            return std::find(args.qsa_layers.begin(), args.qsa_layers.end(), L) != args.qsa_layers.end();
        })) {
        return nullptr;
    }
    return std::make_unique<QsaState>(args, device, shape, sets);
}

}  // namespace ttiom::models::qwen4
