// SPDX-License-Identifier: Apache-2.0

#include "model/dense/pending_row.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

ttnn::Tensor zeros_rm(ttnn::MeshDevice& device, std::uint32_t rows) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(PendingRowState::kWidth)}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

}  // namespace

PendingRowState::PendingRowState(ttnn::MeshDevice& device, int sets) : device_(device), sets_(sets) {
    if (sets < 1) {
        throw std::invalid_argument("qwen4 PendingRowState: invalid sets " + std::to_string(sets));
    }
    rows_ = zeros_rm(device, static_cast<std::uint32_t>(sets));
    zero_ = zeros_rm(device, 1);
    const std::vector<std::uint32_t> idx{0U};
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1U}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    zero_idx_ = ttnn::Tensor::from_vector(idx, spec, &device);
}

void PendingRowState::check_session(int session, const char* what) const {
    if (session < 0 || session >= sets_) {
        throw std::invalid_argument(
            std::string("qwen4 PendingRowState::") + what + ": session " + std::to_string(session) + " outside [0, " +
            std::to_string(sets_) + ")");
    }
}

void PendingRowState::reset(int session) {
    check_session(session, "reset");
    ops::write_rows(zero_, zero_idx_, rows_, static_cast<std::uint32_t>(session));
}

void PendingRowState::read(int session, std::span<std::byte> out) const {
    check_session(session, "read");
    if (out.size() != kBytesPerSet) {
        throw std::invalid_argument(
            "qwen4 PendingRowState::read: buffer size " + std::to_string(out.size()) +
            " != " + std::to_string(kBytesPerSet));
    }
    ttnn::copy_to_host(
        device_.mesh_command_queue(0),
        rows_,
        out.data(),
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(session) * kBytesPerSet, kBytesPerSet));
}

void PendingRowState::write(int session, std::span<const std::byte> in) {
    check_session(session, "write");
    if (in.size() != kBytesPerSet) {
        throw std::invalid_argument(
            "qwen4 PendingRowState::write: buffer size " + std::to_string(in.size()) +
            " != " + std::to_string(kBytesPerSet));
    }
    ttnn::copy_to_device(
        device_.mesh_command_queue(0),
        in.data(),
        rows_,
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(session) * kBytesPerSet, kBytesPerSet));
}

std::unique_ptr<PendingRowState> make_pending_row_state(ttnn::MeshDevice& device, int sets) {
    return std::make_unique<PendingRowState>(device, sets);
}

}  // namespace ttiom::models::qwen4
