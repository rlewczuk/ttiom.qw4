// SPDX-License-Identifier: Apache-2.0

#include "model/dense/engram_history.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kDilation = 3;

ttnn::Tensor zeros(ttnn::MeshDevice& device, std::uint32_t rows) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(EngramHistory::kWidth)}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

}  // namespace

int engram_history_slots(int verify_rows) {
    if (verify_rows != 0 && (verify_rows < 2 || verify_rows > 32)) {
        throw std::invalid_argument(
            "qwen4 engram_history_slots: verify_rows " + std::to_string(verify_rows) + " is not 0 or in [2, 32]");
    }
    return std::max(EngramHistory::kSlots, verify_rows + 8);
}

EngramTables engram_tables(const dense::Step& step, int R, int sets, int slots) {
    const int rows = static_cast<int>(step.tokens.size());
    if (R < 1 || rows > R) {
        throw std::invalid_argument(
            "qwen4 engram_tables: " + std::to_string(rows) + " rows for R " + std::to_string(R));
    }
    if (sets < 1 || slots < EngramHistory::kSlots) {
        throw std::invalid_argument(
            "qwen4 engram_tables: sets " + std::to_string(sets) + ", slots " + std::to_string(slots));
    }
    EngramTables out;
    for (int j = 0; j < 3; ++j) {
        out.tap[static_cast<std::size_t>(j)].assign(static_cast<std::size_t>(R), ops::skip_row);
        out.hist[static_cast<std::size_t>(j)].assign(
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(sets), ops::skip_row);
    }
    out.write.assign(static_cast<std::size_t>(R), ops::skip_row);

    struct Run {
        int first_row = -1, last_row = -1;
        std::int64_t first_pos = 0;
    };
    std::vector<Run> runs(static_cast<std::size_t>(sets));
    std::vector<int> session(static_cast<std::size_t>(rows));
    std::vector<std::int64_t> pos(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) {
        const auto u = static_cast<std::size_t>(i);
        const int s = step.sessions.empty() ? 0 : step.sessions[u];
        const std::int64_t p = step.positions.empty() ? step.start_pos + i : step.positions[u];
        if (s < 0 || s >= sets) {
            throw std::invalid_argument(
                "qwen4 engram: row " + std::to_string(i) + "'s Session " + std::to_string(s) + " outside [0, " +
                std::to_string(sets) + ")");
        }
        Run& run = runs[static_cast<std::size_t>(s)];
        if (run.first_row < 0) {
            run = {.first_row = i, .last_row = i, .first_pos = p};
        } else if (run.last_row != i - 1 || pos[u - 1] != p - 1) {
            throw std::invalid_argument(
                "qwen4 engram: Session " + std::to_string(s) + "'s rows are not contiguous at consecutive " +
                "positions (row " + std::to_string(i) + ", position " + std::to_string(p) + ")");
        } else {
            run.last_row = i;
        }
        session[u] = s;
        pos[u] = p;
    }
    const auto slot = [slots](int s, std::int64_t p) {
        const auto H = static_cast<std::int64_t>(slots);
        return static_cast<std::uint32_t>((H * s) + (((p % H) + H) % H));
    };
    for (int i = 0; i < rows; ++i) {
        const auto u = static_cast<std::size_t>(i);
        const Run& run = runs[static_cast<std::size_t>(session[u])];
        for (int j = 1; j <= 3; ++j) {
            const std::int64_t q = pos[u] - (std::int64_t{kDilation} * j);
            if (q >= run.first_pos) {
                out.tap[static_cast<std::size_t>(j - 1)][u - static_cast<std::size_t>(kDilation * j)] =
                    static_cast<std::uint32_t>(i);
            } else {
                out.hist[static_cast<std::size_t>(j - 1)][slot(session[u], q)] = static_cast<std::uint32_t>(i);
            }
        }
        if (i > run.last_row - slots) {
            out.write[u] = slot(session[u], pos[u]);
        }
    }
    return out;
}

EngramHistory::EngramHistory(ttnn::MeshDevice& device, int sets, int slots) : sets_(sets), slot_count_(slots) {
    if (sets < 1 || slots < kSlots) {
        throw std::invalid_argument(
            "qwen4 EngramHistory: " + std::to_string(sets) + " sets, " + std::to_string(slots) + " slots");
    }
    history_ = zeros(device, static_cast<std::uint32_t>(slot_count_ * sets));
    zeros_ = zeros(device, static_cast<std::uint32_t>(slot_count_));
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(slot_count_));
    for (int i = 0; i < slot_count_; ++i) {
        ids[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({static_cast<std::uint32_t>(slot_count_)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    slots_ = ttnn::Tensor::from_vector(ids, spec, &device);
}

void EngramHistory::reset(int set) {
    if (set < 0 || set >= sets_) {
        throw std::invalid_argument(
            "qwen4 EngramHistory::reset: set " + std::to_string(set) + " outside [0, " + std::to_string(sets_) + ")");
    }
    ops::write_rows(zeros_, slots_, history_, static_cast<std::uint32_t>(first_row(set)));
}

std::unique_ptr<EngramHistory> make_engram_history(const dense::Context& ctx, int sets, int verify_rows) {
    if (ctx.engram_layers.empty()) {
        return nullptr;
    }
    return std::make_unique<EngramHistory>(ctx.device, sets, engram_history_slots(verify_rows));
}

}  // namespace ttiom::models::qwen4
