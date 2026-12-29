// SPDX-License-Identifier: Apache-2.0

#include "model/dense/qsa_tables.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "model/dense/args.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::int64_t kBlock = 4;  // indexer_compress_ratio: positions per pooled key
constexpr std::int64_t kTail = kBlock - 1;
constexpr std::int64_t kAllVisibleGroups = 512;  // indexer_budget / indexer_compress_ratio: 2,048 / 4

std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("qwen4 qsa_tables: " + what); }

}  // namespace

int qsa_index(const Qwen4Args& args, int layer) {
    const auto it = std::find(args.qsa_layers.begin(), args.qsa_layers.end(), layer);
    if (it == args.qsa_layers.end()) {
        throw std::invalid_argument("qwen4 QSA: layer " + std::to_string(layer) + " is not a QSA layer");
    }
    return static_cast<int>(it - args.qsa_layers.begin());
}

std::int64_t qsa_rows(std::int64_t context_length) {
    if (context_length < 1) {
        throw std::invalid_argument("qwen4 qsa_rows: context_length " + std::to_string(context_length));
    }
    return (context_length + 127) / 128 * 128;
}

int qsa_tail_slots(int verify_rows) {
    if (verify_rows != 0 && (verify_rows < 2 || verify_rows > 32)) {
        throw std::invalid_argument(
            "qwen4 qsa_tail_slots: verify_rows " + std::to_string(verify_rows) + " is not 0 or in [2, 32]");
    }
    return static_cast<int>(std::bit_ceil(static_cast<unsigned>(std::max(4, verify_rows + 3))));
}

QsaTables qsa_tables_rows(std::span<const QsaRow> rows, int R, int sets, std::int64_t S, int tail_slots) {
    if (R < 1 || rows.size() > static_cast<std::size_t>(R)) {
        refuse(std::to_string(rows.size()) + " rows for R " + std::to_string(R));
    }
    if (S < 128 || S % 128 != 0) {
        refuse("S " + std::to_string(S) + " is not a positive multiple of 128");
    }
    if (tail_slots < 4) {
        refuse("tail_slots " + std::to_string(tail_slots) + " < 4");
    }
    const auto T = static_cast<std::int64_t>(tail_slots);
    const auto n = static_cast<std::size_t>(R);
    const std::int64_t quarter = S / kBlock;

    QsaTables t;
    t.has_valid_rows = !rows.empty();
    t.positions.assign(n, 0);
    t.kv_rows.assign(2 * n, ops::skip_row);
    t.pool_sources.assign(4 * n, ops::skip_row);
    t.pool_positions.assign(n, 0);
    t.pooled_rows.assign(n, ops::skip_row);
    t.tail_rows.assign(n, ops::skip_row);
    t.row_kv_len.assign(n, 0);
    t.windows.assign(2 * n, 0);
    t.list_tails.assign(2 * n, 0);

    std::vector<bool> seen(static_cast<std::size_t>(std::max(sets, 0)), false);
    std::vector<bool> used_row(n, false);
    int lowest = -1;
    int run_count = 0;
    bool contiguous_rows = !rows.empty();
    int first_session = 0;
    std::int64_t first_start_pos = 0;
    for (std::size_t first = 0; first < rows.size();) {
        // One set's run [first, end) at positions P_u … P_end − 1.
        ++run_count;
        const int u = rows[first].session;
        if (u < 0 || u >= sets) {
            refuse(
                "row " + std::to_string(first) + "'s set " + std::to_string(u) + " outside [0, " +
                std::to_string(sets) + ")");
        }
        if (seen[static_cast<std::size_t>(u)]) {
            refuse("set " + std::to_string(u) + "'s rows are not consecutive (row " + std::to_string(first) + ")");
        }
        seen[static_cast<std::size_t>(u)] = true;
        lowest = lowest < 0 ? u : std::min(lowest, u);
        const std::int64_t P = rows[first].pos;
        if (run_count == 1) {
            first_session = u;
            first_start_pos = P;
        }
        std::size_t end = first + 1;
        while (end < rows.size() && rows[end].session == u) {
            if (rows[end].pos != P + static_cast<std::int64_t>(end - first)) {
                refuse(
                    "set " + std::to_string(u) + "'s row " + std::to_string(end) + " at position " +
                    std::to_string(rows[end].pos) + " after " + std::to_string(rows[end - 1].pos));
            }
            ++end;
        }
        const std::int64_t P_end = P + static_cast<std::int64_t>(end - first);
        if (P < 0 || P_end > S) {
            refuse(
                "set " + std::to_string(u) + "'s positions [" + std::to_string(P) + ", " + std::to_string(P_end) +
                ") outside [0, S = " + std::to_string(S) + ")");
        }
        const std::int64_t tail_from = P_end - T;
        const std::int64_t base = u * quarter;
        for (std::size_t k = first; k < end; ++k) {
            const int dr_i = rows[k].row;
            if (dr_i < 0 || dr_i >= R) {
                refuse("device row " + std::to_string(dr_i) + " outside [0, " + std::to_string(R) + ")");
            }
            if (dr_i != static_cast<int>(k)) {
                contiguous_rows = false;
            }
            const auto dr = static_cast<std::size_t>(dr_i);
            if (used_row[dr]) {
                refuse("duplicate device row " + std::to_string(dr_i));
            }
            used_row[dr] = true;
            const std::int64_t p = rows[k].pos;
            const std::int64_t visible = (p + 1) / kBlock;
            if (visible > kAllVisibleGroups) {
                t.all_visible = false;
            }
            t.positions[dr] = u32(p);
            for (std::int64_t g = 0; g < 2; ++g) {
                t.kv_rows[(static_cast<std::size_t>(g) * n) + dr] = u32(((2 * u + g) * S) + p);
            }
            if (p % kBlock == kTail) {
                const std::int64_t b = p / kBlock;
                for (std::int64_t j = 0; j < kBlock; ++j) {
                    const std::int64_t q = (b * kBlock) + j;
                    t.pool_sources[(4 * dr) + static_cast<std::size_t>(j)] =
                        q < P ? u32(R + (T * u) + (q % T)) : u32(rows[k - static_cast<std::size_t>(p - q)].row);
                }
                t.pool_positions[dr] = u32(b * kBlock);
                t.pooled_rows[dr] = u32(base + b);
            }
            if (p >= tail_from) {
                t.tail_rows[dr] = u32((T * u) + (p % T));
            }
            t.row_kv_len[dr] = u32(base + visible);
            t.windows[2 * dr] = u32(base);
            t.windows[(2 * dr) + 1] = u32(visible);
            t.list_tails[2 * dr] = u32(base + visible);
            t.list_tails[(2 * dr) + 1] = u32((p + 1) % kBlock);
            t.kv_len = std::max(t.kv_len, t.row_kv_len[dr]);
        }
        first = end;
    }
    if (run_count == 1 && contiguous_rows) {
        t.single_session_contiguous = true;
        t.single_session = u32(first_session);
        t.single_start_pos = u32(first_start_pos);
        t.single_valid_rows = u32(static_cast<std::int64_t>(rows.size()));
    }
    t.kv_start = lowest < 0 ? 0 : u32(lowest * quarter);
    return t;
}

QsaTables qsa_tables(const dense::Step& step, int R, int sets, std::int64_t S, int tail_slots) {
    const std::size_t n = step.tokens.size();
    std::vector<QsaRow> rows(n);
    for (std::size_t r = 0; r < n; ++r) {
        rows[r] = QsaRow{
            .row = static_cast<int>(r),
            .session = step.sessions.empty() ? 0 : step.sessions[r],
            .pos = step.positions.empty() ? step.start_pos + static_cast<std::int64_t>(r) : step.positions[r]};
    }
    return qsa_tables_rows(rows, R, sets, S, tail_slots);
}

}  // namespace ttiom::models::qwen4
