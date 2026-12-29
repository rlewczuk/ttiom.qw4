// SPDX-License-Identifier: Apache-2.0

// QSA/STATE's host half: the Backbone layer → QSA index mapping on the real config (real_config.hpp), S, QsaState's
// host bytes form, QSA's step tables (src/model/dense/qsa_tables.hpp) and the test support's
// rope_permutation. Table expectations are written out by hand from QSA/STATE's Spec § Tables (R 32, N 4, S 256:
// set u's K rows start at 2u·256, its pooled rows at u·64, its tail slots at 3u).
// QSA/STAGE's host half: the stage's open refusals (check_qsa_args) and the golden-picks conversion (qsa_picks.hpp)
// on hand-written rows (suite host), and on golden s1 rows (suite host_golden, needs TTIOM_DATA_DIR).

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model/dense/args.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "qsa_picks.hpp"
#include "qsa_topk_ref.hpp"
#include "real_config.hpp"
#include "rope_permutation.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace dense = ttiom::dense;
using ttiom::ops::skip_row;

constexpr int kR = 32, kSets = 4;
constexpr std::int64_t kS = 256;
constexpr std::uint32_t kSkip = skip_row;

const q::Qwen4Args& args() {
    static const q::Qwen4Args a = q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

// A step of these rows (Session, position), Decode with per-row fields.
struct StepOf {
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<dense::Mode> modes;

    void add(int set, std::int64_t first, int n) {
        for (int i = 0; i < n; ++i) {
            tokens.push_back(7);
            sessions.push_back(set);
            positions.push_back(first + i);
            modes.push_back(dense::Mode::Decode);
        }
    }
    dense::Step step() const {
        return {
            .mode = dense::Mode::Decode,
            .tokens = tokens,
            .start_pos = positions.empty() ? 0 : positions.front(),
            .logits = dense::Logits::None,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

// The expected tables, every row padded until set.
struct Want {
    int R;
    q::QsaTables t;

    explicit Want(int rows) : R(rows) {
        const auto n = static_cast<std::size_t>(rows);
        t.positions.assign(n, 0);
        t.kv_rows.assign(2 * n, kSkip);
        t.pool_sources.assign(4 * n, kSkip);
        t.pool_positions.assign(n, 0);
        t.pooled_rows.assign(n, kSkip);
        t.tail_rows.assign(n, kSkip);
        t.row_kv_len.assign(n, 0);
        t.windows.assign(2 * n, 0);
        t.list_tails.assign(2 * n, 0);
    }
    // A valid row: position, K and V targets, row_kv_len, window, list tail; tail target (kSkip: none).
    void row(
        int r,
        std::uint32_t p,
        std::uint32_t k,
        std::uint32_t v,
        std::uint32_t tail,
        std::uint32_t kv_len,
        std::uint32_t window_start,
        std::uint32_t window_len,
        std::uint32_t list_end,
        std::uint32_t list_tc) {
        const auto i = static_cast<std::size_t>(r);
        t.positions[i] = p;
        t.kv_rows[i] = k;
        t.kv_rows[static_cast<std::size_t>(R) + i] = v;
        t.tail_rows[i] = tail;
        t.row_kv_len[i] = kv_len;
        t.windows[2 * i] = window_start;
        t.windows[2 * i + 1] = window_len;
        t.list_tails[2 * i] = list_end;
        t.list_tails[2 * i + 1] = list_tc;
    }
    // A row closing a block: the 4 sources, the RoPE position, the pooled target.
    void pool(int r, std::vector<std::uint32_t> sources, std::uint32_t position, std::uint32_t target) {
        const auto i = static_cast<std::size_t>(r);
        for (std::size_t j = 0; j < 4; ++j) {
            t.pool_sources[4 * i + j] = sources[j];
        }
        t.pool_positions[i] = position;
        t.pooled_rows[i] = target;
    }
};

void check_field(const char* name, const std::vector<std::uint32_t>& got, const std::vector<std::uint32_t>& want) {
    CAPTURE(name);
    REQUIRE(got.size() == want.size());
    int wrong = 0;
    for (std::size_t i = 0; i < got.size() && wrong < 8; ++i) {
        if (got[i] != want[i]) {
            CAPTURE(i);
            CHECK(got[i] == want[i]);
            ++wrong;
        }
    }
    CHECK(wrong == 0);
}

void check_tables(const q::QsaTables& got, const Want& want, std::uint32_t kv_len, std::uint32_t kv_start) {
    check_field("positions", got.positions, want.t.positions);
    check_field("kv_rows", got.kv_rows, want.t.kv_rows);
    check_field("pool_sources", got.pool_sources, want.t.pool_sources);
    check_field("pool_positions", got.pool_positions, want.t.pool_positions);
    check_field("pooled_rows", got.pooled_rows, want.t.pooled_rows);
    check_field("tail_rows", got.tail_rows, want.t.tail_rows);
    check_field("row_kv_len", got.row_kv_len, want.t.row_kv_len);
    check_field("windows", got.windows, want.t.windows);
    check_field("list_tails", got.list_tails, want.t.list_tails);
    CHECK(got.kv_len == kv_len);
    CHECK(got.kv_start == kv_start);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qsa_index: rank in qsa_layers; a GDN layer or one outside the stack throws") {
        CHECK(q::kQsaLayers == 10);
        CHECK(q::qsa_index(args(), 3) == 0);
        CHECK(q::qsa_index(args(), 7) == 1);
        CHECK(q::qsa_index(args(), 39) == 9);
        for (const int layer : {0, 38, -1, 40}) {
            CAPTURE(layer);
            CHECK_THROWS_AS((void)q::qsa_index(args(), layer), std::invalid_argument);
        }
    }

    TEST_CASE("qsa_rows: C rounded up to 128") {
        CHECK(q::qsa_rows(4000) == 4096);
        CHECK(q::qsa_rows(128) == 128);
        CHECK(q::qsa_rows(129) == 256);
        CHECK(q::qsa_rows(1) == 128);
        CHECK(q::qsa_rows(131072) == 131072);
        CHECK_THROWS_AS((void)q::qsa_rows(0), std::invalid_argument);
    }

    TEST_CASE("QsaState::bytes_for: 10 · (4·S·256·b + S/4·128·b + T·512), no N") {
        CHECK(q::QsaState::bytes_for({131072, {ttnn::DataType::BFLOAT8_B, 2}}) == 1'470'648'320U);
        CHECK(q::QsaState::bytes_for({131072, {ttnn::DataType::BFLOAT16, 3}}) == 2'768'261'120U);
        // C = 4,000: S = 4,096 → 10 · (4,096 · 1,122 + 2,048) bfp8_b, 10 · (4,096 · 2,112 + 2,048) bf16.
        CHECK(q::QsaState::bytes_for({4000, {ttnn::DataType::BFLOAT8_B, 2}}) == 45'977'600U);
        CHECK(q::QsaState::bytes_for({4000, {ttnn::DataType::BFLOAT16, 3}}) == 86'528'000U);
        CHECK(q::QsaState::bytes_for({4000, {ttnn::DataType::BFLOAT8_B, 2}, 8}) == 45'998'080U);
    }

    TEST_CASE("qsa_tail_slots: next_pow2(max(4, verify_rows + 3))") {
        CHECK(q::qsa_tail_slots(0) == 4);
        CHECK(q::qsa_tail_slots(2) == 8);
        CHECK(q::qsa_tail_slots(4) == 8);
        CHECK(q::qsa_tail_slots(5) == 8);
        CHECK(q::qsa_tail_slots(6) == 16);
        CHECK(q::qsa_tail_slots(16) == 32);
        CHECK(q::qsa_tail_slots(32) == 64);
        CHECK_THROWS_AS((void)q::qsa_tail_slots(-1), std::invalid_argument);
        CHECK_THROWS_AS((void)q::qsa_tail_slots(1), std::invalid_argument);
        CHECK_THROWS_AS((void)q::qsa_tail_slots(33), std::invalid_argument);
    }

    TEST_CASE("QsaState::bytes_for: with the Drafter's layer, 11/10 of the 10-layer value") {
        constexpr q::KvFormat kBfp8{ttnn::DataType::BFLOAT8_B, 2}, kBf16{ttnn::DataType::BFLOAT16, 3};
        CHECK(q::QsaState::bytes_for({.context_length = 131072, .format = kBfp8, .drafter = true}) == 1'617'713'152U);
        CHECK(q::QsaState::bytes_for({.context_length = 131072, .format = kBf16, .drafter = true}) == 3'045'087'232U);
        CHECK(q::QsaState::bytes_for({.context_length = 4000, .format = kBfp8, .drafter = true}) == 50'575'360U);
        CHECK(q::QsaState::bytes_for({.context_length = 4000, .format = kBfp8, .drafter = false}) == 45'977'600U);
    }

    TEST_CASE("qsa_tables: decode rows at sets 0 and 3, P mod 4 = 0 … 3") {
        // One row each at set 0 (K rows 0 + p, V 256 + p) and set 3 (K 1,536 + p, V 1,792 + p; pooled from 192,
        // tails at 12 = 4·3).
        SUBCASE("P = 4: the block's first row; tail slot 0") {
            StepOf s;
            s.add(0, 4, 1);
            s.add(3, 4, 1);
            Want w(kR);
            w.row(0, 4, 4, 260, 0, 1, 0, 1, 1, 1);
            w.row(1, 4, 1540, 1796, 12, 193, 192, 1, 193, 1);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 193, 0);
        }
        SUBCASE("P = 5: tail slot 1") {
            StepOf s;
            s.add(0, 5, 1);
            s.add(3, 5, 1);
            Want w(kR);
            w.row(0, 5, 5, 261, 1, 1, 0, 1, 1, 2);
            w.row(1, 5, 1541, 1797, 13, 193, 192, 1, 193, 2);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 193, 0);
        }
        SUBCASE("P = 6: tail slot 2") {
            StepOf s;
            s.add(0, 6, 1);
            s.add(3, 6, 1);
            Want w(kR);
            w.row(0, 6, 6, 262, 2, 1, 0, 1, 1, 3);
            w.row(1, 6, 1542, 1798, 14, 193, 192, 1, 193, 3);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 193, 0);
        }
        SUBCASE("P = 7: closes block 1 from tail slots 0..2 and the row; writes ring slot 3") {
            StepOf s;
            s.add(0, 7, 1);
            s.add(3, 7, 1);
            Want w(kR);
            w.row(0, 7, 7, 263, 3, 2, 0, 2, 2, 0);
            w.pool(0, {32, 33, 34, 0}, 4, 1);
            w.row(1, 7, 1543, 1799, 15, 194, 192, 2, 194, 0);
            w.pool(1, {44, 45, 46, 1}, 4, 193);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 194, 0);
        }
    }

    TEST_CASE("qsa_tables: Rows32, one set's 32 rows from P = 66") {
        // Set 3, positions 66 … 97: K 1,602 + r, V 1,858 + r; blocks 16 … 23 close at rows 1, 5, …, 29.
        StepOf s;
        s.add(3, 66, 32);
        Want w(kR);
        for (int r = 0; r < 32; ++r) {
            const auto p = static_cast<std::uint32_t>(66 + r);
            const std::uint32_t tail = p >= 94 ? 12 + (p % 4) : kSkip;  // P_end 98, T = 4: 94..97
            w.row(
                r,
                p,
                1602 + p - 66,
                1858 + p - 66,
                tail,
                192 + (p + 1) / 4,
                192,
                (p + 1) / 4,
                192 + (p + 1) / 4,
                (p + 1) % 4);
        }
        w.pool(1, {44, 45, 0, 1}, 64, 208);  // block 16: positions 64, 65 from tail slots 0, 1; 66, 67 rows 0, 1
        for (int b = 17; b <= 23; ++b) {
            const auto r = static_cast<std::uint32_t>(4 * b + 3 - 66);
            w.pool(
                static_cast<int>(r),
                {r - 3, r - 2, r - 1, r},
                static_cast<std::uint32_t>(4 * b),
                static_cast<std::uint32_t>(192 + b));
        }
        CHECK(w.t.tail_rows[30] == 12);
        CHECK(w.t.tail_rows[31] == 13);
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 216, 192);
    }

    TEST_CASE("qsa_tables: 8 rows of set 3 from P = 7 (mod 3) and from P = 8 (mod 0)") {
        // Set 3: K 1,536 + p, V 1,792 + p, pooled from 192, tail slots 12 … 15 (sources R + 12 … R + 15 = 44 … 47).
        SUBCASE("P = 7: block 1 from tail slots 0..2 and row 0, block 2 from rows 1 … 4; tails 11..14") {
            StepOf s;
            s.add(3, 7, 8);
            Want w(kR);
            w.row(0, 7, 1543, 1799, kSkip, 194, 192, 2, 194, 0);
            w.row(1, 8, 1544, 1800, kSkip, 194, 192, 2, 194, 1);
            w.row(2, 9, 1545, 1801, kSkip, 194, 192, 2, 194, 2);
            w.row(3, 10, 1546, 1802, kSkip, 194, 192, 2, 194, 3);
            w.row(4, 11, 1547, 1803, 15, 195, 192, 3, 195, 0);
            w.row(5, 12, 1548, 1804, 12, 195, 192, 3, 195, 1);
            w.row(6, 13, 1549, 1805, 13, 195, 192, 3, 195, 2);
            w.row(7, 14, 1550, 1806, 14, 195, 192, 3, 195, 3);
            w.pool(0, {44, 45, 46, 0}, 4, 193);
            w.pool(4, {1, 2, 3, 4}, 8, 194);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 195, 192);
        }
        SUBCASE("P = 8: no tail sources, blocks 2 and 3 from rows; tails 12..15") {
            StepOf s;
            s.add(3, 8, 8);
            Want w(kR);
            w.row(0, 8, 1544, 1800, kSkip, 194, 192, 2, 194, 1);
            w.row(1, 9, 1545, 1801, kSkip, 194, 192, 2, 194, 2);
            w.row(2, 10, 1546, 1802, kSkip, 194, 192, 2, 194, 3);
            w.row(3, 11, 1547, 1803, kSkip, 195, 192, 3, 195, 0);
            w.row(4, 12, 1548, 1804, 12, 195, 192, 3, 195, 1);
            w.row(5, 13, 1549, 1805, 13, 195, 192, 3, 195, 2);
            w.row(6, 14, 1550, 1806, 14, 195, 192, 3, 195, 3);
            w.row(7, 15, 1551, 1807, 15, 196, 192, 4, 196, 0);
            w.pool(3, {0, 1, 2, 3}, 8, 194);
            w.pool(7, {4, 5, 6, 7}, 12, 195);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 196, 192);
        }
    }

    TEST_CASE("qsa_tables: a chunk at R 512 from P = 5, 96 valid rows (v1 fields), padding after") {
        std::vector<std::int32_t> tokens(96, 7);
        const dense::Step step{
            .mode = dense::Mode::Prefill, .tokens = tokens, .start_pos = 5, .logits = dense::Logits::None};
        Want w(512);
        for (int r = 0; r < 96; ++r) {
            const auto p = static_cast<std::uint32_t>(5 + r);
            const std::uint32_t tail = p >= 97 ? p % 4 : kSkip;  // P_end 101, T = 4: 97..100
            w.row(r, p, p, 256 + p, tail, (p + 1) / 4, 0, (p + 1) / 4, (p + 1) / 4, (p + 1) % 4);
        }
        w.pool(2, {512, 0, 1, 2}, 4, 1);  // block 1: position 4 from tail slot 0 (source R + 0)
        for (std::uint32_t b = 2; b <= 24; ++b) {
            const std::uint32_t r = 4 * b + 3 - 5;
            w.pool(static_cast<int>(r), {r - 3, r - 2, r - 1, r}, 4 * b, b);
        }
        CHECK(w.t.tail_rows[95] == 0);
        check_tables(q::qsa_tables(step, 512, kSets, kS), w, 25, 0);
    }

    TEST_CASE("qsa_tables: Score16, 16 rows of set 1 from P = 61 beside decode rows of sets 0 and 3") {
        StepOf s;
        s.add(1, 61, 16);  // rows 0 … 15, positions 61 … 76: K 512 + p, V 768 + p, pooled from 64, tails at 4
        s.add(0, 10, 1);   // row 16
        s.add(3, 200, 1);  // row 17
        Want w(kR);
        for (int r = 0; r < 16; ++r) {
            const auto p = static_cast<std::uint32_t>(61 + r);
            const std::uint32_t tail = p >= 73 ? 4 + (p % 4) : kSkip;  // P_end 77, T = 4: 73..76
            w.row(r, p, 512 + p, 768 + p, tail, 64 + (p + 1) / 4, 64, (p + 1) / 4, 64 + (p + 1) / 4, (p + 1) % 4);
        }
        w.pool(2, {36, 0, 1, 2}, 60, 79);  // block 15: position 60 from set 1's tail slot 0 (32 + 4)
        w.pool(6, {3, 4, 5, 6}, 64, 80);
        w.pool(10, {7, 8, 9, 10}, 68, 81);
        w.pool(14, {11, 12, 13, 14}, 72, 82);
        w.row(16, 10, 10, 266, 2, 2, 0, 2, 2, 3);
        w.row(17, 200, 1736, 1992, 12, 242, 192, 50, 242, 1);
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 3 * 64 + 50, 0);
    }

    TEST_CASE("qsa_tables: a call completing no block, 2 rows of set 2 from P = 1") {
        StepOf s;
        s.add(2, 1, 2);
        Want w(kR);
        w.row(0, 1, 1025, 1281, 9, 128, 128, 0, 128, 2);
        w.row(1, 2, 1026, 1282, 10, 128, 128, 0, 128, 3);
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 128, 128);
    }

    TEST_CASE("qsa_tables: ring T = 8 preserves p0 = 4, k = 3, rows = 2 across partial commit") {
        // Window 1: positions 4, 5, 6, 7 (set 1 -> ring slots 8..15); writes slots 12, 13, 14, 15.
        StepOf w1;
        w1.add(1, 4, 4);
        const q::QsaTables t1 = q::qsa_tables(w1.step(), kR, kSets, kS, 8);
        CHECK(t1.tail_rows[0] == 12);
        CHECK(t1.tail_rows[1] == 13);
        CHECK(t1.tail_rows[2] == 14);
        CHECK(t1.tail_rows[3] == 15);
        // After commit rows = 2, P' = 6. Window 2: positions 6, 7, 8, 9; row 1 (p = 7) closes block 1 reading
        // positions 4, 5 from ring slots 12, 13 (sources R + 12 = 44, R + 13 = 45) and 6, 7 from rows 0, 1.
        StepOf w2;
        w2.add(1, 6, 4);
        const q::QsaTables t2 = q::qsa_tables(w2.step(), kR, kSets, kS, 8);
        CHECK(t2.pool_sources[4] == 44);
        CHECK(t2.pool_sources[5] == 45);
        CHECK(t2.pool_sources[6] == 0);
        CHECK(t2.pool_sources[7] == 1);
        CHECK(t2.tail_rows[0] == 14);
        CHECK(t2.tail_rows[1] == 15);
        CHECK(t2.tail_rows[2] == 8);
        CHECK(t2.tail_rows[3] == 9);
    }

    TEST_CASE("qsa_tables: an empty step is all padding, kv_len 1, kv_start 0") {
        StepOf s;
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), Want(kR), 1, 0);
    }

    TEST_CASE("qsa_tables_rows: sparse device rows map pool_sources and kv_rows to their device row") {
        const std::vector<q::QsaRow> rows{
            {.row = 4, .session = 1, .pos = 2}, {.row = 5, .session = 1, .pos = 3}, {.row = 9, .session = 3, .pos = 7}};
        const q::QsaTables t = q::qsa_tables_rows(rows, kR, kSets, kS, 4);
        CHECK(t.kv_start == 64);
        CHECK(t.kv_len == 3 * 64 + 2);
        // Inactive row 0 is padding.
        CHECK(t.kv_rows[0] == ttiom::ops::skip_row);
        CHECK(t.tail_rows[0] == ttiom::ops::skip_row);
        // Session 1 row 5 (pos 3) closes block 0 using tails 0,1 and sparse rows 4,5.
        CHECK(t.positions[4] == 2);
        CHECK(t.positions[5] == 3);
        CHECK(t.pooled_rows[5] == 64);
        CHECK(t.pool_sources[5 * 4 + 0] == kR + 4 * 1 + 0);
        CHECK(t.pool_sources[5 * 4 + 1] == kR + 4 * 1 + 1);
        CHECK(t.pool_sources[5 * 4 + 2] == 4);
        CHECK(t.pool_sources[5 * 4 + 3] == 5);
        // Session 3 row 9 (pos 7) closes block 1 using tails 0,1,2 and sparse row 9.
        CHECK(t.pooled_rows[9] == 3 * 64 + 1);
        CHECK(t.pool_sources[9 * 4 + 3] == 9);
        CHECK(t.list_tails[9 * 2 + 0] == 3 * 64 + 2);
        CHECK(t.list_tails[9 * 2 + 1] == 0);
        // Refuses duplicate or out-of-range device rows.
        const std::vector<q::QsaRow> dup{{.row = 4, .session = 0, .pos = 0}, {.row = 4, .session = 0, .pos = 1}};
        CHECK_THROWS_AS((void)q::qsa_tables_rows(dup, kR, kSets, kS, 4), std::invalid_argument);
        const std::vector<q::QsaRow> oob{{.row = kR, .session = 0, .pos = 0}};
        CHECK_THROWS_AS((void)q::qsa_tables_rows(oob, kR, kSets, kS, 4), std::invalid_argument);
    }

    TEST_CASE("qsa_tables: refusals") {
        const auto refused = [](const StepOf& s, int R = kR, std::int64_t S = kS) {
            CHECK_THROWS_AS((void)q::qsa_tables(s.step(), R, kSets, S), std::invalid_argument);
        };
        SUBCASE("set 4") {
            StepOf s;
            s.add(4, 0, 1);
            refused(s);
        }
        SUBCASE("set -1") {
            StepOf s;
            s.add(-1, 0, 1);
            refused(s);
        }
        SUBCASE("a set's rows split by another set's row") {
            StepOf s;
            s.add(1, 5, 1);
            s.add(2, 5, 1);
            s.add(1, 6, 1);
            refused(s);
        }
        SUBCASE("positions 5, 7 of one set") {
            StepOf s;
            s.add(1, 5, 1);
            s.add(1, 7, 1);
            refused(s);
        }
        SUBCASE("p = S") {
            StepOf s;
            s.add(0, kS - 1, 2);
            refused(s);
        }
        SUBCASE("p < 0") {
            StepOf s;
            s.add(0, -1, 1);
            refused(s);
        }
        SUBCASE("rows > R") {
            StepOf s;
            s.add(0, 0, kR + 1);
            refused(s);
        }
        SUBCASE("S = 200") {
            StepOf s;
            s.add(0, 0, 1);
            refused(s, kR, 200);
        }
    }

    // Expected values from python/src/ttiom/convert/stored.py's rope_permutation (QWEN-PACKS, at 229e8379),
    // generated 2026-12-09 with `uv run --project python python -c 'from ttiom.convert.stored import …'`.
    TEST_CASE("rope_permutation: equals stored.py's; apply then inverse is the identity; refusals") {
        namespace t = ttiom::test::qwen4;
        CHECK(t::rope_permutation(4, 2) == std::vector<int>{2, 3, 0, 1});
        CHECK(t::rope_permutation(6, 4) == std::vector<int>{4, 5, 0, 2, 1, 3});
        CHECK(t::rope_permutation(8, 8) == std::vector<int>{0, 4, 1, 5, 2, 6, 3, 7});
        const std::vector<int> p128 = t::rope_permutation(128, 64);
        REQUIRE(p128.size() == 128);
        CHECK(p128[0] == 64);
        CHECK(p128[63] == 127);
        CHECK(p128[64] == 0);
        CHECK(p128[65] == 32);
        CHECK(p128[127] == 63);
        const std::vector<int> p256 = t::rope_permutation(256, 64);
        REQUIRE(p256.size() == 256);
        CHECK(p256[0] == 64);
        CHECK(p256[191] == 255);
        CHECK(p256[192] == 0);
        CHECK(p256[193] == 32);
        CHECK(p256[255] == 63);

        std::mt19937 gen(3);
        std::uniform_real_distribution<float> dist(-1, 1);
        std::vector<float> rows(2 * 256);
        for (float& x : rows) {
            x = dist(gen);
        }
        std::vector<float> moved = rows;
        t::permute_rows(moved, 256, 64);
        CHECK(moved[0] == rows[64]);
        CHECK(moved[256 + 193] == rows[256 + 32]);
        CHECK(moved != rows);
        t::unpermute_rows(moved, 256, 64);
        CHECK(moved == rows);

        CHECK_THROWS_AS((void)t::rope_permutation(3, 1), std::invalid_argument);
        CHECK_THROWS_AS((void)t::rope_permutation(4, 6), std::invalid_argument);
        CHECK_THROWS_AS((void)t::rope_permutation(4, 0), std::invalid_argument);
        std::vector<float> ragged(300);
        CHECK_THROWS_AS(t::permute_rows(ragged, 256, 64), std::invalid_argument);
    }

    TEST_CASE("check_qsa_args: the real config opens; each of the ten values changed is refused, naming it") {
        CHECK_NOTHROW(q::check_qsa_args(args()));
        const std::vector<std::pair<std::string, std::function<void(q::Qwen4Args&)>>> changes = {
            {"num_attention_heads 8", [](q::Qwen4Args& a) { a.num_attention_heads = 8; }},
            {"num_key_value_heads 4", [](q::Qwen4Args& a) { a.num_key_value_heads = 4; }},
            {"head_dim 128", [](q::Qwen4Args& a) { a.head_dim = 128; }},
            {"indexer_n_heads 8", [](q::Qwen4Args& a) { a.indexer_n_heads = 8; }},
            {"indexer_kv_heads 2", [](q::Qwen4Args& a) { a.indexer_kv_heads = 2; }},
            {"indexer_head_dim 64", [](q::Qwen4Args& a) { a.indexer_head_dim = 64; }},
            {"indexer_compress_ratio 8", [](q::Qwen4Args& a) { a.indexer_compress_ratio = 8; }},
            {"indexer_budget 1024", [](q::Qwen4Args& a) { a.indexer_budget = 1024; }},
            {"partial_rotary_factor 256·0.5 = 128", [](q::Qwen4Args& a) { a.partial_rotary_factor = 0.5; }},
            {"output_gate_type swish", [](q::Qwen4Args& a) { a.output_gate_type = "swish"; }},
        };
        for (const auto& [want, change] : changes) {
            CAPTURE(want);
            q::Qwen4Args a = args();
            change(a);
            std::string what;
            try {
                q::check_qsa_args(a);
            } catch (const std::invalid_argument& e) {
                what = e.what();
            }
            CAPTURE(what);
            CHECK(what.find(want) != std::string::npos);
        }
    }

    TEST_CASE("qsa_score_rows: the largest multiple of 32 dividing R in 64 MiB of [B, T] bf16; refusals") {
        constexpr std::uint64_t S = 131072;
        const auto T = [&](std::uint64_t N) { return (N * S / 4) + 32; };  // QsaState's pooled rows
        CHECK(q::qsa_score_rows(512, T(1)) == 512);                        // 33.6 MB
        CHECK(q::qsa_score_rows(512, T(2)) == 256);                        // 512 rows: 67,141,632 B > 64 MiB
        CHECK(q::qsa_score_rows(32, T(2)) == 32);
        CHECK(q::qsa_score_rows(512, T(4)) == 128);
        CHECK(q::qsa_score_rows(96, T(2)) == 96);  // 96 · 65,568 · 2 fits
        CHECK(q::qsa_score_rows(480, T(2)) == 480);
        CHECK(q::qsa_score_rows(512, 65536) == 512);  // exactly 64 MiB fits
        CHECK(q::qsa_score_rows(512, 65537) == 256);
        CHECK(q::qsa_score_rows(160, 2'000'000) == 32);  // none fits (128 MB at 32): 32 rows still
        for (const auto& [R, t] : {std::pair<std::uint32_t, std::uint64_t>{0, 32}, {48, 32}, {512, 0}}) {
            CAPTURE(R);
            CHECK_THROWS_AS(q::qsa_score_rows(R, t), std::invalid_argument);
        }
    }

    TEST_CASE("qsa_fused_gather_enabled: activates only for Backbone BFP8_b fp32 decode with qsa_fused") {
        constexpr auto kBfp8 = ttnn::DataType::BFLOAT8_B;
        constexpr auto kBf16 = ttnn::DataType::BFLOAT16;
        constexpr auto kF32 = ttnn::DataType::FLOAT32;

        CHECK(q::qsa_fused_gather_enabled(32, false, false, true, true, true, kBfp8));
        // Each single guard flipped off disables fused 4D.
        CHECK_FALSE(q::qsa_fused_gather_enabled(512, false, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(64, false, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(0, false, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, true, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, false, true, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, false, false, false, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, false, false, true, false, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, false, false, true, true, false, kBfp8));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, false, false, true, true, true, kBf16));
        CHECK_FALSE(q::qsa_fused_gather_enabled(32, false, false, true, true, true, kF32));
    }

    TEST_CASE("qsa_fused_select_enabled: activates only for Backbone BFP8_b fp32 decode with qsa_fused") {
        constexpr auto kBfp8 = ttnn::DataType::BFLOAT8_B;
        constexpr auto kBf16 = ttnn::DataType::BFLOAT16;
        constexpr auto kF32 = ttnn::DataType::FLOAT32;

        CHECK(q::qsa_fused_select_enabled(32, false, false, true, true, true, kBfp8));
        // Each single guard flipped off disables fused 4C.
        CHECK_FALSE(q::qsa_fused_select_enabled(512, false, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(64, false, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(0, false, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, true, false, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, false, true, true, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, false, false, false, true, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, false, false, true, false, true, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, false, false, true, true, false, kBfp8));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, false, false, true, true, true, kBf16));
        CHECK_FALSE(q::qsa_fused_select_enabled(32, false, false, true, true, true, kF32));
    }

    TEST_CASE("qsa_tables & qsa_effective_kv_len: all_visible boundary at 2,051 vs 2,052, mixed batch, probing") {
        constexpr std::int64_t kLongS = 4096;

        // Empty step: no valid rows, all_visible true, kv_len 1; effective kv_len 0 only when fused & !probing.
        {
            StepOf empty;
            const q::QsaTables t = q::qsa_tables(empty.step(), kR, kSets, kLongS);
            CHECK_FALSE(t.has_valid_rows);
            CHECK(t.all_visible);
            CHECK(t.kv_len == 1U);
            CHECK(q::qsa_effective_kv_len(t, false, false) == 1U);
            CHECK(q::qsa_effective_kv_len(t, false, true) == 1U);
            CHECK(q::qsa_effective_kv_len(t, true, false) == 0U);
            CHECK(q::qsa_effective_kv_len(t, true, true) == 1U);
        }

        // p = 2,050 (2,051 visible positions, visible_groups = 512): all_visible true.
        {
            StepOf s;
            s.add(0, 2050, 1);
            const q::QsaTables t = q::qsa_tables(s.step(), kR, kSets, kLongS);
            CHECK(t.has_valid_rows);
            CHECK(t.all_visible);
            CHECK(t.windows[1] == 512U);
            CHECK(t.kv_len == 512U);
            CHECK(q::qsa_effective_kv_len(t, false, false) == 512U);
            CHECK(q::qsa_effective_kv_len(t, false, true) == 512U);
            CHECK(q::qsa_effective_kv_len(t, true, false) == 0U);
            CHECK(q::qsa_effective_kv_len(t, true, true) == 512U);
        }

        // p = 2,051 (2,052 visible positions, visible_groups = 513): all_visible false.
        {
            StepOf s;
            s.add(0, 2051, 1);
            const q::QsaTables t = q::qsa_tables(s.step(), kR, kSets, kLongS);
            CHECK(t.has_valid_rows);
            CHECK_FALSE(t.all_visible);
            CHECK(t.windows[1] == 513U);
            CHECK(t.kv_len == 513U);
            CHECK(q::qsa_effective_kv_len(t, false, false) == 513U);
            CHECK(q::qsa_effective_kv_len(t, false, true) == 513U);
            CHECK(q::qsa_effective_kv_len(t, true, false) == 513U);
            CHECK(q::qsa_effective_kv_len(t, true, true) == 513U);
        }

        // Mixed-session batch both <= 2,050: all_visible true.
        {
            StepOf s;
            s.add(0, 100, 1);
            s.add(1, 2050, 1);
            const q::QsaTables t = q::qsa_tables(s.step(), kR, kSets, kLongS);
            CHECK(t.has_valid_rows);
            CHECK(t.all_visible);
            CHECK(t.kv_len == 1024U + 512U);
            CHECK(q::qsa_effective_kv_len(t, true, false) == 0U);
            CHECK(q::qsa_effective_kv_len(t, true, true) == 1024U + 512U);
            CHECK(q::qsa_effective_kv_len(t, false, false) == 1024U + 512U);
        }

        // Mixed-session batch straddling 2,052 (Session 0 at 2,050, Session 1 at 2,051): all_visible false.
        {
            StepOf s;
            s.add(0, 2050, 1);
            s.add(1, 2051, 1);
            const q::QsaTables t = q::qsa_tables(s.step(), kR, kSets, kLongS);
            CHECK(t.has_valid_rows);
            CHECK_FALSE(t.all_visible);
            CHECK(t.kv_len == 1024U + 513U);
            CHECK(q::qsa_effective_kv_len(t, true, false) == 1024U + 513U);
            CHECK(q::qsa_effective_kv_len(t, true, true) == 1024U + 513U);
            CHECK(q::qsa_effective_kv_len(t, false, false) == 1024U + 513U);
        }

        // Sparse qsa_tables_rows straddling 2,052.
        {
            const std::vector<q::QsaRow> rows{
                {.row = 2, .session = 0, .pos = 2050}, {.row = 7, .session = 2, .pos = 2051}};
            const q::QsaTables t = q::qsa_tables_rows(rows, kR, kSets, kLongS, 4);
            CHECK(t.has_valid_rows);
            CHECK_FALSE(t.all_visible);
            CHECK(q::qsa_effective_kv_len(t, true, false) == 2048U + 513U);
        }
    }

    TEST_CASE("qsa_prefill_flash_enabled: single-session contiguous P+n <= 2048 with P % 32 == 0 and R > 32") {
        constexpr std::int64_t kLongS = 4096;
        constexpr std::uint32_t kChunkR = 2048;

        const auto make_chunk = [&](int set, std::int64_t start_pos, int n) {
            StepOf s;
            s.add(set, start_pos, n);
            return q::qsa_tables(s.step(), static_cast<int>(kChunkR), kSets, kLongS);
        };

        // Full P = 0, n = 2048 chunk: enabled, and each single guard flipped off disables it.
        {
            const q::QsaTables t = make_chunk(0, 0, 2048);
            CHECK(t.single_session_contiguous);
            CHECK(t.single_session == 0U);
            CHECK(t.single_start_pos == 0U);
            CHECK(t.single_valid_rows == 2048U);
            CHECK(t.all_visible);
            CHECK(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
            CHECK_FALSE(q::qsa_prefill_flash_enabled(32, false, false, t, false));
            CHECK_FALSE(q::qsa_prefill_flash_enabled(0, false, false, t, false));
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, true, false, t, false));
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, true, t, false));
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, true));
        }

        // Partial P = 0, n = 700 (n < R) on non-zero session: enabled.
        {
            const q::QsaTables t = make_chunk(2, 0, 700);
            CHECK(t.single_session_contiguous);
            CHECK(t.single_session == 2U);
            CHECK(t.single_start_pos == 0U);
            CHECK(t.single_valid_rows == 700U);
            CHECK(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
        }

        // Non-zero tile-aligned P: P = 512, n = 512 (P + n = 1024) and P = 1024, n = 1024 (P + n = 2048).
        {
            const q::QsaTables t1 = make_chunk(1, 512, 512);
            CHECK(t1.single_session_contiguous);
            CHECK(t1.single_session == 1U);
            CHECK(t1.single_start_pos == 512U);
            CHECK(t1.single_valid_rows == 512U);
            CHECK(q::qsa_prefill_flash_enabled(kChunkR, false, false, t1, false));

            const q::QsaTables t2 = make_chunk(0, 1024, 1024);
            CHECK(q::qsa_prefill_flash_enabled(kChunkR, false, false, t2, false));
        }

        // Boundary P + n == 2049 (even when all_visible is still true at p = 2048): disabled.
        {
            const q::QsaTables t = make_chunk(0, 1024, 1025);
            CHECK(t.single_session_contiguous);
            CHECK(t.all_visible);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
        }

        // Boundary P = 2048, n = 64: disabled.
        {
            const q::QsaTables t = make_chunk(0, 2048, 64);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
        }

        // Non-tile-aligned P (P % 32 != 0): disabled.
        {
            const q::QsaTables t = make_chunk(0, 16, 64);
            CHECK(t.single_session_contiguous);
            CHECK(t.single_start_pos == 16U);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
        }

        // Empty step: disabled.
        {
            StepOf empty;
            const q::QsaTables t = q::qsa_tables(empty.step(), static_cast<int>(kChunkR), kSets, kLongS);
            CHECK_FALSE(t.single_session_contiguous);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
        }

        // Multi-session step: disabled.
        {
            StepOf multi;
            multi.add(0, 0, 32);
            multi.add(1, 0, 32);
            const q::QsaTables t = q::qsa_tables(multi.step(), static_cast<int>(kChunkR), kSets, kLongS);
            CHECK_FALSE(t.single_session_contiguous);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t, false));
        }

        // Sparse non-contiguous device rows (single session, but row != 0..n-1): disabled.
        {
            const std::vector<q::QsaRow> shifted{
                {.row = 1, .session = 0, .pos = 0}, {.row = 2, .session = 0, .pos = 1}};
            const q::QsaTables t_shifted = q::qsa_tables_rows(shifted, static_cast<int>(kChunkR), kSets, kLongS, 4);
            CHECK_FALSE(t_shifted.single_session_contiguous);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t_shifted, false));

            const std::vector<q::QsaRow> swapped{
                {.row = 1, .session = 0, .pos = 0}, {.row = 0, .session = 0, .pos = 1}};
            const q::QsaTables t_swapped = q::qsa_tables_rows(swapped, static_cast<int>(kChunkR), kSets, kLongS, 4);
            CHECK_FALSE(t_swapped.single_session_contiguous);
            CHECK_FALSE(q::qsa_prefill_flash_enabled(kChunkR, false, false, t_swapped, false));
        }

        // QsaSelectDispatchStats carries flash_prefill_steps initialized to 0.
        {
            const q::QsaSelectDispatchStats stats{};
            CHECK(stats.flash_prefill_steps == 0U);
        }
    }

    TEST_CASE("golden_block_picks: blocks in golden's order + base, then -1; refusals") {
        namespace t = ttiom::test::qwen4;
        const auto row_of = [](const std::vector<std::int64_t>& blocks, std::vector<std::int64_t> tail) {
            std::vector<std::int64_t> row(t::kBudget + 3, -1);
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                for (std::int64_t j = 0; j < t::kBlock; ++j) {
                    row[(i * t::kBlock) + static_cast<std::size_t>(j)] = (blocks[i] * t::kBlock) + j;
                }
            }
            std::copy(tail.begin(), tail.end(), row.begin() + t::kBudget);
            return row;
        };
        const auto expect = [](std::vector<std::int32_t> head) {
            head.resize(static_cast<std::size_t>(t::kQsaPicks), -1);
            return head;
        };
        // An s1-like row at p = 26: every complete block 0 … 5, shuffled, and 3 tail entries.
        const std::vector<std::int64_t> s1 = row_of({0, 5, 2, 3, 1, 4}, {24, 25, 26});
        CHECK(t::golden_block_picks(s1, 0) == expect({0, 5, 2, 3, 1, 4}));
        CHECK(t::golden_block_picks(s1, 2 * 4096) == expect({8192, 8197, 8194, 8195, 8193, 8196}));
        // A sparse row of 512 blocks: every third block from 7, reversed; no −1 left among the picks.
        std::vector<std::int64_t> sparse;
        for (std::int64_t k = 511; k >= 0; --k) {
            sparse.push_back(7 + (3 * k));
        }
        const std::vector<std::int32_t> got = t::golden_block_picks(row_of(sparse, {-1, -1, -1}), 32768);
        REQUIRE(got.size() == static_cast<std::size_t>(t::kQsaPicks));
        CHECK(got.front() == 32768 + 7 + (3 * 511));
        CHECK(got.back() == 32768 + 7);
        CHECK(std::is_sorted(got.rbegin(), got.rend()));
        // No block: all −1.
        CHECK(t::golden_block_picks(row_of({}, {0, 1, -1}), 4) == expect({}));

        std::vector<std::int64_t> bad = s1;
        bad[5] = 22;  // the run 20, 22, …
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);
        bad = s1;
        bad[4] = 21;  // a run from 21
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);
        bad = row_of({0, 0}, {});
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);  // block 0 twice
        bad = row_of({0, 1}, {});
        std::fill(bad.begin(), bad.begin() + 4, -1);  // a block after −1
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)t::golden_block_picks(std::vector<std::int64_t>(t::kBudget, -1), 0), std::invalid_argument);
    }

    TEST_CASE("qsa_topk_ref: BF16 rounding, positive synthetic builders, tie-set invariance, and FP32 mode") {
        namespace t = ttiom::test::qwen4;
        CHECK(t::kTopkSkipRow == ttiom::ops::skip_row);
        CHECK(t::float_to_bf16_bits(1.0F) == 0x3F80U);
        CHECK(t::float_to_bf16_bits(-std::numeric_limits<float>::infinity()) == 0xFF80U);
        CHECK(t::bf16_bits_to_float(0x3F80U) == 1.0F);
        CHECK(std::isinf(t::round_to_bf16(-std::numeric_limits<float>::infinity())));
        CHECK(t::round_to_bf16(-std::numeric_limits<float>::infinity()) < 0.0F);

        for (const t::TopkCase& tc :
             {t::make_topk_tie_case(), t::make_topk_masked_and_sentinel_case(), t::make_topk_exit_3521_case()}) {
            CAPTURE(tc.name);
            REQUIRE(tc.rows > 0);
            REQUIRE(tc.scores.size() == std::size_t{tc.rows} * tc.T);
            REQUIRE(tc.windows.size() == std::size_t{tc.rows} * 2);

            const std::vector<std::uint32_t> desc = t::full_sort_topk(tc, true, t::TopkOrder::DescendingScore);
            const std::vector<std::uint32_t> asc = t::full_sort_topk(tc, true, t::TopkOrder::AscendingId);
            CHECK(t::verify_topk_exact_set(tc, desc, true, t::TopkOrder::Any).ok);
            CHECK(t::verify_topk_exact_set(tc, desc, true, t::TopkOrder::DescendingScore).ok);
            CHECK(t::verify_topk_exact_set(tc, asc, true, t::TopkOrder::Any).ok);
            CHECK(t::verify_topk_exact_set(tc, asc, true, t::TopkOrder::AscendingId).ok);
        }

        // Exit 3,521-group case invariants: T >= 3552, row 0 window (0, 3521), blocks 0..31 and 3,520 highest.
        const t::TopkCase exit_case = t::make_topk_exit_3521_case();
        CHECK(exit_case.T >= 3552U);
        CHECK(exit_case.windows[0] == 0U);
        CHECK(exit_case.windows[1] == 3521U);
        const std::vector<std::uint32_t> exit_picks = t::full_sort_topk(exit_case, true, t::TopkOrder::AscendingId);
        const std::set<std::uint32_t> row0_picks(exit_picks.begin(), exit_picks.begin() + exit_case.k);
        for (std::uint32_t b = 0; b < 32U; ++b) {
            CHECK(row0_picks.contains(b));
        }
        CHECK(row0_picks.contains(3520U));

        // Swapping an alternate equal-cutoff tie ID stays valid under exact tie-set contract.
        std::vector<std::uint32_t> alt_tie = t::full_sort_topk(exit_case, true, t::TopkOrder::DescendingScore);
        const float cutoff = t::round_to_bf16(exit_case.scores[alt_tie[exit_case.k - 1]]);
        std::uint32_t unselected_tie = t::kTopkSkipRow;
        for (std::uint32_t col = 0; col < 3521U; ++col) {
            if (t::round_to_bf16(exit_case.scores[col]) == cutoff && !row0_picks.contains(col)) {
                unselected_tie = col;
                break;
            }
        }
        REQUIRE(unselected_tie != t::kTopkSkipRow);
        alt_tie[exit_case.k - 1] = unselected_tie;
        CHECK(t::verify_topk_exact_set(exit_case, alt_tie, true, t::TopkOrder::DescendingScore).ok);

        // FP32 mode distinguishes values that collapse under BF16 rounding.
        const std::vector<float> fp32_scores{1.0001F, 1.0002F, 1.0003F, 1.0004F};
        const std::vector<std::uint32_t> fp32_win{0U, 4U};
        const std::vector<std::uint32_t> fp32_picks{3U, 2U};
        const std::vector<std::uint32_t> bf16_only_picks{0U, 1U};
        CHECK(t::verify_topk_exact_set(fp32_scores, fp32_win, 1, 4, fp32_picks, 2, false, t::TopkOrder::DescendingScore)
                  .ok);
        CHECK_FALSE(
            t::verify_topk_exact_set(fp32_scores, fp32_win, 1, 4, bf16_only_picks, 2, false, t::TopkOrder::Any).ok);
        CHECK(t::verify_topk_exact_set(fp32_scores, fp32_win, 1, 4, bf16_only_picks, 2, true, t::TopkOrder::Any).ok);
    }

    TEST_CASE("qsa_topk_ref: negative mutation checks catch every contract violation") {
        namespace t = ttiom::test::qwen4;

        // 1. Dropped block 3,520 in the Exit 3,521-group case (both below-cutoff and equal-cutoff tie-count swap).
        {
            const t::TopkCase tc = t::make_topk_exit_3521_case();
            const std::vector<std::uint32_t> base = t::full_sort_topk(tc, true, t::TopkOrder::AscendingId);

            // Replace 3,520 (score 16.0) with a lower-scoring unselected block (score 1.0 < cutoff 4.0).
            std::vector<std::uint32_t> picks = base;
            const auto it = std::find(picks.begin(), picks.begin() + tc.k, 3520U);
            REQUIRE(it != picks.begin() + tc.k);
            *it = 3500U;
            const t::TopkCheckResult r = t::verify_topk_exact_set(tc, picks, true, t::TopkOrder::Any);
            CHECK_FALSE(r.ok);
            CHECK_FALSE(r.error.empty());

            // Replace 3,520 (score 16.0 > cutoff 4.0) with an unselected equal-cutoff (4.0) tie block in [500, 1100),
            // exercising the got_gt != ref_gt || got_eq != ref_eq branch rather than s < cutoff.
            const std::set<std::uint32_t> row0_set(base.begin(), base.begin() + tc.k);
            std::uint32_t unselected_cutoff_id = t::kTopkSkipRow;
            for (std::uint32_t col = 500U; col < 1100U; ++col) {
                if (!row0_set.contains(col)) {
                    unselected_cutoff_id = col;
                    break;
                }
            }
            REQUIRE(unselected_cutoff_id != t::kTopkSkipRow);
            REQUIRE(t::round_to_bf16(tc.scores[unselected_cutoff_id]) == 4.0F);
            std::vector<std::uint32_t> picks_tie = base;
            const auto it_tie = std::find(picks_tie.begin(), picks_tie.begin() + tc.k, 3520U);
            REQUIRE(it_tie != picks_tie.begin() + tc.k);
            *it_tie = unselected_cutoff_id;
            const t::TopkCheckResult r_tie = t::verify_topk_exact_set(tc, picks_tie, true, t::TopkOrder::Any);
            CHECK_FALSE(r_tie.ok);
            CHECK(r_tie.error.find("got (gt=") != std::string::npos);
        }

        // 2. Missing sentinel on len == 0, all-(-inf), and 0 < len < k rows; premature sentinel on valid slot.
        {
            const t::TopkCase tc = t::make_topk_masked_and_sentinel_case();
            const std::vector<std::uint32_t> base = t::full_sort_topk(tc, true, t::TopkOrder::DescendingScore);
            REQUIRE(t::verify_topk_exact_set(tc, base, true, t::TopkOrder::DescendingScore).ok);

            // Corrupt a sentinel lane on row 0 (len == 0) to 0.
            std::vector<std::uint32_t> bad_sentinel = base;
            REQUIRE(bad_sentinel[0] == t::kTopkSkipRow);
            bad_sentinel[0] = 0U;
            CHECK_FALSE(t::verify_topk_exact_set(tc, bad_sentinel, true, t::TopkOrder::Any).ok);

            // Corrupt a sentinel lane on a partially-(-inf) or short row (find first row with mixed valid + sentinel).
            std::uint32_t mixed_row = tc.rows;
            for (std::uint32_t r = 0; r < tc.rows; ++r) {
                const std::uint32_t first = base[std::size_t{r} * tc.k];
                const std::uint32_t last = base[(std::size_t{r} * tc.k) + tc.k - 1];
                if (first != t::kTopkSkipRow && last == t::kTopkSkipRow) {
                    mixed_row = r;
                    break;
                }
            }
            REQUIRE(mixed_row < tc.rows);
            std::vector<std::uint32_t> missing_sentinel = base;
            missing_sentinel[(std::size_t{mixed_row} * tc.k) + tc.k - 1] = tc.windows[2 * mixed_row];
            CHECK_FALSE(t::verify_topk_exact_set(tc, missing_sentinel, true, t::TopkOrder::Any).ok);

            std::vector<std::uint32_t> premature_sentinel = base;
            premature_sentinel[std::size_t{mixed_row} * tc.k] = t::kTopkSkipRow;
            CHECK_FALSE(t::verify_topk_exact_set(tc, premature_sentinel, true, t::TopkOrder::Any).ok);
        }

        // 3. Duplicate pick and out-of-window pick.
        {
            const t::TopkCase tc = t::make_topk_tie_case();
            const std::vector<std::uint32_t> base = t::full_sort_topk(tc, true, t::TopkOrder::DescendingScore);

            std::vector<std::uint32_t> dup = base;
            dup[1] = dup[0];
            CHECK_FALSE(t::verify_topk_exact_set(tc, dup, true, t::TopkOrder::Any).ok);

            std::vector<std::uint32_t> oob = base;
            oob[0] = tc.windows[0] + tc.windows[1];  // just past row 0's window (holds +100.0 trap)
            CHECK_FALSE(t::verify_topk_exact_set(tc, oob, true, t::TopkOrder::Any).ok);
        }

        // 4. Broken AscendingId and DescendingScore orders.
        {
            const t::TopkCase tc = t::make_topk_exit_3521_case();
            std::vector<std::uint32_t> asc = t::full_sort_topk(tc, true, t::TopkOrder::AscendingId);
            std::swap(asc[0], asc[1]);
            CHECK(t::verify_topk_exact_set(tc, asc, true, t::TopkOrder::Any).ok);
            CHECK_FALSE(t::verify_topk_exact_set(tc, asc, true, t::TopkOrder::AscendingId).ok);

            std::vector<std::uint32_t> desc = t::full_sort_topk(tc, true, t::TopkOrder::DescendingScore);
            std::swap(desc[0], desc[tc.k - 1]);  // 16.0 swapped with 4.0
            CHECK(t::verify_topk_exact_set(tc, desc, true, t::TopkOrder::Any).ok);
            CHECK_FALSE(t::verify_topk_exact_set(tc, desc, true, t::TopkOrder::DescendingScore).ok);
        }
    }

    TEST_CASE("qsa_topk_ref: check_dispatch_threshold checks T-1 vs T picks and kernel tags") {
        namespace t = ttiom::test::qwen4;
        const auto good_eval = [](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
            const std::uint32_t len = tc.windows[1];
            return {
                .picks = t::full_sort_topk(tc, true, t::TopkOrder::AscendingId),
                .kernel_tag = len < 513U ? "shortcut" : "radix"};
        };
        CHECK(t::check_dispatch_threshold(
                  513U, 4U, 1024U, "shortcut", "radix", good_eval, 512U, true, t::TopkOrder::AscendingId)
                  .ok);

        // Wrong kernel tag below threshold.
        const auto wrong_below = [](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
            return {.picks = t::full_sort_topk(tc, true, t::TopkOrder::AscendingId), .kernel_tag = "radix"};
        };
        CHECK_FALSE(t::check_dispatch_threshold(
                        513U, 4U, 1024U, "shortcut", "radix", wrong_below, 512U, true, t::TopkOrder::AscendingId)
                        .ok);

        // Wrong kernel tag above threshold.
        const auto wrong_above = [](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
            return {.picks = t::full_sort_topk(tc, true, t::TopkOrder::AscendingId), .kernel_tag = "shortcut"};
        };
        CHECK_FALSE(t::check_dispatch_threshold(
                        513U, 4U, 1024U, "shortcut", "radix", wrong_above, 512U, true, t::TopkOrder::AscendingId)
                        .ok);

        // Off-by-one pick drop at threshold (drops the newly visible highest-scoring element at index T-1).
        const auto drop_edge = [](const t::TopkCase& tc) -> t::TopkDispatchOutcome {
            const std::uint32_t len = tc.windows[1];
            t::TopkCase truncated = tc;
            if (len >= 513U) {
                truncated.windows[1] = len - 1U;
            }
            return {
                .picks = t::full_sort_topk(truncated, true, t::TopkOrder::AscendingId),
                .kernel_tag = len < 513U ? "shortcut" : "radix"};
        };
        CHECK_FALSE(t::check_dispatch_threshold(
                        513U, 4U, 1024U, "shortcut", "radix", drop_edge, 512U, true, t::TopkOrder::AscendingId)
                        .ok);
    }
}

TEST_SUITE("host_golden") {
    // s1 picks every complete block, so each row's lanes are, as a set, blocks 0 … ⌊(p + 1)/4⌋ − 1 + base, in the
    // order of golden's first occurrences.
    TEST_CASE("golden_picks: s1 layer 3 at positions 2, 3, 7, 63, 103, sets 0 and 2") {
        namespace t = ttiom::test::qwen4;
        const t::Golden g = t::Golden::open("s1");
        constexpr std::int64_t S = 131072;
        const std::vector<std::int64_t> positions = {2, 3, 7, 63, 103};
        for (const int set : {0, 2}) {
            CAPTURE(set);
            const std::vector<int> sets(positions.size(), set);
            const std::vector<std::int32_t> got = t::golden_picks(g, 3, positions, sets, S);
            REQUIRE(got.size() == positions.size() * static_cast<std::size_t>(t::kQsaPicks));
            const auto base = static_cast<std::int32_t>(set * S / 4);
            for (std::size_t r = 0; r < positions.size(); ++r) {
                const std::int64_t p = positions[r];
                CAPTURE(p);
                const std::span<const std::int32_t> lanes(got.data() + (r * t::kQsaPicks), t::kQsaPicks);
                const auto n = static_cast<std::size_t>((p + 1) / 4);
                std::set<std::int32_t> want;
                for (std::size_t b = 0; b < n; ++b) {
                    want.insert(base + static_cast<std::int32_t>(b));
                }
                CHECK(std::set<std::int32_t>(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(n)) == want);
                CHECK(std::all_of(lanes.begin() + static_cast<std::ptrdiff_t>(n), lanes.end(), [](std::int32_t v) {
                    return v == -1;
                }));
                const t::HostTensor<std::int64_t> row = g.index_rows(3, "indexer.topk", p, 1);
                std::vector<std::int32_t> order;
                for (std::size_t i = 0; i < static_cast<std::size_t>(t::kBudget); i += t::kBlock) {
                    if (row.data[i] >= 0 &&
                        std::find(order.begin(), order.end(), base + row.data[i] / t::kBlock) == order.end()) {
                        order.push_back(base + static_cast<std::int32_t>(row.data[i] / t::kBlock));
                    }
                }
                CHECK(
                    std::vector<std::int32_t>(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(n)) == order);
            }
        }
        CHECK_THROWS_AS((void)t::golden_picks(g, 3, positions, std::vector<int>{0}, S), std::invalid_argument);
    }
}
