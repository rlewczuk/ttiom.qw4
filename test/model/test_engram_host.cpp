// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram HashPolicy on the host: its checks and rows on plain constants (from an in-process synthetic
// qwen4exp GGUF, with the real config), GGUF refusal tests, and qwen4::engram_policy(GgufSet); ENGRAM/STAGE's
// conv history rotation between slot order and HF's order (support/conv_history.hpp).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "conv_history.hpp"
#include "model/dense/args.hpp"
#include "model/dense/engram_history.hpp"
#include "model/model.hpp"
#include "ttiom/ops/row_write.hpp"
#include "real_config.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

using ttiom::GgufSet;
using ttiom::engram::HashConfig;
using ttiom::engram::HashConstants;
using ttiom::engram::HashPolicy;
using ttiom::engram::kColumns;
using ttiom::engram::kEos;
using ttiom::engram::kMaxMultiplier;
using ttiom::engram::kRowValues;
using ttiom::models::qwen4::Qwen4Args;

struct SyntheticGgufs {
    std::filesystem::path dir;
    std::filesystem::path valid_path;
    std::filesystem::path bad_type_path;
    std::filesystem::path bad_ple_path;
    std::unique_ptr<GgufSet> valid;
    std::unique_ptr<GgufSet> bad_type;
    std::unique_ptr<GgufSet> bad_ple;

    static void add_base(ttiom::test::GgufWriter& w, std::uint32_t ngram_size) {
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 2);
        w.add_u32("qwen4exp.expert_count", 2);
        w.add_u32("qwen4exp.embedding_length", 32);
        w.add_u32("qwen4exp.expert_feed_forward_length", 32);
        for (int l = 0; l < 2; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
            w.add_tensor(pfx + "ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
            w.add_tensor(pfx + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
        }
        w.add_array_i32("qwen4exp.ple.layers", {1});
        w.add_array_u64("qwen4exp.ple.layer_multipliers", {3, 5, 7});
        const std::vector<std::uint64_t> primes{3, 5, 7, 3, 5, 7, 3, 5, 3, 5, 7, 3, 5, 7, 3, 5};
        std::vector<std::uint64_t> offsets;
        std::uint64_t off = 0;
        for (const std::uint64_t p : primes) {
            offsets.push_back(off);
            off += p;
        }
        w.add_array_u64("qwen4exp.ple.head_vocab_sizes", primes);
        w.add_array_u64("qwen4exp.ple.head_offsets", offsets);
        w.add_u32("qwen4exp.ple.ngram_size", ngram_size);
        w.add_u32("qwen4exp.ple.heads_per_ngram", 8);
        w.add_u32("qwen4exp.ple.conv_kernel", 4);
        w.add_u32("qwen4exp.ple.eos_token_id", static_cast<std::uint32_t>(kEos));
        w.add_u32("qwen4exp.embedding_length_per_layer_input", kRowValues);
    }

    SyntheticGgufs() {
        const std::filesystem::path base = [] {
            if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
                return std::filesystem::path(d);
            }
            return std::filesystem::temp_directory_path();
        }();
        dir = base / "test_qwen4_engram_host_synth";
        std::filesystem::create_directories(dir);

        valid_path = dir / "valid.gguf";
        {
            ttiom::test::GgufWriter w;
            add_base(w, 3);
            w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::Q8_0, {kRowValues, 80});
            w.write(valid_path);
            valid = std::make_unique<GgufSet>(valid_path);
        }
        bad_type_path = dir / "bad_type.gguf";
        {
            ttiom::test::GgufWriter w;
            add_base(w, 3);
            w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::I32, {kRowValues, 80});
            w.write(bad_type_path);
            bad_type = std::make_unique<GgufSet>(bad_type_path);
        }
        bad_ple_path = dir / "bad_ple.gguf";
        {
            ttiom::test::GgufWriter w;
            add_base(w, 4);
            w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::Q8_0, {kRowValues, 80});
            w.write(bad_ple_path);
            bad_ple = std::make_unique<GgufSet>(bad_ple_path);
        }
    }

    ~SyntheticGgufs() {
        valid.reset();
        bad_type.reset();
        bad_ple.reset();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

const SyntheticGgufs& synth() {
    static const SyntheticGgufs s;
    return s;
}

// The synthetic GGUF's constants: every file check passes.
const HashConstants& mini() {
    static const HashConstants c = HashConstants::from(*synth().valid);
    return c;
}

const HashConfig& real_config() {
    static const HashConfig cfg = [] {
        const Qwen4Args a = Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
        return HashConfig{
            .eos_token_id = a.eos_token_id,
            .vocab_size = a.vocab_size,
            .ngram_size = a.ngram_size,
            .heads_per_ngram = a.heads_per_ngram,
            .ple_layer_ids = a.ple_layer_ids,
            .ple_embed_dim = a.ple_embed_dim,
            .ple_conv_kernel_size = a.ple_conv_kernel_size};
    }();
    return cfg;
}

// The message of the std::runtime_error f throws ("" when it throws none).
std::string refusal(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

std::string refusal(const HashConstants& c, const HashConfig& cfg = real_config()) {
    return refusal([&] { HashPolicy(c, cfg); });
}

// A refusal names qwen4 and each of `parts` (the file or config.hf key, the value found, the value expected).
void check_names(const std::string& message, const std::vector<std::string>& parts) {
    CAPTURE(message);
    REQUIRE(!message.empty());
    CHECK(message.find("qwen4") != std::string::npos);
    for (const auto& part : parts) {
        CAPTURE(part);
        CHECK(message.find(part) != std::string::npos);
    }
}

void check_file_refusal(const std::function<void(HashConstants&)>& tamper, const std::vector<std::string>& parts) {
    HashConstants c = mini();
    tamper(c);
    std::vector<std::string> all{c.file.string()};
    all.insert(all.end(), parts.begin(), parts.end());
    check_names(refusal(c), all);
}

void check_config_refusal(const std::function<void(HashConfig&)>& tamper, const std::vector<std::string>& parts) {
    HashConfig cfg = real_config();
    tamper(cfg);
    std::vector<std::string> all{"config.hf"};
    all.insert(all.end(), parts.begin(), parts.end());
    check_names(refusal(mini(), cfg), all);
}

using Ids = std::array<std::uint32_t, kColumns>;

Ids rows_of(const HashPolicy& p, const std::vector<std::int32_t>& previous, std::int32_t id) {
    Ids out{};
    p.rows(0, previous, id, out);
    return out;
}

// HF's formula on the constants, written out: heads 0-7 (t0·m0 ^ t1·m1) % prime + offset, 8-15 the same ^ t2·m2.
Ids expected(const HashConstants& c, std::uint64_t t0, std::uint64_t t1, std::uint64_t t2) {
    const auto m = [&](int i) { return static_cast<std::uint64_t>(c.multipliers[i]); };
    const std::uint64_t bigram = (t0 * m(0)) ^ (t1 * m(1));
    const std::uint64_t trigram = bigram ^ (t2 * m(2));
    Ids out{};
    for (int h = 0; h < kColumns; ++h) {
        out[h] = static_cast<std::uint32_t>(
            (h < 8 ? bigram : trigram) % static_cast<std::uint64_t>(c.primes[h]) +
            static_cast<std::uint64_t>(c.offsets[h]));
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("HashPolicy: the synthetic GGUF's constants with the real config") {
        REQUIRE(mini().multipliers == std::vector<std::int64_t>{3, 5, 7});
        const HashPolicy p(mini(), real_config());
        CHECK(p.history() == 2);
        CHECK(p.layers() == 1);
        CHECK(p.columns() == 16);
        CHECK(p.vocab() == 248'320);
        CHECK_NOTHROW(ttiom::models::qwen4::check_engram_policy(&p));
    }

    TEST_CASE("HashPolicy refuses the Engram identity") {
        check_file_refusal([](HashConstants& c) { c.version = 1; }, {"version", "1", "2"});
        check_file_refusal([](HashConstants& c) { c.hash_family = "other"; }, {"hash_family", "other"});
        check_file_refusal([](HashConstants& c) { c.row_format = "other"; }, {"row_format", "other", "q8_0"});
        check_file_refusal([](HashConstants& c) { c.layer_ids = {1, 14}; }, {"table", "2", "1"});
        check_file_refusal([](HashConstants& c) { c.layer_ids = {2}; }, {"layer_ids", "[2]", "[1]"});
    }

    TEST_CASE("HashPolicy refuses the counts of the hash constants") {
        check_file_refusal([](HashConstants& c) { c.multipliers.pop_back(); }, {"multipliers", "2", "3"});
        check_file_refusal([](HashConstants& c) { c.multipliers.push_back(9); }, {"multipliers", "4", "3"});
        check_file_refusal([](HashConstants& c) { c.primes.pop_back(); }, {"primes", "15", "16"});
        check_file_refusal([](HashConstants& c) { c.offsets.push_back(0); }, {"offsets", "17", "16"});
    }

    TEST_CASE("HashPolicy refuses an even, zero or too large multiplier") {
        static_assert(kMaxMultiplier == 37'143'089'710'272);  // (2^63 − 1) / 248,320, even
        check_file_refusal([](HashConstants& c) { c.multipliers[1] = 6; }, {"multiplier", "6", "odd"});
        check_file_refusal([](HashConstants& c) { c.multipliers[0] = 0; }, {"multiplier", "0"});
        check_file_refusal([](HashConstants& c) { c.multipliers[2] = -3; }, {"multiplier", "-3"});
        check_file_refusal(
            [](HashConstants& c) { c.multipliers[2] = kMaxMultiplier + 1; },
            {"multiplier", "37143089710273", "37143089710272"});
        HashConstants largest = mini();
        largest.multipliers[2] = kMaxMultiplier - 1;
        CHECK(refusal(largest) == "");
    }

    TEST_CASE("HashPolicy refuses primes and offsets whose row ids do not fit uint32") {
        check_file_refusal([](HashConstants& c) { c.primes[3] = 0; }, {"prime", "0"});
        check_file_refusal([](HashConstants& c) { c.primes[3] = std::int64_t{1} << 32; }, {"prime", "4294967296"});
        check_file_refusal([](HashConstants& c) { c.offsets[5] = -1; }, {"offset", "-1"});
        check_file_refusal(
            [](HashConstants& c) { c.offsets[5] = (std::int64_t{1} << 32) - c.primes[5] + 1; }, {"offset"});
    }

    TEST_CASE("HashPolicy refuses config.hf values the Engram is not written for") {
        check_config_refusal([](HashConfig& a) { a.eos_token_id = 2; }, {"eos_token_id", "2", "248044"});
        check_config_refusal([](HashConfig& a) { a.vocab_size = 151936; }, {"vocab_size", "151936", "248320"});
        check_config_refusal([](HashConfig& a) { a.ngram_size = 4; }, {"ngram_size", "4", "3"});
        check_config_refusal([](HashConfig& a) { a.heads_per_ngram = 4; }, {"heads_per_ngram", "4", "8"});
        check_config_refusal([](HashConfig& a) { a.ple_layer_ids = {2, 14}; }, {"ple_layer_ids", "[2, 14]", "[2]"});
        check_config_refusal([](HashConfig& a) { a.ple_embed_dim = 4096; }, {"ple_embed_dim", "4096", "2048"});
        check_config_refusal([](HashConfig& a) { a.ple_conv_kernel_size = 3; }, {"ple_conv_kernel_size", "3", "4"});
    }

    TEST_CASE("HashPolicy::rows: HF's formula on chosen ids") {
        const HashConstants& c = mini();
        const HashPolicy p(c, real_config());
        // The sequence start: t1 = t2 = EOS. Bigram 1·3 ^ 248044·5 = 3 ^ 1240220 = 1240223; trigram that
        // ^ 248044·7 = 1240223 ^ 1736308 = 561899.
        const std::uint64_t start_bigram = 3U ^ 1'240'220U, start_trigram = start_bigram ^ 1'736'308U;
        REQUIRE(start_bigram == 1'240'223U);
        REQUIRE(start_trigram == 561'899U);
        const Ids start = rows_of(p, {}, 1);
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            CHECK(
                start[h] == (h < 8 ? start_bigram : start_trigram) % static_cast<std::uint64_t>(c.primes[h]) +
                                static_cast<std::uint64_t>(c.offsets[h]));
        }
        // [10, 20] then 30: bigram 30·3 ^ 20·5 = 90 ^ 100 = 62; trigram 62 ^ 10·7 = 62 ^ 70 = 120.
        const Ids two = rows_of(p, {10, 20}, 30);
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            CHECK(
                two[h] == (h < 8 ? 62U : 120U) % static_cast<std::uint64_t>(c.primes[h]) +
                              static_cast<std::uint64_t>(c.offsets[h]));
        }
        CHECK(two == expected(c, 30, 20, 10));
        // The largest id and multiplier: no wrap, as HF's int64.
        HashConstants big = c;
        big.multipliers = {kMaxMultiplier - 1, kMaxMultiplier - 3, kMaxMultiplier - 5};
        const HashPolicy q(big, real_config());
        CHECK(rows_of(q, {248'319, 248'318}, 248'317) == expected(big, 248'317, 248'318, 248'319));
    }

    TEST_CASE("HashPolicy::rows: the EOS cut") {
        const HashPolicy p(mini(), real_config());
        const std::int32_t x = 10, y = 20, id = 30;
        // An EOS among the predecessors (or the start) replaces it and every older one.
        CHECK(rows_of(p, {}, id) == rows_of(p, {kEos}, id));
        CHECK(rows_of(p, {x, kEos}, id) == rows_of(p, {kEos}, id));
        CHECK(rows_of(p, {}, id) == expected(mini(), id, kEos, kEos));
        // One predecessor: t2 is the EOS, as padding or as the EOS itself.
        CHECK(rows_of(p, {y}, id) == rows_of(p, {kEos, y}, id));
        CHECK(rows_of(p, {y}, id) == expected(mini(), id, y, kEos));
        // [x, y] and [EOS, y] differ in the trigram heads only.
        const Ids full = rows_of(p, {x, y}, id), cut = rows_of(p, {kEos, y}, id);
        int trigram_differs = 0;
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            if (h < 8) {
                CHECK(full[h] == cut[h]);
            } else {
                trigram_differs += full[h] != cut[h] ? 1 : 0;
            }
        }
        CHECK(trigram_differs > 0);
        // A token's own EOS does not cut its context.
        CHECK(rows_of(p, {x, y}, kEos) == expected(mini(), kEos, y, x));
    }

    TEST_CASE("HashPolicy::open and engram_policy on synthetic GGUFs") {
        const auto policy = ttiom::models::qwen4::engram_policy(*synth().valid);
        REQUIRE(policy != nullptr);
        CHECK(policy->history() == 2);
        CHECK(policy->columns() == kColumns);

        const std::string bad_type_msg = refusal([&] { (void)HashPolicy::open(*synth().bad_type); });
        CHECK(bad_type_msg.find("per_layer_token_embd.weight") != std::string::npos);
        CHECK(bad_type_msg.find("I32") != std::string::npos);

        check_names(
            refusal([&] { (void)ttiom::models::qwen4::engram_policy(*synth().bad_ple); }),
            {synth().bad_ple_path.string(), "qwen4exp.ple.ngram_size", "4", "3"});
    }

    TEST_CASE("conv history: slot order to HF's order and back at R < 9 and R >= 9") {
        namespace t = ttiom::test::qwen4;
        constexpr int kWidth = 3;
        for (const std::int64_t R : {5, 64, 96, 104}) {
            CAPTURE(R);
            // Slot k's channel c holds the position the slot stores (k for R < 9 when k < R, else 0: never written).
            std::vector<float> slots(static_cast<std::size_t>(t::kConvSlots) * kWidth, 0.0f);
            for (std::int64_t p = std::max<std::int64_t>(0, R - 9); p < R; ++p) {
                for (int c = 0; c < kWidth; ++c) {
                    slots[(static_cast<std::size_t>(p % 9) * kWidth) + c] = static_cast<float>((p * 10) + c + 1);
                }
            }
            const std::vector<float> hf = t::slots_to_hf(slots, R, kWidth);
            for (int i = 0; i < t::kConvSlots; ++i) {
                const std::int64_t p = R - 9 + i;  // HF's column i
                for (int c = 0; c < kWidth; ++c) {
                    CHECK(
                        hf[(static_cast<std::size_t>(c) * 9) + i] ==
                        (p < 0 ? 0.0f : static_cast<float>((p * 10) + c + 1)));
                }
            }
            CHECK(t::hf_to_slots(hf, R, kWidth) == slots);
            // HF to slots first: column i lands at slot (R + i) mod 9.
            std::vector<float> h(hf.size());
            for (std::size_t k = 0; k < h.size(); ++k) {
                h[k] = static_cast<float>(k);
            }
            const std::vector<float> s = t::hf_to_slots(h, R, kWidth);
            for (int i = 0; i < t::kConvSlots; ++i) {
                for (int c = 0; c < kWidth; ++c) {
                    CHECK(
                        s[(static_cast<std::size_t>((R + i) % 9) * kWidth) + c] ==
                        h[(static_cast<std::size_t>(c) * 9) + i]);
                }
            }
            CHECK(t::slots_to_hf(s, R, kWidth) == h);
        }
        CHECK_THROWS_AS(t::slots_to_hf(std::vector<float>(8), 5, 1), std::invalid_argument);
    }

    TEST_CASE("engram_history_slots and engram_tables ring indexing") {
        namespace q = ttiom::models::qwen4;
        CHECK(q::engram_history_slots(0) == 9);
        CHECK(q::engram_history_slots(2) == 10);
        CHECK(q::engram_history_slots(4) == 12);
        CHECK(q::engram_history_slots(16) == 24);
        CHECK(q::engram_history_slots(32) == 40);
        CHECK_THROWS_AS((void)q::engram_history_slots(-1), std::invalid_argument);
        CHECK_THROWS_AS((void)q::engram_history_slots(1), std::invalid_argument);
        CHECK_THROWS_AS((void)q::engram_history_slots(33), std::invalid_argument);

        // Ring H = 12 (verify_rows = 4), 2 sets: Verify Window of 4 rows on set 1 at positions 10..13.
        // P_end = 14, writes positions >= 2 -> all 4 rows write slots 12 + (p % 12) = 22, 23, 12, 13.
        // Tap 3 (9 back) of row 0 (p = 10) reads q = 1 -> slot 12 + 1 = 13 (NOT overwritten by rejected row 2/3,
        // Wait: after commit rows = 1 -> P' = 11; next window at 11..14 needs q >= 11 - 9 = 2; row 3 at p = 13
        // overwrote slot 13 = pos 1 (< 2), leaving slots for positions 2..10 intact!).
        const std::vector<std::int32_t> toks{1, 2, 3, 4};
        const std::vector<std::int32_t> sess{1, 1, 1, 1};
        const std::vector<std::int64_t> pos{10, 11, 12, 13};
        const std::vector<ttiom::dense::Mode> modes(4, ttiom::dense::Mode::Verify);
        const ttiom::dense::Step w1{
            .mode = ttiom::dense::Mode::Verify,
            .tokens = toks,
            .start_pos = 10,
            .logits = ttiom::dense::Logits::All,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        const q::EngramTables t1 = q::engram_tables(w1, 32, 2, 12);
        CHECK(t1.write[0] == 22);
        CHECK(t1.write[1] == 23);
        CHECK(t1.write[2] == 12);
        CHECK(t1.write[3] == 13);
        // Row 3 (p = 13) reads tap 1 (p - 3 = 10 >= first_pos 10) from step row 0, not history.
        CHECK(t1.tap[0][0] == 3);
        // Row 0 (p = 10) reads tap 1 (q = 7), tap 2 (q = 4), tap 3 (q = 1) from history slots 19, 16, 13.
        CHECK(t1.hist[0][19] == 0);
        CHECK(t1.hist[1][16] == 0);
        CHECK(t1.hist[2][13] == 0);

        // Window of 16 rows at H = 24 (verify_rows = 16): all 16 rows write to ring, none overwrite p0 - 8 .. p0 - 1.
        const std::vector<std::int32_t> toks16(16, 7);
        const ttiom::dense::Step w16{
            .mode = ttiom::dense::Mode::Verify, .tokens = toks16, .start_pos = 20, .logits = ttiom::dense::Logits::All};
        const q::EngramTables t16 = q::engram_tables(w16, 32, 1, 24);
        for (std::size_t r = 0; r < 16; ++r) {
            CHECK(t16.write[r] == static_cast<std::uint32_t>((20 + r) % 24));
        }
        // Positions 12..19 occupy slots 12..19; written slots are 20..23 and 0..11 — completely disjoint!
        for (std::size_t r = 0; r < 16; ++r) {
            CHECK((t16.write[r] < 12 || t16.write[r] > 19));
        }
    }
}
