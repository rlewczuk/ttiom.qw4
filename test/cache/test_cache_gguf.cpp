// SPDX-License-Identifier: Apache-2.0

// Auto-dispatch (moe::make_device_form), ExpertTable, and ExpertCache over synthetic GgufSets:
// uniform MXFP4 (bfp4_b) and heterogeneous mixed-quant (bfp8_b) modes, SSD and HostCopy RAM paths,
// cancellations, failures, and staging accounting (012-QW4-PORTABLE-GGUF/PROMOTE-CONVERT).

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/bfp8_coded.hpp"
#include "cache/expert_table.hpp"
#include "cache/mxfp4_coded.hpp"
#include "cache/pipeline.hpp"
#include "cache_test.hpp"
#include "gguf_writer.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

using namespace ttiom;
using namespace ttiom::cache::detail;
using namespace ttiom::test::cache;
using Status = placement::Result::Status;

namespace {

struct ScopedDir {
    std::filesystem::path path;
    explicit ScopedDir(const std::string& name) : path(std::filesystem::path(TTIOM_PLACEMENT_SCRATCH) / name) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~ScopedDir() { std::filesystem::remove_all(path); }
};

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

void write_valid_fp16(std::byte* dst, std::uint64_t& state, bool allow_negative = true) {
    const std::uint16_t sign = (allow_negative && (splitmix64(state) & 1U) != 0) ? 0x8000U : 0x0000U;
    const auto exp = static_cast<std::uint16_t>(7U + (splitmix64(state) % 11U));
    const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x03FFU);
    const std::uint16_t h = static_cast<std::uint16_t>(sign | (exp << 10U) | man);
    std::memcpy(dst, &h, 2);
}

void write_valid_bf16(std::byte* dst, std::uint64_t& state) {
    const std::uint16_t sign = (splitmix64(state) & 1U) != 0 ? 0x8000U : 0x0000U;
    const auto exp = static_cast<std::uint16_t>(115U + (splitmix64(state) % 24U));
    const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x7FU);
    const std::uint16_t b = static_cast<std::uint16_t>(sign | (exp << 7U) | man);
    std::memcpy(dst, &b, 2);
}

std::vector<std::byte> make_valid_matrix(gguf::Type type, std::uint32_t rows, std::uint32_t cols, std::uint64_t seed) {
    const auto tr = gguf::traits(type);
    const std::size_t blocks = static_cast<std::size_t>(rows) * (cols / tr.block_elems);
    std::vector<std::byte> out(blocks * tr.block_bytes);
    std::uint64_t state = seed;
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<std::byte>(splitmix64(state) & 0xFFU);
    }
    for (std::size_t b = 0; b < blocks; ++b) {
        std::byte* blk = out.data() + b * tr.block_bytes;
        switch (type) {
            case gguf::Type::MXFP4: blk[0] = static_cast<std::byte>(115U + (splitmix64(state) % 24U)); break;
            case gguf::Type::BF16: write_valid_bf16(blk, state); break;
            case gguf::Type::F16: write_valid_fp16(blk, state); break;
            case gguf::Type::Q8_0: write_valid_fp16(blk, state, false); break;
            case gguf::Type::Q4_K:
                write_valid_fp16(blk, state, false);
                write_valid_fp16(blk + 2, state, false);
                break;
            case gguf::Type::Q6_K: write_valid_fp16(blk + 208, state, false); break;
            default: break;
        }
    }
    return out;
}

std::vector<std::byte> reference_mxfp4(std::span<const std::byte> mxfp4, std::uint32_t cols) {
    std::vector<std::byte> out(mxfp4.size());
    REQUIRE(!mxfp4_strips_to_coded_scalar(mxfp4, out, cols).has_value());
    return out;
}

std::vector<std::byte> reference_bfp8(
    gguf::Type type, std::span<const std::byte> raw, std::uint32_t rows, std::uint32_t cols) {
    std::vector<std::byte> out((rows / 32) * bfp8_strip_bytes(cols));
    REQUIRE(!bfp8_strips_from_gguf_scalar(type, raw, out, cols).has_value());
    return out;
}

std::filesystem::path write_single_gguf(
    const std::filesystem::path& path,
    std::uint32_t layers,
    std::uint32_t experts,
    std::uint32_t hidden,
    std::uint32_t inter,
    const std::vector<std::array<gguf::Type, 3>>& types,
    bool fused_gate_up = false) {
    ttiom::test::GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", layers);
    w.add_u32("qwen4exp.expert_count", experts);
    w.add_u32("qwen4exp.embedding_length", hidden);
    w.add_u32("qwen4exp.expert_feed_forward_length", inter);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto& lt = types[l];
        if (fused_gate_up) {
            w.add_tensor(p + "ffn_gate_up_exps.weight", lt[0], {hidden, 2 * inter, experts});
        } else {
            w.add_tensor(p + "ffn_gate_exps.weight", lt[0], {hidden, inter, experts});
            w.add_tensor(p + "ffn_up_exps.weight", lt[1], {hidden, inter, experts});
        }
        w.add_tensor(p + "ffn_down_exps.weight", lt[2], {inter, hidden, experts});
    }
    w.write(path, true);
    return path;
}

// Synthetic 3-shard GgufSet: shard 0 holds gate, shard 1 holds up, shard 2 holds down.
// Supports both uniform MXFP4 and heterogeneous mixed-quant Unsloth-like layouts.
struct MultiShardFixture {
    static constexpr std::uint32_t kLayers = 2;
    static constexpr std::uint32_t kExperts = 3;
    static constexpr std::uint32_t kHidden = 256;
    static constexpr std::uint32_t kInter = 256;

    ScopedDir dir;
    std::array<std::array<gguf::Type, 3>, kLayers> types;
    std::array<std::array<std::array<std::vector<std::byte>, kExperts>, 3>, kLayers> raw;
    std::filesystem::path shard0;
    bool all_mxfp4 = false;

    MultiShardFixture(
        const std::string& name,
        std::array<std::array<gguf::Type, 3>, kLayers> layer_types,
        bool corrupt_l1_e2_up = false) :
        dir(name), types(layer_types) {
        static constexpr std::array<const char*, 3> kMatNames = {"gate", "up", "down"};
        all_mxfp4 = true;
        for (const auto& lt : types) {
            for (const auto t : lt) {
                all_mxfp4 = all_mxfp4 && (t == gguf::Type::MXFP4);
            }
        }

        std::array<ttiom::test::GgufWriter, 3> writers;
        for (std::uint16_t s = 0; s < 3; ++s) {
            writers[s].set_alignment(4096);
            writers[s].add_u16("split.no", s);
            writers[s].add_u16("split.count", 3);
            writers[s].add_i32("split.tensors.count", static_cast<std::int32_t>(kLayers * 3));
        }
        writers[0].add_string("general.architecture", "qwen4exp");
        writers[0].add_u32("qwen4exp.block_count", kLayers);
        writers[0].add_u32("qwen4exp.expert_count", kExperts);
        writers[0].add_u32("qwen4exp.embedding_length", kHidden);
        writers[0].add_u32("qwen4exp.expert_feed_forward_length", kInter);

        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t m = 0; m < 3; ++m) {
                const gguf::Type type = types[l][m];
                const std::uint32_t rows = (m == 2 ? kHidden : kInter);
                const std::uint32_t cols = (m == 2 ? kInter : kHidden);
                std::vector<std::byte> stacked;
                for (std::uint32_t e = 0; e < kExperts; ++e) {
                    const std::uint64_t seed = 1000ULL * l + 100ULL * m + e + 1;
                    raw[l][m][e] = make_valid_matrix(type, rows, cols, seed);
                    if (corrupt_l1_e2_up && l == 1 && m == 1 && e == 2) {
                        if (type == gguf::Type::MXFP4) {
                            // Out-of-range E8M0 scale (254) in row 7, block 2.
                            raw[l][m][e][(7 * (cols / 32) + 2) * kMxfp4BlockBytes] = std::byte{254};
                        } else if (type == gguf::Type::BF16) {
                            // Non-finite +Inf in BF16 row 5, col 3.
                            const std::uint16_t inf_bf16 = 0x7F80U;
                            std::memcpy(raw[l][m][e].data() + (5 * cols + 3) * 2, &inf_bf16, 2);
                        }
                    }
                    stacked.insert(stacked.end(), raw[l][m][e].begin(), raw[l][m][e].end());
                }
                const std::string tname = "blk." + std::to_string(l) + ".ffn_" + kMatNames[m] + "_exps.weight";
                writers[m].add_tensor(tname, type, {cols, rows, kExperts}, std::move(stacked));
            }
        }
        for (std::uint16_t s = 0; s < 3; ++s) {
            const auto p = dir.path / ("model-0000" + std::to_string(s + 1) + "-of-00003.gguf");
            writers[s].write(p, true);
            if (s == 0) {
                shard0 = p;
            }
        }
    }

    std::vector<std::byte> expected_pages(std::uint32_t layer, std::uint32_t matrix, std::uint32_t expert) const {
        const std::uint32_t rows = (matrix == 2 ? kHidden : kInter);
        const std::uint32_t cols = (matrix == 2 ? kInter : kHidden);
        if (all_mxfp4) {
            return reference_mxfp4(raw[layer][matrix][expert], cols);
        }
        return reference_bfp8(types[layer][matrix], raw[layer][matrix][expert], rows, cols);
    }

    std::vector<std::byte> host_copy_bytes(std::uint32_t layer, std::uint32_t expert) const {
        std::vector<std::byte> out;
        for (std::uint32_t m = 0; m < 3; ++m) {
            const auto& slice = raw[layer][m][expert];
            out.insert(out.end(), slice.begin(), slice.end());
        }
        return out;
    }
};

// Wraps an ExpertReader to count calls, inject read errors, or pause on a given shard.
class InstrumentedReader final : public ttiom::cache::ExpertReader {
public:
    explicit InstrumentedReader(ttiom::cache::ExpertReader& inner) : inner_(inner) {}

    ttiom::cache::Ticket submit(std::uint64_t offset, std::span<std::byte> dst) override {
        ++submit_count;
        return inner_.submit(offset, dst);
    }

    ttiom::cache::Ticket submit(FileRange range, std::span<std::byte> dst) override {
        ++submit_count;
        if (fail_shard.load() >= 0 && static_cast<int>(range.file) == fail_shard.load()) {
            throw std::runtime_error("injected read failure on shard " + std::to_string(range.file));
        }
        if (hold_shard.load() >= 0 && static_cast<int>(range.file) == hold_shard.load()) {
            std::unique_lock lock(mu_);
            held_ = true;
            cv_.notify_all();
            cv_.wait(lock, [&] { return released_; });
        }
        return inner_.submit(range, dst);
    }

    ttiom::cache::PartRead wait(ttiom::cache::Ticket t) override { return inner_.wait(t); }
    void cancel(ttiom::cache::Ticket t) override { inner_.cancel(t); }

    void wait_held() {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return held_; });
    }
    void release() {
        {
            std::lock_guard lock(mu_);
            released_ = true;
        }
        cv_.notify_all();
    }

    std::atomic<int> submit_count{0};
    std::atomic<int> fail_shard{-1};
    std::atomic<int> hold_shard{-1};

private:
    ttiom::cache::ExpertReader& inner_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool held_ = false;
    bool released_ = false;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("make_device_form(GgufSet): auto-dispatches bfp4_b on uniform MXFP4 and bfp8_b on non-MXFP4 or mixed") {
        ScopedDir dir("gguf-device-form");

        // All routed experts MXFP4 -> bfp4_b (mxfp4_matmul).
        {
            const GgufSet set(write_single_gguf(
                dir.path / "mxfp4.gguf",
                2,
                2,
                256,
                256,
                {{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
                 {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}}));
            const auto form = moe::make_device_form(set);
            CHECK(form.pack == nullptr);
            CHECK(form.hot == &ops::mxfp4_matmul);
            CHECK(form.mode == moe::DeviceMode::bfp4_b);
        }

        // Uniform non-MXFP4 (Q8_0) -> bfp8_b (bfp8_slot_matmul).
        {
            const GgufSet set(write_single_gguf(
                dir.path / "q8_0.gguf",
                2,
                2,
                256,
                256,
                {{gguf::Type::Q8_0, gguf::Type::Q8_0, gguf::Type::Q8_0},
                 {gguf::Type::Q8_0, gguf::Type::Q8_0, gguf::Type::Q8_0}}));
            const auto form = moe::make_device_form(set);
            CHECK(form.pack == nullptr);
            CHECK(form.hot == &ops::bfp8_slot_matmul);
            CHECK(form.mode == moe::DeviceMode::bfp8_b);
        }

        // Mixed MXFP4 + Q6_K -> bfp8_b (bfp8_slot_matmul).
        {
            const GgufSet set(write_single_gguf(
                dir.path / "mixed_mxfp4_q6k.gguf",
                2,
                2,
                256,
                256,
                {{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
                 {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::Q6_K}}));
            const auto form = moe::make_device_form(set);
            CHECK(form.pack == nullptr);
            CHECK(form.hot == &ops::bfp8_slot_matmul);
            CHECK(form.mode == moe::DeviceMode::bfp8_b);
        }

        // Mixed Q4_K + Q8_0 -> bfp8_b (bfp8_slot_matmul).
        {
            const GgufSet set(write_single_gguf(
                dir.path / "mixed_q4k_q8.gguf",
                2,
                2,
                256,
                256,
                {{gguf::Type::Q4_K, gguf::Type::Q4_K, gguf::Type::Q8_0},
                 {gguf::Type::Q4_K, gguf::Type::Q8_0, gguf::Type::Q8_0}}));
            const auto form = moe::make_device_form(set);
            CHECK(form.pack == nullptr);
            CHECK(form.hot == &ops::bfp8_slot_matmul);
            CHECK(form.mode == moe::DeviceMode::bfp8_b);
        }
    }

    TEST_CASE("ExpertTable: make_table(GgufSet) handles uniform MXFP4, mixed bfp8_b, fused gate_up, and shape checks") {
        ScopedDir dir("gguf-expert-table");

        // Uniform MXFP4: P = N*K / 2048, in_strip == out_strip == 17 * K.
        {
            const GgufSet set(write_single_gguf(
                dir.path / "mxfp4.gguf",
                2,
                3,
                128,
                192,
                {{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
                 {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}}));
            const auto table = make_table(set);
            CHECK(table.mode == SourceMode::raw_gguf_mxfp4);
            CHECK(table.layers == 2);
            CHECK(table.experts == 3);
            CHECK(table.kinds[0][0].pages == (192 / 32) * (128 / 64));
            CHECK(table.kinds[0][0].rows == 192);
            CHECK(table.kinds[0][0].cols == 128);
            CHECK(table.kinds[0][0].in_strip_bytes == mxfp4_strip_bytes(128));
            CHECK(table.kinds[0][0].out_strip_bytes == mxfp4_strip_bytes(128));
            CHECK(table.kinds[0][2].rows == 128);
            CHECK(table.kinds[0][2].cols == 192);
            const std::uint64_t mat_bytes = 192ULL * (128 / 32) * 17;
            CHECK(table.expert(0, 0).copy_bytes == 3 * mat_bytes);
            CHECK(table.expert(0, 0).matrices[0].copy_offset == 0);
            CHECK(table.expert(0, 0).matrices[1].copy_offset == mat_bytes);
            CHECK(table.expert(0, 0).matrices[2].copy_offset == 2 * mat_bytes);

            const auto slots = ExpertCache::slot_bytes(set);
            REQUIRE(slots.size() == 2);
            CHECK(slots[0] == 3 * mat_bytes);
            CHECK(slots[1] == 3 * mat_bytes);
        }

        // Mixed-quant (Unsloth-like): uniform P = N*K / 1024 bfp8_b pool, per-(layer, matrix) gguf::Type & strip bytes.
        {
            const GgufSet set(write_single_gguf(
                dir.path / "mixed.gguf",
                2,
                2,
                256,
                256,
                {{gguf::Type::Q4_K, gguf::Type::Q6_K, gguf::Type::Q8_0},
                 {gguf::Type::MXFP4, gguf::Type::BF16, gguf::Type::F16}}));
            const auto table = make_table(set);
            CHECK(table.mode == SourceMode::raw_gguf_bfp8);
            for (int l = 0; l < 2; ++l) {
                for (int m = 0; m < 3; ++m) {
                    CHECK(table.kinds[l][m].pages == (256 / 32) * (256 / 32));
                    CHECK(table.kinds[l][m].out_strip_bytes == bfp8_strip_bytes(256));
                }
            }
            CHECK(table.kinds[0][0].type == gguf::Type::Q4_K);
            CHECK(table.kinds[0][1].type == gguf::Type::Q6_K);
            CHECK(table.kinds[0][2].type == gguf::Type::Q8_0);
            CHECK(table.kinds[1][0].type == gguf::Type::MXFP4);
            CHECK(table.kinds[1][1].type == gguf::Type::BF16);
            CHECK(table.kinds[1][2].type == gguf::Type::F16);
            CHECK(table.kinds[0][0].in_strip_bytes == gguf_strip_bytes(gguf::Type::Q4_K, 256));
            CHECK(table.kinds[1][1].in_strip_bytes == gguf_strip_bytes(gguf::Type::BF16, 256));

            const auto slots = ExpertCache::slot_bytes(set);
            REQUIRE(slots.size() == 2);
            const std::uint64_t expected_bfp8_slot = 3ULL * ((256 / 32) * (256 / 32)) * kBfp8PageBytes;
            CHECK(slots[0] == expected_bfp8_slot);
            CHECK(slots[1] == expected_bfp8_slot);
        }

        // Fused ffn_gate_up_exps.weight produces valid distinct gate and up slices.
        {
            const GgufSet set(write_single_gguf(
                dir.path / "fused.gguf",
                1,
                2,
                128,
                128,
                {{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}},
                /*fused_gate_up=*/true));
            const auto table = make_table(set);
            CHECK(table.mode == SourceMode::raw_gguf_mxfp4);
            const auto& e0 = table.expert(0, 0);
            CHECK(e0.matrices[1].bytes.offset == e0.matrices[0].bytes.offset + e0.matrices[0].bytes.size);
        }

        // Shape validation: K % 64 != 0 rejected in MXFP4 mode, accepted in bfp8_b mode (when K % 32 == 0).
        {
            const GgufSet bad_mxfp4_k(write_single_gguf(
                dir.path / "bad_mxfp4_k.gguf",
                1,
                2,
                96,
                128,
                {{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}}));
            CHECK_THROWS_AS(make_table(bad_mxfp4_k), std::runtime_error);

            const GgufSet ok_bfp8_k(write_single_gguf(
                dir.path / "ok_bfp8_k.gguf", 1, 2, 96, 128, {{gguf::Type::Q8_0, gguf::Type::Q8_0, gguf::Type::Q8_0}}));
            const auto table = make_table(ok_bfp8_k);
            CHECK(table.mode == SourceMode::raw_gguf_bfp8);
            CHECK(table.kinds[0][0].pages == (128 / 32) * (96 / 32));
        }

        // part_bytes smaller than one 32-row BF16 strip (K = 2048 -> 131,072 B > 69,632 B) rejected.
        {
            const GgufSet bf16_wide(write_single_gguf(
                dir.path / "bf16_wide.gguf", 1, 1, 2048, 64, {{gguf::Type::BF16, gguf::Type::BF16, gguf::Type::BF16}}));
            FakeWriter writer;
            FakeReader reader;
            auto cfg = host_config();
            cfg.part_bytes = kUnit;  // 69,632 B < 131,072 B
            CHECK_THROWS_AS(ExpertCache(bf16_wide, make_placement({2}), cfg, writer, reader), std::invalid_argument);
        }
    }

    TEST_CASE("gguf_cache: SSD path converts multi-shard MXFP4 on initial loads, promotions, cancels, and errors") {
        MultiShardFixture fix(
            "gguf-ssd-mxfp4",
            {{{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
              {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}}},
            /*corrupt_l1_e2_up=*/true);
        const GgufSet set(fix.shard0);
        REQUIRE(set.shard_count() == 3);

        reader::Reader disk_reader(set, reader::ReaderConfig{});
        auto base_reader = ttiom::cache::make_reader_expert_reader(disk_reader);
        InstrumentedReader reader(*base_reader);
        FakeWriter writer;

        std::vector<std::pair<std::string, std::string>> warnings;
        auto config = host_config();
        config.verify_checksums = true;  // skipped cleanly for GgufSet
        config.warn = [&](std::string_view code, std::string_view msg) { warnings.emplace_back(code, msg); };

        const auto placement = make_placement({2, 2}, {{0, 0}, {1, 1}});
        ExpertCache cache(set, placement, config, writer, reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        const auto init_results = cache.commit();
        REQUIRE(init_results.size() == 2);
        for (const auto& r : init_results) {
            CHECK(r.status == Status::done);
        }

        CHECK(cache.slot(0, 0) == 0);
        CHECK(cache.slot(1, 1) == 0);
        CHECK(warnings.empty());
        for (std::uint32_t m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, 0) == fix.expected_pages(0, m, 0));
            CHECK(writer.slot_bytes(1, m, 0) == fix.expected_pages(1, m, 1));
        }

        // Online promotion of (layer 0, expert 2) from SSD.
        cache.apply(promote({promotion(10, 0, 2)}));
        auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 10);
        CHECK(results[0].status == Status::done);
        CHECK(cache.slot(0, 2) == 1);
        for (std::uint32_t m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, 1) == fix.expected_pages(0, m, 2));
        }
        CHECK(cache.stats().from_host == 0);

        // Out-of-range scale error on (layer 1, expert 2) fails with message naming the matrix.
        cache.apply(promote({promotion(11, 1, 2)}));
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 11);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(1, 2) == -1);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].first == "promotion_failed");
        CHECK(warnings[0].second.find("ffn_up_exps.weight") != std::string::npos);
        CHECK(warnings[0].second.find("254") != std::string::npos);

        // Injected read error on shard 2 fails cleanly.
        reader.fail_shard.store(2);
        cache.apply(promote({promotion(12, 1, 0)}));
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(1, 0) == -1);
        REQUIRE(warnings.size() == 2);
        CHECK(warnings[1].second.find("ffn_down_exps.weight") != std::string::npos);
        reader.fail_shard.store(-1);

        // Cancellation mid-promotion while blocked on shard 1.
        reader.hold_shard.store(1);
        cache.apply(promote({promotion(13, 1, 0)}));
        reader.wait_held();
        cache.apply({{}, {}, {}, {13}});
        reader.release();
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 13);
        CHECK(results[0].status == Status::cancelled);
        CHECK(cache.slot(1, 0) == -1);
    }

    TEST_CASE("gguf_cache: SSD path converts multi-shard heterogeneous mixed-quant GgufSet to bfp8_b across parts") {
        // Unsloth-like mixed quants: layer 0 has Q4_K/Q6_K/Q8_0, layer 1 has MXFP4/BF16/F16.
        MultiShardFixture fix(
            "gguf-ssd-mixed",
            {{{gguf::Type::Q4_K, gguf::Type::Q6_K, gguf::Type::Q8_0},
              {gguf::Type::MXFP4, gguf::Type::BF16, gguf::Type::F16}}},
            /*corrupt_l1_e2_up=*/true);
        const GgufSet set(fix.shard0);
        REQUIRE(set.shard_count() == 3);
        REQUIRE(!set.all_experts_mxfp4());

        reader::Reader disk_reader(set, reader::ReaderConfig{});
        auto base_reader = ttiom::cache::make_reader_expert_reader(disk_reader);
        InstrumentedReader reader(*base_reader);
        FakeWriter writer;

        std::vector<std::pair<std::string, std::string>> warnings;
        auto config = host_config();
        // Force multiple strip-aligned parts per matrix so in_offset != out_offset is exercised.
        config.part_bytes = kUnit;  // 69,632 B (each matrix outputs 8 strips * 8,704 B = 69,632 B; BF16 input is
                                    // 131,072 B across 2 parts!)
        config.warn = [&](std::string_view code, std::string_view msg) { warnings.emplace_back(code, msg); };

        const auto placement = make_placement({2, 2}, {{0, 0}, {1, 0}});
        ExpertCache cache(set, placement, config, writer, reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        const auto init_results = cache.commit();
        REQUIRE(init_results.size() == 2);
        for (const auto& r : init_results) {
            CHECK(r.status == Status::done);
        }

        CHECK(warnings.empty());
        for (std::uint32_t m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, 0) == fix.expected_pages(0, m, 0));
            CHECK(writer.slot_bytes(1, m, 0) == fix.expected_pages(1, m, 0));
        }

        // Non-finite BF16 (+Inf) on (layer 1, expert 2) fails with message naming the matrix.
        cache.apply(promote({promotion(30, 1, 2)}));
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 30);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(1, 2) == -1);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].first == "promotion_failed");
        CHECK(warnings[0].second.find("ffn_up_exps.weight") != std::string::npos);
        CHECK(warnings[0].second.find("non-finite") != std::string::npos);
    }

    TEST_CASE(
        "gguf_cache: HostCopy RAM path converts MXFP4 and mixed-quant bfp8_b with zero SSD reads and cancels cleanly") {
        for (const bool mixed : {false, true}) {
            CAPTURE(mixed);
            const std::array<std::array<gguf::Type, 3>, 2> types =
                mixed
                    ? std::array<
                          std::array<gguf::Type, 3>,
                          2>{{{gguf::Type::Q4_K, gguf::Type::Q6_K, gguf::Type::Q8_0}, {gguf::Type::MXFP4, gguf::Type::BF16, gguf::Type::F16}}}
                    : std::array<std::array<gguf::Type, 3>, 2>{
                          {{gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
                           {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4}}};
            MultiShardFixture fix(mixed ? "gguf-ram-mixed" : "gguf-ram-mxfp4", types);
            const GgufSet set(fix.shard0);

            reader::Reader disk_reader(set, reader::ReaderConfig{});
            auto base_reader = ttiom::cache::make_reader_expert_reader(disk_reader);
            InstrumentedReader reader(*base_reader);
            FakeWriter writer;

            std::vector<std::pair<std::string, std::string>> warnings;
            auto config = host_config();
            config.part_bytes = kUnit;
            config.write_bytes = 4 * kCodedPageBytes;
            config.warn = [&](std::string_view code, std::string_view msg) { warnings.emplace_back(code, msg); };

            ExpertCache cache(set, make_placement({2, 2}), config, writer, reader);

            // Verify staging accounting matches Pipeline::allocated_staging_bytes().
            const Pipeline probe_pipeline(config, writer, reader);
            CHECK(ExpertCache::staging_bytes(config) == probe_pipeline.allocated_staging_bytes());

            // Promote (layer 0, expert 1) and (layer 1, expert 1) from raw GGUF HostCopy.
            for (std::uint32_t l = 0; l < 2; ++l) {
                const std::uint32_t id = 20 + l;
                const std::vector<std::byte> copy_bytes = fix.host_copy_bytes(l, 1);
                const std::vector<std::byte> copy_snapshot = copy_bytes;
                const std::array<ttiom::cache::HostCopy, 1> copies = {{{id, copy_bytes}}};
                cache.apply(promote({promotion(id, static_cast<int>(l), 1)}), copies);

                const auto results = commit_until(cache, 1);
                REQUIRE(results.size() == 1);
                CHECK(results[0].id == id);
                CHECK(results[0].status == Status::done);
                CHECK(results[0].read_ms == 0.0F);
                CHECK(reader.submit_count.load() == 0);
                CHECK(cache.slot(static_cast<int>(l), 1) == 0);
                CHECK(copy_bytes == copy_snapshot);  // HostCopy never mutated
                for (std::uint32_t m = 0; m < 3; ++m) {
                    CHECK(
                        writer.slot_bytes(static_cast<int>(l), static_cast<int>(m), 0) == fix.expected_pages(l, m, 1));
                }
            }
            CHECK(cache.stats().from_host == 2);

            // Wrong HostCopy size is rejected before any change.
            const std::vector<std::byte> valid_copy = fix.host_copy_bytes(0, 2);
            std::vector<std::byte> bad_size(valid_copy.size() - 1);
            const std::array<ttiom::cache::HostCopy, 1> bad_copies = {{{25, bad_size}}};
            CHECK_THROWS_AS(cache.apply(promote({promotion(25, 0, 2)}), bad_copies), std::invalid_argument);

            // Mid-copy cancellation: block on the first write call of (layer 1, expert 2), cancel, release.
            std::mutex mu;
            std::condition_variable cv;
            bool in_write = false;
            bool release_write = false;
            std::atomic<int> write_calls{0};
            writer.before_write = [&](int layer, int /*slot*/) {
                if (layer != 1) {
                    return;
                }
                if (++write_calls == 1) {
                    std::unique_lock lock(mu);
                    in_write = true;
                    cv.notify_all();
                    cv.wait(lock, [&] { return release_write; });
                }
            };

            const std::vector<std::byte> cancel_copy = fix.host_copy_bytes(1, 2);
            const std::array<ttiom::cache::HostCopy, 1> cancel_copies = {{{26, cancel_copy}}};
            cache.apply(promote({promotion(26, 1, 2)}), cancel_copies);
            {
                std::unique_lock lock(mu);
                cv.wait(lock, [&] { return in_write; });
            }
            cache.apply({{}, {}, {}, {26}});
            {
                std::lock_guard lock(mu);
                release_write = true;
            }
            cv.notify_all();

            const auto results = commit_until(cache, 1);
            REQUIRE(results.size() == 1);
            CHECK(results[0].id == 26);
            CHECK(results[0].status == Status::cancelled);
            CHECK(cache.slot(1, 2) == -1);
            CHECK(reader.submit_count.load() == 0);
            CHECK(write_calls.load() == 1);  // stopped at the very next write-call boundary
        }
    }
}
