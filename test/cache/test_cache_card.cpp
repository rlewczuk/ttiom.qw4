// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "cache/pipeline.hpp"
#include "cache_test.hpp"
#include "device_fixture.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/drafter_experts.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/reader/reader.hpp"

namespace {

using namespace ttiom;

std::filesystem::path loader_fixture(const std::string& rel) {
    return std::filesystem::path(TTIOM_LOADER_FIXTURES) / rel;
}

std::string card_fixture_rel(const char* key) {
    std::ifstream f(loader_fixture("record.json"));
    REQUIRE(f.good());
    const auto rec = nlohmann::json::parse(f);
    return rec.at("card").at(key).get<std::string>();
}

std::vector<std::byte> read_slot_bytes(const ttnn::Tensor& slot_tensor, std::uint32_t slot, std::uint64_t slot_bytes) {
    const auto words = slot_tensor.cpu().to_vector<std::uint32_t>();
    const std::size_t slot_words = static_cast<std::size_t>(slot_bytes / 4U);
    REQUIRE(words.size() >= static_cast<std::size_t>(slot + 1U) * slot_words);
    std::vector<std::byte> out(static_cast<std::size_t>(slot_bytes));
    std::memcpy(out.data(), words.data() + static_cast<std::size_t>(slot) * slot_words, out.size());
    return out;
}

void verify_card_expert_upload(
    const char* fixture_key,
    moe::DeviceMode expected_mode,
    moe::HotKernel expected_kernel,
    std::uint32_t expected_page_words) {
    const auto path = loader_fixture(card_fixture_rel(fixture_key));
    const GgufSet set(path);
    REQUIRE(set.is_card_file());

    const moe::DeviceForm form = moe::make_device_form(set);
    CHECK(form.mode == expected_mode);
    CHECK(form.hot == expected_kernel);

    ttnn::MeshDevice& dev = test::dense::device();
    reader::Reader reader(set, reader::ReaderConfig{});
    auto exp_reader = cache::make_reader_expert_reader(reader);

    const int n_layers = set.layers();
    placement::CardPlacement placement{};
    placement.slots.assign(static_cast<std::size_t>(n_layers), 0U);
    placement.slots[0] = 3U;  // 2 initial loads from SSD + 1 HostCopy Promotion
    placement.loads.push_back(placement::Promotion{.id = 1, .layer = 0, .expert = 0, .replaces = -1});
    placement.loads.push_back(placement::Promotion{.id = 2, .layer = 0, .expert = 1, .replaces = -1});

    ExpertCacheConfig cfg{};
    ExpertCache cache(dev, set, placement, cfg, *exp_reader);
    cache.start_initial_load({});
    cache.wait_initial_load();
    (void)cache.commit();

    CHECK(cache.slot(0, 0) == 0);
    CHECK(cache.slot(0, 1) == 1);

    // Check slot tensor shape [1, count, P, expected_page_words] and bit-exact SSD O_DIRECT upload.
    const SlotTensors& st = cache.slots(0);
    CHECK(st.count == 3);
    CHECK(st.gate.logical_shape()[3] == expected_page_words);
    CHECK(st.up.logical_shape()[3] == expected_page_words);
    CHECK(st.down.logical_shape()[3] == expected_page_words);

    io::AlignedBuffer tmp;
    constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
    const auto check_slot_exact = [&](const SlotTensors& tensors, int layer, int slot, int expert) {
        const std::array<const ttnn::Tensor*, 3> ts = {&tensors.gate, &tensors.up, &tensors.down};
        for (int m = 0; m < 3; ++m) {
            const FileRange r = set.expert_slice(layer, kMats[m], expert);
            const auto expected = set.read(r, tmp);
            const auto got = read_slot_bytes(*ts[m], static_cast<std::uint32_t>(slot), r.size);
            REQUIRE(got.size() == expected.size());
            CHECK(std::memcmp(got.data(), expected.data(), got.size()) == 0);
        }
    };
    check_slot_exact(st, 0, 0, 0);
    check_slot_exact(st, 0, 1, 1);

    // HostCopy Promotion for expert 2 into slot 2 (zero CPU conversion).
    std::vector<std::byte> host_copy;
    for (int m = 0; m < 3; ++m) {
        const auto s = set.read(set.expert_slice(0, kMats[m], 2), tmp);
        host_copy.insert(host_copy.end(), s.begin(), s.end());
    }
    placement::Decisions dec{};
    dec.promote.push_back(placement::Promotion{.id = 3, .layer = 0, .expert = 2, .replaces = -1});
    const std::array<cache::HostCopy, 1> copies{cache::HostCopy{.id = 3, .bytes = host_copy}};
    cache.apply(dec, copies);
    std::vector<placement::Result> results;
    for (int iter = 0; iter < 500 && results.empty(); ++iter) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        results = cache.commit();
    }
    REQUIRE(results.size() == 1);
    CHECK(results[0].status == placement::Result::Status::done);
    CHECK(cache.slot(0, 2) == 2);
    check_slot_exact(st, 0, 2, 2);

    // DrafterExperts straight copy (layer D = n_layers).
    REQUIRE(set.drafter_layer().has_value());
    moe::MoeShape shape{};
    shape.backbone_layers = set.layers();
    shape.drafter_layers = 1;
    shape.experts = set.experts();
    shape.k = 2;
    shape.dim = static_cast<int>(set.hidden_size());
    shape.inter = static_cast<int>(set.intermediate_size());
    const DrafterExperts drafter(dev, set, shape);
    CHECK(drafter.form().mode == expected_mode);
    CHECK(drafter.form().hot == expected_kernel);
    CHECK(drafter.slots().gate.logical_shape()[3] == expected_page_words);
    check_slot_exact(drafter.slots(), *set.drafter_layer(), 0, 0);
    check_slot_exact(drafter.slots(), *set.drafter_layer(), set.experts() - 1, set.experts() - 1);
}

class ContiguousRecordingWriter final : public cache::SlotWriter {
public:
    struct ContiguousCall {
        std::uint16_t layer;
        int matrix;
        std::uint16_t first_slot;
        std::uint16_t slot_count;
        std::uint64_t slot_bytes;
        std::size_t bytes;
    };
    struct WriteCall {
        std::uint16_t layer;
        int matrix;
        std::uint16_t slot;
        std::uint64_t offset;
        std::size_t bytes;
    };

    void wait_free(std::uint16_t, std::uint16_t) override {}
    void write(
        std::uint16_t layer,
        int matrix,
        std::uint16_t slot,
        std::uint64_t offset,
        std::span<const std::byte> bytes) override {
        std::lock_guard lock(mu_);
        writes_.push_back({layer, matrix, slot, offset, bytes.size()});
        auto& dst = slots_[{layer, matrix, slot}];
        if (dst.size() < offset + bytes.size()) {
            dst.resize(offset + bytes.size());
        }
        std::copy(bytes.begin(), bytes.end(), dst.begin() + static_cast<std::ptrdiff_t>(offset));
    }
    void write_contiguous(
        std::uint16_t layer,
        int matrix,
        std::uint16_t first_slot,
        std::uint16_t slot_count,
        std::uint64_t slot_bytes,
        std::span<const std::byte> bytes) override {
        {
            std::lock_guard lock(mu_);
            contiguous_.push_back({layer, matrix, first_slot, slot_count, slot_bytes, bytes.size()});
        }
        SlotWriter::write_contiguous(layer, matrix, first_slot, slot_count, slot_bytes, bytes);
    }
    void ready(std::uint32_t id) override {
        std::lock_guard lock(mu_);
        ready_ids_.push_back(id);
    }
    void freed(std::uint16_t, std::uint16_t) override {}
    void made_hot(std::uint32_t id) override {
        std::lock_guard lock(mu_);
        made_hot_ids_.push_back(id);
    }
    void dropped(std::uint32_t id) override {
        std::lock_guard lock(mu_);
        dropped_ids_.push_back(id);
    }

    std::vector<ContiguousCall> contiguous() const {
        std::lock_guard lock(mu_);
        return contiguous_;
    }
    std::vector<WriteCall> writes() const {
        std::lock_guard lock(mu_);
        return writes_;
    }
    std::vector<std::uint32_t> ready_ids() const {
        std::lock_guard lock(mu_);
        return ready_ids_;
    }
    std::vector<std::uint32_t> made_hot_ids() const {
        std::lock_guard lock(mu_);
        return made_hot_ids_;
    }
    std::vector<std::byte> slot_bytes(int layer, int matrix, int slot) const {
        std::lock_guard lock(mu_);
        auto it = slots_.find({layer, matrix, slot});
        return it == slots_.end() ? std::vector<std::byte>{} : it->second;
    }

private:
    mutable std::mutex mu_;
    std::vector<ContiguousCall> contiguous_;
    std::vector<WriteCall> writes_;
    std::vector<std::uint32_t> ready_ids_;
    std::vector<std::uint32_t> made_hot_ids_;
    std::vector<std::uint32_t> dropped_ids_;
    std::map<std::tuple<int, int, int>, std::vector<std::byte>> slots_;
};

class HoldSubmitReader final : public cache::ExpertReader {
public:
    explicit HoldSubmitReader(cache::ExpertReader& inner) : inner_(inner) {}

    void hold_submits() {
        std::lock_guard lock(mu_);
        hold_ = true;
    }
    void release_submits() {
        {
            std::lock_guard lock(mu_);
            hold_ = false;
        }
        cv_.notify_all();
    }
    bool wait_held_submit(std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return held_ > 0; });
    }

    cache::Ticket submit(std::uint64_t offset, std::span<std::byte> dst) override {
        wait_if_held();
        return inner_.submit(offset, dst);
    }
    cache::Ticket submit(FileRange range, std::span<std::byte> dst) override {
        wait_if_held();
        return inner_.submit(range, dst);
    }
    cache::PartRead wait(cache::Ticket t) override { return inner_.wait(t); }
    void cancel(cache::Ticket t) override { inner_.cancel(t); }

private:
    void wait_if_held() {
        std::unique_lock lock(mu_);
        if (!hold_) {
            return;
        }
        ++held_;
        cv_.notify_all();
        const bool released = cv_.wait_for(lock, test::cache::kHoldLimit, [&] { return !hold_; });
        --held_;
        if (!released) {
            throw std::runtime_error("HoldSubmitReader: submit held for over 30 s");
        }
    }

    cache::ExpertReader& inner_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool hold_ = false;
    std::size_t held_ = 0;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("card cache host: interleaved initial loads coalesce into write_contiguous batches") {
        const auto path = loader_fixture(card_fixture_rel("bfp4_single"));
        const GgufSet set(path);
        REQUIRE(set.is_card_file());
        const int layers = std::min(set.layers(), 2);
        const int experts = set.experts();
        REQUIRE(layers >= 2);
        REQUIRE(experts >= 4);

        placement::CardPlacement placement{};
        placement.slots.assign(static_cast<std::size_t>(set.layers()), 0U);
        for (int l = 0; l < layers; ++l) {
            placement.slots[static_cast<std::size_t>(l)] = static_cast<std::uint16_t>(experts);
        }
        // Interleave layers in placement.loads (e=0 for all layers, then e=1, ...), matching real Policy output.
        std::uint32_t id = 1;
        for (int e = 0; e < experts; ++e) {
            for (int l = 0; l < layers; ++l) {
                placement.loads.push_back(placement::Promotion{
                    .id = id++,
                    .layer = static_cast<std::uint16_t>(l),
                    .expert = static_cast<placement::Expert>(e),
                    .replaces = -1});
            }
        }

        ContiguousRecordingWriter writer;
        test::cache::RealReader reader(0, path);
        ExpertCacheConfig cfg{};
        std::atomic<int> active_uploads{0};
        std::atomic<bool> upload_underflow{false};
        cfg.upload = [&](bool uploading) {
            const int prev = active_uploads.fetch_add(uploading ? 1 : -1);
            if (!uploading && prev <= 0) {
                upload_underflow.store(true);
            }
        };

        ExpertCache cache(set, placement, cfg, writer, reader);
        InitialLoadReport report{};
        cache.start_initial_load([&](const InitialLoadReport& r) { report = r; });
        cache.wait_initial_load();
        const auto results = cache.commit();

        CHECK(report.experts == static_cast<std::uint32_t>(layers * experts));
        CHECK(report.failed == 0);
        CHECK(results.size() == static_cast<std::size_t>(layers * experts));
        CHECK(active_uploads.load() == 0);
        CHECK_FALSE(upload_underflow.load());

        // Each layer's contiguous experts coalesce into 3 write_contiguous calls (gate, up, down) and 1 ready event.
        const auto contig = writer.contiguous();
        CHECK(contig.size() == static_cast<std::size_t>(layers * 3));
        for (const auto& c : contig) {
            CHECK(c.first_slot == 0);
            CHECK(c.slot_count == static_cast<std::uint16_t>(experts));
        }
        CHECK(writer.ready_ids().size() == static_cast<std::size_t>(layers));
        CHECK(writer.made_hot_ids() == writer.ready_ids());

        // Verify slot mapping and bit-exact bytes for every (layer, expert, matrix).
        io::AlignedBuffer tmp;
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (int l = 0; l < layers; ++l) {
            for (int e = 0; e < experts; ++e) {
                CHECK(cache.slot(l, e) == e);
                for (int m = 0; m < 3; ++m) {
                    const auto expected = set.read(set.expert_slice(l, kMats[m], e), tmp);
                    const auto got = writer.slot_bytes(l, m, e);
                    REQUIRE(got.size() == expected.size());
                    CHECK(std::memcmp(got.data(), expected.data(), got.size()) == 0);
                }
            }
        }
    }

    TEST_CASE("card cache host: non-contiguous initial loads fall back to K=1 whole-part writes") {
        const auto path = loader_fixture(card_fixture_rel("bfp4_single"));
        const GgufSet set(path);
        REQUIRE(set.is_card_file());
        REQUIRE(set.experts() >= 4);

        // Reverse order (3, 2, 1, 0): offsets decrease, so no pair is contiguous.
        placement::CardPlacement placement{};
        placement.slots.assign(static_cast<std::size_t>(set.layers()), 0U);
        placement.slots[0] = 4U;
        std::uint32_t id = 1;
        for (int e = 3; e >= 0; --e) {
            placement.loads.push_back(placement::Promotion{
                .id = id++, .layer = 0, .expert = static_cast<placement::Expert>(e), .replaces = -1});
        }

        ContiguousRecordingWriter writer;
        test::cache::RealReader reader(0, path);
        ExpertCacheConfig cfg{};
        // Small write_bytes (1 page): Card File initial loads still issue 1 whole-part write per matrix.
        cfg.write_bytes = 576;

        ExpertCache cache(set, placement, cfg, writer, reader);
        cache.start_initial_load({});
        cache.wait_initial_load();
        const auto results = cache.commit();

        CHECK(results.size() == 4);
        CHECK(writer.contiguous().empty());
        CHECK(writer.writes().size() == 4 * 3);  // 1 write call per (expert, matrix), not sub-chunked to 576 B

        io::AlignedBuffer tmp;
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (int i = 0; i < 4; ++i) {
            const int e = 3 - i;
            CHECK(cache.slot(0, e) == i);
            for (int m = 0; m < 3; ++m) {
                const auto expected = set.read(set.expert_slice(0, kMats[m], e), tmp);
                const auto got = writer.slot_bytes(0, m, i);
                REQUIRE(got.size() == expected.size());
                CHECK(std::memcmp(got.data(), expected.data(), got.size()) == 0);
            }
        }
    }

    TEST_CASE("card cache host: cancel queued, cancel in-flight, and freeze mid-batch") {
        const auto path = loader_fixture(card_fixture_rel("bfp4_single"));
        const GgufSet set(path);
        REQUIRE(set.is_card_file());
        const int layers = std::min(set.layers(), 2);
        const int experts = set.experts();
        REQUIRE(layers >= 2);
        REQUIRE(experts >= 4);

        // Subcase 1: cancel middle id of a queued batch (layer 1) while layer 0 is held in flight.
        {
            placement::CardPlacement placement{};
            placement.slots.assign(static_cast<std::size_t>(set.layers()), 0U);
            placement.slots[0] = static_cast<std::uint16_t>(experts);
            placement.slots[1] = static_cast<std::uint16_t>(experts);
            std::uint32_t id = 1;
            for (int l = 0; l < 2; ++l) {
                for (int e = 0; e < experts; ++e) {
                    placement.loads.push_back(placement::Promotion{
                        .id = id++,
                        .layer = static_cast<std::uint16_t>(l),
                        .expert = static_cast<placement::Expert>(e),
                        .replaces = -1});
                }
            }
            const std::uint32_t queued_mid_id = static_cast<std::uint32_t>(experts + 2);  // layer 1, expert 1

            ContiguousRecordingWriter writer;
            test::cache::RealReader real_reader(0, path);
            HoldSubmitReader reader(real_reader);
            reader.hold_submits();
            ExpertCacheConfig cfg{};
            std::atomic<int> active_uploads{0};
            std::atomic<bool> upload_underflow{false};
            cfg.upload = [&](bool uploading) {
                const int prev = active_uploads.fetch_add(uploading ? 1 : -1);
                if (!uploading && prev <= 0) {
                    upload_underflow.store(true);
                }
            };

            ExpertCache cache(set, placement, cfg, writer, reader);
            InitialLoadReport report{};
            cache.start_initial_load([&](const InitialLoadReport& r) { report = r; });
            // Layer 0's batch is in flight blocked at submit(); layer 1's batch is still queued.
            REQUIRE(reader.wait_held_submit());

            // Cancel middle id of layer 1's queued batch.
            placement::Decisions dec{};
            dec.cancel.push_back(queued_mid_id);
            cache.apply(dec);
            // Cancel an id of layer 0's in-flight batch.
            placement::Decisions dec2{};
            dec2.cancel.push_back(1);
            cache.apply(dec2);

            reader.release_submits();
            cache.wait_initial_load();
            const auto results = cache.commit();

            CHECK(results.size() == static_cast<std::size_t>(2 * experts));
            CHECK(report.experts == static_cast<std::uint32_t>(experts - 1));
            CHECK(report.failed == static_cast<std::uint32_t>(experts + 1));
            CHECK(active_uploads.load() == 0);
            CHECK_FALSE(upload_underflow.load());

            // Layer 1's remaining experts (0, 2, 3...) landed with exact bytes; expert 1 is Cold.
            CHECK(cache.slot(1, 1) == -1);
            io::AlignedBuffer tmp;
            constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
            for (int e = 0; e < experts; ++e) {
                if (e == 1) {
                    continue;
                }
                CHECK(cache.slot(1, e) == e);
                for (int m = 0; m < 3; ++m) {
                    const auto expected = set.read(set.expert_slice(1, kMats[m], e), tmp);
                    const auto got = writer.slot_bytes(1, m, e);
                    REQUIRE(got.size() == expected.size());
                    CHECK(std::memcmp(got.data(), expected.data(), got.size()) == 0);
                }
            }
        }

        // Subcase 2: freeze() mid-batch.
        {
            placement::CardPlacement placement{};
            placement.slots.assign(static_cast<std::size_t>(set.layers()), 0U);
            placement.slots[0] = static_cast<std::uint16_t>(experts);
            placement.slots[1] = static_cast<std::uint16_t>(experts);
            std::uint32_t id = 1;
            for (int l = 0; l < 2; ++l) {
                for (int e = 0; e < experts; ++e) {
                    placement.loads.push_back(placement::Promotion{
                        .id = id++,
                        .layer = static_cast<std::uint16_t>(l),
                        .expert = static_cast<placement::Expert>(e),
                        .replaces = -1});
                }
            }

            ContiguousRecordingWriter writer;
            test::cache::RealReader real_reader(0, path);
            HoldSubmitReader reader(real_reader);
            reader.hold_submits();
            ExpertCacheConfig cfg{};
            std::atomic<int> active_uploads{0};
            std::atomic<bool> upload_underflow{false};
            cfg.upload = [&](bool uploading) {
                const int prev = active_uploads.fetch_add(uploading ? 1 : -1);
                if (!uploading && prev <= 0) {
                    upload_underflow.store(true);
                }
            };

            ExpertCache cache(set, placement, cfg, writer, reader);
            InitialLoadReport report{};
            cache.start_initial_load([&](const InitialLoadReport& r) { report = r; });
            REQUIRE(reader.wait_held_submit());
            cache.freeze();
            reader.release_submits();
            cache.wait_initial_load();
            const auto results = cache.commit();

            CHECK(results.size() == static_cast<std::size_t>(2 * experts));
            CHECK(report.experts == 0);
            CHECK(report.failed == static_cast<std::uint32_t>(2 * experts));
            CHECK(active_uploads.load() == 0);
            CHECK_FALSE(upload_underflow.load());
        }
    }

    TEST_CASE("card cache host: staging_bytes and allocated_staging_bytes unchanged") {
        ExpertCacheConfig cfg{};
        CHECK(
            ExpertCache::staging_bytes(cfg) == std::uint64_t{cache::detail::Pipeline::staging_buffers + 1} *
                                                   cache::detail::Pipeline::part_unit(cfg.part_bytes));
        ContiguousRecordingWriter writer;
        test::cache::RealReader reader(0, loader_fixture(card_fixture_rel("bfp4_single")));
        const cache::detail::Pipeline pipeline(cfg, writer, reader, 576U, false);
        CHECK(
            pipeline.allocated_staging_bytes() == std::uint64_t{cache::detail::Pipeline::staging_buffers} *
                                                      cache::detail::Pipeline::part_unit(cfg.part_bytes, 576U));
    }
}

TEST_SUITE("card_device") {
    TEST_CASE("card cache: TTIOM_BFP4_B straight copy via SSD, HostCopy, and DrafterExperts") {
        verify_card_expert_upload(
            "bfp4_single",
            moe::DeviceMode::bfp4_native,
            static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul),
            ops::kBfp4PageWords);
    }

    TEST_CASE("card cache: TTIOM_BFP4_B multi-expert interleaved initial load batches bit-exact on device") {
        const auto path = loader_fixture(card_fixture_rel("bfp4_single"));
        const GgufSet set(path);
        REQUIRE(set.is_card_file());
        const int layers = std::min(set.layers(), 2);
        const int experts = set.experts();
        REQUIRE(layers >= 2);
        REQUIRE(experts >= 4);

        ttnn::MeshDevice& dev = test::dense::device();
        reader::Reader reader(set, reader::ReaderConfig{});
        auto exp_reader = cache::make_reader_expert_reader(reader);

        placement::CardPlacement placement{};
        placement.slots.assign(static_cast<std::size_t>(set.layers()), 0U);
        for (int l = 0; l < layers; ++l) {
            placement.slots[static_cast<std::size_t>(l)] = static_cast<std::uint16_t>(experts);
        }
        std::uint32_t id = 1;
        for (int e = 0; e < experts; ++e) {
            for (int l = 0; l < layers; ++l) {
                placement.loads.push_back(placement::Promotion{
                    .id = id++,
                    .layer = static_cast<std::uint16_t>(l),
                    .expert = static_cast<placement::Expert>(e),
                    .replaces = -1});
            }
        }

        ExpertCacheConfig cfg{};
        ExpertCache cache(dev, set, placement, cfg, *exp_reader);
        cache.start_initial_load({});
        cache.wait_initial_load();
        const auto results = cache.commit();
        REQUIRE(results.size() == static_cast<std::size_t>(layers * experts));
        for (const auto& r : results) {
            CHECK(r.status == placement::Result::Status::done);
        }

        io::AlignedBuffer tmp;
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (int l = 0; l < layers; ++l) {
            const SlotTensors& st = cache.slots(l);
            const std::array<const ttnn::Tensor*, 3> ts = {&st.gate, &st.up, &st.down};
            for (int e = 0; e < experts; ++e) {
                CHECK(cache.slot(l, e) == e);
                for (int m = 0; m < 3; ++m) {
                    const FileRange r = set.expert_slice(l, kMats[m], e);
                    const auto expected = set.read(r, tmp);
                    const auto got = read_slot_bytes(*ts[m], static_cast<std::uint32_t>(e), r.size);
                    REQUIRE(got.size() == expected.size());
                    CHECK(std::memcmp(got.data(), expected.data(), got.size()) == 0);
                }
            }
        }
    }

    TEST_CASE("card cache: TTIOM_MXFP4_CODED straight copy via SSD, HostCopy, and DrafterExperts") {
        verify_card_expert_upload("mxfp4_single", moe::DeviceMode::bfp4_b, &ops::mxfp4_matmul, 272U);
    }
}
