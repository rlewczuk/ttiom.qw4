// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <vector>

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

}  // namespace

TEST_SUITE("card_device") {
    TEST_CASE("card cache: TTIOM_BFP4_B straight copy via SSD, HostCopy, and DrafterExperts") {
        verify_card_expert_upload(
            "bfp4_single",
            moe::DeviceMode::bfp4_native,
            static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul),
            ops::kBfp4PageWords);
    }

    TEST_CASE("card cache: TTIOM_MXFP4_CODED straight copy via SSD, HostCopy, and DrafterExperts") {
        verify_card_expert_upload("mxfp4_single", moe::DeviceMode::bfp4_b, &ops::mxfp4_matmul, 272U);
    }
}
