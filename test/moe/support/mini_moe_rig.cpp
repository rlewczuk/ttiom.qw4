// SPDX-License-Identifier: Apache-2.0

#include "mini_moe_rig.hpp"

#include <sched.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <doctest/doctest.h>

#include <tt-metalium/distributed.hpp>

#include "device_fixture.hpp"
#include "moe/adapters.hpp"
#include "moe/testing.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/reader/replicas.hpp"

namespace ttiom::test::moe {

namespace {

ttiom::moe::MoeShape mini_shape(bool drafter) {
    return ttiom::moe::MoeShape{
        .backbone_layers = kLayers,
        .drafter_layers = drafter ? 1 : 0,
        .experts = kExperts,
        .k = kK,
        .dim = kDim,
        .inter = kInter,
        .swiglu_limit = 0.0F};
}

}  // namespace

std::vector<int> available_cpus(int max_count) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("mini_moe_rig: sched_getaffinity failed");
    }
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE && static_cast<int>(cpus.size()) < max_count; ++c) {
        if (CPU_ISSET(c, &set)) {
            cpus.push_back(c);
        }
    }
    if (cpus.empty()) {
        throw std::runtime_error("mini_moe_rig: no CPUs in affinity mask");
    }
    return cpus;
}

placement::CardPlacement make_initial_placement() {
    placement::CardPlacement p;
    p.slots = {static_cast<std::uint16_t>(kExperts), 11U};
    p.spare = {0U, 1U};
    std::uint32_t next_id = 1;
    for (int e = kExperts - 1; e >= 0; --e) {
        p.loads.push_back(placement::Promotion{
            .id = next_id++, .layer = 0, .expert = static_cast<placement::Expert>(e), .replaces = -1});
    }
    for (int e = 0; e < 10; ++e) {
        p.loads.push_back(placement::Promotion{
            .id = next_id++, .layer = 1, .expert = static_cast<placement::Expert>(e), .replaces = -1});
    }
    return p;
}

ttnn::Tensor make_probs(const std::vector<float>& row) {
    REQUIRE(row.size() == static_cast<std::size_t>(kSlotMapExperts));
    std::vector<float> mat(std::size_t{32} * kSlotMapExperts, 0.0F);
    std::copy(row.begin(), row.end(), mat.begin());
    return ttnn::Tensor::from_vector(
        mat,
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 32, kSlotMapExperts}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{})),
        &dense::device());
}

void finish() { tt::tt_metal::distributed::Finish(dense::device().mesh_command_queue(0)); }

MiniMoeDeviceRig::MiniMoeDeviceRig(
    const GgufSet& gguf, const std::filesystem::path& profile_path, const MiniMoeRigOptions& o) :
    pool(ttiom::host::ThreadPoolOptions{.cpus = available_cpus(2)}),
    profile(placement::UsageProfile::load(
        {.shipped = profile_path,
         .learned = profile_path.parent_path() / "unused.learned",
         .read_only = true,
         .shipped_only = !o.learn_profile,
         .layers = static_cast<std::uint16_t>(kLayers),
         .experts = static_cast<std::uint16_t>(kExperts),
         .drafter_layers = static_cast<std::uint16_t>(o.drafter ? 1 : 0)})),
    device_form(ttiom::moe::make_device_form(gguf)),
    reader(ttiom::reader::Replicas::open(gguf, {}).files(), ttiom::reader::ReaderConfig{}),
    form(ttiom::host::make_host_form(gguf, mini_shape(o.drafter))),
    host_budget([&] {
        std::vector<std::uint64_t> sb;
        sb.reserve(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts));
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                sb.push_back(form->slot_bytes(l, e));
            }
        }
        const ttiom::reader::Pack pack = ttiom::reader::file_pack(form->locate(0, 0).file);
        const auto floor = static_cast<std::uint32_t>(reader.lanes(pack)) + static_cast<std::uint32_t>(pool.size());
        return placement::host_classes(std::uint64_t{16} << 20, sb, floor, profile);
    }()),
    cache_cfg{},
    host_cfg{
        .layers = static_cast<std::uint16_t>(kLayers), .experts = static_cast<std::uint16_t>(kExperts), .lock = false} {
    auto pol = std::make_unique<ScriptedPolicy>(make_initial_placement());
    policy = pol.get();
    const ttiom::moe::MoeShape shape = mini_shape(o.drafter);
    MoeOptions opts;
    opts.fast_path = o.fast_path;
    opts.host_fill = false;
    opts.drafter = o.drafter ? &gguf : nullptr;
    opts.breakdown = &bd;
    auto backend = ttiom::moe::make_backend(shape, *form, gguf, device_form, pool, cache_cfg, reader, host_cfg);
    step = ttiom::moe::testing::make(
        std::move(backend), shape, std::move(pol), profile, o.trace, std::move(opts), host_budget);
    const ttiom::dense::Context ctx{
        .device = dense::device(),
        .decode_rows = kDecodeRows,
        .chunk_tokens = kChunkTokens,
        .sweep_tokens = kChunkTokens,
        .gguf = &gguf};
    step->prepare(ctx);
    step->load_initial_experts(true);
}

}  // namespace ttiom::test::moe
