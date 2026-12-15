// SPDX-License-Identifier: Apache-2.0

// End-to-end device test of the GgufSet engine pipeline (Config, open_host_form, make_device_form, Replicas, Reader,
// open_usage_profile, ledger_inputs, MoeStep + ExpertCache + HostCache + HotExpertFfn) on both an all-MXFP4 fixture
// (bfp4_b) and a mixed Q8_0/BF16 fixture (bfp8_b).

#include <doctest/doctest.h>
#include <sched.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "device_fixture.hpp"
#include "engine/memory_ledger.hpp"
#include "open_device_listener.hpp"
#include "support/mini_gguf.hpp"
#include "temp_dir.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace {

using ttiom::GgufSet;
using ttiom::MoeStep;
using ttiom::engine::Config;
using ttiom::engine::ConfigOptions;
using ttiom::engine::DeviceParams;
using ttiom::test::TempDir;
using ttiom::test::engine::MiniGgufSpec;
using ttiom::test::engine::write_mini_gguf;

constexpr ttiom::moe::MoeShape kShape{.layers = 2, .experts = 4, .k = 2, .dim = 64, .inter = 64, .swiglu_limit = 0.0f};
constexpr int kDecodeRows = 32;
constexpr int kChunkRows = 64;

void run_gguf_device_pipeline(
    ttnn::MeshDevice& device,
    const std::filesystem::path& gguf_path,
    ttiom::moe::DeviceMode expected_mode,
    const char* expected_device_form) {
    ConfigOptions co;
    co.check_gguf = true;
    Config cfg(co);
    cfg.apply_model(gguf_path);
    cfg.apply_set("prefill.chunk_tokens=64");
    cfg.apply_set("memory.lock_host_variants=false");
    cfg.apply_set("placement.profile.read_only=true");
    cfg.apply_set("reproducible=true");
    cfg.finish();

    std::ostringstream os;
    cfg.write_config_event(os, 0.0);
    const auto ev = nlohmann::json::parse(os.str());
    CHECK(ev.at("hardware").at("device_form") == expected_device_form);

    DeviceParams p = ttiom::engine::device_params(cfg);
    const GgufSet gguf(p.model);
    const auto form = ttiom::engine::open_host_form(gguf, kShape);
    CHECK(form->copies_feed_promotions());
    const ttiom::moe::DeviceForm device_form = ttiom::moe::make_device_form(gguf);
    CHECK(device_form.mode == expected_mode);

    const auto replicas = ttiom::reader::Replicas::open(gguf, {});
    ttiom::reader::Reader reader(replicas.files(), p.reader);
    nlohmann::json profile_diag;
    const auto profile =
        ttiom::engine::open_usage_profile(p.profile, gguf, kShape, [&](const nlohmann::json& j) { profile_diag = j; });
    CHECK(profile_diag.at("usage_profile").at("shipped") == "uniform");

    const std::uint64_t cap = std::uint64_t{4} << 30;
    const ttiom::engine::LedgerInputs lin =
        ttiom::engine::ledger_inputs(p, cap, ttiom::engine::CapSource::set, gguf, *form, reader);
    CHECK(lin.copies_feed_promotions);
    const ttiom::engine::MemoryLedger ledger = ttiom::engine::split_memory(lin, *profile);

    ttiom::host::ThreadPool pool({.cpus = {0}, .unpinned = 1});
    ttiom::HostCacheConfig hcfg;
    hcfg.lock = false;
    hcfg.layers = static_cast<std::uint16_t>(gguf.layers());
    hcfg.experts = static_cast<std::uint16_t>(gguf.experts());

    // Split Hot and Cold: 2 Hot slots per layer out of 4 experts exercises both Hot and Cold paths.
    ttiom::placement::CardPlacement forced;
    forced.slots = {2, 2};
    forced.loads = {{1, 0, 0, -1, 0}, {2, 0, 1, -1, 0}, {3, 1, 0, -1, 0}, {4, 1, 1, -1, 0}};
    ttiom::MoeOptions moe_opts = p.moe;
    moe_opts.forced = forced;

    p.cache.warn = [](std::string_view code, std::string_view msg) { FAIL_CHECK(code << ": " << msg); };
    MoeStep moe(
        kShape,
        *form,
        gguf,
        device_form,
        pool,
        p.placement,
        *profile,
        nullptr,
        p.cache,
        reader,
        ledger.host,
        hcfg,
        moe_opts);

    ttiom::dense::Context ctx{
        .device = device,
        .model_dir = nullptr,
        .decode_rows = kDecodeRows,
        .chunk_tokens = kChunkRows,
        .upload = {},
        .upload_sharded = {},
        .sweep_tokens = kChunkRows,
        .engram_layers = {},
        .gguf = &gguf};
    moe.prepare(ctx);
    bool loaded = false;
    moe.load_initial_experts(true, [&](const ttiom::InitialLoadReport& r) {
        loaded = true;
        CHECK(r.failed == 0);
        CHECK(r.experts == 4);
    });
    CHECK(loaded);

    const ttnn::Tensor x_dev = ttnn::zeros(
        ttnn::Shape({1, 1, kDecodeRows, static_cast<std::uint32_t>(kShape.dim)}),
        ttnn::DataType::BFLOAT16,
        ttnn::Layout::TILE,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
    ttnn::Tensor out_dev = ttnn::zeros(
        ttnn::Shape({1, 1, kDecodeRows, static_cast<std::uint32_t>(kShape.dim)}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});

    // Run both a decode step (1 row) and a score window (16 rows) touching both Hot (0) and Cold (2) experts.
    for (const auto& [mode, rows] : std::vector<std::pair<ttiom::dense::Mode, int>>{
             {ttiom::dense::Mode::Decode, 1}, {ttiom::dense::Mode::Score, 16}}) {
        std::vector<std::int32_t> tokens(static_cast<std::size_t>(rows), 1);
        const ttiom::dense::Step step{
            .mode = mode, .tokens = tokens, .start_pos = 0, .logits = ttiom::dense::Logits::None};
        moe.begin(step);
        std::vector<bfloat16> x_host(static_cast<std::size_t>(rows * kShape.dim), bfloat16(0.25f));
        std::vector<std::int32_t> picks;
        std::vector<float> weights;
        for (int r = 0; r < rows; ++r) {
            picks.push_back(0);  // Hot
            picks.push_back(2);  // Cold
            weights.push_back(0.6f);
            weights.push_back(0.4f);
        }
        for (int l = 0; l < kShape.layers; ++l) {
            const ttiom::dense::MoeInput in{
                .step = step,
                .layer = l,
                .rows = rows,
                .k = kShape.k,
                .picks = picks,
                .weights = weights,
                .x_host = [&] { return std::span<const bfloat16>(x_host); }};
            const int variant = moe.route(in);
            const ttiom::dense::MoeDeviceInput din{.layer = l, .x = x_dev, .chunk = 0, .variant = variant};
            moe.hot(din);
            moe.cold(in);
            moe.combine(din, out_dev);
        }
        moe.end(step);
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    const ttiom::MoeCounters counters = moe.counters();
    CHECK(counters.routed_picks == static_cast<std::uint64_t>((1 + 16) * kShape.layers * kShape.k));
    CHECK(counters.hot_picks == static_cast<std::uint64_t>((1 + 16) * kShape.layers));
    CHECK(counters.host_picks + counters.offline_picks == static_cast<std::uint64_t>((1 + 16) * kShape.layers));
}

}  // namespace

TEST_SUITE("device_gguf") {
    TEST_CASE("GgufSet device pipeline: MXFP4 (bfp4_b) and mixed Q8_0/BF16 (bfp8_b) decode + score") {
        TempDir tmp;
        const auto mxfp4 =
            write_mini_gguf(tmp.path("mxfp4.gguf"), {.layers = 2, .experts = 4, .hidden = 64, .intermediate = 64});
        const auto mixed = write_mini_gguf(
            tmp.path("mixed.gguf"),
            {.layers = 2,
             .experts = 4,
             .hidden = 64,
             .intermediate = 64,
             .gate_type = ttiom::gguf::Type::Q8_0,
             .up_type = ttiom::gguf::Type::BF16,
             .down_type = ttiom::gguf::Type::Q8_0});

        auto& device = ttiom::test::dense::device();
        run_gguf_device_pipeline(device, mxfp4, ttiom::moe::DeviceMode::bfp4_b, "mxfp4");
        run_gguf_device_pipeline(device, mixed, ttiom::moe::DeviceMode::bfp8_b, "bfp8_b");
    }
}
