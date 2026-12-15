// SPDX-License-Identifier: Apache-2.0

// End-to-end device test of the GgufSet engine pipeline (Config, open_host_form, make_device_form, Replicas, Reader,
// open_usage_profile, ledger_inputs, MoeStep + ExpertCache + HostCache + HotExpertFfn) on both an all-MXFP4 fixture
// (bfp4_b) and a mixed Q8_0/BF16 fixture (bfp8_b).

#include <doctest/doctest.h>
#include <sched.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "cache/bfp8_coded.hpp"
#include "cache/mxfp4_coded.hpp"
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
#include "ttiom/loader/io.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/drafter_experts.hpp"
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

constexpr ttiom::moe::MoeShape kShape{
    .backbone_layers = 2, .experts = 4, .k = 2, .dim = 64, .inter = 64, .swiglu_limit = 0.0f};
constexpr int kDecodeRows = 32;
constexpr int kChunkRows = 64;

void run_gguf_device_pipeline(
    ttnn::MeshDevice& device,
    const std::filesystem::path& gguf_path,
    ttiom::moe::DeviceMode expected_mode,
    const char* expected_device_form,
    bool drafter = false) {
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
    ttiom::moe::MoeShape shape = kShape;
    shape.drafter_layers = drafter ? 1 : 0;
    const auto form = ttiom::engine::open_host_form(gguf, kShape);
    CHECK(form->copies_feed_promotions());
    const ttiom::moe::DeviceForm device_form = ttiom::moe::make_device_form(gguf);
    CHECK(device_form.mode == expected_mode);

    const auto replicas = ttiom::reader::Replicas::open(gguf, {});
    ttiom::reader::Reader reader(replicas.files(), p.reader);
    nlohmann::json profile_diag;
    const auto profile =
        ttiom::engine::open_usage_profile(p.profile, gguf, shape, [&](const nlohmann::json& j) { profile_diag = j; });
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
    moe_opts.drafter = drafter ? &gguf : nullptr;

    p.cache.warn = [](std::string_view code, std::string_view msg) { FAIL_CHECK(code << ": " << msg); };
    MoeStep moe(
        shape,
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
        .decode_rows = kDecodeRows,
        .chunk_tokens = kChunkRows,
        .upload = {},
        .upload_sharded = {},
        .sweep_tokens = kChunkRows,
        .engram_layers = {},
        .gguf = &gguf};
    moe.prepare(ctx);
    CHECK((moe.drafter_experts() != nullptr) == drafter);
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
        for (int l = 0; l < kShape.backbone_layers; ++l) {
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
    CHECK(counters.routed_picks == static_cast<std::uint64_t>((1 + 16) * kShape.backbone_layers * kShape.k));
    CHECK(counters.hot_picks == static_cast<std::uint64_t>((1 + 16) * kShape.backbone_layers));
    CHECK(
        counters.host_picks + counters.offline_picks == static_cast<std::uint64_t>((1 + 16) * kShape.backbone_layers));
}

std::vector<std::byte> read_slot(ttnn::MeshDevice& device, const ttnn::Tensor& t, int slot, std::size_t bytes) {
    std::vector<std::byte> out(bytes);
    ttnn::copy_to_host(
        device.mesh_command_queue(0), t, out.data(), tt::tt_metal::BufferRegion(slot * bytes, bytes), true);
    return out;
}

// The host Coded Form of one Drafter expert slice: the Expert Cache's converters.
std::vector<std::byte> coded(const GgufSet& set, ttiom::Matrix m, int expert, bool mxfp4) {
    ttiom::io::AlignedBuffer buf;
    const std::span<const std::byte> raw = set.read(set.expert_slice(*set.drafter_layer(), m, expert), buf);
    const std::size_t cols = m == ttiom::Matrix::down ? set.intermediate_size() : set.hidden_size();
    const std::size_t rows = m == ttiom::Matrix::down ? set.hidden_size() : set.intermediate_size();
    const ttiom::gguf::Type type = set.expert_type(*set.drafter_layer(), m);
    std::vector<std::byte> out(mxfp4 ? raw.size() : (rows / 32) * ttiom::cache::detail::bfp8_strip_bytes(cols));
    const bool ok = mxfp4 ? !ttiom::cache::detail::mxfp4_strips_to_coded(raw, out, cols)
                          : !ttiom::cache::detail::bfp8_strips_from_gguf(type, raw, out, cols);
    REQUIRE(ok);
    return out;
}

}  // namespace

TEST_SUITE("device_gguf") {
    // MTP-LOAD: the Drafter's experts on the device, in their own form, before the Expert Cache's "auto" budget.
    TEST_CASE("DrafterExperts: MXFP4 -> bfp4_b, Q8_0 -> bfp8_b slots equal the host Coded Form; auto budget shrinks") {
        TempDir tmp;
        auto& device = ttiom::test::dense::device();
        ttiom::moe::MoeShape shape = kShape;
        shape.drafter_layers = 1;
        for (const auto type : {ttiom::gguf::Type::MXFP4, ttiom::gguf::Type::Q8_0}) {
            const bool mxfp4 = type == ttiom::gguf::Type::MXFP4;
            CAPTURE(mxfp4);
            // The Backbone stays MXFP4: the Drafter's form is its own.
            const GgufSet set(write_mini_gguf(
                tmp.path(mxfp4 ? "d_mxfp4.gguf" : "d_q8.gguf"),
                {.layers = 2,
                 .experts = 4,
                 .hidden = 64,
                 .intermediate = 64,
                 .drafter = true,
                 .drafter_gate_type = type,
                 .drafter_up_type = type,
                 .drafter_down_type = type}));
            REQUIRE(set.drafter_layer() == 2);
            ttiom::ExpertCacheConfig auto_budget;
            auto_budget.reserve_mib = 0;
            const std::uint64_t before = ttiom::ExpertCache::budgets(device, set, auto_budget).cache_bytes;
            {
                const ttiom::DrafterExperts d(device, set, shape);
                const std::uint64_t after = ttiom::ExpertCache::budgets(device, set, auto_budget).cache_bytes;
                CHECK(d.form().mode == (mxfp4 ? ttiom::moe::DeviceMode::bfp4_b : ttiom::moe::DeviceMode::bfp8_b));
                CHECK(d.slots().count == 4);
                // 64 x 64: 2 x 1 bfp4_b pages or 2 x 2 bfp8_b pages of 1,088 B per matrix.
                const std::size_t page_bytes = mxfp4 ? 2 * 1088 : 4 * 1088;
                CHECK(d.bytes() == 3 * 4 * page_bytes);
                CHECK(before - after >= d.bytes());
                for (int e = 0; e < 4; ++e) {
                    CAPTURE(e);
                    CHECK(
                        read_slot(device, d.slots().gate, e, page_bytes) == coded(set, ttiom::Matrix::gate, e, mxfp4));
                    CHECK(read_slot(device, d.slots().up, e, page_bytes) == coded(set, ttiom::Matrix::up, e, mxfp4));
                    CHECK(
                        read_slot(device, d.slots().down, e, page_bytes) == coded(set, ttiom::Matrix::down, e, mxfp4));
                }
                CHECK(
                    read_slot(device, d.slots().gate, 0, page_bytes) !=
                    read_slot(device, d.slots().gate, 1, page_bytes));
            }
        }
        // Through MoeStep::prepare, with the Backbone's pipeline unchanged.
        const auto with_drafter = write_mini_gguf(
            tmp.path("with_drafter.gguf"),
            {.layers = 2, .experts = 4, .hidden = 64, .intermediate = 64, .drafter = true});
        run_gguf_device_pipeline(device, with_drafter, ttiom::moe::DeviceMode::bfp4_b, "mxfp4", true);
        // Refused before any allocation: no Drafter layer in the MoeShape, other experts, out-of-range experts,
        // another Backbone depth.
        const GgufSet set(with_drafter);
        ttiom::moe::MoeShape other = shape;
        other.experts = 8;
        ttiom::moe::MoeShape zero_experts = shape;
        zero_experts.experts = 0;
        ttiom::moe::MoeShape too_many_experts = shape;
        too_many_experts.experts = std::numeric_limits<std::uint16_t>::max() + 1;
        ttiom::moe::MoeShape deeper = shape;
        deeper.backbone_layers = 3;
        for (const ttiom::moe::MoeShape& s : {kShape, other, zero_experts, too_many_experts, deeper}) {
            CHECK_THROWS_AS(ttiom::DrafterExperts(device, set, s), std::invalid_argument);
        }
        // Converter refusal on m == 1 (ffn_up_exps): throws std::runtime_error cleanly without leaving CQ1 DMA live.
        const auto bad_scale = tmp.path("bad_scale.gguf");
        std::filesystem::copy_file(with_drafter, bad_scale);
        {
            const ttiom::FileRange up_slice = set.expert_slice(2, ttiom::Matrix::up, 0);
            std::fstream f(bad_scale, std::ios::in | std::ios::out | std::ios::binary);
            REQUIRE(f.good());
            f.seekp(static_cast<std::streamoff>(up_slice.offset));
            const char bad = static_cast<char>(0xFF);
            f.write(&bad, 1);
            REQUIRE(f.good());
        }
        const GgufSet bad_set(bad_scale);
        CHECK_THROWS_AS(ttiom::DrafterExperts(device, bad_set, shape), std::runtime_error);
        // Device stays healthy after the aborted constructor.
        CHECK_NOTHROW((void)ttiom::DrafterExperts(device, set, shape));
    }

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
