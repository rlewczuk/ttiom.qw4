// SPDX-License-Identifier: Apache-2.0

// device_params against 002-ENGINE/ENGINE/DEVICE spec § Key mapping and acceptance.md (host items), and
// moe::make_backend on synthetic portable GGUFs.

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>

#include <stdlib.h>  // mkdtemp

#include <bit>
#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "dense/weights.hpp"
#include "ttiom/engine/hardware_defaults.hpp"
#include "engine/memory_ledger.hpp"
#include "engine/probe_writer.hpp"
#include "engine/prompt_cache.hpp"
#include "moe/adapters.hpp"
#include "support/mini_gguf.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/engine/config.hpp"
#include "model/model.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "reader/calibration.hpp"
#include "temp_dir.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

using ttiom::ExpertCacheConfig;
using ttiom::GgufSet;
using ttiom::engine::Config;
using ttiom::engine::ConfigOptions;
using ttiom::engine::CpuTopology;
using ttiom::engine::device_params;
using ttiom::engine::DeviceParams;
using ttiom::engine::make_cold_pool;
using ttiom::engine::slot_floor_failure;
using ttiom::engine::sweeps_run;

namespace {

CpuTopology smt16() {  // this machine: CPU n and n + 16 siblings
    CpuTopology t;
    for (int c = 0; c < 16; ++c) {
        t.cores.push_back({c, c + 16});
    }
    return t;
}

// The built-in defaults, without the hardware table's row (test_config.cpp covers the table).
Config with_sets(std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    ConfigOptions o;
    o.topology = smt16();
    o.model_env = "/env/model.gguf";
    o.check_gguf = false;  // model is a placeholder: no GGUF to read
    o.hardware_rows = &no_rows;
    Config c(o);
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

constexpr std::size_t kMiB = std::size_t{1} << 20;

// The mini Qwen's MoeShape: 2 layers of 4 experts, k 2, dim and inter 64.
constexpr ttiom::moe::MoeShape kMiniQwen{
    .backbone_layers = 2, .experts = 4, .k = 2, .dim = 64, .inter = 64, .swiglu_limit = 0.0F};

// One unpinned worker on the process's first CPU: the Backend only keeps the pool.
ttiom::host::ThreadPool& fixture_pool() {
    static ttiom::host::ThreadPool p = [] {
        cpu_set_t set;
        CPU_ZERO(&set);
        REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
        int cpu = 0;
        while (!CPU_ISSET(cpu, &set)) {
            ++cpu;
        }
        return ttiom::host::ThreadPool({.cpus = {cpu}, .unpinned = 1});
    }();
    return p;
}

// Notices that keep the warnings; the rest is dropped.
struct WarningNotices final : ttiom::engine::Notices {
    std::vector<std::pair<std::string, std::string>> warnings;
    void warning(std::string_view code, std::string_view message) override { warnings.emplace_back(code, message); }
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const nlohmann::json&) override {}
    void memory_ledger(const nlohmann::json&) override {}
};

// make_device_backend's DeviceError message over the model, drafter and spec keys (the mini GGUFs fail before the
// device).
std::string open_error(const std::string& model, const std::string& drafter, WarningNotices& notices, int spec = 0) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    ConfigOptions o;
    o.topology = smt16();
    o.model_env = model;
    o.hardware_rows = &no_rows;
    Config c(o);
    c.apply_set("drafter=" + nlohmann::json(drafter).dump());
    c.apply_set("spec=" + std::to_string(spec));
    c.finish();
    try {
        (void)ttiom::engine::make_device_backend(c, notices);
    } catch (const ttiom::engine::DeviceError& e) {
        return e.what();
    }
    FAIL("no DeviceError");
    return {};
}

void check_store_namespace_isolation(const ttiom::prompt_cache::Key& ns_a, const ttiom::prompt_cache::Key& ns_b) {
    namespace pc = ttiom::prompt_cache;
    REQUIRE(ns_a != ns_b);

    std::vector<std::int32_t> tokens(512);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(100 + i);
    }

    const auto commit_one = [&](pc::Store& store, const pc::Chain& chain, const std::string& id) {
        auto blk = store.allocate(16);
        auto pt = store.allocate(16);
        REQUIRE(blk);
        REQUIRE(pt);
        pc::Turn turn{.id = id, .chain = &chain, .history_end = 512, .prompt_tokens = 512, .kv_tokens = 512};
        turn.objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = std::move(*blk)});
        turn.points.push_back({.position = 512, .kind = pc::PointKind::prompt_end});
        turn.objects.push_back({.kind = pc::ObjectKind::point, .position = 512, .payload = std::move(*pt)});
        REQUIRE(store.commit(std::move(turn)).id == id);
    };

    const pc::Chain chain_a(ns_a, tokens);
    const pc::Chain chain_b(ns_b, tokens);

    // Written under ns_a: hits under ns_a, misses under ns_b.
    pc::Store store_a(ns_a, pc::Config{.host_bytes = 16ull << 20, .block_tokens = 512, .sweeper = false});
    commit_one(store_a, chain_a, "entry-a");
    CHECK(store_a.lookup(chain_a).matched_tokens == 512);
    const pc::Match cross_to_b = store_a.lookup(chain_b);
    CHECK(cross_to_b.matched_tokens == 0);
    CHECK(cross_to_b.hold.empty());

    // Written under ns_b: hits under ns_b, misses under ns_a.
    pc::Store store_b(ns_b, pc::Config{.host_bytes = 16ull << 20, .block_tokens = 512, .sweeper = false});
    commit_one(store_b, chain_b, "entry-b");
    CHECK(store_b.lookup(chain_b).matched_tokens == 512);
    const pc::Match cross_to_a = store_b.lookup(chain_a);
    CHECK(cross_to_a.matched_tokens == 0);
    CHECK(cross_to_a.hold.empty());
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("check_drafter_keys: equal keys pass; a differing key or Drafter layer names both values") {
        using ttiom::test::engine::MiniGgufSpec;
        using ttiom::test::engine::write_mini_gguf;
        const ttiom::test::TempDir tmp;
        const GgufSet model(
            write_mini_gguf(tmp.path("model.gguf"), {.head_count = 16, .recurrent_layers = {true, false}}));
        const auto drafter = [&](const char* name, MiniGgufSpec spec) {
            spec.drafter = true;
            return GgufSet(write_mini_gguf(tmp.path(name), spec), GgufSet::Contents::drafter);
        };
        const auto error = [&](const GgufSet& d) -> std::string {
            try {
                ttiom::engine::check_drafter_keys(model, d);
            } catch (const std::runtime_error& e) {
                return e.what();
            }
            return "";
        };
        // The per-layer array is compared over the Backbone's 2 layers; the Drafter's own element may differ.
        CHECK(error(drafter("same.gguf", {.head_count = 16, .recurrent_layers = {true, false, true}})).empty());
        // Keys the Drafter file lacks are not compared (the MTP-only layout has fewer).
        CHECK(error(drafter("fewer.gguf", {})).empty());
        CHECK(error(drafter("heads.gguf", {.head_count = 8})) == "qwen4exp.attention.head_count: 8, model has 16");
        CHECK(
            error(drafter("recurrent.gguf", {.recurrent_layers = {false, false, false}})) ==
            "qwen4exp.attention.recurrent_layers: [false, false], model has [true, false]");
        CHECK(error(drafter("wide.gguf", {.hidden = 128})) == "qwen4exp.embedding_length: 128, model has 64");
        CHECK(
            error(drafter("inter.gguf", {.intermediate = 128})) ==
            "qwen4exp.expert_feed_forward_length: 128, model has 64");
        CHECK(error(drafter("deep.gguf", {.layers = 3})) == "Drafter layer: 3, model has 2 Backbone layers");
    }

    TEST_CASE("DeviceBackend: step drafter fails before the device opens; no_drafter warns only when spec > 0") {
        using ttiom::test::engine::write_mini_gguf;
        const ttiom::test::TempDir tmp;
        const std::string model = write_mini_gguf(tmp.path("model.gguf")).string();
        {
            WarningNotices notices;
            const std::string wide = write_mini_gguf(tmp.path("wide.gguf"), {.hidden = 128, .drafter = true}).string();
            CHECK(open_error(model, wide, notices) == "drafter: qwen4exp.embedding_length: 128, model has 64");
            CHECK(notices.warnings.empty());
        }
        {
            // No --drafter and no Drafter layer in --model at spec=0: silent, then recipe refuses the mini.
            WarningNotices notices;
            const std::string e = open_error(model, "", notices, 0);
            CHECK(e.rfind("recipe: ", 0) == 0);
            CHECK(notices.warnings.empty());
        }
        {
            // No --drafter and no Drafter layer in --model at spec=3: one no_drafter warning, then recipe refuses.
            WarningNotices notices;
            const std::string e = open_error(model, "", notices, 3);
            CHECK(e.rfind("recipe: ", 0) == 0);
            REQUIRE(notices.warnings.size() == 1);
            CHECK(notices.warnings[0].first == "no_drafter");
            CHECK(notices.warnings[0].second == "no Drafter: no blk.40.* in --model and no --drafter; speculation off");
        }
    }

    TEST_CASE("device_params: CONFIG's defaults") {
        const Config c = with_sets({"model=/nonexistent/qwen4.gguf"});
        const DeviceParams p = device_params(c);
        CHECK(p.model == std::filesystem::path("/nonexistent/qwen4.gguf"));
        CHECK(p.spec == 3);
        CHECK(p.dense.context_length == 131072);
        CHECK(p.dense.chunk_tokens == 2048);
        CHECK(p.dense.drafter_head_vocab == 98304);
        CHECK(p.dense.router_fused);
        CHECK(p.dense.shared_expert_layout == "concurrent");
        CHECK(p.dense.moe_fast_path);
        CHECK(p.moe.fast_path);
        CHECK(p.device.device_id == 0);
        CHECK(p.device.trace_region_bytes == 256 * kMiB);
        CHECK(p.device.command_queues == 2);
        CHECK(p.device.metal_thread_cpus == c.get_cpus("threads.aux_cpus"));
        CHECK(p.step_cpu == c.get_int("threads.step_cpu"));
        CHECK(p.pool.cpus == c.get_cpus("host.cpus"));
        CHECK(p.pool.spin_us == 2000);
        CHECK(p.moe.decode_spin_us == 10000);
        CHECK(p.pool.test_jitter_us == 0);
        CHECK(p.engram.decode_readers == 4);
        CHECK(p.engram.batch_readers == 16);
        CHECK(p.engram.cpus == c.get_cpus("engram.cpus"));
        CHECK(p.host_cache.lock);
        CHECK(p.host_cache.fill_cpus == p.reader.cpus);
        CHECK_FALSE(p.host_cache.fill_cpus.empty());
        CHECK_FALSE(p.cap_mib.has_value());
        CHECK_FALSE(p.cache.budget_mib.has_value());
        CHECK(p.cache.reserve_mib == 600);
        CHECK(p.cache.part_bytes == 4 * kMiB);
        CHECK(p.cache.write_bytes == 256 * 1024);
        CHECK(p.cache.cpus == c.get_cpus("reader.cpus"));
        CHECK_FALSE(p.cache.warn);
        CHECK(p.reader.cpus == c.get_cpus("reader.cpus"));
        CHECK(p.reader.depth.empty());
        CHECK(p.reader.part_bytes == 4 * kMiB);
        CHECK(p.reader.engram_drive_depth == 0);
        CHECK(p.reader.replica_dirs.empty());
        CHECK_FALSE(p.reader.round_robin);
        CHECK(p.reader.cards == std::vector<int>{0});
        CHECK(p.reader.calibration_file.filename() == "reader-calibration.json");
        CHECK_FALSE(p.reader.warn);
        CHECK(p.placement.policy == "tiered");
        CHECK(p.placement.profile.shipped.empty());
        CHECK(p.placement.profile.learned.filename() == "qwen4.usage-profile.learned");
        CHECK(p.placement.trace.empty());
        CHECK(p.profile.shipped == p.placement.profile.shipped);
        CHECK(p.profile.learned == p.placement.profile.learned);
        CHECK_FALSE(p.profile.read_only);
        CHECK_FALSE(p.profile.shipped_only);
        CHECK_FALSE(p.moe.reproducible);
        CHECK(p.moe.overlap);
        CHECK(p.moe.host_fill);
        CHECK(p.moe.fused_experts);
        CHECK(p.dense.moe_fused_experts);
        CHECK_FALSE(p.moe.forced.has_value());
        CHECK_FALSE(p.debug);
        CHECK(p.breakdown);
        CHECK_FALSE(p.sync_segments);
        CHECK(p.dense.breakdown == nullptr);
        CHECK(p.moe.breakdown == nullptr);
        CHECK(p.engram.breakdown == nullptr);
    }

    TEST_CASE("device_params: every key set") {
        const Config c = with_sets({
            "model=/m.gguf",
            "spec=4",
            "context_length=4096",
            "prefill.chunk_tokens=512",
            "reproducible=true",
            "device.id=1",
            "device.trace_region_mib=176",
            "threads.step_cpu=3",
            "threads.aux_cpus=20-23",
            "host.cpus=4-6",
            "host.spin_us=100",
            "host.decode_spin_us=300",
            "engram.decode_readers=2",
            "engram.batch_readers=8",
            "engram.cpus=24-25",
            "memory.lock_host_variants=false",
            "memory.cap_mib=2048",
            "moe.host_fill=false",
            "moe.fused_experts=false",
            "cache.budget_mib=0",
            "cache.reserve_mib=100",
            "cache.write_kib=128",
            "reader.calibration_file=/tmp/cal.json",
            "reader.cpus=9",
            "reader.depth=nvme0n1=3,nvme2n1=8",
            "reader.part_kib=68",
            "reader.engram_drive_depth=2",
            R"(reader.replica_dirs=["/r1","/r2"])",
            "reader.replica_choice=round_robin",
            "placement.policy=static",
            "placement.strata.margin=2.0",
            "placement.profile.shipped=",
            "placement.profile.learned=/tmp/l",
            "placement.profile.read_only=true",
            "placement.trace=/tmp/t",
            "log.level=debug",
            "perf.breakdown=false",
            "perf.sync_segments=true",
            "qwen4.gr.fused=false",
            "qwen4.router.fused=false",
            "qwen4.shared_expert.layout=off",
            "qwen4.drafter.head_vocab=65536",
            "moe.fast_path=false",
        });
        const DeviceParams p = device_params(c);
        CHECK(p.model == std::filesystem::path("/m.gguf"));
        CHECK(p.spec == 4);
        CHECK(p.dense.context_length == 4096);
        CHECK(p.dense.chunk_tokens == 512);
        CHECK_FALSE(p.dense.gr_fused);
        CHECK_FALSE(p.dense.gr_deferred_norm);
        CHECK_FALSE(p.dense.router_fused);
        CHECK(p.dense.shared_expert_layout == "off");
        CHECK(p.dense.drafter_head_vocab == 65536);
        CHECK_FALSE(p.dense.moe_fast_path);
        CHECK_FALSE(p.moe.fast_path);
        CHECK(p.device.device_id == 1);
        CHECK(p.reader.cards == std::vector<int>{1});
        CHECK(p.reader.calibration_file == std::filesystem::path("/tmp/cal.json"));
        CHECK(p.device.trace_region_bytes == 176 * kMiB);
        CHECK(p.device.command_queues == 2);
        CHECK(p.device.metal_thread_cpus == std::vector<int>{20, 21, 22, 23});
        CHECK(p.step_cpu == 3);
        CHECK(p.pool.cpus == std::vector<int>{4, 5, 6});
        CHECK(p.pool.spin_us == 100);
        CHECK(p.moe.decode_spin_us == 300);
        CHECK(p.engram.decode_readers == 2);
        CHECK(p.engram.batch_readers == 8);
        CHECK(p.engram.cpus == std::vector<int>{24, 25});
        CHECK_FALSE(p.host_cache.lock);
        CHECK(p.host_cache.fill_cpus == std::vector<int>{9});
        CHECK(p.cap_mib == std::optional<std::uint64_t>(2048));
        CHECK(p.cache.budget_mib == std::optional<std::uint64_t>(0));
        CHECK(p.cache.reserve_mib == 100);
        CHECK(p.cache.part_bytes == 69632);
        CHECK(p.cache.write_bytes == 131072);
        CHECK(p.cache.cpus == std::vector<int>{9});
        CHECK(p.reader.cpus == std::vector<int>{9});
        CHECK(p.reader.depth == std::vector<std::pair<std::string, int>>{{"nvme0n1", 3}, {"nvme2n1", 8}});
        CHECK(p.reader.part_bytes == 69632);
        CHECK(p.reader.engram_drive_depth == 2);
        CHECK(p.reader.replica_dirs == std::vector<std::filesystem::path>{"/r1", "/r2"});
        CHECK(p.reader.round_robin);
        CHECK(p.placement.policy == "static");
        CHECK(p.placement.strata.margin == doctest::Approx(2.0));
        CHECK(p.placement.profile.shipped.empty());
        CHECK(p.placement.profile.learned == std::filesystem::path("/tmp/l"));
        CHECK(p.placement.trace == std::filesystem::path("/tmp/t"));
        CHECK(p.profile.shipped.empty());
        CHECK(p.profile.learned == std::filesystem::path("/tmp/l"));
        CHECK(p.profile.read_only);
        CHECK(p.profile.shipped_only);  // forced by reproducible
        CHECK(p.moe.reproducible);
        CHECK(p.moe.overlap);
        CHECK_FALSE(p.moe.host_fill);
        CHECK_FALSE(p.moe.fused_experts);
        CHECK_FALSE(p.dense.moe_fused_experts);
        CHECK(p.debug);
        CHECK_FALSE(p.breakdown);
        CHECK(p.sync_segments);
    }

    TEST_CASE("device_params: a budget in MiB and a shipped profile path") {
        const Config c = with_sets({"model=/m.gguf", "cache.budget_mib=5000", "placement.profile.shipped=/s/p"});
        const DeviceParams p = device_params(c);
        CHECK(p.cache.budget_mib == std::optional<std::uint64_t>(5000));
        CHECK(p.profile.shipped == std::filesystem::path("/s/p"));
        CHECK(p.placement.profile.shipped == std::filesystem::path("/s/p"));
        CHECK(!device_params(with_sets({"model=/m.gguf", "cache.budget_mib=5000", "cache.budget_mib=auto"}))
                   .cache.budget_mib.has_value());
    }

    TEST_CASE("device_params: sessions and the per-session context_length") {
        const DeviceParams p = device_params(with_sets({"model=/m.gguf", "sessions=4", "context_length=16384"}));
        CHECK(p.dense.sessions == 4);
        CHECK(p.dense.context_length == 16384);
        CHECK(device_params(with_sets({"model=/m.gguf"})).dense.sessions == 1);
        CHECK(p.sessions == 4);
        CHECK(device_params(with_sets({"model=/m.gguf"})).sessions == 1);
    }

    TEST_CASE("device_params: the KV sets are sessions + prompt_cache.device.sessions while the cache is on") {
        const auto check = [](const DeviceParams& p, int running, int kv) {
            CHECK(p.sessions == running);
            CHECK(p.dense.sessions == kv);
            CHECK(p.dense.active_sessions == running);
        };
        check(device_params(with_sets({"model=/m.gguf"})), 1, 1);
        check(device_params(with_sets({"model=/m.gguf", "prompt_cache.device.sessions=2"})), 1, 3);
        check(device_params(with_sets({"model=/m.gguf", "sessions=4", "prompt_cache.device.sessions=2"})), 4, 6);
        // The cache off: Reproducible Mode without prompt_cache.reproducible, or no host Tier.
        check(device_params(with_sets({"model=/m.gguf", "prompt_cache.device.sessions=2", "reproducible=true"})), 1, 1);
        check(
            device_params(with_sets(
                {"model=/m.gguf", "sessions=2", "prompt_cache.device.sessions=2", "prompt_cache.host.mib=0"})),
            2,
            2);
        check(
            device_params(with_sets(
                {"model=/m.gguf",
                 "prompt_cache.device.sessions=2",
                 "reproducible=true",
                 "prompt_cache.reproducible=true"})),
            1,
            3);
    }

    TEST_CASE("sweeps_run: off only in Reproducible Mode at more than one running session; extra sets do not count") {
        const auto run = [](std::initializer_list<const char*> sets) {
            return sweeps_run(device_params(with_sets(sets)));
        };
        CHECK(run({"model=/m.gguf"}));
        CHECK(run({"model=/m.gguf", "sessions=2"}));
        CHECK(run({"model=/m.gguf", "reproducible=true"}));
        CHECK(run(
            {"model=/m.gguf",
             "reproducible=true",
             "prompt_cache.reproducible=true",
             "prompt_cache.device.sessions=1"}));
        CHECK_FALSE(run({"model=/m.gguf", "reproducible=true", "sessions=2"}));
        CHECK_FALSE(run(
            {"model=/m.gguf",
             "reproducible=true",
             "prompt_cache.reproducible=true",
             "sessions=2",
             "prompt_cache.device.sessions=1"}));
    }

    // docs/adr/014-qw4-mtp.md decision 2: the draw is keyed on the Request's generated-token index, never the
    // Session's position, so a token gets the same draw with speculation on and off.
    TEST_CASE("dense_row_sample: the draw's index is SampleRow::step") {
        const std::vector<std::uint64_t> bits{0b1011, 0};
        const std::vector<ttiom::engine::TokenCount> counts{{.id = 2, .count = 3}, {.id = 7, .count = 1}};
        const ttiom::engine::SampleRow r{
            .session = 3,
            .sampling = {.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1234},
            .step = 17,
            .allowed = bits,
            .penalties = {.presence = 1.5f, .frequency = -0.5f, .counts = counts}};
        std::vector<ttiom::dense::TokenCount> store{{.id = 99, .count = 9}};  // cleared, then refilled
        const ttiom::dense::RowSample e = ttiom::engine::dense_row_sample(r, 5, store);
        CHECK(e.row == 5);
        CHECK(e.index == 17);
        CHECK(e.sampling.temperature == 0.7f);
        CHECK(e.sampling.top_p == 0.9f);
        CHECK(e.sampling.top_k == 40);
        CHECK(e.sampling.seed == 1234);
        CHECK(e.allowed.data() == bits.data());
        CHECK(e.allowed.size() == 2);
        CHECK(e.penalties.presence == 1.5f);
        CHECK(e.penalties.frequency == -0.5f);
        REQUIRE(e.penalties.counts.size() == 2);
        CHECK(e.penalties.counts.data() == store.data());
        CHECK(e.penalties.counts[0].id == 2);
        CHECK(e.penalties.counts[0].count == 3);
        CHECK(e.penalties.counts[1].id == 7);
        CHECK(e.penalties.counts[1].count == 1);

        const ttiom::engine::SampleRow first{.session = 0, .sampling = {}, .step = 0};
        CHECK(ttiom::engine::dense_row_sample(first, 31, store).index == 0);
        CHECK(store.empty());
    }

    // docs/architecture.md § 8.1.1: under "auto", a smallest layer below 2 slots fails startup.
    TEST_CASE("slot_floor_failure: the floor of 2 slots in every layer, under the \"auto\" budget only") {
        const std::optional<std::uint64_t> automatic;
        std::vector<std::uint32_t> layers(40, 2);
        CHECK_FALSE(slot_floor_failure(automatic, 4, 0, 16384, 331.75, layers).has_value());
        std::vector<std::uint32_t> high(40, 15);
        CHECK_FALSE(slot_floor_failure(automatic, 1, 0, 131072, 527.6, high).has_value());

        layers[7] = 1;
        const std::optional<std::string> one = slot_floor_failure(automatic, 30, 0, 131072, 13500.4, layers);
        REQUIRE(one.has_value());
        const std::string& m = *one;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(m.rfind("cache: ", 0) == 0);
        CHECK(m.find("sessions=30") != std::string::npos);
        CHECK(m.find("context_length=131072") != std::string::npos);
        CHECK(m.find("13500 MiB") != std::string::npos);
        CHECK(m.find("79 Expert Cache slots") != std::string::npos);
        CHECK(m.find("(1 in layer 7)") != std::string::npos);
        CHECK(m.find("below the floor of 2 in every layer (80)") != std::string::npos);
        CHECK(m.find("lower sessions or context_length") != std::string::npos);

        std::vector<std::uint32_t> zero(40, 1);
        zero[0] = 0;
        const std::optional<std::string> z = slot_floor_failure(automatic, 32, 0, 131072, 14446.0, zero);
        REQUIRE(z.has_value());
        const std::string& zm = *z;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(zm.find("39 Expert Cache slots (0 in layer 0)") != std::string::npos);

        const std::vector<std::uint32_t> none(40, 0);
        CHECK_FALSE(slot_floor_failure(std::optional<std::uint64_t>(0), 32, 0, 131072, 14446.0, none).has_value());
        CHECK_FALSE(slot_floor_failure(std::optional<std::uint64_t>(5000), 4, 0, 16384, 331.75, none).has_value());

        // Extra KV sets name both keys; their KV is in kv_mib (2 sets at 16K, § 8.2.1: 208.56 MiB).
        const std::optional<std::string> e = slot_floor_failure(automatic, 1, 1, 16384, 208.56, layers);
        REQUIRE(e.has_value());
        const std::string& em = *e;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(
            em.rfind(
                "cache: sessions=1 + prompt_cache.device.sessions=1 KV sets × context_length=16384 take 209 MiB", 0) ==
            0);
        CHECK(em.find("lower sessions, prompt_cache.device.sessions or context_length") != std::string::npos);
        CHECK_FALSE(slot_floor_failure(automatic, 1, 1, 16384, 208.56, high).has_value());
    }

    // engine_startup's first run: "thread pool: ThreadPool: CPU 2 is outside the process's CPU affinity", the Step
    // Thread being pinned to CPU 0 when it built the pool.
    TEST_CASE("make_cold_pool: from a thread pinned to another CPU, which keeps its mask") {
        cpu_set_t allowed;
        REQUIRE(sched_getaffinity(0, sizeof allowed, &allowed) == 0);
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE && cpus.size() < 2; ++c) {
            if (CPU_ISSET(c, &allowed)) {
                cpus.push_back(c);
            }
        }
        if (cpus.size() < 2) {
            MESSAGE("skipped: needs two CPUs in the affinity");
            return;
        }
        bool built = false, restored = false;
        int pool_cpu = -1;
        std::thread([&] {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpus[0], &one);
            REQUIRE(pthread_setaffinity_np(pthread_self(), sizeof one, &one) == 0);
            const auto pool = make_cold_pool({.cpus = {cpus[1]}, .spin_us = 0});
            built = pool != nullptr;
            pool_cpu = pool->cpu_of(0);
            cpu_set_t now;
            REQUIRE(pthread_getaffinity_np(pthread_self(), sizeof now, &now) == 0);
            restored = CPU_EQUAL(&now, &one);
        }).join();
        CHECK(built);
        CHECK(pool_cpu == cpus[1]);
        CHECK(restored);
    }

    TEST_CASE("ledger_inputs: the Promotion staging is CACHE's ExpertCache::staging_bytes") {
        const ttiom::test::TempDir tmp;
        const GgufSet gguf(ttiom::test::engine::write_mini_gguf(tmp.path("mini.gguf")));
        const auto form = ttiom::engine::open_host_form(gguf, kMiniQwen);
        const auto reps = ttiom::reader::Replicas::open(gguf, {});
        const ttiom::reader::Reader reader(reps.files(), {});
        for (const char* part : {"reader.part_kib=4096", "reader.part_kib=68", "reader.part_kib=204"}) {
            CAPTURE(part);
            const DeviceParams p = device_params(with_sets({"model=/m.gguf", part}));
            CHECK(
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, gguf, *form, reader)
                    .promotion_staging_bytes == ttiom::ExpertCache::staging_bytes(p.cache));
        }
    }

    TEST_CASE("ledger_inputs: the Host Form's slot bytes and scratch, floor = Pack::coded lanes + host.cpus") {
        const ttiom::test::TempDir tmp;
        const GgufSet gguf(ttiom::test::engine::write_mini_gguf(tmp.path("mini.gguf")));
        const auto form = ttiom::engine::open_host_form(gguf, kMiniQwen);
        const auto reps = ttiom::reader::Replicas::open(gguf, {});
        const ttiom::reader::Reader reader(reps.files(), {});
        for (const char* cpus : {"host.cpus=4-6", "host.cpus=4-11"}) {
            CAPTURE(cpus);
            const DeviceParams p = device_params(with_sets({"model=/m.gguf", cpus, "prefill.chunk_tokens=512"}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, gguf, *form, reader);
            const int layers = gguf.layers(), experts = gguf.experts();
            REQUIRE(in.slot_bytes.size() == static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
            for (int l = 0; l < layers; ++l) {
                for (int e = 0; e < experts; ++e) {
                    CHECK(in.slot_bytes[(static_cast<std::size_t>(l) * experts) + e] == form->slot_bytes(l, e));
                }
            }
            CHECK(in.host_form_scratch == form->scratch_bytes(512));
            CHECK(reader.lanes(ttiom::reader::Pack::coded) > 0);
            CHECK(in.reserve_floor == reader.lanes(ttiom::reader::Pack::coded) + p.pool.cpus.size());
            CHECK(in.copies_feed_promotions);  // raw GGUF slots always feed Promotions
        }
        // An explicit prefill.stream_slots above lanes + workers raises the floor; one below leaves it.
        for (const auto& [slots, raised] :
             {std::pair{"prefill.stream_slots=40", true}, {"prefill.stream_slots=2", false}}) {
            CAPTURE(slots);
            const DeviceParams p = device_params(with_sets({"model=/m.gguf", "host.cpus=4-6", slots}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, gguf, *form, reader);
            CHECK(in.reserve_floor == (raised ? 40u : reader.lanes(ttiom::reader::Pack::coded) + 3u));
        }
    }

    TEST_CASE("ledger_inputs: S is the KV sets, sessions + prompt_cache.device.sessions") {
        const ttiom::test::TempDir tmp;
        const GgufSet gguf(ttiom::test::engine::write_mini_gguf(tmp.path("mini.gguf")));
        const auto form = ttiom::engine::open_host_form(gguf, kMiniQwen);
        const auto reps = ttiom::reader::Replicas::open(gguf, {});
        const ttiom::reader::Reader reader(reps.files(), {});
        const auto S = [&](std::initializer_list<const char*> sets) {
            return ttiom::engine::ledger_inputs(
                       device_params(with_sets(sets)), 0, ttiom::engine::CapSource::set, gguf, *form, reader)
                .sessions;
        };
        CHECK(S({"model=/m.gguf"}) == 1);
        CHECK(S({"model=/m.gguf", "prompt_cache.device.sessions=2"}) == 3);
        CHECK(S({"model=/m.gguf", "prompt_cache.device.sessions=2", "reproducible=true"}) == 1);
    }

    TEST_CASE("ledger_inputs: sweep_row_scratch comes from HostForm and sweep_tokens parses") {
        const ttiom::test::TempDir tmp;
        const GgufSet gguf(ttiom::test::engine::write_mini_gguf(tmp.path("mini.gguf")));
        const auto form = ttiom::engine::open_host_form(gguf, kMiniQwen);
        const auto reps = ttiom::reader::Replicas::open(gguf, {});
        const ttiom::reader::Reader reader(reps.files(), {});
        const DeviceParams p = device_params(with_sets({"model=/m.gguf"}));
        CHECK(
            ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, gguf, *form, reader).sweep_row_scratch ==
            form->sweep_row_scratch());
        CHECK_FALSE(device_params(with_sets({"model=/m.gguf"})).sweep_tokens.has_value());
        CHECK(device_params(with_sets({"model=/m.gguf", "prefill.sweep_tokens=8192"})).sweep_tokens == 8192);
    }

    TEST_CASE("resolve_stream_slots: \"auto\" is reader lanes + Cold Expert workers; an explicit value as it is") {
        using ttiom::engine::resolve_stream_slots;
        CHECK(resolve_stream_slots(std::nullopt, 1, 6) == 7);  // one drive of depth 1 (the 660p), 6 workers
        CHECK(resolve_stream_slots(std::nullopt, 1, 14) == 15);
        CHECK(resolve_stream_slots(std::nullopt, 9, 6) == 15);  // three Replicas: 1 + 4 + 4 lanes
        CHECK(resolve_stream_slots(std::nullopt, 9, 14) == 23);
        CHECK(resolve_stream_slots(std::nullopt, 1, 0) == 2);  // never below 2
        CHECK(resolve_stream_slots(5, 9, 14) == 5);
        CHECK(resolve_stream_slots(std::nullopt, 12, 12) == 24);
        CHECK(resolve_stream_slots(std::nullopt, 12, 12) >= 23);
    }

    TEST_CASE(
        "reader_diag: the choice and each drive's disk, model, depth, rate_bps, card_links, packs, engram, copies") {
        namespace fs = std::filesystem;
        using nlohmann::json;
        const ttiom::test::TempDir tmp;
        const fs::path model_path = ttiom::test::engine::write_mini_gguf(tmp.path("model/mini.gguf"));
        const GgufSet gguf(model_path);
        const fs::path rep = tmp.path("replica"), sysfs = tmp.path("sys");
        fs::create_directories(rep);
        fs::create_symlink(fs::absolute(model_path), rep / model_path.filename());
        fs::create_directories(sysfs / "block/fake1n1/device");
        std::ofstream(sysfs / "block/fake1n1/device/model") << "FAKE SSD\n";
        std::ofstream(sysfs / "block/fake1n1/device/serial") << "S1\n";
        const fs::path cal = tmp.path("cache/reader-calibration.json");
        ttiom::reader::calibration::write_calibration_entry(
            cal,
            {.model = "FAKE SSD",
             .serial = "S1",
             .disk = "fake1n1",
             .depth = 3,
             .rate_bps = 2.5e9,
             .latency = {{9'125'888, 8}},
             .points = {},
             .seconds = 5,
             .time = "2026-11-22T12:00:00Z",
             .ttiom = "ttiom test"});
        const std::vector<fs::path> dirs{rep};
        const auto reps = ttiom::reader::Replicas::open(
            gguf, dirs, sysfs, [&](const fs::path& p) { return p.parent_path() == rep ? "fake1n1" : "fake0n1"; });
        ttiom::reader::ReaderConfig rcfg;
        rcfg.calibration_file = cal;
        const ttiom::reader::Reader r(reps.files(), rcfg);
        const json d = ttiom::engine::reader_diag(r, reps, false);
        REQUIRE(d.size() == 1);
        CHECK(d["reader"]["choice"] == "expected");
        const json want = json::array(
            {{{"disk", "fake0n1"},
              {"model", nullptr},
              {"depth", 1},  // the Engram drive: 2 - 1
              {"rate_bps", nullptr},
              {"card_links", 0},
              {"packs", {"coded"}},
              {"engram", true},
              {"copies", {{{"pack", "coded"}, {"path", model_path.string()}}}},
              {"cache", json::array()}},
             {{"disk", "fake1n1"},
              {"model", "FAKE SSD"},
              {"depth", 3},
              {"rate_bps", 2.5e9},
              {"card_links", 0},
              {"packs", {"coded"}},
              {"engram", false},
              {"copies", {{{"pack", "coded"}, {"path", (rep / model_path.filename()).string()}}}},
              {"cache", json::array()}}});
        CHECK(d["reader"]["drives"] == want);
        CHECK(ttiom::engine::reader_diag(r, reps, true)["reader"]["choice"] == "round_robin");
    }

    TEST_CASE("open_usage_profile: absent default emits diag and falls back to uniform; explicit missing fails fast") {
        const ttiom::test::TempDir tmp;
        const GgufSet gguf(ttiom::test::engine::write_mini_gguf(tmp.path("model/mini.gguf")));
        nlohmann::json seen;
        const auto profile = ttiom::engine::open_usage_profile(
            {.learned = tmp.path("cache/learned"), .read_only = true}, gguf, kMiniQwen, [&](const nlohmann::json& j) {
                seen = j;
            });
        REQUIRE(profile != nullptr);
        CHECK(profile->k() == static_cast<std::uint32_t>(kMiniQwen.k));
        CHECK(seen.at("usage_profile").at("shipped") == "uniform");
        CHECK(seen.at("usage_profile").at("missing") == tmp.path("model/usage-profile.shipped"));

        CHECK_THROWS_WITH_AS(
            (void)ttiom::engine::open_usage_profile(
                {.shipped = tmp.path("does-not-exist.shipped"), .read_only = true}, gguf, kMiniQwen),
            doctest::Contains("usage profile:"),
            ttiom::engine::DeviceError);
    }

    TEST_CASE(
        "kv_identity: sorted shard identities + device_form; distinct ns on shard, form, format, or salt change") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));
        const auto shard_paths = ttiom::test::engine::write_mini_sharded_gguf(tmp.path("shards"), "m");
        const GgufSet sharded(shard_paths[0]);

        const std::string id_bfp4 = ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b);
        const std::string id_bfp8 = ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp8_b);
        const std::string id_sharded = ttiom::engine::kv_identity(sharded, ttiom::moe::DeviceMode::bfp4_b);
        const std::string id_gr_fused =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true);
        const std::string id_gr_deferred =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, true);
        const std::string id_qsa_fused =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, true);
        const std::string id_qsa_score_fp32 = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, true, "", false, "", "", true);
        const std::string id_moe_fused =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", true);
        const std::string id_router_fused = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "", "", false, true);
        const std::string id_shared_fused = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            false,
            false,
            false,
            "",
            false,
            "",
            "",
            false,
            false,
            "fused");
        const std::string id_shared_concurrent = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            false,
            false,
            false,
            "",
            false,
            "",
            "",
            false,
            false,
            "concurrent");
        const std::string id_fp32_default = id_bfp4;
        const std::string id_fp32_empty = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "");
        const std::string id_fp32_hc_router = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "hc,router");
        const std::string id_fp32_qsa_indexer = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "qsa,indexer");
        const std::string id_fp32_router_qsa = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "router,qsa");
        const std::string id_fp32_qsa_router = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "qsa,router");
        const std::string id_fp32_permuted = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "router,indexer,qsa,hc");
        const std::string id_fp32_all = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "hc,qsa,indexer,router");

        CHECK(id_fp32_default.find("\nfp32=\n") != std::string::npos);
        CHECK(id_fp32_empty.find("\nfp32=\n") != std::string::npos);
        CHECK(id_fp32_hc_router.find("\nfp32=hc,router\n") != std::string::npos);
        CHECK(id_fp32_qsa_router.find("\nfp32=qsa,router\n") != std::string::npos);
        CHECK(id_fp32_permuted.find("\nfp32=hc,qsa,indexer,router\n") != std::string::npos);
        CHECK(id_fp32_hc_router.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_fp32_hc_router != id_fp32_empty);
        CHECK(id_fp32_hc_router != id_fp32_qsa_indexer);
        CHECK(id_fp32_hc_router != id_fp32_all);
        CHECK(id_fp32_empty != id_fp32_all);
        CHECK(id_fp32_router_qsa == id_fp32_qsa_router);
        CHECK(id_fp32_permuted == id_fp32_all);

        CHECK(id_bfp4.starts_with("shard:single.gguf:"));
        CHECK(id_bfp4.find("\ndevice_form=bfp4_b\n") != std::string::npos);
        CHECK(id_bfp4.find("\ngr_fused=0\n") != std::string::npos);
        CHECK(id_bfp4.find("\ngr_deferred_norm=0\n") != std::string::npos);
        CHECK(id_bfp4.find("\nqsa_fused=0\n") != std::string::npos);
        CHECK(id_bfp4.find("\nrouter_fused=0\n") != std::string::npos);
        CHECK(id_bfp4.find("\nshared_expert_layout=off\n") != std::string::npos);
        CHECK(id_bfp4.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_bfp8.find("\ndevice_form=bfp8_b\n") != std::string::npos);
        CHECK(id_bfp8.find("\ngr_fused=0\n") != std::string::npos);
        CHECK(id_bfp8.find("\ngr_deferred_norm=0\n") != std::string::npos);
        CHECK(id_bfp8.find("\nqsa_fused=0\n") != std::string::npos);
        CHECK(id_bfp8.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_gr_fused.find("\ngr_fused=1\n") != std::string::npos);
        CHECK(id_gr_fused.find("\ngr_deferred_norm=0\n") != std::string::npos);
        CHECK(id_gr_fused.find("\nqsa_fused=0\n") != std::string::npos);
        CHECK(id_gr_fused.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_gr_deferred.find("\ngr_fused=1\n") != std::string::npos);
        CHECK(id_gr_deferred.find("\ngr_deferred_norm=1\n") != std::string::npos);
        CHECK(id_gr_deferred.find("\nqsa_fused=0\n") != std::string::npos);
        CHECK(id_gr_deferred.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_qsa_fused.find("\ngr_fused=0\n") != std::string::npos);
        CHECK(id_qsa_fused.find("\ngr_deferred_norm=0\n") != std::string::npos);
        CHECK(id_qsa_fused.find("\nqsa_fused=1\n") != std::string::npos);
        CHECK(id_qsa_fused.find("\nqsa_score_fp32=0\n") != std::string::npos);
        CHECK(id_qsa_fused.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_qsa_score_fp32.find("\nqsa_fused=1\nqsa_score_fp32=1\n") != std::string::npos);
        CHECK(id_qsa_score_fp32.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_moe_fused.find("\nqsa_fused=0\n") != std::string::npos);
        CHECK(id_moe_fused.find("\nqsa_score_fp32=0\n") != std::string::npos);
        CHECK(id_moe_fused.ends_with("\nmoe_fused_experts=1"));
        CHECK(id_router_fused.find("\nrouter_fused=1\n") != std::string::npos);
        CHECK(id_router_fused.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_shared_fused.find("\nshared_expert_layout=fused\n") != std::string::npos);
        CHECK(id_shared_fused.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_shared_concurrent.find("\nshared_expert_layout=concurrent\n") != std::string::npos);
        CHECK(id_shared_concurrent.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_bfp4 != id_shared_fused);
        CHECK(id_bfp4 != id_shared_concurrent);
        CHECK(id_shared_fused != id_shared_concurrent);
        CHECK(id_bfp4 != id_router_fused);
        CHECK(id_bfp4 != id_bfp8);
        CHECK(id_bfp4 != id_gr_fused);
        CHECK(id_gr_fused != id_gr_deferred);
        CHECK(id_bfp4 != id_qsa_fused);
        CHECK(id_qsa_fused != id_qsa_score_fp32);
        CHECK(id_bfp4 != id_moe_fused);
        CHECK(id_sharded.find("shard:m-00001-of-00002.gguf:") != std::string::npos);
        CHECK(id_sharded.find("shard:m-00002-of-00002.gguf:") != std::string::npos);
        CHECK(id_sharded.find("shard:m-00001-of-00002.gguf:") < id_sharded.find("shard:m-00002-of-00002.gguf:"));

        const auto ns_base = ttiom::engine::detail::prompt_cache_ns(id_bfp4, "", 2);
        CHECK(ns_base.hex().size() == 32);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_bfp8, "", 2) != ns_base);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_sharded, "", 2) != ns_base);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_bfp4, "salt1", 2) != ns_base);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_bfp4, "", 3) != ns_base);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_gr_fused, "", 2) != ns_base);
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_gr_deferred, "", 2) !=
            ttiom::engine::detail::prompt_cache_ns(id_gr_fused, "", 2));
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_qsa_fused, "", 2) != ns_base);
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_qsa_score_fp32, "", 2) !=
            ttiom::engine::detail::prompt_cache_ns(id_qsa_fused, "", 2));
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_moe_fused, "", 2) != ns_base);
        const auto ns_fp32_hc_router = ttiom::engine::detail::prompt_cache_ns(id_fp32_hc_router, "", 2);
        CHECK(ns_fp32_hc_router != ttiom::engine::detail::prompt_cache_ns(id_fp32_empty, "", 2));
        CHECK(ns_fp32_hc_router != ttiom::engine::detail::prompt_cache_ns(id_fp32_qsa_indexer, "", 2));
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_fp32_router_qsa, "", 2) ==
            ttiom::engine::detail::prompt_cache_ns(id_fp32_qsa_router, "", 2));
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_fp32_permuted, "", 2) ==
            ttiom::engine::detail::prompt_cache_ns(id_fp32_all, "", 2));

        // Drafter namespace inputs: spec 0 vs 3, two --drafter files, drafter=model vs --drafter, and spec 1 vs 3
        // equality.
        const GgufSet model_with_drafter(
            ttiom::test::engine::write_mini_gguf(tmp.path("model_d.gguf"), {.drafter = true}));
        const GgufSet drafter_a(
            ttiom::test::engine::write_mini_gguf(tmp.path("drafter_a.gguf"), {.drafter = true}),
            GgufSet::Contents::drafter);
        const GgufSet drafter_b(
            ttiom::test::engine::write_mini_gguf(tmp.path("drafter_b.gguf"), {.drafter = true}),
            GgufSet::Contents::drafter);

        const auto mode = ttiom::moe::DeviceMode::bfp4_b;
        const std::string id_spec0 = ttiom::engine::kv_identity(model_with_drafter, mode);
        const std::string id_model = ttiom::engine::kv_identity(model_with_drafter, mode, &model_with_drafter);
        const std::string id_file_a = ttiom::engine::kv_identity(model_with_drafter, mode, &drafter_a);
        const std::string id_file_b = ttiom::engine::kv_identity(model_with_drafter, mode, &drafter_b);

        CHECK(id_model.find("\ndrafter=model\n") != std::string::npos);
        CHECK(id_model.find("\ngr_fused=0\n") != std::string::npos);
        CHECK(id_model.find("\ngr_deferred_norm=0\n") != std::string::npos);
        CHECK(id_model.find("\nqsa_fused=0\n") != std::string::npos);
        CHECK(id_model.ends_with("\nmoe_fused_experts=0"));
        CHECK(id_file_a.find("\ndrafter:drafter_a.gguf:") != std::string::npos);

        // spec 0 uses format 2 and no drafter identity; spec 1 and spec 3 both use format 4 and the same identity.
        const auto ns_spec0 = ttiom::engine::detail::prompt_cache_ns(id_spec0, "", 2);
        const auto ns_spec1 = ttiom::engine::detail::prompt_cache_ns(id_file_a, "", 4);
        const auto ns_spec3 = ttiom::engine::detail::prompt_cache_ns(id_file_a, "", 4);
        const auto ns_file_b = ttiom::engine::detail::prompt_cache_ns(id_file_b, "", 4);
        const auto ns_model = ttiom::engine::detail::prompt_cache_ns(id_model, "", 4);

        CHECK(ns_spec0 != ns_spec3);
        CHECK(ns_spec1 == ns_spec3);
        CHECK(ns_spec3 != ns_file_b);
        CHECK(ns_model != ns_spec3);
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across qwen4.gr.deferred_norm=false and true") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_false =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false);
        const std::string id_true =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, true);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across qwen4.router.fused=false and true") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_false = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "", "", false, false);
        const std::string id_true = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "", "", false, true);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across qwen4.qsa.fused=false and true") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_false =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false);
        const std::string id_true =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, true);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across qwen4.engram_fused=false and true") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_false = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            true,
            false,
            false,
            "",
            false,
            "",
            "",
            false,
            false,
            "off",
            false);
        const std::string id_true = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            true,
            false,
            false,
            "",
            false,
            "",
            "",
            false,
            false,
            "off",
            true);
        CHECK(id_false.find("\nengram_fused=0\n") != std::string::npos);
        CHECK(id_true.find("\nengram_fused=1\n") != std::string::npos);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across qwen4.fp32 subsets") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_a = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "hc,router");
        const std::string id_b = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, false, false, false, "", false, "qsa,indexer");
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_a, "", 2), ttiom::engine::detail::prompt_cache_ns(id_b, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across dense plans") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));
        constexpr std::string_view plan_a = "11111111111111111111111111111111";
        constexpr std::string_view plan_b = "22222222222222222222222222222222";

        const std::string id_a = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", plan_a);
        const std::string id_a_again = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", plan_a);
        const std::string id_b = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", plan_b);
        const std::string id_none = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router");

        CHECK(id_a == id_a_again);
        CHECK(id_a.ends_with("\ndense_plan=11111111111111111111111111111111"));
        CHECK(id_b.ends_with("\ndense_plan=22222222222222222222222222222222"));
        CHECK(id_none.find("dense_plan=") == std::string::npos);
        CHECK(id_a != id_b);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_a, "", 2), ttiom::engine::detail::prompt_cache_ns(id_b, "", 2));
    }

    TEST_CASE(
        "kv_identity: real dense_plan_digest for qwen4.dense_q8_codes isolates changed Q8_0 plan and preserves BF16 "
        "hit") {
        namespace pc = ttiom::prompt_cache;
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const auto digest_for = [](ttiom::gguf::Type src_type, bool q8_codes) {
            ttiom::dense::MatrixRequest req;
            req.internal_name = "layers.0.linear_attn.in_proj_qkv.weight";
            req.family = "gdn_qkv";
            req.sources = {{.type = src_type, .dims = {2048, 8192}}};
            req.rows = 2048;
            req.cols = 8192;
            req.stream_eligible = true;
            const ttiom::dense::MatrixConstraints c{.dram_banks = 8, .dram_cores = 110};
            const ttiom::dense::DensePolicy pol =
                ttiom::dense::parse_dense_policy(true, false, false, q8_codes, "", "");
            const std::vector<ttiom::dense::MatrixPlan> plans{ttiom::dense::resolve_matrix_plan(req, pol, c)};
            return ttiom::dense::dense_plan_digest(plans).hex();
        };

        // Q8_0 source: toggling qwen4.dense_q8_codes changes the effective plan digest -> Prompt Cache misses.
        const std::string q8_off_dig = digest_for(ttiom::gguf::Type::Q8_0, false);
        const std::string q8_on_dig = digest_for(ttiom::gguf::Type::Q8_0, true);
        REQUIRE(q8_off_dig != q8_on_dig);
        const std::string id_q8_off = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", q8_off_dig);
        const std::string id_q8_on = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", q8_on_dig);
        CHECK(id_q8_off != id_q8_on);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_q8_off, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_q8_on, "", 2));

        // BF16-only source (e.g. primary MXFP4 dense): toggling qwen4.dense_q8_codes keeps the digest and hits cache.
        const std::string bf16_off_dig = digest_for(ttiom::gguf::Type::BF16, false);
        const std::string bf16_on_dig = digest_for(ttiom::gguf::Type::BF16, true);
        CHECK(bf16_off_dig == bf16_on_dig);
        const std::string id_bf16_off = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", bf16_off_dig);
        const std::string id_bf16_on = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false, "hc,router", bf16_on_dig);
        CHECK(id_bf16_off == id_bf16_on);
        const pc::Key ns_off = ttiom::engine::detail::prompt_cache_ns(id_bf16_off, "", 2);
        const pc::Key ns_on = ttiom::engine::detail::prompt_cache_ns(id_bf16_on, "", 2);
        CHECK(ns_off == ns_on);
        std::vector<std::int32_t> tokens(512);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>(200 + i);
        }
        const pc::Chain chain_off(ns_off, tokens);
        const pc::Chain chain_on(ns_on, tokens);
        pc::Store store(ns_off, pc::Config{.host_bytes = 16ull << 20, .block_tokens = 512, .sweeper = false});
        auto blk = store.allocate(16);
        auto pt = store.allocate(16);
        REQUIRE(blk);
        REQUIRE(pt);
        pc::Turn turn{
            .id = "bf16-hit", .chain = &chain_off, .history_end = 512, .prompt_tokens = 512, .kv_tokens = 512};
        turn.objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = std::move(*blk)});
        turn.points.push_back({.position = 512, .kind = pc::PointKind::prompt_end});
        turn.objects.push_back({.kind = pc::ObjectKind::point, .position = 512, .payload = std::move(*pt)});
        REQUIRE(store.commit(std::move(turn)).id == "bf16-hit");
        CHECK(store.lookup(chain_on).matched_tokens == 512);
    }

    TEST_CASE(
        "kv_identity: prompt_cache::Store separates all-off, combined default, and q8+auto_bfp8 dense plans on mixed "
        "GGUF") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const auto digest_for = [](bool stream, bool reordered, bool auto_bfp8, bool q8_codes) {
            const ttiom::dense::MatrixConstraints c{.dram_banks = 8, .dram_cores = 110};
            const ttiom::dense::DensePolicy pol =
                ttiom::dense::parse_dense_policy(stream, reordered, auto_bfp8, q8_codes, "", "");

            ttiom::dense::MatrixRequest head;
            head.internal_name = "lm_head.weight";
            head.family = "lm_head";
            head.sources = {{.type = ttiom::gguf::Type::Q6_K, .dims = {2048, 248320}}};
            head.rows = 2048;
            head.cols = 248320;
            head.stream_eligible = false;

            ttiom::dense::MatrixRequest qkv;
            qkv.internal_name = "layers.0.linear_attn.in_proj_qkv.weight";
            qkv.family = "gdn_qkv";
            qkv.sources = {{.type = ttiom::gguf::Type::Q8_0, .dims = {2048, 8192}}};
            qkv.rows = 2048;
            qkv.cols = 8192;
            qkv.stream_eligible = true;

            const std::vector<ttiom::dense::MatrixPlan> plans{
                ttiom::dense::resolve_matrix_plan(head, pol, c),
                ttiom::dense::resolve_matrix_plan(qkv, pol, c),
            };
            return ttiom::dense::dense_plan_digest(plans).hex();
        };

        const std::string d_all_off = digest_for(false, false, false, false);
        const std::string d_default = digest_for(true, false, true, false);
        const std::string d_q8_comb = digest_for(true, false, true, true);
        REQUIRE(d_all_off != d_default);
        REQUIRE(d_default != d_q8_comb);
        REQUIRE(d_all_off != d_q8_comb);

        const auto id_of = [&](const std::string& dig) {
            return ttiom::engine::kv_identity(
                single,
                ttiom::moe::DeviceMode::bfp4_b,
                nullptr,
                true,
                false,
                true,
                "",
                true,
                "hc,qsa,indexer,router",
                dig);
        };
        const std::string id_off = id_of(d_all_off);
        const std::string id_def = id_of(d_default);
        const std::string id_q8 = id_of(d_q8_comb);
        CHECK(id_off != id_def);
        CHECK(id_def != id_q8);
        CHECK(id_off != id_q8);

        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_off, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_def, "", 2));
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_def, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_q8, "", 2));
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_off, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_q8, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across qwen4.qsa.score_fp32=false and true") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_false = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, true, "", false, "", "", false);
        const std::string id_true = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, true, "", false, "", "", true);
        CHECK(id_true.find("\nqsa_fused=1\nqsa_score_fp32=1\n") != std::string::npos);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: qsa_topk_desc=false omits key, true emits qsa_topk_desc=1 and isolates prompt_cache") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_default = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            true,
            false,
            true,
            "",
            false,
            "",
            "",
            false,
            false,
            "off",
            false);
        const std::string id_false = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            true,
            false,
            true,
            "",
            false,
            "",
            "",
            false,
            false,
            "off",
            false,
            false);
        const std::string id_true = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            true,
            false,
            true,
            "",
            false,
            "",
            "",
            false,
            false,
            "off",
            false,
            true);
        CHECK(id_false == id_default);
        CHECK(id_false.find("qsa_topk_desc") == std::string::npos);
        CHECK(id_true.find("\nqsa_fused=1\nqsa_score_fp32=0\nqsa_topk_desc=1\n") != std::string::npos);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: prompt_cache::Store does not restore across moe.fused_experts=false and true") {
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_false =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", false);
        const std::string id_true =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "", true);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_false, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_true, "", 2));
    }

    TEST_CASE("kv_identity: gdn_fuse adds non-Exact parts only; Exact-only differences keep the same namespace") {
        namespace pc = ttiom::prompt_cache;
        const ttiom::test::TempDir tmp;
        const GgufSet single(ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf")));

        const std::string id_none =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "");
        const std::string id_gates =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "gates");
        const std::string id_proj =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "proj");
        const std::string id_proj_gates = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "proj,gates");
        const std::string id_norm =
            ttiom::engine::kv_identity(single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "norm");
        const std::string id_gates_norm = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "gates,norm");
        const std::string id_all = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "proj,gates,norm");
        const std::string id_proj_norm = ttiom::engine::kv_identity(
            single, ttiom::moe::DeviceMode::bfp4_b, nullptr, true, false, false, "proj,norm");

        CHECK(id_none.find("gdn_fuse=") == std::string::npos);
        CHECK(id_gates == id_none);
        CHECK(id_proj.find("\ngdn_fuse=proj\n") != std::string::npos);
        CHECK(id_proj_gates == id_proj);
        CHECK(id_norm.find("\ngdn_fuse=norm\n") != std::string::npos);
        CHECK(id_gates_norm == id_norm);
        CHECK(id_all.find("\ngdn_fuse=proj,norm\n") != std::string::npos);
        CHECK(id_proj_norm == id_all);

        const pc::Key ns_none = ttiom::engine::detail::prompt_cache_ns(id_none, "", 2);
        const pc::Key ns_gates = ttiom::engine::detail::prompt_cache_ns(id_gates, "", 2);
        const pc::Key ns_proj = ttiom::engine::detail::prompt_cache_ns(id_proj, "", 2);
        const pc::Key ns_norm = ttiom::engine::detail::prompt_cache_ns(id_norm, "", 2);
        const pc::Key ns_gates_norm = ttiom::engine::detail::prompt_cache_ns(id_gates_norm, "", 2);
        const pc::Key ns_all = ttiom::engine::detail::prompt_cache_ns(id_all, "", 2);
        const pc::Key ns_proj_norm = ttiom::engine::detail::prompt_cache_ns(id_proj_norm, "", 2);

        CHECK(ns_gates == ns_none);
        CHECK(ns_proj != ns_none);
        CHECK(ns_norm != ns_none);
        CHECK(ns_norm != ns_proj);
        CHECK(ns_gates_norm == ns_norm);
        CHECK(ns_all != ns_none);
        CHECK(ns_all != ns_proj);
        CHECK(ns_all != ns_norm);
        CHECK(ns_proj_norm == ns_all);

        std::vector<std::int32_t> tokens(512);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>(200 + i);
        }
        const pc::Chain chain_none(ns_none, tokens);
        const pc::Chain chain_gates(ns_gates, tokens);
        const pc::Chain chain_norm(ns_norm, tokens);

        pc::Store store(ns_none, pc::Config{.host_bytes = 16ull << 20, .block_tokens = 512, .sweeper = false});
        auto blk = store.allocate(16);
        auto pt = store.allocate(16);
        REQUIRE(blk);
        REQUIRE(pt);
        pc::Turn turn{
            .id = "entry-gdn", .chain = &chain_none, .history_end = 512, .prompt_tokens = 512, .kv_tokens = 512};
        turn.objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = std::move(*blk)});
        turn.points.push_back({.position = 512, .kind = pc::PointKind::prompt_end});
        turn.objects.push_back({.kind = pc::ObjectKind::point, .position = 512, .payload = std::move(*pt)});
        REQUIRE(store.commit(std::move(turn)).id == "entry-gdn");

        // Exact-only difference hits; non-Exact difference misses.
        CHECK(store.lookup(chain_gates).matched_tokens == 512);
        const pc::Match cross = store.lookup(chain_norm);
        CHECK(cross.matched_tokens == 0);
        CHECK(cross.hold.empty());
    }

    TEST_CASE(
        "open_host_form & make_device_form: auto-dispatch MXFP4 vs non-MXFP4/mixed; fail fast on unregistered quant") {
        const ttiom::test::TempDir tmp;
        const GgufSet mxfp4(ttiom::test::engine::write_mini_gguf(tmp.path("mxfp4.gguf")));
        const GgufSet mixed(ttiom::test::engine::write_mini_gguf(
            tmp.path("mixed.gguf"), {.gate_type = ttiom::gguf::Type::Q8_0, .up_type = ttiom::gguf::Type::BF16}));
        const GgufSet bad_quant(
            ttiom::test::engine::write_mini_gguf(tmp.path("bad_quant.gguf"), {.gate_type = ttiom::gguf::Type::F32}));

        const auto f_mx = ttiom::engine::open_host_form(mxfp4, kMiniQwen);
        CHECK(f_mx->copies_feed_promotions());
        CHECK(f_mx->make_kernel(fixture_pool(), 32) != nullptr);

        const auto f_mix = ttiom::engine::open_host_form(mixed, kMiniQwen);
        CHECK(f_mix->copies_feed_promotions());
        CHECK(f_mix->make_kernel(fixture_pool(), 32) != nullptr);

        CHECK_THROWS_WITH_AS(
            (void)ttiom::engine::open_host_form(bad_quant, kMiniQwen),
            doctest::Contains("host_form:"),
            ttiom::engine::DeviceError);

        const ttiom::moe::DeviceForm d_mx = ttiom::moe::make_device_form(mxfp4);
        CHECK(d_mx.mode == ttiom::moe::DeviceMode::bfp4_b);
        CHECK(d_mx.hot == &ttiom::ops::mxfp4_matmul);

        const ttiom::moe::DeviceForm d_mix = ttiom::moe::make_device_form(mixed);
        CHECK(d_mix.mode == ttiom::moe::DeviceMode::bfp8_b);
        CHECK(d_mix.hot == &ttiom::ops::bfp8_slot_matmul);
    }

    TEST_CASE("make_backend: constructs over GgufSet") {
        const ttiom::test::TempDir tmp;
        const GgufSet gguf(ttiom::test::engine::write_mini_gguf(tmp.path("mini.gguf")));
        const auto form = ttiom::engine::open_host_form(gguf, kMiniQwen);
        const ttiom::moe::DeviceForm device_form = ttiom::moe::make_device_form(gguf);
        const auto reps = ttiom::reader::Replicas::open(gguf, {});
        ttiom::reader::Reader reader(reps.files(), {});
        const ttiom::HostCacheConfig host_config;
        CHECK(
            ttiom::moe::make_backend(
                kMiniQwen, *form, gguf, device_form, fixture_pool(), ExpertCacheConfig{}, reader, host_config) !=
            nullptr);
    }

    TEST_CASE("ScoreProbePointSink::wants accepts only picks, scores, and router logits") {
        struct NullProbeSink final : ttiom::engine::ProbeSink {
            void on_qsa_picks(int, std::int64_t, std::span<const std::uint32_t>) override {}
            void on_qsa_scores(
                int, std::int64_t, std::span<const std::byte>, ttiom::engine::ProbeScoreFormat) override {}
            void on_router_logits(int, std::int64_t, std::span<const float>) override {}
            void on_gdn(int, std::span<const float>, std::span<const float>) override {}
        };
        NullProbeSink probe;
        const std::array<std::int64_t, 1> positions{0};
        const auto sink = ttiom::engine::detail::make_score_probe_point_sink(probe, 0, 1, positions, 0);
        REQUIRE(sink != nullptr);
        CHECK(sink->preserves_fused_path());
        CHECK(sink->wants("indexer.own_picks"));
        CHECK(sink->wants("indexer.own_scores"));
        CHECK(sink->wants("router.logits"));
        CHECK_FALSE(sink->wants("qsa.q_normed"));
        CHECK_FALSE(sink->wants("qsa.k_normed"));
        CHECK_FALSE(sink->wants("indexer.q_normed"));
        CHECK_FALSE(sink->wants("qsa.q"));
        CHECK_FALSE(sink->wants("qsa.attn"));
        CHECK_FALSE(sink->wants("qsa.gated"));
    }

    TEST_CASE("ScoreProbePointSink dispatches BF16 and FP32 score rows with their native bytes") {
        struct Spy final : ttiom::engine::ProbeSink {
            struct Score {
                int layer;
                std::int64_t pos;
                ttiom::engine::ProbeScoreFormat format;
                std::vector<std::byte> bytes;
            };
            std::vector<Score> scores;
            void on_qsa_picks(int, std::int64_t, std::span<const std::uint32_t>) override {}
            void on_qsa_scores(
                int layer,
                std::int64_t pos,
                std::span<const std::byte> s,
                ttiom::engine::ProbeScoreFormat format) override {
                scores.push_back({layer, pos, format, {s.begin(), s.end()}});
            }
            void on_router_logits(int, std::int64_t, std::span<const float>) override {}
            void on_gdn(int, std::span<const float>, std::span<const float>) override {}
        };
        const auto host_spec = [](ttnn::Shape shape, ttnn::DataType dtype) {
            return tt::tt_metal::TensorSpec(
                std::move(shape),
                tt::tt_metal::TensorLayout(
                    dtype, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
        };
        const std::vector<bfloat16> bf_vals{
            bfloat16(1.0f),
            bfloat16(-2.5f),
            bfloat16(0.5f),
            bfloat16(3.0f),
            bfloat16(4.0f),
            bfloat16(-0.25f),
            bfloat16(8.0f),
            bfloat16(16.0f)};
        ttnn::Tensor bf16_scores =
            ttnn::Tensor::from_vector(bf_vals, host_spec(ttnn::Shape({1, 1, 2, 4}), ttnn::DataType::BFLOAT16));
        const std::vector<float> fp32_vals{1.5f, -2.25f, 0.125f, 3.75f, 4.5f, -0.75f, 8.5f, 16.25f};
        ttnn::Tensor fp32_scores =
            ttnn::Tensor::from_vector(fp32_vals, host_spec(ttnn::Shape({1, 1, 2, 4}), ttnn::DataType::FLOAT32));

        Spy spy;
        const std::array<std::int64_t, 2> positions{10, 11};
        const auto sink = ttiom::engine::detail::make_score_probe_point_sink(spy, 10, 2, positions, 0);
        REQUIRE(sink != nullptr);

        sink->at_point("indexer.own_scores", 3, bf16_scores, 2, nullptr);
        REQUIRE(spy.scores.size() == 2);
        for (std::size_t r = 0; r < 2; ++r) {
            CHECK(spy.scores[r].layer == 3);
            CHECK(spy.scores[r].pos == static_cast<std::int64_t>(10 + r));
            CHECK(spy.scores[r].format == ttiom::engine::ProbeScoreFormat::bf16);
            std::vector<std::uint16_t> bits(4);
            for (std::size_t c = 0; c < 4; ++c) {
                bits[c] = std::bit_cast<std::uint16_t>(bf_vals[(r * 4) + c]);
            }
            const auto want = std::as_bytes(std::span<const std::uint16_t>(bits));
            CHECK(std::vector<std::byte>(want.begin(), want.end()) == spy.scores[r].bytes);
        }

        spy.scores.clear();
        sink->at_point("indexer.own_scores", 7, fp32_scores, 2, nullptr);
        REQUIRE(spy.scores.size() == 2);
        for (std::size_t r = 0; r < 2; ++r) {
            CHECK(spy.scores[r].layer == 7);
            CHECK(spy.scores[r].pos == static_cast<std::int64_t>(10 + r));
            CHECK(spy.scores[r].format == ttiom::engine::ProbeScoreFormat::fp32);
            const auto want = std::as_bytes(std::span<const float>(fp32_vals).subspan(r * 4, 4));
            CHECK(std::vector<std::byte>(want.begin(), want.end()) == spy.scores[r].bytes);
        }

        ttnn::Tensor bad_scores = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(8, 0U), host_spec(ttnn::Shape({1, 1, 2, 4}), ttnn::DataType::UINT32));
        CHECK_THROWS_WITH_AS(
            sink->at_point("indexer.own_scores", 3, bad_scores, 2, nullptr),
            doctest::Contains("unexpected indexer.own_scores dtype"),
            std::runtime_error);
    }

    TEST_CASE("kv_identity: moe.fast_path is Exact and excluded from kv_identity") {
        const ttiom::test::TempDir tmp;
        const auto gguf_path = ttiom::test::engine::write_mini_gguf(tmp.path("single.gguf"));
        const GgufSet single(gguf_path);
        const std::string model_set = "model=" + gguf_path.string();
        const DeviceParams p_off = device_params(with_sets({model_set.c_str(), "moe.fast_path=false"}));
        const DeviceParams p_on = device_params(with_sets({model_set.c_str(), "moe.fast_path=true"}));
        CHECK_FALSE(p_off.dense.moe_fast_path);
        CHECK(p_on.dense.moe_fast_path);
        const std::string id_off = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            p_off.dense.gr_fused,
            p_off.dense.gr_deferred_norm,
            p_off.dense.qsa_fused,
            p_off.dense.gdn_fuse);
        const std::string id_on = ttiom::engine::kv_identity(
            single,
            ttiom::moe::DeviceMode::bfp4_b,
            nullptr,
            p_on.dense.gr_fused,
            p_on.dense.gr_deferred_norm,
            p_on.dense.qsa_fused,
            p_on.dense.gdn_fuse);
        CHECK(id_off == id_on);
        CHECK(id_off.find("fast_path") == std::string::npos);
    }

    TEST_CASE("kv_identity: Card Files include card_profile_sha256 and card_hessian_sha256; portable GGUF unchanged") {
        const ttiom::test::TempDir tmp;

        auto write_tiny_card = [&](const std::string& filename,
                                   const std::string& prof_sha,
                                   bool gptq_enabled,
                                   const std::string& hess_sha) {
            std::vector<std::uint8_t> buf;
            auto push_u32 = [&](std::uint32_t v) {
                const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
                buf.insert(buf.end(), p, p + 4);
            };
            auto push_u64 = [&](std::uint64_t v) {
                const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
                buf.insert(buf.end(), p, p + 8);
            };
            auto push_str = [&](const std::string& s) {
                push_u64(s.size());
                buf.insert(buf.end(), s.begin(), s.end());
            };
            auto push_kv_u32 = [&](const std::string& k, std::uint32_t v) {
                push_str(k);
                push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT32));
                push_u32(v);
            };
            auto push_kv_str = [&](const std::string& k, const std::string& v) {
                push_str(k);
                push_u32(static_cast<std::uint32_t>(ttiom::gguf::ValueType::STRING));
                push_str(v);
            };

            const nlohmann::json prof = {
                {"profile_name", "C3-GPTQ-v1"},
                {"cli_profile", "c3-gptq"},
                {"dense_dtype", "bfp8_b"},
                {"expert_dtype", "bfp4_b"},
                {"shared_expert_dtype", "q8_code"},
                {"kv_dtype", "bfp8_b"},
                {"index_dtype", "bfp8_b"},
                {"fidelity",
                 {{"bulk_dense", "HiFi2"},
                  {"shared_expert", "HiFi4"},
                  {"small_dense", "HiFi4"},
                  {"lm_head", "LoFi"},
                  {"routed_experts", "LoFi"}}},
                {"overrides", nlohmann::json::object()},
                {"profile_sha256", prof_sha},
            };
            const nlohmann::json dev = {
                {"arch", "blackhole"},
                {"dram_banks", 8},
                {"worker_grid", nlohmann::json::array({11, 10})},
                {"page_alignment", 4096},
            };
            nlohmann::json gptq = {{"enabled", gptq_enabled}};
            if (gptq_enabled) {
                gptq["hessian_sha256"] = hess_sha;
            }
            const nlohmann::json src = {
                {"source_file", "hf_ckpt"},
                {"source_format", "hf_bf16"},
                {"source_sha256", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
                {"gptq", gptq},
            };
            const nlohmann::json exp_desc = {
                {"layout", "slot_pages"},
                {"banks", 1},
                {"kt", 2},
                {"nt", 2},
                {"nt_per_bank", 2},
                {"bank_stride_bytes", 2304},
                {"tile_bytes", 576},
                {"scale_offset_bytes", 0},
                {"group_k_tiles", 0},
                {"cols_per_worker", 0},
                {"experts", 2},
                {"pages_per_slot", 4},
                {"transforms", nlohmann::json::array({"slot_pages_bfp4"})},
            };
            const nlohmann::json tens = {
                {"blk.0.ffn_gate_exps.weight", exp_desc},
                {"blk.0.ffn_up_exps.weight", exp_desc},
                {"blk.0.ffn_down_exps.weight", exp_desc},
            };

            buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
            push_u32(3);
            push_u64(3);   // 3 expert tensors
            push_u64(11);  // 11 KVs
            push_kv_u32("general.alignment", 4096);
            push_kv_str("general.architecture", "qwen4exp");
            push_kv_u32("qwen4exp.block_count", 1);
            push_kv_u32("qwen4exp.expert_count", 2);
            push_kv_u32("qwen4exp.embedding_length", 64);
            push_kv_u32("qwen4exp.expert_feed_forward_length", 64);
            push_kv_u32("ttiom.card.layout_version", 2);
            push_kv_str("ttiom.card.profile", prof.dump());
            push_kv_str("ttiom.card.device", dev.dump());
            push_kv_str("ttiom.card.source", src.dump());
            push_kv_str("ttiom.card.tensors", tens.dump());

            std::uint64_t rel = 0;
            for (const char* tname :
                 {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}) {
                push_str(tname);
                push_u32(3);
                push_u64(64);
                push_u64(64);
                push_u64(2);
                push_u32(static_cast<std::uint32_t>(ttiom::gguf::Type::TTIOM_BFP4_B));
                push_u64(rel);
                rel += 8192;  // align_up(4608, 4096)
            }
            const std::uint64_t data_off = (buf.size() + 4095) / 4096 * 4096;
            buf.resize(data_off, 0);
            const auto p = tmp.path(filename);
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            f.close();
            std::filesystem::resize_file(p, data_off + rel);
            return p;
        };

        const std::string sha_p1(64, 'a');
        const std::string sha_p2(64, 'b');
        const std::string sha_h1(64, 'c');
        const std::string sha_h2(64, 'd');

        const GgufSet card_a(write_tiny_card("card_a.gguf", sha_p1, true, sha_h1));
        const GgufSet card_b(write_tiny_card("card_b.gguf", sha_p2, true, sha_h1));
        const GgufSet card_c(write_tiny_card("card_c.gguf", sha_p1, true, sha_h2));
        const GgufSet card_rtn(write_tiny_card("card_rtn.gguf", sha_p1, false, ""));
        const GgufSet portable(ttiom::test::engine::write_mini_gguf(tmp.path("portable.gguf")));

        const std::string id_a = ttiom::engine::kv_identity(card_a, ttiom::moe::DeviceMode::bfp4_native);
        const std::string id_b = ttiom::engine::kv_identity(card_b, ttiom::moe::DeviceMode::bfp4_native);
        const std::string id_c = ttiom::engine::kv_identity(card_c, ttiom::moe::DeviceMode::bfp4_native);
        const std::string id_rtn = ttiom::engine::kv_identity(card_rtn, ttiom::moe::DeviceMode::bfp4_native);
        const std::string id_port = ttiom::engine::kv_identity(portable, ttiom::moe::DeviceMode::bfp4_b);

        CHECK(id_a.find("\ndevice_form=bfp4_native\n") != std::string::npos);
        CHECK(id_a.find("\ncard_profile_sha256=" + sha_p1 + "\n") != std::string::npos);
        CHECK(id_a.ends_with("\ncard_hessian_sha256=" + sha_h1));
        CHECK(id_rtn.ends_with("\ncard_hessian_sha256=none"));
        CHECK(id_a != id_b);
        CHECK(id_a != id_c);
        CHECK(id_a != id_rtn);
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_a, "", 2) != ttiom::engine::detail::prompt_cache_ns(id_b, "", 2));
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_a, "", 2) != ttiom::engine::detail::prompt_cache_ns(id_c, "", 2));

        // Portable GGUF kv_identity is bitwise unchanged (no card_* keys).
        CHECK(id_port.find("card_profile_sha256") == std::string::npos);
        CHECK(id_port.find("card_hessian_sha256") == std::string::npos);
        CHECK(id_port.ends_with("\nmoe_fused_experts=0"));

        // bfp4_native Card Files include moe_fused_experts and isolate Prompt Cache entries between false and true.
        const std::string id_card_unfused = ttiom::engine::kv_identity(
            card_a, ttiom::moe::DeviceMode::bfp4_native, nullptr, true, false, false, "", false);
        const std::string id_card_fused = ttiom::engine::kv_identity(
            card_a, ttiom::moe::DeviceMode::bfp4_native, nullptr, true, false, false, "", true);
        CHECK(id_card_unfused.find("\ndevice_form=bfp4_native\n") != std::string::npos);
        CHECK(id_card_unfused.find("\nmoe_fused_experts=0\n") != std::string::npos);
        CHECK(id_card_fused.find("\nmoe_fused_experts=1\n") != std::string::npos);
        CHECK(id_card_unfused != id_card_fused);
        check_store_namespace_isolation(
            ttiom::engine::detail::prompt_cache_ns(id_card_unfused, "", 2),
            ttiom::engine::detail::prompt_cache_ns(id_card_fused, "", 2));
    }
}
