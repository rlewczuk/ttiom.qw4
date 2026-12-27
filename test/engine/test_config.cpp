// SPDX-License-Identifier: Apache-2.0

// ttiom::engine::Config against 002-ENGINE/ENGINE/CONFIG's Spec and acceptance.md, through its public API.

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp
#include <sys/wait.h>

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ttiom/engine/hardware_defaults.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/kv_policy.hpp"
#include "ttiom/engram/policy.hpp"
#include "support/mini_gguf.hpp"
#include "support/strict.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/protocol/event.hpp"

using nlohmann::json;
using ttiom::engine::Config;
using ttiom::engine::ConfigError;
using ttiom::engine::ConfigOptions;
using ttiom::engine::CpuTopology;
using ttiom::engine::HardwareRow;
using ttiom::engine::MemoryLimits;
using ttiom::engine::Source;

namespace {

// 16 cores, CPU n and n + 16 siblings: this machine.
CpuTopology smt16() {
    CpuTopology t;
    for (int c = 0; c < 16; ++c) {
        t.cores.push_back({c, c + 16});
    }
    return t;
}

// 8 cores, CPU n and n + 8 siblings: an 8-core/16-thread Zen 5 (one CCD).
CpuTopology smt8() {
    CpuTopology t;
    for (int c = 0; c < 8; ++c) {
        t.cores.push_back({c, c + 8});
    }
    return t;
}

CpuTopology plain8() {
    CpuTopology t;
    for (int c = 0; c < 8; ++c) {
        t.cores.push_back({c});
    }
    return t;
}

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

// This machine's limits: RLIMIT_MEMLOCK 160 GiB binds "auto" (MemAvailable 180 GiB − 8 GiB is larger).
MemoryLimits limits160() { return {.rlimit_memlock_soft = 160 * kGiB, .mem_available = 180 * kGiB}; }

// The built-in defaults: no hardware row (the table's cases pass their rows or the measured ones).
ConfigOptions options(bool fake = false) {
    static const std::vector<HardwareRow> no_rows;
    ConfigOptions o;
    o.fake = fake;
    o.topology = smt16();
    o.model_env = "/env/model.gguf";
    o.memory_limits = limits160();
    o.hardware_rows = &no_rows;
    o.check_gguf = false;  // model is a placeholder: no GGUF to read
    return o;
}

// A test table in the shape of the measured one: rows at 8 and 16 cores × 64 GiB, 128 GiB and 160 GiB, each
// form's values marked by the row (placement.tiered.swap_io_budget = cores × 1000 + cap in GiB).
std::vector<HardwareRow> test_rows() {
    std::vector<HardwareRow> rows;
    for (const int cores : {8, 16}) {
        for (const std::uint64_t gib : {64, 128, 160}) {
            const std::string name = std::to_string(cores) + "c-" + std::to_string(gib);
            const auto mark = static_cast<std::int64_t>(cores * 1000 + gib);
            rows.push_back(
                {.cores = cores,
                 .cap_mib = gib * 1024,
                 .name = name,
                 .forms = {
                     {.form = "bfp8_b",
                      .values = {{"placement.tiered.swap_io_budget", mark}, {"prefill.chunk_tokens", 4096}}},
                     {.form = "mxfp4",
                      .values = {{"placement.tiered.swap_io_budget", mark + 1}, {"prefill.sweep_tokens", 8192}}}}});
        }
    }
    return rows;
}

// A finished Config after the given --set values.
Config with_sets(std::initializer_list<const char*> sets, bool fake = false) {
    Config c(options(fake));
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

json event_of(const Config& c, double t = 0.0) {
    std::ostringstream os;
    c.write_config_event(os, t);
    return json::parse(os.str());
}

// A per-case directory under TMPDIR, removed at the end of the case.
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "ttiom-engine-config-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        path = tmpl;
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::filesystem::path write(const std::string& name, const std::string& text) const {
        const auto p = path / name;
        std::ofstream(p) << text;
        return p;
    }
};

// The ConfigError that f throws; fails the case when it throws nothing.
template <typename F>
ConfigError error_of(F f) {
    try {
        f();
    } catch (const ConfigError& e) {
        return e;
    }
    FAIL("no ConfigError");
    return ConfigError("(none)", "(none)");
}

// The ConfigError of one --set (and finish()).
ConfigError set_error(const char* set, bool fake = false) {
    return error_of([&] { (void)with_sets({set}, fake); });
}

void check_names(const ConfigError& e, const std::string& key) {
    CHECK(e.key() == key);
    CHECK(std::string(e.what()).rfind(key + ": ", 0) == 0);
}

// One shell command's result: stdout and stderr (trailing newlines cut) and its exit status, 128 + N when
// signal N killed it, as the shell reports one.
struct RunResult {
    std::string out;
    int status = 0;
    std::string err;
};

std::string trimmed(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
        s.pop_back();
    }
    return s;
}

// Runs cmd through sh. stderr goes to a temp file, not into out, so a warning cannot corrupt a compared value.
// Fails the case when popen or pclose themselves fail (with errno).
RunResult run(const std::string& cmd) {
    TempDir dir;
    const std::filesystem::path err_path = dir.path / "stderr";
    const std::string sh = "{ " + cmd + "\n} 2>'" + err_path.string() + "'";
    FILE* p = popen(sh.c_str(), "r");
    REQUIRE_MESSAGE(p != nullptr, "popen(", cmd, "): ", std::strerror(errno));
    RunResult r;
    std::array<char, 256> buf{};
    while (fgets(buf.data(), buf.size(), p) != nullptr) {
        r.out += buf.data();
    }
    const int st = pclose(p);
    REQUIRE_MESSAGE(st != -1, "pclose(", cmd, "): ", std::strerror(errno));
    r.status = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    std::ostringstream err;
    err << std::ifstream(err_path).rdbuf();
    r.out = trimmed(r.out);
    r.err = trimmed(err.str());
    return r;
}

// ../spec.md § Configuration keys, placement.* expanded to POLICY's to_json keys, and ARCH's six.
const std::set<std::string> engine_keys = {
    "model",
    "drafter",
    "context_length",
    "sessions",
    "spec",
    "spec_grammar_spans",
    "reproducible",
    "step_timeout_ms",
    "input.max_line_bytes",
    "device.id",
    "device.trace_region_mib",
    "prefill.chunk_tokens",
    "prefill.shared_chunk_tokens",
    "prefill.stream_slots",
    "prefill.sweep_tokens",
    "qwen4.kv_format",
    "qwen4.fp32",
    "qwen4.gr.fused",
    "qwen4.gr.deferred_norm",
    "qwen4.router.fused",
    "qwen4.shared_expert.layout",
    "qwen4.qsa.fused",
    "qwen4.qsa.score_fp32",
    "qwen4.qsa.topk_desc",
    "qwen4.gdn_fuse",
    "qwen4.engram_fused",
    "qwen4.drafter.head_vocab",
    "qwen4.head.shortlist_rescore",
    "qwen4.dense_stream",
    "qwen4.dense_reordered",
    "qwen4.dense_auto_bfp8",
    "qwen4.dense_q8_codes",
    "qwen4.dense_lossy",
    "qwen4.dense_lossy_fidelity",
    "threads.step_cpu",
    "threads.aux_cpus",
    "host.cpus",
    "host.spin_us",
    "host.decode_spin_us",
    "engram.decode_readers",
    "engram.batch_readers",
    "engram.cpus",
    "memory.lock_host_variants",
    "memory.cap_mib",
    "moe.host_fill",
    "moe.fused_experts",
    "moe.skip.candidates",
    "moe.skip.threshold",
    "moe.skip.layer_thresholds",
    "moe.skip.mass_budget",
    "moe.skip.min_keep",
    "moe.skip.renormalize",
    "moe.skip.substitute",
    "moe.skip.substitute_top",
    "moe.reproducible_tier",
    "moe.fast_path",
    "cache.budget_mib",
    "cache.reserve_mib",
    "cache.write_kib",
    "reader.calibration_file",
    "reader.cpus",
    "reader.depth",
    "reader.part_kib",
    "reader.engram_drive_depth",
    "reader.replica_dirs",
    "reader.replica_choice",
    "log.level",
    "perf.breakdown",
    "perf.sync_segments",
    "perf.layer_events",
    "prompt_cache.device.sessions",
    "prompt_cache.host.mib",
    "prompt_cache.ttl",
    "prompt_cache.orphan_ttl",
    "prompt_cache.min_tokens",
    "prompt_cache.log.break_tokens",
    "prompt_cache.log.dir",
    "prompt_cache.salt",
    "prompt_cache.reproducible",
    "prompt_cache.ssd.dirs",
    "prompt_cache.ssd.fsync",
    "prompt_cache.ssd.write_mib_s",
    "prompt_cache.ssd.persist",
    "prompt_cache.ssd.min_free_pct",
    "placement.policy",
    "placement.strata.heat_scale",
    "placement.strata.decay",
    "placement.strata.decay_tokens",
    "placement.strata.margin",
    "placement.strata.bonus",
    "placement.strata.max_inflight",
    "placement.tiered.host_margin",
    "placement.tiered.host_bonus",
    "placement.tiered.tail_keep",
    "placement.tiered.reserve_gain",
    "placement.tiered.reserve_max",
    "placement.tiered.swap_io_budget",
    "placement.tiered.swap_backlog_records",
    "placement.profile.shipped",
    "placement.profile.learned",
    "placement.profile.read_only",
    "placement.profile.shipped_only",
    "placement.trace",
};

const std::set<std::string> fake_keys = {
    "fake.salt",         "fake.eos_after",           "fake.step_ms",       "fake.hang_at_step",  "fake.join_at_step",
    "fake.join_marks",   "fake.join_every_ms",       "fake.join_stall",    "fake.throw_at_step", "fake.warn_at_step",
    "fake.tie_logits",   "fake.kv_logits",           "fake.special_logit", "fake.markup_logit",  "fake.cache_read_ms",
    "fake.ssd_disk_gib", "fake.cache_arrival_first", "fake.drafter",       "fake.draft_hits",
};

std::set<std::string> keys_of(const json& object) {
    std::set<std::string> keys;
    for (const auto& item : object.items()) {
        keys.insert(item.key());
    }
    return keys;
}

}  // namespace

TEST_SUITE("config") {
    TEST_CASE("precedence: default, file, --set, in command-line order") {
        TempDir dir;
        Config c(options());
        c.load_file(dir.write("c.json", R"({"context_length": 4096, "host": {"spin_us": 5}})"));
        c.apply_set("host.spin_us=7");
        c.finish();
        const json e = event_of(c);
        CHECK(e["config"]["reproducible"] == false);
        CHECK(e["source"]["reproducible"] == "default");
        CHECK(e["config"]["context_length"] == 4096);
        CHECK(e["source"]["context_length"] == "file");
        CHECK(e["config"]["host.spin_us"] == 7);
        CHECK(e["source"]["host.spin_us"] == "set");
        CHECK(c.source("context_length") == Source::file);
        CHECK(c.get_int("host.spin_us") == 7);

        CHECK(with_sets({"context_length=100", "context_length=200"}).get_int("context_length") == 200);
    }

    TEST_CASE("model: --model and --set in order, else the environment's") {
        {
            Config c(options());
            c.apply_model("/a.gguf");
            c.apply_set("model=/b.gguf");
            c.finish();
            CHECK(c.get_string("model") == "/b.gguf");
        }
        {
            Config c(options());
            c.apply_set("model=/b.gguf");
            c.apply_model("/a.gguf");
            c.finish();
            CHECK(c.get_string("model") == "/a.gguf");
            CHECK(c.source("model") == Source::set);
        }
        const Config c = with_sets({});
        CHECK(c.get_string("model") == "/env/model.gguf");
        CHECK(c.source("model") == Source::default_value);
    }

    TEST_CASE("a file takes nested prefixes and dotted keys alike") {
        TempDir dir;
        for (const char* text : {R"({"cache": {"budget_mib": 0}})", R"({"cache.budget_mib": 0})"}) {
            CAPTURE(text);
            Config c(options());
            c.load_file(dir.write("c.json", text));
            c.finish();
            CHECK(c.value("cache.budget_mib") == 0);
            CHECK(c.source("cache.budget_mib") == Source::file);
            CHECK(c.cache_budget_mib() == 0u);
        }
        Config c(options());
        c.load_file(dir.write("p.json", R"({"placement": {"strata": {"margin": 2}}, "placement.policy": "static"})"));
        c.finish();
        CHECK(c.placement().strata.margin == 2.0f);
        CHECK(c.placement().policy == "static");
    }

    TEST_CASE("every key is present, fake.* only in fake mode") {
        const json e = event_of(with_sets({}));
        CHECK(keys_of(e["config"]) == engine_keys);
        CHECK(keys_of(e["source"]) == engine_keys);

        std::set<std::string> all = engine_keys;
        all.insert(fake_keys.begin(), fake_keys.end());
        const json f = event_of(with_sets({}, true));
        CHECK(keys_of(f["config"]) == all);
        CHECK(keys_of(f["source"]) == all);
    }

    TEST_CASE("defaults") {
        const Config c = with_sets({});
        CHECK(c.get_int("context_length") == 131072);
        CHECK(c.get_int("step_timeout_ms") == 120000);
        CHECK(c.get_int("input.max_line_bytes") == 8388608);
        CHECK(c.get_int("device.trace_region_mib") == 256);
        CHECK(c.get_int("prefill.chunk_tokens") == 2048);
        CHECK(c.get_int("prefill.shared_chunk_tokens") == 2048);
        CHECK(c.get_int("cache.reserve_mib") == 600);
        CHECK(c.get_int("cache.write_kib") == 256);
        CHECK(c.get_int("engram.batch_readers") == 16);
        CHECK(c.get_bool("memory.lock_host_variants"));
        CHECK(c.get_string("log.level") == "info");
        CHECK(c.get_bool("perf.breakdown"));
        CHECK_FALSE(c.get_bool("perf.sync_segments"));
        CHECK_FALSE(c.get_bool("perf.layer_events"));
        CHECK(c.get_int("host.decode_spin_us") == 10000);
        CHECK(c.value("cache.budget_mib") == "auto");
        CHECK(c.cache_budget_mib() == std::nullopt);
        CHECK(c.value("memory.cap_mib") == "auto");
        CHECK(c.memory_cap_mib() == std::nullopt);
        CHECK(c.get_bool("moe.host_fill"));
        CHECK(c.get_bool("moe.fused_experts"));
        CHECK(c.get_bool("qwen4.dense_stream"));
        CHECK_FALSE(c.get_bool("qwen4.dense_reordered"));
        CHECK(c.get_bool("qwen4.dense_auto_bfp8"));
        CHECK_FALSE(c.get_bool("qwen4.dense_q8_codes"));
        CHECK(c.get_string("qwen4.dense_lossy").empty());
        CHECK(c.get_string("qwen4.dense_lossy_fidelity").empty());
        CHECK_FALSE(with_sets({"moe.fused_experts=false"}).get_bool("moe.fused_experts"));
        check_names(set_error("moe.fused_experts=yes"), "moe.fused_experts");
        ttiom::placement::Config tiered;  // the engine's policy default; the library's stays strata
        tiered.policy = "tiered";
        CHECK(c.placement() == tiered);
        CHECK(c.value("placement.policy") == "tiered");
        const Config f = with_sets({}, true);
        CHECK(f.get_int("fake.eos_after") == 16);
        CHECK(f.get_int("fake.hang_at_step") == -1);
        CHECK_FALSE(f.get_bool("fake.tie_logits"));
        CHECK_FALSE(f.get_bool("fake.kv_logits"));
        CHECK(f.get_number("fake.special_logit") == -30.0);
        CHECK(event_of(f)["config"]["fake.special_logit"] == -30.0);
        CHECK(f.value("fake.markup_logit").is_null());
        CHECK(event_of(f)["config"]["fake.markup_logit"].is_null());
    }

    TEST_CASE("retired keys: model_dir, host.form, host_model, cache.verify_checksums fail fast naming replacement") {
        check_names(set_error("model_dir=/m"), "model_dir");
        CHECK(std::string(set_error("model_dir=/m").what()).find("model") != std::string::npos);
        check_names(set_error("host.form=bfp8_b"), "host.form");
        CHECK(std::string(set_error("host.form=bfp8_b").what()).find("retired") != std::string::npos);
        check_names(set_error("host_model=/h.gguf"), "host_model");
        CHECK(std::string(set_error("host_model=/h.gguf").what()).find("retired") != std::string::npos);
        check_names(set_error("cache.verify_checksums=true"), "cache.verify_checksums");
        CHECK(std::string(set_error("cache.verify_checksums=true").what()).find("retired") != std::string::npos);
        TempDir dir;
        check_names(
            error_of([&] { Config(options()).load_file(dir.write("f.json", R"({"host": {"form": "bfp8_b"}})")); }),
            "host.form");
        check_names(
            error_of([&] { Config(options()).load_file(dir.write("m.json", R"({"model_dir": "/m"})")); }), "model_dir");
    }

    TEST_CASE("CPU defaults follow ARCH's rule over the topology") {
        const Config c = with_sets({});
        CHECK(c.get_int("threads.step_cpu") == 0);
        CHECK(c.get_string("host.cpus") == "2-17");  // over 8 cores: also the siblings of cores 0 and 1
        CHECK(c.get_string("threads.aux_cpus") == "18-31");
        CHECK(c.get_string("reader.cpus") == "1");        // the service CPUs: core 1's that the pool does not take
        CHECK(c.get_string("engram.cpus") == "1,18-20");  // service + 3 aux siblings for 4 parallel decode readers

        ConfigOptions e = options();
        e.topology = smt8();
        Config z(e);
        z.finish();
        CHECK(z.get_int("threads.step_cpu") == 0);
        CHECK(z.get_string("host.cpus") == "2-7");
        CHECK(z.get_string("threads.aux_cpus") == "8,10-15");
        CHECK(z.get_string("reader.cpus") == "1,9");
        CHECK(z.get_string("engram.cpus") == "1,9");

        ConfigOptions o = options();
        o.topology = plain8();
        Config p(o);
        p.finish();
        CHECK(p.get_int("threads.step_cpu") == 0);
        CHECK(p.get_string("host.cpus") == "2-7");
        CHECK(p.get_string("threads.aux_cpus") == "1-7");
        CHECK(p.get_string("reader.cpus") == "1");
        CHECK(p.get_string("engram.cpus") == "1");

        ConfigOptions two = options();  // fewer than 3 cores: no service CPUs
        two.topology = CpuTopology{{{0, 2}, {1, 3}}};
        Config t(two);
        t.finish();
        CHECK(t.get_string("reader.cpus").empty());
        CHECK(t.get_string("engram.cpus") == "3");
    }

    TEST_CASE("mask_cpu_topology keeps the affinity mask's CPUs") {
        std::vector<int> mask;
        for (int c = 0; c < 8; ++c) {
            mask.push_back(c);
            mask.push_back(c + 16);
        }
        const CpuTopology masked = ttiom::engine::mask_cpu_topology(smt16(), mask);
        REQUIRE(masked.cores.size() == 8);
        for (int c = 0; c < 8; ++c) {
            CHECK(masked.cores[c] == std::vector<int>{c, c + 16});
        }
        const CpuTopology partial = ttiom::engine::mask_cpu_topology(smt16(), {0, 1, 17});
        CHECK(partial.cores == std::vector<std::vector<int>>{{0}, {1, 17}});

        ConfigOptions o = options();  // `taskset -c 0-7,16-23` on this machine
        o.topology = masked;
        Config m(o);
        m.finish();
        CHECK(m.get_int("threads.step_cpu") == 0);
        CHECK(m.get_string("host.cpus") == "2-7");
        CHECK(m.get_string("threads.aux_cpus") == "16,18-23");
        CHECK(m.get_string("reader.cpus") == "1,17");
        CHECK(m.get_string("engram.cpus") == "1,17");
    }

    TEST_CASE("reader.* keys: defaults and checks") {
        const Config c = with_sets({});
        CHECK(c.value("reader.depth") == "auto");
        CHECK(c.get_int("reader.part_kib") == 4096);
        CHECK(c.value("reader.engram_drive_depth") == "auto");
        CHECK(with_sets({"reader.depth=nvme0n1=1,nvme2n1=8"}).value("reader.depth") == "nvme0n1=1,nvme2n1=8");
        CHECK(with_sets({"reader.part_kib=68"}).get_int("reader.part_kib") == 68);
        CHECK(with_sets({"reader.engram_drive_depth=3"}).value("reader.engram_drive_depth") == 3);
        CHECK(with_sets({"reader.cpus="}).get_cpus("reader.cpus").empty());
        for (const char* bad : {"reader.depth=", "reader.depth=nvme0n1", "reader.depth=nvme0n1=0", "reader.depth=3"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "reader.depth");
        }
        check_names(set_error("reader.part_kib=67"), "reader.part_kib");
        check_names(set_error("reader.part_kib=4097"), "reader.part_kib");
        check_names(set_error("reader.engram_drive_depth=0"), "reader.engram_drive_depth");
        check_names(set_error("reader.engram_drive_depth=x"), "reader.engram_drive_depth");
        check_names(set_error("reader.cpus=1-x"), "reader.cpus");
    }

    TEST_CASE("reader.replica_dirs: [] by default, a JSON array of non-empty strings; reader.replica_choice") {
        const Config c = with_sets({});
        CHECK(c.value("reader.replica_dirs") == json::array());
        CHECK(c.get_paths("reader.replica_dirs").empty());
        CHECK(c.source("reader.replica_dirs") == ttiom::engine::Source::default_value);
        CHECK(
            with_sets({R"(reader.replica_dirs=["/a","/b"])"}).get_paths("reader.replica_dirs") ==
            std::vector<std::filesystem::path>{"/a", "/b"});
        CHECK(with_sets({"reader.replica_dirs=[]"}).get_paths("reader.replica_dirs").empty());
        for (const char* bad :
             {"reader.replica_dirs=/a",
              R"(reader.replica_dirs="/a")",
              "reader.replica_dirs=3",
              R"(reader.replica_dirs=["/a",1])",
              R"(reader.replica_dirs=["/a",""])"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "reader.replica_dirs");
        }
        CHECK(c.get_string("reader.replica_choice") == "expected");
        CHECK(with_sets({"reader.replica_choice=round_robin"}).get_string("reader.replica_choice") == "round_robin");
        check_names(set_error("reader.replica_choice=random"), "reader.replica_choice");
        // DEMAND-SPLIT's key is not COPIES'.
        const ConfigError split = set_error("reader.demand_split=2");
        check_names(split, "reader.demand_split");
        CHECK(std::string(split.what()).find("unknown key") != std::string::npos);
    }

    TEST_CASE("read_cpu_topology finds this machine's cores") {
        const CpuTopology t = ttiom::engine::read_cpu_topology();
        REQUIRE_FALSE(t.cores.empty());
        for (std::size_t i = 0; i < t.cores.size(); ++i) {
            REQUIRE_FALSE(t.cores[i].empty());
            if (i > 0) {
                CHECK(t.cores[i - 1][0] < t.cores[i][0]);
            }
        }
    }

    TEST_CASE("--set values") {
        const Config c = with_sets({"cache.budget_mib=auto", "reader.cpus=1", "host.cpus=2-15", "model=/x=y.gguf"});
        CHECK(c.value("cache.budget_mib") == "auto");
        CHECK(c.cache_budget_mib() == std::nullopt);
        CHECK(c.value("reader.cpus") == "1");
        CHECK(c.get_cpus("reader.cpus") == std::vector<int>{1});
        CHECK(c.value("host.cpus") == "2-15");
        CHECK(c.get_string("model") == "/x=y.gguf");
        CHECK(with_sets({"cache.budget_mib=0"}).value("cache.budget_mib") == 0);
        CHECK(with_sets({"reader.cpus="}).get_cpus("reader.cpus").empty());  // unpinned
        CHECK_FALSE(with_sets({"perf.breakdown=false"}).get_bool("perf.breakdown"));
        CHECK(with_sets({"perf.sync_segments=true"}).get_bool("perf.sync_segments"));

        const ConfigError e = set_error("context_length");
        CHECK(e.key() == "context_length");
        CHECK(std::string(e.what()).rfind("context_length: ", 0) == 0);
    }

    TEST_CASE("bad_config names the key: unknown, wrong type, out of range") {
        TempDir dir;
        check_names(set_error("cache.nope=1"), "cache.nope");
        // Retired by PROMOTION-READS (docs/architecture.md § 10.9).
        for (const char* retired :
             {"cache.io_threads", "cache.io_cpus", "cache.direct_io", "cache.staging_mib", "cache.staging_buffers"}) {
            CAPTURE(retired);
            const ConfigError e = set_error((std::string(retired) + "=1").c_str());
            check_names(e, retired);
            CHECK(std::string(e.what()).find("unknown key") != std::string::npos);
            CHECK_FALSE(event_of(with_sets({}))["config"].contains(retired));
        }
        check_names(
            error_of([&] { Config(options()).load_file(dir.write("u.json", R"({"cache": {"nope": 1}})")); }),
            "cache.nope");
        check_names(
            error_of([&] { Config(options()).load_file(dir.write("t.json", R"({"context_length": 1.5})")); }),
            "context_length");
        check_names(set_error("reproducible=3"), "reproducible");
        check_names(set_error("context_length=\"x\""), "context_length");
        check_names(set_error("context_length=1048577"), "context_length");
        check_names(set_error("context_length=0"), "context_length");
        check_names(set_error("context_length=100.0"), "context_length");
        check_names(set_error("step_timeout_ms=999"), "step_timeout_ms");
        check_names(set_error("input.max_line_bytes=4095"), "input.max_line_bytes");
        CHECK(with_sets({"input.max_line_bytes=4096"}).get_int("input.max_line_bytes") == 4096);
        check_names(set_error("prefill.chunk_tokens=48"), "prefill.chunk_tokens");
        check_names(set_error("prefill.chunk_tokens=288"), "prefill.chunk_tokens");
        CHECK(with_sets({"prefill.chunk_tokens=224"}).get_int("prefill.chunk_tokens") == 224);
        check_names(set_error("log.level=loud"), "log.level");
        check_names(set_error("host.form=q4"), "host.form");
        check_names(set_error("host.form=\"MXFP4\""), "host.form");
        check_names(set_error("host.cpus="), "host.cpus");
        check_names(set_error("host.cpus=3-x"), "host.cpus");
        check_names(set_error("cache.budget_mib=-1"), "cache.budget_mib");
    }

    TEST_CASE("prefill.shared_chunk_tokens: the chunk's int rule, clamped to the chunk; the reserve follows R") {
        check_names(set_error("prefill.shared_chunk_tokens=1000"), "prefill.shared_chunk_tokens");
        check_names(set_error("prefill.shared_chunk_tokens=31"), "prefill.shared_chunk_tokens");
        check_names(set_error("prefill.shared_chunk_tokens=2336"), "prefill.shared_chunk_tokens");
        CHECK(with_sets({"prefill.chunk_tokens=8192"}).get_int("prefill.shared_chunk_tokens") == 2048);
        CHECK(with_sets({"prefill.shared_chunk_tokens=512"}).get_int("prefill.shared_chunk_tokens") == 512);
        // Above the chunk: the config event shows the effective size, with the source the user set.
        const Config c = with_sets({"prefill.chunk_tokens=2048", "prefill.shared_chunk_tokens=4096"});
        CHECK(c.get_int("prefill.shared_chunk_tokens") == 2048);
        const json e = event_of(c);
        CHECK(e["config"]["prefill.shared_chunk_tokens"] == 2048);
        CHECK(e["source"]["prefill.shared_chunk_tokens"] == "set");
        // cache.reserve_mib's default: max(600, R / 8 + 88) MiB; an explicit value wins.
        CHECK(with_sets({"prefill.chunk_tokens=2048"}).get_int("cache.reserve_mib") == 600);
        CHECK(with_sets({"prefill.chunk_tokens=4096"}).get_int("cache.reserve_mib") == 600);
        const Config grown = with_sets({"prefill.chunk_tokens=8192"});
        CHECK(grown.get_int("cache.reserve_mib") == 1112);
        CHECK(event_of(grown)["source"]["cache.reserve_mib"] == "default");
        CHECK(with_sets({"prefill.chunk_tokens=8192", "cache.reserve_mib=700"}).get_int("cache.reserve_mib") == 700);
    }

    TEST_CASE("prefill.sweep_tokens: \"auto\" by default; a set int is whole chunks, at most context_length") {
        CHECK(with_sets({}).value("prefill.sweep_tokens") == "auto");
        CHECK(with_sets({"prefill.sweep_tokens=8192"}).value("prefill.sweep_tokens") == 8192);
        CHECK(with_sets({"prefill.sweep_tokens=2048"}).value("prefill.sweep_tokens") == 2048);  // the chunk: no sweep
        CHECK(
            with_sets({"prefill.chunk_tokens=8192", "prefill.sweep_tokens=32768"}).value("prefill.sweep_tokens") ==
            32768);
        check_names(set_error("prefill.sweep_tokens=3000"), "prefill.sweep_tokens");
        check_names(set_error("prefill.sweep_tokens=1024"), "prefill.sweep_tokens");  // below the chunk
        check_names(
            error_of([] { (void)with_sets({"context_length=8192", "prefill.sweep_tokens=16384"}); }),
            "prefill.sweep_tokens");
        CHECK(with_sets({"context_length=8192", "prefill.sweep_tokens=8192"}).value("prefill.sweep_tokens") == 8192);
        check_names(set_error("prefill.sweep_tokens=\"big\""), "prefill.sweep_tokens");
        // A sweep runs at the chunk shape, which a 32-row chunk does not have.
        check_names(
            error_of([] { (void)with_sets({"prefill.chunk_tokens=32", "prefill.sweep_tokens=64"}); }),
            "prefill.sweep_tokens");
        CHECK(with_sets({"prefill.chunk_tokens=32", "prefill.sweep_tokens=32"}).value("prefill.sweep_tokens") == 32);
        // Reproducible Mode at sessions > 1 runs no sweep, so a store for one is refused; at sessions 1, or the chunk,
        // it is allowed.
        check_names(
            error_of([] { (void)with_sets({"reproducible=true", "sessions=2", "prefill.sweep_tokens=8192"}); }),
            "prefill.sweep_tokens");
        CHECK(
            with_sets({"reproducible=true", "sessions=2", "prefill.sweep_tokens=2048"}).value("prefill.sweep_tokens") ==
            2048);
        CHECK(with_sets({"reproducible=true", "prefill.sweep_tokens=8192"}).value("prefill.sweep_tokens") == 8192);
    }

    TEST_CASE("moe.skip.*: defaults (off) in the config event; values; out-of-range values name the key") {
        const Config d = with_sets({});
        CHECK(d.get_string("moe.skip.candidates") == "off");
        CHECK(d.get_number("moe.skip.threshold") == 0.0);
        CHECK(d.get_string("moe.skip.layer_thresholds").empty());
        CHECK(d.get_number("moe.skip.mass_budget") == 0.0);
        CHECK(d.get_int("moe.skip.min_keep") == 2);
        CHECK_FALSE(d.get_bool("moe.skip.renormalize"));
        CHECK_FALSE(d.get_bool("moe.skip.substitute"));
        CHECK(d.get_int("moe.skip.substitute_top") == 12);
        const json e = event_of(d);
        CHECK(e["config"]["moe.skip.candidates"] == "off");
        CHECK(e["config"]["moe.skip.threshold"] == 0.0);
        CHECK(e["config"]["moe.skip.layer_thresholds"] == "");
        CHECK(e["config"]["moe.skip.mass_budget"] == 0.0);
        CHECK(e["config"]["moe.skip.min_keep"] == 2);
        CHECK(e["config"]["moe.skip.renormalize"] == false);
        CHECK(e["config"]["moe.skip.substitute"] == false);
        CHECK(e["config"]["moe.skip.substitute_top"] == 12);
        CHECK(e["source"]["moe.skip.mass_budget"] == "default");
        CHECK(ttiom::engine::inactive_skip_keys(d).empty());

        const Config c = with_sets(
            {"moe.skip.candidates=cold",
             "moe.skip.threshold=0.05",
             "moe.skip.layer_thresholds=3:0.1,39:0",
             "moe.skip.mass_budget=1",
             "moe.skip.min_keep=8",
             "moe.skip.substitute_top=256"});
        CHECK(c.get_string("moe.skip.candidates") == "cold");
        CHECK(c.get_number("moe.skip.threshold") == 0.05);
        CHECK(c.get_number("moe.skip.mass_budget") == 1.0);
        CHECK(c.get_int("moe.skip.min_keep") == 8);
        CHECK(c.get_int("moe.skip.substitute_top") == 256);
        CHECK(
            ttiom::engine::parse_layer_thresholds(c.get_string("moe.skip.layer_thresholds"), 40) ==
            std::vector<std::pair<int, double>>{{3, 0.1}, {39, 0.0}});
        CHECK(ttiom::engine::inactive_skip_keys(c).empty());  // candidates on
        CHECK(with_sets({"moe.skip.candidates=offline"}).get_string("moe.skip.candidates") == "offline");

        for (const char* bad :
             {"moe.skip.candidates=all",
              "moe.skip.threshold=1.5",
              "moe.skip.threshold=-0.1",
              "moe.skip.threshold=x",
              "moe.skip.mass_budget=1.01",
              "moe.skip.layer_thresholds=40:0.1",
              "moe.skip.layer_thresholds=3:x",
              "moe.skip.layer_thresholds=3:1.5",
              "moe.skip.layer_thresholds=3",
              "moe.skip.layer_thresholds=3:0.1,,4:0.1",
              "moe.skip.layer_thresholds=3:0.1,3:0.2",
              "moe.skip.layer_thresholds=-1:0.1",
              "moe.skip.layer_thresholds=5",
              "moe.skip.min_keep=0",
              "moe.skip.min_keep=9",
              "moe.skip.substitute_top=8",
              "moe.skip.substitute_top=257",
              "moe.skip.renormalize=1"}) {
            CAPTURE(bad);
            const std::string set = bad;
            check_names(set_error(bad), set.substr(0, set.find('=')));
        }
        CHECK_THROWS_AS(ttiom::engine::parse_layer_thresholds("3", 40), ConfigError);  // --set reads 3 as a number
        CHECK_THROWS_AS(ttiom::engine::parse_layer_thresholds("3:0.1,", 40), ConfigError);
        CHECK(ttiom::engine::parse_layer_thresholds("", 40).empty());
    }

    TEST_CASE("moe.skip.*: check_skip_bounds enforces Qwen4's layers, experts and k") {
        using ttiom::engine::check_skip_bounds;
        CHECK_NOTHROW(check_skip_bounds(8, 9, "39:0.1"));
        CHECK_NOTHROW(check_skip_bounds(1, 256, ""));
        const auto refused =
            [&](std::int64_t min_keep, std::int64_t top, const char* thresholds, const char* key, const char* range) {
                CAPTURE(min_keep);
                CAPTURE(top);
                CAPTURE(thresholds);
                const ConfigError e = error_of([&] { check_skip_bounds(min_keep, top, thresholds); });
                check_names(e, key);
                CHECK(std::string(e.what()).find(range) != std::string::npos);
            };
        refused(9, 12, "", "moe.skip.min_keep", "out of range 1..8");
        refused(0, 12, "", "moe.skip.min_keep", "out of range 1..8");
        refused(2, 8, "", "moe.skip.substitute_top", "out of range 9..256");
        refused(2, 257, "", "moe.skip.substitute_top", "out of range 9..256");
        refused(2, 12, "40:0.1", "moe.skip.layer_thresholds", "L 0..39");
    }

    TEST_CASE("moe.skip.*: Qwen4's bounds keep their texts") {
        CHECK(std::string(set_error("moe.skip.min_keep=9").what()) == "moe.skip.min_keep: out of range 1..8");
        CHECK(
            std::string(set_error("moe.skip.substitute_top=8").what()) ==
            "moe.skip.substitute_top: out of range 9..256");
        CHECK(
            std::string(set_error("moe.skip.layer_thresholds=40:0.1").what()) ==
            "moe.skip.layer_thresholds: item \"40:0.1\": the layer is out of range (\"L:v,L:v\", L 0..39, v 0..1)");
    }

    TEST_CASE("moe.skip.*: inactive_skip_keys lists the non-default rule keys while candidates is off") {
        CHECK(
            ttiom::engine::inactive_skip_keys(with_sets({"moe.skip.mass_budget=0.2", "moe.skip.substitute=true"})) ==
            std::vector<std::string>{"moe.skip.mass_budget", "moe.skip.substitute"});
        // A value equal to the default is not listed, whatever its source.
        CHECK(ttiom::engine::inactive_skip_keys(with_sets({"moe.skip.threshold=0", "moe.skip.min_keep=2"})).empty());
    }

    TEST_CASE("moe.reproducible_tier: frozen by default; host accepted; inactive only host outside Reproducible Mode") {
        const Config d = with_sets({});
        CHECK(d.get_string("moe.reproducible_tier") == "frozen");
        const json e = event_of(d);
        CHECK(e["config"]["moe.reproducible_tier"] == "frozen");
        CHECK(e["source"]["moe.reproducible_tier"] == "default");
        CHECK(with_sets({"moe.reproducible_tier=host"}).get_string("moe.reproducible_tier") == "host");
        check_names(set_error("moe.reproducible_tier=cpu"), "moe.reproducible_tier");

        using ttiom::engine::reproducible_tier_inactive;
        CHECK(reproducible_tier_inactive(with_sets({"moe.reproducible_tier=host"})));
        CHECK_FALSE(reproducible_tier_inactive(with_sets({"moe.reproducible_tier=host", "reproducible=true"})));
        CHECK_FALSE(reproducible_tier_inactive(with_sets({"moe.reproducible_tier=frozen"})));
        CHECK_FALSE(reproducible_tier_inactive(d));
    }

    TEST_CASE("moe.fast_path: true by default, bool override, threads to dense::Config and MoeOptions") {
        const Config d = with_sets({});
        CHECK(d.get_bool("moe.fast_path"));
        CHECK(d.source("moe.fast_path") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["moe.fast_path"] == true);
        CHECK(de["source"]["moe.fast_path"] == "default");

        const Config t = with_sets({"moe.fast_path=false"});
        CHECK_FALSE(t.get_bool("moe.fast_path"));
        CHECK(t.source("moe.fast_path") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["moe.fast_path"] == false);
        CHECK(te["source"]["moe.fast_path"] == "set");

        for (const char* bad : {"moe.fast_path=yes", "moe.fast_path=1", "moe.fast_path=0", "moe.fast_path=abc"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "moe.fast_path");
        }

        const Config r = with_sets({"reproducible=true"});
        CHECK(r.get_bool("moe.fast_path"));
        CHECK(r.source("moe.fast_path") == Source::default_value);

        const auto p_default = ttiom::engine::device_params(with_sets({"model=/m.gguf"}));
        CHECK(p_default.dense.moe_fast_path);
        CHECK(p_default.moe.fast_path);
        const auto p_off = ttiom::engine::device_params(with_sets({"model=/m.gguf", "moe.fast_path=false"}));
        CHECK_FALSE(p_off.dense.moe_fast_path);
        CHECK_FALSE(p_off.moe.fast_path);
    }

    TEST_CASE("qwen4.router.fused: true by default, bool override, threads to dense::Config") {
        const Config d = with_sets({});
        CHECK(d.get_bool("qwen4.router.fused"));
        CHECK(d.source("qwen4.router.fused") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.router.fused"] == true);
        CHECK(de["source"]["qwen4.router.fused"] == "default");

        const Config t = with_sets({"qwen4.router.fused=false"});
        CHECK_FALSE(t.get_bool("qwen4.router.fused"));
        CHECK(t.source("qwen4.router.fused") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.router.fused"] == false);
        CHECK(te["source"]["qwen4.router.fused"] == "set");

        for (const char* bad :
             {"qwen4.router.fused=yes", "qwen4.router.fused=1", "qwen4.router.fused=0", "qwen4.router.fused=abc"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "qwen4.router.fused");
        }

        const Config r = with_sets({"reproducible=true"});
        CHECK(r.get_bool("qwen4.router.fused"));
        CHECK(r.source("qwen4.router.fused") == Source::default_value);

        const auto p_default = ttiom::engine::device_params(with_sets({"model=/m.gguf"}));
        CHECK(p_default.dense.router_fused);
        const auto p_off = ttiom::engine::device_params(with_sets({"model=/m.gguf", "qwen4.router.fused=false"}));
        CHECK_FALSE(p_off.dense.router_fused);
        CHECK(ttiom::dense::Config{}.router_fused);
    }

    TEST_CASE("qwen4.shared_expert.layout: concurrent by default, enum override, threads to dense::Config") {
        const Config d = with_sets({});
        CHECK(d.get_string("qwen4.shared_expert.layout") == "concurrent");
        CHECK(d.source("qwen4.shared_expert.layout") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.shared_expert.layout"] == "concurrent");
        CHECK(de["source"]["qwen4.shared_expert.layout"] == "default");

        for (const char* valid : {"off", "fused", "concurrent"}) {
            CAPTURE(valid);
            const std::string kv = std::string("qwen4.shared_expert.layout=") + valid;
            const Config c = with_sets({kv.c_str()});
            CHECK(c.get_string("qwen4.shared_expert.layout") == valid);
            CHECK(c.source("qwen4.shared_expert.layout") == Source::set);
            const json ce = event_of(c);
            CHECK(ce["config"]["qwen4.shared_expert.layout"] == valid);
            CHECK(ce["source"]["qwen4.shared_expert.layout"] == "set");
        }

        for (const char* bad :
             {"qwen4.shared_expert.layout=true",
              "qwen4.shared_expert.layout=false",
              "qwen4.shared_expert.layout=layout2b",
              "qwen4.shared_expert.layout="}) {
            CAPTURE(bad);
            check_names(set_error(bad), "qwen4.shared_expert.layout");
        }

        const Config r = with_sets({"reproducible=true"});
        CHECK(r.get_string("qwen4.shared_expert.layout") == "concurrent");
        CHECK(r.source("qwen4.shared_expert.layout") == Source::default_value);

        const auto p_default = ttiom::engine::device_params(with_sets({"model=/m.gguf"}));
        CHECK(p_default.dense.shared_expert_layout == "concurrent");
        const auto p_off = ttiom::engine::device_params(with_sets({"model=/m.gguf", "qwen4.shared_expert.layout=off"}));
        CHECK(p_off.dense.shared_expert_layout == "off");
        const auto p_fused =
            ttiom::engine::device_params(with_sets({"model=/m.gguf", "qwen4.shared_expert.layout=fused"}));
        CHECK(p_fused.dense.shared_expert_layout == "fused");
        const auto p_concurrent =
            ttiom::engine::device_params(with_sets({"model=/m.gguf", "qwen4.shared_expert.layout=concurrent"}));
        CHECK(p_concurrent.dense.shared_expert_layout == "concurrent");
        CHECK(ttiom::dense::Config{}.shared_expert_layout == "concurrent");
    }

    TEST_CASE("qwen4.fp32 and qwen4.kv_format reach the dense config directly") {
        const TempDir dir;
        const auto gguf = ttiom::test::engine::write_mini_gguf(dir.path / "mini.gguf");
        const auto qwen_dense = [&](std::initializer_list<const char*> sets) {
            ConfigOptions o = options();
            o.check_gguf = true;
            Config c(o);
            c.apply_model(gguf);
            for (const char* s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return ttiom::engine::device_params(c).dense;
        };
        CHECK(qwen_dense({}).kv_format == "bfp8_b");
        CHECK(qwen_dense({"qwen4.kv_format=bf16"}).kv_format == "bf16");
        CHECK(qwen_dense({}).fp32 == "hc,qsa,indexer,router");
        CHECK(qwen_dense({"qwen4.fp32=qsa"}).fp32 == "qsa");
        CHECK(qwen_dense({}).gr_fused);
        CHECK_FALSE(qwen_dense({"qwen4.gr.fused=false"}).gr_fused);
        CHECK_FALSE(qwen_dense({}).gr_deferred_norm);
        CHECK(qwen_dense({"qwen4.gr.deferred_norm=true"}).gr_deferred_norm);
        CHECK(qwen_dense({}).qsa_fused);
        CHECK(qwen_dense({"qwen4.qsa.fused=true"}).qsa_fused);
        CHECK_FALSE(qwen_dense({"qwen4.qsa.fused=false"}).qsa_fused);
        CHECK_FALSE(qwen_dense({}).qsa_score_fp32);
        CHECK(qwen_dense({"qwen4.qsa.score_fp32=true"}).qsa_score_fp32);
        CHECK(qwen_dense({"qwen4.qsa.fused=true", "qwen4.qsa.score_fp32=true"}).qsa_score_fp32);
        CHECK_FALSE(qwen_dense({"qwen4.qsa.fused=true", "qwen4.qsa.score_fp32=false"}).qsa_score_fp32);
        {
            const ConfigError e =
                error_of([&] { (void)qwen_dense({"qwen4.qsa.fused=false", "qwen4.qsa.score_fp32=true"}); });
            CHECK(e.key() == "qwen4.qsa.score_fp32");
            CHECK(std::string(e.what()).find("qwen4.qsa.score_fp32") != std::string::npos);
            CHECK(std::string(e.what()).find("qwen4.qsa.fused") != std::string::npos);
        }
        CHECK(qwen_dense({}).qsa_topk_desc);
        CHECK(qwen_dense({"qwen4.qsa.topk_desc=true"}).qsa_topk_desc);
        CHECK(qwen_dense({"qwen4.qsa.fused=true", "qwen4.qsa.topk_desc=true"}).qsa_topk_desc);
        CHECK_FALSE(qwen_dense({"qwen4.qsa.fused=true", "qwen4.qsa.topk_desc=false"}).qsa_topk_desc);
        CHECK_FALSE(qwen_dense({"qwen4.qsa.fused=false", "qwen4.qsa.topk_desc=false"}).qsa_topk_desc);
        CHECK(qwen_dense({"qwen4.qsa.fused=false"}).qsa_topk_desc);
        {
            const ConfigError e =
                error_of([&] { (void)qwen_dense({"qwen4.qsa.fused=false", "qwen4.qsa.topk_desc=true"}); });
            CHECK(e.key() == "qwen4.qsa.topk_desc");
            CHECK(std::string(e.what()).find("qwen4.qsa.topk_desc") != std::string::npos);
            CHECK(std::string(e.what()).find("qwen4.qsa.fused") != std::string::npos);
        }
        CHECK(qwen_dense({}).gdn_fuse == "proj,gates,norm");
        CHECK(qwen_dense({"qwen4.gdn_fuse=norm,proj"}).gdn_fuse == "proj,norm");
        CHECK(qwen_dense({"qwen4.gdn_fuse="}).gdn_fuse.empty());
        CHECK(qwen_dense({}).engram_fused);
        CHECK(qwen_dense({"qwen4.engram_fused=true"}).engram_fused);
        CHECK_FALSE(qwen_dense({"qwen4.engram_fused=false"}).engram_fused);
        CHECK(qwen_dense({}).moe_fused_experts);
        CHECK_FALSE(qwen_dense({"moe.fused_experts=false"}).moe_fused_experts);
        CHECK(qwen_dense({}).dense_stream);
        CHECK_FALSE(qwen_dense({"qwen4.dense_stream=false"}).dense_stream);
        CHECK_FALSE(qwen_dense({}).dense_reordered);
        CHECK(qwen_dense({"qwen4.dense_reordered=true"}).dense_reordered);
        CHECK_FALSE(qwen_dense({"qwen4.dense_reordered=false"}).dense_reordered);
        CHECK(qwen_dense({}).dense_auto_bfp8);
        CHECK_FALSE(qwen_dense({"qwen4.dense_auto_bfp8=false"}).dense_auto_bfp8);
        CHECK_FALSE(qwen_dense({}).dense_q8_codes);
        CHECK_FALSE(qwen_dense({"qwen4.dense_q8_codes=false"}).dense_q8_codes);
        CHECK(qwen_dense({"qwen4.dense_q8_codes=true"}).dense_q8_codes);
        CHECK(qwen_dense({}).dense_lossy.empty());
        CHECK(qwen_dense({}).dense_lossy_fidelity.empty());
        const auto dense = qwen_dense(
            {"qwen4.dense_stream=true",
             "qwen4.dense_reordered=true",
             "qwen4.dense_auto_bfp8=true",
             "qwen4.dense_q8_codes=true",
             "qwen4.dense_lossy=gdn_z,qsa_k",
             "qwen4.dense_lossy_fidelity=gdn_z=hifi2"});
        CHECK(dense.dense_stream);
        CHECK(dense.dense_reordered);
        CHECK(dense.dense_auto_bfp8);
        CHECK(dense.dense_q8_codes);
        CHECK(dense.dense_lossy == "qsa_k,gdn_z");
        CHECK(dense.dense_lossy_fidelity == "gdn_z=hifi2");
    }

    TEST_CASE("qwen4.dense_*: booleans, canonical lists, illegal values and conflicts") {
        const Config d = with_sets({});
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.dense_stream"] == true);
        CHECK(de["config"]["qwen4.dense_reordered"] == false);
        CHECK(de["config"]["qwen4.dense_auto_bfp8"] == true);
        CHECK(de["config"]["qwen4.dense_q8_codes"] == false);
        CHECK(de["config"]["qwen4.dense_lossy"] == "");
        CHECK(de["config"]["qwen4.dense_lossy_fidelity"] == "");

        for (const char* key :
             {"qwen4.dense_stream", "qwen4.dense_reordered", "qwen4.dense_auto_bfp8", "qwen4.dense_q8_codes"}) {
            CAPTURE(key);
            const std::string on_set = std::string(key) + "=true";
            const Config on = with_sets({on_set.c_str()});
            CHECK(on.get_bool(key));
            CHECK(on.source(key) == Source::set);
            for (const char* bad : {"yes", "1", "0", "abc"}) {
                const std::string set = std::string(key) + "=" + bad;
                check_names(set_error(set.c_str()), key);
            }
        }

        // dense_lossy: canonical family order; unknown, empty or repeated entries are bad_config.
        for (const char* given : {"shared,qsa_k,gdn_z,lm_head", "lm_head,gdn_z,qsa_k,shared"}) {
            const std::string set = std::string("qwen4.dense_lossy=") + given;
            const Config c = with_sets({set.c_str()});
            CHECK(c.get_string("qwen4.dense_lossy") == "qsa_k,lm_head,gdn_z,shared");
            CHECK(c.source("qwen4.dense_lossy") == Source::set);
            CHECK(event_of(c)["config"]["qwen4.dense_lossy"] == "qsa_k,lm_head,gdn_z,shared");
        }
        CHECK(with_sets({"qwen4.dense_lossy="}).get_string("qwen4.dense_lossy").empty());
        CHECK(with_sets({"qwen4.dense_lossy=\"\""}).get_string("qwen4.dense_lossy").empty());
        {
            // The vocabulary and canonical order come from dense::kDenseLossyFamilies.
            std::string reversed;
            for (std::size_t i = std::size(ttiom::dense::kDenseLossyFamilies); i-- > 0;) {
                reversed += (reversed.empty() ? "" : ",") + std::string(ttiom::dense::kDenseLossyFamilies[i]);
            }
            std::string canonical;
            for (const auto family : ttiom::dense::kDenseLossyFamilies) {
                canonical += (canonical.empty() ? "" : ",") + std::string(family);
            }
            const Config c = with_sets({("qwen4.dense_lossy=" + reversed).c_str()});
            CHECK(c.get_string("qwen4.dense_lossy") == canonical);
        }
        for (const char* bad : {"bogus", "qsa_k,", ",lm_head", "gdn_z,gdn_z", "QSA_K", "qsa_v"}) {
            const std::string set = std::string("qwen4.dense_lossy=") + bad;
            check_names(set_error(set.c_str()), "qwen4.dense_lossy");
        }

        // dense_lossy_fidelity: canonical family order; malformed/unknown/repeated/shared-non-hifi4/out-of-subset.
        {
            const Config c = with_sets(
                {"qwen4.dense_lossy=shared,qsa_k,gdn_z,lm_head",
                 "qwen4.dense_lossy_fidelity=shared=hifi4,gdn_z=hifi2,lm_head=lofi,qsa_k=hifi4"});
            CHECK(c.get_string("qwen4.dense_lossy_fidelity") == "qsa_k=hifi4,lm_head=lofi,gdn_z=hifi2,shared=hifi4");
            CHECK(c.source("qwen4.dense_lossy_fidelity") == Source::set);
            CHECK(
                event_of(c)["config"]["qwen4.dense_lossy_fidelity"] ==
                "qsa_k=hifi4,lm_head=lofi,gdn_z=hifi2,shared=hifi4");
        }
        CHECK(with_sets({"qwen4.dense_lossy_fidelity="}).get_string("qwen4.dense_lossy_fidelity").empty());
        for (const char* bad :
             {"gdn_z",
              "gdn_z=",
              "=hifi2",
              "gdn_z=hifi2,",
              "gdn_z=hifi2,gdn_z=lofi",
              "bogus=hifi2",
              "gdn_z=fast",
              "gdn_z=hifi2=hifi4"}) {
            CAPTURE(bad);
            const std::string set = std::string("qwen4.dense_lossy_fidelity=") + bad;
            check_names(set_error(set.c_str()), "qwen4.dense_lossy_fidelity");
        }
        for (const char* bad : {"7", "true", "[]"}) {
            CAPTURE(bad);
            const std::string set = std::string("qwen4.dense_lossy_fidelity=") + bad;
            check_names(set_error(set.c_str()), "qwen4.dense_lossy_fidelity");
        }
        {
            const ConfigError outside = error_of(
                [&] { (void)with_sets({"qwen4.dense_lossy=qsa_k", "qwen4.dense_lossy_fidelity=gdn_z=hifi2"}); });
            CHECK(outside.key() == "qwen4.dense_lossy_fidelity");
            CHECK(std::string(outside.what()).find("gdn_z") != std::string::npos);
            const ConfigError shared = error_of(
                [&] { (void)with_sets({"qwen4.dense_lossy=shared", "qwen4.dense_lossy_fidelity=shared=hifi2"}); });
            CHECK(shared.key() == "qwen4.dense_lossy_fidelity");
            CHECK(std::string(shared.what()).find("shared") != std::string::npos);
        }
        CHECK(
            with_sets({"qwen4.dense_lossy=shared", "qwen4.dense_lossy_fidelity=shared=hifi4"})
                .get_string("qwen4.dense_lossy_fidelity") == "shared=hifi4");

        // dense_reordered is accepted even when dense_stream=false (ignored when streaming is disabled).
        {
            const Config ignored = with_sets({"qwen4.dense_stream=false", "qwen4.dense_reordered=true"});
            CHECK_FALSE(ignored.get_bool("qwen4.dense_stream"));
            CHECK(ignored.get_bool("qwen4.dense_reordered"));
            const Config ok = with_sets({"qwen4.dense_stream=true", "qwen4.dense_reordered=true"});
            CHECK(ok.get_bool("qwen4.dense_reordered"));
            CHECK(with_sets({"qwen4.dense_reordered=false"}).get_bool("qwen4.dense_reordered") == false);
        }
        const Config r = with_sets({"reproducible=true"});
        CHECK(r.get_bool("qwen4.dense_stream"));
        CHECK(r.get_string("qwen4.dense_lossy").empty());
    }

    TEST_CASE("prefill.stream_slots: \"auto\" or an integer >= 2") {
        CHECK(with_sets({}).value("prefill.stream_slots") == "auto");
        CHECK(ttiom::engine::device_params(with_sets({"model=/m.gguf"})).stream_slots == std::nullopt);
        CHECK(ttiom::engine::device_params(with_sets({"model=/m.gguf", "prefill.stream_slots=2"})).stream_slots == 2);
        CHECK(ttiom::engine::device_params(with_sets({"model=/m.gguf", "prefill.stream_slots=40"})).stream_slots == 40);
        for (const char* bad :
             {"prefill.stream_slots=1",
              "prefill.stream_slots=2.5",
              "prefill.stream_slots=x",
              "prefill.stream_slots=0"}) {
            CAPTURE(bad);
            const ConfigError e = set_error(bad);
            check_names(e, "prefill.stream_slots");
            CHECK(std::string(e.what()).find("must be \"auto\" or an integer >= 2") != std::string::npos);
        }
    }

    TEST_CASE("memory.cap_mib: \"auto\" or an integer >= 1") {
        CHECK(with_sets({"memory.cap_mib=auto"}).memory_cap_mib() == std::nullopt);
        CHECK(with_sets({"memory.cap_mib=1"}).memory_cap_mib() == 1u);
        CHECK(with_sets({"memory.cap_mib=163840"}).memory_cap_mib() == 163840u);
        CHECK(with_sets({"memory.cap_mib=17592186044415"}).memory_cap_mib() == (1ULL << 44) - 1);
        for (const char* bad : {"memory.cap_mib=0", "memory.cap_mib=-1", "memory.cap_mib=x", "memory.cap_mib=1.5"}) {
            CAPTURE(bad);
            const ConfigError e = set_error(bad);
            check_names(e, "memory.cap_mib");
            CHECK(std::string(e.what()).find("must be \"auto\" or an integer >= 1") != std::string::npos);
        }
        // 2^44 and above: the MiB-to-bytes shift would wrap 64 bits.
        for (const char* bad : {"memory.cap_mib=17592186044416", "memory.cap_mib=18446744073709551615"}) {
            CAPTURE(bad);
            const ConfigError e = set_error(bad);
            check_names(e, "memory.cap_mib");
            CHECK(std::string(e.what()).find("must be below 2^44") != std::string::npos);
        }
        CHECK(std::string(set_error("cache.budget_mib=-1").what()).find(">= 0") != std::string::npos);
    }

    TEST_CASE("prompt_cache.*: defaults and sources; bad values name the key; prompt_cache_wanted") {
        const Config c = with_sets({});
        CHECK(c.value("prompt_cache.host.mib") == "auto");
        CHECK(c.prompt_cache_host_mib() == std::nullopt);
        CHECK(c.get_int("prompt_cache.ttl") == 259200);
        CHECK(c.get_int("prompt_cache.orphan_ttl") == 600);
        CHECK(c.get_int("prompt_cache.min_tokens") == 1024);
        CHECK(c.get_int("prompt_cache.log.break_tokens") == 100);
        CHECK(with_sets({"prompt_cache.log.break_tokens=0"}).get_int("prompt_cache.log.break_tokens") == 0);
        CHECK(c.get_string("prompt_cache.log.dir").empty());
        CHECK(c.get_string("prompt_cache.salt").empty());
        CHECK_FALSE(c.get_bool("prompt_cache.reproducible"));
        const json e = event_of(with_sets({"prompt_cache.ttl=60", "prompt_cache.salt=abc"}));
        CHECK(e["config"]["prompt_cache.host.mib"] == "auto");
        CHECK(e["source"]["prompt_cache.host.mib"] == "default");
        CHECK(e["config"]["prompt_cache.ttl"] == 60);
        CHECK(e["source"]["prompt_cache.ttl"] == "set");
        CHECK(e["config"]["prompt_cache.salt"] == "abc");
        CHECK(e["config"]["prompt_cache.orphan_ttl"] == 600);
        CHECK(e["config"]["prompt_cache.min_tokens"] == 1024);
        CHECK(e["config"]["prompt_cache.reproducible"] == false);
        CHECK(with_sets({"prompt_cache.host.mib=0"}).prompt_cache_host_mib() == 0u);
        CHECK(with_sets({"prompt_cache.host.mib=1024"}).prompt_cache_host_mib() == 1024u);
        CHECK(with_sets({"prompt_cache.host.mib=17592186044415"}).prompt_cache_host_mib() == (1ULL << 44) - 1);
        CHECK(
            with_sets({"prompt_cache.orphan_ttl=0", "prompt_cache.min_tokens=0"}).get_int("prompt_cache.min_tokens") ==
            0);
        for (const auto& [bad, key] : std::vector<std::pair<const char*, const char*>>{
                 {"prompt_cache.host.mib=-1", "prompt_cache.host.mib"},
                 {"prompt_cache.host.mib=big", "prompt_cache.host.mib"},
                 {"prompt_cache.host.mib=17592186044416", "prompt_cache.host.mib"},  // 2^44: its bytes wrap
                 {"prompt_cache.host.mib=18446744073709551615", "prompt_cache.host.mib"},
                 {"prompt_cache.ttl=0", "prompt_cache.ttl"},
                 {"prompt_cache.min_tokens=-1", "prompt_cache.min_tokens"},
                 {"prompt_cache.log.break_tokens=-1", "prompt_cache.log.break_tokens"},
                 {"prompt_cache.orphan_ttl=-1", "prompt_cache.orphan_ttl"},
                 {"prompt_cache.reproducible=1", "prompt_cache.reproducible"}}) {
            CAPTURE(bad);
            check_names(set_error(bad), key);
        }
        CHECK(prompt_cache_wanted(c));
        CHECK_FALSE(prompt_cache_wanted(with_sets({"prompt_cache.host.mib=0"})));
        CHECK_FALSE(prompt_cache_wanted(with_sets({"reproducible=true"})));
        CHECK(prompt_cache_wanted(with_sets({"reproducible=true", "prompt_cache.reproducible=true"})));
    }

    TEST_CASE("prompt_cache.ssd.*: defaults; dirs [{path, max_gib}], a path twice and dirs with host 0 are errors") {
        const Config c = with_sets({});
        const json e = event_of(c);
        CHECK(e["config"]["prompt_cache.ssd.dirs"] == json::array());
        CHECK(e["config"]["prompt_cache.ssd.fsync"] == false);
        CHECK(e["config"]["prompt_cache.ssd.write_mib_s"] == 256);
        CHECK(e["config"]["prompt_cache.ssd.persist"] == true);
        CHECK(e["config"]["prompt_cache.ssd.min_free_pct"] == 5);
        CHECK(c.get_number("prompt_cache.ssd.min_free_pct") == 5.0);
        CHECK(with_sets({"prompt_cache.ssd.min_free_pct=0"}).get_number("prompt_cache.ssd.min_free_pct") == 0.0);
        CHECK(with_sets({"prompt_cache.ssd.min_free_pct=7.5"}).get_number("prompt_cache.ssd.min_free_pct") == 7.5);
        CHECK(with_sets({"prompt_cache.ssd.min_free_pct=50"}).get_number("prompt_cache.ssd.min_free_pct") == 50.0);
        CHECK(c.prompt_cache_ssd_dirs().empty());
        const auto dirs =
            with_sets({R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":1.5},{"path":"/b","max_gib":2}])"})
                .prompt_cache_ssd_dirs();
        REQUIRE(dirs.size() == 2);
        CHECK(dirs[0].path == "/a");
        CHECK(dirs[0].max_gib == 1.5);
        CHECK(dirs[1].path == "/b");
        CHECK(dirs[1].max_gib == 2.0);
        CHECK(with_sets({"prompt_cache.ssd.write_mib_s=1"}).get_int("prompt_cache.ssd.write_mib_s") == 1);
        CHECK(with_sets({"fake.cache_read_ms=5"}, true).get_int("fake.cache_read_ms") == 5);
        CHECK(with_sets({}, true).get_int("fake.ssd_disk_gib") == 0);
        CHECK(with_sets({"fake.ssd_disk_gib=5"}, true).get_int("fake.ssd_disk_gib") == 5);
        CHECK_FALSE(with_sets({}, true).get_bool("fake.cache_arrival_first"));
        CHECK(with_sets({"fake.cache_arrival_first=true"}, true).get_bool("fake.cache_arrival_first"));
        for (const char* bad :
             {"prompt_cache.ssd.dirs=/a",
              R"(prompt_cache.ssd.dirs=["/a"])",
              R"(prompt_cache.ssd.dirs=[{"path":"/a"}])",
              R"(prompt_cache.ssd.dirs=[{"path":"","max_gib":1}])",
              R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":0}])",
              R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":1048577}])",  // over 1 PiB
              R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":"1"}])",
              R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":1,"x":1}])",
              R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":1},{"path":"/a","max_gib":2}])",
              "prompt_cache.ssd.write_mib_s=0",
              "prompt_cache.ssd.fsync=1",
              "prompt_cache.ssd.persist=1",
              "prompt_cache.ssd.min_free_pct=-1",
              "prompt_cache.ssd.min_free_pct=50.5",
              R"(prompt_cache.ssd.min_free_pct="5")",
              "prompt_cache.ssd.min_free_pct=x"}) {
            CAPTURE(bad);
            const std::string key(std::string_view(bad).substr(0, std::string_view(bad).find('=')));
            check_names(set_error(bad), key);
        }
        check_names(
            error_of([] {
                (void)with_sets({R"(prompt_cache.ssd.dirs=[{"path":"/a","max_gib":1}])", "prompt_cache.host.mib=0"});
            }),
            "prompt_cache.ssd.dirs");
        CHECK(set_error("fake.cache_read_ms=-1", true).key() == "fake.cache_read_ms");
        CHECK(set_error("fake.ssd_disk_gib=-1", true).key() == "fake.ssd_disk_gib");
    }

    TEST_CASE("prompt_cache.device.sessions: default 0; 0-31; sessions + it <= 32 names both keys; kv_sets") {
        const Config d = with_sets({});
        CHECK(d.get_int("prompt_cache.device.sessions") == 0);
        CHECK(event_of(d)["config"]["prompt_cache.device.sessions"] == 0);
        CHECK(event_of(d)["source"]["prompt_cache.device.sessions"] == "default");
        CHECK(kv_sets(d) == 1);
        CHECK(with_sets({"prompt_cache.device.sessions=31"}).get_int("prompt_cache.device.sessions") == 31);
        const Config two = with_sets({"prompt_cache.device.sessions=2"});
        CHECK(event_of(two)["config"]["prompt_cache.device.sessions"] == 2);
        CHECK(event_of(two)["source"]["prompt_cache.device.sessions"] == "set");
        CHECK(kv_sets(two) == 3);
        CHECK(kv_sets(with_sets({"sessions=4", "prompt_cache.device.sessions=2"})) == 6);
        CHECK(kv_sets(with_sets({"sessions=29", "spec=0", "prompt_cache.device.sessions=3"})) == 32);
        for (const char* bad :
             {"prompt_cache.device.sessions=-1",
              "prompt_cache.device.sessions=32",
              "prompt_cache.device.sessions=1.5",
              "prompt_cache.device.sessions=x"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "prompt_cache.device.sessions");
        }
        // The sum is a static config error, cache on or off (Reproducible Mode without prompt_cache.reproducible).
        for (const char* also : {"sessions=30", "reproducible=true", "prompt_cache.host.mib=0"}) {
            CAPTURE(also);
            const ConfigError e =
                error_of([&] { (void)with_sets({"sessions=30", "spec=0", "prompt_cache.device.sessions=3", also}); });
            check_names(e, "prompt_cache.device.sessions");
            CHECK(std::string(e.what()).find("sessions 30") != std::string::npos);
            CHECK(std::string(e.what()).find("sessions + prompt_cache.device.sessions") != std::string::npos);
        }
        // The Prompt Cache off: no extra sets.
        CHECK(kv_sets(with_sets({"sessions=2", "prompt_cache.device.sessions=2", "reproducible=true"})) == 2);
        CHECK(kv_sets(with_sets({"prompt_cache.device.sessions=2", "prompt_cache.host.mib=0"})) == 1);
        CHECK(
            kv_sets(with_sets(
                {"prompt_cache.device.sessions=2", "reproducible=true", "prompt_cache.reproducible=true"})) == 3);
        // sweep_error follows the running sessions: at sessions 1 Reproducible Mode keeps a sweep with an extra set
        // as without; at sessions 2 it refuses it with and without.
        for (const char* extra : {"prompt_cache.device.sessions=0", "prompt_cache.device.sessions=1"}) {
            CAPTURE(extra);
            CHECK(
                with_sets({"reproducible=true", "prompt_cache.reproducible=true", extra, "prefill.sweep_tokens=4096"})
                    .value("prefill.sweep_tokens") == 4096);
            check_names(
                error_of([&] {
                    (void)with_sets(
                        {"reproducible=true",
                         "prompt_cache.reproducible=true",
                         "sessions=2",
                         extra,
                         "prefill.sweep_tokens=4096"});
                }),
                "prefill.sweep_tokens");
        }
    }

    TEST_CASE("sessions: default 1; 1 and 32 accepted; 0, 33 and 2.0 are bad_config; the config event's sources") {
        const Config d = with_sets({});
        CHECK(d.get_int("sessions") == 1);
        CHECK(d.source("sessions") == Source::default_value);
        CHECK(with_sets({"sessions=1"}).get_int("sessions") == 1);
        const Config c = with_sets({"sessions=32", "spec=0", "context_length=4096"});
        CHECK(c.get_int("sessions") == 32);
        for (const char* bad : {"sessions=0", "sessions=33", "sessions=2.0"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "sessions");  // ConfigError: bad_config, exit 2 (app/main.cpp)
        }
        CHECK(
            with_sets({"sessions=8", "reproducible=true"}).get_int("sessions") ==
            8);  // any value with Reproducible Mode
        const json e = event_of(c);
        CHECK(e["config"]["sessions"] == 32);
        CHECK(e["source"]["sessions"] == "set");
        CHECK(e["config"]["context_length"] == 4096);
        CHECK(e["source"]["context_length"] == "set");
        CHECK(event_of(d)["source"]["sessions"] == "default");
    }

    TEST_CASE("bad_config: POLICY's checks, fake.*, model_dir") {
        check_names(set_error("placement.strata.margin=-1"), "placement.strata.margin");
        check_names(set_error("placement.policy=lru"), "placement.policy");
        check_names(set_error("fake.salt=1"), "fake.salt");
        CHECK(std::string(set_error("fake.salt=1").what()).find("--fake-backend") != std::string::npos);
        CHECK(with_sets({"fake.salt=1"}, true).get_int("fake.salt") == 1);
        check_names(set_error("fake.special_logit=5"), "fake.special_logit");
        for (const char* bad : {"fake.special_logit=-30.5", "fake.special_logit=30.5"}) {
            CAPTURE(bad);
            check_names(set_error(bad, true), "fake.special_logit");
        }
        CHECK(with_sets({"fake.special_logit=-30"}, true).get_number("fake.special_logit") == -30.0);
        CHECK(with_sets({"fake.special_logit=30"}, true).get_number("fake.special_logit") == 30.0);
        check_names(set_error("fake.markup_logit=10"), "fake.markup_logit");
        for (const char* bad : {"fake.markup_logit=-30.5", "fake.markup_logit=30.5", "fake.markup_logit=\"x\""}) {
            CAPTURE(bad);
            check_names(set_error(bad, true), "fake.markup_logit");
        }
        CHECK(with_sets({"fake.markup_logit=-30"}, true).get_number("fake.markup_logit") == -30.0);
        CHECK(with_sets({"fake.markup_logit=30"}, true).get_number("fake.markup_logit") == 30.0);

        ConfigOptions o = options();
        o.model_env = "";
        check_names(error_of([&] { Config(o).finish(); }), "model");
        o.fake = true;
        Config f(o);
        f.finish();  // fake mode needs no model
        CHECK(f.get_string("model").empty());
    }

    TEST_CASE("bad_config: a file that is not one JSON object") {
        TempDir dir;
        for (const char* text : {"[1, 2]", "{not json"}) {
            CAPTURE(text);
            const auto file = dir.write("bad.json", text);
            const ConfigError e = error_of([&] { Config(options()).load_file(file); });
            CHECK(e.key().empty());
            CHECK(std::string(e.what()).find(file.string()) != std::string::npos);
        }
        const ConfigError e = error_of([&] { Config(options()).load_file(dir.path / "missing.json"); });
        CHECK(e.key().empty());
    }

    TEST_CASE("Qwen from a portable GGUF: single-file & multi-shard, auto device_form, context, k and hardware.model") {
        const TempDir dir;
        const auto mxfp4 = ttiom::test::engine::write_mini_gguf(dir.path / "mxfp4.gguf");
        const auto mixed =
            ttiom::test::engine::write_mini_gguf(dir.path / "mixed.gguf", {.gate_type = ttiom::gguf::Type::Q8_0});
        const auto shards = ttiom::test::engine::write_mini_sharded_gguf(dir.path, "sharded");
        const auto qwen = [&](const std::filesystem::path& path, std::initializer_list<const char*> sets) {
            ConfigOptions o = options();
            o.check_gguf = true;
            Config c(o);
            c.apply_model(path);
            for (const char* s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return c;
        };
        const Config q = qwen(mxfp4, {});
        CHECK(event_of(q)["hardware"]["model"] == "qwen4");
        CHECK(event_of(q)["hardware"]["device_form"] == "mxfp4");
        CHECK(event_of(qwen(mixed, {}))["hardware"]["device_form"] == "bfp8_b");
        CHECK(event_of(qwen(shards[1], {}))["hardware"]["device_form"] == "mxfp4");
        CHECK(qwen(mxfp4, {"context_length=1048576"}).get_int("context_length") == 1'048'576);
        check_names(error_of([&] { (void)qwen(mxfp4, {"context_length=1048577"}); }), "context_length");
        CHECK(qwen(mxfp4, {"moe.skip.substitute_top=256"}).get_int("moe.skip.substitute_top") == 256);
        check_names(error_of([&] { (void)qwen(mxfp4, {"moe.skip.substitute_top=257"}); }), "moe.skip.substitute_top");
    }

    TEST_CASE("qwen4.kv_format: bfp8_b by default or bf16") {
        const TempDir dir;
        const auto gguf = ttiom::test::engine::write_mini_gguf(dir.path / "mini.gguf");
        const auto qwen = [&](std::initializer_list<const char*> sets) {
            ConfigOptions o = options();
            o.check_gguf = true;
            Config c(o);
            c.apply_model(gguf);
            for (const char* s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return c;
        };
        const auto fake_qwen = [](std::initializer_list<const char*> sets) {
            ConfigOptions o = options(true);
            Config c(o);
            for (const char* s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return c;
        };
        using Make = std::function<Config(std::initializer_list<const char*>)>;
        for (const Make& make : {Make(qwen), Make(fake_qwen)}) {
            const Config d = make({});
            CHECK(d.get_string("qwen4.kv_format") == "bfp8_b");
            CHECK(d.source("qwen4.kv_format") == Source::default_value);
            const Config b = make({"qwen4.kv_format=bf16"});
            CHECK(b.get_string("qwen4.kv_format") == "bf16");
            CHECK(b.source("qwen4.kv_format") == Source::set);
            CHECK(make({"qwen4.kv_format=bfp8_b"}).get_string("qwen4.kv_format") == "bfp8_b");
            check_names(error_of([&] { (void)make({"qwen4.kv_format=fp8"}); }), "qwen4.kv_format");

            const json de = event_of(d);
            CHECK(de["config"]["qwen4.kv_format"] == "bfp8_b");
            CHECK(de["source"]["qwen4.kv_format"] == "default");
            const json be = event_of(b);
            CHECK(be["config"]["qwen4.kv_format"] == "bf16");
            CHECK(be["source"]["qwen4.kv_format"] == "set");
        }
    }

    TEST_CASE("Qwen4's range errors keep their texts") {
        CHECK(std::string(set_error("context_length=1048577").what()) == "context_length: out of range 1..1048576");
        CHECK(
            std::string(set_error("prefill.chunk_tokens=48").what()) ==
            "prefill.chunk_tokens: must be a multiple of 32");
        CHECK(
            std::string(set_error("prefill.chunk_tokens=288").what()) ==
            "prefill.chunk_tokens: must be a multiple of 256 above 256");
    }

    TEST_CASE("the Model: missing, invalid, or wrong-architecture GGUF is a model error") {
        TempDir dir;
        const auto finish_on = [&](const std::filesystem::path& p) {
            ConfigOptions o = options();
            o.check_gguf = true;
            o.model_env = p.string();
            Config c(o);
            c.finish();
            return c;
        };
        check_names(error_of([&] { (void)finish_on(dir.path / "missing.gguf"); }), "model");
        const auto garbage = dir.write("bad.gguf", "not a gguf");
        check_names(error_of([&] { (void)finish_on(garbage); }), "model");
        const auto wrong_arch = ttiom::test::engine::write_mini_gguf(dir.path / "llama.gguf", {.arch = "llama"});
        const ConfigError e = error_of([&] { (void)finish_on(wrong_arch); });
        check_names(e, "model");
        CHECK(std::string(e.what()).find("llama") != std::string::npos);
        const auto good = ttiom::test::engine::write_mini_gguf(dir.path / "good.gguf");
        const Config c = finish_on(good);
        CHECK(event_of(c)["hardware"]["model"] == "qwen4");
        CHECK(event_of(c)["hardware"]["device_form"] == "mxfp4");
    }

    TEST_CASE("drafter: a path, empty by default; unreadable, not qwen4exp or no Drafter layer is bad_config") {
        TempDir dir;
        const auto model = ttiom::test::engine::write_mini_gguf(dir.path / "m.gguf");
        const auto finish_with = [&](const std::string& drafter) {
            ConfigOptions o = options();
            o.check_gguf = true;
            o.model_env = model.string();
            Config c(o);
            c.apply_set("drafter=" + drafter);
            c.finish();
            return c;
        };
        const Config none = with_sets({});
        CHECK(none.get_string("drafter").empty());
        CHECK(none.source("drafter") == Source::default_value);
        CHECK(event_of(none)["config"]["drafter"] == "");
        const auto drafter = ttiom::test::engine::write_mini_gguf(dir.path / "d.gguf", {.drafter = true});
        const Config c = finish_with(drafter.string());
        CHECK(c.get_string("drafter") == drafter.string());
        CHECK(c.source("drafter") == Source::set);
        CHECK(event_of(c)["config"]["drafter"] == drafter.string());
        check_names(error_of([&] { (void)finish_with((dir.path / "missing.gguf").string()); }), "drafter");
        const auto llama = ttiom::test::engine::write_mini_gguf(dir.path / "llama.gguf", {.arch = "llama"});
        const ConfigError arch = error_of([&] { (void)finish_with(llama.string()); });
        check_names(arch, "drafter");
        CHECK(std::string(arch.what()).find("llama") != std::string::npos);
        const ConfigError plain = error_of([&] { (void)finish_with(model.string()); });
        check_names(plain, "drafter");
        CHECK(std::string(plain.what()).find("no Drafter layer") != std::string::npos);
        // --fake-backend never reads it.
        CHECK(with_sets({"drafter=/no/such.gguf"}, true).get_string("drafter") == "/no/such.gguf");
    }

    TEST_CASE("fake.model is rejected as an unknown key") {
        for (const bool fake : {false, true}) {
            CAPTURE(fake);
            ConfigOptions o = options(fake);
            Config c(o);
            const ConfigError e = error_of([&] { c.apply_set("fake.model=qwen4"); });
            check_names(e, "fake.model");
            if (fake) {
                CHECK(std::string(e.what()).find("unknown key") != std::string::npos);
            }
        }
    }

    TEST_CASE("Reproducible Mode forces placement.profile.shipped_only") {
        const Config r = with_sets({"reproducible=true", "placement.profile.shipped_only=false"});
        CHECK(r.get_bool("placement.profile.shipped_only"));
        CHECK(r.source("placement.profile.shipped_only") == Source::reproducible);
        CHECK(event_of(r)["source"]["placement.profile.shipped_only"] == "reproducible");
        CHECK(r.placement().profile.shipped_only);

        const Config n = with_sets({"reproducible=false", "placement.profile.shipped_only=false"});
        CHECK_FALSE(n.get_bool("placement.profile.shipped_only"));
        CHECK(n.source("placement.profile.shipped_only") == Source::set);
    }

    TEST_CASE("placement() is parse_config of the nested placement.* values") {
        const Config c = with_sets({"placement.strata.margin=2", "placement.trace=/t/run.trace"});
        CHECK(c.placement().strata.margin == 2.0f);
        json nested = ttiom::placement::to_json(ttiom::placement::Config{});
        nested["strata"]["margin"] = 2;
        nested["policy"] = "tiered";
        nested["trace"] = "/t/run.trace";
        CHECK(c.placement() == ttiom::placement::parse_config(nested));
    }

    TEST_CASE("call order and getters are checked") {
        Config c(options());
        CHECK_THROWS_AS((void)c.get_int("context_length"), std::logic_error);
        c.apply_set("context_length=5");
        CHECK_THROWS_AS(c.load_file("/nonexistent"), std::logic_error);
        c.finish();
        CHECK_THROWS_AS(c.finish(), std::logic_error);
        CHECK_THROWS_AS(c.apply_set("context_length=6"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_int("nope"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_bool("context_length"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_string("cache.budget_mib"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_cpus("host.spin_us"), std::logic_error);

        Config broken(options());
        CHECK_THROWS_AS(broken.apply_set("nope=1"), ConfigError);
        CHECK_THROWS_AS(broken.finish(), std::logic_error);
    }

    TEST_CASE("run() reports a failing command: exit status, stdout and stderr") {
        const RunResult r = run("echo out; echo err >&2; exit 3");
        CHECK(r.status == 3);
        CHECK(r.out == "out");
        CHECK(r.err == "err");
        CHECK(run("kill -TERM $$").status == 128 + 15);
        const RunResult ok = run("echo hello");
        CHECK(ok.status == 0);
        CHECK(ok.out == "hello");
        CHECK(ok.err.empty());
    }

    TEST_CASE("hardware_row: the largest measured cores, then cap, at most the key; below the table its smallest") {
        const std::vector<HardwareRow> rows = test_rows();
        const auto name = [&](int cores, std::uint64_t cap_mib) {
            const HardwareRow* r = ttiom::engine::hardware_row(rows, cores, cap_mib);
            REQUIRE(r != nullptr);
            return r->name;
        };
        CHECK(name(4, 65536) == "8c-64");
        CHECK(name(8, 65536) == "8c-64");
        CHECK(name(12, 65536) == "8c-64");
        CHECK(name(16, 65536) == "16c-64");
        CHECK(name(32, 65536) == "16c-64");
        CHECK(name(16, 1024) == "16c-64");  // below 64 GiB
        CHECK(name(16, 65535) == "16c-64");
        CHECK(name(16, 100000) == "16c-64");  // between 64 and 128
        CHECK(name(16, 131072) == "16c-128");
        CHECK(name(16, 163839) == "16c-128");
        CHECK(name(16, 163840) == "16c-160");  // the top
        CHECK(name(8, 1u << 30) == "8c-160");  // above it
        CHECK(name(1, 1) == "8c-64");
        CHECK(ttiom::engine::hardware_row({}, 16, 65536) == nullptr);
    }

    TEST_CASE("hardware defaults: the row replaces built-in defaults only; file, --set and Reproducible Mode win") {
        const std::vector<HardwareRow> rows = test_rows();
        const TempDir gguf_dir;
        const auto mxfp4_path = ttiom::test::engine::write_mini_gguf(gguf_dir.path / "mxfp4.gguf");
        const auto bfp8_path =
            ttiom::test::engine::write_mini_gguf(gguf_dir.path / "bfp8.gguf", {.gate_type = ttiom::gguf::Type::BF16});
        const auto config = [&](CpuTopology topology,
                                const std::filesystem::path& model_path,
                                std::initializer_list<const char*> sets,
                                const char* file = nullptr) {
            ConfigOptions o = options();
            o.topology = std::move(topology);
            o.hardware_rows = &rows;
            o.check_gguf = true;
            Config c(o);
            TempDir dir;
            if (file != nullptr) {
                c.load_file(dir.write("c.json", file));
            }
            c.apply_model(model_path);
            for (const char* s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return c;
        };
        // 16 cores, "auto" at RLIMIT_MEMLOCK 160 GiB, non-MXFP4 GGUF -> device_form bfp8_b.
        const Config top = config(smt16(), bfp8_path, {});
        CHECK(top.get_int("placement.tiered.swap_io_budget") == 16160);
        CHECK(top.placement().tiered.swap_io_budget == 16160);
        CHECK(top.source("placement.tiered.swap_io_budget") == Source::hardware);
        CHECK(top.get_int("prefill.chunk_tokens") == 4096);
        CHECK(top.get_int("cache.reserve_mib") == 600);                      // the reserve still follows the chunk
        CHECK(top.source("prefill.sweep_tokens") == Source::default_value);  // not bfp8_b's key
        const json e = event_of(top);
        CHECK(
            e["hardware"] ==
            json{{"cores", 16}, {"cap", 163840}, {"model", "qwen4"}, {"device_form", "bfp8_b"}, {"row", "16c-160"}});

        // 8 cores at a set 64 GiB cap, all-MXFP4 GGUF -> device_form mxfp4.
        const Config small = config(smt8(), mxfp4_path, {"memory.cap_mib=65536"});
        CHECK(small.get_int("placement.tiered.swap_io_budget") == 8065);
        CHECK(small.value("prefill.sweep_tokens") == 8192);
        CHECK(small.source("prefill.sweep_tokens") == Source::hardware);
        CHECK(small.get_int("prefill.chunk_tokens") == 2048);
        CHECK(
            event_of(small)["hardware"] ==
            json{{"cores", 8}, {"cap", 65536}, {"model", "qwen4"}, {"device_form", "mxfp4"}, {"row", "8c-64"}});

        // --set and the file win over a table value.
        const Config set = config(smt16(), bfp8_path, {"placement.tiered.swap_io_budget=7"});
        CHECK(set.get_int("placement.tiered.swap_io_budget") == 7);
        CHECK(set.source("placement.tiered.swap_io_budget") == Source::set);
        CHECK(set.get_int("prefill.chunk_tokens") == 4096);
        const Config file = config(smt16(), bfp8_path, {}, R"({"prefill": {"chunk_tokens": 8192}})");
        CHECK(file.get_int("prefill.chunk_tokens") == 8192);
        CHECK(file.source("prefill.chunk_tokens") == Source::file);

        // Reproducible Mode's forced value wins over a table value of its key.
        std::vector<HardwareRow> shipped = rows;
        for (HardwareRow& r : shipped) {
            r.forms[1].values.emplace_back("placement.profile.shipped_only", false);
        }
        ConfigOptions o = options();
        o.hardware_rows = &shipped;
        Config repro(o);
        repro.apply_set("reproducible=true");
        repro.finish();
        CHECK(repro.get_bool("placement.profile.shipped_only"));
        CHECK(repro.source("placement.profile.shipped_only") == Source::reproducible);
        Config plain(o);
        plain.finish();
        CHECK_FALSE(plain.get_bool("placement.profile.shipped_only"));
        CHECK(plain.source("placement.profile.shipped_only") == Source::hardware);
    }

    TEST_CASE("hardware defaults: a table sweep that a set one would fail with is the chunk, or \"auto\"") {
        const std::vector<HardwareRow> rows = test_rows();
        ConfigOptions o = options();
        o.topology = smt8();
        o.hardware_rows = &rows;
        const auto config = [&](const std::vector<std::string>& sets) {
            Config c(o);
            for (const std::string& s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return c;
        };
        CHECK(config({"memory.cap_mib=65536", "prefill.chunk_tokens=4096"}).value("prefill.sweep_tokens") == 8192);
        // One case per rule of the check: the row's 8,192 falls back where the same value, set, is an error.
        struct Case {
            std::vector<std::string> sets;
            json fallback;
        };
        for (const Case& c :
             {Case{{"prefill.chunk_tokens=3072"}, 3072},                   // not whole chunks
              Case{{"prefill.chunk_tokens=16384"}, 16384},                 // below the chunk
              Case{{"prefill.chunk_tokens=32"}, 32},                       // a sweep needs a chunk over 32
              Case{{"context_length=4096"}, 2048},                         // above context_length
              Case{{"reproducible=true", "sessions=32", "spec=0"}, 2048},  // no sweep in Reproducible Mode
              Case{{"context_length=64"}, "auto"}}) {                      // even the chunk: the built-in
            std::vector<std::string> sets = c.sets;
            sets.insert(sets.begin(), "memory.cap_mib=65536");
            CAPTURE(sets.back());
            const Config table = config(sets);
            CHECK(table.value("prefill.sweep_tokens") == c.fallback);
            CHECK(
                table.source("prefill.sweep_tokens") ==
                (c.fallback.is_string() ? Source::default_value : Source::hardware));
            sets.emplace_back("prefill.sweep_tokens=8192");
            check_names(error_of([&] { (void)config(sets); }), "prefill.sweep_tokens");
        }
    }

    TEST_CASE("hardware defaults: a set cap is the key as given, however large; only \"auto\" reads the limits") {
        const std::vector<HardwareRow> rows = test_rows();
        ConfigOptions o = options();
        o.topology = smt8();
        o.hardware_rows = &rows;
        o.memory_limits = MemoryLimits{};  // "auto" would resolve to 0 MiB here
        Config c(o);
        c.apply_set("memory.cap_mib=17592186044415");  // 2^44 - 1 MiB, the largest accepted
        c.finish();
        CHECK(
            event_of(c)["hardware"] == json{
                                           {"cores", 8},
                                           {"cap", 17592186044415ULL},
                                           {"model", "qwen4"},
                                           {"device_form", "mxfp4"},
                                           {"row", "8c-160"}});
    }

    TEST_CASE("the measured table: rows of 8 and 16 cores at 128 GiB and the top cap; each form's values") {
        const auto config = [](CpuTopology topology, std::initializer_list<const char*> sets) {
            ConfigOptions o = options();
            o.topology = std::move(topology);
            o.hardware_rows = nullptr;  // the measured table
            Config c(o);
            for (const char* s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return c;
        };
        const auto row_of = [](const Config& c) { return event_of(c)["hardware"]["row"].get<std::string>(); };
        // The lookup over the measured rows.
        for (const auto& [cores, cap, row] : std::vector<std::tuple<int, int, std::string>>{
                 {4, 65536, "8c-128"},
                 {8, 32768, "8c-128"},
                 {8, 65536, "8c-128"},
                 {12, 100000, "8c-128"},
                 {12, 131072, "8c-128"},
                 {16, 163839, "16c-128"},
                 {16, 163840, "16c-top"},
                 {32, 400000, "16c-top"}}) {
            CAPTURE(cores);
            CAPTURE(cap);
            CpuTopology t;
            for (int k = 0; k < cores; ++k) {
                t.cores.push_back({k, k + cores});
            }
            CHECK(row_of(config(t, {("memory.cap_mib=" + std::to_string(cap)).c_str()})) == row);
        }
        // "auto" at RLIMIT_MEMLOCK 160 GiB: the top rows (chunk 2,048, sweep "auto").
        const Config top16 = config(smt16(), {});
        CHECK(row_of(top16) == "16c-top");
        CHECK(event_of(top16)["hardware"]["cap"] == 163840);
        CHECK(top16.get_int("prefill.chunk_tokens") == 2048);
        CHECK(top16.value("prefill.sweep_tokens") == "auto");
        CHECK(top16.placement().policy == "tiered");
        CHECK(top16.source("placement.policy") == Source::default_value);
        const Config top8 = config(smt8(), {});
        CHECK(row_of(top8) == "8c-top");
        CHECK(top8.get_int("prefill.chunk_tokens") == 2048);
        CHECK(top8.value("prefill.sweep_tokens") == "auto");
        for (const char* cap : {"memory.cap_mib=65536", "memory.cap_mib=131072"}) {
            for (const CpuTopology& t : {smt8(), smt16()}) {
                const Config m = config(t, {cap});
                CHECK(m.get_int("prefill.chunk_tokens") == 2048);
                CHECK(m.value("prefill.sweep_tokens") == "auto");
            }
        }
        CHECK(config(smt16(), {"prefill.sweep_tokens=8192"}).value("prefill.sweep_tokens") == 8192);
    }

    TEST_CASE("hardware defaults: no row without a table; the key still in the config event") {
        const std::vector<HardwareRow> none;
        ConfigOptions o = options();
        o.hardware_rows = &none;
        Config c(o);
        c.apply_set("memory.cap_mib=131072");
        c.finish();
        CHECK(
            event_of(c)["hardware"] ==
            json{{"cores", 16}, {"cap", 131072}, {"model", "qwen4"}, {"device_form", "mxfp4"}, {"row", nullptr}});
        o.memory_limits = MemoryLimits{.rlimit_memlock_soft = 200 * kGiB, .mem_available = 72 * kGiB};
        Config low(o);
        low.finish();
        CHECK(event_of(low)["hardware"]["cap"] == 64 * 1024);  // MemAvailable − 8 GiB binds
    }

    TEST_CASE("the config event") {
        std::ostringstream os;
        with_sets({}).write_config_event(os, 1.25);
        const std::string line = os.str();
        REQUIRE_FALSE(line.empty());
        CHECK(line.back() == '\n');
        CHECK(line.find('\n') == line.size() - 1);
        ttiom::test::engine::check_strict(line.substr(0, line.size() - 1), ttiom::protocol::Stream::err);
        const json e = json::parse(line);
        CHECK(e["type"] == "config");
        CHECK(e["protocol"] == 8);
        CHECK(e["version"] == TTIOM_VERSION);
        CHECK(e["t"] == 1.25);
        REQUIRE(e["build"]["ttiom_commit"].is_string());
        REQUIRE(e["build"]["tt_metal_commit"].is_string());
        CHECK_FALSE(e["build"]["tt_metal_commit"].get<std::string>().empty());
        CHECK(e["build"]["ttiom_dirty"].is_boolean());
        if (std::filesystem::exists(std::filesystem::path(TTIOM_SOURCE_DIR) / ".git")) {
            // The build's commit is this source tree's HEAD (the build info is regenerated at every build, so a commit
            // or rebase after the build, e.g. while scripts/fullcheck runs the tests, leaves it stale). Compared as
            // two std::strings: doctest prints a std::string compared with a json as nothing, which once read as "git
            // printed nothing".
            const RunResult head = run("git -C '" TTIOM_SOURCE_DIR "' rev-parse HEAD");
            REQUIRE_MESSAGE(head.status == 0, "git rev-parse HEAD: status ", head.status, ", stderr: ", head.err);
            const std::string built = e["build"]["ttiom_commit"].get<std::string>();
            std::string why;
            if (built != head.out) {
                why = run("git -C '" TTIOM_SOURCE_DIR "' cat-file -e '" + built + "^{commit}'").status == 0
                          ? "the build recorded an older commit of this tree: HEAD moved after the build; rebuild"
                          : "the build's commit is not a commit of this repository";
            }
            CHECK_MESSAGE(built == head.out, why);
        } else {
            CHECK(e["build"]["ttiom_commit"] == "unknown");
            CHECK(e["build"]["ttiom_dirty"] == false);
        }
    }

    TEST_CASE("spec, spec_grammar_spans, fake.drafter, fake.draft_hits and the Session cap") {
        const Config c = with_sets({}, true);
        CHECK(c.get_int("spec") == 3);
        CHECK(c.get_string("spec_grammar_spans") == "draft");
        CHECK(c.get_bool("fake.drafter"));
        CHECK(c.value("fake.draft_hits") == json::array());

        CHECK(with_sets({"spec=3", "sessions=8"}, true).get_int("spec") == 3);
        CHECK(with_sets({"spec=1", "sessions=16"}, true).get_int("sessions") == 16);
        CHECK(with_sets({"spec=0", "sessions=32"}, true).get_int("sessions") == 32);
        CHECK(with_sets({"spec_grammar_spans=plain"}, true).get_string("spec_grammar_spans") == "plain");
        CHECK_FALSE(with_sets({"fake.drafter=false"}, true).get_bool("fake.drafter"));
        CHECK(with_sets({"fake.draft_hits=[1,0,2,3]"}, true).value("fake.draft_hits") == json::array({1, 0, 2, 3}));

        for (const char* bad : {"spec=-1", "spec=32", "spec=1.5", "spec=true"}) {
            CAPTURE(bad);
            check_names(set_error(bad), "spec");
        }
        check_names(set_error("spec_grammar_spans=off"), "spec_grammar_spans");
        check_names(set_error("fake.drafter=1", true), "fake.drafter");
        for (const char* bad : {"fake.draft_hits=1", "fake.draft_hits=[-1]", "fake.draft_hits=[1.5]"}) {
            CAPTURE(bad);
            check_names(set_error(bad, true), "fake.draft_hits");
        }

        // Session cap: sessions > floor(32 / (spec + 1)) names both sessions and spec.
        const ConfigError cap3 = error_of([] { (void)with_sets({"spec=3", "sessions=9"}); });
        CHECK(std::string(cap3.what()).find("sessions") != std::string::npos);
        CHECK(std::string(cap3.what()).find("spec") != std::string::npos);
        const ConfigError cap1 = error_of([] { (void)with_sets({"spec=1", "sessions=17"}); });
        CHECK(std::string(cap1.what()).find("sessions") != std::string::npos);
        CHECK(std::string(cap1.what()).find("spec") != std::string::npos);
    }
}
