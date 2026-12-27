// SPDX-License-Identifier: Apache-2.0

// 007-QWEN4-35B/QWEN-STACK/RUNTIME/KEYS. Suite qwen4-config (host_qwen4_config, < 1 s, writes only temp manifests):
// qwen4.fp32's grammar and canonical form, its reader models::qwen4::fp32 tied to the registry, manifest defaults,
// and build/ttiom --print-config's exit 2.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/support/strict.hpp"
#include "model/dense/gdn_fuse.hpp"
#include "model/dense/head.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/stage.hpp"
#include "model/fp32.hpp"
#include "model/gdn_fuse.hpp"
#include "model/model.hpp"
#include "support/subprocess.hpp"
#include "support/temp_dir.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;
using nlohmann::json;
using ttiom::engine::Config;
using ttiom::engine::ConfigError;
using ttiom::engine::Source;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;

constexpr const char* kParts[] = {"hc", "qsa", "indexer", "router"};
constexpr const char* kGdnFuseParts[] = {"proj", "gates", "norm"};

// A finished fake Qwen Config after the given --set values, without hardware rows (the machine's do not apply).
Config qwen_config(const std::vector<std::string>& sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.fake = true, .hardware_rows = &no_rows});
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

json event_of(const Config& c) {
    std::ostringstream os;
    c.write_config_event(os, 0.0);
    return json::parse(os.str());
}

template <class F>
ConfigError error_of(F f) {
    try {
        f();
    } catch (const ConfigError& e) {
        return e;
    }
    FAIL("no ConfigError");
    return ConfigError("(none)", "(none)");
}

// The recipe's view of c: device_params' copy of its Model's keys.
ttiom::dense::Config dense_of(const Config& c) {
    ttiom::dense::Config d;
    d.fp32 = c.get_string("qwen4.fp32");
    d.kv_format = c.get_string("qwen4.kv_format");
    d.gdn_fuse = c.get_string("qwen4.gdn_fuse");
    d.dense_stream = c.get_bool("qwen4.dense_stream");
    d.dense_reordered = c.get_bool("qwen4.dense_reordered");
    d.dense_auto_bfp8 = c.get_bool("qwen4.dense_auto_bfp8");
    d.dense_q8_codes = c.get_bool("qwen4.dense_q8_codes");
    d.dense_lossy = c.get_string("qwen4.dense_lossy");
    d.dense_lossy_fidelity = c.get_string("qwen4.dense_lossy_fidelity");
    return d;
}

// The parts of subset `mask` (bit i: kParts[i]) in canonical order.
std::vector<std::string> parts_of(unsigned mask) {
    std::vector<std::string> out;
    for (unsigned i = 0; i < 4; ++i) {
        if ((mask & (1U << i)) != 0) {
            out.emplace_back(kParts[i]);
        }
    }
    return out;
}

std::vector<std::string> gdn_fuse_parts_of(unsigned mask) {
    std::vector<std::string> out;
    for (unsigned i = 0; i < 3; ++i) {
        if ((mask & (1U << i)) != 0) {
            out.emplace_back(kGdnFuseParts[i]);
        }
    }
    return out;
}

std::string join(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& p : parts) {
        out += (out.empty() ? "" : ",") + p;
    }
    return out;
}

// A finished non-fake Config with a placeholder model path (check_gguf=false), after `sets`.
Config model_config(std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.hardware_rows = &no_rows, .check_gguf = false});
    c.apply_model("/tmp/placeholder.gguf");
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// build/ttiom on `model` at memory.cap_mib=1024 (no case reaches the device), host_engine_startup's form, plus
// `sets`; its stderr lines parsed, each strict, warnings reader_uncalibrated dropped, and its exit code.
struct Startup {
    int exit_code = 0;
    std::vector<json> err{};
};

// The argv of one start; started together (each start costs ~0.3 s, most of it waiting), then collected.
std::vector<std::string> start_argv(const std::string& model, const std::vector<std::string>& sets) {
    std::vector<std::string> argv{
        TTIOM_BIN,
        "--model",
        model,
        "--set",
        "memory.cap_mib=1024",
        "--set",
        "memory.lock_host_variants=false",
        "--set",
        "placement.profile.read_only=true",
        "--set",
        "prefill.sweep_tokens=auto"};
    for (const auto& s : sets) {
        argv.emplace_back("--set");
        argv.push_back(s);
    }
    return argv;
}

Startup collect(Subprocess& p) {
    const Subprocess::Finished f = p.finish(Subprocess::Clock::now() + 3 * Subprocess::default_timeout());
    CHECK_FALSE(f.killed);
    CHECK(f.out.empty());
    Startup r{.exit_code = f.exit_code};
    for (const auto& l : f.err) {
        ttiom::test::engine::check_strict(l.text, ttiom::protocol::Stream::err);
        json j = json::parse(l.text);
        if (j.value("type", "") == "warning" && j.value("code", "") == "reader_uncalibrated") {
            continue;
        }
        r.err.push_back(std::move(j));
    }
    return r;
}

std::string env_dir(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): read only
    REQUIRE(v != nullptr);
    return v;
}

}  // namespace

TEST_SUITE("qwen4-config") {
    TEST_CASE("qwen4.fp32: default hc,qsa,indexer,router (CEILING's Ceiling precision), source default") {
        const Config c = qwen_config({});
        CHECK(c.get_string("qwen4.fp32") == "hc,qsa,indexer,router");
        CHECK(c.source("qwen4.fp32") == Source::default_value);
        const json e = event_of(c);
        CHECK(e["config"]["qwen4.fp32"] == "hc,qsa,indexer,router");
        CHECK(e["source"]["qwen4.fp32"] == "default");
    }

    TEST_CASE("qwen4.fp32: all 16 subsets, in their own order and reversed, are stored in canonical order") {
        for (unsigned mask = 0; mask < 16; ++mask) {
            std::vector<std::string> parts = parts_of(mask);
            const std::string canonical = join(parts);
            std::vector<std::string> reversed(parts.rbegin(), parts.rend());
            for (const std::string& given : {canonical, join(reversed)}) {
                CAPTURE(given);
                const Config c = qwen_config({"qwen4.fp32=" + given});
                CHECK(c.get_string("qwen4.fp32") == canonical);
                CHECK(c.source("qwen4.fp32") == Source::set);
                const json e = event_of(c);
                CHECK(e["config"]["qwen4.fp32"] == canonical);
                CHECK(e["source"]["qwen4.fp32"] == "set");
            }
        }
    }

    TEST_CASE("qwen4.fp32: an empty value and \"\" are the empty set") {
        for (const char* set : {"qwen4.fp32=", "qwen4.fp32=\"\""}) {
            CAPTURE(set);
            const Config c = qwen_config({set});
            CHECK(c.get_string("qwen4.fp32").empty());
            CHECK(c.source("qwen4.fp32") == Source::set);
        }
    }

    TEST_CASE("qwen4.fp32: an unknown, empty or repeated part is a ConfigError naming the key and the four parts") {
        for (const char* value : {"bogus", "HC", "hc,", ",hc", "gdn", "hc,hc", "qsa,router,qsa"}) {
            CAPTURE(value);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.fp32=") + value}); });
            CHECK(e.key() == "qwen4.fp32");
            CHECK(
                std::string(e.what()) ==
                "qwen4.fp32: must be a comma list of distinct parts of hc, qsa, indexer, router");
        }
    }

    TEST_CASE("qwen4.fp32: Reproducible Mode forces nothing on it") {
        const Config d = qwen_config({"reproducible=true"});
        CHECK(d.get_string("qwen4.fp32") == "hc,qsa,indexer,router");
        CHECK(d.source("qwen4.fp32") == Source::default_value);
        const Config s = qwen_config({"reproducible=true", "qwen4.fp32=router,qsa"});
        CHECK(s.get_string("qwen4.fp32") == "qsa,router");
        CHECK(s.source("qwen4.fp32") == Source::set);
    }

    TEST_CASE("fp32: an absent entry is the registry's default; each canonical value parses as itself") {
        const Config d = qwen_config({});
        CHECK(qwen4::fp32(ttiom::dense::Config{}) == qwen4::Precision::parse(d.get_string("qwen4.fp32")));
        CHECK(qwen4::fp32(ttiom::dense::Config{}) == qwen4::Precision{true, true, true, true});
        for (unsigned mask = 0; mask < 16; ++mask) {
            const std::string v = join(parts_of(mask));
            CAPTURE(v);
            CHECK(qwen4::fp32(dense_of(qwen_config({"qwen4.fp32=" + v}))) == qwen4::Precision::parse(v));
        }
        ttiom::dense::Config none;
        none.fp32.clear();
        CHECK(qwen4::fp32(none) == qwen4::Precision{});
    }

    TEST_CASE("fp32: a repeated or unknown part throws invalid_argument naming the key and the value") {
        for (const char* value : {"hc,hc", "fp8"}) {
            CAPTURE(value);
            ttiom::dense::Config d;
            d.fp32 = value;
            try {
                (void)qwen4::fp32(d);
                FAIL("no invalid_argument");
            } catch (const std::invalid_argument& e) {
                const std::string what = e.what();
                CHECK(what.find("qwen4.fp32") != std::string::npos);
                CHECK(what.find(value) != std::string::npos);
            }
        }
    }

    TEST_CASE("non-fake config defaults qwen4.fp32 and qwen4.gdn_fuse") {
        const json cfg = event_of(model_config({}))["config"];
        CHECK(cfg["qwen4.fp32"] == "hc,qsa,indexer,router");
        CHECK(cfg["qwen4.gdn_fuse"] == "proj,gates,norm");
    }

    TEST_CASE("qwen4.gr.fused: default true, accepts bool, rejects non-bool, Reproducible Mode forces nothing") {
        const Config d = qwen_config({});
        CHECK(d.get_bool("qwen4.gr.fused"));
        CHECK(d.source("qwen4.gr.fused") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.gr.fused"] == true);
        CHECK(de["source"]["qwen4.gr.fused"] == "default");

        const Config t = qwen_config({"qwen4.gr.fused=true"});
        CHECK(t.get_bool("qwen4.gr.fused"));
        CHECK(t.source("qwen4.gr.fused") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.gr.fused"] == true);
        CHECK(te["source"]["qwen4.gr.fused"] == "set");

        const Config f = qwen_config({"qwen4.gr.fused=false"});
        CHECK_FALSE(f.get_bool("qwen4.gr.fused"));
        CHECK(f.source("qwen4.gr.fused") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.gr.fused"] == false);
        CHECK(fe["source"]["qwen4.gr.fused"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.gr.fused=") + bad}); });
            CHECK(e.key() == "qwen4.gr.fused");
            CHECK(std::string(e.what()) == "qwen4.gr.fused: must be true or false");
        }

        const Config r = qwen_config({"reproducible=true"});
        CHECK(r.get_bool("qwen4.gr.fused"));
        CHECK(r.source("qwen4.gr.fused") == Source::default_value);
        CHECK(ttiom::dense::Config{}.gr_fused);
    }

    TEST_CASE(
        "qwen4.gr.deferred_norm: default false, accepts bool, requires qwen4.gr.fused=true, Reproducible Mode forces "
        "nothing") {
        const Config d = qwen_config({});
        CHECK_FALSE(d.get_bool("qwen4.gr.deferred_norm"));
        CHECK(d.source("qwen4.gr.deferred_norm") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.gr.deferred_norm"] == false);
        CHECK(de["source"]["qwen4.gr.deferred_norm"] == "default");

        const Config t = qwen_config({"qwen4.gr.deferred_norm=true"});
        CHECK(t.get_bool("qwen4.gr.deferred_norm"));
        CHECK(t.source("qwen4.gr.deferred_norm") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.gr.deferred_norm"] == true);
        CHECK(te["source"]["qwen4.gr.deferred_norm"] == "set");

        const Config f = qwen_config({"qwen4.gr.deferred_norm=false"});
        CHECK_FALSE(f.get_bool("qwen4.gr.deferred_norm"));
        CHECK(f.source("qwen4.gr.deferred_norm") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.gr.deferred_norm"] == false);
        CHECK(fe["source"]["qwen4.gr.deferred_norm"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.gr.deferred_norm=") + bad}); });
            CHECK(e.key() == "qwen4.gr.deferred_norm");
            CHECK(std::string(e.what()) == "qwen4.gr.deferred_norm: must be true or false");
        }

        const ConfigError req =
            error_of([&] { (void)qwen_config({"qwen4.gr.fused=false", "qwen4.gr.deferred_norm=true"}); });
        CHECK(req.key() == "qwen4.gr.deferred_norm");
        CHECK(std::string(req.what()).find("qwen4.gr.deferred_norm") != std::string::npos);
        CHECK(std::string(req.what()).find("qwen4.gr.fused") != std::string::npos);

        const Config r = qwen_config({"reproducible=true"});
        CHECK_FALSE(r.get_bool("qwen4.gr.deferred_norm"));
        CHECK(r.source("qwen4.gr.deferred_norm") == Source::default_value);
        CHECK_FALSE(ttiom::dense::Config{}.gr_deferred_norm);
    }

    TEST_CASE("qwen4.router.fused: default true, accepts bool, rejects non-bool, Reproducible Mode forces nothing") {
        const Config d = qwen_config({});
        CHECK(d.get_bool("qwen4.router.fused"));
        CHECK(d.source("qwen4.router.fused") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.router.fused"] == true);
        CHECK(de["source"]["qwen4.router.fused"] == "default");

        const Config t = qwen_config({"qwen4.router.fused=true"});
        CHECK(t.get_bool("qwen4.router.fused"));
        CHECK(t.source("qwen4.router.fused") == Source::set);

        const Config f = qwen_config({"qwen4.router.fused=false"});
        CHECK_FALSE(f.get_bool("qwen4.router.fused"));
        CHECK(f.source("qwen4.router.fused") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.router.fused"] == false);
        CHECK(fe["source"]["qwen4.router.fused"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.router.fused=") + bad}); });
            CHECK(e.key() == "qwen4.router.fused");
            CHECK(std::string(e.what()) == "qwen4.router.fused: must be true or false");
        }

        const Config r = qwen_config({"reproducible=true"});
        CHECK(r.get_bool("qwen4.router.fused"));
        CHECK(r.source("qwen4.router.fused") == Source::default_value);
        CHECK(ttiom::dense::Config{}.router_fused);
    }

    TEST_CASE(
        "qwen4.shared_expert.layout: default concurrent, accepts enum, rejects invalid, Reproducible Mode forces "
        "nothing") {
        const Config d = qwen_config({});
        CHECK(d.get_string("qwen4.shared_expert.layout") == "concurrent");
        CHECK(d.source("qwen4.shared_expert.layout") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.shared_expert.layout"] == "concurrent");
        CHECK(de["source"]["qwen4.shared_expert.layout"] == "default");

        for (const char* v : {"off", "fused", "concurrent"}) {
            const Config c = qwen_config({std::string("qwen4.shared_expert.layout=") + v});
            CHECK(c.get_string("qwen4.shared_expert.layout") == v);
            CHECK(c.source("qwen4.shared_expert.layout") == Source::set);
        }

        for (const char* bad : {"true", "false", "1", "abc"}) {
            CAPTURE(bad);
            const ConfigError e =
                error_of([&] { (void)qwen_config({std::string("qwen4.shared_expert.layout=") + bad}); });
            CHECK(e.key() == "qwen4.shared_expert.layout");
            CHECK(std::string(e.what()) == "qwen4.shared_expert.layout: must be one of off, fused, concurrent");
        }

        const Config r = qwen_config({"reproducible=true"});
        CHECK(r.get_string("qwen4.shared_expert.layout") == "concurrent");
        CHECK(r.source("qwen4.shared_expert.layout") == Source::default_value);
        CHECK(ttiom::dense::Config{}.shared_expert_layout == "concurrent");
    }

    TEST_CASE("qwen4.qsa.fused: default true, accepts bool, rejects non-bool, Reproducible Mode forces nothing") {
        const Config d = qwen_config({});
        CHECK(d.get_bool("qwen4.qsa.fused"));
        CHECK(d.source("qwen4.qsa.fused") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.qsa.fused"] == true);
        CHECK(de["source"]["qwen4.qsa.fused"] == "default");

        const Config t = qwen_config({"qwen4.qsa.fused=true"});
        CHECK(t.get_bool("qwen4.qsa.fused"));
        CHECK(t.source("qwen4.qsa.fused") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.qsa.fused"] == true);
        CHECK(te["source"]["qwen4.qsa.fused"] == "set");

        const Config f = qwen_config({"qwen4.qsa.fused=false"});
        CHECK_FALSE(f.get_bool("qwen4.qsa.fused"));
        CHECK(f.source("qwen4.qsa.fused") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.qsa.fused"] == false);
        CHECK(fe["source"]["qwen4.qsa.fused"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.qsa.fused=") + bad}); });
            CHECK(e.key() == "qwen4.qsa.fused");
            CHECK(std::string(e.what()) == "qwen4.qsa.fused: must be true or false");
        }

        const Config r = qwen_config({"reproducible=true"});
        CHECK(r.get_bool("qwen4.qsa.fused"));
        CHECK(r.source("qwen4.qsa.fused") == Source::default_value);
        CHECK(ttiom::dense::Config{}.qsa_fused);
    }

    TEST_CASE("qwen4.engram_fused: default true, accepts bool, rejects non-bool, Reproducible Mode forces nothing") {
        const Config d = qwen_config({});
        CHECK(d.get_bool("qwen4.engram_fused"));
        CHECK(d.source("qwen4.engram_fused") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.engram_fused"] == true);
        CHECK(de["source"]["qwen4.engram_fused"] == "default");

        const Config t = qwen_config({"qwen4.engram_fused=true"});
        CHECK(t.get_bool("qwen4.engram_fused"));
        CHECK(t.source("qwen4.engram_fused") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.engram_fused"] == true);
        CHECK(te["source"]["qwen4.engram_fused"] == "set");

        const Config f = qwen_config({"qwen4.engram_fused=false"});
        CHECK_FALSE(f.get_bool("qwen4.engram_fused"));
        CHECK(f.source("qwen4.engram_fused") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.engram_fused"] == false);
        CHECK(fe["source"]["qwen4.engram_fused"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.engram_fused=") + bad}); });
            CHECK(e.key() == "qwen4.engram_fused");
            CHECK(std::string(e.what()) == "qwen4.engram_fused: must be true or false");
        }

        const Config r = qwen_config({"reproducible=true"});
        CHECK(r.get_bool("qwen4.engram_fused"));
        CHECK(r.source("qwen4.engram_fused") == Source::default_value);
        CHECK(ttiom::dense::Config{}.engram_fused);
    }

    TEST_CASE(
        "qwen4.qsa.score_fp32: default false, accepts bool, requires qwen4.qsa.fused=true, Reproducible Mode forces "
        "nothing") {
        const Config d = qwen_config({});
        CHECK_FALSE(d.get_bool("qwen4.qsa.score_fp32"));
        CHECK(d.source("qwen4.qsa.score_fp32") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.qsa.score_fp32"] == false);
        CHECK(de["source"]["qwen4.qsa.score_fp32"] == "default");

        const Config t = qwen_config({"qwen4.qsa.fused=true", "qwen4.qsa.score_fp32=true"});
        CHECK(t.get_bool("qwen4.qsa.score_fp32"));
        CHECK(t.source("qwen4.qsa.score_fp32") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.qsa.score_fp32"] == true);
        CHECK(te["source"]["qwen4.qsa.score_fp32"] == "set");

        const Config f = qwen_config({"qwen4.qsa.fused=true", "qwen4.qsa.score_fp32=false"});
        CHECK_FALSE(f.get_bool("qwen4.qsa.score_fp32"));
        CHECK(f.source("qwen4.qsa.score_fp32") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.qsa.score_fp32"] == false);
        CHECK(fe["source"]["qwen4.qsa.score_fp32"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of(
                [&] { (void)qwen_config({"qwen4.qsa.fused=true", std::string("qwen4.qsa.score_fp32=") + bad}); });
            CHECK(e.key() == "qwen4.qsa.score_fp32");
            CHECK(std::string(e.what()) == "qwen4.qsa.score_fp32: must be true or false");
        }

        CHECK(qwen_config({"qwen4.qsa.score_fp32=true"}).get_bool("qwen4.qsa.score_fp32"));

        for (const auto& sets : {std::vector<std::string>{"qwen4.qsa.fused=false", "qwen4.qsa.score_fp32=true"}}) {
            const ConfigError req = error_of([&] { (void)qwen_config(sets); });
            CHECK(req.key() == "qwen4.qsa.score_fp32");
            CHECK(std::string(req.what()).find("qwen4.qsa.score_fp32") != std::string::npos);
            CHECK(std::string(req.what()).find("qwen4.qsa.fused") != std::string::npos);
        }

        const Config r = qwen_config({"reproducible=true"});
        CHECK_FALSE(r.get_bool("qwen4.qsa.score_fp32"));
        CHECK(r.source("qwen4.qsa.score_fp32") == Source::default_value);
        CHECK_FALSE(ttiom::dense::Config{}.qsa_score_fp32);
    }

    TEST_CASE(
        "qwen4.qsa.topk_desc: default true, accepts bool, explicit true requires qwen4.qsa.fused=true, Reproducible "
        "Mode forces nothing") {
        const Config d = qwen_config({});
        CHECK(d.get_bool("qwen4.qsa.topk_desc"));
        CHECK(d.source("qwen4.qsa.topk_desc") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.qsa.topk_desc"] == true);
        CHECK(de["source"]["qwen4.qsa.topk_desc"] == "default");

        const Config t = qwen_config({"qwen4.qsa.fused=true", "qwen4.qsa.topk_desc=true"});
        CHECK(t.get_bool("qwen4.qsa.topk_desc"));
        CHECK(t.source("qwen4.qsa.topk_desc") == Source::set);
        const json te = event_of(t);
        CHECK(te["config"]["qwen4.qsa.topk_desc"] == true);
        CHECK(te["source"]["qwen4.qsa.topk_desc"] == "set");

        const Config f = qwen_config({"qwen4.qsa.fused=true", "qwen4.qsa.topk_desc=false"});
        CHECK_FALSE(f.get_bool("qwen4.qsa.topk_desc"));
        CHECK(f.source("qwen4.qsa.topk_desc") == Source::set);
        const json fe = event_of(f);
        CHECK(fe["config"]["qwen4.qsa.topk_desc"] == false);
        CHECK(fe["source"]["qwen4.qsa.topk_desc"] == "set");

        for (const char* bad : {"yes", "1", "0", "abc"}) {
            CAPTURE(bad);
            const ConfigError e = error_of(
                [&] { (void)qwen_config({"qwen4.qsa.fused=true", std::string("qwen4.qsa.topk_desc=") + bad}); });
            CHECK(e.key() == "qwen4.qsa.topk_desc");
            CHECK(std::string(e.what()) == "qwen4.qsa.topk_desc: must be true or false");
        }

        CHECK(qwen_config({"qwen4.qsa.topk_desc=true"}).get_bool("qwen4.qsa.topk_desc"));
        // Setting qwen4.qsa.fused=false with default topk_desc is allowed (gated off in Recipe).
        CHECK_FALSE(qwen_config({"qwen4.qsa.fused=false"}).get_bool("qwen4.qsa.fused"));
        CHECK(qwen_config({"qwen4.qsa.fused=false"}).get_bool("qwen4.qsa.topk_desc"));
        CHECK_FALSE(
            qwen_config({"qwen4.qsa.fused=false", "qwen4.qsa.topk_desc=false"}).get_bool("qwen4.qsa.topk_desc"));

        const ConfigError req =
            error_of([&] { (void)qwen_config({"qwen4.qsa.fused=false", "qwen4.qsa.topk_desc=true"}); });
        CHECK(req.key() == "qwen4.qsa.topk_desc");
        CHECK(std::string(req.what()).find("qwen4.qsa.topk_desc") != std::string::npos);
        CHECK(std::string(req.what()).find("qwen4.qsa.fused") != std::string::npos);

        const Config r = qwen_config({"reproducible=true"});
        CHECK(r.get_bool("qwen4.qsa.topk_desc"));
        CHECK(r.source("qwen4.qsa.topk_desc") == Source::default_value);
        CHECK(ttiom::dense::Config{}.qsa_topk_desc);
    }

    TEST_CASE("qwen4.drafter.head_vocab: default 98304, accepts >= 0, rejects negative/non-int, chunk rounding") {
        const Config d = qwen_config({});
        CHECK(d.get_int("qwen4.drafter.head_vocab") == 98304);
        CHECK(d.source("qwen4.drafter.head_vocab") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.drafter.head_vocab"] == 98304);
        CHECK(de["source"]["qwen4.drafter.head_vocab"] == "default");

        for (const int n : {0, 65536, 98304}) {
            CAPTURE(n);
            const Config s = qwen_config({"qwen4.drafter.head_vocab=" + std::to_string(n)});
            CHECK(s.get_int("qwen4.drafter.head_vocab") == n);
            CHECK(s.source("qwen4.drafter.head_vocab") == Source::set);
            const json se = event_of(s);
            CHECK(se["config"]["qwen4.drafter.head_vocab"] == n);
            CHECK(se["source"]["qwen4.drafter.head_vocab"] == "set");
        }

        for (const char* bad : {"-1", "abc", "1.5"}) {
            CAPTURE(bad);
            const ConfigError e =
                error_of([&] { (void)qwen_config({std::string("qwen4.drafter.head_vocab=") + bad}); });
            CHECK(e.key() == "qwen4.drafter.head_vocab");
            CHECK(std::string(e.what()).find("qwen4.drafter.head_vocab") != std::string::npos);
        }

        CHECK(ttiom::dense::Config{}.drafter_head_vocab == 0);
        // 7 bf16 chunks of 35,840 ids each (248,320 vocab).
        CHECK(qwen4::drafter_head_chunks(0, 7, 35840) == 7);
        CHECK(qwen4::drafter_head_chunks(1, 7, 35840) == 1);
        CHECK(qwen4::drafter_head_chunks(35840, 7, 35840) == 1);
        CHECK(qwen4::drafter_head_chunks(35841, 7, 35840) == 2);
        CHECK(qwen4::drafter_head_chunks(65536, 7, 35840) == 2);
        CHECK(qwen4::drafter_head_chunks(98304, 7, 35840) == 3);
        CHECK(qwen4::drafter_head_chunks(248320, 7, 35840) == 7);
        CHECK(qwen4::drafter_head_chunks(500000, 7, 35840) == 7);
        CHECK_THROWS_AS((void)qwen4::drafter_head_chunks(-1, 7, 35840), std::invalid_argument);
        CHECK_THROWS_AS((void)qwen4::drafter_head_chunks(65536, 7, 0), std::invalid_argument);
    }

    TEST_CASE("qwen4.gdn_fuse: default proj,gates,norm, source default") {
        const Config c = qwen_config({});
        CHECK(c.get_string("qwen4.gdn_fuse") == "proj,gates,norm");
        CHECK(c.source("qwen4.gdn_fuse") == Source::default_value);
        const json e = event_of(c);
        CHECK(e["config"]["qwen4.gdn_fuse"] == "proj,gates,norm");
        CHECK(e["source"]["qwen4.gdn_fuse"] == "default");
    }

    TEST_CASE("qwen4.gdn_fuse: all 8 subsets, in their own order and reversed, are stored in canonical order") {
        for (unsigned mask = 0; mask < 8; ++mask) {
            std::vector<std::string> parts = gdn_fuse_parts_of(mask);
            const std::string canonical = join(parts);
            std::vector<std::string> reversed(parts.rbegin(), parts.rend());
            for (const std::string& given : {canonical, join(reversed)}) {
                CAPTURE(given);
                const Config c = qwen_config({"qwen4.gdn_fuse=" + given});
                CHECK(c.get_string("qwen4.gdn_fuse") == canonical);
                CHECK(c.source("qwen4.gdn_fuse") == Source::set);
                const json e = event_of(c);
                CHECK(e["config"]["qwen4.gdn_fuse"] == canonical);
                CHECK(e["source"]["qwen4.gdn_fuse"] == "set");
            }
        }
    }

    TEST_CASE("qwen4.gdn_fuse: an empty value and \"\" are the empty set") {
        for (const char* set : {"qwen4.gdn_fuse=", "qwen4.gdn_fuse=\"\""}) {
            CAPTURE(set);
            const Config c = qwen_config({set});
            CHECK(c.get_string("qwen4.gdn_fuse").empty());
            CHECK(c.source("qwen4.gdn_fuse") == Source::set);
        }
    }

    TEST_CASE("qwen4.gdn_fuse: unknown, empty or repeated parts are a ConfigError naming key and parts") {
        for (const char* value : {"bogus", "proj-fast", "PROJ", "proj,", ",norm", "proj,proj", "norm,gates,norm"}) {
            CAPTURE(value);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.gdn_fuse=") + value}); });
            CHECK(e.key() == "qwen4.gdn_fuse");
            CHECK(
                std::string(e.what()) == "qwen4.gdn_fuse: must be a comma list of distinct parts of proj, gates, norm");
        }
    }

    TEST_CASE("qwen4.gdn_fuse: Reproducible Mode forces nothing on it") {
        const Config d = qwen_config({"reproducible=true"});
        CHECK(d.get_string("qwen4.gdn_fuse") == "proj,gates,norm");
        CHECK(d.source("qwen4.gdn_fuse") == Source::default_value);
        const Config s = qwen_config({"reproducible=true", "qwen4.gdn_fuse=norm,proj"});
        CHECK(s.get_string("qwen4.gdn_fuse") == "proj,norm");
        CHECK(s.source("qwen4.gdn_fuse") == Source::set);
    }

    TEST_CASE("gdn_fuse: default matches registry; every subset round-trips; bad or repeated parts throw") {
        const Config d = qwen_config({});
        CHECK(qwen4::gdn_fuse(ttiom::dense::Config{}) == qwen4::GdnFuse::parse(d.get_string("qwen4.gdn_fuse")));
        CHECK(qwen4::gdn_fuse(ttiom::dense::Config{}) == qwen4::GdnFuse{.proj = true, .gates = true, .norm = true});
        for (unsigned mask = 0; mask < 8; ++mask) {
            const std::string v = join(gdn_fuse_parts_of(mask));
            CAPTURE(v);
            const qwen4::GdnFuse parsed = qwen4::gdn_fuse(dense_of(qwen_config({"qwen4.gdn_fuse=" + v})));
            CHECK(parsed == qwen4::GdnFuse::parse(v));
            CHECK(parsed.str() == v);
        }
        ttiom::dense::Config none;
        none.gdn_fuse.clear();
        CHECK(qwen4::gdn_fuse(none) == qwen4::GdnFuse{});
        for (const char* value : {"proj,proj", "proj-fast", "proj,"}) {
            CAPTURE(value);
            ttiom::dense::Config cfg;
            cfg.gdn_fuse = value;
            try {
                (void)qwen4::gdn_fuse(cfg);
                FAIL("no invalid_argument");
            } catch (const std::invalid_argument& e) {
                const std::string what = e.what();
                CHECK(what.find("qwen4.gdn_fuse") != std::string::npos);
                CHECK(what.find(value) != std::string::npos);
            }
        }
    }

    TEST_CASE("qwen4.head.shortlist_rescore: default off, accepts bfp8/bfp4, rejects others") {
        const Config d = qwen_config({});
        CHECK(d.get_string("qwen4.head.shortlist_rescore") == "off");
        CHECK(d.source("qwen4.head.shortlist_rescore") == Source::default_value);
        for (const char* v : {"off", "bfp8", "bfp4"}) {
            const Config s = qwen_config({std::string("qwen4.head.shortlist_rescore=") + v});
            CHECK(s.get_string("qwen4.head.shortlist_rescore") == v);
            CHECK(s.source("qwen4.head.shortlist_rescore") == Source::set);
        }
        for (const char* bad : {"", "bf16", "int8", "on"}) {
            const ConfigError e =
                error_of([&] { (void)qwen_config({std::string("qwen4.head.shortlist_rescore=") + bad}); });
            CHECK(e.key() == "qwen4.head.shortlist_rescore");
        }
    }

    TEST_CASE("qwen4.dense_*: defaults, canonical lists, illegal values and reordered ignored when stream off") {
        const Config d = qwen_config({});
        CHECK(d.get_bool("qwen4.dense_stream"));
        CHECK(d.source("qwen4.dense_stream") == Source::default_value);
        CHECK(d.get_bool("qwen4.dense_auto_bfp8"));
        CHECK(d.source("qwen4.dense_auto_bfp8") == Source::default_value);
        CHECK_FALSE(d.get_bool("qwen4.dense_reordered"));
        CHECK(d.source("qwen4.dense_reordered") == Source::default_value);
        CHECK_FALSE(d.get_bool("qwen4.dense_q8_codes"));
        CHECK(d.source("qwen4.dense_q8_codes") == Source::default_value);
        CHECK(d.get_string("qwen4.dense_lossy").empty());
        CHECK(d.get_string("qwen4.dense_lossy_fidelity").empty());
        CHECK(d.source("qwen4.dense_lossy") == Source::default_value);
        CHECK(d.source("qwen4.dense_lossy_fidelity") == Source::default_value);

        const Config c = qwen_config(
            {"qwen4.dense_stream=true",
             "qwen4.dense_reordered=true",
             "qwen4.dense_auto_bfp8=true",
             "qwen4.dense_q8_codes=true",
             "qwen4.dense_lossy=shared,gdn_z,lm_head,qsa_k",
             "qwen4.dense_lossy_fidelity=shared=hifi4,gdn_z=hifi2,lm_head=lofi"});
        CHECK(c.get_bool("qwen4.dense_stream"));
        CHECK(c.get_bool("qwen4.dense_reordered"));
        CHECK(c.get_bool("qwen4.dense_auto_bfp8"));
        CHECK(c.get_bool("qwen4.dense_q8_codes"));
        CHECK(c.get_string("qwen4.dense_lossy") == "qsa_k,lm_head,gdn_z,shared");
        CHECK(c.get_string("qwen4.dense_lossy_fidelity") == "lm_head=lofi,gdn_z=hifi2,shared=hifi4");
        const json e = event_of(c);
        CHECK(e["config"]["qwen4.dense_lossy"] == "qsa_k,lm_head,gdn_z,shared");
        CHECK(e["config"]["qwen4.dense_lossy_fidelity"] == "lm_head=lofi,gdn_z=hifi2,shared=hifi4");
        CHECK(e["source"]["qwen4.dense_lossy"] == "set");
        CHECK(dense_of(c).dense_stream);
        CHECK(dense_of(c).dense_reordered);
        CHECK(dense_of(c).dense_auto_bfp8);
        CHECK(dense_of(c).dense_q8_codes);
        CHECK(dense_of(c).dense_lossy == "qsa_k,lm_head,gdn_z,shared");
        CHECK(dense_of(c).dense_lossy_fidelity == "lm_head=lofi,gdn_z=hifi2,shared=hifi4");

        const Config ignored = qwen_config({"qwen4.dense_stream=false", "qwen4.dense_reordered=true"});
        CHECK_FALSE(ignored.get_bool("qwen4.dense_stream"));
        CHECK(ignored.get_bool("qwen4.dense_reordered"));

        const Config q8_off = qwen_config({"qwen4.dense_q8_codes=false"});
        CHECK_FALSE(q8_off.get_bool("qwen4.dense_q8_codes"));
        CHECK(q8_off.source("qwen4.dense_q8_codes") == Source::set);
        CHECK_FALSE(dense_of(q8_off).dense_q8_codes);

        for (const char* bad :
             {"qwen4.dense_lossy=bogus", "qwen4.dense_lossy=gdn_z,gdn_z", "qwen4.dense_lossy=gdn_z,"}) {
            CAPTURE(bad);
            CHECK(error_of([&] { (void)qwen_config({bad}); }).key() == "qwen4.dense_lossy");
        }
        for (const auto& sets : std::vector<std::vector<std::string>>{
                 {"qwen4.dense_lossy=gdn_z", "qwen4.dense_lossy_fidelity=gdn_z=fast"},
                 {"qwen4.dense_lossy=gdn_z", "qwen4.dense_lossy_fidelity=gdn_z"},
                 {"qwen4.dense_lossy=gdn_z", "qwen4.dense_lossy_fidelity=gdn_z=hifi2,gdn_z=lofi"},
                 {"qwen4.dense_lossy=qsa_k", "qwen4.dense_lossy_fidelity=gdn_z=hifi2"},
                 {"qwen4.dense_lossy=shared", "qwen4.dense_lossy_fidelity=shared=lofi"}}) {
            CAPTURE(sets.back());
            CHECK(error_of([&] { (void)qwen_config(sets); }).key() == "qwen4.dense_lossy_fidelity");
        }

        // Explicit empty strings match defaults; both approved 9-family sets validate cleanly.
        const Config explicit_off = qwen_config({"qwen4.dense_lossy=", "qwen4.dense_lossy_fidelity="});
        CHECK(dense_of(explicit_off).dense_lossy == dense_of(d).dense_lossy);
        CHECK(dense_of(explicit_off).dense_lossy_fidelity == dense_of(d).dense_lossy_fidelity);

        const std::string all9 = "qsa_k,lm_head,gdn_z,gdn_qkv,gdn_out,qsa_q,gr_hc,qsa_o,shared";
        const std::string lower =
            "qsa_k=hifi2,lm_head=lofi,gdn_z=hifi2,gdn_qkv=hifi2,gdn_out=hifi2,qsa_q=hifi2,gr_hc=hifi2,qsa_o=hifi2";
        const Config ord = qwen_config({"qwen4.dense_lossy=" + all9, "qwen4.dense_lossy_fidelity="});
        CHECK(dense_of(ord).dense_lossy == all9);
        CHECK(dense_of(ord).dense_lossy_fidelity.empty());
        const Config low = qwen_config({"qwen4.dense_lossy=" + all9, "qwen4.dense_lossy_fidelity=" + lower});
        CHECK(dense_of(low).dense_lossy == all9);
        CHECK(dense_of(low).dense_lossy_fidelity == lower);
    }

    TEST_CASE(
        "build/ttiom --print-config --fake-backend: a bad qwen4.fp32 or retired host.form is one fatal "
        "bad_config, exit 2") {
        // The last set names the key the message names.
        const std::vector<std::vector<std::string>> cases{
            {"qwen4.fp32=gdn"},
            {"qwen4.fp32=hc,hc"},
            {"qwen4.gdn_fuse=proj-fast"},
            {"qwen4.gdn_fuse=proj,proj"},
            {"qwen4.gdn_fuse=proj,"},
            {"qwen4.drafter.head_vocab=-1"},
            {"host.form=q4"},
        };
        std::vector<std::unique_ptr<Subprocess>> runs;  // started together, then collected
        for (const auto& sets : cases) {
            std::vector<std::string> argv{TTIOM_BIN, "--print-config", "--fake-backend"};
            for (const auto& s : sets) {
                argv.emplace_back("--set");
                argv.push_back(s);
            }
            runs.push_back(std::make_unique<Subprocess>(argv));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < cases.size(); ++i) {
            CAPTURE(cases[i].back());
            const Subprocess::Finished f = runs[i]->finish(Subprocess::Clock::now() + Subprocess::default_timeout());
            CHECK_FALSE(f.killed);
            CHECK(f.exit_code == 2);
            CHECK(f.out.empty());
            REQUIRE(f.err.size() == 1);
            ttiom::test::engine::check_strict(f.err[0].text, ttiom::protocol::Stream::err);
            const json fatal = json::parse(f.err[0].text);
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "bad_config");
            const std::string key = cases[i].back().substr(0, cases[i].back().find('='));
            CHECK(fatal.value("message", "").find(key) != std::string::npos);
        }
    }
}

TEST_SUITE("qwen4-startup") {
    TEST_CASE("build/ttiom: an explicit missing shipped profile is startup_failed at step usage profile") {
        const TempDir tmp;
        const std::string missing = tmp.path("missing.shipped");
        const std::vector<const char*> envs{"TTIOM_MODEL"};
        std::vector<std::unique_ptr<Subprocess>> runs;
        for (const char* env : envs) {
            runs.push_back(
                std::make_unique<Subprocess>(start_argv(env_dir(env), {"placement.profile.shipped=" + missing})));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < envs.size(); ++i) {
            CAPTURE(envs[i]);
            const Startup r = collect(*runs[i]);
            CHECK(r.exit_code == 3);
            REQUIRE_FALSE(r.err.empty());
            for (const json& j : r.err) {
                CHECK_FALSE(j.contains("usage_profile"));
                CHECK(j["type"] != "memory_ledger");
            }
            const json& fatal = r.err.back();
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(message.rfind("usage profile: ", 0) == 0);
            CHECK(message.find(missing) != std::string::npos);
        }
    }

    TEST_CASE("build/ttiom: a shipped profile whose k is not the Model's is startup_failed naming both") {
        // Synthesize a TTIOM-UP v1 profile with k = Model's k + 1 so the test does not depend on
        // <model-dir>/usage-profile.shipped being present.
        const TempDir tmp;
        const std::vector<const char*> envs{"TTIOM_MODEL"};
        const qwen4::ModelConstants& mc = qwen4::constants();
        const auto model_k = static_cast<std::uint32_t>(mc.k);
        std::vector<std::string> paths;
        std::vector<std::unique_ptr<Subprocess>> runs;
        for (const char* env : envs) {
            const std::string path = tmp.path(std::string(env) + ".shipped");
            const auto profile = ttiom::placement::UsageProfile::load(ttiom::placement::ProfileOptions{
                .learned = path,
                .layers = static_cast<std::uint16_t>(mc.layers),
                .experts = static_cast<std::uint16_t>(mc.experts),
                .k = model_k + 1,
            });
            REQUIRE(profile.save());
            paths.push_back(path);
            runs.push_back(
                std::make_unique<Subprocess>(start_argv(env_dir(env), {"placement.profile.shipped=" + path})));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < envs.size(); ++i) {
            CAPTURE(envs[i]);
            const Startup r = collect(*runs[i]);
            CHECK(r.exit_code == 3);
            REQUIRE_FALSE(r.err.empty());
            const json& fatal = r.err.back();
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(
                message == "usage profile: " + paths[i] + ": k " + std::to_string(model_k + 1) +
                               ", but the Model routes " + std::to_string(model_k) + " experts per token");
        }
    }
}
