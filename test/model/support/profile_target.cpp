// SPDX-License-Identifier: Apache-2.0

// segment_profile's Qwen target (profile_target.hpp): FullStack at the registry defaults (qwen4.fp32,
// qwen4.kv_format) with the real Engram and the MoE kit's MXFP4 MoeStep, every Routed Expert Hot (the uniform Usage
// Profile, the Expert Cache's "auto" budget, as qwen4_moe_all_hot): checked at open (every (layer, expert) has a
// slot) and after the run (no Cold pick). Prompt ids: data/teacher/qwen4.ids.json's segments, real Qwen text.

#include "profile_target.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "full_stack.hpp"
#include "model/dense/args.hpp"
#include "model/dense/kv_io.hpp"
#include "model/dense/recipe.hpp"
#include "model/model.hpp"
#include "moe_step_kit.hpp"
#include "model/layer_kind.hpp"
#include "ttiom/engine/kv_policy.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::test::perf {

namespace {
namespace q = ttiom::models::qwen4;
namespace moe = ttiom::test::moe;
}  // namespace

Qwen4Target::Qwen4Target(const std::filesystem::path& model_path, const TargetOptions&) {
    ::setenv("TTIOM_MODEL", model_path.c_str(), 1);  // FullStack's
    const GgufSet gguf(model_path);
    args_ = q::Qwen4Args::from_gguf(gguf);
}

Qwen4Target::~Qwen4Target() {
    full_.reset();  // the stack before the kit
    kit_.reset();
}

std::string Qwen4Target::layer_kind(int layer) const {
    return qwen4::layer_kind(layer, args_.qsa_layers, args_.engram_layers);
}

std::string Qwen4Target::default_segments() const { return qwen4::kProfileSegments; }

std::vector<std::int32_t> Qwen4Target::tokens(std::size_t n) const {
    const auto path = std::filesystem::path(TTIOM_SOURCE_DIR) / "data" / "teacher" / "qwen4.ids.json";
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::vector<std::int32_t> text;
    const nlohmann::json ids = nlohmann::json::parse(in);
    for (const auto& segment : ids.at("segments")) {
        for (const auto& id : segment.at("ids")) {
            text.push_back(id.get<std::int32_t>());
        }
    }
    if (text.empty()) {
        throw std::runtime_error(path.string() + " holds no ids");
    }
    std::vector<std::int32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = text[i % text.size()];
    }
    return out;
}

void Qwen4Target::check(const TargetOptions& o) const {
    if (o.zero_engram) {
        throw std::invalid_argument("--engram zero: Qwen runs the real Engram only");
    }
}

ttiom::dense::LayerStack& Qwen4Target::open(const TargetOptions& o, ForwardingMoe& hook) {
    qwen4::FullStackOptions fo{
        .sessions = o.sessions,
        .context_length = o.context,
        .verify_rows = o.verify_rows,
        .gr_deferred_norm = o.gr_deferred_norm,
        .qsa_fused = o.qsa_fused,
        .qsa_score_fp32 = o.qsa_score_fp32,
        .gdn_fuse = o.gdn_fuse,
        .dense_stream = o.dense_stream,
        .dense_reordered = o.dense_reordered,
        .dense_auto_bfp8 = o.dense_auto_bfp8,
        .dense_q8_codes = o.dense_q8_codes,
        .moe_fused_experts = o.fused_experts,
        .router_fused = o.router_fused,
        .shared_expert_layout = o.shared_expert_layout,
        .moe_fast_path = true};
    fo.moe = [&](const GgufSet& model) -> ttiom::dense::MoeHook& {
        // GR's moe_shape() from a host-only Recipe (no load), as qwen4_moe_all_hot.
        const ttiom::dense::Config shape_cfg{};
        const ttiom::moe::MoeShape shape = q::Recipe(model, shape_cfg, q::Precision::parse(shape_cfg.fp32)).moe_shape();
        moe::MoeStepOptions mo;
        mo.placement.profile.shipped =
            moe::write_uniform_profile(o.out / "qwen4-uniform.profile", shape.backbone_layers, shape.experts, shape.k);
        mo.moe.breakdown = o.breakdown;
        mo.moe.fused_experts = o.fused_experts;
        mo.moe.fast_path = true;
        kit_ = moe::kit_or_skip(model, shape, mo);
        experts_ = shape.experts;
        hook.wrap(kit_->step());
        return hook;
    };
    fo.pool = [&] { return &kit_->pool(); };
    full_ = std::make_unique<qwen4::FullStack>(fo);
    const auto t0 = std::chrono::steady_clock::now();
    kit_->step().load_initial_experts(true);
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int missing = 0;
    for (int l = 0; l < layers(); ++l) {
        s_max_ = std::max<int>(s_max_, kit_->step().cache().slots(l).count);
        for (int e = 0; e < experts_; ++e) {
            missing += kit_->step().cache().slot(l, e) >= 0 ? 0 : 1;
        }
    }
    if (missing != 0) {
        throw std::runtime_error(
            "qwen4: " + std::to_string(missing) + " (layer, expert) without an Expert Cache slot: not all Hot");
    }
    before_ = kit_->step().counters();
    history_ = q::engram_policy(full_->gguf())->history();
    return full_->stack();
}

void Qwen4Target::reset(int session) {
    full_->reset(session);
    kit_->step().reset(session);
}

// A zero state at P: the QSA rows [0, P), the GDN states, conv rows, Engram conv history and QSA index-key tails
// are zeros. Fresh device memory is not zeroed, so leaving the QSA rows as they were would let the attention read
// arbitrary bits (non-finite outputs).
void Qwen4Target::jump(int session, std::int64_t P, std::span<const std::int32_t> ids) {
    reset(session);
    if (P == 0) {
        return;
    }
    q::KvIo& io = full_->recipe().session_state().kv_io();
    io.zero_rows(session, 0, P);
    const auto policy = ttiom::engine::KvPolicy::device(io.format());
    full_->stack().restore(session, P, std::vector<std::byte>(policy.point_bytes(P)));
    const std::int64_t h = std::min<std::int64_t>(history_, P);
    full_->engram().seed(session, P, ids.subspan(static_cast<std::size_t>(P - h), static_cast<std::size_t>(h)));
}

// The file: rows [0, P) in the KvPolicy's layout, then the point at P (source 0, Qwen's only one); P in whole
// 32-row groups.
std::uint64_t Qwen4Target::save(int session, std::int64_t P, const std::filesystem::path& file) {
    const ttiom::engine::KvPolicy policy = kv_policy(P);
    std::vector<std::byte> rows(policy.rows_bytes(0, P)), point(policy.point_bytes(P));
    full_->stack().read_rows(session, 0, P, rows);
    full_->stack().read_point(session, P, point, 0);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size()));
    out.write(reinterpret_cast<const char*>(point.data()), static_cast<std::streamsize>(point.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("qwen4: cannot write " + file.string());
    }
    return rows.size() + point.size();
}

// The engine's restore order (DeviceBackend::restore, after the Prompt Cache's row writes): the Session and the
// MoE hook reset, the rows written (the Session stale), the point restored, the Engram history seeded.
void Qwen4Target::load(
    int session, std::int64_t P, const std::filesystem::path& file, std::span<const std::int32_t> ids) {
    const ttiom::engine::KvPolicy policy = kv_policy(P);
    std::vector<std::byte> rows(policy.rows_bytes(0, P)), point(policy.point_bytes(P));
    if (std::filesystem::file_size(file) != rows.size() + point.size()) {
        throw std::runtime_error(
            "qwen4: " + file.string() + " holds " + std::to_string(std::filesystem::file_size(file)) +
            " bytes, not the " + std::to_string(rows.size() + point.size()) + " of a Session at " + std::to_string(P));
    }
    std::ifstream in(file, std::ios::binary);
    in.read(reinterpret_cast<char*>(rows.data()), static_cast<std::streamsize>(rows.size()));
    in.read(reinterpret_cast<char*>(point.data()), static_cast<std::streamsize>(point.size()));
    if (!in) {
        throw std::runtime_error("qwen4: cannot read " + file.string());
    }
    reset(session);
    full_->stack().write_rows(session, 0, P, rows);
    full_->stack().restore(session, P, point);
    const std::int64_t h = std::min<std::int64_t>(history_, P);
    full_->engram().seed(session, P, ids.subspan(static_cast<std::size_t>(P - h), static_cast<std::size_t>(h)));
}

std::size_t Qwen4Target::rows_bytes(std::int64_t first, std::int64_t end) const {
    return kv_policy_like().rows_bytes(first, end);
}

bool Qwen4Target::qsa_fused() const { return full_->recipe().qsa_fused(); }

bool Qwen4Target::qsa_score_fp32() const { return full_->recipe().qsa_score_fp32(); }

nlohmann::json Qwen4Target::moe_record() {
    const ttiom::MoeCounters c = kit_->step().counters();
    const nlohmann::json j = {
        {"hook", "MoeStep (MoE kit, MXFP4, uniform Usage Profile, Expert Cache budget auto)"},
        {"experts_hot", layers() * experts_},
        {"largest_slots", s_max_},
        {"initial_load_s", load_s_},
        {"routed_picks", c.routed_picks - before_.routed_picks},
        {"hot_picks", c.hot_picks - before_.hot_picks},
        {"host_picks", c.host_picks - before_.host_picks},
        {"offline_picks", c.offline_picks - before_.offline_picks},
    };
    if (j["host_picks"] != 0 || j["offline_picks"] != 0) {
        throw std::runtime_error("qwen4: Cold picks in an all-Hot run: " + j.dump());
    }
    return j;
}

ttiom::engine::KvPolicy Qwen4Target::kv_policy(std::int64_t P) const {
    if (P <= 0 || P % 32 != 0) {
        throw std::invalid_argument(
            "qwen4: a Session is handed over at a position in whole 32-row groups, not " + std::to_string(P));
    }
    return kv_policy_like();
}

ttiom::engine::KvPolicy Qwen4Target::kv_policy_like() const {
    return ttiom::engine::KvPolicy::device(full_->recipe().session_state().kv_io().format());
}

}  // namespace ttiom::test::perf
