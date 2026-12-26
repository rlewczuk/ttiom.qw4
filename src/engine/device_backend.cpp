// SPDX-License-Identifier: Apache-2.0

// The device backend (002-ENGINE/ENGINE/DEVICE spec): the whole model behind Backend.

#include "ttiom/engine/device_backend.hpp"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/cpu_mask.hpp"
#include "dense/memory_report.hpp"
#include "dense/points.hpp"
#include "dense/weights.hpp"
#include "engine/build_info.hpp"
#include "engine/cache_reads.hpp"
#include "engine/draft_path.hpp"
#include "engine/events.hpp"
#include "engine/probe_writer.hpp"
#include "ttiom/engine/kv_policy.hpp"
#include "memory_ledger.hpp"
#include "model/dense/gdn_fuse.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/recipe.hpp"
#include "model/model.hpp"
#include "moe/adapters.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::engine {

namespace {

// Read-only PointSink attached only for Score Windows containing at least one probed position.
class ScoreProbePointSink final : public dense::PointSink {
public:
    ScoreProbePointSink(
        ProbeSink& sink,
        std::int64_t window_start,
        std::size_t window_rows,
        std::span<const std::int64_t> probe_positions,
        std::uint32_t session_block_offset) :
        sink_(sink), session_block_offset_(session_block_offset) {
        targets_.reserve(probe_positions.size());
        const std::int64_t window_end = window_start + static_cast<std::int64_t>(window_rows);
        for (const std::int64_t pos : probe_positions) {
            if (pos < window_start || pos >= window_end) {
                throw std::invalid_argument(
                    "ScoreProbePointSink: position " + std::to_string(pos) + " outside window [" +
                    std::to_string(window_start) + ", " + std::to_string(window_end) + ")");
            }
            targets_.emplace_back(static_cast<std::size_t>(pos - window_start), pos);
        }
    }

    void step_begin(const dense::Step&) override {}
    bool runs_layer(int) const override { return true; }
    void step_end() override {}
    bool preserves_fused_path() const override { return true; }
    bool wants(std::string_view name) const override {
        return name == models::qwen4::kQsaOwnPicks || name == models::qwen4::kQsaOwnScores || name == "router.logits";
    }

    void at_point(std::string_view name, int layer, ttnn::Tensor& t, int rows, const dense::PointMap*) override {
        if (!wants(name)) {
            return;
        }
        const bool is_picks = name == models::qwen4::kQsaOwnPicks;
        const bool is_scores = name == models::qwen4::kQsaOwnScores;
        const auto& shape = t.logical_shape();
        if (rows < 0 || shape.rank() < 2 || std::cmp_greater(rows, shape[-2])) {
            throw std::runtime_error("ScoreProbePointSink: unexpected tensor shape for " + std::string(name));
        }
        const auto valid_rows = static_cast<std::size_t>(rows);
        for (const auto& [row, pos] : targets_) {
            if (row >= valid_rows) {
                throw std::runtime_error("ScoreProbePointSink: target row out of range for " + std::string(name));
            }
        }
        const std::size_t width = shape[-1];
        const auto check_span = [&](std::size_t row, std::size_t vec_size) {
            if (width == 0 || row >= vec_size / width) {
                throw std::runtime_error("ScoreProbePointSink: tensor buffer too small for " + std::string(name));
            }
        };
        if (is_picks) {
            const auto raw = t.to_vector<std::uint32_t>();
            std::vector<std::uint32_t> norm(width);
            for (const auto& [row, pos] : targets_) {
                check_span(row, raw.size());
                detail::normalize_qsa_picks(
                    std::span<const std::uint32_t>(raw).subspan(row * width, width), session_block_offset_, norm);
                sink_.on_qsa_picks(layer, pos, norm);
            }
            return;
        }
        if (is_scores) {
            if (t.dtype() == ttnn::DataType::FLOAT32) {
                const auto vals = t.to_vector<float>();
                for (const auto& [row, pos] : targets_) {
                    check_span(row, vals.size());
                    const auto src = std::span<const float>(vals).subspan(row * width, width);
                    const auto bytes =
                        std::span<const std::byte>(reinterpret_cast<const std::byte*>(src.data()), src.size_bytes());
                    sink_.on_qsa_scores(layer, pos, bytes, ProbeScoreFormat::fp32);
                }
            } else if (t.dtype() == ttnn::DataType::BFLOAT16) {
                const auto vals = t.to_vector<bfloat16>();
                std::vector<std::uint16_t> bits(width);
                for (const auto& [row, pos] : targets_) {
                    check_span(row, vals.size());
                    const auto src = std::span<const bfloat16>(vals).subspan(row * width, width);
                    for (std::size_t c = 0; c < width; ++c) {
                        bits[c] = std::bit_cast<std::uint16_t>(src[c]);
                    }
                    const auto bytes = std::span<const std::byte>(
                        reinterpret_cast<const std::byte*>(bits.data()), bits.size() * sizeof(std::uint16_t));
                    sink_.on_qsa_scores(layer, pos, bytes, ProbeScoreFormat::bf16);
                }
            } else {
                throw std::runtime_error("ScoreProbePointSink: unexpected indexer.own_scores dtype");
            }
            return;
        }
        if (t.dtype() == ttnn::DataType::FLOAT32) {
            const auto vals = t.to_vector<float>();
            for (const auto& [row, pos] : targets_) {
                check_span(row, vals.size());
                sink_.on_router_logits(layer, pos, std::span<const float>(vals).subspan(row * width, width));
            }
        } else if (t.dtype() == ttnn::DataType::BFLOAT16) {
            const auto vals = t.to_vector<bfloat16>();
            std::vector<float> f32(width);
            for (const auto& [row, pos] : targets_) {
                check_span(row, vals.size());
                const auto src = std::span<const bfloat16>(vals).subspan(row * width, width);
                for (std::size_t c = 0; c < width; ++c) {
                    f32[c] = static_cast<float>(src[c]);
                }
                sink_.on_router_logits(layer, pos, f32);
            }
        } else {
            throw std::runtime_error("ScoreProbePointSink: unexpected router.logits dtype");
        }
    }

private:
    ProbeSink& sink_;
    std::uint32_t session_block_offset_;
    std::vector<std::pair<std::size_t, std::int64_t>> targets_;
};

class PointSinkGuard {
public:
    PointSinkGuard(dense::LayerStack& stack, dense::PointSink* sink) : stack_(stack) { stack_.set_point_sink(sink); }
    ~PointSinkGuard() { stack_.set_point_sink(nullptr); }
    PointSinkGuard(const PointSinkGuard&) = delete;
    PointSinkGuard& operator=(const PointSinkGuard&) = delete;

private:
    dense::LayerStack& stack_;
};

void check_probe_parts(std::span<const Part> parts) {
    for (const Part& part : parts) {
        if ((part.probe_sink == nullptr) != part.probe_positions.empty()) {
            throw std::invalid_argument("window: probe_sink and probe_positions must both be set or both empty");
        }
        if (part.probe_sink != nullptr) {
            if (part.kind != PartKind::score) {
                throw std::invalid_argument("window: probing is only supported for score parts");
            }
            if (parts.size() != 1) {
                throw std::invalid_argument("window: probing requires a solo score part");
            }
        }
    }
}

std::string_view device_mode_name(moe::DeviceMode mode) {
    switch (mode) {
        case moe::DeviceMode::bfp4_b: return "bfp4_b";
        case moe::DeviceMode::bfp8_b: return "bfp8_b";
        case moe::DeviceMode::bfp4_native: return "bfp4_native";
    }
    return "?";
}
}  // namespace

DeviceParams device_params(const Config& c) {
    DeviceParams p;
    p.model = c.get_string("model");
    p.drafter = c.get_string("drafter");
    p.spec = static_cast<int>(c.get_int("spec"));
    p.sessions = static_cast<int>(c.get_int("sessions"));
    p.dense.sessions = kv_sets(c);
    p.dense.active_sessions = p.sessions;
    p.dense.context_length = c.get_int("context_length");
    p.dense.chunk_tokens = static_cast<int>(c.get_int("prefill.chunk_tokens"));
    p.dense.fp32 = c.get_string("qwen4.fp32");
    p.dense.kv_format = c.get_string("qwen4.kv_format");
    p.dense.gr_fused = c.get_bool("qwen4.gr.fused");
    p.dense.gr_deferred_norm = c.get_bool("qwen4.gr.deferred_norm");
    p.dense.qsa_fused = c.get_bool("qwen4.qsa.fused");
    p.dense.qsa_score_fp32 = c.get_bool("qwen4.qsa.score_fp32");
    p.dense.qsa_topk_desc = c.get_bool("qwen4.qsa.topk_desc");
    p.dense.router_fused = c.get_bool("qwen4.router.fused");
    p.dense.shared_expert_layout = c.get_string("qwen4.shared_expert.layout");
    p.dense.gdn_fuse = c.get_string("qwen4.gdn_fuse");
    p.dense.engram_fused = c.get_bool("qwen4.engram_fused");
    p.dense.moe_fused_experts = c.get_bool("moe.fused_experts");
    p.dense.drafter_head_vocab = static_cast<int>(c.get_int("qwen4.drafter.head_vocab"));
    p.dense.head_shortlist_rescore = c.get_string("qwen4.head.shortlist_rescore");
    p.dense.dense_stream = c.get_bool("qwen4.dense_stream");
    p.dense.dense_reordered = c.get_bool("qwen4.dense_reordered");
    p.dense.dense_auto_bfp8 = c.get_bool("qwen4.dense_auto_bfp8");
    p.dense.dense_q8_codes = c.get_bool("qwen4.dense_q8_codes");
    p.dense.dense_lossy = c.get_string("qwen4.dense_lossy");
    p.dense.dense_lossy_fidelity = c.get_string("qwen4.dense_lossy_fidelity");
    p.dense.moe_fast_path = c.get_bool("moe.fast_path");
    p.device.device_id = static_cast<int>(c.get_int("device.id"));
    p.device.trace_region_bytes = static_cast<std::size_t>(c.get_int("device.trace_region_mib")) << 20;
    p.device.command_queues = 2;
    p.device.metal_thread_cpus = c.get_cpus("threads.aux_cpus");
    p.step_cpu = static_cast<int>(c.get_int("threads.step_cpu"));
    p.pool.cpus = c.get_cpus("host.cpus");
    p.pool.spin_us = static_cast<int>(c.get_int("host.spin_us"));
    p.engram.decode_readers = static_cast<int>(c.get_int("engram.decode_readers"));
    p.engram.batch_readers = static_cast<int>(c.get_int("engram.batch_readers"));
    p.engram.cpus = c.get_cpus("engram.cpus");
    p.host_cache.lock = c.get_bool("memory.lock_host_variants");
    p.cap_mib = c.memory_cap_mib();
    if (const auto& s = c.value("prefill.stream_slots"); !s.is_string()) {
        p.stream_slots = s.get<int>();
    }
    if (const auto& s = c.value("prefill.sweep_tokens"); !s.is_string()) {
        p.sweep_tokens = s.get<int>();
    }
    p.cache.budget_mib = c.cache_budget_mib();
    p.cache.reserve_mib = static_cast<std::uint64_t>(c.get_int("cache.reserve_mib"));
    p.cache.write_bytes = static_cast<std::size_t>(c.get_int("cache.write_kib")) << 10;
    p.reader.cpus = c.get_cpus("reader.cpus");
    p.reader.depth = reader::parse_depth(c.get_string("reader.depth"));
    p.reader.part_bytes = static_cast<std::uint64_t>(c.get_int("reader.part_kib")) << 10;
    p.reader.replica_dirs = c.get_paths("reader.replica_dirs");
    p.reader.round_robin = c.get_string("reader.replica_choice") == "round_robin";
    p.reader.cards = {p.device.device_id};  // card index 0 is the one card (§ 8.3 decision 21)
    p.reader.calibration_file = c.get_string("reader.calibration_file");
    p.cache.part_bytes = p.reader.part_bytes;
    p.cache.cpus = p.reader.cpus;
    p.host_cache.fill_cpus = p.reader.cpus;
    const auto& engram_depth = c.value("reader.engram_drive_depth");
    p.reader.engram_drive_depth = engram_depth.is_string() ? 0 : engram_depth.get<int>();
    p.placement = c.placement();
    p.placement.profile.learned = placement::learned_profile_path(p.placement, p.model);
    p.profile = {
        .shipped = p.placement.profile.shipped,  // empty: step usage profile checks next to model, else uniform
        .learned = p.placement.profile.learned,
        .read_only = p.placement.profile.read_only,
        .shipped_only = p.placement.profile.shipped_only};
    p.moe.reproducible = c.get_bool("reproducible");
    p.moe.all_cold = p.moe.reproducible && c.get_string("moe.reproducible_tier") == "host";
    p.moe.fast_path = p.dense.moe_fast_path;
    p.moe.overlap = true;
    p.moe.decode_spin_us = static_cast<int>(c.get_int("host.decode_spin_us"));
    p.moe.host_fill = c.get_bool("moe.host_fill");
    p.moe.fused_experts = p.dense.moe_fused_experts;
    const std::string candidates = c.get_string("moe.skip.candidates");
    SkipConfig& skip = p.moe.skip;
    skip.candidates = candidates == "cold"      ? SkipCandidates::cold
                      : candidates == "offline" ? SkipCandidates::offline
                                                : SkipCandidates::off;
    const models::qwen4::ModelConstants& constants = models::qwen4::constants();
    skip.threshold.assign(
        static_cast<std::size_t>(constants.layers), static_cast<float>(c.get_number("moe.skip.threshold")));
    for (const auto& [layer, v] : parse_layer_thresholds(c.get_string("moe.skip.layer_thresholds"), constants.layers)) {
        skip.threshold.at(static_cast<std::size_t>(layer)) = static_cast<float>(v);
    }
    skip.mass_budget = c.get_number("moe.skip.mass_budget");
    skip.min_keep = static_cast<int>(c.get_int("moe.skip.min_keep"));
    skip.renormalize = c.get_bool("moe.skip.renormalize");
    skip.substitute = c.get_bool("moe.skip.substitute");
    // The router sorts to substitute_top only when stand-ins can run (Spec: off computes no alternates);
    // substitute_top counts the k picks among them.
    p.dense.alternates = skip.candidates != SkipCandidates::off && skip.substitute
                             ? static_cast<int>(c.get_int("moe.skip.substitute_top")) - constants.k
                             : 0;
    p.debug = c.get_string("log.level") == "debug";
    p.info_diag = c.get_string("log.level") != "warning";
    p.breakdown = c.get_bool("perf.breakdown");
    p.sync_segments = c.get_bool("perf.sync_segments");
    p.layer_events = c.get_bool("perf.layer_events");
    p.prompt_cache = prompt_cache_wanted(c);
    p.prompt_cache_mib = c.prompt_cache_host_mib();
    if (p.prompt_cache) {
        p.prompt_cache_ssd_dirs = c.prompt_cache_ssd_dirs();
    }
    return p;
}

namespace {

// A GGUF value as text: the scalar, or the array's first n elements "[a, b, c]".
template <class T>
std::string value_text_as(const gguf::Reader& r, const std::string& key, bool array, std::uint64_t n) {
    const auto one = [](const T& v) {
        if constexpr (std::is_same_v<T, std::string>) {
            return v;
        } else if constexpr (std::is_same_v<T, bool>) {
            return std::string(v ? "true" : "false");
        } else if constexpr (std::is_floating_point_v<T>) {
            return std::format("{}", v);
        } else {
            return std::to_string(v);
        }
    };
    if (!array) {
        return one(r.get<T>(key));
    }
    const std::vector<T> values = r.get_array<T>(key);
    std::string out = "[";
    for (std::size_t i = 0; i < std::min<std::size_t>(values.size(), n); ++i) {
        out += (i == 0 ? "" : ", ") + one(values[i]);
    }
    return out + "]";
}

std::string value_text(const gguf::Reader& r, const std::string& key, std::uint64_t n) {
    const gguf::ValueInfo info = *r.value_info(key);
    switch (info.type) {
        case gguf::ValueType::UINT8: return value_text_as<std::uint8_t>(r, key, info.array, n);
        case gguf::ValueType::INT8: return value_text_as<std::int8_t>(r, key, info.array, n);
        case gguf::ValueType::UINT16: return value_text_as<std::uint16_t>(r, key, info.array, n);
        case gguf::ValueType::INT16: return value_text_as<std::int16_t>(r, key, info.array, n);
        case gguf::ValueType::UINT32: return value_text_as<std::uint32_t>(r, key, info.array, n);
        case gguf::ValueType::INT32: return value_text_as<std::int32_t>(r, key, info.array, n);
        case gguf::ValueType::UINT64: return value_text_as<std::uint64_t>(r, key, info.array, n);
        case gguf::ValueType::INT64: return value_text_as<std::int64_t>(r, key, info.array, n);
        case gguf::ValueType::FLOAT32: return value_text_as<float>(r, key, info.array, n);
        case gguf::ValueType::FLOAT64: return value_text_as<double>(r, key, info.array, n);
        case gguf::ValueType::BOOL: return value_text_as<bool>(r, key, info.array, n);
        case gguf::ValueType::STRING: return value_text_as<std::string>(r, key, info.array, n);
        case gguf::ValueType::ARRAY: break;
    }
    return "?";
}

// The vocabulary size: qwen4exp.vocab_size, else the tokenizer's token count; nullopt without either.
std::optional<std::uint64_t> vocab_size(const gguf::Reader& r) {
    if (r.has("qwen4exp.vocab_size")) {
        return r.get<std::uint32_t>("qwen4exp.vocab_size");
    }
    if (const auto info = r.value_info("tokenizer.ggml.tokens"); info && info->array) {
        return info->count;
    }
    return std::nullopt;
}

}  // namespace

void check_drafter_keys(const GgufSet& model, const GgufSet& drafter) {
    const auto differ = [](const std::string& key, const std::string& d, const std::string& m) {
        throw std::runtime_error(key + ": " + d + ", model has " + m);
    };
    const int backbone = model.layers();
    if (const int layer = drafter.drafter_layer().value_or(-1); layer != backbone) {
        differ("Drafter layer", std::to_string(layer), std::to_string(backbone) + " Backbone layers");
    }
    const gguf::Reader& d = drafter.metadata();
    const gguf::Reader& m = model.metadata();
    if (const auto dv = vocab_size(d), mv = vocab_size(m); dv && mv && *dv != *mv) {
        differ("vocabulary size", std::to_string(*dv), std::to_string(*mv));
    }
    static constexpr std::array<std::string_view, 6> kCompared = {
        "qwen4exp.embedding_length",
        "qwen4exp.vocab_size",
        "qwen4exp.attention.",
        "qwen4exp.rope.",
        "qwen4exp.hyper_connection.",
        "qwen4exp.expert_"};
    const auto d_blocks = d.get<std::uint32_t>("qwen4exp.block_count");
    const auto m_blocks = m.get<std::uint32_t>("qwen4exp.block_count");
    for (const std::string& key : d.keys()) {
        const bool compared = std::any_of(kCompared.begin(), kCompared.end(), [&](std::string_view p) {
            return p.back() == '.' || p.back() == '_' ? key.starts_with(p) : key == p;
        });
        if (!compared || !m.has(key)) {
            continue;
        }
        const gguf::ValueInfo di = *d.value_info(key);
        const gguf::ValueInfo mi = *m.value_info(key);
        // A per-layer array (one element per block) is compared over the Backbone's layers.
        const bool per_layer = di.array && mi.array && di.count == d_blocks && mi.count == m_blocks;
        const std::uint64_t n = per_layer ? static_cast<std::uint64_t>(backbone) : std::max(di.count, mi.count);
        const std::string dt = value_text(d, key, n);
        const std::string mt = value_text(m, key, n);
        if (di.type != mi.type || di.array != mi.array || (!per_layer && di.count != mi.count) || dt != mt) {
            differ(key, dt, mt);
        }
    }
}

std::string kv_identity(
    const GgufSet& main,
    moe::DeviceMode mode,
    const GgufSet* drafter,
    bool gr_fused,
    bool gr_deferred_norm,
    bool qsa_fused,
    std::string_view gdn_fuse,
    bool moe_fused_experts,
    std::string_view fp32,
    std::string_view dense_plan,
    bool qsa_score_fp32,
    bool router_fused,
    std::string_view shared_expert_layout,
    bool engram_fused,
    bool qsa_topk_desc) {
    io::AlignedBuffer buf(std::size_t{1} << 20);
    std::vector<std::string> lines;
    lines.reserve(main.shard_count() + 7);
    const auto paths = main.shard_paths();
    for (std::uint32_t s = 0; s < main.shard_count(); ++s) {
        const Checksum fp = checksum(main.reader(s), 0, main.shard_header(s).data_offset(), buf);
        lines.push_back(
            "shard:" + paths[s].filename().string() + ":" + std::to_string(main.reader(s).size()) + ":" + fp.hex());
    }
    std::sort(lines.begin(), lines.end());
    lines.push_back("device_form=" + std::string(device_mode_name(mode)));
    if (drafter != nullptr) {
        if (drafter == &main) {
            lines.push_back("drafter=model");
        } else {
            std::vector<std::string> dlines;
            dlines.reserve(drafter->shard_count());
            const auto dpaths = drafter->shard_paths();
            for (std::uint32_t s = 0; s < drafter->shard_count(); ++s) {
                const Checksum fp = checksum(drafter->reader(s), 0, drafter->shard_header(s).data_offset(), buf);
                dlines.push_back(
                    "drafter:" + dpaths[s].filename().string() + ":" + std::to_string(drafter->reader(s).size()) + ":" +
                    fp.hex());
            }
            std::sort(dlines.begin(), dlines.end());
            lines.insert(lines.end(), dlines.begin(), dlines.end());
        }
    }
    lines.push_back("fp32=" + models::qwen4::Precision::parse(fp32).str());
    lines.push_back(std::string("gr_fused=") + (gr_fused ? "1" : "0"));
    lines.push_back(std::string("gr_deferred_norm=") + (gr_deferred_norm ? "1" : "0"));
    lines.push_back(std::string("qsa_fused=") + (qsa_fused ? "1" : "0"));
    lines.push_back(std::string("qsa_score_fp32=") + (qsa_score_fp32 ? "1" : "0"));
    if (qsa_topk_desc) {
        lines.push_back("qsa_topk_desc=1");
    }
    if (const std::string non_exact = models::qwen4::GdnFuse::parse(gdn_fuse).non_exact_str(); !non_exact.empty()) {
        lines.push_back("gdn_fuse=" + non_exact);
    }
    lines.push_back(std::string("router_fused=") + (router_fused ? "1" : "0"));
    lines.push_back("shared_expert_layout=" + std::string(shared_expert_layout.empty() ? "off" : shared_expert_layout));
    lines.push_back(std::string("engram_fused=") + (engram_fused ? "1" : "0"));
    lines.push_back(std::string("moe_fused_experts=") + (moe_fused_experts ? "1" : "0"));
    if (!dense_plan.empty()) {
        lines.push_back("dense_plan=" + std::string(dense_plan));
    }
    auto append_card_identity = [&](const GgufSet& s, std::string_view prefix) {
        if (!s.is_card_file() || s.card_metadata() == nullptr) {
            return;
        }
        const CardMetadata& cm = *s.card_metadata();
        lines.push_back(std::string(prefix) + "card_profile_sha256=" + cm.profile.profile_sha256);
        const std::string hess =
            (cm.source.gptq.enabled && cm.source.gptq.hessian_sha256) ? *cm.source.gptq.hessian_sha256 : "none";
        lines.push_back(std::string(prefix) + "card_hessian_sha256=" + hess);
    };
    append_card_identity(main, "");
    if (drafter != nullptr && drafter != &main) {
        append_card_identity(*drafter, "drafter_");
    }
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) {
            out += '\n';
        }
        out += lines[i];
    }
    return out;
}

int resolve_stream_slots(std::optional<int> explicit_slots, int lanes, int workers) {
    return explicit_slots ? *explicit_slots : std::max(2, lanes + workers);
}

LedgerInputs ledger_inputs(
    const DeviceParams& p,
    std::uint64_t cap,
    CapSource source,
    const GgufSet& main,
    const host::HostForm& form,
    const reader::Reader& reader) {
    const int layers = main.layers(), experts = main.experts();
    std::vector<std::uint64_t> slot_bytes;
    slot_bytes.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            slot_bytes.push_back(form.slot_bytes(l, e));
        }
    }
    const reader::Pack pack = reader::file_pack(form.locate(0, 0).file);
    const int lanes = reader.lanes(pack), workers = static_cast<int>(p.pool.cpus.size());
    const int floor = std::max(lanes + workers, resolve_stream_slots(p.stream_slots, lanes, workers));
    LedgerModel model_ledger = models::qwen4::ledger();
    if (p.dense.head_shortlist_rescore != "off") {
        // § 6C keeps a host BF16 [vocab, hidden] copy of lm_head.weight for CPU FP32 rescoring (~970 MiB).
        const auto args = models::qwen4::Qwen4Args::from_gguf(main);
        model_ledger.fixed_buffers += static_cast<std::uint64_t>(args.vocab_size) *
                                      static_cast<std::uint64_t>(args.hidden_size) * sizeof(std::uint16_t);
    }
    return LedgerInputs{
        .cap = cap,
        .cap_source = source,
        .sessions = p.dense.sessions,
        .context_length = p.dense.context_length,
        .chunk_tokens = p.dense.chunk_tokens,
        .promotion_staging_bytes = ExpertCache::staging_bytes(p.cache),
        .layers = static_cast<std::uint16_t>(layers),
        .experts = static_cast<std::uint16_t>(experts),
        .model = model_ledger,
        .slot_bytes = std::move(slot_bytes),
        .host_form_scratch = form.scratch_bytes(p.dense.chunk_tokens),
        .sweep_row_scratch = form.sweep_row_scratch(),
        .reserve_floor = static_cast<std::uint32_t>(floor),
        .copies_feed_promotions = form.copies_feed_promotions()};
}

namespace {
// f() inside step host_form: its errors as DeviceError "host_form: …" (host:: and Model messages carry no step name).
template <typename F>
auto at_host_form(F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        throw DeviceError(std::string("host_form: ") + e.what());
    }
}
}  // namespace

std::unique_ptr<host::HostForm> open_host_form(const GgufSet& main, const moe::MoeShape& shape) {
    return at_host_form([&] { return host::make_host_form(main, shape); });
}

bool sweeps_run(const DeviceParams& p) { return !(p.moe.reproducible && p.sessions > 1); }

dense::RowSample dense_row_sample(const SampleRow& r, int row, std::vector<dense::TokenCount>& store) {
    // The two TokenCount types are kept apart, as the two Sampling types.
    store.clear();
    for (const TokenCount& c : r.penalties.counts) {
        store.push_back({.id = c.id, .count = c.count});
    }
    const Sampling& s = r.sampling;
    return {
        .row = row,
        .sampling = {.temperature = s.temperature, .top_p = s.top_p, .top_k = s.top_k, .seed = s.seed},
        .index = static_cast<std::int64_t>(r.step),
        .allowed = r.allowed,
        .penalties = {.presence = r.penalties.presence, .frequency = r.penalties.frequency, .counts = store}};
}

std::optional<std::string> slot_floor_failure(
    const std::optional<std::uint64_t>& budget_mib,
    int sessions,
    int extra_sets,
    std::int64_t context_length,
    double kv_mib,
    std::span<const std::uint32_t> slots_per_layer) {
    if (budget_mib || slots_per_layer.empty()) {
        return std::nullopt;
    }
    const auto smallest = std::min_element(slots_per_layer.begin(), slots_per_layer.end());
    if (*smallest >= kSlotFloorPerLayer) {
        return std::nullopt;
    }
    std::uint64_t total = 0;
    for (const std::uint32_t n : slots_per_layer) {
        total += n;
    }
    const std::string sets = extra_sets == 0
                                 ? "sessions=" + std::to_string(sessions)
                                 : "sessions=" + std::to_string(sessions) +
                                       " + prompt_cache.device.sessions=" + std::to_string(extra_sets) + " KV sets";
    return "cache: " + sets + " × context_length=" + std::to_string(context_length) + " take " +
           std::to_string(std::llround(kv_mib)) + " MiB of KV and leave " + std::to_string(total) +
           " Expert Cache slots (" + std::to_string(*smallest) + " in layer " +
           std::to_string(smallest - slots_per_layer.begin()) + "), below the floor of " +
           std::to_string(kSlotFloorPerLayer) + " in every layer (" +
           std::to_string(kSlotFloorPerLayer * slots_per_layer.size()) + "); lower sessions" +
           (extra_sets == 0 ? "" : ", prompt_cache.device.sessions") + " or context_length";
}

std::unique_ptr<host::ThreadPool> make_cold_pool(const host::ThreadPoolOptions& options) {
    const dense::detail::ScopedCallerCpus caller(options.cpus);
    return std::make_unique<host::ThreadPool>(options);
}

namespace {

constexpr std::size_t kStepRows = 32;

// DRAM allocated on the device: interleaved buffers spread evenly over the banks.
std::uint64_t dram_bytes(ttnn::MeshDevice& device) {
    using tt::tt_metal::BufferType;
    const auto& allocator = device.allocator();
    return std::uint64_t{allocator->get_num_banks(BufferType::DRAM)} *
           allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
}

// Runs one startup step; any exception becomes DeviceError("<step>: <what>").
template <class F>
auto at_step(std::string_view step, F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        throw DeviceError(std::string(step) + ": " + e.what());
    }
}

}  // namespace

nlohmann::json reader_diag(
    const reader::Reader& r,
    const reader::Replicas& replicas,
    bool round_robin,
    std::span<const std::filesystem::path> cache_dirs) {
    nlohmann::json drives = nlohmann::json::array();
    const std::span<const placement::Drive> all = r.all_drives();
    for (int d = 0; d < static_cast<int>(all.size()); ++d) {
        nlohmann::json packs = nlohmann::json::array();
        nlohmann::json copies = nlohmann::json::array();
        if (r.holds(d, reader::Pack::coded)) {
            packs.push_back("coded");
        }
        for (const reader::Copy& c : replicas.copies(reader::Pack::coded)) {
            if (c.disk == r.disk(d)) {
                copies.push_back({{"pack", "coded"}, {"path", c.path.string()}});
            }
        }
        nlohmann::json cache = nlohmann::json::array();
        for (std::size_t k = 0; k < cache_dirs.size(); ++k) {
            if (r.cache_drive(k) == d) {
                cache.push_back(cache_dirs[k].string());
            }
        }
        const double rate = r.calibrated_rate_bps(d);
        drives.push_back(
            {{"disk", r.disk(d)},
             {"model", r.model(d).empty() ? nlohmann::json(nullptr) : nlohmann::json(r.model(d))},
             {"depth", all[static_cast<std::size_t>(d)].depth},
             {"rate_bps", rate > 0 ? nlohmann::json(rate) : nlohmann::json(nullptr)},
             {"card_links", all[static_cast<std::size_t>(d)].card_links},
             {"packs", std::move(packs)},
             {"engram", r.engram_drive() == d},
             {"copies", std::move(copies)},
             {"cache", std::move(cache)}});
    }
    return {{"reader", {{"choice", round_robin ? "round_robin" : "expected"}, {"drives", std::move(drives)}}}};
}

std::unique_ptr<placement::UsageProfile> open_usage_profile(
    placement::ProfileOptions opts,
    const GgufSet& main,
    const moe::MoeShape& shape,
    const std::function<void(const nlohmann::json&)>& on_diag) {
    return at_step("usage profile", [&] {
        opts.layers = static_cast<std::uint16_t>(main.layers());
        opts.experts = static_cast<std::uint16_t>(main.experts());
        opts.k = static_cast<std::uint32_t>(shape.k);
        opts.drafter_layers = static_cast<std::uint16_t>(shape.drafter_layers);
        // placement.profile.shipped empty: optional <dir-of-model>/usage-profile.shipped, else uniform heat.
        if (opts.shipped.empty()) {
            const std::filesystem::path candidate = main.shard_paths()[0].parent_path() / "usage-profile.shipped";
            std::error_code ec;
            if (std::filesystem::exists(candidate, ec)) {
                opts.shipped = candidate;
            } else if (on_diag) {
                on_diag({{"usage_profile", {{"shipped", "uniform"}, {"missing", candidate.string()}}}});
            }
        }
        auto profile = std::make_unique<placement::UsageProfile>(placement::UsageProfile::load(opts));
        // The file's k counts its picks; Placement weighs them as the Model's k per token, so they must agree.
        if (profile->k() != static_cast<std::uint32_t>(shape.k)) {
            throw std::runtime_error(
                opts.shipped.string() + ": k " + std::to_string(profile->k()) + ", but the Model routes " +
                std::to_string(shape.k) + " experts per token");
        }
        return profile;
    });
}

namespace {

class DeviceBackend final : public Backend {
public:
    // The Config only for the Model's KV factories at open; the rest through device_params.
    DeviceBackend(const Config& config, Notices& notices) :
        p_(device_params(config)),
        notices_(notices),
        breakdown_(perf::Breakdown::Options{
            .timed = p_.breakdown,
            .sync_segments = p_.sync_segments,
            .layer_events = p_.layer_events,
            .layers = models::qwen4::constants().layers}) {
        p_.dense.breakdown = &breakdown_;
        p_.engram.breakdown = &breakdown_;
        p_.moe.breakdown = &breakdown_;
        try {
            open(config);
        } catch (...) {
            close();  // in the shutdown order, not the members' reverse order
            throw;
        }
    }
    ~DeviceBackend() override { close(); }
    DeviceBackend(const DeviceBackend&) = delete;
    DeviceBackend& operator=(const DeviceBackend&) = delete;

    ModelInfo info() const override { return info_; }
    const Codec& codec() const override { return *codec_; }

    void load_initial_experts(bool wait) override {
        loads_started_ = true;
        moe_->load_initial_experts(wait, [this](const InitialLoadReport& r) {
            notices_.cache_loaded(r.ms, r.experts, r.failed);
            if (p_.info_diag && !closing_.load(std::memory_order_acquire)) {
                notices_.diag(device_memory_diag());
            }
            loads_reported_.store(true, std::memory_order_release);
        });
    }

    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;

    void reset(std::int32_t session) override {
        check_session(session);
        reset_host(session);
        stack_->reset(session);
        if (engram_) {
            engram_->reset(session);  // at sessions = 1 what start_pos 0 does anyway
        }
        reach_->reset(session);
        written_[static_cast<std::size_t>(session)] = false;
    }

    std::int64_t position(std::int32_t session) const override {
        check_session(session);
        return stack_->position(session);
    }

    void prefill(std::int32_t session, std::span<const std::int32_t> ids) override {
        check_session(session);
        check_feed(session, ids, "prefill");
        check_written(session, "prefill");
        check_uncommitted(session, "prefill");
        if (ids.size() > static_cast<std::size_t>(dense::sweep_rows(p_.dense))) {
            throw std::invalid_argument(
                "prefill: a chunk of " + std::to_string(ids.size()) + " ids, more than prefill.sweep_tokens " +
                std::to_string(dense::sweep_rows(p_.dense)));
        }
        if (!rows_) {
            stack_->run(dense::Step{
                .mode = dense::Mode::Prefill,
                .tokens = ids,
                .start_pos = stack_->position(),
                .logits = dense::Logits::None});
            reach_->fed(session, static_cast<std::int64_t>(ids.size()));
            return;
        }
        const std::int64_t start = stack_->position(session);
        const std::size_t n = ids.size();
        for (std::size_t i = 0; i < n; ++i) {
            row_sessions_[i] = session;
            row_positions_[i] = start + static_cast<std::int64_t>(i);
            row_modes_[i] = dense::Mode::Prefill;
        }
        stack_->run(dense::Step{
            .mode = dense::Mode::Prefill,
            .tokens = ids,
            .start_pos = start,
            .logits = dense::Logits::None,
            .sessions = std::span<const std::int32_t>(row_sessions_).first(n),
            .positions = std::span<const std::int64_t>(row_positions_).first(n),
            .modes = std::span<const dense::Mode>(row_modes_).first(n)});
        reach_->fed(session, static_cast<std::int64_t>(n));
        ++step_seq_;
        last_step_is_chunk_ = true;
        last_row_.fill(-1);
        const auto u = static_cast<std::size_t>(session);
        last_row_[u] = static_cast<int>(n) - 1;
        if (draft_length_ > 0) {
            fed_step_seq_[u] = step_seq_;
            fed_first_row_[u] = -1;
            fed_rows_[u] = 1;
            fed_successors_[u].clear();
        }
    }

    // Also on a cancel: MoeStep counts the prompt's rows until it (DEVICE plan decision 2). MoeStep::end_prompt
    // drains pending Fast-path picks and their owed Swap Tick before the prefill tick.
    void end_prompt(std::int32_t session, bool /*completed*/, std::int64_t /*prompt_tokens*/) override {
        check_session(session);
        check_uncommitted(session, "end_prompt");
        moe_->end_prompt(session);
    }

    void window(std::span<const Part> parts) override {
        if (rows_) {
            window_rows(parts);
            return;
        }
        // One session: SCHEDULER sends one decode or score part (prompts go in chunks), v1's step.
        if (parts.size() != 1 || parts[0].kind == PartKind::prompt) {
            throw std::invalid_argument("window: one decode or score part at sessions = 1");
        }
        const Part& part = parts[0];
        check_session(part.session);
        const std::span<const std::int32_t> ids = part.ids;
        const std::span<float> logits = part.logits;
        check_part(part);
        check_probe_parts(parts);
        check_written(part.session, "window");
        if (part.kind == PartKind::decode) {
            stack_->run(dense::Step{
                .mode = dense::Mode::Decode,
                .tokens = ids,
                .start_pos = stack_->position(),
                .logits = dense::Logits::None,
                .head_logits = part.head_logits});
            reach_->fed(part.session, static_cast<std::int64_t>(ids.size()));
            return;
        }
        const std::int64_t start = stack_->position();
        std::optional<ScoreProbePointSink> probe_sink;
        std::optional<PointSinkGuard> guard;
        if (part.probe_sink != nullptr) {
            probe_sink.emplace(
                *part.probe_sink,
                start,
                ids.size(),
                part.probe_positions,
                static_cast<std::uint32_t>(part.session) * stack_->qsa_block_stride());
            guard.emplace(*stack_, &*probe_sink);
        }
        const dense::Step step{
            .mode = dense::Mode::Score, .tokens = ids, .start_pos = start, .logits = dense::Logits::All};
        stack_->run(step);
        guard.reset();
        reach_->fed(part.session, static_cast<std::int64_t>(ids.size()));
        const std::span<const float> rows = stack_->logits();
        check_read_back(rows.size(), logits.size());
        std::copy(rows.begin(), rows.end(), logits.begin());
    }

    void read_gdn_state(std::int32_t session, ProbeSink& sink) override {
        check_session(session);
        check_written(session, "read_gdn_state");
        check_uncommitted(session, "read_gdn_state");
        stack_->read_gdn_state(session, [&](int layer, std::span<const float> rec, std::span<const float> conv) {
            sink.on_gdn(layer, rec, conv);
        });
    }

    // Every entry through dense_row_sample: the draw's key is (seed, SampleRow::step).
    void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) override {
        if (rows.size() != out.size()) {
            throw std::invalid_argument(
                "sample: " + std::to_string(out.size()) + " outputs for " + std::to_string(rows.size()) + " rows");
        }
        if (!rows_) {
            if (rows.size() != 1) {
                throw std::invalid_argument("sample: one row at sessions = 1");
            }
            check_session(rows[0].session);
            check_written(rows[0].session, "sample");
            const dense::RowSample e = dense_row_sample(rows[0], 0, sample_counts_[0]);
            out[0] = stack_->sample(e.sampling, e.index, e.allowed, e.penalties);
            return;
        }
        if (rows.empty() || rows.size() > samples_.size()) {
            throw std::invalid_argument("sample: " + std::to_string(rows.size()) + " rows, 1 to 32");
        }
        std::uint32_t seen = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::int32_t s = rows[i].session;
            check_session(s);
            if ((seen >> s & 1U) != 0) {
                throw std::invalid_argument("sample: two rows of session " + std::to_string(s));
            }
            seen |= 1U << s;
            check_written(s, "sample");
            check_uncommitted(s, "sample");
            const int row = last_row_[static_cast<std::size_t>(s)];
            if (row < 0) {
                throw std::logic_error("sample: session " + std::to_string(s) + " has no row in the last step");
            }
            samples_[i] = dense_row_sample(rows[i], row, sample_counts_[i]);
        }
        const std::vector<std::int32_t> ids =
            stack_->sample(std::span<const dense::RowSample>(samples_).first(rows.size()));
        std::copy(ids.begin(), ids.end(), out.begin());
    }

    void verify(std::span<const VerifyRow> rows, std::span<Verdict> out) override {
        if (draft_length_ == 0) {
            throw std::logic_error("DeviceBackend::verify: speculation is off");
        }
        if (out.size() != rows.size()) {
            throw std::invalid_argument(
                "DeviceBackend::verify: " + std::to_string(out.size()) + " verdicts for " +
                std::to_string(rows.size()) + " rows");
        }
        const std::size_t words = (static_cast<std::size_t>(logit_columns_) + 63) / 64;
        std::uint32_t seen = 0;
        for (const VerifyRow& r : rows) {
            check_session(r.session);
            if ((seen >> r.session & 1U) != 0) {
                throw std::invalid_argument("DeviceBackend::verify: two rows of session " + std::to_string(r.session));
            }
            seen |= 1U << r.session;
            check_written(r.session, "verify");
            const auto u = static_cast<std::size_t>(r.session);
            if (!verify_pending_[u] || verified_[u]) {
                throw std::logic_error(
                    "DeviceBackend::verify: session " + std::to_string(r.session) + " has no unverified window");
            }
            const std::size_t n = verify_ids_[u].size();
            if (r.drafts.size() != n - 1 || !std::equal(r.drafts.begin(), r.drafts.end(), verify_ids_[u].begin() + 1)) {
                throw std::invalid_argument("DeviceBackend::verify: drafts do not match the verify window");
            }
            if (!r.allowed.empty() && r.allowed.size() != n * words) {
                throw std::invalid_argument(
                    "DeviceBackend::verify: " + std::to_string(r.allowed.size()) + " mask words, not " +
                    std::to_string(n * words));
            }
            if (!r.penalties.empty() && r.penalties.size() != n) {
                throw std::invalid_argument(
                    "DeviceBackend::verify: " + std::to_string(r.penalties.size()) + " penalties, not " +
                    std::to_string(n));
            }
        }
        if (rows.empty()) {
            return;
        }
        const perf::TopScope scope(
            &breakdown_, perf::Part::verify, perf::part_bit(perf::Part::sync) | perf::part_bit(perf::Part::sampling));
        const auto is_unconstrained_greedy = [](const VerifyRow& r) {
            if (r.sampling.temperature != 0.0f || !r.allowed.empty()) {
                return false;
            }
            for (const Penalties& p : r.penalties) {
                if (p.presence != 0.0f || p.frequency != 0.0f) {
                    return false;
                }
            }
            return true;
        };
        std::vector<std::size_t> greedy_idx;
        std::vector<dense::RowSample> greedy_entries;
        for (std::size_t idx = 0; idx < rows.size(); ++idx) {
            const VerifyRow& r = rows[idx];
            if (!is_unconstrained_greedy(r)) {
                continue;
            }
            greedy_idx.push_back(idx);
            const auto u = static_cast<std::size_t>(r.session);
            const std::size_t n = r.drafts.size() + 1;
            for (std::size_t i = 0; i < n; ++i) {
                greedy_entries.push_back(dense::RowSample{
                    .row = verify_first_row_[u] + static_cast<int>(i),
                    .sampling = {.temperature = 0.0f},
                    .index = static_cast<std::int64_t>(r.step + static_cast<std::uint64_t>(i))});
            }
        }
        if (!greedy_entries.empty()) {
            const std::vector<std::int32_t> ids = stack_->sample(greedy_entries);
            std::size_t at = 0;
            for (const std::size_t idx : greedy_idx) {
                const VerifyRow& r = rows[idx];
                const auto u = static_cast<std::size_t>(r.session);
                const detail::Acceptance acc =
                    detail::accept(r.drafts, [&](int i) { return ids[at + static_cast<std::size_t>(i)]; });
                at += r.drafts.size() + 1;
                verified_[u] = true;
                verify_accepted_[u] = acc.accepted;
                out[idx] = {.accepted = acc.accepted, .next = acc.next};
            }
        }
        for (std::size_t idx = 0; idx < rows.size(); ++idx) {
            const VerifyRow& r = rows[idx];
            if (is_unconstrained_greedy(r)) {
                continue;
            }
            const auto u = static_cast<std::size_t>(r.session);
            const detail::Acceptance acc = detail::accept(r.drafts, [&](int i) -> std::int32_t {
                const auto ui = static_cast<std::size_t>(i);
                const SampleRow sr{
                    .session = r.session,
                    .sampling = r.sampling,
                    .step = r.step + static_cast<std::uint64_t>(i),
                    .allowed =
                        r.allowed.empty() ? std::span<const std::uint64_t>{} : r.allowed.subspan(ui * words, words),
                    .penalties = r.penalties.empty() ? Penalties{} : r.penalties[ui]};
                const dense::RowSample e = dense_row_sample(sr, verify_first_row_[u] + i, sample_counts_[0]);
                return stack_->sample(std::span<const dense::RowSample>(&e, 1))[0];
            });
            verified_[u] = true;
            verify_accepted_[u] = acc.accepted;
            out[idx] = {.accepted = acc.accepted, .next = acc.next};
        }
    }

    void commit(std::int32_t session, std::int32_t rows) override {
        if (draft_length_ == 0) {
            throw std::logic_error("DeviceBackend::commit: speculation is off");
        }
        check_session(session);
        check_written(session, "commit");
        const auto u = static_cast<std::size_t>(session);
        if (!verify_pending_[u] || !verified_[u]) {
            throw std::logic_error(
                "DeviceBackend::commit: session " + std::to_string(session) + " has no verified window to commit");
        }
        if (rows < 1 || rows > verify_accepted_[u] + 1) {
            throw std::invalid_argument(
                "DeviceBackend::commit: " + std::to_string(rows) + " rows outside 1.." +
                std::to_string(verify_accepted_[u] + 1));
        }
        const perf::TopScope scope(&breakdown_, perf::Part::verify, 0);
        stack_->commit(session, rows);
        reach_->fed(session, rows);
        stack_->keep_pending(session, verify_first_row_[u] + rows - 1);
        verify_pending_[u] = false;
        verified_[u] = false;
        fed_step_seq_[u] = step_seq_;
        fed_first_row_[u] = verify_first_row_[u];
        fed_rows_[u] = rows;
        fed_successors_[u].assign(verify_ids_[u].begin() + 1, verify_ids_[u].begin() + rows);
    }

    void draft(std::span<const DraftWant> wants, std::span<std::int32_t> out) override {
        if (draft_length_ == 0) {
            throw std::logic_error("DeviceBackend::draft: speculation is off");
        }
        std::uint32_t seen = 0;
        std::size_t total = 0;
        for (const DraftWant& w : wants) {
            check_session(w.session);
            if ((seen >> w.session & 1U) != 0) {
                throw std::invalid_argument("DeviceBackend::draft: two wants of session " + std::to_string(w.session));
            }
            seen |= 1U << w.session;
            check_written(w.session, "draft");
            check_uncommitted(w.session, "draft");
            if (w.count < 0 || w.count > draft_length_) {
                throw std::invalid_argument(
                    "DeviceBackend::draft: count " + std::to_string(w.count) + " outside 0.." +
                    std::to_string(draft_length_));
            }
            if (w.next < 0 || w.next >= logit_columns_) {
                throw std::invalid_argument(
                    "DeviceBackend::draft: next id " + std::to_string(w.next) + " outside vocabulary " +
                    std::to_string(logit_columns_));
            }
            total += static_cast<std::size_t>(w.count);
        }
        if (out.size() != total) {
            throw std::invalid_argument(
                "DeviceBackend::draft: " + std::to_string(out.size()) + " outputs for " + std::to_string(total) +
                " drafts");
        }
        if (wants.empty()) {
            return;
        }
        const perf::TopScope scope(&breakdown_, perf::Part::drafter, 0);
        std::vector<std::int32_t> next_tokens_buf;
        std::vector<std::size_t> offsets(wants.size());
        std::vector<int> counts(wants.size());
        std::vector<bool> from_pending(wants.size());
        for (std::size_t i = 0; i < wants.size(); ++i) {
            const DraftWant& w = wants[i];
            const auto u = static_cast<std::size_t>(w.session);
            const bool in_streams = !last_step_is_chunk_ && fed_step_seq_[u] == step_seq_ && fed_rows_[u] > 0;
            from_pending[i] = !in_streams;
            offsets[i] = next_tokens_buf.size();
            if (in_streams) {
                next_tokens_buf.insert(next_tokens_buf.end(), fed_successors_[u].begin(), fed_successors_[u].end());
                next_tokens_buf.push_back(w.next);
                counts[i] = fed_rows_[u];
            } else {
                next_tokens_buf.push_back(w.next);
                counts[i] = 1;
            }
        }
        std::vector<dense::CatchUp> catch_ups;
        catch_ups.reserve(wants.size());
        std::vector<int> draft_sessions;
        int max_k = 0;
        for (std::size_t i = 0; i < wants.size(); ++i) {
            const DraftWant& w = wants[i];
            const auto u = static_cast<std::size_t>(w.session);
            catch_ups.push_back(dense::CatchUp{
                .session = w.session,
                .first_row = from_pending[i] ? 0 : fed_first_row_[u],
                .rows = counts[i],
                .next_tokens = std::span<const std::int32_t>(next_tokens_buf)
                                   .subspan(offsets[i], static_cast<std::size_t>(counts[i])),
                .draft = w.count > 0,
                .from_pending = from_pending[i]});
            if (w.count > 0) {
                draft_sessions.push_back(w.session);
                max_k = std::max(max_k, static_cast<int>(w.count));
            }
        }
        stack_->drafter().catch_up(catch_ups);
        if (!draft_sessions.empty()) {
            std::vector<std::int32_t> buf(draft_sessions.size() * static_cast<std::size_t>(max_k));
            stack_->drafter().draft(draft_sessions, max_k, buf);
            std::size_t at = 0;
            std::size_t di = 0;
            for (const DraftWant& w : wants) {
                if (w.count > 0) {
                    const std::size_t base = di * static_cast<std::size_t>(max_k);
                    std::copy_n(
                        buf.begin() + static_cast<std::ptrdiff_t>(base),
                        w.count,
                        out.begin() + static_cast<std::ptrdiff_t>(at));
                    at += static_cast<std::size_t>(w.count);
                    ++di;
                }
            }
        }
        for (const DraftWant& w : wants) {
            const auto u = static_cast<std::size_t>(w.session);
            fed_step_seq_[u] = 0;
            fed_rows_[u] = 0;
            fed_successors_[u].clear();
        }
    }

    Picks session_picks(std::int32_t session) const override {
        check_session(session);
        // MoeStep::counters(session) internally consumes pending Fast-path picks (without a Swap Tick).
        const MoeCounters m = moe_->counters(session);
        return {
            .routed_picks = m.routed_picks,
            .hot_picks = m.hot_picks,
            .host_picks = m.host_picks,
            .offline_picks = m.offline_picks,
            .skipped_picks = m.skipped_picks,
            .substituted_picks = m.substituted_picks,
            .stall_ms = m.stall_ms};
    }

    Counters counters() const override {
        // MoeStep::counters() internally consumes pending Fast-path picks (without a Swap Tick).
        const MoeCounters m = moe_->counters();
        const ExpertCacheStats c = moe_->cache().stats();
        const reader::ReaderStats r = reader_->stats();
        const auto bytes = [&r](reader::ByteClass k) { return r.bytes.at(static_cast<std::size_t>(k)); };
        std::vector<DriveCounters> drives;
        for (std::size_t d = 0; d < r.drive_bytes.size(); ++d) {
            const auto& b = r.drive_bytes[d];
            drives.push_back(
                {.disk = reader_->disk(static_cast<int>(d)),
                 .demand = b[static_cast<std::size_t>(reader::ByteClass::demand)],
                 .promotion = b[static_cast<std::size_t>(reader::ByteClass::promotion)],
                 .prefetch = b[static_cast<std::size_t>(reader::ByteClass::prefetch)],
                 .fill = b[static_cast<std::size_t>(reader::ByteClass::fill)],
                 .cache = b[static_cast<std::size_t>(reader::ByteClass::cache)],
                 .rate_bps = r.drive_rate_bps.at(d)});
        }
        return {
            .routed_picks = m.routed_picks,
            .hot_picks = m.hot_picks,
            .promotions = c.done,
            .promotion_failures = c.failed,
            .evictions = c.evictions,
            .host_picks = m.host_picks,
            .offline_picks = m.offline_picks,
            .ssd_demand_bytes = bytes(reader::ByteClass::demand),
            .ssd_promotion_bytes = bytes(reader::ByteClass::promotion),
            .ssd_prefetch_bytes = bytes(reader::ByteClass::prefetch),
            .ssd_fill_bytes = bytes(reader::ByteClass::fill),
            .ssd_cache_bytes = bytes(reader::ByteClass::cache),
            .promotions_from_host = c.from_host,
            .promotion_bytes = c.bytes,
            .promotion_upload_ms = c.upload_ms,
            .skipped_picks = m.skipped_picks,
            .substituted_picks = m.substituted_picks,
            .drives = std::move(drives)};
    }

    const KvPolicy* kv_policy() const override { return kv_policy_ ? &*kv_policy_ : nullptr; }

    std::int64_t point_reach(std::int32_t s) const override {
        check_session(s);
        return reach_->point_reach(s);
    }

    void read_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<std::byte> out) override {
        check_session(s);
        check_rows("read_rows", first, end, stack_->position(s), out.size());
        check_written(s, "read_rows");
        check_uncommitted(s, "read_rows");
        stack_->read_rows(s, first, end, out);
    }

    void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override {
        check_session(s);
        check_rows("write_rows", first, end, p_.dense.context_length, in.size());
        check_uncommitted(s, "write_rows");
        stack_->write_rows(s, first, end, in);
        written_[static_cast<std::size_t>(s)] = true;
    }

    void read_point(std::int32_t s, std::int64_t R, std::span<std::byte> out) override {
        check_session(s);
        const std::uint32_t source = reach_->source(s, R);
        const std::size_t want = kv_policy_->point_bytes(R);
        if (out.size() != want) {
            throw std::invalid_argument(
                "DeviceBackend::read_point: " + std::to_string(out.size()) + " bytes, not " + std::to_string(want));
        }
        check_written(s, "read_point");
        check_uncommitted(s, "read_point");
        stack_->read_point(s, R, out, source);
    }

    // docs/architecture.md § 8.1.7 Restore: every check before any change; EngramStage::seed first among the effects,
    // as the only one that can throw (std::out_of_range), then the Epic's steps 1, 2 and 4.
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        check_session(s);
        check_uncommitted(s, "restore");
        if (R < 0 || R >= p_.dense.context_length) {
            throw std::invalid_argument(
                "DeviceBackend::restore: R " + std::to_string(R) + " outside [0, " +
                std::to_string(p_.dense.context_length) + ")");
        }
        if (static_cast<std::int64_t>(tail.size()) != std::min<std::int64_t>(info_.restore_ids, R)) {
            throw std::invalid_argument(
                "DeviceBackend::restore: " + std::to_string(tail.size()) + " tail ids at R " + std::to_string(R));
        }
        if (!point.empty() && point.size() != kv_policy_->point_bytes(R)) {
            throw std::invalid_argument(
                "DeviceBackend::restore: a point of " + std::to_string(point.size()) + " bytes, not " +
                std::to_string(kv_policy_->point_bytes(R)));
        }
        const std::uint32_t source = point.empty() && R != 0 ? reach_->source(s, R) : 0;
        ++step_seq_;
        last_row_.fill(-1);  // a restore ends the last step for every Session (backend.hpp)
        if (R == 0) {
            reset(s);
            return;
        }
        if (engram_) {
            engram_->seed(s, R, tail);
        }
        reset_host(s);
        stack_->restore(s, R, point, source);
        reach_->restored(s, R, !point.empty());
        written_[static_cast<std::size_t>(s)] = false;
    }

    bool save_profile() override {
        // Consume any pending Fast-path picks (and run their owed Swap Tick) before flushing the trace and saving.
        moe_->drain_pending();
        if (trace_) {
            trace_->flush();
        }
        return profile_->save();
    }

    perf::Totals breakdown() const override { return breakdown_.totals(); }
    std::vector<perf::SegmentTimes> take_segments() override { return breakdown_.take_segments(); }
    reader::Reader* reader() override { return reader_.get(); }
    bool has_drafter() const override { return drafter_ != nullptr; }

private:
    // Spec § Startup, steps 2-9 (PROCESS pinned this thread, step 1); docs/engine.md § Startup gives the order.
    void open(const Config& config) {
        main_ = at_step("model", [&] { return GgufSet(p_.model); });
        // Strict pre-allocation Card File validation (before opening the device or allocating any DRAM).
        if (main_->is_card_file()) {
            validate_card_file(*main_, CardRuntimeInfo{}, detail::build_info().ttiom_commit);
        }
        // The Drafter (MTP-LOAD): --drafter's Drafter layer, else --model's, else none.
        at_step("drafter", [&] {
            if (!p_.drafter.empty()) {
                drafter_set_.emplace(p_.drafter, GgufSet::Contents::drafter);
                check_drafter_keys(*main_, *drafter_set_);
                drafter_ = &*drafter_set_;
            } else if (main_->drafter_layer()) {
                drafter_ = &*main_;
            }
        });
        if (drafter_set_ && drafter_set_->is_card_file()) {
            validate_card_file(*drafter_set_, CardRuntimeInfo{}, detail::build_info().ttiom_commit);
        }
        if (p_.spec > 0 && drafter_ == nullptr) {
            notices_.warning("no_drafter", "no Drafter: no blk.40.* in --model and no --drafter; speculation off");
        }
        draft_length_ = drafter_ != nullptr ? p_.spec : 0;
        p_.dense.verify_rows = draft_length_ > 0 ? draft_length_ + 1 : 0;
        p_.dense.drafter_fill = draft_length_ > 0;
        p_.moe.drafter = drafter_;
        // Before the device opens: a GGUF unlike the Model's description refuses.
        recipe_ = at_step("recipe", [&] { return models::qwen4::open_recipe(*main_, p_.dense, drafter_); });
        logit_columns_ = recipe_->args().vocab_size;  // the head's width is the GGUF's
        moe_shape_ = recipe_->moe_shape();
        form_ = open_host_form(*main_, moe_shape_);
        device_form_ = at_host_form([&] { return moe::make_device_form(*main_); });
        at_step("reader", [&] { open_reader(); });
        profile_ =
            open_usage_profile(p_.profile, *main_, moe_shape_, [this](const nlohmann::json& j) { notices_.diag(j); });
        open_memory();
        at_step("tokenizer", [&] { codec_ = models::qwen4::open_codec(*main_); });
        at_step("thread pool", [&] { pool_ = make_cold_pool(p_.pool); });
        at_step("trace", [&] { trace_ = placement::open_trace(p_.placement, moe::pack_dims(*main_, moe_shape_)); });
        const auto warn = [this](std::string_view code, std::string_view message) { notices_.warning(code, message); };
        p_.cache.warn = warn;
        // CACHE's I/O thread: card 0's uploads, for the reader's shared-link flag (SHARED-LINK); reader_ outlives the
        // cache.
        p_.cache.upload = [r = reader_.get()](bool on) { r->uploading(0, on); };
        p_.host_cache.warn = warn;
        p_.host_cache.layers = static_cast<std::uint16_t>(main_->layers());
        p_.host_cache.experts = static_cast<std::uint16_t>(main_->experts());
        // On the fill thread, also before ready; dropped once close() has begun.
        p_.moe.host_cache_loaded = [this](const HostCacheLoadReport& r) {
            if (!closing_.load()) {
                notices_.host_cache_loaded(r);
            }
        };
        // On the Step Thread inside a timed call: a layer's joined fill reads landed (STEP-WATCHDOG-FILL-JOINS).
        p_.moe.step_progress = [this] { notices_.step_progress(); };
        if (p_.debug) {  // On the Step Thread in begin: the Promotion-from-RAM run's record (PROMOTE-FROM-RAM).
            p_.moe.promotion_result = [this](const PromotionReport& r) { notices_.diag(detail::promotion_diag(r)); };
            // At every step's begin (PREFILL-STREAM's model test): the resident set, map entries only.
            p_.moe.host_residents = [this](const HostCache::Digest& d) {
                notices_.diag(nlohmann::json{{"host_residents", {{"count", d.count}, {"hash", d.hash}}}});
            };
        }
        // MoeStep keeps references to form_, main_, p_.placement, p_.cache, reader_, ledger_.host and p_.host_cache,
        // which outlive it; its prepare() in layer_stack builds the Host Cache.
        at_step("moe", [&] {
            moe_ = std::make_unique<MoeStep>(
                moe_shape_,
                *form_,
                *main_,
                device_form_,
                *pool_,
                p_.placement,
                *profile_,
                trace_.get(),
                p_.cache,
                *reader_,
                ledger_.host,
                p_.host_cache,
                p_.moe);
        });
        at_step("engram", [&] {
            engram_policy_ = models::qwen4::engram_policy(*main_);
            models::qwen4::check_engram_policy(engram_policy_.get());
            if (engram_policy_) {
                engram_ = std::make_unique<engram::EngramStage>(*main_, *engram_policy_, p_.engram);
            }
        });
        at_step("device", [&] {
            device_ = dense::open_device(p_.device);
            dram_after_open_ = dram_bytes(*device_);
        });
        // Re-validate Card Files against live device geometry (banks, worker_grid) before any DRAM allocation.
        if (main_->is_card_file() || (drafter_set_ && drafter_set_->is_card_file())) {
            const ops::DenseStreamDeviceInfo dev_info = ops::dense_stream_device_info(*device_);
            CardRuntimeInfo live_runtime{};
            live_runtime.dram_banks = dev_info.banks;
            live_runtime.worker_grid = {dev_info.grid_x, dev_info.grid_y};
            if (main_->is_card_file()) {
                validate_card_file(*main_, live_runtime, detail::build_info().ttiom_commit);
            }
            if (drafter_set_ && drafter_set_->is_card_file()) {
                validate_card_file(*drafter_set_, live_runtime, detail::build_info().ttiom_commit);
            }
        }
        rows_ = p_.dense.sessions > 1 || draft_length_ > 0;
        const std::string stack_step = rows_ ? "layer_stack (sessions=" + std::to_string(p_.dense.sessions) +
                                                   ", context_length=" + std::to_string(p_.dense.context_length) + ")"
                                             : std::string("layer_stack");
        at_step(stack_step, [&] {
            p_.dense.pool = pool_.get();
            stack_ = dense::LayerStack::open(*device_, *main_, p_.dense, std::move(recipe_), *moe_, engram_.get());
        });
        at_step("kv_io", [&] {
            kv_policy_ = models::qwen4::kv_policy(config, draft_length_ > 0);
            reach_ = models::qwen4::reach_rule(p_.dense.sessions);
        });
        const double kv_mib = static_cast<double>(stack_->memory().kv_all()) / static_cast<double>(1 << 20);
        std::vector<std::uint32_t> slots(static_cast<std::size_t>(models::qwen4::constants().layers));
        for (std::size_t l = 0; l < slots.size(); ++l) {
            slots[l] = moe_->cache().slots(static_cast<int>(l)).count;
        }
        if (const auto failure = slot_floor_failure(
                p_.cache.budget_mib,
                p_.sessions,
                p_.dense.sessions - p_.sessions,
                p_.dense.context_length,
                kv_mib,
                slots)) {
            throw DeviceError(*failure);
        }
        const std::size_t step_rows =
            std::max<std::size_t>(static_cast<std::size_t>(dense::sweep_rows(p_.dense)), kStepRows);
        if (rows_) {
            row_tokens_.resize(kStepRows);
            row_sessions_.resize(step_rows);
            row_positions_.resize(step_rows);
            row_modes_.resize(step_rows);
            logit_rows_.resize(kStepRows);
            samples_.resize(kStepRows);
        }
        sample_counts_.resize(rows_ ? kStepRows : 1);
        last_row_.fill(-1);
        at_step("info", [&] {
            if (codec_->vocab() != logit_columns_) {
                throw DeviceError(
                    "the tokenizer has " + std::to_string(codec_->vocab()) + " tokens, the model " +
                    std::to_string(logit_columns_) + " logit columns");
            }
            std::uint32_t total = 0;
            for (const std::uint32_t n : slots) {
                total += n;
            }
            const std::string kv_id = kv_identity(
                *main_,
                device_form_.mode,
                draft_length_ > 0 ? drafter_ : nullptr,
                p_.dense.gr_fused,
                p_.dense.gr_deferred_norm,
                p_.dense.qsa_fused,
                p_.dense.gdn_fuse,
                p_.dense.moe_fused_experts,
                p_.dense.fp32,
                stack_->memory().dense_plan_digest,
                p_.dense.qsa_score_fp32,
                p_.dense.router_fused,
                p_.dense.shared_expert_layout,
                p_.dense.engram_fused,
                p_.dense.qsa_fused && p_.dense.qsa_topk_desc);
            info_ = ModelInfo{
                .vocab = logit_columns_,
                .end_ids = models::qwen4::end_ids(*codec_),
                .max_context = p_.dense.context_length,
                .kv_mib = kv_mib,
                .cache_slots = total,
                .sessions = p_.sessions,
                .chunk_tokens = p_.dense.chunk_tokens,
                .sweep_tokens = dense::sweep_rows(p_.dense),
                .kv_identity = kv_id,
                .prompt_cache_host_bytes = prompt_cache_host_.bytes,
                .prompt_cache_host_source =
                    prompt_cache_host_.bytes == 0 ? "" : prompt_cache_source_name(prompt_cache_host_.source),
                .kv_sets = p_.dense.sessions,
                // One set's own KV per extra set (§ 8.2.1); the shared chunk ring is the running Sessions' anyway.
                .prompt_cache_device_bytes =
                    prompt_cache_host_.bytes == 0
                        ? 0
                        : static_cast<std::uint64_t>(p_.dense.sessions - p_.sessions) * stack_->memory().kv_session,
                .prompt_cache_ssd_dirs =
                    prompt_cache_host_.bytes == 0 ? std::vector<PromptCacheDir>{} : prompt_cache_dirs_,
                .model = std::string(models::qwen4::kServedName),
                .restore_ids = models::qwen4::constants().restore_ids,
                .draft_length = draft_length_};
        });
        if (const DrafterExperts* experts = moe_->drafter_experts()) {
            notices_.diag(
                {{"drafter",
                  {{"source", (p_.drafter.empty() ? p_.model : p_.drafter).string()},
                   {"layer", experts->layer()},
                   {"dense_bytes", stack_->memory().drafter_weights},
                   {"expert_bytes", experts->bytes()},
                   {"form", device_mode_name(experts->form().mode)}}}});
        }
    }

    // Step reader (docs/architecture.md § 10.4): the drive pools, before the device opens; one diag of the drives.
    // The Replica check (reader.replica_dirs) runs first.
    void open_reader() {
        p_.reader.warn = [this](std::string_view code, std::string_view message) { notices_.warning(code, message); };
        prompt_cache_dirs_ = prepare_cache_dirs(p_.prompt_cache_ssd_dirs, p_.reader.warn);
        p_.reader.cache_dirs.clear();
        for (const PromptCacheDir& d : prompt_cache_dirs_) {
            p_.reader.cache_dirs.push_back(d.path);
        }
        replicas_.emplace(reader::Replicas::open(*main_, p_.reader.replica_dirs));
        reader_ = std::make_unique<reader::Reader>(replicas_->files(), p_.reader);
        notices_.diag(reader_diag(*reader_, *replicas_, p_.reader.round_robin, p_.reader.cache_dirs));
    }

    // Step memory (docs/architecture.md § 10.8): the cap split once, before the device. The event comes first also on
    // a failure, so the split shows why.
    void open_memory() {
        const auto [cap, source] = at_step("memory", [&] { return resolve_cap(p_.cap_mib, read_memory_limits()); });
        try {
            ledger_ = resolve_sweep(
                p_.sweep_tokens,
                ledger_inputs(p_, cap, source, *main_, *form_, *reader_),
                [&](int rows) { return form_->scratch_bytes(rows); },
                *profile_,
                sweeps_run(p_));
            p_.dense.sweep_tokens = ledger_.sweep_tokens;
            p_.moe.stream_slots = resolve_stream_slots(
                p_.stream_slots,
                reader_->lanes(reader::file_pack(form_->locate(0, 0).file)),
                static_cast<int>(p_.pool.cpus.size()));
            if (p_.prompt_cache) {  // after the sweep, whose "auto" decision is made without the entry
                LedgerInputs in = ledger_inputs(p_, cap, source, *main_, *form_, *reader_);
                in.sweep_tokens = ledger_.sweep_tokens;
                in.host_form_scratch = form_->scratch_bytes(std::max(in.chunk_tokens, ledger_.sweep_tokens));
                auto [l, host] = resolve_prompt_cache(p_.prompt_cache_mib, in, *profile_, ledger_);
                ledger_ = std::move(l);
                prompt_cache_host_ = host;
                if (host.bytes == 0) {  // "auto" did not fit: the cache is off, so no extra sets; the ledger keeps them
                    p_.dense.sessions = p_.sessions;
                }
            }
        } catch (const LedgerFailure& f) {
            notices_.memory_ledger(f.ledger.event());
            throw DeviceError(f.what());  // already "memory: cap …"
        } catch (const std::exception& e) {
            throw DeviceError(std::string("memory: ") + e.what());
        }
        notices_.memory_ledger(ledger_.event());
    }

    // ARCH § 1.2: the stack, the MoE stage (the Expert Cache), the Engram stage, the device, then the host parts.
    // Idempotent; also the cleanup of a failed open.
    void close() noexcept {
        closing_.store(true);
        const auto closed = [this](const char* name) {
            if (p_.debug) {
                notices_.diag({{"close", name}});
            }
        };
        // cache_loaded comes exactly once, also when the input ends before the initial load does: cancel the rest
        // and wait for the report here, so it comes before the close diags and a wait failure gives the diag.
        if (moe_ && loads_started_ && !loads_reported_.load(std::memory_order_acquire)) {
            try {
                moe_->cache().freeze();
                moe_->cache().wait_initial_load();
            } catch (const std::exception& e) {
                notices_.diag({{"initial_load_not_reported", e.what()}});
            }
        }
        if (stack_) {
            stack_.reset();
            closed("layer_stack");
        }
        if (moe_) {
            moe_.reset();
            closed("moe");
        }
        if (engram_) {
            engram_.reset();
            closed("engram");
        }
        if (reader_) {
            reader_.reset();
            closed("reader");
        }
        form_.reset();
        if (device_) {
            if (p_.debug) {
                notices_.diag({{"dram_after_open", dram_after_open_}, {"dram_before_close", dram_bytes(*device_)}});
            }
            device_.reset();
            closed("device");
        }
        pool_.reset();
        profile_.reset();
        trace_.reset();
        codec_.reset();
        main_.reset();
    }

    // sessions > 1: one 32-row step of the parts' rows in their order (SCHEDULER's: score, prompt, decode), each row
    // at its Session's position (docs/architecture.md § 8.1.2); the score parts' logits copied from one readback.
    void window_rows(std::span<const Part> parts) {
        if (parts.empty()) {
            throw std::invalid_argument("window: no parts");
        }
        std::size_t n = 0;
        std::uint32_t seen = 0;
        bool score = false;
        bool head_logits = false;
        for (const Part& part : parts) {
            check_session(part.session);
            if ((seen >> part.session & 1U) != 0) {
                throw std::invalid_argument("window: two parts of session " + std::to_string(part.session));
            }
            seen |= 1U << part.session;
            check_part(part);
            check_written(part.session, "window");
            check_uncommitted(part.session, "window");
            n += part.ids.size();
            score = score || part.kind == PartKind::score;
            head_logits = head_logits || part.head_logits;
        }
        if (n > kStepRows) {
            throw std::invalid_argument("window: " + std::to_string(n) + " rows, more than 32");
        }
        check_probe_parts(parts);
        std::size_t r = 0;
        last_row_.fill(-1);
        std::array<int, dense::kMaxSessions> part_first_row{};
        part_first_row.fill(-1);
        for (const Part& part : parts) {
            const std::int64_t start = stack_->position(part.session);
            const dense::Mode mode = part.kind == PartKind::decode   ? dense::Mode::Decode
                                     : part.kind == PartKind::score  ? dense::Mode::Score
                                     : part.kind == PartKind::verify ? dense::Mode::Verify
                                                                     : dense::Mode::Prefill;
            part_first_row[static_cast<std::size_t>(part.session)] = static_cast<int>(r);
            for (std::size_t i = 0; i < part.ids.size(); ++i, ++r) {
                row_tokens_[r] = part.ids[i];
                row_sessions_[r] = part.session;
                row_positions_[r] = start + static_cast<std::int64_t>(i);
                row_modes_[r] = mode;
                logit_rows_[r] = part.kind == PartKind::score ? 1 : 0;
            }
            if (part.kind != PartKind::verify) {
                last_row_[static_cast<std::size_t>(part.session)] = static_cast<int>(r) - 1;
            }
        }
        std::optional<ScoreProbePointSink> probe_sink;
        std::optional<PointSinkGuard> guard;
        if (parts.size() == 1 && parts[0].probe_sink != nullptr) {
            probe_sink.emplace(
                *parts[0].probe_sink,
                row_positions_[0],
                parts[0].ids.size(),
                parts[0].probe_positions,
                static_cast<std::uint32_t>(parts[0].session) * stack_->qsa_block_stride());
            guard.emplace(*stack_, &*probe_sink);
        }
        stack_->run(dense::Step{
            .mode = row_modes_[0],
            .tokens = std::span<const std::int32_t>(row_tokens_).first(n),
            .start_pos = row_positions_[0],
            .logits = score ? dense::Logits::All : dense::Logits::None,
            .sessions = std::span<const std::int32_t>(row_sessions_).first(n),
            .positions = std::span<const std::int64_t>(row_positions_).first(n),
            .modes = std::span<const dense::Mode>(row_modes_).first(n),
            .logit_rows = score ? std::span<const std::uint8_t>(logit_rows_).first(n) : std::span<const std::uint8_t>{},
            .head_logits = head_logits});
        guard.reset();
        ++step_seq_;
        last_step_is_chunk_ = false;
        for (const Part& part : parts) {
            const auto u = static_cast<std::size_t>(part.session);
            if (part.kind == PartKind::verify) {
                verify_pending_[u] = true;
                verified_[u] = false;
                verify_accepted_[u] = 0;
                verify_first_row_[u] = part_first_row[u];
                verify_ids_[u].assign(part.ids.begin(), part.ids.end());
                continue;
            }
            reach_->fed(part.session, static_cast<std::int64_t>(part.ids.size()));
            if (draft_length_ > 0) {
                if (part.kind == PartKind::decode) {
                    stack_->keep_pending(part.session, last_row_[u]);
                }
                if (part.kind == PartKind::decode || part.kind == PartKind::prompt) {
                    fed_step_seq_[u] = step_seq_;
                    fed_first_row_[u] = last_row_[u];
                    fed_rows_[u] = 1;
                    fed_successors_[u].clear();
                }
            }
        }
        if (!score) {
            return;
        }
        const std::span<const float> rows = stack_->logits();
        std::size_t want = 0;
        for (const Part& part : parts) {
            want += part.logits.size();
        }
        check_read_back(rows.size(), want);
        std::size_t at = 0;
        for (const Part& part : parts) {
            std::copy_n(rows.begin() + static_cast<std::ptrdiff_t>(at), part.logits.size(), part.logits.begin());
            at += part.logits.size();
        }
    }

    // reset's host side, also a restore's (006-CACHE/KV-IO spec § Restore step 1).
    void reset_host(std::int32_t session) {
        moe_->reset(session);  // drains pending Fast-path picks (and their owed Swap Tick) before the reset
        if (trace_ && (p_.profile.read_only || p_.profile.shipped_only)) {
            trace_->flush();  // REQUESTS calls no save_profile() then, which flushes it otherwise
        }
        const auto u = static_cast<std::size_t>(session);
        last_row_[u] = -1;
        verify_pending_[u] = false;
        verified_[u] = false;
        verify_accepted_[u] = 0;
        verify_first_row_[u] = -1;
        verify_ids_[u].clear();
        fed_step_seq_[u] = 0;
        fed_first_row_[u] = -1;
        fed_rows_[u] = 0;
        fed_successors_[u].clear();
    }

    // The write-then-restore rule (KV-BACKEND decision 3): after write_rows only write_rows, restore and reset.
    void check_written(std::int32_t session, const char* call) const {
        if (written_[static_cast<std::size_t>(session)]) {
            throw std::logic_error(
                std::string("DeviceBackend::") + call + ": session " + std::to_string(session) +
                " has rows written since its last restore or reset");
        }
    }

    // Uncommitted Verify Window rule (backend.hpp): until commit() or reset(), only verify() then commit() may follow.
    void check_uncommitted(std::int32_t session, const char* call) const {
        if (verify_pending_[static_cast<std::size_t>(session)]) {
            throw std::logic_error(
                std::string("DeviceBackend::") + call + ": session " + std::to_string(session) +
                " has an uncommitted verify window");
        }
    }

    void check_rows(
        const char* call, std::int64_t first, std::int64_t end, std::int64_t limit, std::size_t bytes) const {
        const std::int64_t align = kv_policy_->row_align();
        if (first < 0 || first % align != 0 || first >= end || end > limit) {
            throw std::invalid_argument(
                std::string("DeviceBackend::") + call + ": rows [" + std::to_string(first) + ", " +
                std::to_string(end) + ") need a first aligned to " + std::to_string(align) +
                " and first < end <= " + std::to_string(limit));
        }
        const std::size_t want = kv_policy_->rows_bytes(first, end);
        if (bytes != want) {
            throw std::invalid_argument(
                std::string("DeviceBackend::") + call + ": " + std::to_string(bytes) + " bytes, not " +
                std::to_string(want));
        }
    }

    void check_session(std::int32_t session) const {
        if (session < 0 || session >= p_.dense.sessions) {
            throw std::invalid_argument(
                "session " + std::to_string(session) + " outside 0 .. " + std::to_string(p_.dense.sessions - 1));
        }
    }

    // A part's limits: score 1-16 ids with ids × vocab logits, decode and prompt parts without; a decode part 1 id
    // and a prompt part 1-32 at sessions > 1 (docs/architecture.md § 8.1.2 rule 4), 1-16 ids at sessions = 1 (v1);
    // a verify part 2 .. draft_length + 1 ids (at most 32) without logits.
    void check_part(const Part& part) const {
        if (part.kind == PartKind::verify) {
            if (draft_length_ == 0) {
                throw std::logic_error("window: verify parts require a Drafter");
            }
            check_feed(part.session, part.ids, "window");
            const std::size_t max_verify =
                std::min<std::size_t>(kStepRows, static_cast<std::size_t>(draft_length_) + 1);
            if (part.ids.size() < 2 || part.ids.size() > max_verify) {
                throw std::invalid_argument(
                    "window: a verify part of " + std::to_string(part.ids.size()) + " ids, outside 2.." +
                    std::to_string(max_verify));
            }
            if (!part.logits.empty()) {
                throw std::invalid_argument(
                    "window: logits hold " + std::to_string(part.logits.size()) + " values, not 0");
            }
            return;
        }
        check_feed(part.session, part.ids, "window");
        const std::size_t limit = !rows_                          ? 16
                                  : part.kind == PartKind::decode ? 1
                                  : part.kind == PartKind::score  ? 16
                                                                  : kStepRows;
        if (part.ids.size() > limit) {
            throw std::invalid_argument(
                "window: a part of " + std::to_string(part.ids.size()) + " ids, more than " + std::to_string(limit));
        }
        const std::size_t want =
            part.kind == PartKind::score ? part.ids.size() * static_cast<std::size_t>(logit_columns_) : 0;
        if (part.logits.size() != want) {
            throw std::invalid_argument(
                "window: logits hold " + std::to_string(part.logits.size()) + " values, not " + std::to_string(want));
        }
    }

    static void check_read_back(std::size_t got, std::size_t want) {
        if (got != want) {
            throw std::invalid_argument(
                "window: the stack read back " + std::to_string(got) + " values, not " + std::to_string(want));
        }
    }

    nlohmann::json device_memory_diag() const {
        const dense::MemoryReport& m = stack_->memory();
        nlohmann::json hooks = nlohmann::json::object();
        for (const auto& [name, bytes] : m.hooks) {
            hooks[name] = bytes;
        }
        std::uint64_t cache_bytes = 0;
        const int layers = models::qwen4::constants().layers;
        for (int l = 0; l < layers; ++l) {
            const SlotTensors& s = moe_->cache().slots(l);
            if (s.count > 0) {
                cache_bytes += s.gate.buffer()->size() + s.up.buffer()->size() + s.down.buffer()->size();
            }
        }
        const auto& alloc = device_->allocator();
        const std::uint64_t banks = alloc->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const tt::tt_metal::Statistics stats = alloc->get_statistics(tt::tt_metal::BufferType::DRAM);
        nlohmann::json dense_plan = nlohmann::json::object();
        dense_plan["digest"] = m.dense_plan_digest;
        nlohmann::json matrices = nlohmann::json::array();
        struct FamilyTotals {
            std::uint32_t matrices = 0;
            std::uint64_t useful = 0, tile = 0, chunk = 0, bank = 0, padded = 0;
        };
        std::map<std::string, FamilyTotals, std::less<>> families;
        if (m.dense_plan != nullptr) {
            for (const dense::MatrixPlan& plan : m.dense_plan->matrices) {
                nlohmann::json matrix = {
                    {"name", plan.internal_name},
                    {"role", dense::matrix_role_name(plan.role)},
                    {"family", plan.family},
                    {"logical", dense::logical_format_name(plan.logical)},
                    {"storage", dense::storage_format_name(plan.storage)},
                    {"layout", dense::layout_kind_name(plan.layout.kind)},
                    {"k_order", dense::k_order_name(plan.layout.k_order)},
                    {"fidelity", dense::fidelity_name(plan.fidelity)},
                    {"rows", plan.rows},
                    {"cols", plan.cols},
                    {"padded_rows", plan.layout.padded_rows},
                    {"padded_cols", plan.layout.padded_cols},
                    {"useful_bytes", plan.useful_bytes},
                    {"tile_bytes", plan.tile_bytes},
                    {"chunk_bytes", plan.chunk_bytes},
                    {"bank_bytes", plan.bank_bytes},
                    {"padded_bytes", plan.padded_bytes}};
                if (!plan.fallback_reason.empty()) {
                    matrix["fallback_reason"] = plan.fallback_reason;
                }
                matrices.push_back(std::move(matrix));
                FamilyTotals& total = families[plan.family];
                ++total.matrices;
                total.useful += plan.useful_bytes;
                total.tile += plan.tile_bytes;
                total.chunk += plan.chunk_bytes;
                total.bank += plan.bank_bytes;
                total.padded += plan.padded_bytes;
            }
        }
        nlohmann::json family_rows = nlohmann::json::array();
        for (const auto& [name, total] : families) {
            family_rows.push_back(
                {{"family", name},
                 {"matrices", total.matrices},
                 {"useful_bytes", total.useful},
                 {"tile_bytes", total.tile},
                 {"chunk_bytes", total.chunk},
                 {"bank_bytes", total.bank},
                 {"padded_bytes", total.padded}});
        }
        dense_plan["matrices"] = std::move(matrices);
        dense_plan["families"] = std::move(family_rows);
        return {
            {"device_memory",
             {{"weights", m.weights},
              {"drafter_weights", m.drafter_weights},
              {"gr_down_bytes_per_site", m.gr_down_bytes_per_site},
              {"gr_final_down_bytes", m.gr_final_down_bytes},
              {"gr_up_bytes_per_site", m.gr_up_bytes_per_site},
              {"kv", m.kv},
              {"kv_tile", m.kv_tile},
              {"kv_session", m.kv_session},
              {"kv_shared", m.kv_shared},
              {"activations", m.activations},
              {"drafter_fill", m.drafter_fill},
              {"sweep_store", m.sweep_store},
              {"trace_region", m.trace_region},
              {"hooks", std::move(hooks)},
              {"cache_bytes", cache_bytes},
              {"cache_slots", info_.cache_slots},
              {"trace_used", dense::trace_allocated_bytes(*device_)},
              {"free_dram", banks * stats.total_free_bytes},
              {"largest_free_dram_block", banks * stats.largest_free_block_bytes},
              {"dense_plan", std::move(dense_plan)}}}};
    }

    void check_feed(std::int32_t session, std::span<const std::int32_t> ids, const char* what) const {
        if (ids.empty()) {
            throw std::invalid_argument(std::string(what) + ": no ids");
        }
        const std::int64_t at = stack_->position(session);
        if (at + static_cast<std::int64_t>(ids.size()) > p_.dense.context_length) {
            throw std::invalid_argument(
                std::string(what) + ": position " + std::to_string(at) + " + " + std::to_string(ids.size()) +
                " ids exceeds context_length " + std::to_string(p_.dense.context_length));
        }
    }

    DeviceParams p_;  // MoeStep refers to its placement and cache members
    Notices& notices_;
    perf::Breakdown breakdown_;  // the stages' timers; before them, so it outlives them
    std::optional<GgufSet> main_;
    std::optional<GgufSet> drafter_set_;  // --drafter's, opened Drafter-only
    const GgufSet* drafter_ = nullptr;    // the Drafter's source: drafter_set_, main_ or none; MoeStep refers to it
    std::unique_ptr<models::qwen4::Recipe> recipe_;  // from step recipe until step layer_stack takes it
    moe::MoeShape moe_shape_{};                      // the recipe's, at step recipe
    std::unique_ptr<host::HostForm> form_;           // refers into main_
    moe::DeviceForm device_form_{};                  // auto-dispatched from main_
    MemoryLedger ledger_;                            // MoeStep's Host Cache takes its classes from ledger_.host
    PromptCacheHost prompt_cache_host_;              // bytes 0: the Prompt Cache is off
    std::vector<PromptCacheDir> prompt_cache_dirs_;  // the usable prompt_cache.ssd.dirs, the reader's cache_dirs
    std::atomic<bool> closing_{false};               // set first in close(): a late host_cache_loaded is dropped
    std::unique_ptr<Codec> codec_;
    std::unique_ptr<host::ThreadPool> pool_;
    std::unique_ptr<placement::UsageProfile> profile_;
    std::unique_ptr<placement::TraceRecorder> trace_;
    std::optional<reader::Replicas> replicas_;  // the reader's copies, for its diag
    std::unique_ptr<reader::Reader> reader_;    // the Expert Cache's Promotions read through it; closed after moe_
    std::unique_ptr<MoeStep> moe_;
    std::unique_ptr<engram::HashPolicy> engram_policy_;  // before engram_, which borrows it
    std::unique_ptr<engram::EngramStage> engram_;
    std::shared_ptr<ttnn::MeshDevice> device_;
    std::unique_ptr<dense::LayerStack> stack_;
    std::uint64_t dram_after_open_ = 0;
    bool loads_started_ = false;
    std::atomic<bool> loads_reported_{false};  // set on CACHE's thread
    ModelInfo info_{};
    std::int32_t logit_columns_ = 0;  // the recipe's vocab, set at open (recipe)
    // sessions > 1 or speculation on (picked once at open): the per-row fields of a step, allocated at open.
    std::int32_t draft_length_ = 0;
    bool rows_ = false;
    std::vector<std::int32_t> row_tokens_, row_sessions_;
    std::vector<std::int64_t> row_positions_;
    std::vector<dense::Mode> row_modes_;
    std::vector<std::uint8_t> logit_rows_;
    std::vector<dense::RowSample> samples_;
    std::vector<std::vector<dense::TokenCount>> sample_counts_;  // samples_[i]'s penalty counts
    std::array<int, dense::kMaxSessions> last_row_{};            // each Session's row in the last step, -1 if none
    std::uint64_t step_seq_ = 0;                                 // incremented on every stack_->run and restore
    bool last_step_is_chunk_ = false;
    std::array<bool, dense::kMaxSessions> verify_pending_{};
    std::array<bool, dense::kMaxSessions> verified_{};
    std::array<std::int32_t, dense::kMaxSessions> verify_accepted_{};
    std::array<int, dense::kMaxSessions> verify_first_row_{};
    std::array<std::vector<std::int32_t>, dense::kMaxSessions> verify_ids_{};
    std::array<std::uint64_t, dense::kMaxSessions> fed_step_seq_{};
    std::array<int, dense::kMaxSessions> fed_first_row_{};
    std::array<int, dense::kMaxSessions> fed_rows_{};
    std::array<std::vector<std::int32_t>, dense::kMaxSessions> fed_successors_{};
    std::optional<KvPolicy> kv_policy_;                // the Model's, from step kv_io
    std::optional<KvReachRule> reach_;                 // fed by every reset, prefill, window and restore
    std::array<bool, dense::kMaxSessions> written_{};  // write_rows since the Session's last restore or reset
};

}  // namespace

std::unique_ptr<Backend> make_device_backend(const Config& c, Notices& notices) {
    return std::make_unique<DeviceBackend>(c, notices);
}

namespace detail {

std::unique_ptr<dense::PointSink> make_score_probe_point_sink(
    ProbeSink& sink,
    std::int64_t window_start,
    std::size_t window_rows,
    std::span<const std::int64_t> probe_positions,
    std::uint32_t session_block_offset) {
    return std::make_unique<ScoreProbePointSink>(
        sink, window_start, window_rows, probe_positions, session_block_offset);
}

}  // namespace detail

}  // namespace ttiom::engine
