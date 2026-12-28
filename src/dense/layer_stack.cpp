// SPDX-License-Identifier: Apache-2.0

#include "ttiom/dense/layer_stack.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tracy/Tracy.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/embedding.hpp"
#include "dense/memory_report.hpp"
#include "dense/points.hpp"
#include "dense/runtime.hpp"
#include "dense/sampling.hpp"
#include "dense/step_checks.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "dense/weights.hpp"
#include "devexp/tables.hpp"
#include "model/dense/drafter.hpp"
#include "model/dense/drafter_prefill.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/recipe.hpp"
#include "model/dense/session_state.hpp"
#include "model/model.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_read.hpp"

namespace ttiom::dense {

void MoeHook::cold_sum(const MoeInput& in) {
    throw std::logic_error(
        "MoeHook::cold_sum: this hook runs no Prefill Sweep (layer " + std::to_string(in.layer) + ", chunk " +
        std::to_string(in.chunk) + " of " + std::to_string(in.chunks) + ")");
}

void EngramHook::upload_rows(const Step& step, int layer, int first_row, int rows) {
    if (first_row != 0 || static_cast<std::size_t>(rows) != step.tokens.size()) {
        throw std::logic_error(
            "EngramHook::upload: this hook uploads whole Steps only, not rows " + std::to_string(first_row) + " .. " +
            std::to_string(first_row + rows - 1) + " of " + std::to_string(step.tokens.size()));
    }
    upload(step, layer);
}

namespace detail {

std::function<void(SegmentId, bool)>& testing_capture_observer() {
    static std::function<void(SegmentId, bool)> obs;
    return obs;
}

// The fewest staged rows read back as scores only (Shape::scores). Measured on Qwen (007-QWEN4-35B/QWEN-PERF/FIXES/
// ROUTE-OVERLAP runs-log.md): the whole staging read takes ≈ 0.74 µs a row (1.51 ms for 2,048 rows of 5,120 B), the
// scores alone ≈ 0.15 µs; the device copy ≈ 22 µs plus its dispatch, what ≈ 40-100 rows of the difference save.
constexpr int kScoresReadRows = 128;

// One shape: its env, the recipe's program over it, the segment hooks and the host staging; the program and hooks
// refer into it, so it never moves.
struct Shape {
    Shape(
        ttnn::MeshDevice& device,
        const Config& config,
        models::qwen4::Recipe& recipe,
        MoeHook& moe,
        EngramHook* engram,
        const std::vector<int>& engram_layers,
        int R,
        int alternates_per_row) :
        R(R),
        env{.device = device, .R = R, .config = config},
        program(recipe.program(env)),
        hooks(moe, engram, env, *program, engram_layers),
        row_bytes(static_cast<std::size_t>(recipe.moe_shape().dim) * 2),
        staging_width(static_cast<std::size_t>((recipe.moe_shape().dim / 2) + recipe.moe_shape().experts)),
        e0_host(R * row_bytes),
        zero_host(R * row_bytes),
        staging_host(R * staging_width),
        experts(static_cast<std::size_t>(recipe.moe_shape().experts)),
        x_host(static_cast<std::size_t>(R) * recipe.moe_shape().dim),
        picks(static_cast<std::size_t>(R) * recipe.moe_shape().k),
        weights(picks.size()),
        alternates(static_cast<std::size_t>(R) * static_cast<std::size_t>(alternates_per_row)),
        alternate_weights(alternates.size()) {
        if (R > kDecodeRows) {
            scores = ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(experts)}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        tt::tt_metal::MemoryConfig{})),
                &device);
            scores_host.resize(static_cast<std::size_t>(R) * experts);
        }
    }
    Shape(const Shape&) = delete;
    Shape& operator=(const Shape&) = delete;

    int R;
    ShapeEnv env;
    std::unique_ptr<models::qwen4::Program> program;
    SegmentHooks hooks;

    // Host buffers that non-blocking writes read: rewritten only after the next step's blocking readbacks.
    std::size_t row_bytes, staging_width;
    std::vector<std::byte> e0_host, zero_host;
    int e0_rows = 0;  // valid rows of the shape's last step
    std::vector<float> staging_host;
    // The chunk shape's readback at kScoresReadRows rows or more (docs/architecture.md § 3.2 step 2): staging's
    // score columns, copied on the device into `scores` ([1, 1, R, experts] fp32 ROW_MAJOR), read into scores_host;
    // the whole staging rows only when a hook asks for x (scores_only, the lazy read in moe_input's x_host).
    std::size_t experts;
    std::optional<ttnn::Tensor> scores;
    std::vector<float> scores_host;
    bool scores_only = false;
    std::vector<bfloat16> x_host;
    bool x_host_ready = false;
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
    std::vector<std::int32_t> alternates;  // rows × Config::alternates
    std::vector<float> alternate_weights;
};

struct Runtime {
    Runtime(
        ttnn::MeshDevice& device,
        const GgufSet& gguf,
        const Config& config,
        std::unique_ptr<models::qwen4::Recipe> recipe,
        MoeHook& moe,
        EngramHook* engram,
        std::shared_ptr<const EmbeddingTable> embedding);

    ttnn::MeshDevice& device;
    const GgufSet& gguf;
    Config config;
    MoeHook& moe;
    EngramHook* engram;
    std::unique_ptr<models::qwen4::Recipe> recipe;  // before shapes: their programs refer into it
    const moe::MoeShape& moe_shape;                 // recipe's
    int vocab;                                      // recipe's
    std::vector<int> engram_layers;                 // recipe's; Context::engram_layers only with an Engram hook
    std::shared_ptr<const EmbeddingTable> embedding;
    std::unique_ptr<DeviceEmbedding> device_embedding;  // before shapes/traces: Program borrows it
    std::string demb_fallback_reason;
    DposState dpos_state;
    std::vector<std::unique_ptr<Shape>> shapes;
    std::optional<Context> context;
    MemoryReport report;
    PointSink* sink = nullptr;
    std::uint64_t fast_path_verified = 0;  // Config::moe_fast_path_verify: layers checked since open
    std::vector<std::int64_t> positions;   // per Session
    VerifyTracker verify;
    // last_step's owned spans
    std::vector<std::int32_t> last_tokens, last_sessions;
    std::vector<std::int64_t> last_positions;
    std::vector<Mode> last_modes;
    std::vector<std::uint8_t> last_logit_rows;
    Step last_step{};
    Shape* last_shape = nullptr;
    int last_first_row = 0;  // the row of last_step where last_shape's tables start: a sweep's last chunk's
    bool replay_on = true;
    bool recording_sequence = false;
    std::vector<std::string> step_sequence;   // last run's segment names and Engram upload markers
    std::function<void(int)> segment_b_hook;  // test-only: before segment_b_shared on overlapped chunk steps
    std::vector<Step> chunk_steps;  // a sweep's chunk steps for its program's tables: views of its Step, that call only
    std::vector<std::uint8_t> fast_layers;  // per-step scratch in run(): avoids heap alloc on pre-U critical path
    class DrafterImpl;
    std::unique_ptr<models::qwen4::DrafterProgram> drafter_program;
    std::unique_ptr<models::qwen4::DrafterPrefill> drafter_prefill;
    std::unique_ptr<Drafter> drafter_iface;
    std::unique_ptr<Drafter> make_drafter_iface();
    models::qwen4::LastStepInfo last_step_info;
    std::vector<models::qwen4::DrafterSessionState> drafter_sessions;
    std::vector<models::qwen4::QsaRow> drafter_qsa_rows;
    std::vector<int> drafter_head_rows;
    std::vector<std::pair<int, int>> drafter_from_pending;
    std::map<int, ttnn::Tensor> keep_pending_maps;
    std::vector<std::uint32_t> keep_pending_host;
    std::vector<std::int32_t> drafter_chain_tokens;  // test-only override for free MTP golden runs
    std::vector<std::byte> drafter_e0_host;
    std::vector<float> drafter_staging_packed;
    std::array<std::uint32_t, kDecodeRows> drafter_argmax_host{};
    Traces traces{
        device, moe_shape.backbone_layers};  // last: its destructor releases the traces before any buffer goes

    Shape& shape(int R);
    models::qwen4::SessionState& state() { return recipe->session_state(); }
    bool engram_layer(int layer) const {
        return engram != nullptr && std::find(engram_layers.begin(), engram_layers.end(), layer) != engram_layers.end();
    }

    void run(const Step&);
    void commit(int session, int rows);
    void keep_pending(int session, int row);
    void fill_decode_step(const Step&, Shape&, bool replay);
    void fill_chunk(const Step&, Shape&, bool single_chunk);
    // A Step of more than R rows (docs/architecture.md § 3.2 Prefill Sweep), after run's begins.
    void sweep(const Step&, Shape&);
    void run_segment(Shape&, SegmentId, bool replay);
    // The host routing of the `rows` staged rows into the shape's picks, weights and alternates.
    void route_rows(Shape&, int layer, int rows);
    // Config::moe_fast_path_verify: compares the layer's device picks_out records and slot map against the host picks
    // `s.picks`/`s.weights` just routed; std::runtime_error on any mismatch, else increments fast_path_verified.
    void verify_fast_path(Shape&, int layer, int rows, int variant);
    // Layer `layer`'s MoeInput of `rows` rows from the shape's host buffers: with picks, weights, alternates and the
    // staged x rows when `picked`, else empty ones (a sweep's cold_sum); chunk, chunks and first_row as MoeInput's.
    MoeInput moe_input(
        const Step&, Shape&, int layer, int rows, bool picked = true, int chunk = 0, int chunks = 1, int first_row = 0);
    void reset(int s);
    void restore(int s, std::int64_t R, std::span<const std::byte> point, std::uint32_t source);
    void write_e0(Shape&, std::span<const std::int32_t> tokens);
    void record_upload(int layer) {
        if (recording_sequence) {
            step_sequence.push_back("engram.upload(" + std::to_string(layer) + ")");
        }
    }
    // Readback L1 of the `rows` staged rows: their scores only at the chunk shape from kScoresReadRows rows on (x
    // then on first use, moe_input), else the whole rows.
    void read_staging(Shape&, int rows);
    void read_staging_rows(Shape&, int rows);  // the whole staged rows into staging_host
    void copy_scores(Shape&);                  // the staging's score columns into Shape::scores, on the device
    // Device work only, hook device phases included, so TRACE can wrap them in capture and replay.
    void segment(Shape&, SegmentId);
    void capture();
};

struct Access {
    static Runtime& runtime(LayerStack& stack) { return *stack.runtime_; }
    static const Runtime& runtime(const LayerStack& stack) { return *stack.runtime_; }
    static std::unique_ptr<LayerStack> make(std::unique_ptr<Runtime> r) {
        return std::unique_ptr<LayerStack>(new LayerStack(std::move(r)));
    }
};

Runtime::Runtime(
    ttnn::MeshDevice& device_,
    const GgufSet& gguf_,
    const Config& config_,
    std::unique_ptr<models::qwen4::Recipe> recipe_,
    MoeHook& moe_,
    EngramHook* engram_,
    std::shared_ptr<const EmbeddingTable> embedding_) :
    device(device_),
    gguf(gguf_),
    config(config_),
    moe(moe_),
    engram(engram_),
    recipe(std::move(recipe_)),
    moe_shape(recipe->moe_shape()),
    vocab(recipe->args().vocab_size),
    engram_layers(recipe->engram_layers()) {
    check_config(config, moe_shape.experts, moe_shape.k);
    embedding = embedding_ ? std::move(embedding_) : std::make_shared<const EmbeddingTable>(gguf);
    context.emplace(Context{
        .device = device,
        .decode_rows = kDecodeRows,
        .chunk_tokens = config.chunk_tokens,
        .upload = [](std::string_view name) -> ttnn::Tensor {
            throw std::logic_error("upload: not supported for GgufSet (" + std::string(name) + ")");
        },
        .upload_sharded = [](std::span<const ds::Entry>, std::string_view name) -> std::vector<ttnn::Tensor> {
            throw std::logic_error("upload_sharded: not supported for GgufSet (" + std::string(name) + ")");
        },
        .sweep_tokens = sweep_rows(config),
        .engram_layers = engram != nullptr ? engram_layers : std::vector<int>{},
        .gguf = &gguf});

    recipe->load(*context, report);  // the weights, then the Session state
    if (config.drafter_fill && recipe->drafter_weights() == nullptr) {
        throw std::invalid_argument("LayerStack: Config::drafter_fill is true, but the recipe has no Drafter layer");
    }
    report.kv_session = state().bytes_per_session();
    report.kv_shared = report.kv_all() - (static_cast<std::size_t>(config.sessions) * report.kv_session);
    positions.assign(static_cast<std::size_t>(config.sessions), 0);
    verify = VerifyTracker(config.sessions);
    report.activations = measure(device, [&] {
        for (int R : {kDecodeRows, config.chunk_tokens}) {
            if (shapes.empty() || shapes.back()->R != R) {
                shapes.push_back(
                    std::make_unique<Shape>(device, config, *recipe, moe, engram, engram_layers, R, config.alternates));
            }
        }
        if (recipe->drafter_weights() != nullptr) {
            Shape& dec = shape(kDecodeRows);
            drafter_program = std::make_unique<models::qwen4::DrafterProgram>(
                dec.env, *recipe, *dec.program, std::clamp(config.sessions, 1, kDecodeRows));
            drafter_sessions.resize(static_cast<std::size_t>(config.sessions));
            drafter_qsa_rows.reserve(kDecodeRows);
            drafter_head_rows.reserve(kDecodeRows);
            drafter_from_pending.reserve(static_cast<std::size_t>(config.sessions));
            drafter_e0_host.assign(static_cast<std::size_t>(kDecodeRows) * embedding->row_bytes(), std::byte{0});
            drafter_staging_packed.assign(static_cast<std::size_t>(kDecodeRows) * dec.staging_width, 0.0f);
            for (const auto& sp : shapes) {
                const auto r = static_cast<std::uint32_t>(sp->R);
                const tt::tt_metal::TensorSpec map_spec(
                    ttnn::Shape({r}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::UINT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        tt::tt_metal::MemoryConfig{}));
                keep_pending_maps.emplace(
                    sp->R, ttnn::Tensor::from_vector(std::vector<std::uint32_t>(r, ops::skip_row), map_spec, &device));
            }
            keep_pending_host.assign(static_cast<std::size_t>(config.chunk_tokens), ops::skip_row);
            if (config.drafter_fill && config.chunk_tokens > kDecodeRows) {
                Shape& chunk = shape(config.chunk_tokens);
                report.drafter_fill = measure(device, [&] {
                    drafter_prefill =
                        std::make_unique<models::qwen4::DrafterPrefill>(chunk.env, *recipe, *chunk.program);
                });
            }
        }
    });
    if (drafter_program != nullptr) {
        drafter_iface = make_drafter_iface();
    }
    // Fast-path Layer device routing (015-QW4-PERF/MOE/FAST-PATH): each Backbone shape's stages reach the hook
    // through StageEnv::moe for Router::run's route_topk call; the Drafter's own StageEnv reaches it the same way
    // for layer 40 (015-QW4-PERF/MOE/DRAFTER-FAST).
    for (auto& sp : shapes) {
        sp->program->env().moe = &moe;
    }
    if (drafter_program != nullptr) {
        drafter_program->env().moe = &moe;
    }
    // The Prefill Sweep's store (docs/architecture.md § 4.4): W_max − 1 more chunk sets, before the hooks' prepare so
    // that MOE's "auto" budget sees them.
    report.sweep_store = measure(device, [&] {
        shape(config.chunk_tokens).program->add_chunk_sets((sweep_rows(config) / config.chunk_tokens) - 1);
    });

    state().warm();  // its transients are freed before the hooks' prepare sizes the Expert Cache

    if (engram != nullptr) {
        report.hooks.emplace_back("engram", measure(device, [&] { engram->prepare(*context); }));
    }
    report.hooks.emplace_back("moe", measure(device, [&] { moe.prepare(*context); }));
    {
        Shape& dec = shape(kDecodeRows);
        models::qwen4::Buffers& dec_b = dec.program->buffers();
        if (dec_b.ffn_x_l1.has_value() && dec_b.routed_l1.has_value()) {
            dec_b.handoff.moe_hot_reads_l1 = config.moe_fused_experts && moe.fused_l1_in();
            dec_b.handoff.routed_writes_l1 = config.moe_fused_experts && moe.fused_l1_out();
        }
    }
    for (auto& s : shapes) {
        s->env.breakdown = config.breakdown;
    }
    {
        const bool layer0_fast_struct =
            config.moe_fast_path && moe.fast_path_bindings(0).has_value() && moe.variants(0) > 1;
        const std::optional<ExpertCacheCapacity> cap = moe.expert_cache_capacity();
        const auto& alloc = device.allocator();
        const std::uint32_t dram_banks = alloc->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const std::uint32_t dram_align = alloc->get_alignment(tt::tt_metal::BufferType::DRAM);
        const std::uint64_t req_bytes =
            demb_required_bytes(embedding->vocab(), embedding->width(), dram_banks, dram_align);
        const std::uint64_t free_before = free_dram_bytes(device);
        const DembCapacityDecision dec = demb_capacity_check({
            .moe_fast_path = config.moe_fast_path,
            .layer0_fast_struct = layer0_fast_struct,
            .capacity_known = cap.has_value(),
            .all_backbone_resident = cap.has_value() && cap->all_backbone_resident,
            .free_dram_bytes = free_before,
            .reserve_bytes = cap.has_value() ? cap->reserve_bytes : 0U,
            .required_bytes = req_bytes,
        });
        if (dec.enabled) {
            device_embedding = std::make_unique<DeviceEmbedding>(device, *embedding);
            shape(kDecodeRows).program->bind_device_embedding(device_embedding.get());
            const std::size_t free_after = free_dram_bytes(device);
            std::clog << "demb: enabled (" << (static_cast<double>(req_bytes) / 1048576.0) << " MiB uploaded, "
                      << (static_cast<double>(free_after) / 1048576.0) << " MiB DRAM headroom remaining)\n";
        } else {
            demb_fallback_reason = dec.reason;
            if (config.moe_fast_path) {
                std::clog << "demb: host fallback (" << dec.reason << ")\n";
            }
        }
    }
    report.trace_region = trace_region_bytes(device);
    report.free_dram = free_dram_bytes(device);
    report.print(std::clog);
    capture();
}

// docs/architecture.md § 6.3: first every other shape (the chunk) runs each segment once eagerly, hook device phases
// included, so its programs and their buffers exist before the first capture (§ 4.3 item 5); then the 32-row
// captures. Every row is padding, so no state is written, and embed_rows is still zero from its allocation.
void Runtime::capture() {
    const Step zero{.mode = Mode::Prefill, .tokens = {}, .start_pos = 0, .logits = Logits::None};  // 0 rows at 0
    for (auto& chunk : shapes) {
        if (chunk->R == kDecodeRows) {
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        chunk->env.rows = 0;
        chunk->env.points = nullptr;
        chunk->program->tables(std::span(&zero, 1));
        chunk->program->write_tables(0);
        for (const SegmentId id : segment_order(moe_shape.backbone_layers)) {
            segment(*chunk, id);
        }
        if (chunk->scores) {  // 0 rows read nothing: the scores copy of read_staging's chunks from kScoresReadRows on
            copy_scores(*chunk);
        }
        if (drafter_prefill != nullptr) {
            drafter_prefill->warm();
        }
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - start;
        std::clog << "dense warm-up: chunk R=" << chunk->R << " " << std::lround(ms.count()) << " ms\n";
    }
    Shape& s = shape(kDecodeRows);
    s.env.rows = 0;
    s.env.points = nullptr;
    s.program->tables(std::span(&zero, 1));
    s.program->prepare_step_inputs({
        .use_demb = device_embedding != nullptr,
        .use_dpos = false,
        .tokens = {},
        .pad_token_id = static_cast<std::uint32_t>(vocab),
    });
    s.program->write_tables(0);
    const int active = max_active_sessions(config);
    const int rows_per_session = config.verify_rows > 0 ? config.verify_rows : 1;
    const int max_decode_rows = std::min(kDecodeRows, active * rows_per_session);
    const int max_distinct_b = std::min(moe_shape.experts, moe_shape.k * max_decode_rows);
    std::vector<int> drafter_variants;
    if (drafter_program != nullptr) {
        drafter_program->set_zero_tables();
        drafter_program->write_tables();
        const int max_drafter_rows = std::min(kDecodeRows, active);
        const int max_distinct_db = std::min(moe_shape.experts, moe_shape.k * max_drafter_rows);
        drafter_variants = devexp::reachable_variants(moe.variants(drafter_program->layer()), max_distinct_db);
    }
    // Warm up ops::read_tile_rows for keep_pending before traces.capture (all skip_row: writes nothing).
    if (drafter_program != nullptr) {
        auto& pr = drafter_program->pending_row().tensor();
        for (const auto& sp : shapes) {
            ops::read_tile_rows(sp->program->buffers().streams, keep_pending_maps.at(sp->R), pr, 0);
        }
    }
    // Structural support for the fused captures: enabled fast path, usable device bindings and compact bucket `v`.
    // AB_L(v) is captured for reachable decode buckets where layer L and its predecessor are structurally fast at v;
    // the 1-row unified trace U where all layers are fast at v=1.
    const int n_layers = moe_shape.backbone_layers;
    std::vector<int> ab_buckets;
    if (config.moe_fast_path) {
        if (active == 1 && config.verify_rows > 0) {
            ab_buckets.push_back(1);
            const int verify_v = fast_path_variant(std::min(kMaxFastPathRows, config.verify_rows));
            if (verify_v > 1) {
                ab_buckets.push_back(verify_v);
            }
        } else {
            const int max_v = fast_path_variant(std::min(kMaxFastPathRows, max_decode_rows));
            for (int v = 1; v <= max_v; ++v) {
                ab_buckets.push_back(v);
            }
        }
    }
    std::vector<std::array<bool, 6>> fast_struct(static_cast<std::size_t>(n_layers), std::array<bool, 6>{});
    if (config.moe_fast_path) {
        for (int L = 0; L < n_layers; ++L) {
            const int n_vars = moe.variants(L);
            for (const int v : ab_buckets) {
                fast_struct[static_cast<std::size_t>(L)][static_cast<std::size_t>(v)] =
                    n_vars > v && moe.fast_path_bindings(L, v).has_value();
            }
        }
    }
    const auto fstruct = [fast_struct](int layer, int v) {
        return layer >= 0 && static_cast<std::size_t>(layer) < fast_struct.size() && v >= 1 && v <= 5 &&
               fast_struct[static_cast<std::size_t>(layer)][static_cast<std::size_t>(v)];
    };
    std::vector<int> unified_variants;
    for (const int v : ab_buckets) {
        const bool all_v_fast =
            std::all_of(fast_struct.begin(), fast_struct.end(), [v](const std::array<bool, 6>& row) {
                return row[static_cast<std::size_t>(v)];
            });
        if (all_v_fast) {
            unified_variants.push_back(v);
        }
    }
    traces.capture(
        [&](SegmentId id) {
            if (const auto& obs = testing_capture_observer()) {
                obs(id, true);
                segment(s, id);
                obs(id, false);
            } else {
                segment(s, id);
            }
        },
        [&](int layer) { return devexp::reachable_variants(moe.variants(layer), max_distinct_b); },
        drafter_variants,
        config.drafter_fill,
        /*h_variants=*/2,
        [fstruct, ab_buckets](int layer) {
            std::vector<int> out;
            for (const int v : ab_buckets) {
                if (fstruct(layer, v) && (layer == 0 || fstruct(layer - 1, v))) {
                    out.push_back(v);
                }
            }
            return out;
        },
        unified_variants);
    // Warm up the head's eager read_tile_rows on the zero logits: sample enqueues it outside H on fallback.
    s.program->head().warm();
    tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    dpos_state.invalidate();
    s.program->invalidate_dpos_tables();
    s.program->prepare_step_inputs({.use_demb = false, .use_dpos = false});
    for (int session = 0; session < config.sessions; ++session) {
        reset(session);
    }
    traces.stats().print_summary(std::clog);
}

Shape& Runtime::shape(int R) {
    for (auto& s : shapes) {
        if (s->R == R) {
            return *s;
        }
    }
    throw std::out_of_range("LayerStack: no shape of " + std::to_string(R) + " rows");
}

void Runtime::reset(int s) {
    dpos_state.invalidate();
    moe.drain_pending();
    state().reset(s);
    positions[static_cast<std::size_t>(s)] = 0;
    if (static_cast<std::size_t>(s) < drafter_sessions.size()) {
        drafter_sessions[static_cast<std::size_t>(s)] = {};
    }
    const bool discarded = verify.discard(s);
    verify.reset(s);
    if (discarded) {
        moe.commit(s, 0);
    }
}

// The caller has checked s and R; the state checks the point before any change, so a refused restore changes nothing.
void Runtime::restore(int s, std::int64_t R, std::span<const std::byte> point, std::uint32_t source) {
    const auto at = static_cast<std::size_t>(s);
    state().restore(s, R, positions[at], point, source);
    dpos_state.invalidate();
    last_shape = nullptr;
    if (R != 0) {
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    positions[at] = R;
    last_step_info.has_step = false;
    if (at < drafter_sessions.size()) {
        drafter_sessions[at] = {};
    }
    const bool discarded = verify.discard(s);
    verify.restore(s, R);
    if (discarded) {
        moe.commit(s, 0);
    }
}

void Runtime::commit(int session, int rows) {
    const VerifyTracker::CommitResult res = verify.commit(session, rows, last_tokens);
    state().commit_verify(session, rows);
    dpos_state.invalidate();
    positions[static_cast<std::size_t>(session)] = res.new_pos;
    if (engram != nullptr && res.tail_len == std::min<std::int64_t>(2, res.new_pos)) {
        engram->seed(
            session,
            res.new_pos,
            std::span<const std::int32_t>(res.tail).first(static_cast<std::size_t>(res.tail_len)));
    }
    moe.commit(session, rows);
}

void Runtime::write_e0(Shape& s, std::span<const std::int32_t> tokens) {
    const int rows = static_cast<int>(tokens.size());
    embedding->gather(tokens, std::span(s.e0_host).first(tokens.size() * s.row_bytes));
    auto& queue = device.mesh_command_queue(0);
    const std::vector<E0Region> regions = e0_regions(s.e0_rows, rows);
    std::uint64_t bytes = 0;
    for (const E0Region& r : regions) {
        bytes += static_cast<std::uint64_t>(r.rows) * s.row_bytes;
    }
    perf::count_writes(config.breakdown, perf::Write::e0, regions.size(), bytes);
    for (const E0Region& r : regions) {
        const std::byte* src = r.zero ? s.zero_host.data() : s.e0_host.data();
        ttnn::copy_to_device(
            queue, src, s.program->e0(), tt::tt_metal::BufferRegion(r.first_row * s.row_bytes, r.rows * s.row_bytes));
    }
    s.e0_rows = rows;
}

// The whole blocking read counts as device_a: its wait for segment A and its transfer are not timed apart. An event
// recorded after A and waited on before the read split them, but cost ~130-190 µs per readback (002-ENGINE/PERF/
// BREAKDOWN runs-log); after a sync_segments Finish the read is the transfer alone.
void Runtime::read_staging(Shape& s, int rows) {
    s.x_host_ready = false;
    s.scores_only = s.scores.has_value() && rows >= kScoresReadRows;
    if (!s.scores_only) {
        read_staging_rows(s, rows);
        return;
    }
    perf::Breakdown* bd = config.breakdown;
    {
        const perf::Scope dispatch(bd, perf::Part::dispatch);
        copy_scores(s);
    }
    const std::size_t bytes = static_cast<std::size_t>(rows) * s.experts * sizeof(float);
    perf::count_readback(bd, bytes);
    const bool sync = bd != nullptr && bd->sync_segments();
    const perf::Scope read(
        bd,
        sync ? perf::Part::sync : perf::Part::device_a,
        sync ? std::optional(perf::SubPart::sync_l1_read) : std::nullopt);
    ttnn::copy_to_host(
        device.mesh_command_queue(0),
        *s.scores,
        reinterpret_cast<std::byte*>(s.scores_host.data()),
        tt::tt_metal::BufferRegion(0, bytes));
}

// Whole rows at the Shape's R: its program does not depend on the valid-row count, and capture() compiles it at open.
void Runtime::copy_scores(Shape& s) {
    const auto R = static_cast<std::uint32_t>(s.R);
    const auto width = static_cast<std::uint32_t>(s.staging_width);
    const auto first = static_cast<std::uint32_t>(s.staging_width - s.experts);
    (void)ttnn::slice(
        s.program->staging(),
        std::array<std::uint32_t, 4>{0, 0, 0, first},
        std::array<std::uint32_t, 4>{1, 1, R, width},
        std::array<std::uint32_t, 4>{1, 1, 1, 1},
        std::nullopt,
        s.scores);
}

void Runtime::read_staging_rows(Shape& s, int rows) {
    perf::Breakdown* bd = config.breakdown;
    const std::size_t bytes = static_cast<std::size_t>(rows) * s.staging_width * sizeof(float);
    perf::count_readback(bd, bytes);
    const bool sync = bd != nullptr && bd->sync_segments();
    const perf::Scope read(
        bd,
        sync ? perf::Part::sync : perf::Part::device_a,
        sync ? std::optional(perf::SubPart::sync_l1_read) : std::nullopt);
    ttnn::copy_to_host(
        device.mesh_command_queue(0),
        s.program->staging(),
        reinterpret_cast<std::byte*>(s.staging_host.data()),
        tt::tt_metal::BufferRegion(0, bytes));
}

void Runtime::segment(Shape& s, SegmentId id) {
    s.env.variant = id.variant;
    switch (id.kind) {
        case SegmentId::Kind::A: s.program->segment_a(id.layer, s.hooks); break;
        case SegmentId::Kind::B: s.program->segment_b(id.layer, s.hooks); break;
        case SegmentId::Kind::H: s.program->segment_h(s.hooks); break;
        case SegmentId::Kind::AB: {
            const int v = id.variant >= 1 ? id.variant : 1;
            s.env.variant = v;
            s.program->segment_ab(id.layer, s.hooks, v);
            break;
        }
        case SegmentId::Kind::U: {
            const int fast_v = unified_fast_variant(id.variant);
            const int h_variant = unified_head_variant(id.variant);
            s.env.variant = fast_v;
            s.env.h_logits = false;
            for (int layer = 0; layer < moe_shape.backbone_layers; ++layer) {
                s.program->segment_ab(layer, s.hooks, fast_v);
            }
            s.program->ffn_tail_fast_last(s.hooks);
            s.env.variant = h_variant;
            s.env.h_logits = h_variant == 1;
            s.program->head_only();
            break;
        }
        case SegmentId::Kind::D_A: drafter_program->segment_a(); break;
        case SegmentId::Kind::D_B: drafter_program->segment_b(s.hooks); break;
        case SegmentId::Kind::D_H: drafter_program->segment_h(s.hooks); break;
        case SegmentId::Kind::D_F: drafter_program->segment_fill(); break;
    }
}

void Runtime::run(const Step& step) {
    verify.check_can_run();
    const int R = check_step(step, positions, config, vocab);
    const std::vector<int> restarted = restarted_sessions(step);
    for (const int session : restarted) {
        reset(session);
    }
    Shape& s = shape(R);
    perf::Breakdown* bd = config.breakdown;
    if (bd != nullptr) {
        bd->step();
    }
    const int rows = static_cast<int>(step.tokens.size());
    s.env.rows = rows;
    ++s.env.step;
    s.env.points = sink;
    last_shape = nullptr;
    if (sink != nullptr) {
        sink->step_begin(step);
    }
    if (engram != nullptr) {
        engram->begin(step);
    }
    moe.begin(step);
    step_sequence.clear();
    recording_sequence = true;
    struct StopRecording {
        Runtime& rt;
        ~StopRecording() { rt.recording_sequence = false; }
    } stop_recording{*this};
    const int n_layers = moe_shape.backbone_layers;
    const bool replay = replays(R, replay_on, sink != nullptr);
    bool all_decode_or_verify = rows >= 1 && rows <= kMaxFastPathRows;
    for (int r = 0; r < rows && all_decode_or_verify; ++r) {
        const Mode m = !step.modes.empty() ? step.modes[static_cast<std::size_t>(r)] : step.mode;
        all_decode_or_verify = (m == Mode::Decode || m == Mode::Verify);
    }
    const bool decode_fast_shape = R == kDecodeRows && all_decode_or_verify;
    const int fast_variant = decode_fast_shape ? fast_path_variant(rows) : 1;
    fast_layers.assign(static_cast<std::size_t>(n_layers), 0);
    if (decode_fast_shape && sink == nullptr && config.moe_fast_path) {
        for (int layer = 0; layer < n_layers; ++layer) {
            fast_layers[static_cast<std::size_t>(layer)] =
                (moe.is_fast_path(layer) && moe.fast_path_bindings(layer, fast_variant).has_value()) ? 1U : 0U;
        }
    }
    const int h_variant = (R == kDecodeRows && (step.logits != Logits::None || step.head_logits)) ? 1 : 0;
    const bool all_fast = std::all_of(fast_layers.begin(), fast_layers.end(), [](std::uint8_t v) { return v != 0; });
    const SegmentId u{
        .kind = SegmentId::Kind::U, .layer = n_layers, .variant = unified_variant(fast_variant, h_variant)};
    const SegmentId ab0{.kind = SegmentId::Kind::AB, .layer = 0, .variant = fast_variant};
    const bool unified = decode_fast_shape && rows <= R && replay && sink == nullptr && config.moe_fast_path &&
                         !config.moe_fast_path_verify && all_fast && traces.has(u);
    const bool ab0_replay = rows <= R && !unified && replay && sink == nullptr && config.moe_fast_path &&
                            !config.moe_fast_path_verify && fast_layers[0] != 0 && traces.has(ab0);
    const bool layer0_fast_replay = unified || ab0_replay;
    const bool use_demb = layer0_fast_replay && device_embedding != nullptr;
    const bool use_dpos = layer0_fast_replay && rows == 1;

    last_first_row = 0;
    if (rows > R) {
        dpos_state.invalidate();
        sweep(step, s);
    } else {
        if (use_demb) {
            check_token_ids(step.tokens, vocab);
        }
        const int step_session = step.sessions.empty() ? 0 : step.sessions[0];
        const std::int64_t step_pos = step.positions.empty() ? step.start_pos : step.positions[0];
        const bool seed_dpos = use_dpos && !dpos_state.can_reuse(step_session, step_pos);
        {
            const perf::Scope compute(bd, perf::Part::sync, perf::SubPart::sync_p_compute);
            s.program->tables(std::span(&step, 1));
            if (R == kDecodeRows) {
                s.program->prepare_step_inputs({
                    .use_demb = use_demb,
                    .use_dpos = use_dpos,
                    .seed_dpos = seed_dpos,
                    .dpos_seed = static_cast<std::uint32_t>(step_pos),
                    .tokens = step.tokens,
                    .pad_token_id = static_cast<std::uint32_t>(vocab),
                });
            }
        }
        if (!use_dpos) {
            dpos_state.invalidate();
        }
        {
            const perf::Scope write_p(bd, perf::Part::sync, perf::SubPart::sync_p_write);
            std::uint64_t p_bytes = 0;
            const std::size_t n = s.program->write_tables(0, &p_bytes);
            perf::count_writes(bd, perf::Write::p, n, p_bytes);
        }
        if (use_demb) {
            s.e0_rows = rows;
        } else {
            const perf::Scope upload_e0(bd, perf::Part::sync, perf::SubPart::sync_e0);
            write_e0(s, step.tokens);
        }
        s.env.point("embed", -1, s.program->e0());

        // A point sink is the eager mode: its points and runs_layer are host calls inside the segments.
        const bool sync_segments = bd != nullptr && bd->sync_segments();
        const bool overlap_b =
            !replay && R > kDecodeRows && !sync_segments && s.scores.has_value() && rows >= kScoresReadRows;
        std::uint64_t fast_layers_mask = 0;
        if (unified) {
            if (engram != nullptr) {
                for (const int layer : engram_layers) {
                    engram->upload(step, layer);
                    record_upload(layer);
                }
            }
            run_segment(s, u, replay);
            if (use_dpos) {
                dpos_state.record(step_session, step_pos);
            }
            for (int layer = 0; layer < n_layers; ++layer) {
                fast_layers_mask |= std::uint64_t{1} << layer;
                moe.device_routed(layer);
            }
            perf::mark(bd, n_layers - 1, perf::Event::a_next_enqueued);
        }
        for (int layer = 0; !unified && layer < n_layers; ++layer) {
            bool fast = fast_layers[static_cast<std::size_t>(layer)] != 0;
            const bool prev_fast = layer == 0 || fast_layers[static_cast<std::size_t>(layer - 1)] != 0;
            const SegmentId ab{.kind = SegmentId::Kind::AB, .layer = layer, .variant = fast_variant};
            if (fast && replay && !config.moe_fast_path_verify && prev_fast && traces.has(ab)) {
                fast_layers_mask |= std::uint64_t{1} << layer;
                if (engram_layer(layer)) {
                    engram->upload(step, layer);
                    record_upload(layer);
                }
                run_segment(s, ab, replay);
                if (layer == 0 && use_dpos) {
                    dpos_state.record(step_session, step_pos);
                }
                if (layer > 0) {
                    perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
                }
                moe.device_routed(layer);
                perf::mark(bd, layer, perf::Event::b_enqueued);
                continue;
            }
            // Traced A_L stays single-capture at m_live_cap = 1; for rows > 1 under replay without AB_L(fast_variant),
            // fall back cleanly to host routing (and clear fast_layers[layer] so layer + 1 sees !prev_fast).
            const bool eager_multi_row_fast = fast && rows > 1 && (!replay || config.moe_fast_path_verify);
            if (fast && rows > 1 && !eager_multi_row_fast) {
                fast = false;
                fast_layers[static_cast<std::size_t>(layer)] = 0;
            }
            if (engram_layer(layer)) {
                engram->upload(step, layer);
                record_upload(layer);
            }
            if (eager_multi_row_fast) {
                run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer, .variant = fast_variant}, /*replay=*/false);
            } else {
                run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer}, replay);
            }
            if (layer > 0) {
                perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
            }
            // Fast-path Layer (015-QW4-PERF/MOE/FAST-PATH, MULTI-ROW): A_L's route_topk wrote the layer's picks and
            // compact tables on device; skip the blocking readback and host routing and replay B_L(fast_variant).
            if (fast) {
                fast_layers_mask |= std::uint64_t{1} << layer;
                if (config.moe_fast_path_verify) {
                    read_staging(s, rows);
                    perf::landed(bd, layer);
                    route_rows(s, layer, rows);
                    perf::mark(bd, layer, perf::Event::picks);
                    verify_fast_path(s, layer, rows, fast_variant);
                }
                moe.device_routed(layer);
                run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer, .variant = fast_variant}, replay);
                perf::mark(bd, layer, perf::Event::b_enqueued);
                continue;
            }
            if (overlap_b) {
                // Non-blocking scores read + event, then enqueue shared_expert on CQ0 before waiting for the scores:
                // shared_expert starts on the device as soon as the DMA read ends, overlapping its device execution
                // with route_rows + moe.route without paying shared_expert's host dispatch on the critical path.
                s.x_host_ready = false;
                s.scores_only = true;
                {
                    const perf::Scope dispatch(bd, perf::Part::dispatch);
                    copy_scores(s);
                }
                auto& cq0 = device.mesh_command_queue(0);
                const std::size_t scores_bytes = static_cast<std::size_t>(rows) * s.experts * sizeof(float);
                perf::count_readback(bd, scores_bytes);
                ttnn::copy_to_host(
                    cq0,
                    *s.scores,
                    reinterpret_cast<std::byte*>(s.scores_host.data()),
                    tt::tt_metal::BufferRegion(0, scores_bytes),
                    false);
                const auto scores_ready = cq0.enqueue_record_event_to_host();
                struct SyncOnExit {
                    const tt::tt_metal::distributed::MeshEvent& ev;
                    bool synced = false;
                    ~SyncOnExit() {
                        if (!synced) {
                            try {
                                tt::tt_metal::distributed::EventSynchronize(ev);
                            } catch (...) {
                            }
                        }
                    }
                } scores_guard{scores_ready};
                if (segment_b_hook) {
                    segment_b_hook(layer);
                }
                {
                    const perf::Scope dispatch(bd, perf::Part::dispatch);
                    s.program->segment_b_shared(layer);
                }
                {
                    const perf::Scope wait(bd, perf::Part::device_a);
                    tt::tt_metal::distributed::EventSynchronize(scores_ready);
                    scores_guard.synced = true;
                }
            } else {
                read_staging(s, rows);
            }
            perf::landed(bd, layer);
            route_rows(s, layer, rows);
            perf::mark(bd, layer, perf::Event::picks);
            const MoeInput in = moe_input(step, s, layer, rows);
            const int variant = moe.route(in);
            if (overlap_b) {
                s.env.variant = variant;
                const perf::Scope dispatch(bd, perf::Part::dispatch);
                s.program->segment_b_hot(layer, s.hooks);
            } else {
                run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer, .variant = variant}, replay);
            }
            perf::mark(bd, layer, perf::Event::b_enqueued);
            moe.cold(in);
        }
        if (!unified) {
            run_segment(s, {.kind = SegmentId::Kind::H, .layer = n_layers, .variant = h_variant}, replay);
            perf::mark(bd, n_layers - 1, perf::Event::a_next_enqueued);
        }
        if (fast_layers_mask != 0) {
            moe.enqueue_picks(fast_layers_mask);
        }
        if (config.drafter_fill) {
            if (R == kDecodeRows) {
                fill_decode_step(step, s, replay);
            } else {
                fill_chunk(step, s, /*single_chunk=*/true);
            }
        }
    }
    if (engram != nullptr) {
        engram->end(step);
    }
    moe.end(step);
    if (sink != nullptr) {
        sink->step_end();
    }
    advance_positions(step, positions);
    verify.record_step(step);
    last_tokens.assign(step.tokens.begin(), step.tokens.end());
    last_sessions.assign(step.sessions.begin(), step.sessions.end());
    last_positions.assign(step.positions.begin(), step.positions.end());
    last_modes.assign(step.modes.begin(), step.modes.end());
    last_logit_rows.assign(step.logit_rows.begin(), step.logit_rows.end());
    last_step = Step{
        .mode = step.mode,
        .tokens = last_tokens,
        .start_pos = step.start_pos,
        .logits = step.logits,
        .sessions = last_sessions,
        .positions = last_positions,
        .modes = last_modes,
        .logit_rows = last_logit_rows};
    last_shape = &s;
    for (auto& ds : drafter_sessions) {
        ds.pending_draft = false;
    }
    last_step_info.has_step = true;
    last_step_info.is_chunk = (R > kDecodeRows);
    last_step_info.valid_rows = rows;
    if (R == kDecodeRows) {
        last_step_info.row_session.resize(static_cast<std::size_t>(rows));
        last_step_info.row_pos.resize(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            last_step_info.row_session[ur] = step.sessions.empty() ? 0 : step.sessions[ur];
            last_step_info.row_pos[ur] = step.positions.empty() ? step.start_pos + r : step.positions[ur];
        }
    } else {
        last_step_info.row_session.clear();
        last_step_info.row_pos.clear();
    }
}

// Under sync_segments a Finish after every segment, its device time per kind and per layer.
void Runtime::run_segment(Shape& s, SegmentId id, bool replay) {
    if (recording_sequence) {
        step_sequence.push_back(name(id));
    }
    if (id.kind == SegmentId::Kind::H) {
        s.env.variant = id.variant;
        s.env.h_logits = (id.variant == 1);
    } else if (id.kind == SegmentId::Kind::U) {
        s.env.variant = unified_fast_variant(id.variant);
        s.env.h_logits = (unified_head_variant(id.variant) == 1);
    }
    perf::Breakdown* bd = config.breakdown;
    const bool sync_segments = bd != nullptr && bd->sync_segments();
    const auto t0 = sync_segments ? bd->now() : perf::Breakdown::Clock::time_point{};
    {
        const perf::Scope dispatch(bd, perf::Part::dispatch);
        if (replay && traces.has(id)) {
            traces.replay(id);
            perf::count_replay(bd);
        } else {
            segment(s, id);
        }
    }
    if (!sync_segments) {
        return;
    }
    const perf::Part kind = (id.kind == SegmentId::Kind::A || id.kind == SegmentId::Kind::D_A)   ? perf::Part::device_a
                            : (id.kind == SegmentId::Kind::B || id.kind == SegmentId::Kind::D_B) ? perf::Part::device_b
                                                                                                 : perf::Part::device_h;
    {
        const perf::Scope wait(bd, kind);
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    bd->add_segment(kind, id.layer, std::chrono::duration<double, std::milli>(bd->now() - t0).count());
}

void Runtime::route_rows(Shape& s, int layer, int rows) {
    const perf::Scope routing(config.breakdown, perf::Part::routing, perf::SubPart::routing_pick);
    const std::size_t p = static_cast<std::size_t>(rows) * static_cast<std::size_t>(moe_shape.k);
    const std::size_t alts = static_cast<std::size_t>(rows) * static_cast<std::size_t>(config.alternates);
    s.program->router(layer).pick(
        layer,
        s.scores_only ? std::span<const float>(s.scores_host).first(rows * s.experts)
                      : std::span<const float>(s.staging_host).first(rows * s.staging_width),
        rows,
        std::span(s.picks).first(p),
        std::span(s.weights).first(p),
        std::span(s.alternates).first(alts),
        std::span(s.alternate_weights).first(alts));
}

// Config::moe_fast_path_verify: compares the layer's device picks_out records and slot map against the host picks
// `s.picks`/`s.weights` just routed by route_rows. std::runtime_error on any mismatch, else counts the verified layer.
void Runtime::verify_fast_path(Shape& s, int layer, int rows, int variant) {
    const auto fail = [&](const std::string& what) {
        throw std::runtime_error("LayerStack: Fast-path verify at layer " + std::to_string(layer) + ": " + what);
    };
    if (moe_shape.k != 8) {
        fail("moe_fast_path_verify requires k == 8, got " + std::to_string(moe_shape.k));
    }
    const std::optional<FastPathBindings> b = moe.fast_path_bindings(layer, variant);
    if (!b.has_value() || b->picks_out == nullptr || b->slot_map == nullptr) {
        fail("no fast_path_bindings for this layer");
    }
    const int cap = fast_path_cap(variant);
    constexpr std::size_t kPicksBytes = 16U * sizeof(std::uint32_t);        // [1, 1, 16] UINT32 record
    constexpr std::size_t kSlotMapRowBytes = 256U * sizeof(std::uint16_t);  // [256] UINT16 row
    std::vector<std::uint32_t> words(static_cast<std::size_t>(rows) * 16U, 0U);
    std::array<std::uint16_t, 256> slot_row{};
    auto& cq0 = device.mesh_command_queue(0);
    ttnn::copy_to_host(
        cq0,
        *b->picks_out,
        reinterpret_cast<std::byte*>(words.data()),
        tt::tt_metal::BufferRegion(
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(cap) * kPicksBytes,
            static_cast<std::size_t>(rows) * kPicksBytes));
    ttnn::copy_to_host(
        cq0,
        *b->slot_map,
        reinterpret_cast<std::byte*>(slot_row.data()),
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(layer) * kSlotMapRowBytes, kSlotMapRowBytes));
    for (int r = 0; r < rows; ++r) {
        const std::size_t wbase = static_cast<std::size_t>(r) * 16U;
        const std::size_t pbase = static_cast<std::size_t>(r) * 8U;
        for (int j = 0; j < 8; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const std::uint16_t expert =
                static_cast<std::uint16_t>((words[wbase + (uj / 2)] >> ((j & 1) * 16)) & 0xFFFFU);
            const std::uint16_t slot =
                static_cast<std::uint16_t>((words[wbase + 4U + (uj / 2)] >> ((j & 1) * 16)) & 0xFFFFU);
            const std::uint32_t weight_bits = words[wbase + 8U + uj];
            const int want_expert = s.picks[pbase + uj];
            const float want_weight = s.weights[pbase + uj];
            if (static_cast<int>(expert) != want_expert) {
                fail(
                    "row " + std::to_string(r) + " rank " + std::to_string(j) + ": expert_id " +
                    std::to_string(expert) + " != host " + std::to_string(want_expert));
            }
            if (want_expert < 0 || want_expert >= 256) {
                fail(
                    "row " + std::to_string(r) + " rank " + std::to_string(j) + ": host expert " +
                    std::to_string(want_expert) + " outside 0..255");
            }
            const std::uint16_t want_slot = slot_row[static_cast<std::size_t>(want_expert)];
            if (slot != want_slot) {
                fail(
                    "row " + std::to_string(r) + " rank " + std::to_string(j) + ": slot " + std::to_string(slot) +
                    " != slot_map[" + std::to_string(want_expert) + "] " + std::to_string(want_slot));
            }
            if (weight_bits != std::bit_cast<std::uint32_t>(want_weight)) {
                fail(
                    "row " + std::to_string(r) + " rank " + std::to_string(j) + ": weight bits " +
                    std::to_string(weight_bits) + " != host " +
                    std::to_string(std::bit_cast<std::uint32_t>(want_weight)));
            }
        }
    }
    ++fast_path_verified;
}

MoeInput Runtime::moe_input(
    const Step& step, Shape& s, int layer, int rows, bool picked, int chunk_, int chunks_, int first_row) {
    const int k = moe_shape.k;
    const std::size_t p = picked ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) : 0;
    const std::size_t alts = picked ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(config.alternates) : 0;
    std::function<std::span<const bfloat16>()> x_host;
    if (picked) {
        // The staged x rows, copied out of the readback on first use (valid until the next readback); after a
        // scores-only readback the whole rows are read first: the staging tensor holds them until the next segment A.
        x_host = [this, &s, rows, dim = static_cast<std::size_t>(moe_shape.dim)] {
            if (!s.x_host_ready) {
                if (s.scores_only) {
                    read_staging_rows(s, rows);
                }
                for (std::size_t i = 0; i < static_cast<std::size_t>(rows); ++i) {
                    std::memcpy(&s.x_host[i * dim], &s.staging_host[i * s.staging_width], dim * sizeof(bfloat16));
                }
                s.x_host_ready = true;
            }
            return std::span<const bfloat16>(s.x_host).first(rows * dim);
        };
    }
    ttnn::Tensor* routed_l1 = nullptr;
    if (s.R == kDecodeRows && !s.program->env().gr_points_active()) {
        models::qwen4::Buffers& b = s.program->buffers();
        if (b.routed_l1.has_value() && b.handoff.routed_writes_l1) {
            routed_l1 = &*b.routed_l1;
        }
    }
    return MoeInput{
        .step = step,
        .layer = layer,
        .rows = rows,
        .k = k,
        .picks = std::span<const std::int32_t>(s.picks).first(p),
        .weights = std::span<const float>(s.weights).first(p),
        .x_host = std::move(x_host),
        .alternates = std::span<const std::int32_t>(s.alternates).first(alts),
        .alternate_weights = std::span<const float>(s.alternate_weights).first(alts),
        .chunk = chunk_,
        .chunks = chunks_,
        .first_row = first_row,
        .routed_l1 = routed_l1};
}

// docs/architecture.md § 3.2 Prefill Sweep, steps 1-5: per layer every chunk's tables, E0 or Cold sum, Engram rows,
// segment A, readback and route; then every chunk's segment B; then the layer's one `cold`. After layer 39 only the
// last chunk's Cold sum and segment H. Each chunk runs on its own tensor set (§ 4.4), with the host tables, E0 rows
// and Engram rows of its chunk step.
void Runtime::sweep(const Step& step, Shape& s) {
    perf::Breakdown* bd = config.breakdown;
    const int R = s.R;
    const std::vector<SweepChunk> cut = sweep_chunks(step, R);  // views of `step`: this call only
    const int W = static_cast<int>(cut.size());
    if (W > s.program->chunk_sets()) {
        throw std::logic_error(
            "LayerStack: a sweep of " + std::to_string(W) + " chunks, " + std::to_string(s.program->chunk_sets()) +
            " chunk sets");
    }
    {
        const perf::Scope upload(bd, perf::Part::sync, perf::SubPart::sync_p_compute);
        chunk_steps.clear();
        for (const SweepChunk& ch : cut) {
            chunk_steps.push_back(ch.step);
        }
        s.program->tables(chunk_steps);
    }
    // Chunk 0's set and no carry copies again when the call ends, by an exception too.
    struct Unbind {
        Shape& s;
        ~Unbind() {
            s.program->bind_chunk(0);
            s.env.chunk = 0;
            s.env.chunks = 1;
        }
    } unbind{s};
    s.env.chunks = W;
    const auto bind = [&](int c) {
        s.program->bind_chunk(c);
        s.env.chunk = c;
        s.env.rows = cut[static_cast<std::size_t>(c)].rows;
        if (sink != nullptr) {
            sink->chunk_begin(cut[static_cast<std::size_t>(c)].first_row);
        }
    };
    // Chunk c's MoeInput: with picks only after its routing, which the next chunk's overwrites.
    const auto chunk_input = [&](int layer, int c, bool picked) {
        const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
        return moe_input(step, s, layer, ch.rows, picked, c, W, ch.first_row);
    };

    for (int layer = 0; layer < moe_shape.backbone_layers; ++layer) {
        for (int c = 0; c < W; ++c) {
            const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
            bind(c);
            {
                const perf::Scope write_p(bd, perf::Part::sync, perf::SubPart::sync_p_write);
                std::uint64_t p_bytes = 0;
                const std::size_t n = s.program->write_tables(c, &p_bytes);
                perf::count_writes(bd, perf::Write::p, n, p_bytes);
            }
            if (layer == 0) {
                const perf::Scope upload_e0(bd, perf::Part::sync, perf::SubPart::sync_e0);
                write_e0(s, ch.step.tokens);
            }
            if (layer == 0) {
                s.env.point("embed", -1, s.program->e0());
            } else {
                moe.cold_sum(chunk_input(layer - 1, c, false));
            }
            if (engram_layer(layer)) {
                engram->upload(step, layer, ch.first_row, ch.rows);
                record_upload(layer);
            }
            run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer}, false);
            if (layer > 0) {
                perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
            }
            read_staging(s, ch.rows);
            perf::landed(bd, layer);
            route_rows(s, layer, ch.rows);
            perf::mark(bd, layer, perf::Event::picks);
            if (moe.route(chunk_input(layer, c, true)) != 0) {
                throw std::logic_error("LayerStack: the MoE hook chose a segment B variant at the chunk shape");
            }
        }
        for (int c = 0; c < W; ++c) {
            bind(c);
            run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer}, false);
        }
        perf::mark(bd, layer, perf::Event::b_enqueued);
        moe.cold(chunk_input(layer, W - 1, true));
    }
    if (config.drafter_fill) {
        const int last_layer = moe_shape.backbone_layers - 1;
        for (int c = 0; c < W; ++c) {
            const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
            bind(c);
            moe.cold_sum(chunk_input(last_layer, c, false));
            {
                const perf::Scope dispatch(bd, perf::Part::dispatch);
                s.program->ffn_tail_last(s.hooks);
            }
            if (c == W - 1) {
                {
                    const perf::Scope dispatch(bd, perf::Part::dispatch);
                    s.program->head_only();
                }
                perf::mark(bd, last_layer, perf::Event::a_next_enqueued);
            }
            fill_chunk(ch.step, s, /*single_chunk=*/false);
        }
    } else {
        // The other chunks' layer-39 output reaches nothing: no logits, and attention wrote their KV rows.
        bind(W - 1);
        moe.cold_sum(chunk_input(moe_shape.backbone_layers - 1, W - 1, false));
        run_segment(s, {.kind = SegmentId::Kind::H, .layer = moe_shape.backbone_layers}, false);
        perf::mark(bd, moe_shape.backbone_layers - 1, perf::Event::a_next_enqueued);
    }
    last_first_row = cut.back().first_row;
}

void Runtime::fill_chunk(const Step& step, Shape& s, bool single_chunk) {
    if (step.mode != Mode::Prefill || drafter_prefill == nullptr) {
        return;
    }
    const int session = step.sessions.empty() ? 0 : step.sessions[0];
    const std::int64_t start_pos = step.positions.empty() ? step.start_pos : step.positions[0];
    const int rows = static_cast<int>(step.tokens.size());
    const models::qwen4::ChunkFillPlan plan = models::qwen4::plan_chunk_fill(session, start_pos, rows, s.R);
    if (plan.fill_rows > 0 && (!single_chunk || plan.token_offset > 0)) {
        write_e0(
            s,
            step.tokens.subspan(static_cast<std::size_t>(plan.token_offset), static_cast<std::size_t>(plan.fill_rows)));
    }
    drafter_prefill->run(plan);
}

void Runtime::fill_decode_step(const Step& step, Shape& s, bool replay) {
    const models::qwen4::DecodeFillPlan plan = models::qwen4::plan_decode_fill(step, config.sessions);
    if (!plan.has_prefill) {
        return;
    }
    drafter_program->set_fill_tables(plan);
    drafter_program->write_tables();
    run_segment(s, {.kind = SegmentId::Kind::D_F, .layer = drafter_program->layer()}, replay);
}

void Runtime::keep_pending(int session, int row) {
    if (drafter_program == nullptr) {
        throw std::logic_error("LayerStack::keep_pending: the recipe has no Drafter layer");
    }
    if (last_shape == nullptr) {
        throw std::logic_error("LayerStack::keep_pending: no step has run");
    }
    if (session < 0 || session >= config.sessions) {
        throw std::invalid_argument(
            "LayerStack::keep_pending: session " + std::to_string(session) + " is outside [0, " +
            std::to_string(config.sessions) + ")");
    }
    const int total_rows = static_cast<int>(last_step.tokens.size());
    const int local_row = row - last_first_row;
    if (row < last_first_row || row >= total_rows || local_row >= last_shape->R) {
        throw std::invalid_argument(
            "LayerStack::keep_pending: row " + std::to_string(row) + " is outside [" + std::to_string(last_first_row) +
            ", " + std::to_string(total_rows) + ")");
    }
    const auto R = static_cast<std::size_t>(last_shape->R);
    std::fill_n(keep_pending_host.begin(), R, ops::skip_row);
    keep_pending_host[static_cast<std::size_t>(local_row)] = static_cast<std::uint32_t>(session);
    ttnn::Tensor& map = keep_pending_maps.at(last_shape->R);
    ttnn::copy_to_device(
        device.mesh_command_queue(0),
        reinterpret_cast<const std::byte*>(keep_pending_host.data()),
        map,
        tt::tt_metal::BufferRegion(0, R * sizeof(std::uint32_t)));
    ops::read_tile_rows(last_shape->program->buffers().streams, map, drafter_program->pending_row().tensor(), 0);
}

class Runtime::DrafterImpl final : public Drafter {
public:
    explicit DrafterImpl(Runtime& rt) : rt_(rt) {}

    void catch_up(std::span<const CatchUp> parts) override {
        models::qwen4::validate_catch_up(parts, rt_.last_step_info, rt_.config.sessions, rt_.positions);
        if (parts.empty()) {
            return;
        }
        rt_.drafter_qsa_rows.clear();
        rt_.drafter_head_rows.clear();
        rt_.drafter_from_pending.clear();

        std::array<bool, kDecodeRows> used{};
        for (const CatchUp& p : parts) {
            if (!p.from_pending) {
                for (int i = 0; i < p.rows; ++i) {
                    used[static_cast<std::size_t>(p.first_row + i)] = true;
                }
            }
        }
        std::array<int, kDecodeRows> part_last_row{};
        std::array<std::int64_t, kDecodeRows> part_last_pos{};

        int min_row = kDecodeRows;
        int max_row = -1;
        int head_session = -1;
        std::uint64_t head_pos = 0;
        const std::size_t row_bytes = rt_.embedding->row_bytes();
        for (std::size_t pi = 0; pi < parts.size(); ++pi) {
            const CatchUp& p = parts[pi];
            if (p.from_pending) {
                int dev_row = 0;
                while (dev_row < kDecodeRows && used[static_cast<std::size_t>(dev_row)]) {
                    ++dev_row;
                }
                used[static_cast<std::size_t>(dev_row)] = true;
                const std::int64_t pos = rt_.positions[static_cast<std::size_t>(p.session)] - 1;
                min_row = std::min(min_row, dev_row);
                max_row = std::max(max_row, dev_row);
                rt_.drafter_from_pending.emplace_back(p.session, dev_row);
                rt_.drafter_qsa_rows.push_back(models::qwen4::QsaRow{.row = dev_row, .session = p.session, .pos = pos});
                const std::int32_t tok = p.next_tokens[0];
                rt_.embedding->gather(
                    std::span(&tok, 1),
                    std::span(rt_.drafter_e0_host).subspan(static_cast<std::size_t>(dev_row) * row_bytes, row_bytes));
                if (p.draft) {
                    rt_.drafter_head_rows.push_back(dev_row);
                    head_session = p.session;
                    head_pos = static_cast<std::uint64_t>(pos);
                }
                part_last_row[pi] = dev_row;
                part_last_pos[pi] = pos;
                continue;
            }
            for (int i = 0; i < p.rows; ++i) {
                const int dev_row = p.first_row + i;
                min_row = std::min(min_row, dev_row);
                max_row = std::max(max_row, dev_row);
                rt_.drafter_qsa_rows.push_back(models::qwen4::QsaRow{
                    .row = dev_row,
                    .session = p.session,
                    .pos = rt_.last_step_info.row_pos[static_cast<std::size_t>(dev_row)]});
                const std::int32_t tok = p.next_tokens[static_cast<std::size_t>(i)];
                rt_.embedding->gather(
                    std::span(&tok, 1),
                    std::span(rt_.drafter_e0_host).subspan(static_cast<std::size_t>(dev_row) * row_bytes, row_bytes));
            }
            const int last_r = p.first_row + p.rows - 1;
            part_last_row[pi] = last_r;
            part_last_pos[pi] = rt_.last_step_info.row_pos[static_cast<std::size_t>(last_r)];
            if (p.draft) {
                rt_.drafter_head_rows.push_back(last_r);
                head_session = p.session;
                head_pos = static_cast<std::uint64_t>(part_last_pos[pi]);
            }
        }

        const models::qwen4::DrafterStepPlan plan{
            .h_source = models::qwen4::DrafterStepPlan::Source::backbone,
            .qsa_rows = rt_.drafter_qsa_rows,
            .head_rows = rt_.drafter_head_rows,
            .save_out = true,
            .from_session_pending = rt_.drafter_from_pending};
        run_drafter_step(plan, min_row, max_row, head_session, head_pos);

        std::size_t head_idx = 0;
        for (std::size_t pi = 0; pi < parts.size(); ++pi) {
            const CatchUp& p = parts[pi];
            auto& st = rt_.drafter_sessions[static_cast<std::size_t>(p.session)];
            st.last_row = part_last_row[pi];
            st.last_pos = part_last_pos[pi];
            st.pending_draft = p.draft;
            if (p.draft) {
                st.draft1 = static_cast<std::int32_t>(rt_.drafter_argmax_host[head_idx++]);
            }
        }
    }

    void draft(std::span<const int> sessions, int k, std::span<int32_t> out) override {
        models::qwen4::validate_draft(sessions, k, out.size(), rt_.drafter_sessions);
        if (sessions.empty()) {
            return;
        }
        const auto ku = static_cast<std::size_t>(k);
        for (std::size_t i = 0; i < sessions.size(); ++i) {
            out[i * ku] = rt_.drafter_sessions[static_cast<std::size_t>(sessions[i])].draft1;
        }
        if (k == 1) {
            return;
        }
        const std::size_t row_bytes = rt_.embedding->row_bytes();
        for (int step_i = 2; step_i <= k; ++step_i) {
            rt_.drafter_qsa_rows.clear();
            rt_.drafter_head_rows.clear();
            int min_row = kDecodeRows;
            int max_row = -1;
            int head_session = -1;
            std::uint64_t head_pos = 0;
            for (std::size_t i = 0; i < sessions.size(); ++i) {
                const int s = sessions[i];
                const auto& st = rt_.drafter_sessions[static_cast<std::size_t>(s)];
                const int dev_row = st.last_row;
                const std::int64_t pos = st.last_pos + (step_i - 1);
                min_row = std::min(min_row, dev_row);
                max_row = std::max(max_row, dev_row);
                rt_.drafter_qsa_rows.push_back(models::qwen4::QsaRow{.row = dev_row, .session = s, .pos = pos});
                rt_.drafter_head_rows.push_back(dev_row);
                head_session = s;
                head_pos = static_cast<std::uint64_t>(pos);
                const std::size_t ci = static_cast<std::size_t>(step_i - 2);
                const std::int32_t tok =
                    (ci < rt_.drafter_chain_tokens.size()) ? rt_.drafter_chain_tokens[ci] : out[(i * ku) + ci];
                rt_.embedding->gather(
                    std::span(&tok, 1),
                    std::span(rt_.drafter_e0_host).subspan(static_cast<std::size_t>(dev_row) * row_bytes, row_bytes));
            }
            const models::qwen4::DrafterStepPlan plan{
                .h_source = step_i == 2 ? models::qwen4::DrafterStepPlan::Source::pending
                                        : models::qwen4::DrafterStepPlan::Source::streams,
                .qsa_rows = rt_.drafter_qsa_rows,
                .head_rows = rt_.drafter_head_rows,
                .save_out = false};
            run_drafter_step(plan, min_row, max_row, head_session, head_pos);
            for (std::size_t i = 0; i < sessions.size(); ++i) {
                out[(i * ku) + static_cast<std::size_t>(step_i - 1)] =
                    static_cast<std::int32_t>(rt_.drafter_argmax_host[i]);
            }
        }
    }

private:
    void run_drafter_step(
        const models::qwen4::DrafterStepPlan& plan,
        int min_row,
        int max_row,
        int head_session,
        std::uint64_t head_pos) {
        Shape& dec = rt_.shape(kDecodeRows);
        auto& dp = *rt_.drafter_program;
        const int dlayer = dp.layer();
        const bool replay = replays(kDecodeRows, rt_.replay_on, rt_.sink != nullptr);
        dec.env.points = rt_.sink;
        dec.env.rows = max_row + 1;
        const bool want_fast =
            rt_.config.moe_fast_path && replay && rt_.sink == nullptr && rt_.drafter_head_rows.size() == 1;
        const bool device_routed = rt_.moe.drafter_step_begin(want_fast);

        dp.set_tables(plan);
        dp.write_tables();
        const std::size_t row_bytes = rt_.embedding->row_bytes();
        ttnn::copy_to_device(
            rt_.device.mesh_command_queue(0),
            rt_.drafter_e0_host.data() + (static_cast<std::size_t>(min_row) * row_bytes),
            dp.e0(),
            tt::tt_metal::BufferRegion(
                static_cast<std::size_t>(min_row) * row_bytes,
                static_cast<std::size_t>(max_row - min_row + 1) * row_bytes));

        rt_.run_segment(dec, {.kind = SegmentId::Kind::D_A, .layer = dlayer}, replay);
        if (rt_.drafter_head_rows.empty()) {
            return;
        }
        if (device_routed) {
            // Fast-path Drafter (015-QW4-PERF/MOE/DRAFTER-FAST): route_topk in D_A wrote picks_out[40] and the G=8
            // tables; skip staging readback and host routing, replay D_B v1, then enqueue the 64 B picks D2H before
            // the blocking argmax readback whose FIFO order lands it.
            rt_.run_segment(dec, {.kind = SegmentId::Kind::D_B, .layer = dlayer, .variant = 1}, replay);
            rt_.run_segment(dec, {.kind = SegmentId::Kind::D_H, .layer = dlayer}, replay);
            rt_.moe.drafter_enqueue_picks(head_session, head_pos);
            dp.head().read_drafter_argmax(
                std::span(rt_.drafter_argmax_host).first(static_cast<std::size_t>(dp.head_slots())));
            rt_.moe.cq0_finished();
            return;
        }
        const int max_head = *std::max_element(rt_.drafter_head_rows.begin(), rt_.drafter_head_rows.end());
        rt_.read_staging_rows(dec, max_head + 1);
        const int m = static_cast<int>(rt_.drafter_head_rows.size());
        const std::size_t sw = dec.staging_width;
        for (int i = 0; i < m; ++i) {
            const int r = rt_.drafter_head_rows[static_cast<std::size_t>(i)];
            std::memcpy(
                rt_.drafter_staging_packed.data() + (static_cast<std::size_t>(i) * sw),
                dec.staging_host.data() + (static_cast<std::size_t>(r) * sw),
                sw * sizeof(float));
        }
        const std::size_t k = static_cast<std::size_t>(rt_.moe_shape.k);
        const std::size_t total_picks = static_cast<std::size_t>(m) * k;
        dp.router().pick(
            dlayer,
            std::span<const float>(rt_.drafter_staging_packed).first(static_cast<std::size_t>(m) * sw),
            m,
            std::span(dec.picks).first(total_picks),
            std::span(dec.weights).first(total_picks),
            {},
            {});
        const Step dummy{.mode = Mode::Decode, .tokens = {}, .start_pos = 0, .logits = Logits::None};
        const MoeInput moe_in{
            .step = dummy,
            .layer = dlayer,
            .rows = m,
            .k = rt_.moe_shape.k,
            .picks = std::span<const std::int32_t>(dec.picks).first(total_picks),
            .weights = std::span<const float>(dec.weights).first(total_picks),
            .active_rows = rt_.drafter_head_rows};
        const int variant = rt_.moe.route(moe_in);
        rt_.run_segment(dec, {.kind = SegmentId::Kind::D_B, .layer = dlayer, .variant = variant}, replay);
        rt_.run_segment(dec, {.kind = SegmentId::Kind::D_H, .layer = dlayer}, replay);
        dp.head().read_drafter_argmax(
            std::span(rt_.drafter_argmax_host).first(static_cast<std::size_t>(dp.head_slots())));
        rt_.moe.cq0_finished();
    }

    Runtime& rt_;
};

std::unique_ptr<Drafter> Runtime::make_drafter_iface() { return std::make_unique<DrafterImpl>(*this); }

}  // namespace detail

LayerStack::LayerStack(std::unique_ptr<detail::Runtime> runtime) : runtime_(std::move(runtime)) {}
// The program cache keeps each compiled program's kernel binaries in DRAM. Programs first compiled after MOE measured
// its "auto" budget (the warm-up, the captures, later shapes) take them out of the reserve, so left in the cache they
// would lower the next open's budget by bytes the reserve already covers (docs/architecture.md § 4.3).
LayerStack::~LayerStack() {
    ttnn::MeshDevice& device = runtime_->device;
    runtime_.reset();  // the traces, then the buffers
    try {
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        device.clear_program_cache();
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): a destructor; the device is reset after
    }
}

std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    const Config& config,
    std::unique_ptr<models::qwen4::Recipe> recipe,
    MoeHook& moe,
    EngramHook* engram) {
    return detail::open(device, gguf, config, std::move(recipe), moe, engram, nullptr);
}

std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device, const GgufSet& gguf, const Config& config, MoeHook& moe, EngramHook* engram) {
    return open(device, gguf, config, models::qwen4::open_recipe(gguf, config), moe, engram);
}

void LayerStack::run(const Step& step) { runtime_->run(step); }

void LayerStack::commit(int session, int rows) { runtime_->commit(session, rows); }

std::span<const float> LayerStack::logits() {
    {
        const perf::Scope wait(runtime_->config.breakdown, perf::Part::device_h);
        tt::tt_metal::distributed::Finish(runtime_->device.mesh_command_queue(0));
    }
    runtime_->moe.cq0_finished();
    if (runtime_->last_shape == nullptr) {
        return {};
    }
    return runtime_->last_shape->program->head().logits(runtime_->last_step);
}

std::vector<int32_t> LayerStack::sample(std::span<const RowSample> entries) {
    detail::Runtime& r = *runtime_;
    if (r.last_shape == nullptr) {
        throw std::logic_error("LayerStack::sample: no step has run");
    }
    const std::size_t words = (static_cast<std::size_t>(r.vocab) + 63) / 64;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::span<const std::uint64_t> allowed = entries[i].allowed;
        if (!allowed.empty() && allowed.size() != words) {
            throw std::invalid_argument(
                "LayerStack::sample: entry " + std::to_string(i) + " (row " + std::to_string(entries[i].row) +
                ") has a mask of " + std::to_string(allowed.size()) + " words; the vocabulary takes " +
                std::to_string(words));
        }
        check_penalties(entries[i].penalties, static_cast<std::size_t>(r.vocab));
    }
    const auto rows = static_cast<int>(r.last_step.tokens.size());
    const int h_row = r.last_first_row + r.last_shape->program->head_row();
    const SampleReads reads = plan_sample_reads(entries, rows, h_row, r.last_shape->R != kDecodeRows);
    // When HeadStage::sample issues a blocking copy_to_host on CQ0 (record or argmax readback), CQ0 FIFO order
    // already lands U and any preceding non-blocking copy_picks_out in one round-trip without a redundant Finish(cq0).
    const bool head_reads_cq0 =
        !entries.empty() && (reads.record_count > 0 || reads.ids_from != SampleReads::From::none);
    if (!head_reads_cq0) {
        const perf::Scope wait(r.config.breakdown, perf::Part::device_h);
        tt::tt_metal::distributed::Finish(r.device.mesh_command_queue(0));
    }
    std::vector<int32_t> out(entries.size());
    if (!entries.empty()) {
        r.last_shape->program->head().sample(entries, reads, out);
    }
    r.moe.cq0_finished();
    return out;
}

int32_t LayerStack::sample(
    const Sampling& sampling, int64_t index, std::span<const std::uint64_t> allowed, const Penalties& penalties) {
    if (runtime_->last_shape == nullptr) {
        throw std::logic_error("LayerStack::sample: no step has run");
    }
    const auto rows = static_cast<int>(runtime_->last_step.tokens.size());
    const RowSample entry{
        .row = rows - 1, .sampling = sampling, .index = index, .allowed = allowed, .penalties = penalties};
    return sample(std::span(&entry, 1))[0];
}

namespace {

void check_session(int session, int sessions, const char* what) {
    if (session < 0 || session >= sessions) {
        throw std::invalid_argument(
            std::string("LayerStack::") + what + ": session " + std::to_string(session) + " is outside [0, " +
            std::to_string(sessions) + ")");
    }
}

}  // namespace

void LayerStack::reset(int session) {
    check_session(session, runtime_->config.sessions, "reset");
    runtime_->reset(session);
}

void LayerStack::reset() { reset(0); }

int64_t LayerStack::position(int session) const {
    check_session(session, runtime_->config.sessions, "position");
    return runtime_->positions[static_cast<std::size_t>(session)];
}

int64_t LayerStack::position() const { return position(0); }

void LayerStack::read_rows(int session, int64_t first, int64_t end, std::span<std::byte> out) {
    check_session(session, runtime_->config.sessions, "read_rows");
    runtime_->verify.check_committed(session, "read_rows");
    runtime_->state().read_rows(session, first, end, out);
}

void LayerStack::write_rows(int session, int64_t first, int64_t end, std::span<const std::byte> in) {
    check_session(session, runtime_->config.sessions, "write_rows");
    runtime_->verify.check_committed(session, "write_rows");
    runtime_->state().write_rows(session, first, end, in);
}

void LayerStack::read_point(int session, int64_t R, std::span<std::byte> out, std::uint32_t source) {
    check_session(session, runtime_->config.sessions, "read_point");
    runtime_->verify.check_committed(session, "read_point");
    runtime_->state().read_point(session, R, out, source);
}

void LayerStack::restore(int session, int64_t R, std::span<const std::byte> point, std::uint32_t source) {
    detail::Runtime& r = *runtime_;
    check_session(session, r.config.sessions, "restore");
    if (R < 0 || R >= r.config.context_length) {
        throw std::invalid_argument(
            "LayerStack::restore: R " + std::to_string(R) + " is outside [0, " +
            std::to_string(r.config.context_length) + ")");
    }
    r.restore(session, R, point, source);
}

const MemoryReport& LayerStack::memory() const { return runtime_->report; }

Drafter& LayerStack::drafter() {
    if (!runtime_->drafter_iface) {
        throw std::logic_error("LayerStack::drafter: the recipe has no Drafter layer");
    }
    return *runtime_->drafter_iface;
}

void LayerStack::keep_pending(int session, int row) { runtime_->keep_pending(session, row); }

void LayerStack::set_point_sink(PointSink* sink) { runtime_->sink = sink; }

std::uint32_t LayerStack::qsa_block_stride() const {
    const auto* qsa = dynamic_cast<const models::qwen4::QsaState*>(runtime_->state().qsa.get());
    return qsa != nullptr ? static_cast<std::uint32_t>(qsa->S() / 4) : 0U;
}

void LayerStack::read_gdn_state(
    int session,
    const std::function<void(int layer, std::span<const float> recurrent, std::span<const float> conv)>& cb) const {
    check_session(session, runtime_->config.sessions, "read_gdn_state");
    runtime_->verify.check_committed(session, "read_gdn_state");
    const auto* gdn = dynamic_cast<const models::qwen4::GdnState*>(runtime_->state().gdn.get());
    if (gdn == nullptr) {
        return;
    }
    const int set = gdn->live_set(session);
    const auto& args = runtime_->recipe->args();
    std::vector<float> recurrent(32U * 128U * 128U);
    std::vector<float> conv(3U * 8192U);
    for (int layer = 0; layer < args.num_hidden_layers; ++layer) {
        if (args.layer_types[static_cast<std::size_t>(layer)] == "linear_attention") {
            gdn->read(set, layer, recurrent, conv);
            cb(layer, recurrent, conv);
        }
    }
}

ttnn::MeshDevice& LayerStack::device() { return runtime_->device; }

namespace detail {

void check_config(const Config& config, int experts, int k) {
    if (config.chunk_tokens < kDecodeRows || config.chunk_tokens % kDecodeRows != 0) {
        throw std::invalid_argument(
            "LayerStack: chunk_tokens " + std::to_string(config.chunk_tokens) +
            " is not a multiple of 32 of at least 32");
    }
    if (config.context_length < 1) {
        throw std::invalid_argument(
            "LayerStack: context_length " + std::to_string(config.context_length) + " is below 1");
    }
    if (config.sessions < 1 || config.sessions > kMaxSessions) {
        throw std::invalid_argument(
            "LayerStack: sessions " + std::to_string(config.sessions) + " is outside [1, " +
            std::to_string(kMaxSessions) + "]");
    }
    if (config.active_sessions != 0 && (config.active_sessions < 1 || config.active_sessions > config.sessions)) {
        throw std::invalid_argument(
            "LayerStack: active_sessions " + std::to_string(config.active_sessions) + " is not 0 or in [1, " +
            std::to_string(config.sessions) + "]");
    }
    const int sweep = config.sweep_tokens;
    if (sweep != 0 && (sweep < config.chunk_tokens || sweep % config.chunk_tokens != 0)) {
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " is not 0 or a multiple of chunk_tokens " +
            std::to_string(config.chunk_tokens) + " of at least it");
    }
    if (sweep_rows(config) > config.chunk_tokens && config.chunk_tokens <= kDecodeRows) {
        // A sweep runs at the chunk shape, which a 32-row chunk_tokens does not have.
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " needs chunk_tokens over 32, not " +
            std::to_string(config.chunk_tokens));
    }
    if (sweep_rows(config) > config.chunk_tokens && sweep_rows(config) > config.context_length) {
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " exceeds context_length " +
            std::to_string(config.context_length));
    }
    if (config.alternates < 0 || config.alternates > experts - k) {
        throw std::invalid_argument(
            "LayerStack: alternates " + std::to_string(config.alternates) + " is outside [0, " +
            std::to_string(experts - k) + "]");
    }
    if (config.verify_rows != 0 && (config.verify_rows < 2 || config.verify_rows > kDecodeRows)) {
        throw std::invalid_argument(
            "LayerStack: verify_rows " + std::to_string(config.verify_rows) + " is not 0 or in [2, " +
            std::to_string(kDecodeRows) + "]");
    }
}

std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    const Config& config,
    std::unique_ptr<models::qwen4::Recipe> recipe,
    MoeHook& moe,
    EngramHook* engram,
    std::shared_ptr<const EmbeddingTable> embedding) {
    return Access::make(
        std::make_unique<Runtime>(device, gguf, config, std::move(recipe), moe, engram, std::move(embedding)));
}

models::qwen4::Recipe& recipe(LayerStack& stack) { return *Access::runtime(stack).recipe; }
const models::qwen4::Recipe& recipe(const LayerStack& stack) { return *Access::runtime(stack).recipe; }
models::qwen4::Program& program(LayerStack& stack, int R) { return *Access::runtime(stack).shape(R).program; }

}  // namespace detail

void ShapeEnv::point(std::string_view name, int layer, ttnn::Tensor& t, const PointMap* map) const {
    if (points != nullptr) {
        points->at_point(name, layer, t, rows, map);
    }
}

void SegmentHooks::moe_combine(int layer, ttnn::Tensor& out) {
    ZoneScopedN("ttiom.stage.moe_combine");
    moe_.combine(MoeDeviceInput{.layer = layer, .x = program_.moe_x(), .chunk = env_.chunk}, out);
}

void SegmentHooks::moe_copy_hot(int layer, ttnn::Tensor& out) {
    ZoneScopedN("ttiom.stage.moe_copy_hot");
    moe_.copy_hot(MoeDeviceInput{.layer = layer, .x = program_.moe_x(), .chunk = env_.chunk}, out);
}

bool SegmentHooks::moe_supports_concurrent_shared(int layer) const {
    return env_.R == kDecodeRows && moe_.supports_concurrent_shared(layer, env_.variant);
}

bool SegmentHooks::moe_prefers_route_topk_shared(int layer) const {
    return env_.R == kDecodeRows && moe_.prefers_route_topk_shared(layer, env_.variant);
}

void SegmentHooks::moe_hot(
    int layer,
    const ttnn::Tensor* live_rows,
    bool allow_l1,
    const ConcurrentSharedExpert* shared_expert,
    bool skip_gate_up) {
    ZoneScopedN("ttiom.stage.moe_hot");
    const ttnn::Tensor* lr =
        live_rows != nullptr ? live_rows : (env_.R == kDecodeRows ? &program_.live_rows() : nullptr);
    const ttnn::Tensor* x_l1 = nullptr;
    ttnn::Tensor* out_l1 = nullptr;
    if (allow_l1 && env_.R == kDecodeRows && !program_.env().gr_points_active()) {
        models::qwen4::Buffers& b = program_.buffers();
        if (b.ffn_x_l1.has_value() && b.handoff.moe_hot_reads_l1) {
            x_l1 = &*b.ffn_x_l1;
        }
        if (b.routed_l1.has_value() && b.handoff.routed_writes_l1) {
            out_l1 = &*b.routed_l1;
        }
    }
    moe_.hot(MoeDeviceInput{
        .layer = layer,
        .x = program_.moe_x(),
        .chunk = env_.chunk,
        .variant = env_.variant,
        .live_rows = lr,
        .x_l1 = x_l1,
        .out_l1 = out_l1,
        .shared_expert = shared_expert,
        .skip_gate_up = skip_gate_up});
}

const ttnn::Tensor* SegmentHooks::engram_rows(int layer) {
    if (std::find(engram_layers_.begin(), engram_layers_.end(), layer) == engram_layers_.end()) {
        throw std::logic_error("SegmentHooks::engram_rows: layer " + std::to_string(layer) + " is no Engram layer");
    }
    return engram_ == nullptr ? nullptr : &engram_->rows(layer, env_.R);
}

namespace testing {

using detail::Access;

const MemoryReport& memory_report(const LayerStack& stack) { return Access::runtime(stack).report; }

void set_point_sink(LayerStack& stack, PointSink* sink) { Access::runtime(stack).sink = sink; }

void set_breakdown(LayerStack& stack, perf::Breakdown* bd) {
    detail::Runtime& r = Access::runtime(stack);
    r.config.breakdown = bd;
    for (auto& s : r.shapes) {
        s->env.breakdown = bd;
    }
}

void set_replay(LayerStack& stack, bool on) { Access::runtime(stack).replay_on = on; }

void set_segment_b_hook(LayerStack& stack, std::function<void(int)> fn) {
    Access::runtime(stack).segment_b_hook = std::move(fn);
}

void set_capture_observer(std::function<void(SegmentId, bool)> fn) {
    detail::testing_capture_observer() = std::move(fn);
}

void read_drafter_logits(LayerStack& stack, int row, std::span<float> out) {
    detail::Runtime& rt = Access::runtime(stack);
    if (!rt.drafter_program) {
        throw std::logic_error("dense::testing::read_drafter_logits: no Drafter");
    }
    rt.drafter_program->head().read_drafter_logits(row, out);
}

std::size_t drafter_head_vocab(LayerStack& stack) {
    return Access::runtime(stack).shape(kDecodeRows).program->head().drafter_vocab();
}

void set_drafter_chain_tokens(LayerStack& stack, std::span<const std::int32_t> tokens) {
    Access::runtime(stack).drafter_chain_tokens.assign(tokens.begin(), tokens.end());
}

std::uint64_t fast_path_verified_layers(const LayerStack& stack) { return Access::runtime(stack).fast_path_verified; }

bool demb_enabled(const LayerStack& stack) { return Access::runtime(stack).device_embedding != nullptr; }

const std::string& demb_fallback_reason(const LayerStack& stack) { return Access::runtime(stack).demb_fallback_reason; }

std::vector<std::uint32_t> read_device_positions(LayerStack& stack) {
    detail::Runtime& rt = Access::runtime(stack);
    tt::tt_metal::distributed::Finish(rt.device.mesh_command_queue(0));
    return rt.shape(kDecodeRows).program->env().tables.tensor("positions").to_vector<std::uint32_t>();
}

std::vector<std::uint32_t> read_device_dpos_counter(LayerStack& stack) {
    detail::Runtime& rt = Access::runtime(stack);
    tt::tt_metal::distributed::Finish(rt.device.mesh_command_queue(0));
    return rt.shape(kDecodeRows).program->env().tables.tensor("dpos.counter").to_vector<std::uint32_t>();
}

std::vector<std::byte> read_device_e0(LayerStack& stack) {
    detail::Runtime& rt = Access::runtime(stack);
    detail::Shape& dec = rt.shape(kDecodeRows);
    tt::tt_metal::distributed::Finish(rt.device.mesh_command_queue(0));
    std::vector<std::byte> out(static_cast<std::size_t>(dec.R) * dec.row_bytes);
    ttnn::copy_to_host(rt.device.mesh_command_queue(0), dec.program->e0(), out.data());
    return out;
}

void warm_kv_io(LayerStack& stack) { Access::runtime(stack).state().warm(); }

const TraceStats& trace_stats(const LayerStack& stack) { return Access::runtime(stack).traces.stats(); }
const std::vector<ttnn::MeshTraceId>& trace_ids(const LayerStack& stack) { return Access::runtime(stack).traces.ids(); }
bool has_trace(const LayerStack& stack, SegmentId id) { return Access::runtime(stack).traces.has(id); }
ttnn::MeshTraceId trace_id(const LayerStack& stack, SegmentId id) { return Access::runtime(stack).traces.id(id); }
const std::vector<std::string>& last_step_sequence(const LayerStack& stack) {
    return Access::runtime(stack).step_sequence;
}

}  // namespace testing

}  // namespace ttiom::dense
