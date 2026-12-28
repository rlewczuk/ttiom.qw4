// SPDX-License-Identifier: Apache-2.0

// RUNTIME on the device, on the Qwen4 GGUF, with local identity stages: the uploads, the memory report,
// the hook contract, padding, rejected steps and reset, the point sink and no allocation inside a step.
// Expected values come from qwen4_gguf_plan (pages, sizes) and the Runtime's call order, never from the code
// under test. The cases share one LayerStack (context 4,096, chunk 2,048, the weights of layers 0, 1 and 3 and top);
// the last case replaces it with a 131,072 one.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/compute_config.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/embedding.hpp"
#include "dense/memory_report.hpp"
#include "dense/runtime.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/testing.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "model/dense/args.hpp"
#include "model/dense/buffers.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/program.hpp"
#include "model/dense/recipe.hpp"
#include "model/dense/session_state.hpp"
#include "model/dense/stage.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/perf/breakdown.hpp"

using ttiom::GgufSet;
using ttiom::dense::Config;
using ttiom::dense::Context;
using ttiom::dense::EngramHook;
using ttiom::dense::GgufTensorSpec;
using ttiom::dense::GgufUploadPlan;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeHook;
using ttiom::dense::MoeInput;
using ttiom::dense::PointMap;
using ttiom::dense::PointSink;
using ttiom::dense::SegmentId;
using ttiom::dense::Step;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;
namespace dense_testing = ttiom::dense::testing;
namespace qwen4 = ttiom::models::qwen4;

namespace {

constexpr int kLayers = 40;
constexpr int kDim = qwen4::kWidth;
constexpr int kExperts = qwen4::kExperts;
constexpr int kTopK = 8;
constexpr int kVocab = 248'320;
const std::vector<int> kWeightLayers{0, 1, 3};  // GDN, Engram+GDN, QSA
const std::set<int> kEngramLayers{1};           // ple_layer_ids = [2] → layer 1

// $TTIOM_MODEL, opened once, or exit 77 (ctest's skip) while it is not a regular file.
const GgufSet& model() {
    static const GgufSet set = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL");
        if (!std::filesystem::is_regular_file(path)) {
            std::cerr << "skipped: not a regular file " << path.string() << "\n";
            std::exit(77);
        }
        return GgufSet(path);
    }();
    return set;
}

bool shared_bank_order_default() {
    const qwen4::Qwen4Args args = qwen4::Qwen4Args::from_gguf(model());
    const ttiom::dense::ds::Device facts = ttiom::dense::ds::device_facts(device());
    return Config{}.shared_expert_layout != "off" && args.hidden_size == 2048 &&
           args.shared_expert_intermediate_size == 512 && facts.banks == 8U;
}

const GgufUploadPlan& qwen4_plan() {
    static const GgufUploadPlan plan = [] {
        const qwen4::Qwen4Args args = qwen4::Qwen4Args::from_gguf(model());
        const ttiom::dense::ds::Device facts = ttiom::dense::ds::device_facts(device());
        qwen4::GgufPlanOptions opts;
        opts.dram_banks = facts.banks;
        opts.dram_cores = facts.cores;
        opts.dense_stream_device = ttiom::ops::dense_stream_device_info(device());
        opts.precision = qwen4::Precision{};  // identity_recipe opens with Precision{} (bf16)
        opts.policy.stream = Config{}.dense_stream;
        opts.policy.reordered = Config{}.dense_reordered;
        opts.engram_fused = Config{}.engram_fused;
        opts.shared_expert_bank_order = shared_bank_order_default();
        return qwen4::qwen4_gguf_plan(model(), args, /*engram=*/true, opts);
    }();
    return plan;
}

const GgufTensorSpec& plan_spec(std::string_view name) {
    for (const GgufTensorSpec& spec : qwen4_plan().tensors) {
        if (spec.internal_name == name) {
            return spec;
        }
    }
    FAIL_CHECK("missing spec in qwen4_gguf_plan: " << name);
    throw std::out_of_range(std::string(name));
}

auto qwen4_table() {
    return qwen4::dram_sharded_table_for(
        ttnn::DataType::BFLOAT16,
        /*gr_fused=*/false,
        /*gdn_proj=*/true,
        /*qsa_fused=*/false,
        /*shared_bank_order=*/shared_bank_order_default());
}

// Local stub StatePart: records resets without allocating device KV buffers.
class RecordingStatePart : public qwen4::StatePart {
public:
    void reset(int session) override { resets.push_back(session); }
    std::size_t bytes_per_session() const override { return 0; }

    std::vector<int> resets;
};

class NoopStage : public qwen4::Stage {
public:
    void run(int /*layer*/) override {}
};

class IdentityEngram : public qwen4::EngramStage {
public:
    explicit IdentityEngram(qwen4::StageEnv& env) : env_(env) {}

    void run(int layer, const ttnn::Tensor& /*rows*/) override { env_.point("engram.in", layer, env_.buffers.streams); }

private:
    qwen4::StageEnv& env_;
};

class IdentityGrReadFfn : public qwen4::Stage {
public:
    explicit IdentityGrReadFfn(qwen4::StageEnv& env) : env_(env) {}

    void run(int layer) override {
        if (env_.shape.points != nullptr && !env_.shape.points->runs_layer(layer)) {
            return;
        }
        const auto R = static_cast<std::uint32_t>(env_.R);
        const auto W = static_cast<std::uint32_t>(kDim);
        const ttsl::SmallVector<std::uint32_t> begins{0, 0, 0, 0}, ends{1, 1, R, W}, step{1, 1, 1, 1};
        ttnn::typecast(
            ttnn::slice(env_.buffers.streams, begins, ends, step),
            ttnn::DataType::BFLOAT16,
            std::nullopt,
            env_.buffers.ffn_x);
    }

private:
    qwen4::StageEnv& env_;
};

class IdentityRouter : public ttiom::dense::RouterStage {
public:
    explicit IdentityRouter(qwen4::StageEnv& env) :
        env_(env),
        staging_x_(ttiom::dense::page_view(
            env.buffers.staging,
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(kDim + (2 * kExperts))}),
            0,
            ttnn::Layout::ROW_MAJOR,
            ttnn::DataType::BFLOAT16)) {}

    void run(int layer) override {
        if (env_.shape.points != nullptr && !env_.shape.points->runs_layer(layer)) {
            return;
        }
        const auto R = static_cast<std::uint32_t>(env_.R);
        const auto W = static_cast<std::uint32_t>(kDim);
        ttnn::experimental::slice_write(
            ttnn::untilize(env_.buffers.ffn_x), staging_x_, {0, 0, 0, 0}, {1, 1, R, W}, {1, 1, 1, 1});
    }

    void pick(
        int /*layer*/,
        std::span<const float> /*staging_rows*/,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) override {
        constexpr float kWeight = 1.0f / static_cast<float>(kTopK);
        const int a = rows > 0 ? static_cast<int>(alternates.size()) / rows : 0;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < kTopK; ++j) {
                picks[(i * kTopK) + j] = j;
            }
            for (int j = 0; j < a; ++j) {
                alternates[(i * a) + j] = kTopK + j;
            }
        }
        std::fill_n(weights.begin(), static_cast<std::ptrdiff_t>(rows) * kTopK, kWeight);
        std::fill(alternate_weights.begin(), alternate_weights.end(), 0.0f);
    }

private:
    qwen4::StageEnv& env_;
    ttnn::Tensor staging_x_;
};

// Every entry IdentityHead::sample was given, in order (their spans are not kept valid).
std::vector<ttiom::dense::RowSample> head_entries;

class IdentityHead : public ttiom::dense::HeadStage {
public:
    explicit IdentityHead(qwen4::StageEnv& env) :
        env_(env), zeros_(static_cast<std::size_t>(env.R == 32 ? env.R : 1) * kVocab, 0.0f) {
        if (env.R == 32) {
            const ttnn::Shape shape({1, 1, 32, 32});
            const tt::tt_metal::TensorSpec spec(
                shape,
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            v0_ = ttnn::Tensor::from_vector(std::vector<float>(32 * 32, 0.0f), spec, &env.device);
            v1_ = ttnn::Tensor::from_vector(std::vector<float>(32 * 32, 1.0f), spec, &env.device);
            marker_ = ttnn::Tensor::from_vector(std::vector<float>(32 * 32, -1.0f), spec, &env.device);
        }
    }

    void run(int /*layer*/) override {
        if (env_.R == 32) {
            last_eager_variant = env_.shape.variant;
            ttnn::copy(env_.shape.variant == 1 ? *v1_ : *v0_, *marker_);
        }
    }

    int marker_variant() const {
        const auto vals = marker_->to_vector<float>();
        return vals.empty() ? -1 : static_cast<int>(vals[0]);
    }
    bool h_logits() const { return env_.shape.h_logits; }

    int last_eager_variant = -1;

    std::span<const float> logits(const Step& step) override {
        const std::span<const float> all(zeros_);
        switch (step.logits) {
            case Logits::None: return {};
            case Logits::Last: return all.first(kVocab);
            case Logits::All:
                return all.first(
                    (step.logit_rows.empty() ? step.tokens.size()
                                             : static_cast<std::size_t>(std::count_if(
                                                   step.logit_rows.begin(),
                                                   step.logit_rows.end(),
                                                   [](std::uint8_t m) { return m != 0; }))) *
                    kVocab);
        }
        return {};
    }

    void sample(
        std::span<const ttiom::dense::RowSample> entries,
        const ttiom::dense::SampleReads& /*reads*/,
        std::span<std::int32_t> out) override {
        head_entries.insert(head_entries.end(), entries.begin(), entries.end());
        std::fill(out.begin(), out.end(), 0);
    }

private:
    qwen4::StageEnv& env_;
    std::vector<float> zeros_;
    std::optional<ttnn::Tensor> v0_, v1_, marker_;
};

std::unique_ptr<LayerStack> open_identity(
    ttnn::MeshDevice& dev,
    const GgufSet& set,
    const Config& config,
    MoeHook& moe,
    EngramHook* engram,
    std::optional<std::vector<int>> weight_layers = std::nullopt,
    bool top_weights = true) {
    qwen4::RecipeOptions opts;
    opts.layers = std::move(weight_layers);
    opts.top = top_weights;
    opts.allocate_state = false;
    opts.configure_state = [](qwen4::SessionState& state) { state.gdn = std::make_unique<RecordingStatePart>(); };
    opts.make_slots = [](qwen4::StageEnv& env, qwen4::Slots& slots) {
        slots.gdn = std::make_unique<NoopStage>();
        slots.qsa = std::make_unique<NoopStage>();
        slots.engram = std::make_unique<IdentityEngram>(env);
        slots.router = std::make_unique<IdentityRouter>(env);
        slots.ffn_combine = std::make_unique<NoopStage>();
        slots.shared_expert = std::make_unique<NoopStage>();
        slots.gr_read_attn = std::make_unique<NoopStage>();
        slots.gr_write_attn = std::make_unique<NoopStage>();
        slots.gr_read_ffn = std::make_unique<IdentityGrReadFfn>(env);
        slots.gr_write_ffn = std::make_unique<NoopStage>();
        slots.final_mix = std::make_unique<NoopStage>();
        slots.head = std::make_unique<IdentityHead>(env);
    };
    auto recipe = std::make_unique<qwen4::Recipe>(set, config, qwen4::Precision{}, std::move(opts));
    return ttiom::dense::detail::open(dev, set, config, std::move(recipe), moe, engram, nullptr);
}

qwen4::Recipe& identity_recipe(LayerStack& stack) { return ttiom::dense::detail::recipe(stack); }

qwen4::Buffers& identity_buffers(LayerStack& stack, int R) { return ttiom::dense::detail::program(stack, R).buffers(); }

// The device buffer's pages, read back raw.
std::vector<std::byte> raw(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

std::uint32_t div_up(std::uint32_t a, std::uint32_t b) { return (a + b - 1U) / b; }

std::size_t tile_bytes(ttnn::DataType dtype) {
    return dtype == ttnn::DataType::FLOAT32 ? ttiom::dense::kFp32TileBytes : ttiom::dense::kBf16TileBytes;
}

void check_upload(const GgufTensorSpec& spec, const ttnn::Tensor& d, bool pages = true) {
    CAPTURE(spec.internal_name);
    CHECK(d.dtype() == spec.dtype);
    CHECK(d.layout() == ttnn::Layout::TILE);
    if (spec.device_spec) {
        const tt::tt_metal::TensorSpec expected_spec = spec.device_spec(device());
        CHECK(d.logical_shape() == expected_spec.logical_shape());
        CHECK(d.memory_config() == expected_spec.memory_config());
    } else {
        CHECK(d.logical_shape() == ttnn::Shape({spec.rows, spec.cols}));
        CHECK(d.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
        CHECK(d.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED);
    }
    if (pages) {
        std::vector<std::byte> expected;
        spec.produce_pages(model(), 0U, spec.cols, expected);
        const auto got = raw(d);
        REQUIRE(got.size() == expected.size());
        CHECK(std::memcmp(got.data(), expected.data(), expected.size()) == 0);
    }
}

std::string_view table_name(std::string_view name) {
    return name.starts_with("layers.") ? name.substr(name.find('.', 7) + 1) : name;
}

std::optional<ttiom::dense::ds::Plan> ds_plan(const GgufTensorSpec& spec) {
    if (spec.device_spec) {
        return std::nullopt;
    }
    const auto table = qwen4_table();
    const ttiom::dense::ds::Entry* e = ttiom::dense::ds::entry(table, table_name(spec.internal_name));
    if (e == nullptr || e->readers == 0U) {
        return std::nullopt;
    }
    return ttiom::dense::ds::plan(*e, spec.rows, spec.cols, ttiom::dense::ds::device_facts(device()), spec.dtype);
}

std::size_t spec_bytes(const GgufTensorSpec& spec) {
    if (spec.device_spec) {
        return static_cast<std::size_t>(spec.plan.padded_bytes);
    }
    const std::size_t tb = tile_bytes(spec.dtype);
    if (const auto p = ds_plan(spec)) {
        return std::size_t{p->chunks} * p->k_tiles * p->chunk_tiles * tb;
    }
    return std::size_t{div_up(spec.rows, 32U)} * div_up(spec.cols, 32U) * tb;
}

void check_weight(const GgufTensorSpec& spec, std::span<const ttnn::Tensor> chunks, bool pages = true) {
    CAPTURE(spec.internal_name);
    const auto plan = ds_plan(spec);
    if (!plan) {
        REQUIRE(chunks.size() == 1U);
        check_upload(spec, chunks.front(), pages);
        return;
    }
    const ttiom::dense::ds::Plan p = *plan;
    REQUIRE(chunks.size() == p.chunks);
    const std::size_t page = tile_bytes(spec.dtype);
    const std::uint32_t chunk_cols = p.chunk_tiles * 32U;
    std::vector<std::byte> expected;
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        CAPTURE(c);
        const ttnn::Tensor& d = chunks[c];
        CHECK(d.dtype() == spec.dtype);
        CHECK(d.logical_shape() == ttnn::Shape({spec.rows, chunk_cols}));
        CHECK(d.memory_config() == ttiom::dense::ds::weight_memory_config(p, device()));
        if (!pages) {
            continue;
        }
        const auto got = raw(d);
        REQUIRE(got.size() == std::size_t{p.k_tiles} * p.chunk_tiles * page);
        spec.produce_pages(model(), c * chunk_cols, chunk_cols, expected);
        REQUIRE(expected.size() == got.size());
        CHECK(std::memcmp(got.data(), expected.data(), expected.size()) == 0);
        const std::uint32_t first = c * p.chunk_tiles;
        const std::uint32_t copied = first >= p.n_tiles ? 0U : std::min(p.chunk_tiles, p.n_tiles - first);
        bool padding_zero = true;
        for (std::uint32_t r = 0; r < p.k_tiles; ++r) {
            const std::byte* row = got.data() + (std::size_t{r} * p.chunk_tiles * page);
            padding_zero = padding_zero && std::all_of(
                                               row + (std::size_t{copied} * page),
                                               row + (std::size_t{p.chunk_tiles} * page),
                                               [](std::byte b) { return b == std::byte{0}; });
        }
        CHECK(padding_zero);
    }
}

bool spec_uploaded(const GgufTensorSpec& spec, const std::vector<int>& layers) {
    if (spec.layer < 0 || layers.empty()) {
        return true;
    }
    return std::find(layers.begin(), layers.end(), spec.layer) != layers.end();
}

std::vector<std::byte> embedding_rows(std::span<const std::int32_t> tokens) {
    static const ttiom::dense::EmbeddingTable table(model());
    std::vector<std::byte> out(tokens.size() * table.row_bytes());
    table.gather(tokens, out);
    return out;
}

std::vector<std::int32_t> tokens(int rows, std::uint32_t seed) {
    constexpr std::uint32_t kPool = 257;
    std::vector<std::int32_t> t(rows);
    std::uint32_t s = seed;
    for (auto& v : t) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        const std::uint32_t j = (s >> 16) % kPool;
        v = static_cast<std::int32_t>(j * std::uint32_t{kVocab - 1} / (kPool - 1));
    }
    return t;
}

void check_role(const ttnn::Tensor& t, int R, std::uint32_t width, ttnn::DataType dtype, ttnn::Layout layout) {
    CHECK(t.logical_shape() == ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), width}));
    CHECK(t.dtype() == dtype);
    CHECK(t.layout() == layout);
}

struct Recorder {
    std::vector<std::string> calls;
    int R = 0, rows = 0;
    std::vector<std::byte> x;
    std::vector<int> open_R;
    void add(const std::string& name, int layer = -1) {
        calls.push_back(layer < 0 ? name : name + " " + std::to_string(layer));
    }
    int shape(const ttnn::Tensor& t) { return shape(static_cast<int>(t.logical_shape()[2])); }
    int shape(int r) {
        if (R != 0) {
            return R;
        }
        if (open_R.empty() || open_R.back() != r) {
            open_R.push_back(r);
        }
        return r;
    }
};

class RecordingMoeHook : public MoeHook {
public:
    explicit RecordingMoeHook(Recorder& r) : r_(r) {}

    void prepare(const Context& ctx) override {
        r_.add("moe.prepare");
        allocated_at_prepare = ttiom::dense::allocated_bytes(ctx.device);
    }
    void begin(const Step&) override { r_.add("moe.begin"); }
    void end(const Step&) override { r_.add("moe.end"); }

    int route(const MoeInput& in) override {
        r_.add("moe.route", in.layer);
        CAPTURE(in.layer);
        CHECK(in.rows == r_.rows);
        CHECK(in.step.tokens.size() == static_cast<std::size_t>(r_.rows));
        CHECK(in.k == kTopK);
        REQUIRE(in.picks.size() == static_cast<std::size_t>(in.rows) * kTopK);
        REQUIRE(in.weights.size() == in.picks.size());
        constexpr float kWeight = 1.0f / static_cast<float>(kTopK);
        bool picks = true, weights = true;
        for (std::size_t i = 0; i < in.picks.size(); ++i) {
            picks = picks && in.picks[i] == static_cast<std::int32_t>(i % kTopK);
            weights = weights && in.weights[i] == kWeight;
        }
        CHECK(picks);
        CHECK(weights);
        check_x(in);
        return 0;
    }

    bool is_fast_path(int layer) const override { return fast_layers.contains(layer); }
    int variants(int layer) const override { return fast_layers.contains(layer) ? fast_variants : 1; }
    void device_routed(int layer) override { r_.add("moe.device_routed", layer); }
    void enqueue_picks(std::uint64_t mask) override {
        r_.add("moe.enqueue_picks");
        last_fast_mask = mask;
    }
    void cq0_finished() override { r_.add("moe.cq0_finished"); }
    void drain_pending() override { r_.add("moe.drain_pending"); }
    std::optional<ttiom::dense::ExpertCacheCapacity> expert_cache_capacity() const override { return capacity; }
    std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int layer, int variant = 1) const override {
        if (!provide_bindings || !fast_layers.contains(layer) || variant < 1 || variant >= fast_variants) {
            return std::nullopt;
        }
        return ttiom::dense::FastPathBindings{
            .slot_map = &fast_slot_map_, .eligibility = &fast_eligibility_, .picks_out = &fast_picks_out_};
    }

    void hot(const MoeDeviceInput& in) override {
        r_.add("moe.hot", in.layer);
        check_role(in.x, r_.shape(in.x), kDim, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
    }

    void cold(const MoeInput& in) override {
        r_.add("moe.cold", in.layer);
        check_x(in);
    }

    void combine(const MoeDeviceInput& in, ttnn::Tensor& out) override {
        r_.add("moe.combine", in.layer);
        check_roles(in, out);
    }
    void copy_hot(const MoeDeviceInput& in, ttnn::Tensor& out) override {
        r_.add("moe.copy_hot", in.layer);
        check_roles(in, out);
    }

    // The [41, 256] UINT16 slot map, [41] UINT32 eligibility and [41, 1, 16] UINT32 picks records the verify path
    // reads; identity slots and the picks IdentityRouter::pick chooses (experts 0..7, weights 1/8).
    void init_fast_tensors() {
        const auto spec = [](ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
            return tt::tt_metal::TensorSpec(
                shape,
                tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
        };
        std::vector<std::uint16_t> slots(static_cast<std::size_t>(41) * kExperts);
        for (std::size_t l = 0; l < 41; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                slots[(l * kExperts) + static_cast<std::size_t>(e)] = static_cast<std::uint16_t>(e);
            }
        }
        fast_slot_map_ = ttnn::Tensor::from_vector(
            slots, spec(ttnn::DataType::UINT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({41, kExperts})), &device());
        fast_eligibility_ = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(41, 1U),
            spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({41})),
            &device());
        std::vector<std::uint32_t> records(static_cast<std::size_t>(41) * 16U, 0U);
        const std::uint32_t weight_bits = std::bit_cast<std::uint32_t>(1.0f / static_cast<float>(kTopK));
        for (std::size_t l = 0; l < 41; ++l) {
            for (std::size_t j = 0; j < 8; ++j) {
                records[(l * 16U) + (j / 2U)] |= static_cast<std::uint32_t>(j) << ((j & 1U) * 16U);
                records[(l * 16U) + 4U + (j / 2U)] |= static_cast<std::uint32_t>(j) << ((j & 1U) * 16U);
                records[(l * 16U) + 8U + j] = weight_bits;
            }
        }
        fast_picks_out_ = ttnn::Tensor::from_vector(
            records, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({41, 1, 16})), &device());
    }

    std::size_t allocated_at_prepare = 0;
    std::set<int> fast_layers;
    bool provide_bindings = true;
    std::optional<ttiom::dense::ExpertCacheCapacity> capacity;
    std::uint64_t last_fast_mask = 0;
    int fast_variants = 2;

private:
    ttnn::Tensor fast_slot_map_, fast_eligibility_, fast_picks_out_;

    void check_roles(const MoeDeviceInput& in, const ttnn::Tensor& out) {
        const int R = r_.shape(out);
        check_role(in.x, R, kDim, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
        check_role(out, R, kDim, ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
    }

    void check_x(const MoeInput& in) {
        const auto x = in.x_host();
        REQUIRE(x.size() == static_cast<std::size_t>(in.rows) * kDim);
        const auto* bytes = reinterpret_cast<const std::byte*>(x.data());
        if (r_.x.empty()) {
            CHECK(std::all_of(bytes, bytes + x.size_bytes(), [](std::byte b) { return b == std::byte{0}; }));
        } else {
            REQUIRE(r_.x.size() == x.size_bytes());
            CHECK(std::memcmp(bytes, r_.x.data(), x.size_bytes()) == 0);
        }
    }

    Recorder& r_;
};

constexpr std::size_t kEngramPrepareBytes = std::size_t{4} << 20;

class RecordingEngramHook : public EngramHook {
public:
    explicit RecordingEngramHook(Recorder& r) : r_(r) {}

    void prepare(const Context& ctx) override {
        r_.add("engram.prepare");
        context = std::make_unique<Context>(ctx);
        allocated_at_prepare = ttiom::dense::allocated_bytes(ctx.device);
        buffer = ttnn::zeros(  // 1,024 × 1,024 fp32: 4 MiB
            ttnn::Shape({1024, 1024}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(ctx.device),
            tt::tt_metal::MemoryConfig{});
    }
    void begin(const Step&) override { r_.add("engram.begin"); }
    void end(const Step&) override { r_.add("engram.end"); }
    void upload(const Step&, int layer) override { r_.add("engram.upload", layer); }
    const ttnn::Tensor& rows(int layer, int R) override {
        r_.add("engram.rows", layer);
        CHECK(R == r_.shape(R));
        return buffer;
    }

    std::unique_ptr<Context> context;
    std::size_t allocated_at_prepare = 0;
    ttnn::Tensor buffer;

private:
    Recorder& r_;
};

std::vector<std::string> expected_calls(bool engram) {
    std::vector<std::string> c;
    const auto add = [&](const std::string& name, int layer = -1) {
        c.push_back(layer < 0 ? name : name + " " + std::to_string(layer));
    };
    if (engram) {
        add("engram.begin");
    }
    add("moe.begin");
    for (int L = 0; L < kLayers; ++L) {
        const bool at_engram = engram && kEngramLayers.contains(L);
        if (at_engram) {
            add("engram.upload", L);
        }
        if (L > 0) {
            add("moe.combine", L - 1);
        }
        if (at_engram) {
            add("engram.rows", L);
        }
        add("moe.route", L);
        add("moe.hot", L);
        add("moe.cold", L);
    }
    add("moe.combine", kLayers - 1);
    if (engram) {
        add("engram.end");
    }
    add("moe.end");
    return c;
}

struct Shared {
    Recorder recorder;
    RecordingMoeHook moe{recorder};
    RecordingEngramHook engram{recorder};
    std::string open_log;
    std::size_t allocated_after_open = 0;
    std::unique_ptr<LayerStack> stack;
};

std::unique_ptr<Shared> shared_state;

Shared& shared() {
    if (!shared_state) {
        (void)model();  // opens the GGUF (or skips) before the device
        auto s = std::make_unique<Shared>();
        std::ostringstream log;
        std::streambuf* old = std::clog.rdbuf(log.rdbuf());
        try {
            s->stack = open_identity(
                device(),
                model(),
                Config{.context_length = 4'096, .chunk_tokens = 2'048},
                s->moe,
                &s->engram,
                kWeightLayers,
                true);
        } catch (...) {
            std::clog.rdbuf(old);
            throw;
        }
        std::clog.rdbuf(old);
        CHECK(s->recorder.open_R == std::vector<int>{2'048, 32});  // the chunk's warm-up, then the 32-row captures
        s->allocated_after_open = ttiom::dense::allocated_bytes(device());
        s->open_log = log.str();
        std::clog << s->open_log;
        shared_state = std::move(s);
        before_device_close([] { shared_state.reset(); });  // its traces go before the device
    }
    return *shared_state;
}

void run_step(Shared& s, Mode mode, int rows, std::int64_t start_pos, Logits logits, std::uint32_t seed) {
    const auto t = tokens(rows, seed);
    s.recorder.R = rows <= 32 ? 32 : 2'048;
    s.recorder.rows = rows;
    s.recorder.x = embedding_rows(t);
    s.stack->run(Step{.mode = mode, .tokens = t, .start_pos = start_pos, .logits = logits});
    CHECK(s.stack->position() == start_pos + rows);
}

std::size_t allocated(tt::tt_metal::BufferType type) {
    return device().allocator()->get_statistics(type).total_allocated_bytes;
}

void check_embed_rows(Shared& s, int R, std::span<const std::int32_t> first, int zero_from) {
    const auto bytes = raw(identity_buffers(*s.stack, R).e0);
    const std::size_t row = std::size_t{kDim} * 2;
    REQUIRE(bytes.size() == R * row);
    const auto expected = embedding_rows(first);
    CHECK(std::memcmp(bytes.data(), expected.data(), expected.size()) == 0);
    CHECK(std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(zero_from * row), bytes.end(), [](std::byte b) {
        return b == std::byte{0};
    }));
}

}  // namespace

TEST_CASE("dense::Weights(GgufSet) uploads representative qwen4_gguf_plan tensors unchanged") {
    GgufUploadPlan subset;
    const std::vector<std::string_view> names{
        "layers.0.linear_attn.in_proj_z.weight",
        "layers.0.linear_attn.out_proj.weight",
        "layers.0.linear_attn.A_log",
    };
    for (const std::string_view name : names) {
        subset.tensors.push_back(plan_spec(name));
    }
    const ttiom::dense::Weights weights(
        device(), model(), qwen4_table(), subset, std::optional<std::vector<int>>{{0}}, /*top=*/false);
    CHECK(weights.size() == names.size());
    for (const std::string_view name : names) {
        const GgufTensorSpec& spec = plan_spec(name);
        check_weight(spec, std::span(&weights.at(0, table_name(name)), 1));
    }
}

TEST_CASE("open refuses a Config DENSE does not run") {
    Recorder recorder;
    RecordingMoeHook moe(recorder);
    for (const Config& c : {Config{.context_length = 4'096, .chunk_tokens = 48}, Config{.context_length = 0}}) {
        CHECK_THROWS_AS(
            open_identity(device(), model(), c, moe, nullptr, std::vector<int>{}, false), std::invalid_argument);
    }
}

namespace {

void check_open_uploads(bool every_page) {
    Shared& s = shared();
    const auto& weights = identity_recipe(*s.stack).weights();
    const auto table = qwen4_table();
    std::set<std::string> read_back;
    const auto pages = [&](const std::string& kind) { return read_back.insert(kind).second || every_page; };
    const auto kind = [&](const GgufTensorSpec& spec) -> std::string {
        const ttiom::dense::ds::Entry* e = ttiom::dense::ds::entry(table, table_name(spec.internal_name));
        return (e == nullptr || e->readers == 0U) ? "plain" : "chunked";
    };
    std::size_t expected = 0;
    for (const GgufTensorSpec& spec : qwen4_plan().tensors) {
        if (!spec_uploaded(spec, kWeightLayers)) {
            continue;
        }
        ++expected;
        if (spec.layer < 0) {
            if (spec.internal_name == "lm_head.weight") {
                check_weight(spec, weights.top_chunks(spec.internal_name), every_page);
                CHECK_THROWS_AS(weights.top(spec.internal_name), std::out_of_range);
            } else {
                check_weight(spec, std::span(&weights.top(spec.internal_name), 1), pages("top"));
            }
            continue;
        }
        check_weight(spec, std::span(&weights.at(spec.layer, table_name(spec.internal_name)), 1), pages(kind(spec)));
    }
    CHECK(weights.size() == expected);
    CHECK(read_back == std::set<std::string>{"chunked", "plain", "top"});
    CHECK_THROWS_AS(weights.at(2, "linear_attn.in_proj_z.weight"), std::out_of_range);

    // Context::gguf and direct dense::upload_sharded(GgufSet) on unloaded layer 2 tensors.
    REQUIRE(s.engram.context != nullptr);
    CHECK(s.engram.context->gguf == &model());
    const GgufTensorSpec& plain = plan_spec("layers.2.mlp.gate.weight");
    const GgufTensorSpec& sharded = plan_spec("layers.2.linear_attn.in_proj_z.weight");
    CHECK_THROWS_AS(s.engram.context->upload(plain.internal_name), std::logic_error);
    CHECK_THROWS_AS(s.engram.context->upload_sharded(table, sharded.internal_name), std::logic_error);
    check_weight(sharded, ttiom::dense::upload_sharded(device(), model(), table, sharded));
    CHECK_THROWS_AS(ttiom::dense::upload_sharded(device(), model(), table, plain), std::invalid_argument);
}

}  // namespace

TEST_CASE("open uploads exactly the dense tensors of the chosen layers; one tensor's pages of each kind unchanged") {
    check_open_uploads(false);
}

TEST_CASE("open uploads exactly the dense tensors of the chosen layers, every page unchanged") {
    check_open_uploads(true);
}

TEST_CASE("ds::Linear at a 256-row chunk: in_proj_z and self_attn.v_proj as interleaved linear") {
    namespace ds = ttiom::dense::ds;
    Shared& s = shared();
    const auto& weights = identity_recipe(*s.stack).weights();
    const auto table = qwen4_table();
    constexpr std::uint32_t kRows = 256;
    const auto host = [](const ttnn::Tensor& t) {
        return ttnn::to_layout(ttnn::typecast(t, ttnn::DataType::FLOAT32), ttnn::Layout::ROW_MAJOR).to_vector<float>();
    };
    constexpr std::pair<int, const char*> kTargets[] = {
        {0, "linear_attn.in_proj_z.weight"},
        {3, "self_attn.v_proj.weight"},
    };
    for (const auto& [layer, name] : kTargets) {
        CAPTURE(layer);
        CAPTURE(name);
        const ttnn::Tensor& w = weights.at(layer, name);
        const std::uint32_t K = w.logical_shape()[-2], N = w.logical_shape()[-1];
        std::vector<float> v(std::size_t{kRows} * K);
        std::uint32_t z = 12345;
        for (float& x : v) {
            z = (z * 1'664'525U) + 1'013'904'223U;
            x = (static_cast<float>(z >> 8) / 16777216.0f) - 0.5f;
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, kRows, K}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        const ttnn::Tensor x =
            ttnn::typecast(ttnn::Tensor::from_vector(std::move(v), spec, &device()), ttnn::DataType::BFLOAT16);
        const ttnn::Tensor out = ttnn::zeros(
            ttnn::Shape({1, 1, kRows, N}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        const auto lofi = tt::tt_metal::MathFidelity::LoFi;
        ds::Linear::of(device(), table, name, w, kRows, lofi).run(x, w, out);
        const ttnn::Tensor want = ttnn::linear(
            x,
            ttnn::to_memory_config(w, tt::tt_metal::MemoryConfig{}),
            std::nullopt,
            false,
            false,
            std::nullopt,
            ttnn::DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(lofi));
        CHECK(host(out) == host(want));
    }
}

TEST_CASE("dense::page_view of an L1-interleaved tensor: the same pages as of a DRAM copy; sharded refused") {
    namespace dense = ttiom::dense;
    constexpr std::uint32_t H = 64, R = 32, D = 512, G = 8;
    std::vector<bfloat16> v(std::size_t{H} * R * D);
    for (std::size_t i = 0; i < v.size(); ++i) {  // finite normal bf16 bit patterns, no period of a power of two
        v[i] = std::bit_cast<bfloat16>(static_cast<std::uint16_t>(0x0080 + (i % 32'507)));
    }
    const auto make = [&](const tt::tt_metal::MemoryConfig& mc) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, H, R, D}),
            tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
        return ttnn::Tensor::from_vector(std::vector<bfloat16>(v), spec, &device());
    };
    const auto bits = [](const ttnn::Tensor& t) {
        std::vector<std::uint16_t> b;
        for (const bfloat16 x : t.to_vector<bfloat16>()) {
            b.push_back(std::bit_cast<std::uint16_t>(x));
        }
        return b;
    };
    const ttnn::Tensor l1 = make(ttnn::L1_MEMORY_CONFIG), dram = make(tt::tt_metal::MemoryConfig{});
    REQUIRE(l1.memory_config() == ttnn::L1_MEMORY_CONFIG);

    const ttnn::Tensor groups = dense::page_view(l1, ttnn::Shape({1, G, R, H / G * D}));
    CHECK(groups.memory_config() == ttnn::L1_MEMORY_CONFIG);
    std::vector<std::uint16_t> want(v.size());
    for (std::uint32_t h = 0; h < H; ++h) {
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t d = 0; d < D; ++d) {
                const std::size_t to =
                    ((((std::size_t{h} / G) * R) + r) * (H / G) * D) + ((std::size_t{h} % G) * D) + d;
                want[to] = std::bit_cast<std::uint16_t>(v[(((std::size_t{h} * R) + r) * D) + d]);
            }
        }
    }
    CHECK(bits(groups) == want);
    const ttnn::Shape rows({1, H * R / 32, D / 32, 1024});
    CHECK(
        bits(dense::page_view(l1, rows, 0, ttnn::Layout::ROW_MAJOR)) ==
        bits(dense::page_view(dram, rows, 0, ttnn::Layout::ROW_MAJOR)));

    const tt::tt_metal::MemoryConfig sharded(
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
        tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {7, 7})),
            {H * R / 64, D},
            tt::tt_metal::ShardOrientation::ROW_MAJOR));
    CHECK_THROWS_AS(dense::page_view(make(sharded), ttnn::Shape({1, G, R, H / G * D})), std::invalid_argument);
}

TEST_CASE("The memory report at open: every class, weights, the hook lines") {
    Shared& s = shared();
    const auto& report = dense_testing::memory_report(*s.stack);
    for (const char* line :
         {"weights", "kv", "activations", "sweep_store", "hook engram", "hook moe", "trace_region", "free_dram"}) {
        CAPTURE(line);
        CHECK(s.open_log.find(std::string("dense memory: ") + line + " ") != std::string::npos);
    }
    std::size_t chosen = 0;
    std::size_t chosen_count = 0;
    for (const GgufTensorSpec& spec : qwen4_plan().tensors) {
        if (spec_uploaded(spec, kWeightLayers)) {
            chosen += spec_bytes(spec);
            ++chosen_count;
        }
    }
    CHECK(std::abs(static_cast<double>(report.weights) - static_cast<double>(chosen)) <= chosen * 0.001);

    // The loaded dense plan records match the uploads and the digest; StageEnv exposes the same records.
    REQUIRE(report.dense_plan != nullptr);
    CHECK(report.dense_plan_digest == report.dense_plan->digest);
    CHECK(report.dense_plan_digest == ttiom::dense::dense_plan_digest(report.dense_plan->matrices).hex());
    CHECK(report.dense_plan->matrices.size() == chosen_count);
    std::size_t plan_bytes = 0;
    for (const ttiom::dense::MatrixPlan& matrix : report.dense_plan->matrices) {
        ttiom::dense::validate_matrix_plan(matrix);
        plan_bytes += matrix.padded_bytes;
    }
    CHECK(plan_bytes == chosen);
    {
        qwen4::Program& program = ttiom::dense::detail::program(*s.stack, 32);
        const std::string_view name = "layers.0.linear_attn.in_proj_z.weight";
        const ttiom::dense::MatrixPlan& env_plan = program.env().dense_plan(name);
        const ttiom::dense::MatrixPlan& spec_plan = plan_spec(name).plan;
        CHECK(env_plan.internal_name == spec_plan.internal_name);
        CHECK(env_plan.logical == spec_plan.logical);
        CHECK(env_plan.layout.kind == spec_plan.layout.kind);
        CHECK(env_plan.layout.chunks == spec_plan.layout.chunks);
        CHECK(program.env().dense_plans().size() == report.dense_plan->matrices.size());
        CHECK_THROWS_AS(program.env().dense_plan("layers.0.missing"), std::out_of_range);
    }
    REQUIRE(report.hooks.size() == 2);
    CHECK(report.hooks[0].first == "engram");
    CHECK(report.hooks[1].first == "moe");
    const auto engram = static_cast<std::int64_t>(report.hooks[0].second);
    CHECK(std::abs(engram - static_cast<std::int64_t>(kEngramPrepareBytes)) <= 64 * 1024);
    CHECK(report.trace_region == ttiom::dense::DeviceConfig{}.trace_region_bytes);
    CHECK(report.free_dram > 0);
    CHECK(report.sweep_store == 0);  // sweep_tokens = chunk_tokens: no Prefill Sweep, no store

    // The hooks' prepare ran once each, Engram first, after every DENSE buffer; the MoE hook allocates nothing.
    std::vector<std::string> prepares;
    std::copy_if(s.recorder.calls.begin(), s.recorder.calls.end(), std::back_inserter(prepares), [](const auto& c) {
        return c.ends_with(".prepare");
    });
    CHECK(prepares == std::vector<std::string>{"engram.prepare", "moe.prepare"});
    CHECK(s.moe.allocated_at_prepare - s.engram.allocated_at_prepare == report.hooks[0].second);
    CHECK(report.hooks[1].second == 0);
    CHECK(s.allocated_after_open - s.moe.allocated_at_prepare < std::size_t{512} << 10);
}

TEST_CASE("engram_rows: the hook's rows at an Engram layer, nullptr without a hook, a throw at any other layer") {
    Shared& s = shared();
    const Config config{.context_length = 4'096, .chunk_tokens = 2'048};
    ttiom::dense::ShapeEnv env{.device = device(), .R = 32, .config = config};
    qwen4::Program& program = ttiom::dense::detail::program(*s.stack, 32);
    const std::vector<int> layers{1};
    ttiom::dense::SegmentHooks without(s.moe, nullptr, env, program, layers);
    CHECK(without.engram_rows(1) == nullptr);
    CHECK_THROWS_AS(without.engram_rows(2), std::logic_error);
    ttiom::dense::SegmentHooks with(s.moe, &s.engram, env, program, layers);
    s.recorder.R = 32;
    s.recorder.calls.clear();
    CHECK(with.engram_rows(1) == &s.engram.buffer);
    CHECK_THROWS_AS(with.engram_rows(2), std::logic_error);
    CHECK(s.recorder.calls == std::vector<std::string>{"engram.rows 1"});
    s.recorder.calls.clear();
}

TEST_CASE("The hook contract with identity stages: call order and data over six steps") {
    Shared& s = shared();
    struct Planned {
        Mode mode;
        int rows;
        bool restart;
        Logits logits;
    };
    const std::vector<Planned> steps{
        {Mode::Decode, 1, true, Logits::Last},
        {Mode::Score, 16, false, Logits::All},
        {Mode::Prefill, 20, false, Logits::Last},
        {Mode::Prefill, 2'048, true, Logits::Last},
        {Mode::Prefill, 1'000, false, Logits::Last},
        {Mode::Decode, 1, false, Logits::Last},
    };
    const auto expected = expected_calls(true);
    dense_testing::set_replay(*s.stack, false);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(i);
        const Planned& p = steps[i];
        s.recorder.calls.clear();
        run_step(s, p.mode, p.rows, p.restart ? 0 : s.stack->position(), p.logits, 100 + i);
        std::vector<std::string> want = expected;
        if (p.restart) {
            want.insert(want.begin(), "moe.drain_pending");  // Runtime::reset drains pending picks
        }
        CHECK(s.recorder.calls == want);
        if (i == 4) {  // the 1,000-row chunk leaves rows 1,000-2,047 of the chunk shape zero
            check_embed_rows(s, 2'048, tokens(1'000, 100 + i), 1'000);
        }
    }
    dense_testing::set_replay(*s.stack, true);
}

TEST_CASE("Padding rows of embed_rows read back zero; logits() as Step::logits asked") {
    Shared& s = shared();
    run_step(s, Mode::Score, 16, 0, Logits::All, 200);
    auto logits = s.stack->logits();
    CHECK(logits.size() == std::size_t{16} * kVocab);
    CHECK(std::all_of(logits.begin(), logits.end(), [](float v) { return v == 0.0f; }));

    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::Last, 201);
    check_embed_rows(s, 32, tokens(1, 201), 1);
    logits = s.stack->logits();
    CHECK(logits.size() == std::size_t{kVocab});
    CHECK(std::all_of(logits.begin(), logits.end(), [](float v) { return v == 0.0f; }));
    CHECK(s.stack->sample(ttiom::dense::Sampling{}, 0) == 0);

    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::None, 202);
    CHECK(s.stack->logits().empty());
}

// docs/adr/014-qw4-mtp.md decision 2: the draw's key is the Request's generated-token index the caller gives, never the
// Session's position.
TEST_CASE("sample keys each entry on the index it is given, not the Session's position") {
    Shared& s = shared();
    run_step(s, Mode::Prefill, 20, 0, Logits::Last, 210);
    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::Last, 211);
    REQUIRE(s.stack->position() == 21);
    head_entries.clear();
    CHECK(s.stack->sample(ttiom::dense::Sampling{.seed = 5}, 7) == 0);
    REQUIRE(head_entries.size() == 1);
    CHECK(head_entries[0].index == 7);
    CHECK(head_entries[0].row == 0);
    CHECK(head_entries[0].sampling.seed == 5);

    head_entries.clear();
    const std::vector<ttiom::dense::RowSample> list{
        {.row = 0, .sampling = {.temperature = 0.0f}, .index = 0},
        {.row = 0, .sampling = {.temperature = 0.0f}, .index = 3'000}};
    CHECK(s.stack->sample(list) == std::vector<std::int32_t>{0, 0});
    REQUIRE(head_entries.size() == 2);
    CHECK(head_entries[0].index == 0);
    CHECK(head_entries[1].index == 3'000);
}

TEST_CASE("A rejected step makes no hook call; start_pos 0 resets SessionState and position()") {
    Shared& s = shared();
    run_step(s, Mode::Prefill, 20, 0, Logits::Last, 300);
    s.recorder.calls.clear();
    auto& state = dynamic_cast<RecordingStatePart&>(*identity_recipe(*s.stack).session_state().gdn);
    state.resets.clear();
    const auto t = tokens(2, 301);
    for (const Step& bad : {
             Step{.mode = Mode::Decode, .tokens = t, .start_pos = 20, .logits = Logits::Last},  // 2 decode rows
             Step{.mode = Mode::Prefill, .tokens = t, .start_pos = 7, .logits = Logits::Last},  // neither 0 nor 20
         }) {
        CHECK_THROWS_AS(s.stack->run(bad), std::invalid_argument);
        CHECK(s.recorder.calls.empty());
        CHECK(state.resets.empty());
        CHECK(s.stack->position() == 20);
    }

    run_step(s, Mode::Prefill, 5, 0, Logits::Last, 302);
    CHECK(s.stack->position() == 5);
    CHECK(state.resets == std::vector<int>{0});
}

namespace {

class RecordingSink : public PointSink {
public:
    RecordingSink(LayerStack& stack, int R, bool runs) : stack_(stack), R_(R), runs_(runs) {}

    void step_begin(const Step& step) override {
        calls.emplace_back("step_begin");
        rows_ = static_cast<int>(step.tokens.size());
    }
    bool runs_layer(int /*layer*/) const override { return runs_; }
    void at_point(std::string_view name, int layer, ttnn::Tensor& t, int rows, const PointMap* map) override {
        calls.push_back(std::string(name) + " " + std::to_string(layer));
        CAPTURE(calls.back());
        CHECK(rows == rows_);
        CHECK(map == nullptr);
        qwen4::Buffers& b = identity_buffers(stack_, R_);
        const ttnn::Tensor* role = &b.streams;
        if (name == "embed") {
            role = &b.e0;
        } else if (name == "routed.out") {
            role = &b.routed;
        } else if (name == "ffn.y") {
            role = &b.ffn_y;
        } else if (name == "mid") {
            role = &b.mid;
        }
        CHECK(&t == role);
    }
    void step_end() override { calls.emplace_back("step_end"); }

    static std::vector<std::string> expected(bool engram) {
        std::vector<std::string> c{"step_begin", "embed -1"};
        const auto at = [&](const char* name, int layer) {
            c.push_back(std::string(name) + " " + std::to_string(layer));
        };
        for (int L = 0; L < kLayers; ++L) {
            if (L > 0) {
                at("routed.out", L - 1);
                at("ffn.y", L - 1);
                at("out", L - 1);
            }
            at("in", L);
            if (engram && kEngramLayers.contains(L)) {
                at("engram.in", L);
            }
            at("mid", L);
        }
        at("routed.out", kLayers - 1);
        at("ffn.y", kLayers - 1);
        at("out", kLayers - 1);
        c.emplace_back("step_end");
        return c;
    }

    std::vector<std::string> calls;

private:
    LayerStack& stack_;
    int R_, rows_ = 0;
    bool runs_;
};

}  // namespace

TEST_CASE("A recording PointSink gets RUNTIME's points of a Score Window, with the role tensors") {
    Shared& s = shared();
    RecordingSink sink(*s.stack, 32, true);
    dense_testing::set_point_sink(*s.stack, &sink);
    run_step(s, Mode::Score, 16, 0, Logits::Last, 400);
    dense_testing::set_point_sink(*s.stack, nullptr);
    CHECK(sink.calls == RecordingSink::expected(true));
}

TEST_CASE("No allocation inside a step: DRAM and L1 totals around Decode, a Score Window and a 2,048-row chunk") {
    Shared& s = shared();
    using tt::tt_metal::BufferType;
    run_step(s, Mode::Prefill, 2'048, 0, Logits::Last, 500);
    run_step(s, Mode::Score, 16, s.stack->position(), Logits::All, 501);
    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::Last, 502);
    struct Planned {
        Mode mode;
        int rows;
        bool restart;
        Logits logits;
    };
    for (const Planned& p : {
             Planned{Mode::Decode, 1, false, Logits::Last},
             Planned{Mode::Score, 16, false, Logits::All},
             Planned{Mode::Prefill, 2'048, true, Logits::Last},
         }) {
        CAPTURE(static_cast<int>(p.mode));
        const std::size_t dram = allocated(BufferType::DRAM), l1 = allocated(BufferType::L1);
        run_step(s, p.mode, p.rows, p.restart ? 0 : s.stack->position(), p.logits, 510);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        CHECK(allocated(BufferType::DRAM) == dram);
        CHECK(allocated(BufferType::L1) == l1);
    }
}

TEST_CASE("Chunk step runs shared_expert (b_begin) before moe.route while preserving hook order and bitwise logits") {
    Shared& s = shared();
    s.recorder.calls.clear();
    dense_testing::set_segment_b_hook(
        *s.stack, [&](int layer) { s.recorder.calls.push_back("b_begin " + std::to_string(layer)); });
    run_step(s, Mode::Prefill, 2'048, 0, Logits::Last, 520);
    const auto overlap_span = s.stack->logits();
    const std::vector<float> overlap_logits(overlap_span.begin(), overlap_span.end());
    REQUIRE(!overlap_logits.empty());
    // For every layer: b_begin L appears before moe.route L, followed by moe.hot L and moe.cold L.
    for (int L = 0; L < kLayers; ++L) {
        const auto find_call = [&](const std::string& name) {
            return std::find(s.recorder.calls.begin(), s.recorder.calls.end(), name);
        };
        const auto b_begin = find_call("b_begin " + std::to_string(L));
        const auto route = find_call("moe.route " + std::to_string(L));
        const auto hot = find_call("moe.hot " + std::to_string(L));
        const auto cold = find_call("moe.cold " + std::to_string(L));
        REQUIRE(b_begin != s.recorder.calls.end());
        REQUIRE(route != s.recorder.calls.end());
        REQUIRE(hot != s.recorder.calls.end());
        REQUIRE(cold != s.recorder.calls.end());
        CHECK(b_begin < route);
        CHECK(route < hot);
        CHECK(hot < cold);
    }
    // Non-overlapped chunk step (sync_segments = true) must not invoke b_begin and must match logits bit for bit.
    s.recorder.calls.clear();
    ttiom::perf::Breakdown sync_bd(ttiom::perf::Breakdown::Options{.sync_segments = true, .layers = kLayers});
    dense_testing::set_breakdown(*s.stack, &sync_bd);
    run_step(s, Mode::Prefill, 2'048, 0, Logits::Last, 520);
    const auto sync_span = s.stack->logits();
    const std::vector<float> sync_logits(sync_span.begin(), sync_span.end());
    dense_testing::set_breakdown(*s.stack, nullptr);
    CHECK(std::none_of(s.recorder.calls.begin(), s.recorder.calls.end(), [](const std::string& c) {
        return c.starts_with("b_begin ");
    }));
    REQUIRE(sync_logits.size() == overlap_logits.size());
    CHECK(std::memcmp(overlap_logits.data(), sync_logits.data(), overlap_logits.size() * sizeof(float)) == 0);
    // Decode (R = 32) must not invoke b_begin.
    s.recorder.calls.clear();
    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::None, 521);
    CHECK(std::none_of(s.recorder.calls.begin(), s.recorder.calls.end(), [](const std::string& c) {
        return c.starts_with("b_begin ");
    }));
    dense_testing::set_segment_b_hook(*s.stack, nullptr);
}

TEST_CASE("Segment H dispatches H_ids (H) vs H_logits (Hv1) iff logits != None or head_logits") {
    Shared& s = shared();
    auto& head = dynamic_cast<IdentityHead&>(ttiom::dense::detail::program(*s.stack, 32).head());
    struct Case {
        Mode mode;
        int rows;
        Logits logits;
        bool head_logits;
        int expected_variant;
    };
    const std::vector<Case> cases{
        {Mode::Decode, 1, Logits::None, false, 0},
        {Mode::Decode, 1, Logits::Last, false, 1},
        {Mode::Decode, 1, Logits::None, true, 1},
        {Mode::Score, 4, Logits::All, false, 1},
        {Mode::Decode, 1, Logits::None, false, 0},
        {Mode::Decode, 1, Logits::Last, true, 1},
    };
    for (const bool replay : {true, false}) {
        dense_testing::set_replay(*s.stack, replay);
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const Case& c = cases[i];
            CAPTURE(replay);
            CAPTURE(i);
            CAPTURE(static_cast<int>(c.logits));
            CAPTURE(c.head_logits);
            head.last_eager_variant = -1;
            const auto t = tokens(c.rows, static_cast<std::uint32_t>(550 + i));
            s.recorder.R = 32;
            s.recorder.rows = c.rows;
            s.recorder.x = embedding_rows(t);
            s.stack->run(Step{
                .mode = c.mode,
                .tokens = t,
                .start_pos = s.stack->position(),
                .logits = c.logits,
                .head_logits = c.head_logits});
            CHECK(head.h_logits() == (c.expected_variant == 1));
            CHECK(head.marker_variant() == c.expected_variant);
            if (replay) {
                CHECK(head.last_eager_variant == -1);
            } else {
                CHECK(head.last_eager_variant == c.expected_variant);
            }
        }
    }
    dense_testing::set_replay(*s.stack, true);
}

// The last case: it replaces the shared stack.
TEST_CASE("Open at 131,072 with no weights and no Engram hook: activation bounds, a first step skipping every layer") {
    Shared& s = shared();
    s.stack.reset();
    Recorder recorder;
    RecordingMoeHook moe(recorder);
    std::ostringstream log;
    std::streambuf* old = std::clog.rdbuf(log.rdbuf());
    std::unique_ptr<LayerStack> stack;
    try {
        stack = open_identity(
            device(),
            model(),
            Config{.context_length = 131'072, .chunk_tokens = 2'048},
            moe,
            nullptr,
            std::vector<int>{},
            false);
    } catch (...) {
        std::clog.rdbuf(old);
        throw;
    }
    std::clog.rdbuf(old);
    std::clog << log.str();
    CHECK(recorder.open_R == std::vector<int>{2'048, 32});
    REQUIRE(!recorder.calls.empty());
    CHECK(recorder.calls.front() == "moe.prepare");
    recorder.calls.clear();
    const auto& report = dense_testing::memory_report(*stack);
    CHECK(report.weights == 0);
    CHECK(identity_recipe(*stack).weights().size() == 0);
    CHECK(report.activations > 0);

    RecordingSink sink(*stack, 32, false);
    dense_testing::set_point_sink(*stack, &sink);
    const auto t = tokens(1, 600);
    recorder.R = 32;
    recorder.rows = 1;
    recorder.x.clear();  // no layer ran: x_host() is all zeros
    stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::Last});
    std::vector<std::string> want = expected_calls(false);
    want.insert(want.begin(), "moe.drain_pending");  // Runtime::reset drains pending picks
    CHECK(recorder.calls == want);
    CHECK(sink.calls == RecordingSink::expected(false));
    stack.reset();
}

namespace {

class MultiVariantMoeHook final : public MoeHook {
public:
    int variants(int /*layer*/) const override { return 6; }
    int route(const MoeInput&) override { return next_variant; }
    void hot(const MoeDeviceInput& in) override { hot_variants.emplace_back(in.layer, in.variant); }
    void cold(const MoeInput&) override {}
    void combine(const MoeDeviceInput&, ttnn::Tensor&) override {}

    int next_variant = 1;
    std::vector<std::pair<int, int>> hot_variants;
};

}  // namespace

TEST_CASE("Gated B_L capture skips unreachable buckets and falls back eagerly on uncaptured variants") {
    using ttiom::dense::SegmentId;
    const auto b_seg = [](int layer, int v) {
        return SegmentId{.kind = SegmentId::Kind::B, .layer = layer, .variant = v};
    };

    // 1. sessions=1, verify_rows=0: max_distinct_slots = 8 -> captures only B_Lv1 (82 total segments).
    {
        MultiVariantMoeHook moe;
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 32, .sessions = 1, .verify_rows = 0},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        CHECK(dense_testing::trace_stats(*stack).bytes.size() == 82);
        for (const int L : {0, kLayers - 1}) {
            CAPTURE(L);
            CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(L, 0)));
            CHECK(dense_testing::has_trace(*stack, b_seg(L, 1)));
            for (int v = 2; v < 6; ++v) {
                CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(L, v)));
            }
        }

        const auto t = tokens(1, 610);
        // Captured v1 replays (no host hot() calls during step).
        moe.hot_variants.clear();
        moe.next_variant = 1;
        stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::None});
        CHECK(moe.hot_variants.empty());

        // Uncaptured v0 and v3 fall back eagerly with the requested variant.
        for (const int uncaptured : {0, 3}) {
            CAPTURE(uncaptured);
            moe.hot_variants.clear();
            moe.next_variant = uncaptured;
            stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = stack->position(), .logits = Logits::None});
            REQUIRE(moe.hot_variants.size() == static_cast<std::size_t>(kLayers));
            for (int L = 0; L < kLayers; ++L) {
                CHECK(moe.hot_variants[static_cast<std::size_t>(L)] == std::pair{L, uncaptured});
            }
        }
        stack.reset();
    }

    // 2. sessions=1, verify_rows=4: max_distinct_slots = 32 -> captures B_Lv1..v3 (162 total segments).
    {
        MultiVariantMoeHook moe;
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 32, .sessions = 1, .verify_rows = 4},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        CHECK(dense_testing::trace_stats(*stack).bytes.size() == 162);
        for (const int L : {0, kLayers - 1}) {
            CAPTURE(L);
            CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(L, 0)));
            CHECK(dense_testing::has_trace(*stack, b_seg(L, 1)));
            CHECK(dense_testing::has_trace(*stack, b_seg(L, 2)));
            CHECK(dense_testing::has_trace(*stack, b_seg(L, 3)));
            CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(L, 4)));
            CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(L, 5)));
        }

        const auto t = tokens(1, 611);
        moe.hot_variants.clear();
        moe.next_variant = 3;
        stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::None});
        CHECK(moe.hot_variants.empty());

        moe.hot_variants.clear();
        moe.next_variant = 4;
        stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = stack->position(), .logits = Logits::None});
        REQUIRE(moe.hot_variants.size() == static_cast<std::size_t>(kLayers));
        for (int L = 0; L < kLayers; ++L) {
            CHECK(moe.hot_variants[static_cast<std::size_t>(L)] == std::pair{L, 4});
        }
        stack.reset();
    }
}

TEST_CASE("Fast-path Layers: 1-row Decode skips host routing and replays B_L v1; multi-row and PointSink use host") {
    using ttiom::dense::SegmentId;
    Recorder recorder;
    RecordingMoeHook moe(recorder);
    for (int l = 0; l < kLayers; l += 2) {
        moe.fast_layers.insert(l);
    }
    std::unique_ptr<LayerStack> stack = open_identity(
        device(),
        model(),
        Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
        moe,
        nullptr,
        std::vector<int>{},
        false);
    const auto b_seg = [](int layer, int v) {
        return SegmentId{.kind = SegmentId::Kind::B, .layer = layer, .variant = v};
    };
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        if (moe.is_fast_path(l)) {
            CHECK(dense_testing::has_trace(*stack, b_seg(l, 1)));
            CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(l, 0)));
        } else {
            CHECK(dense_testing::has_trace(*stack, b_seg(l, 0)));
            CHECK_FALSE(dense_testing::has_trace(*stack, b_seg(l, 1)));
        }
    }

    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
    dense_testing::set_breakdown(*stack, &bd);
    const auto run_local = [&](Mode mode, int rows, std::int64_t start_pos, Logits logits, std::uint32_t seed) {
        const auto t = tokens(rows, seed);
        recorder.R = rows <= 32 ? 32 : 2'048;
        recorder.rows = rows;
        recorder.x = embedding_rows(t);
        recorder.calls.clear();
        stack->run(Step{.mode = mode, .tokens = t, .start_pos = start_pos, .logits = logits});
        CHECK(stack->position() == start_pos + rows);
    };
    const auto has = [&](const std::string& s) {
        return std::find(recorder.calls.begin(), recorder.calls.end(), s) != recorder.calls.end();
    };

    // 1-row Decode: fast layers call device_routed and replay B_L v1, no host route/cold/hot; others host-route.
    {
        const auto before = bd.totals();
        [&] {
            moe.last_fast_mask = 0;
            run_local(Mode::Decode, 1, 0, Logits::None, 700);
        }();
        const auto delta = bd.totals() - before;
        std::size_t host_layers = 0;
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            const std::string layer = std::to_string(l);
            if (moe.is_fast_path(l)) {
                CHECK(has("moe.device_routed " + layer));
                CHECK_FALSE(has("moe.route " + layer));
                CHECK_FALSE(has("moe.cold " + layer));
                CHECK_FALSE(has("moe.hot " + layer));
            } else {
                ++host_layers;
                CHECK_FALSE(has("moe.device_routed " + layer));
                CHECK(has("moe.route " + layer));
                CHECK(has("moe.cold " + layer));
                CHECK_FALSE(has("moe.hot " + layer));
            }
        }
        CHECK(host_layers == static_cast<std::size_t>(kLayers - moe.fast_layers.size()));
        CHECK(delta.readbacks == host_layers);
        // One enqueue_picks after segment H, carrying the fast-layer mask, before moe.end.
        std::uint64_t want_mask = 0;
        for (const int l : moe.fast_layers) {
            want_mask |= std::uint64_t{1} << l;
        }
        CHECK(moe.last_fast_mask == want_mask);
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.enqueue_picks") == 1);
        const auto enq = std::find(recorder.calls.begin(), recorder.calls.end(), "moe.enqueue_picks");
        const auto end_it = std::find(recorder.calls.begin(), recorder.calls.end(), "moe.end");
        REQUIRE(enq != recorder.calls.end());
        REQUIRE(end_it != recorder.calls.end());
        CHECK(enq < end_it);
        for (const int l : moe.fast_layers) {
            const std::string call = "moe.device_routed " + std::to_string(l);
            CHECK(std::find(recorder.calls.begin(), enq, call) != enq);
        }
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.cq0_finished") == 0);
        // sample's Finish(cq0) reports cq0_finished once, after the run.
        recorder.calls.clear();
        (void)stack->sample(ttiom::dense::Sampling{.temperature = 0.0F}, 0);
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.cq0_finished") == 1);
        REQUIRE(!recorder.calls.empty());
        CHECK(recorder.calls.back() == "moe.cq0_finished");
    }

    // Multi-row Prefill forces the host path on every layer.
    {
        const auto before = bd.totals();
        run_local(Mode::Prefill, 4, 1, Logits::None, 701);
        const auto delta = bd.totals() - before;
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK_FALSE(has("moe.device_routed " + std::to_string(l)));
            CHECK(has("moe.route " + std::to_string(l)));
            CHECK(has("moe.cold " + std::to_string(l)));
        }
        CHECK(delta.readbacks == static_cast<std::uint64_t>(kLayers));
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.enqueue_picks") == 0);
    }

    // An attached PointSink forces the host path even on a 1-row Decode.
    {
        RecordingSink sink(*stack, 32, true);
        dense_testing::set_point_sink(*stack, &sink);
        run_local(Mode::Decode, 1, 5, Logits::None, 702);
        dense_testing::set_point_sink(*stack, nullptr);
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK_FALSE(has("moe.device_routed " + std::to_string(l)));
            CHECK(has("moe.route " + std::to_string(l)));
            CHECK(has("moe.cold " + std::to_string(l)));
            CHECK(has("moe.hot " + std::to_string(l)));
        }
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.enqueue_picks") == 0);
    }

    // A 1-row Score step is host-routed too.
    {
        run_local(Mode::Score, 1, 6, Logits::None, 703);
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK_FALSE(has("moe.device_routed " + std::to_string(l)));
            CHECK(has("moe.route " + std::to_string(l)));
        }
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.enqueue_picks") == 0);
    }

    // A boundary reset drains pending picks through MoeHook::drain_pending().
    {
        run_local(Mode::Decode, 1, 7, Logits::None, 704);
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.enqueue_picks") == 1);
        recorder.calls.clear();
        stack->reset(0);
        CHECK(std::count(recorder.calls.begin(), recorder.calls.end(), "moe.drain_pending") == 1);
    }
    dense_testing::set_breakdown(*stack, nullptr);
    stack.reset();

    // The skip gate matches Router::run's wiring gate: Config::moe_fast_path and fast_path_bindings(layer) must both
    // hold, or A_L never ran route_topk and the host path must route the layer.
    const auto check_host_path = [&](Config cfg, bool provide_bindings) {
        Recorder rec;
        RecordingMoeHook m(rec);
        m.fast_layers.insert(0);
        m.fast_layers.insert(2);
        m.provide_bindings = provide_bindings;
        std::unique_ptr<LayerStack> st = open_identity(device(), model(), cfg, m, nullptr, std::vector<int>{}, false);
        const auto t = tokens(1, 703);
        rec.R = 32;
        rec.rows = 1;
        rec.x = embedding_rows(t);
        rec.calls.clear();
        ttiom::perf::Breakdown b(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*st, &b);
        st->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::None});
        dense_testing::set_breakdown(*st, nullptr);
        const auto has_call = [&](const std::string& s) {
            return std::find(rec.calls.begin(), rec.calls.end(), s) != rec.calls.end();
        };
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK_FALSE(has_call("moe.device_routed " + std::to_string(l)));
            CHECK(has_call("moe.route " + std::to_string(l)));
            CHECK(has_call("moe.cold " + std::to_string(l)));
        }
        CHECK_FALSE(has_call("moe.enqueue_picks"));
        CHECK(b.totals().readbacks == static_cast<std::uint64_t>(kLayers));
        st.reset();
    };
    check_host_path(
        Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true}, /*provide_bindings=*/false);
    check_host_path(
        Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = false}, /*provide_bindings=*/true);
}

namespace {

std::size_t count_prefix(const std::vector<std::string>& calls, const std::string& prefix) {
    return static_cast<std::size_t>(
        std::count_if(calls.begin(), calls.end(), [&](const std::string& c) { return c.starts_with(prefix); }));
}

void run_decode_one(LayerStack& stack, RecordingMoeHook& moe, Recorder& rec, std::uint32_t seed, Logits logits) {
    const auto t = tokens(1, seed);
    rec.R = 32;
    rec.rows = 1;
    rec.x = embedding_rows(t);
    rec.calls.clear();
    moe.last_fast_mask = 0;
    stack.run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = stack.position(), .logits = logits});
}

}  // namespace

TEST_CASE("Fused captures and unified replay: Engram upload before single U trace, both head variants") {
    Recorder rec;
    RecordingMoeHook moe(rec);
    RecordingEngramHook engram(rec);
    for (int l = 0; l < kLayers; ++l) {
        moe.fast_layers.insert(l);
    }
    std::unique_ptr<LayerStack> stack = open_identity(
        device(),
        model(),
        Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
        moe,
        &engram,
        std::vector<int>{},
        false);
    const auto& stats = dense_testing::trace_stats(*stack);
    CHECK(stats.bytes.size() == 124);
    CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = 40}));
    CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = 40, .variant = 1}));
    for (int l : {0, 1, 39}) {
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = l, .variant = 1}));
    }
    CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::B, .layer = 0}));
    CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::B, .layer = 0, .variant = 1}));

    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
    dense_testing::set_breakdown(*stack, &bd);
    auto* head = dynamic_cast<IdentityHead*>(&ttiom::dense::detail::program(*stack, 32).head());
    REQUIRE(head != nullptr);
    // Greedy head variant 0.
    {
        const auto before = bd.totals();
        run_decode_one(*stack, moe, rec, 800, Logits::None);
        const auto delta = bd.totals() - before;
        CHECK(delta.replays == 1U);
        CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"engram.upload(1)", "U"});
        CHECK(moe.last_fast_mask == ((std::uint64_t{1} << kLayers) - 1));
        CHECK(count_prefix(rec.calls, "moe.device_routed ") == kLayers);
        CHECK(count_prefix(rec.calls, "moe.route ") == 0);
        CHECK(count_prefix(rec.calls, "moe.cold ") == 0);
        CHECK(count_prefix(rec.calls, "moe.hot ") == 0);
        CHECK(std::count(rec.calls.begin(), rec.calls.end(), "moe.enqueue_picks") == 1);
        CHECK(std::count(rec.calls.begin(), rec.calls.end(), "engram.upload 1") == 1);
        CHECK_FALSE(head->h_logits());
    }
    // Logits head variant 1.
    {
        const auto before = bd.totals();
        run_decode_one(*stack, moe, rec, 801, Logits::Last);
        const auto delta = bd.totals() - before;
        CHECK(delta.replays == 1U);
        CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"engram.upload(1)", "Uv1"});
        CHECK(moe.last_fast_mask == ((std::uint64_t{1} << kLayers) - 1));
        CHECK(count_prefix(rec.calls, "moe.route ") == 0);
        CHECK(count_prefix(rec.calls, "moe.cold ") == 0);
        CHECK(std::count(rec.calls.begin(), rec.calls.end(), "engram.upload 1") == 1);
        CHECK(head->h_logits());
    }
    CHECK(bd.totals().readbacks == 0);
    dense_testing::set_breakdown(*stack, nullptr);
    stack.reset();
}

TEST_CASE("Unified trace capture spans all 40 layers with Engram uploaded before U") {
    Recorder rec;
    RecordingMoeHook moe(rec);
    RecordingEngramHook engram(rec);
    for (int l = 0; l < kLayers; ++l) {
        moe.fast_layers.insert(l);
    }

    struct LayerVisitStage final : qwen4::Stage {
        std::vector<int>& visits;
        explicit LayerVisitStage(std::vector<int>& v) : visits(v) {}
        void run(int layer) override { visits.push_back(layer); }
    };

    std::vector<int> current_layers;
    std::map<std::string, std::vector<int>> captured_layers;
    struct ObserverGuard {
        ~ObserverGuard() { dense_testing::set_capture_observer({}); }
    } observer_guard;
    dense_testing::set_capture_observer([&](SegmentId id, bool begin) {
        if (begin) {
            current_layers.clear();
        } else {
            captured_layers[ttiom::dense::name(id)] = current_layers;
        }
    });

    qwen4::RecipeOptions opts;
    opts.layers = std::vector<int>{};
    opts.top = false;
    opts.allocate_state = false;
    opts.configure_state = [](qwen4::SessionState& state) { state.gdn = std::make_unique<RecordingStatePart>(); };
    opts.make_slots = [&](qwen4::StageEnv& env, qwen4::Slots& slots) {
        slots.gdn = std::make_unique<NoopStage>();
        slots.qsa = std::make_unique<NoopStage>();
        slots.engram = std::make_unique<IdentityEngram>(env);
        slots.router = std::make_unique<IdentityRouter>(env);
        slots.ffn_combine = std::make_unique<NoopStage>();
        slots.shared_expert = std::make_unique<NoopStage>();
        slots.gr_read_attn = std::make_unique<LayerVisitStage>(current_layers);
        slots.gr_write_attn = std::make_unique<NoopStage>();
        slots.gr_read_ffn = std::make_unique<IdentityGrReadFfn>(env);
        slots.gr_write_ffn = std::make_unique<NoopStage>();
        slots.final_mix = std::make_unique<NoopStage>();
        slots.head = std::make_unique<IdentityHead>(env);
    };
    const Config cfg{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true};
    auto recipe = std::make_unique<qwen4::Recipe>(model(), cfg, qwen4::Precision{}, std::move(opts));
    std::unique_ptr<LayerStack> stack =
        ttiom::dense::detail::open(device(), model(), cfg, std::move(recipe), moe, &engram, nullptr);

    const auto& stats = dense_testing::trace_stats(*stack);
    REQUIRE(captured_layers.size() == stats.bytes.size());

    std::vector<int> all_layers(static_cast<std::size_t>(kLayers));
    for (int l = 0; l < kLayers; ++l) {
        all_layers[static_cast<std::size_t>(l)] = l;
    }
    for (const char* u_name : {"U", "Uv1"}) {
        REQUIRE(captured_layers.contains(u_name));
        CHECK(captured_layers.at(u_name) == all_layers);
    }

    run_decode_one(*stack, moe, rec, 805, Logits::None);
    CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"engram.upload(1)", "U"});
}
TEST_CASE("Mixed fast layers: AB_L gating and host->fast / fast->host transitions") {
    Recorder rec;
    RecordingMoeHook moe(rec);
    for (int l : {2, 3, 5}) {
        moe.fast_layers.insert(l);
    }
    std::unique_ptr<LayerStack> stack = open_identity(
        device(),
        model(),
        Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
        moe,
        nullptr,
        std::vector<int>{},
        false);
    CHECK(dense_testing::trace_stats(*stack).bytes.size() == 83);
    CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 3, .variant = 1}));
    CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 2, .variant = 1}));
    CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 5, .variant = 1}));
    CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers}));

    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
    dense_testing::set_breakdown(*stack, &bd);
    run_decode_one(*stack, moe, rec, 810, Logits::None);
    std::vector<std::string> want;
    for (int l = 0; l < kLayers; ++l) {
        if (l == 3) {
            want.push_back("AB_3");
        } else if (moe.fast_layers.contains(l)) {
            want.push_back("A_" + std::to_string(l));
            want.push_back("B_" + std::to_string(l) + "v1");
        } else {
            want.push_back("A_" + std::to_string(l));
            want.push_back("B_" + std::to_string(l));
        }
    }
    want.push_back("H");
    CHECK(dense_testing::last_step_sequence(*stack) == want);
    CHECK(count_prefix(rec.calls, "moe.device_routed 2") == 1);
    CHECK(count_prefix(rec.calls, "moe.device_routed 3") == 1);
    CHECK(count_prefix(rec.calls, "moe.device_routed 5") == 1);
    CHECK(count_prefix(rec.calls, "moe.device_routed ") == 3);
    CHECK(count_prefix(rec.calls, "moe.route ") == kLayers - 3);
    CHECK(count_prefix(rec.calls, "moe.cold ") == kLayers - 3);
    CHECK(count_prefix(rec.calls, "moe.hot ") == 0);
    std::uint64_t mask = (std::uint64_t{1} << 2) | (std::uint64_t{1} << 3) | (std::uint64_t{1} << 5);
    CHECK(moe.last_fast_mask == mask);
    CHECK(bd.totals().readbacks == static_cast<std::uint64_t>(kLayers - 3));
    dense_testing::set_breakdown(*stack, nullptr);
    stack.reset();
}
TEST_CASE("Verify mode keeps staged A/B, eager keeps A/B, PointSink and multi-row stay host") {
    // 1. Verify mode: all 40 fast, staged A_L + readback + verify + B_L v1, no AB/U replay.
    {
        Recorder rec;
        RecordingMoeHook moe(rec);
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        moe.init_fast_tensors();
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true, .moe_fast_path_verify = true},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);
        run_decode_one(*stack, moe, rec, 820, Logits::None);
        const auto& seq = dense_testing::last_step_sequence(*stack);
        REQUIRE(seq.size() == 2 * kLayers + 1);
        for (int l = 0; l < kLayers; ++l) {
            CHECK(seq[static_cast<std::size_t>(2 * l)] == "A_" + std::to_string(l));
            CHECK(seq[static_cast<std::size_t>(2 * l + 1)] == "B_" + std::to_string(l) + "v1");
        }
        CHECK(seq.back() == "H");
        CHECK(dense_testing::fast_path_verified_layers(*stack) == kLayers);
        CHECK(count_prefix(rec.calls, "moe.device_routed ") == kLayers);
        CHECK(count_prefix(rec.calls, "moe.route ") == 0);
        CHECK(moe.last_fast_mask == ((std::uint64_t{1} << kLayers) - 1));
        CHECK(bd.totals().readbacks == static_cast<std::uint64_t>(kLayers));
        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }
    // 2. Eager all-fast: no AB/U replay, A_L + B_L v1 eager.
    {
        Recorder rec;
        RecordingMoeHook moe(rec);
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        dense_testing::set_replay(*stack, false);
        run_decode_one(*stack, moe, rec, 821, Logits::None);
        const auto& seq = dense_testing::last_step_sequence(*stack);
        REQUIRE(seq.size() == 2 * kLayers + 1);
        CHECK(seq.front() == "A_0");
        CHECK(seq[1] == "B_0v1");
        CHECK(seq.back() == "H");
        CHECK(count_prefix(rec.calls, "moe.device_routed ") == kLayers);
        CHECK(count_prefix(rec.calls, "moe.route ") == 0);
        dense_testing::set_replay(*stack, true);
        stack.reset();
    }
    // 3. PointSink and multi-row Prefill force the host path on every layer.
    {
        Recorder rec;
        RecordingMoeHook moe(rec);
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);
        {
            RecordingSink sink(*stack, 32, true);
            dense_testing::set_point_sink(*stack, &sink);
            run_decode_one(*stack, moe, rec, 822, Logits::None);
            dense_testing::set_point_sink(*stack, nullptr);
            const auto& seq = dense_testing::last_step_sequence(*stack);
            REQUIRE(seq.size() == 2 * kLayers + 1);
            CHECK(seq.front() == "A_0");
            CHECK(seq[1] == "B_0");
            CHECK(seq.back() == "H");
            CHECK(count_prefix(rec.calls, "moe.device_routed ") == 0);
            CHECK(count_prefix(rec.calls, "moe.route ") == kLayers);
            CHECK(count_prefix(rec.calls, "moe.cold ") == kLayers);
            CHECK(count_prefix(rec.calls, "moe.hot ") == kLayers);
            CHECK(moe.last_fast_mask == 0);
        }
        {
            const auto t4 = tokens(4, 823);
            rec.R = 32;
            rec.rows = 4;
            rec.x = embedding_rows(t4);
            rec.calls.clear();
            const auto before = bd.totals();
            stack->run(
                Step{.mode = Mode::Prefill, .tokens = t4, .start_pos = stack->position(), .logits = Logits::None});
            const auto delta = bd.totals() - before;
            CHECK(count_prefix(rec.calls, "moe.device_routed ") == 0);
            CHECK(count_prefix(rec.calls, "moe.route ") == kLayers);
            CHECK(delta.readbacks == static_cast<std::uint64_t>(kLayers));
            CHECK(moe.last_fast_mask == 0);
            CHECK(dense_testing::last_step_sequence(*stack).front() == "A_0");
            CHECK(dense_testing::last_step_sequence(*stack).back() == "H");
        }
        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }
}

TEST_CASE("All-host: no fused captures, ordinary A/B/H sequence") {
    Recorder rec;
    RecordingMoeHook moe(rec);
    std::unique_ptr<LayerStack> stack = open_identity(
        device(),
        model(),
        Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
        moe,
        nullptr,
        std::vector<int>{},
        false);
    CHECK(dense_testing::trace_stats(*stack).bytes.size() == 82);
    CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 1}));
    CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers}));
    run_decode_one(*stack, moe, rec, 830, Logits::None);
    std::vector<std::string> want;
    for (int l = 0; l < kLayers; ++l) {
        want.push_back("A_" + std::to_string(l));
        want.push_back("B_" + std::to_string(l));
    }
    want.push_back("H");
    CHECK(dense_testing::last_step_sequence(*stack) == want);
    CHECK(count_prefix(rec.calls, "moe.device_routed ") == 0);
    CHECK(count_prefix(rec.calls, "moe.route ") == kLayers);
    CHECK(count_prefix(rec.calls, "moe.cold ") == kLayers);
    CHECK(count_prefix(rec.calls, "moe.hot ") == 0);
    CHECK(moe.last_fast_mask == 0);
    stack.reset();
}

TEST_CASE("DeviceEmbedding: bitwise BF16 gather parity, zero sentinel padding, and in-place e0 address") {
    auto& dev = device();
    const ttiom::dense::EmbeddingTable host_table(model());
    const auto& alloc = dev.allocator();
    const std::uint32_t banks = alloc->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const std::uint32_t align = alloc->get_alignment(tt::tt_metal::BufferType::DRAM);
    const std::uint64_t expected_bytes =
        ttiom::dense::demb_required_bytes(host_table.vocab(), host_table.width(), banks, align);

    const std::size_t free_before = ttiom::dense::free_dram_bytes(dev);
    const ttiom::dense::DeviceEmbedding dev_emb(dev, host_table);
    const std::size_t free_after = ttiom::dense::free_dram_bytes(dev);
    CHECK(free_before >= free_after);
    CHECK((free_before - free_after) == expected_bytes);

    constexpr int kR = 32;
    const auto width = static_cast<std::uint32_t>(host_table.width());
    const tt::tt_metal::TensorSpec ids_spec(
        ttnn::Shape({1, 1, 1, static_cast<std::uint32_t>(kR)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    std::vector<std::uint32_t> ids(kR, dev_emb.pad_id());
    const std::vector<std::int32_t> live_tokens{0, 17, 1234, host_table.vocab() - 1};
    for (std::size_t i = 0; i < live_tokens.size(); ++i) {
        ids[i] = static_cast<std::uint32_t>(live_tokens[i]);
    }
    const ttnn::Tensor token_ids = ttnn::Tensor::from_vector(ids, ids_spec, &dev);

    const tt::tt_metal::TensorSpec e0_spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(kR), width}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    // Fill e0 with non-zero bytes first to prove padding rows are overwritten with exact zeros.
    std::vector<bfloat16> init_e0(std::size_t{kR} * width, bfloat16(1.5f));
    ttnn::Tensor e0 = ttnn::Tensor::from_vector(init_e0, e0_spec, &dev);
    const std::uint64_t addr_before = e0.buffer()->address();

    dev_emb.lookup(token_ids, e0);
    tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
    CHECK(e0.buffer()->address() == addr_before);

    std::vector<std::byte> got(std::size_t{kR} * host_table.row_bytes());
    ttnn::copy_to_host(dev.mesh_command_queue(0), e0, got.data());

    std::vector<std::byte> expected_live(live_tokens.size() * host_table.row_bytes());
    host_table.gather(live_tokens, expected_live);
    CHECK(std::memcmp(got.data(), expected_live.data(), expected_live.size()) == 0);

    const std::vector<std::byte> zero_row(host_table.row_bytes(), std::byte{0});
    for (std::size_t r = live_tokens.size(); r < kR; ++r) {
        CAPTURE(r);
        CHECK(std::memcmp(got.data() + (r * host_table.row_bytes()), zero_row.data(), zero_row.size()) == 0);
    }
}

TEST_CASE("DEMB active on U and AB_0: zero write_e0, bitwise e0 parity, invalid ID rejected, host return") {
    const ttiom::dense::EmbeddingTable host_table(model());
    const std::size_t row_bytes = host_table.row_bytes();
    const std::vector<std::byte> zero_row(row_bytes, std::byte{0});

    // 1. All-fast U path with DEMB enabled.
    {
        Recorder rec;
        RecordingMoeHook moe(rec);
        moe.capacity = ttiom::dense::ExpertCacheCapacity{.all_backbone_resident = true, .reserve_bytes = 0};
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        REQUIRE(dense_testing::demb_enabled(*stack));
        CHECK(dense_testing::demb_fallback_reason(*stack).empty());

        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);

        // Active DEMB replay on U: 0 write_e0 writes, bitwise e0 match + zero padding.
        const std::vector<std::int32_t> tok_a{17};
        const auto before_a = bd.totals();
        stack->run(Step{.mode = Mode::Decode, .tokens = tok_a, .start_pos = 0, .logits = Logits::None});
        const auto delta_a = bd.totals() - before_a;
        CHECK(delta_a.class_writes[static_cast<std::size_t>(ttiom::perf::Write::e0)] == 0);
        CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"U"});
        {
            const std::vector<std::byte> got = dense_testing::read_device_e0(*stack);
            std::vector<std::byte> want(row_bytes);
            host_table.gather(tok_a, want);
            CHECK(std::memcmp(got.data(), want.data(), row_bytes) == 0);
            for (std::size_t r = 1; r < 32; ++r) {
                CHECK(std::memcmp(got.data() + (r * row_bytes), zero_row.data(), row_bytes) == 0);
            }
        }

        // Invalid live token IDs are rejected before launch.
        const std::vector<std::int32_t> bad_hi{kVocab};
        CHECK_THROWS_AS(
            stack->run(Step{.mode = Mode::Decode, .tokens = bad_hi, .start_pos = 1, .logits = Logits::None}),
            std::invalid_argument);
        const std::vector<std::int32_t> bad_neg{-1};
        CHECK_THROWS_AS(
            stack->run(Step{.mode = Mode::Decode, .tokens = bad_neg, .start_pos = 1, .logits = Logits::None}),
            std::invalid_argument);

        // Return to host writes (4-row Prefill, then 1-row eager): write_e0 runs and zeroes newly padded rows.
        const std::vector<std::int32_t> tok_4{3, 5, 7, 11};
        rec.R = 32;
        rec.rows = 4;
        rec.x = embedding_rows(tok_4);
        const auto before_4 = bd.totals();
        stack->run(Step{.mode = Mode::Prefill, .tokens = tok_4, .start_pos = 1, .logits = Logits::None});
        const auto delta_4 = bd.totals() - before_4;
        CHECK(delta_4.class_writes[static_cast<std::size_t>(ttiom::perf::Write::e0)] > 0);
        {
            const std::vector<std::byte> got = dense_testing::read_device_e0(*stack);
            std::vector<std::byte> want(tok_4.size() * row_bytes);
            host_table.gather(tok_4, want);
            CHECK(std::memcmp(got.data(), want.data(), want.size()) == 0);
            CHECK(std::memcmp(got.data() + (4 * row_bytes), zero_row.data(), row_bytes) == 0);
        }

        // Back to DEMB replay after 4-row host write: overwrites rows 1..3 with zeros via sentinel pad_id.
        const std::vector<std::int32_t> tok_b{29};
        const auto before_b = bd.totals();
        stack->run(Step{.mode = Mode::Decode, .tokens = tok_b, .start_pos = 5, .logits = Logits::None});
        const auto delta_b = bd.totals() - before_b;
        CHECK(delta_b.class_writes[static_cast<std::size_t>(ttiom::perf::Write::e0)] == 0);
        {
            const std::vector<std::byte> got = dense_testing::read_device_e0(*stack);
            std::vector<std::byte> want(row_bytes);
            host_table.gather(tok_b, want);
            CHECK(std::memcmp(got.data(), want.data(), row_bytes) == 0);
            for (std::size_t r = 1; r < 32; ++r) {
                CHECK(std::memcmp(got.data() + (r * row_bytes), zero_row.data(), row_bytes) == 0);
            }
        }
        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }

    // 2. Mixed placement where layer 0 is fast (AB_0 replay, not unified): DEMB still runs with 0 write_e0.
    {
        Recorder rec;
        RecordingMoeHook moe(rec);
        moe.capacity = ttiom::dense::ExpertCacheCapacity{.all_backbone_resident = true, .reserve_bytes = 0};
        moe.fast_layers.insert(0);
        std::unique_ptr<LayerStack> stack = open_identity(
            device(),
            model(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .moe_fast_path = true},
            moe,
            nullptr,
            std::vector<int>{},
            false);
        REQUIRE(dense_testing::demb_enabled(*stack));

        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);
        const std::vector<std::int32_t> tok{41};
        rec.R = 32;
        rec.rows = 1;
        rec.x = embedding_rows(tok);
        const auto before = bd.totals();
        stack->run(Step{.mode = Mode::Decode, .tokens = tok, .start_pos = 0, .logits = Logits::None});
        const auto delta = bd.totals() - before;
        CHECK(dense_testing::last_step_sequence(*stack).front() == "AB_0");
        CHECK(delta.class_writes[static_cast<std::size_t>(ttiom::perf::Write::e0)] == 0);
        const std::vector<std::byte> got = dense_testing::read_device_e0(*stack);
        std::vector<std::byte> want(row_bytes);
        host_table.gather(tok, want);
        CHECK(std::memcmp(got.data(), want.data(), row_bytes) == 0);
        CHECK(std::memcmp(got.data() + row_bytes, zero_row.data(), row_bytes) == 0);
        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }
}

TEST_CASE("DEMB fallback allows Q4_DPOS, and Q4_DPOS tracks positions across all lifecycle transitions") {
    const auto want_pos = [](std::uint32_t p0) {
        std::vector<std::uint32_t> v(32, 0U);
        v[0] = p0;
        return v;
    };

    // Unknown capacity (default nullopt) disables DEMB with a logged reason, while Q4_DPOS stays active on U.
    Recorder rec;
    RecordingMoeHook moe(rec);
    for (int l = 0; l < kLayers; ++l) {
        moe.fast_layers.insert(l);
    }
    Config cfg{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 2, .verify_rows = 4};
    cfg.moe_fast_path = true;
    std::unique_ptr<LayerStack> stack = open_identity(device(), model(), cfg, moe, nullptr, std::vector<int>{}, false);
    CHECK_FALSE(dense_testing::demb_enabled(*stack));
    CHECK_FALSE(dense_testing::demb_fallback_reason(*stack).empty());

    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
    dense_testing::set_breakdown(*stack, &bd);

    // 1. Seed at pos 0 (session 0), then consecutive decode steps 1, 2:
    //    Step 0 seeds dpos.counter (1 table write in this identity program); steps 1 & 2 perform 0 table writes!
    const std::vector<std::int32_t> t1{7};
    const std::vector<std::int32_t> s0{0};
    const std::vector<std::int32_t> s1{1};
    const std::vector<Mode> m_dec{Mode::Decode};

    {
        const auto before = bd.totals();
        stack->run(Step{
            .mode = Mode::Decode,
            .tokens = t1,
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = s0,
            .positions = std::array<std::int64_t, 1>{0},
            .modes = m_dec});
        const auto delta = bd.totals() - before;
        CHECK(delta.class_writes[static_cast<std::size_t>(ttiom::perf::Write::e0)] > 0);  // DEMB off -> host e0
        CHECK(dense_testing::read_device_positions(*stack) == want_pos(0));
        CHECK(dense_testing::read_device_dpos_counter(*stack) == want_pos(1));
    }

    // Consecutive decode steps on session 0: 0 position or counter H2D writes.
    for (std::int64_t p : {1, 2}) {
        const auto before = bd.totals();
        stack->run(Step{
            .mode = Mode::Decode,
            .tokens = t1,
            .start_pos = p,
            .logits = Logits::None,
            .sessions = s0,
            .positions = std::array<std::int64_t, 1>{p},
            .modes = m_dec});
        const auto delta = bd.totals() - before;
        CHECK(delta.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 0);
        CHECK(dense_testing::read_device_positions(*stack) == want_pos(static_cast<std::uint32_t>(p)));
        CHECK(dense_testing::read_device_dpos_counter(*stack) == want_pos(static_cast<std::uint32_t>(p + 1)));
    }

    // 2. Session switch to session 1 at pos 0 (repeated seed value 0!): must re-seed dpos.counter.
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = s1,
        .positions = std::array<std::int64_t, 1>{0},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(0));
    CHECK(dense_testing::read_device_dpos_counter(*stack) == want_pos(1));

    // 3. Switch back to session 0 at pos 3 (contiguous for s0, but session switched -> must re-seed).
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 3,
        .logits = Logits::None,
        .sessions = s0,
        .positions = std::array<std::int64_t, 1>{3},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(3));

    // 4. Intervening non-DPOS step (Verify Window of 3 rows at pos 4, then commit 1 row -> pos 5).
    const std::vector<std::int32_t> t3{10, 11, 12};
    const std::vector<std::int32_t> s0_3{0, 0, 0};
    const std::vector<std::int64_t> p456{4, 5, 6};
    const std::vector<Mode> m_ver(3, Mode::Verify);
    rec.R = 32;
    rec.rows = 3;
    rec.x = embedding_rows(t3);
    stack->run(Step{
        .mode = Mode::Verify,
        .tokens = t3,
        .start_pos = 4,
        .logits = Logits::All,
        .sessions = s0_3,
        .positions = p456,
        .modes = m_ver});
    {
        std::vector<std::uint32_t> want(32, 0U);
        want[0] = 4U;
        want[1] = 5U;
        want[2] = 6U;
        CHECK(dense_testing::read_device_positions(*stack) == want);
    }
    stack->commit(0, 1);  // rolls back to pos 5
    CHECK(stack->position(0) == 5);
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 5,
        .logits = Logits::None,
        .sessions = s0,
        .positions = std::array<std::int64_t, 1>{5},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(5));
    CHECK(dense_testing::read_device_dpos_counter(*stack) == want_pos(6));

    // 5. reset(0): must re-seed at 0.
    stack->reset(0);
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = s0,
        .positions = std::array<std::int64_t, 1>{0},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(0));

    // 6. Second reset(0) -> repeated seed value 0 MUST still write dpos.counter even though last seed was 0.
    stack->reset(0);
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = s0,
        .positions = std::array<std::int64_t, 1>{0},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(0));
    CHECK(dense_testing::read_device_dpos_counter(*stack) == want_pos(1));

    // 7. Non-DPOS host write at pos 1 matching old host cache after DPOS updated positions:
    //    Run DPOS at pos 1 (positions becomes 1), then eager host-driven step at pos 2, then DPOS at pos 3, then
    //    eager host-driven step at pos 0 after reset (matching old host cache 0!).
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 1,
        .logits = Logits::None,
        .sessions = s0,
        .positions = std::array<std::int64_t, 1>{1},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(1));
    stack->reset(0);
    dense_testing::set_replay(*stack, false);
    rec.R = 32;
    rec.rows = 1;
    rec.x = embedding_rows(t1);
    stack->run(Step{
        .mode = Mode::Decode,
        .tokens = t1,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = s0,
        .positions = std::array<std::int64_t, 1>{0},
        .modes = m_dec});
    CHECK(dense_testing::read_device_positions(*stack) == want_pos(0));
    dense_testing::set_replay(*stack, true);

    dense_testing::set_breakdown(*stack, nullptr);
    stack.reset();
}

TEST_CASE("MULTI-ROW: reachable AB_L(variant) captures, bucket dispatch, Verify Windows, and host fallback") {
    SUBCASE("spec 3 (active=1, verify_rows=4): captures U v1 and v3; Verify Window replays Uv4") {
        Recorder rec;
        RecordingMoeHook moe(rec);
        moe.fast_variants = 6;
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        Config cfg{.context_length = 4'096, .chunk_tokens = 2'048};
        cfg.verify_rows = 4;
        cfg.moe_fast_path = true;
        std::unique_ptr<LayerStack> stack =
            open_identity(device(), model(), cfg, moe, nullptr, std::vector<int>{}, false);

        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 1}));
        CHECK_FALSE(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 2}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 3}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 39, .variant = 3}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers, .variant = 0}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers, .variant = 1}));
        CHECK_FALSE(
            dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers, .variant = 2}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers, .variant = 4}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers, .variant = 5}));

        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);

        // Prefill 1 token at pos 0 so session 0 is at position 1 (> 0) for Verify.
        {
            const auto t1 = tokens(1, 899);
            rec.R = 32;
            rec.rows = 1;
            rec.x = embedding_rows(t1);
            stack->run(Step{.mode = Mode::Prefill, .tokens = t1, .start_pos = 0, .logits = Logits::None});
        }

        // 4-row Verify Window replays single Uv4 trace (replays=1, 0 readbacks, does not overwrite positions).
        const auto t4 = tokens(4, 900);
        const std::array<std::int32_t, 4> sess4{0, 0, 0, 0};
        const std::array<std::int64_t, 4> pos4{1, 2, 3, 4};
        const std::array<Mode, 4> mode4{Mode::Verify, Mode::Verify, Mode::Verify, Mode::Verify};
        rec.R = 32;
        rec.rows = 4;
        rec.x = embedding_rows(t4);
        rec.calls.clear();
        moe.last_fast_mask = 0;
        const auto before = bd.totals();
        stack->run(Step{
            .mode = Mode::Verify,
            .tokens = t4,
            .start_pos = 1,
            .logits = Logits::None,
            .sessions = sess4,
            .positions = pos4,
            .modes = mode4});
        const auto delta = bd.totals() - before;
        CHECK(delta.readbacks == 0);
        CHECK(delta.replays == 1U);
        CHECK(moe.last_fast_mask == ((std::uint64_t{1} << kLayers) - 1));
        CHECK(std::count(rec.calls.begin(), rec.calls.end(), "moe.enqueue_picks") == 1);
        CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"Uv4"});
        // Verify host-written positions [1, 2, 3, 4] were not clobbered by Q4_DPOS.
        const auto dev_pos = dense_testing::read_device_positions(*stack);
        CHECK(dev_pos[0] == 1U);
        CHECK(dev_pos[1] == 2U);
        CHECK(dev_pos[2] == 3U);
        CHECK(dev_pos[3] == 4U);

        stack->commit(0, 2);
        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }

    SUBCASE("4-Session decode (active=4): dispatches v2/v3, falls back on Score/Prefill/>16 and partial residency") {
        Recorder rec;
        RecordingMoeHook moe(rec);
        moe.fast_variants = 6;
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        Config cfg{.context_length = 4'096, .chunk_tokens = 2'048};
        cfg.sessions = 4;
        cfg.moe_fast_path = true;
        std::unique_ptr<LayerStack> stack =
            open_identity(device(), model(), cfg, moe, nullptr, std::vector<int>{}, false);

        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 1}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 2}));
        CHECK(dense_testing::has_trace(*stack, SegmentId{.kind = SegmentId::Kind::AB, .layer = 0, .variant = 3}));

        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);

        // 2-Session Decode -> AB_Lv2, 0 readbacks.
        {
            const auto t2 = tokens(2, 910);
            const std::array<std::int32_t, 2> s2{0, 1};
            const std::array<std::int64_t, 2> p2{0, 0};
            const std::array<Mode, 2> m2{Mode::Decode, Mode::Decode};
            rec.R = 32;
            rec.rows = 2;
            rec.x = embedding_rows(t2);
            rec.calls.clear();
            moe.last_fast_mask = 0;
            const auto b = bd.totals();
            stack->run(Step{
                .mode = Mode::Decode,
                .tokens = t2,
                .start_pos = 0,
                .logits = Logits::None,
                .sessions = s2,
                .positions = p2,
                .modes = m2});
            CHECK((bd.totals() - b).readbacks == 0);
            CHECK((bd.totals() - b).replays == 1U);
            CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"Uv2"});
            CHECK(moe.last_fast_mask == ((std::uint64_t{1} << kLayers) - 1));
        }

        // 4-Session Decode -> Uv4, 0 readbacks.
        {
            const auto t4 = tokens(4, 911);
            const std::array<std::int32_t, 4> s4{0, 1, 2, 3};
            const std::array<std::int64_t, 4> p4{1, 1, 0, 0};
            const std::array<Mode, 4> m4{Mode::Decode, Mode::Decode, Mode::Decode, Mode::Decode};
            rec.R = 32;
            rec.rows = 4;
            rec.x = embedding_rows(t4);
            rec.calls.clear();
            moe.last_fast_mask = 0;
            const auto b = bd.totals();
            stack->run(Step{
                .mode = Mode::Decode,
                .tokens = t4,
                .start_pos = 1,
                .logits = Logits::None,
                .sessions = s4,
                .positions = p4,
                .modes = m4});
            CHECK((bd.totals() - b).readbacks == 0);
            CHECK((bd.totals() - b).replays == 1U);
            CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"Uv4"});
            CHECK(moe.last_fast_mask == ((std::uint64_t{1} << kLayers) - 1));
        }

        // 4-row Score -> host path (40 readbacks, 0 enqueue_picks).
        {
            const auto t4 = tokens(4, 912);
            rec.R = 32;
            rec.rows = 4;
            rec.x = embedding_rows(t4);
            rec.calls.clear();
            const auto b = bd.totals();
            stack->run(Step{.mode = Mode::Score, .tokens = t4, .start_pos = 2, .logits = Logits::None});
            CHECK((bd.totals() - b).readbacks == static_cast<std::uint64_t>(kLayers));
            CHECK(std::count(rec.calls.begin(), rec.calls.end(), "moe.enqueue_picks") == 0);
        }

        // Partial residency on multi-row: removing layer 2 -> layers 0..1 replay AB_Lv2, layers 2..39 fall back to
        // host.
        {
            moe.fast_layers.erase(2);
            const auto t2 = tokens(2, 913);
            const std::array<std::int32_t, 2> s2{0, 1};
            const std::array<std::int64_t, 2> p2{6, 2};
            const std::array<Mode, 2> m2{Mode::Decode, Mode::Decode};
            rec.R = 32;
            rec.rows = 2;
            rec.x = embedding_rows(t2);
            rec.calls.clear();
            moe.last_fast_mask = 0;
            const auto b = bd.totals();
            stack->run(Step{
                .mode = Mode::Decode,
                .tokens = t2,
                .start_pos = 6,
                .logits = Logits::None,
                .sessions = s2,
                .positions = p2,
                .modes = m2});
            CHECK((bd.totals() - b).readbacks == static_cast<std::uint64_t>(kLayers - 2));
            CHECK(moe.last_fast_mask == 0x3ULL);
            CHECK(dense_testing::last_step_sequence(*stack)[0] == "AB_0v2");
            CHECK(dense_testing::last_step_sequence(*stack)[1] == "AB_1v2");
            CHECK(dense_testing::last_step_sequence(*stack)[2] == "A_2");
        }

        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }

    SUBCASE("Wide unified U (8-row and 16-row Verify/multi-session): replays Uv6/Uv7 and Uv8/Uv9") {
        Recorder rec;
        RecordingMoeHook moe(rec);
        moe.fast_variants = 6;
        for (int l = 0; l < kLayers; ++l) {
            moe.fast_layers.insert(l);
        }
        Config cfg{.context_length = 4'096, .chunk_tokens = 2'048};
        cfg.sessions = 4;
        cfg.verify_rows = 4;
        cfg.moe_fast_path = true;
        std::unique_ptr<LayerStack> stack =
            open_identity(device(), model(), cfg, moe, nullptr, std::vector<int>{}, false);

        for (int u_v = 0; u_v < 10; ++u_v) {
            CAPTURE(u_v);
            CHECK(dense_testing::has_trace(
                *stack, SegmentId{.kind = SegmentId::Kind::U, .layer = kLayers, .variant = u_v}));
        }

        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        dense_testing::set_breakdown(*stack, &bd);

        // Prefill 1 token at pos 0 for all 4 sessions so Verify at pos >= 1 is valid.
        for (int sess = 0; sess < 4; ++sess) {
            const auto t1 = tokens(1, 920 + sess);
            const std::array<std::int32_t, 1> s1{sess};
            const std::array<std::int64_t, 1> p1{0};
            const std::array<Mode, 1> m1{Mode::Prefill};
            rec.R = 32;
            rec.rows = 1;
            rec.x = embedding_rows(t1);
            stack->run(Step{
                .mode = Mode::Prefill,
                .tokens = t1,
                .start_pos = 0,
                .logits = Logits::None,
                .sessions = s1,
                .positions = p1,
                .modes = m1});
        }

        // 8-row Verify (2S x 4 rows) with Logits::All -> Uv7 (fast_v=4, h_variant=1), 1 replay, 0 readbacks.
        {
            const auto t8 = tokens(8, 930);
            const std::array<std::int32_t, 8> s8{0, 0, 0, 0, 1, 1, 1, 1};
            const std::array<std::int64_t, 8> p8{1, 2, 3, 4, 1, 2, 3, 4};
            const std::array<Mode, 8> m8{
                Mode::Verify,
                Mode::Verify,
                Mode::Verify,
                Mode::Verify,
                Mode::Verify,
                Mode::Verify,
                Mode::Verify,
                Mode::Verify};
            rec.R = 32;
            rec.rows = 8;
            rec.x = embedding_rows(t8);
            rec.calls.clear();
            moe.last_fast_mask = 0;
            const auto b = bd.totals();
            stack->run(Step{
                .mode = Mode::Verify,
                .tokens = t8,
                .start_pos = 1,
                .logits = Logits::All,
                .sessions = s8,
                .positions = p8,
                .modes = m8});
            const auto delta = bd.totals() - b;
            CHECK(delta.readbacks == 0);
            CHECK(delta.replays == 1U);
            CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"Uv7"});
            stack->commit(0, 1);
            stack->commit(1, 1);
        }

        // 16-row Verify (4S x 4 rows) with Logits::None -> Uv8 (fast_v=5, h_variant=0), 1 replay, 0 readbacks.
        {
            const auto t16 = tokens(16, 940);
            const std::array<std::int32_t, 16> s16{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
            const std::array<std::int64_t, 16> p16{2, 3, 4, 5, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 4};
            std::array<Mode, 16> m16;
            m16.fill(Mode::Verify);
            rec.R = 32;
            rec.rows = 16;
            rec.x = embedding_rows(t16);
            rec.calls.clear();
            moe.last_fast_mask = 0;
            const auto b = bd.totals();
            stack->run(Step{
                .mode = Mode::Verify,
                .tokens = t16,
                .start_pos = 2,
                .logits = Logits::None,
                .sessions = s16,
                .positions = p16,
                .modes = m16});
            const auto delta = bd.totals() - b;
            CHECK(delta.readbacks == 0);
            CHECK(delta.replays == 1U);
            CHECK(dense_testing::last_step_sequence(*stack) == std::vector<std::string>{"Uv8"});
            for (int sess = 0; sess < 4; ++sess) {
                stack->commit(sess, 1);
            }
        }

        dense_testing::set_breakdown(*stack, nullptr);
        stack.reset();
    }
}
