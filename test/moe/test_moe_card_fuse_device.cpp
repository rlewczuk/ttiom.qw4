// SPDX-License-Identifier: Apache-2.0

// Device integration test for fused bfp4_b routed-expert MoE decode dispatch (015-QW4-PERF/CARD-FORMAT/CARD-MOE-FUSE):
// synthetic TTIOM_BFP4_B Card File (2 Backbone layers + blk.2 TTIOM_BFP4_B Drafter, 40 experts, dim=256, inter=64,
// k=8, ~3.3 MiB on disk) running real MoeStep (fused_experts=true, fast_path=true, L1 WIDTH_SHARDED handoff) across:
//   - Fast-path Layers (B_L v1) and fused AB_L trace replay (M_live = 1),
//   - Verify Window (M_live = 4, AB_Lv3, G = 32),
//   - Drafter D_B v1 (blk.2, G = 8),
// verifying eager == trace-replay bitwise parity and zero host round trips on Fast-path Layers.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "mini_moe_rig.hpp"
#include "moe/adapters.hpp"
#include "moe/testing.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/route_topk.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace {

using namespace ttiom;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::dense::device;
using ttiom::test::moe::available_cpus;
using ttiom::test::moe::finish;
using ttiom::test::moe::kSlotMapExperts;
using ttiom::test::moe::ScriptedPolicy;

constexpr int kCardLayers = 2;
constexpr int kCardExperts = 40;  // > 32 -> compact buckets G in {8, 16, 32} (variants 1..3)
constexpr int kCardK = 8;
constexpr int kCardDim = 256;   // dim / 32 = 8 == DRAM banks
constexpr int kCardInter = 64;  // 2 tiles
constexpr int kCardDecodeRows = 32;

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1U) / a * a; }

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

// Fill valid non-zero 576 B Bfp4_b tiles so outputs are meaningfully non-zero.
void fill_bfp4_pages(std::span<std::byte> dst, std::uint64_t seed) {
    const std::size_t n_tiles = dst.size() / ops::kBfp4PageBytes;
    std::uint64_t rng = seed;
    for (std::size_t t = 0; t < n_tiles; ++t) {
        auto* tile = reinterpret_cast<std::uint8_t*>(dst.data() + t * ops::kBfp4PageBytes);
        for (int i = 0; i < 64; ++i) {
            tile[i] = static_cast<std::uint8_t>(124 + (splitmix64(rng) & 1U));
        }
        for (int i = 64; i < static_cast<int>(ops::kBfp4PageBytes); ++i) {
            const auto lo = static_cast<std::uint8_t>((splitmix64(rng) % 7U) + 1U) |
                            static_cast<std::uint8_t>((splitmix64(rng) & 1U) << 3U);
            const auto hi = static_cast<std::uint8_t>((splitmix64(rng) % 7U) + 1U) |
                            static_cast<std::uint8_t>((splitmix64(rng) & 1U) << 3U);
            tile[i] = static_cast<std::uint8_t>(lo | (hi << 4U));
        }
    }
}

// Write a synthetic TTIOM_BFP4_B Card File (~3.3 MiB) with 2 Backbone layers + blk.2 Drafter.
std::filesystem::path write_synthetic_bfp4_card(const std::filesystem::path& path) {
    constexpr std::uint64_t kAlign = 4096U;
    constexpr std::uint32_t kTotalBlocks = kCardLayers + 1;
    const std::uint32_t gu_kt = kCardDim / 32;
    const std::uint32_t gu_nt = kCardInter / 32;
    const std::uint32_t gu_pages = gu_kt * gu_nt;
    const std::uint32_t dn_kt = kCardInter / 32;
    const std::uint32_t dn_nt = kCardDim / 32;
    const std::uint32_t dn_pages = dn_kt * dn_nt;
    const std::uint64_t gu_bytes = std::uint64_t{kCardExperts} * gu_pages * ops::kBfp4PageBytes;
    const std::uint64_t dn_bytes = std::uint64_t{kCardExperts} * dn_pages * ops::kBfp4PageBytes;

    std::vector<std::uint8_t> buf;
    auto push_u32 = [&](std::uint32_t v) {
        const std::size_t at = buf.size();
        buf.resize(at + 4);
        std::memcpy(buf.data() + at, &v, 4);
    };
    auto push_u64 = [&](std::uint64_t v) {
        const std::size_t at = buf.size();
        buf.resize(at + 8);
        std::memcpy(buf.data() + at, &v, 8);
    };
    auto push_str = [&](const std::string& s) {
        push_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto push_kv_u32 = [&](const std::string& k, std::uint32_t v) {
        push_str(k);
        push_u32(static_cast<std::uint32_t>(gguf::ValueType::UINT32));
        push_u32(v);
    };
    auto push_kv_str = [&](const std::string& k, const std::string& v) {
        push_str(k);
        push_u32(static_cast<std::uint32_t>(gguf::ValueType::STRING));
        push_str(v);
    };

    const std::string sha_zero(64, 'a');
    const nlohmann::json prof = {
        {"profile_name", "C3-GPTQ-v1"},
        {"cli_profile", "c3-gptq"},
        {"dense_dtype", "bfp8_b"},
        {"expert_dtype", "bfp4_b"},
        {"shared_expert_dtype", "bf16"},
        {"kv_dtype", "bfp8_b"},
        {"index_dtype", "bfp8_b"},
        {"fidelity",
         {{"bulk_dense", "HiFi2"},
          {"shared_expert", "HiFi4"},
          {"small_dense", "HiFi4"},
          {"lm_head", "LoFi"},
          {"routed_experts", "LoFi"}}},
        {"overrides", nlohmann::json::object()},
        {"profile_sha256", sha_zero},
    };
    const nlohmann::json dev = {
        {"arch", "blackhole"},
        {"dram_banks", 8},
        {"worker_grid", nlohmann::json::array({11, 10})},
        {"page_alignment", kAlign},
    };
    const nlohmann::json src = {
        {"source_file", "synthetic"},
        {"source_format", "hf_bf16"},
        {"source_sha256", sha_zero},
        {"gptq", {{"enabled", false}}},
    };

    auto make_exp_desc = [&](std::uint32_t kt, std::uint32_t nt, std::uint32_t pages) {
        return nlohmann::json{
            {"layout", "slot_pages"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", pages * ops::kBfp4PageBytes},
            {"tile_bytes", ops::kBfp4PageBytes},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"experts", kCardExperts},
            {"pages_per_slot", pages},
            {"transforms", nlohmann::json::array({"slot_pages_bfp4"})},
        };
    };

    struct TensorEntry {
        std::string name;
        std::vector<std::uint64_t> ne;
        gguf::Type type;
        std::uint64_t offset;
        std::uint64_t bytes;
        bool bfp4_fill;
    };
    std::vector<TensorEntry> entries;
    nlohmann::json tens = nlohmann::json::object();
    std::uint64_t rel = 0;

    auto add_tensor =
        [&](std::string name, std::vector<std::uint64_t> ne, gguf::Type type, std::uint64_t bytes, bool bfp4_fill) {
            entries.push_back(TensorEntry{std::move(name), std::move(ne), type, rel, bytes, bfp4_fill});
            rel = align_up(rel + bytes, kAlign);
        };

    add_tensor("token_embd.weight", {kCardDim, 8}, gguf::Type::BF16, std::uint64_t{kCardDim} * 8U * 2U, false);
    for (std::uint32_t l = 0; l < kTotalBlocks; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        tens[pfx + "ffn_gate_exps.weight"] = make_exp_desc(gu_kt, gu_nt, gu_pages);
        tens[pfx + "ffn_up_exps.weight"] = make_exp_desc(gu_kt, gu_nt, gu_pages);
        tens[pfx + "ffn_down_exps.weight"] = make_exp_desc(dn_kt, dn_nt, dn_pages);
        add_tensor(
            pfx + "ffn_gate_exps.weight",
            {kCardDim, kCardInter, kCardExperts},
            gguf::Type::TTIOM_BFP4_B,
            gu_bytes,
            true);
        add_tensor(
            pfx + "ffn_up_exps.weight", {kCardDim, kCardInter, kCardExperts}, gguf::Type::TTIOM_BFP4_B, gu_bytes, true);
        add_tensor(
            pfx + "ffn_down_exps.weight",
            {kCardInter, kCardDim, kCardExperts},
            gguf::Type::TTIOM_BFP4_B,
            dn_bytes,
            true);
    }
    add_tensor(
        "blk." + std::to_string(kCardLayers) + ".nextn.eh_proj.weight",
        {2ULL * kCardDim, kCardDim},
        gguf::Type::BF16,
        std::uint64_t{2U} * kCardDim * kCardDim * 2U,
        false);

    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_u32(3);
    push_u64(entries.size());
    push_u64(12);  // 12 KVs
    push_kv_u32("general.alignment", static_cast<std::uint32_t>(kAlign));
    push_kv_str("general.architecture", "qwen4exp");
    push_kv_u32("qwen4exp.block_count", kTotalBlocks);
    push_kv_u32("qwen4exp.nextn_predict_layers", 1U);
    push_kv_u32("qwen4exp.expert_count", kCardExperts);
    push_kv_u32("qwen4exp.embedding_length", kCardDim);
    push_kv_u32("qwen4exp.expert_feed_forward_length", kCardInter);
    push_kv_u32("ttiom.card.layout_version", 2U);
    push_kv_str("ttiom.card.profile", prof.dump());
    push_kv_str("ttiom.card.device", dev.dump());
    push_kv_str("ttiom.card.source", src.dump());
    push_kv_str("ttiom.card.tensors", tens.dump());

    for (const TensorEntry& e : entries) {
        push_str(e.name);
        push_u32(static_cast<std::uint32_t>(e.ne.size()));
        for (const std::uint64_t d : e.ne) {
            push_u64(d);
        }
        push_u32(static_cast<std::uint32_t>(e.type));
        push_u64(e.offset);
    }

    const std::uint64_t data_off = align_up(buf.size(), kAlign);
    std::vector<std::byte> file(data_off + rel, std::byte{0});
    std::memcpy(file.data(), buf.data(), buf.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].bfp4_fill) {
            fill_bfp4_pages(
                std::span<std::byte>(file.data() + data_off + entries[i].offset, entries[i].bytes), 7000ULL + i * 97U);
        }
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    REQUIRE(f.good());
    return path;
}

ttnn::Tensor make_probs_rows(const std::vector<std::vector<float>>& rows) {
    std::vector<float> mat(std::size_t{32} * kSlotMapExperts, 0.0F);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        REQUIRE(rows[r].size() == static_cast<std::size_t>(kSlotMapExperts));
        std::copy(rows[r].begin(), rows[r].end(), mat.begin() + static_cast<std::ptrdiff_t>(r * kSlotMapExperts));
    }
    return ttnn::Tensor::from_vector(
        mat,
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 32, kSlotMapExperts}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{})),
        &device());
}

tt::tt_metal::MemoryConfig l1_width_sharded_256() {
    // 8 cores x 1 tile (32 cols) = 256 cols WIDTH_SHARDED in L1.
    const tt::tt_metal::CoreRangeSet cores(tt::tt_metal::CoreRange({0, 0}, {7, 0}));
    return tt::tt_metal::MemoryConfig(
        tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
        tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(cores, {32U, 32U}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
}

bool has_nonzero(std::span<const float> xs) {
    return std::any_of(xs.begin(), xs.end(), [](float v) { return std::isfinite(v) && v != 0.0F; });
}

}  // namespace

TEST_CASE("CARD-MOE-FUSE device: Fast-path B_L v1, fused AB_L, Verify M_live=4, and Drafter D_B v1") {
    const ttiom::test::TempDir tmp;
    const std::filesystem::path card_path = write_synthetic_bfp4_card(tmp.path("card-moe-fuse.gguf"));
    const std::filesystem::path profile_path =
        ttiom::test::moe::write_uniform_profile(tmp.path("usage-profile.shipped"), kCardLayers, kCardExperts, kCardK);
    const GgufSet gguf(card_path);
    REQUIRE(gguf.is_card_file());
    REQUIRE(gguf.drafter_layer() == kCardLayers);

    const moe::DeviceForm device_form = moe::make_device_form(gguf);
    REQUIRE(device_form.mode == moe::DeviceMode::bfp4_native);
    REQUIRE(device_form.hot == static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul));

    const moe::MoeShape shape{
        .backbone_layers = kCardLayers,
        .drafter_layers = 1,
        .experts = kCardExperts,
        .k = kCardK,
        .dim = kCardDim,
        .inter = kCardInter,
        .swiglu_limit = 0.0F};

    host::ThreadPool pool(host::ThreadPoolOptions{.cpus = available_cpus(2)});
    placement::UsageProfile profile = placement::UsageProfile::load(
        {.shipped = profile_path,
         .learned = profile_path.parent_path() / "unused.learned",
         .read_only = true,
         .shipped_only = true,
         .layers = static_cast<std::uint16_t>(kCardLayers),
         .experts = static_cast<std::uint16_t>(kCardExperts),
         .drafter_layers = 1U});
    reader::Reader reader(reader::Replicas::open(gguf, {}).files(), reader::ReaderConfig{});
    auto form = host::make_host_form(gguf, shape);
    std::vector<std::uint64_t> sb;
    sb.reserve(static_cast<std::size_t>(kCardLayers) * kCardExperts);
    for (int l = 0; l < kCardLayers; ++l) {
        for (int e = 0; e < kCardExperts; ++e) {
            sb.push_back(form->slot_bytes(l, e));
        }
    }
    const reader::Pack pack = reader::file_pack(form->locate(0, 0).file);
    const auto floor = static_cast<std::uint32_t>(reader.lanes(pack)) + static_cast<std::uint32_t>(pool.size());
    const placement::HostBudget host_budget = placement::host_classes(std::uint64_t{16} << 20, sb, floor, profile);

    // All 40 experts resident on both Backbone layers (layer 0 in reverse slot order so slot != expert).
    placement::CardPlacement pl;
    pl.slots = {static_cast<std::uint16_t>(kCardExperts), static_cast<std::uint16_t>(kCardExperts)};
    pl.spare = {0U, 0U};
    std::uint32_t next_id = 1;
    for (int e = kCardExperts - 1; e >= 0; --e) {
        pl.loads.push_back(placement::Promotion{
            .id = next_id++, .layer = 0, .expert = static_cast<placement::Expert>(e), .replaces = -1});
    }
    for (int e = 0; e < kCardExperts; ++e) {
        pl.loads.push_back(placement::Promotion{
            .id = next_id++, .layer = 1, .expert = static_cast<placement::Expert>(e), .replaces = -1});
    }

    perf::Breakdown bd(perf::Breakdown::Options{.layers = kCardLayers});
    ExpertCacheConfig cache_cfg{};
    HostCacheConfig host_cfg{
        .layers = static_cast<std::uint16_t>(kCardLayers),
        .experts = static_cast<std::uint16_t>(kCardExperts),
        .lock = false};
    auto pol = std::make_unique<ScriptedPolicy>(pl);
    MoeOptions opts;
    opts.fast_path = true;
    opts.fused_experts = true;
    opts.host_fill = false;
    opts.drafter = &gguf;
    opts.breakdown = &bd;
    auto backend =
        moe::make_backend(shape, *form, gguf, device_form, pool, cache_cfg, reader, host_cfg, /*fused_experts=*/true);
    auto step =
        moe::testing::make(std::move(backend), shape, std::move(pol), profile, nullptr, std::move(opts), host_budget);
    const dense::Context ctx{
        .device = device(),
        .decode_rows = kCardDecodeRows,
        .chunk_tokens = kCardDecodeRows,
        .sweep_tokens = kCardDecodeRows,
        .gguf = &gguf};
    step->prepare(ctx);
    step->load_initial_experts(true);

    // Verify GR-HANDOFF L1 opt-in and concurrent shared enabled for bfp4_native.
    CHECK(step->fused_l1_in());
    CHECK(step->fused_l1_out());
    CHECK(step->supports_concurrent_shared(0, 1));
    CHECK_FALSE(step->supports_concurrent_shared(0, 0));
    CHECK_FALSE(step->supports_concurrent_shared(kCardLayers, 1));  // Drafter never runs concurrent shared
    CHECK(step->variants(0) == 4);                                  // scan + G in {8, 16, 32}
    CHECK(step->variants(1) == 4);
    CHECK(step->variants(2) == 2);  // Drafter blk.2: scan + G=8

    const auto b0_v1 = step->fast_path_bindings(0, 1);
    const auto b1_v1 = step->fast_path_bindings(1, 1);
    const auto b0_v3 = step->fast_path_bindings(0, 3);
    REQUIRE(b0_v1.has_value());
    REQUIRE(b1_v1.has_value());
    REQUIRE(b0_v3.has_value());
    REQUIRE(b0_v1->b_table.has_value());
    REQUIRE(b1_v1->b_table.has_value());
    REQUIRE(b0_v3->b_table.has_value());
    CHECK_FALSE(b0_v1->b_table->pad_with_last);
    CHECK(b0_v1->b_table->idx.logical_shape() == ttnn::Shape({1, 1, 1, 8}));
    CHECK(b0_v3->b_table->idx.logical_shape() == ttnn::Shape({1, 1, 1, 32}));

    // Deterministic BF16 x tensor on DRAM and WIDTH_SHARDED L1.
    std::vector<bfloat16> x_host(std::size_t{32} * kCardDim, bfloat16(0.0F));
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < kCardDim; ++c) {
            x_host[static_cast<std::size_t>(r) * kCardDim + c] =
                bfloat16(std::sin(static_cast<float>((r + 1) * 17 + c + 1) * 0.11F));
        }
    }
    const ttnn::Tensor x_dram = tt::tt_metal::to_layout(
                                    ttnn::Tensor::from_vector(
                                        x_host,
                                        tt::tt_metal::TensorSpec(
                                            ttnn::Shape({1, 1, 32, kCardDim}),
                                            tt::tt_metal::TensorLayout(
                                                ttnn::DataType::BFLOAT16,
                                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                                tt::tt_metal::MemoryConfig{}))),
                                    ttnn::Layout::TILE)
                                    .to_device(&device());
    const ttnn::Tensor x_l1 = ttnn::to_memory_config(x_dram, l1_width_sharded_256());

    ttnn::Tensor out0_l1 = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 32, kCardDim}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), l1_width_sharded_256())),
        &device());
    ttnn::Tensor out1_l1 = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 32, kCardDim}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), l1_width_sharded_256())),
        &device());

    ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>{1U},
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{})),
        &device());
    const auto set_live = [&](std::uint32_t m) {
        const std::uint32_t v = m;
        ttnn::copy_to_device(device().mesh_command_queue(0), reinterpret_cast<const std::byte*>(&v), live_rows);
    };

    // 1. Fast-path Layers (B_L v1) + fused AB_L trace replay (M_live = 1, L1 handoff, 0 host round trips).
    {
        const std::array<std::int32_t, 1> tok{1};
        const Step decode_step{.mode = Mode::Decode, .tokens = tok, .start_pos = 0, .logits = Logits::None};
        step->begin(decode_step);
        CHECK(step->is_fast_path(0));
        CHECK(step->is_fast_path(1));

        std::vector<float> p0(kSlotMapExperts, 0.0F);
        std::vector<float> p1(kSlotMapExperts, 0.0F);
        for (int e = 0; e < kCardExperts; ++e) {
            p0[static_cast<std::size_t>(e)] = static_cast<float>((e * 13 + 5) % kCardExperts) + 1.0F;
            p1[static_cast<std::size_t>(e)] = static_cast<float>((e * 7 + 11) % kCardExperts) + 1.0F;
        }
        const ttnn::Tensor probs0 = make_probs_rows({p0});
        const ttnn::Tensor probs1 = make_probs_rows({p1});

        auto bt0 = b0_v1->b_table;
        auto bt1 = b1_v1->b_table;
        bt0->clear_unused_rows = true;
        bt1->clear_unused_rows = true;

        auto run_ab_m1 = [&] {
            ops::route_topk(
                probs0,
                live_rows,
                *b0_v1->slot_map,
                *b0_v1->eligibility,
                *b0_v1->picks_out,
                bt0,
                {.layer = 0, .k = 8, .m_live_cap = 1});
            step->hot(dense::MoeDeviceInput{
                .layer = 0,
                .x = x_dram,
                .chunk = 0,
                .variant = 1,
                .live_rows = &live_rows,
                .x_l1 = &x_l1,
                .out_l1 = &out0_l1});
            ops::route_topk(
                probs1,
                live_rows,
                *b1_v1->slot_map,
                *b1_v1->eligibility,
                *b1_v1->picks_out,
                bt1,
                {.layer = 1, .k = 8, .m_live_cap = 1});
            step->hot(dense::MoeDeviceInput{
                .layer = 1,
                .x = x_dram,
                .chunk = 0,
                .variant = 1,
                .live_rows = &live_rows,
                .x_l1 = &x_l1,
                .out_l1 = &out1_l1});
        };

        const auto before = bd.totals();
        // Eager run (also warms kernels before trace capture).
        set_live(1U);
        run_ab_m1();
        finish();
        const std::vector<float> eager0 =
            ttnn::to_memory_config(out0_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        const std::vector<float> eager1 =
            ttnn::to_memory_config(out1_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        CHECK(has_nonzero(std::span<const float>(eager0.data(), kCardDim)));
        CHECK(has_nonzero(std::span<const float>(eager1.data(), kCardDim)));
        for (int r = 1; r < 32; ++r) {
            for (int c = 0; c < kCardDim; ++c) {
                CHECK(std::bit_cast<std::uint32_t>(eager0[static_cast<std::size_t>(r) * kCardDim + c]) == 0U);
                CHECK(std::bit_cast<std::uint32_t>(eager1[static_cast<std::size_t>(r) * kCardDim + c]) == 0U);
            }
        }

        // Capture fused AB_L trace with live_rows = 0, then replay at live_rows = 1.
        set_live(0U);
        const auto trace = ttnn::operations::trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        run_ab_m1();
        ttnn::operations::trace::end_trace_capture(&device(), trace, ttnn::QueueId(0));

        set_live(1U);
        ttnn::operations::trace::execute_trace(&device(), trace, ttnn::QueueId(0), /*blocking=*/false);
        step->device_routed(0);
        step->device_routed(1);
        step->enqueue_picks(0b11ULL);
        finish();
        const std::vector<float> traced0 =
            ttnn::to_memory_config(out0_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        const std::vector<float> traced1 =
            ttnn::to_memory_config(out1_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        CHECK(std::memcmp(eager0.data(), traced0.data(), eager0.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(eager1.data(), traced1.data(), eager1.size() * sizeof(float)) == 0);

        const auto delta = bd.totals() - before;
        CHECK(delta.readbacks == 0U);
        CHECK(delta.class_writes[static_cast<std::size_t>(perf::Write::l2)] == 0U);

        ttnn::operations::trace::release_trace(&device(), trace);
        step->end(decode_step);
    }

    // 2. Verify Window (M_live = 4, AB_Lv3, G = 32): eager == trace-replay bitwise parity, 0 L2 writes.
    {
        const std::array<std::int32_t, 4> tok4{2, 3, 4, 5};
        const std::array<std::int32_t, 4> sess4{0, 0, 0, 0};
        const std::array<std::int64_t, 4> pos4{1, 2, 3, 4};
        const std::array<Mode, 4> mode4{Mode::Verify, Mode::Verify, Mode::Verify, Mode::Verify};
        const Step verify_step{
            .mode = Mode::Verify,
            .tokens = tok4,
            .start_pos = 1,
            .logits = Logits::None,
            .sessions = sess4,
            .positions = pos4,
            .modes = mode4};
        step->begin(verify_step);
        CHECK(step->is_fast_path(0));

        std::vector<std::vector<float>> probs4(4, std::vector<float>(kSlotMapExperts, 0.0F));
        for (int r = 0; r < 4; ++r) {
            for (int e = 0; e < kCardExperts; ++e) {
                probs4[static_cast<std::size_t>(r)][static_cast<std::size_t>(e)] =
                    static_cast<float>(((e * (r * 2 + 3) + r * 7 + 1) % kCardExperts) + 1);
            }
        }
        const ttnn::Tensor probs_v4 = make_probs_rows(probs4);
        auto bt_v3 = b0_v3->b_table;
        bt_v3->clear_unused_rows = true;

        auto run_ab_m4 = [&] {
            ops::route_topk(
                probs_v4,
                live_rows,
                *b0_v3->slot_map,
                *b0_v3->eligibility,
                *b0_v3->picks_out,
                bt_v3,
                {.layer = 0, .k = 8, .m_live_cap = 4});
            step->hot(dense::MoeDeviceInput{
                .layer = 0,
                .x = x_dram,
                .chunk = 0,
                .variant = 3,
                .live_rows = &live_rows,
                .x_l1 = &x_l1,
                .out_l1 = &out0_l1});
        };

        const auto before = bd.totals();
        set_live(4U);
        run_ab_m4();
        finish();
        const std::vector<float> eager4 =
            ttnn::to_memory_config(out0_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        for (int r = 0; r < 4; ++r) {
            CHECK(
                has_nonzero(std::span<const float>(eager4.data() + static_cast<std::size_t>(r) * kCardDim, kCardDim)));
        }
        for (int r = 4; r < 32; ++r) {
            for (int c = 0; c < kCardDim; ++c) {
                CHECK(std::bit_cast<std::uint32_t>(eager4[static_cast<std::size_t>(r) * kCardDim + c]) == 0U);
            }
        }

        set_live(0U);
        const auto trace = ttnn::operations::trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        run_ab_m4();
        ttnn::operations::trace::end_trace_capture(&device(), trace, ttnn::QueueId(0));

        set_live(4U);
        ttnn::operations::trace::execute_trace(&device(), trace, ttnn::QueueId(0), /*blocking=*/false);
        step->device_routed(0);
        step->enqueue_picks(0b01ULL);
        finish();
        const std::vector<float> traced4 =
            ttnn::to_memory_config(out0_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        CHECK(std::memcmp(eager4.data(), traced4.data(), eager4.size() * sizeof(float)) == 0);

        const auto delta = bd.totals() - before;
        CHECK(delta.readbacks == 0U);
        CHECK(delta.class_writes[static_cast<std::size_t>(perf::Write::l2)] == 0U);

        ttnn::operations::trace::release_trace(&device(), trace);
        step->commit(0, 4);
        step->end(verify_step);
    }

    // 3. Drafter D_B v1 (blk.2, TTIOM_BFP4_B, G = 8): eager == trace-replay bitwise parity.
    {
        const std::array<std::int32_t, 1> tok{6};
        const Step draft_step{.mode = Mode::Decode, .tokens = tok, .start_pos = 5, .logits = Logits::None};
        step->begin(draft_step);

        const std::array<std::int32_t, kCardK> dpicks{1, 4, 9, 13, 18, 23, 30, 37};
        const std::array<float, kCardK> dweights{0.20F, 0.18F, 0.15F, 0.13F, 0.11F, 0.09F, 0.08F, 0.06F};
        const dense::MoeInput din{
            .step = draft_step,
            .layer = kCardLayers,
            .rows = 1,
            .k = kCardK,
            .picks = dpicks,
            .weights = dweights,
            .x_host = [&x_host] { return std::span<const bfloat16>(x_host.data(), kCardDim); }};
        const int dv = step->route(din);
        REQUIRE(dv == 1);  // compact G = 8 (D_B v1)

        ttnn::Tensor dout_eager = ttnn::zeros(
            ttnn::Shape({1, 1, 32, kCardDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(device()));
        ttnn::Tensor dout_trace = ttnn::zeros(
            ttnn::Shape({1, 1, 32, kCardDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(device()));

        set_live(1U);
        step->hot(dense::MoeDeviceInput{
            .layer = kCardLayers, .x = x_dram, .chunk = 0, .variant = 1, .live_rows = &live_rows});
        step->copy_hot(dense::MoeDeviceInput{.layer = kCardLayers, .x = x_dram, .chunk = 0}, dout_eager);
        finish();
        const std::vector<float> got_eager = dout_eager.to_vector<float>();
        CHECK(has_nonzero(std::span<const float>(got_eager.data(), kCardDim)));
        for (int r = 1; r < 32; ++r) {
            for (int c = 0; c < kCardDim; ++c) {
                CHECK(std::bit_cast<std::uint32_t>(got_eager[static_cast<std::size_t>(r) * kCardDim + c]) == 0U);
            }
        }

        set_live(0U);
        const auto dtrace = ttnn::operations::trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        step->hot(dense::MoeDeviceInput{
            .layer = kCardLayers, .x = x_dram, .chunk = 0, .variant = 1, .live_rows = &live_rows});
        step->copy_hot(dense::MoeDeviceInput{.layer = kCardLayers, .x = x_dram, .chunk = 0}, dout_trace);
        ttnn::operations::trace::end_trace_capture(&device(), dtrace, ttnn::QueueId(0));

        set_live(1U);
        ttnn::operations::trace::execute_trace(&device(), dtrace, ttnn::QueueId(0), /*blocking=*/false);
        finish();
        const std::vector<float> got_trace = dout_trace.to_vector<float>();
        CHECK(std::memcmp(got_eager.data(), got_trace.data(), got_eager.size() * sizeof(float)) == 0);

        ttnn::operations::trace::release_trace(&device(), dtrace);
        step->end(draft_step);
    }

    // 4. Concurrent BF16 Shared Expert via MoeStep::hot_phase on bfp4_native (B_0 v1): bitwise parity vs standalone.
    {
        const std::array<std::int32_t, 1> tok{7};
        const Step conc_step{.mode = Mode::Decode, .tokens = tok, .start_pos = 6, .logits = Logits::None};
        step->begin(conc_step);

        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(device());
        const auto make_sh_weight = [&](std::uint32_t K, std::uint32_t N, std::uint64_t seed) {
            ops::DenseStreamConfig ds_cfg;
            ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
            ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
            const ops::DenseStreamPlan ds_plan = ops::plan_dense_stream(
                K, N, info, ds_cfg, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT16, 1U);
            std::uint64_t rng = seed;
            std::vector<bfloat16> vals(std::size_t{ds_plan.nt_per_bank * 32U} * ds_plan.banks * ds_plan.k);
            for (bfloat16& v : vals) {
                const float f = static_cast<float>(static_cast<int>(splitmix64(rng) % 21U) - 10) * 0.01F;
                v = bfloat16(f);
            }
            const tt::tt_metal::TensorSpec w_spec(
                ttnn::Shape({1, 1, ds_plan.nt_per_bank * 32U, ds_plan.banks * ds_plan.k}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    ops::weight_memory_config(ds_plan, device())));
            return ttnn::Tensor::from_vector(vals, w_spec, &device());
        };

        const ttnn::Tensor w_sh_gate = make_sh_weight(2048U, 512U, 0x901ULL);
        const ttnn::Tensor w_sh_up = make_sh_weight(2048U, 512U, 0x902ULL);
        const ttnn::Tensor w_sh_down = make_sh_weight(512U, 2048U, 0x903ULL);
        std::vector<bfloat16> x_sh_host(std::size_t{32} * 2048U, bfloat16(0.0F));
        for (int c = 0; c < 2048; ++c) {
            x_sh_host[static_cast<std::size_t>(c)] = bfloat16(std::sin(static_cast<float>(c + 1) * 0.07F));
        }
        const ttnn::Tensor x_sh = ttnn::Tensor::from_vector(
            x_sh_host,
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, 32U, 2048U}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            &device());
        const ttnn::Tensor sh_gate = ttnn::Tensor::from_vector(
            std::vector<float>(32U, 0.4F),
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, 32U, 1U}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            &device());
        ttnn::Tensor sh_ref =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 2048}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(device()));
        ttnn::Tensor sh_conc =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 2048}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(device()));

        std::vector<float> p0(kSlotMapExperts, 0.0F);
        for (int e = 0; e < kCardExperts; ++e) {
            p0[static_cast<std::size_t>(e)] = static_cast<float>((e * 11 + 3) % kCardExperts) + 1.0F;
        }
        const ttnn::Tensor probs0 = make_probs_rows({p0});
        auto bt0 = b0_v1->b_table;
        bt0->clear_unused_rows = true;

        set_live(1U);
        ops::route_topk(
            probs0,
            live_rows,
            *b0_v1->slot_map,
            *b0_v1->eligibility,
            *b0_v1->picks_out,
            bt0,
            {.layer = 0, .k = 8, .m_live_cap = 1});

        // Standalone routed + standalone shared_expert.
        step->hot(dense::MoeDeviceInput{
            .layer = 0,
            .x = x_dram,
            .chunk = 0,
            .variant = 1,
            .live_rows = &live_rows,
            .x_l1 = &x_l1,
            .out_l1 = &out0_l1});
        ops::expert_shared(
            x_sh,
            w_sh_gate,
            w_sh_up,
            w_sh_down,
            sh_gate,
            sh_ref,
            ops::ExpertSharedConfig{
                .fidelity = tt::tt_metal::MathFidelity::HiFi4, .m_live = 1U, .weight_format = ops::WeightFormat::Bf16},
            live_rows);
        finish();
        const std::vector<float> routed_ref =
            ttnn::to_memory_config(out0_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        const std::vector<float> shared_ref = sh_ref.to_vector<float>();

        // Concurrent routed + shared_expert via MoeStep::hot_phase.
        const dense::ConcurrentSharedExpert cse{
            .x = &x_sh,
            .w_gate = &w_sh_gate,
            .w_up = &w_sh_up,
            .w_down = &w_sh_down,
            .shared_gate = &sh_gate,
            .out = &sh_conc,
            .m_live = 1U,
            .fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .weight_format = ops::WeightFormat::Bf16};
        step->hot(dense::MoeDeviceInput{
            .layer = 0,
            .x = x_dram,
            .chunk = 0,
            .variant = 1,
            .live_rows = &live_rows,
            .x_l1 = &x_l1,
            .out_l1 = &out0_l1,
            .shared_expert = &cse});
        finish();
        const std::vector<float> routed_conc =
            ttnn::to_memory_config(out0_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        const std::vector<float> shared_conc = sh_conc.to_vector<float>();
        CHECK(std::memcmp(routed_ref.data(), routed_conc.data(), routed_ref.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(shared_ref.data(), shared_conc.data(), shared_ref.size() * sizeof(float)) == 0);
        step->end(conc_step);
    }
}

TEST_CASE("CARD-MOE-FUSE device: mixed hot/cold with routed_l1 and add_cold_to_l1 matches unfused reference") {
    const ttiom::test::TempDir tmp;
    const std::filesystem::path card_path = write_synthetic_bfp4_card(tmp.path("card-moe-mixed.gguf"));
    const std::filesystem::path profile_path =
        ttiom::test::moe::write_uniform_profile(tmp.path("usage-profile.shipped"), kCardLayers, kCardExperts, kCardK);
    const GgufSet gguf(card_path);
    REQUIRE(gguf.is_card_file());

    const moe::DeviceForm device_form = moe::make_device_form(gguf);
    const moe::MoeShape shape{
        .backbone_layers = kCardLayers,
        .drafter_layers = 0,
        .experts = kCardExperts,
        .k = kCardK,
        .dim = kCardDim,
        .inter = kCardInter,
        .swiglu_limit = 0.0F};

    host::ThreadPool pool(host::ThreadPoolOptions{.cpus = available_cpus(2)});
    auto form = host::make_host_form(gguf, shape);
    std::vector<std::uint64_t> sb;
    sb.reserve(static_cast<std::size_t>(kCardLayers) * kCardExperts);
    for (int l = 0; l < kCardLayers; ++l) {
        for (int e = 0; e < kCardExperts; ++e) {
            sb.push_back(form->slot_bytes(l, e));
        }
    }

    auto make_step = [&](bool fused_experts, int loaded_on_l0) {
        placement::UsageProfile profile = placement::UsageProfile::load(
            {.shipped = profile_path,
             .learned = profile_path.parent_path() / "unused.learned",
             .read_only = true,
             .shipped_only = true,
             .layers = static_cast<std::uint16_t>(kCardLayers),
             .experts = static_cast<std::uint16_t>(kCardExperts)});
        auto reader =
            std::make_unique<reader::Reader>(reader::Replicas::open(gguf, {}).files(), reader::ReaderConfig{});
        const reader::Pack pack = reader::file_pack(form->locate(0, 0).file);
        const auto floor = static_cast<std::uint32_t>(reader->lanes(pack)) + static_cast<std::uint32_t>(pool.size());
        const placement::HostBudget host_budget = placement::host_classes(std::uint64_t{16} << 20, sb, floor, profile);

        // Full slot capacity on all Backbone layers (so fused_l1_out() == true when fused_experts == true),
        // but only `loaded_on_l0` experts initially loaded on layer 0 (simulating in-flight async initial load).
        placement::CardPlacement pl;
        pl.slots = {static_cast<std::uint16_t>(kCardExperts), static_cast<std::uint16_t>(kCardExperts)};
        pl.spare = {0U, 0U};
        std::uint32_t next_id = 1;
        for (int e = 0; e < loaded_on_l0; ++e) {
            pl.loads.push_back(placement::Promotion{
                .id = next_id++, .layer = 0, .expert = static_cast<placement::Expert>(e), .replaces = -1});
        }
        for (int e = 0; e < kCardExperts; ++e) {
            pl.loads.push_back(placement::Promotion{
                .id = next_id++, .layer = 1, .expert = static_cast<placement::Expert>(e), .replaces = -1});
        }

        struct Owned {
            placement::UsageProfile profile;
            std::unique_ptr<reader::Reader> reader;
            std::unique_ptr<MoeStep> step;
        };
        auto owned = std::make_unique<Owned>(Owned{std::move(profile), std::move(reader), nullptr});
        ExpertCacheConfig cache_cfg{};
        HostCacheConfig host_cfg{
            .layers = static_cast<std::uint16_t>(kCardLayers),
            .experts = static_cast<std::uint16_t>(kCardExperts),
            .lock = false};
        auto pol = std::make_unique<ScriptedPolicy>(pl);
        MoeOptions opts;
        opts.fast_path = true;
        opts.fused_experts = fused_experts;
        opts.host_fill = false;
        auto backend = moe::make_backend(
            shape, *form, gguf, device_form, pool, cache_cfg, *owned->reader, host_cfg, fused_experts);
        owned->step = moe::testing::make(
            std::move(backend), shape, std::move(pol), owned->profile, nullptr, std::move(opts), host_budget);
        const dense::Context ctx{
            .device = device(),
            .decode_rows = kCardDecodeRows,
            .chunk_tokens = kCardDecodeRows,
            .sweep_tokens = kCardDecodeRows,
            .gguf = &gguf};
        owned->step->prepare(ctx);
        owned->step->load_initial_experts(true);
        return owned;
    };

    // Deterministic BF16 x tensor (row 0 active).
    std::vector<bfloat16> x_host(std::size_t{32} * kCardDim, bfloat16(0.0F));
    for (int c = 0; c < kCardDim; ++c) {
        x_host[static_cast<std::size_t>(c)] = bfloat16(std::sin(static_cast<float>(c + 1) * 0.13F));
    }
    const ttnn::Tensor x_dram = tt::tt_metal::to_layout(
                                    ttnn::Tensor::from_vector(
                                        x_host,
                                        tt::tt_metal::TensorSpec(
                                            ttnn::Shape({1, 1, 32, kCardDim}),
                                            tt::tt_metal::TensorLayout(
                                                ttnn::DataType::BFLOAT16,
                                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                                tt::tt_metal::MemoryConfig{}))),
                                    ttnn::Layout::TILE)
                                    .to_device(&device());
    const ttnn::Tensor x_l1 = ttnn::to_memory_config(x_dram, l1_width_sharded_256());

    ttnn::Tensor out_l1 = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 32, kCardDim}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), l1_width_sharded_256())),
        &device());
    ttnn::Tensor out_dram =
        ttnn::zeros(ttnn::Shape({1, 1, 32, kCardDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(device()));
    ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>{1U},
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{})),
        &device());

    // Picks span experts {0, 1, 2, 10, 15, 20, 25, 35}.
    // With loaded_on_l0 = 3 -> 3 hot + 5 cold; loaded_on_l0 = 0 -> 0 hot + 8 cold; loaded_on_l0 = 40 -> 8 hot + 0 cold.
    const std::array<std::int32_t, kCardK> picks{0, 1, 2, 10, 15, 20, 25, 35};
    const std::array<float, kCardK> weights{0.20F, 0.18F, 0.15F, 0.13F, 0.11F, 0.09F, 0.08F, 0.06F};

    for (const int loaded : {0, 3, 40}) {
        CAPTURE(loaded);
        auto fused = make_step(/*fused_experts=*/true, loaded);
        auto unfused = make_step(/*fused_experts=*/false, loaded);
        REQUIRE(fused->step->fused_l1_out());
        REQUIRE_FALSE(unfused->step->fused_l1_out());

        const std::array<std::int32_t, 1> tok{1};
        const Step s{.mode = Mode::Decode, .tokens = tok, .start_pos = 0, .logits = Logits::None};

        // Run fused path with L1 handoff (routed_l1 + add_cold_to_l1).
        fused->step->begin(s);
        const dense::MoeInput in_fused{
            .step = s,
            .layer = 0,
            .rows = 1,
            .k = kCardK,
            .picks = picks,
            .weights = weights,
            .x_host = [&x_host] { return std::span<const bfloat16>(x_host.data(), kCardDim); },
            .routed_l1 = &out_l1};
        const int vf = fused->step->route(in_fused);
        fused->step->hot(dense::MoeDeviceInput{
            .layer = 0,
            .x = x_dram,
            .chunk = 0,
            .variant = vf,
            .live_rows = &live_rows,
            .x_l1 = &x_l1,
            .out_l1 = &out_l1});
        fused->step->cold(in_fused);
        finish();
        const std::vector<float> got_fused =
            ttnn::to_memory_config(out_l1, tt::tt_metal::MemoryConfig{}).to_vector<float>();
        fused->step->end(s);

        // Run unfused DRAM reference path.
        unfused->step->begin(s);
        const dense::MoeInput in_unfused{
            .step = s,
            .layer = 0,
            .rows = 1,
            .k = kCardK,
            .picks = picks,
            .weights = weights,
            .x_host = [&x_host] { return std::span<const bfloat16>(x_host.data(), kCardDim); },
            .routed_l1 = nullptr};
        const int vu = unfused->step->route(in_unfused);
        unfused->step->hot(
            dense::MoeDeviceInput{.layer = 0, .x = x_dram, .chunk = 0, .variant = vu, .live_rows = &live_rows});
        unfused->step->cold(in_unfused);
        unfused->step->combine(dense::MoeDeviceInput{.layer = 0, .x = x_dram, .chunk = 0}, out_dram);
        finish();
        const std::vector<float> got_ref = out_dram.to_vector<float>();
        unfused->step->end(s);

        REQUIRE(has_nonzero(std::span<const float>(got_ref.data(), kCardDim)));
        double sum_sq_diff = 0.0;
        double sum_sq_ref = 0.0;
        for (int c = 0; c < kCardDim; ++c) {
            const double d = static_cast<double>(got_fused[c]) - static_cast<double>(got_ref[c]);
            const double r = static_cast<double>(got_ref[c]);
            sum_sq_diff += d * d;
            sum_sq_ref += r * r;
        }
        const double rel_l2 = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
        CAPTURE(rel_l2);
        CHECK(rel_l2 < 1e-2);
    }
}
