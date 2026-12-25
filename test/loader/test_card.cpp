// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/card.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

using json = nlohmann::json;
using namespace ttiom;
using namespace ttiom::test::loader;

// Minimal GGUF v3 binary writer for targeted Card File mutation tests (a few KiB per file in scratch_dir()).
struct RawKv {
    std::string key;
    gguf::ValueType vtype;
    std::uint32_t u32 = 0;
    std::string str;
};

struct RawTensor {
    std::string name;
    std::uint32_t type_id;
    std::vector<std::uint64_t> ne;
    std::uint64_t nbytes;
};

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(v));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(v));
}

void append_str(std::vector<std::uint8_t>& out, const std::string& s) {
    append_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}

std::filesystem::path write_raw_card_gguf(
    const std::string& filename,
    const std::vector<RawKv>& kvs,
    const std::vector<RawTensor>& tensors,
    std::uint32_t alignment = 4096) {
    std::vector<std::uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3);
    append_u64(buf, tensors.size());
    append_u64(buf, kvs.size() + 1);

    // general.alignment
    append_str(buf, "general.alignment");
    append_u32(buf, static_cast<std::uint32_t>(gguf::ValueType::UINT32));
    append_u32(buf, alignment);

    for (const auto& kv : kvs) {
        append_str(buf, kv.key);
        append_u32(buf, static_cast<std::uint32_t>(kv.vtype));
        if (kv.vtype == gguf::ValueType::UINT32) {
            append_u32(buf, kv.u32);
        } else {
            append_str(buf, kv.str);
        }
    }

    std::uint64_t rel = 0;
    for (const auto& t : tensors) {
        append_str(buf, t.name);
        append_u32(buf, static_cast<std::uint32_t>(t.ne.size()));
        for (const auto d : t.ne) {
            append_u64(buf, d);
        }
        append_u32(buf, t.type_id);
        append_u64(buf, rel);
        rel += (t.nbytes + alignment - 1) / alignment * alignment;
    }

    const std::uint64_t data_offset = (buf.size() + alignment - 1) / alignment * alignment;
    buf.resize(data_offset, 0);
    const std::uint64_t file_size = data_offset + rel;

    const std::filesystem::path path = scratch_dir() / filename;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    f.close();
    std::filesystem::resize_file(path, file_size);
    return path;
}

struct SyntheticCardSpec {
    bool include_layout_version = true;
    std::uint32_t layout_version = 2;
    bool include_profile = true;
    bool include_device = true;
    bool include_source = true;
    bool include_tensors = true;
    std::string arch = "blackhole";
    std::uint32_t dram_banks = 8;
    std::array<std::uint32_t, 2> worker_grid{11, 10};
    std::string dense_dtype = "bfp8_b";
    std::string expert_dtype = "bfp4_b";
    std::string bulk_fidelity = "HiFi2";
    bool gptq_enabled = true;
    std::string source_file = "hf_ckpt";
    std::string source_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    std::uint32_t dense_type_id = static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP8_B);
    std::string dense_layout = "bank_local_nmajor";
    std::uint32_t dense_group_k_tiles = 0;
    std::uint32_t dense_cols_per_worker = 0;
    bool omit_dense_desc = false;
    std::int64_t dense_size_delta = 0;
    std::string malformed_profile_json;
};

std::filesystem::path make_synthetic_card(const std::string& name, const SyntheticCardSpec& s) {
    // 1-layer, 2-expert minimal qwen4exp Card File with one private dense tensor + 3 private expert tensors.
    const std::uint32_t hidden = 64;
    const std::uint32_t inter = 64;
    const std::uint32_t experts = 2;
    const std::uint32_t kt = 2;
    const std::uint32_t nt = 2;

    const std::uint32_t exp_pages = kt * nt;                   // 4
    const std::uint64_t exp_slot_bytes = exp_pages * 576ULL;   // 2304
    const std::uint64_t exp_total = experts * exp_slot_bytes;  // 4608

    std::uint32_t dense_tile = 1088;
    if (s.dense_type_id == static_cast<std::uint32_t>(gguf::Type::TTIOM_F32_TILED)) {
        dense_tile = 4096;
    } else if (s.dense_type_id == static_cast<std::uint32_t>(gguf::Type::TTIOM_BF16_TILED)) {
        dense_tile = 2048;
    }

    json dense_desc;
    std::uint64_t dense_nbytes = 0;
    if (s.dense_layout == "bank_local_nmajor") {
        const std::uint32_t nt_per_bank = (nt + s.dram_banks - 1) / s.dram_banks;
        const std::uint64_t stride = ((std::uint64_t{kt} * nt_per_bank * dense_tile) + 4095) / 4096 * 4096;
        dense_nbytes = std::uint64_t{s.dram_banks} * stride;
        dense_desc = {
            {"layout", "bank_local_nmajor"},
            {"banks", s.dram_banks},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt_per_bank},
            {"bank_stride_bytes", stride},
            {"tile_bytes", dense_tile},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
    } else if (s.dense_layout == "rotating_bank") {
        const std::uint32_t rot_kt = 16;  // divisible by 8 * group_k_tiles (8*2=16)
        dense_nbytes = std::uint64_t{rot_kt} * nt * dense_tile;
        dense_desc = {
            {"layout", "rotating_bank"},
            {"banks", s.dram_banks},
            {"kt", rot_kt},
            {"nt", nt},
            {"nt_per_bank", 1},
            {"bank_stride_bytes", dense_nbytes},
            {"tile_bytes", dense_tile},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", s.dense_group_k_tiles ? s.dense_group_k_tiles : 2},
            {"cols_per_worker", s.dense_cols_per_worker},
            {"transforms", json::array({"transpose_kn"})},
        };
    } else {
        dense_nbytes = std::uint64_t{kt} * nt * dense_tile;
        dense_desc = {
            {"layout", "interleaved_tiles"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", dense_nbytes},
            {"tile_bytes", dense_tile},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
    }

    const json exp_desc = {
        {"layout", "slot_pages"},
        {"banks", 1},
        {"kt", kt},
        {"nt", nt},
        {"nt_per_bank", nt},
        {"bank_stride_bytes", exp_slot_bytes},
        {"tile_bytes", 576},
        {"scale_offset_bytes", 0},
        {"group_k_tiles", 0},
        {"cols_per_worker", 0},
        {"experts", experts},
        {"pages_per_slot", exp_pages},
        {"transforms", json::array({"slot_pages_bfp4"})},
    };

    json tensors_json = {
        {"blk.0.ffn_gate_exps.weight", exp_desc},
        {"blk.0.ffn_up_exps.weight", exp_desc},
        {"blk.0.ffn_down_exps.weight", exp_desc},
    };
    if (!s.omit_dense_desc) {
        tensors_json["blk.0.attn_output.weight"] = dense_desc;
    }

    const json profile_json = {
        {"profile_name", "C3-GPTQ-v1"},
        {"cli_profile", "c3-gptq"},
        {"dense_dtype", s.dense_dtype},
        {"expert_dtype", s.expert_dtype},
        {"shared_expert_dtype", "q8_code"},
        {"kv_dtype", "bfp8_b"},
        {"index_dtype", "bfp8_b"},
        {"fp32_parts", json::array({"hc", "gdn_state", "qsa_softmax", "router"})},
        {"fidelity",
         {
             {"bulk_dense", s.bulk_fidelity},
             {"shared_expert", "HiFi4"},
             {"small_dense", "HiFi4"},
             {"lm_head", "LoFi"},
             {"routed_experts", "LoFi"},
         }},
        {"overrides", json::object()},
        {"profile_sha256", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    };
    const json device_json = {
        {"arch", s.arch},
        {"dram_banks", s.dram_banks},
        {"worker_grid", json::array({s.worker_grid[0], s.worker_grid[1]})},
        {"harvesting", "p150a_11x10"},
        {"page_alignment", 4096},
    };
    json gptq_json = {{"enabled", s.gptq_enabled}};
    if (s.gptq_enabled) {
        gptq_json["hessian_sha256"] = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    }
    const json source_json = {
        {"source_file", s.source_file},
        {"source_format", "hf_bf16"},
        {"source_sha256", s.source_sha256},
        {"converter_commit", "deadbeef1234"},
        {"gptq", gptq_json},
    };

    std::vector<RawKv> kvs{
        {"general.architecture", gguf::ValueType::STRING, 0, "qwen4exp"},
        {"qwen4exp.block_count", gguf::ValueType::UINT32, 1, ""},
        {"qwen4exp.expert_count", gguf::ValueType::UINT32, experts, ""},
        {"qwen4exp.embedding_length", gguf::ValueType::UINT32, hidden, ""},
        {"qwen4exp.expert_feed_forward_length", gguf::ValueType::UINT32, inter, ""},
    };
    if (s.include_layout_version) {
        kvs.push_back({"ttiom.card.layout_version", gguf::ValueType::UINT32, s.layout_version, ""});
    }
    if (s.include_profile) {
        kvs.push_back(
            {"ttiom.card.profile",
             gguf::ValueType::STRING,
             0,
             s.malformed_profile_json.empty() ? profile_json.dump() : s.malformed_profile_json});
    }
    if (s.include_device) {
        kvs.push_back({"ttiom.card.device", gguf::ValueType::STRING, 0, device_json.dump()});
    }
    if (s.include_source) {
        kvs.push_back({"ttiom.card.source", gguf::ValueType::STRING, 0, source_json.dump()});
    }
    if (s.include_tensors) {
        kvs.push_back({"ttiom.card.tensors", gguf::ValueType::STRING, 0, tensors_json.dump()});
    }

    const std::uint64_t dense_k = s.dense_layout == "rotating_bank" ? 16 * 32ULL : hidden;
    const std::uint64_t actual_dense_bytes =
        static_cast<std::uint64_t>(static_cast<std::int64_t>(dense_nbytes) + s.dense_size_delta);
    std::vector<RawTensor> tensors{
        {"blk.0.attn_output.weight", s.dense_type_id, {dense_k, hidden}, actual_dense_bytes},
        {"blk.0.ffn_gate_exps.weight",
         static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
         {hidden, inter, experts},
         exp_total},
        {"blk.0.ffn_up_exps.weight",
         static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
         {hidden, inter, experts},
         exp_total},
        {"blk.0.ffn_down_exps.weight",
         static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
         {inter, hidden, experts},
         exp_total},
    };
    return write_raw_card_gguf(name, kvs, tensors);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("card: parse single-file and sharded synthetic Card Files") {
        const auto& card_rec = record().at("card");

        SUBCASE("single-file bfp4-gptq + q8-code") {
            const auto path = fixture(card_rec.at("bfp4_single").get<std::string>());
            const GgufSet set(path);
            CHECK(set.is_card_file());
            REQUIRE(set.card_metadata() != nullptr);
            const CardMetadata& meta = *set.card_metadata();
            CHECK(meta.has_layout_version);
            CHECK(meta.layout_version == 2);
            CHECK(meta.profile.profile_name == "C3-GPTQ-v1");
            CHECK(meta.profile.cli_profile == "c3-gptq");
            CHECK(meta.profile.dense_dtype == "bfp8_b");
            CHECK(meta.profile.expert_dtype == "bfp4_b");
            CHECK(meta.profile.shared_expert_dtype == "q8_code");
            CHECK(meta.profile.fidelity.bulk_dense == "HiFi2");
            CHECK(meta.profile.fidelity.shared_expert == "HiFi4");
            CHECK(meta.profile.fidelity.lm_head == "LoFi");
            CHECK(meta.profile.fidelity.routed_experts == "LoFi");
            CHECK(meta.profile.profile_sha256.size() == 64);
            CHECK(meta.device.arch == "blackhole");
            CHECK(meta.device.dram_banks == 8);
            CHECK(meta.source.gptq.enabled);
            CHECK(meta.source.gptq.hessian_sha256.has_value());

            // Check private types parsed accurately.
            CHECK(set.expert_type(0, Matrix::gate) == gguf::Type::TTIOM_BFP4_B);
            CHECK(set.expert_type(0, Matrix::down) == gguf::Type::TTIOM_BFP4_B);
            REQUIRE(set.drafter_layer().has_value());
            CHECK(set.expert_type(*set.drafter_layer(), Matrix::gate) == gguf::Type::TTIOM_BFP4_B);
            const auto shared_gate = set.find("blk.0.ffn_gate_shexp.weight");
            REQUIRE(shared_gate.has_value());
            CHECK(shared_gate->info->type == gguf::Type::TTIOM_Q8_CODE_SCALE);
            const auto hc_up = set.find("blk.0.hc_attn_up.weight");
            REQUIRE(hc_up.has_value());
            CHECK(hc_up->info->type == gguf::Type::TTIOM_BFP8_B);
            const auto gdn_a = set.find("blk.0.ssm_alpha.weight");
            REQUIRE(gdn_a.has_value());
            CHECK(gdn_a->info->type == gguf::Type::TTIOM_BF16_TILED);

            // Validates cleanly on matching runtime AND with different worker_grid (no rotating_bank tensors).
            CHECK_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "abc1234"));
            CardRuntimeInfo other_grid{};
            other_grid.worker_grid = {8, 8};
            CHECK_NOTHROW(validate_card_file(set, other_grid, "abc1234"));
        }

        SUBCASE("split.* sharded Card File") {
            const auto shards = card_rec.at("bfp4_split").get<std::vector<std::string>>();
            REQUIRE(shards.size() >= 2);
            const GgufSet set(fixture(shards[0]));
            CHECK(set.shard_count() == shards.size());
            CHECK(set.is_card_file());
            REQUIRE(set.card_metadata() != nullptr);
            CHECK_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "abc1234"));
        }

        SUBCASE("mxfp4-coded + bf16 shared_expert Card File") {
            const auto path = fixture(card_rec.at("mxfp4_single").get<std::string>());
            const GgufSet set(path);
            CHECK(set.is_card_file());
            CHECK(set.expert_type(0, Matrix::gate) == gguf::Type::TTIOM_MXFP4_CODED);
            const auto shared_gate = set.find("blk.0.ffn_gate_shexp.weight");
            REQUIRE(shared_gate.has_value());
            CHECK(shared_gate->info->type == gguf::Type::TTIOM_BF16_TILED);
            CHECK_FALSE(set.card_metadata()->source.gptq.enabled);
            CHECK_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "abc1234"));
        }

        SUBCASE("TTIOM_F32_TILED private type parses and validates") {
            SyntheticCardSpec s{};
            s.dense_type_id = static_cast<std::uint32_t>(gguf::Type::TTIOM_F32_TILED);
            const auto path = make_synthetic_card("card_f32_tiled.gguf", s);
            const GgufSet set(path);
            CHECK(set.is_card_file());
            CHECK(set.find("blk.0.attn_output.weight")->info->type == gguf::Type::TTIOM_F32_TILED);
            CHECK(gguf::type_name(gguf::Type::TTIOM_F32_TILED) == "TTIOM_F32_TILED");
            CHECK_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "abc1234"));
        }
    }

    TEST_CASE("card: strict mismatch refusal matrix and exact stderr format") {
        const CardRuntimeInfo runtime{};

        auto expect_refusal = [&](const std::filesystem::path& path,
                                  const CardRuntimeInfo& rt,
                                  std::string_view expected_reason_substr,
                                  bool expect_hessians) {
            const GgufSet set(path);
            CHECK(set.is_card_file());
            bool threw = false;
            try {
                validate_card_file(set, rt, "123456789abc");
            } catch (const CardIncompatibleError& e) {
                threw = true;
                const std::string msg = e.what();
                CHECK(msg.starts_with("error: incompatible Card File '" + path.string() + "': "));
                CHECK(msg.find(expected_reason_substr) != std::string::npos);
                CHECK(msg.find("\n  file:   layout_version=") != std::string::npos);
                CHECK(
                    msg.find("\n  engine: layout_version=2, device=blackhole/8banks (commit 123456789abc)") !=
                    std::string::npos);
                CHECK(msg.find("\n  source: hf_ckpt (sha256:0123456789ab)") != std::string::npos);
                const std::string base_rebuild =
                    "\nrebuild with:\n  ttiom-convert card --from hf_ckpt --profile c3-gptq --out " + path.string();
                if (expect_hessians) {
                    CHECK(msg.ends_with(base_rebuild + " --hessians <hessian_dir>"));
                } else {
                    CHECK(msg.ends_with(base_rebuild));
                }
            }
            CHECK(threw);
        };

        SUBCASE("layout_version mismatch (v1 refused) with gptq.enabled=true") {
            SyntheticCardSpec s{};
            s.layout_version = 1;
            s.gptq_enabled = true;
            expect_refusal(make_synthetic_card("bad_ver.gguf", s), runtime, "layout_version 1", true);
        }

        SUBCASE("device.arch mismatch with gptq.enabled=false") {
            SyntheticCardSpec s{};
            s.arch = "wormhole";
            s.gptq_enabled = false;
            expect_refusal(make_synthetic_card("bad_arch.gguf", s), runtime, "wormhole", false);
        }

        SUBCASE("device.dram_banks mismatch") {
            SyntheticCardSpec s{};
            s.dram_banks = 12;
            expect_refusal(make_synthetic_card("bad_banks.gguf", s), runtime, "dram_banks 12", true);
        }

        SUBCASE("rotating_bank incompatible worker_grid refuses; compatible passes") {
            SyntheticCardSpec s{};
            s.dense_layout = "rotating_bank";
            s.dense_cols_per_worker = 11;  // divides 110 (11x10), does not divide 64 (8x8)
            const auto path = make_synthetic_card("rot_grid.gguf", s);
            const GgufSet set(path);
            CHECK_NOTHROW(validate_card_file(set, runtime, "123456789abc"));
            CardRuntimeInfo small_grid{};
            small_grid.worker_grid = {8, 8};
            expect_refusal(path, small_grid, "rotating_bank", true);
        }

        SUBCASE("unknown private type >= 0x8000") {
            SyntheticCardSpec s{};
            s.dense_type_id = 0x80ff;
            expect_refusal(make_synthetic_card("bad_type.gguf", s), runtime, "0x80ff", true);
        }

        SUBCASE("unsupported profile dtype and fidelity") {
            SyntheticCardSpec s1{};
            s1.dense_dtype = "fp1_magic";
            expect_refusal(make_synthetic_card("bad_dtype.gguf", s1), runtime, "dense_dtype", true);

            SyntheticCardSpec s2{};
            s2.bulk_fidelity = "UltraFi";
            expect_refusal(make_synthetic_card("bad_fid.gguf", s2), runtime, "UltraFi", true);
        }

        SUBCASE("missing required ttiom.card.* key and malformed JSON") {
            SyntheticCardSpec s1{};
            s1.include_layout_version = false;
            expect_refusal(make_synthetic_card("missing_ver.gguf", s1), runtime, "ttiom.card.layout_version", true);

            SyntheticCardSpec s2{};
            s2.malformed_profile_json = "{not valid json";
            const GgufSet set(make_synthetic_card("bad_json.gguf", s2));
            CHECK_THROWS_AS(validate_card_file(set, runtime, "123456789abc"), CardIncompatibleError);
        }

        SUBCASE("missing tensor descriptor entry") {
            SyntheticCardSpec s{};
            s.omit_dense_desc = true;
            expect_refusal(
                make_synthetic_card("missing_desc.gguf", s), runtime, "missing from ttiom.card.tensors", true);
        }

        SUBCASE("tensor byte size != descriptor expected") {
            SyntheticCardSpec s{};
            s.dense_size_delta = 4096;
            expect_refusal(make_synthetic_card("bad_size.gguf", s), runtime, "byte size", true);
        }

        SUBCASE("integer overflow and 32-bit wraparound in expected_card_tensor_bytes") {
            // rotating_bank with banks * group_k_tiles wrapping to 0 in uint32_t (65536 * 65536) must throw, not
            // SIGFPE.
            CardTensorDesc rot{};
            rot.layout = "rotating_bank";
            rot.banks = 65536;
            rot.group_k_tiles = 65536;
            rot.kt = 16;
            rot.nt = 2;
            rot.nt_per_bank = 1;
            rot.tile_bytes = 1088;
            rot.bank_stride_bytes = 16ULL * 2 * 1088;
            const std::array<std::uint64_t, 2> rot_ne{16ULL * 32, 2ULL * 32};
            CHECK_THROWS_AS(expected_card_tensor_bytes(rot, gguf::Type::TTIOM_BFP8_B, rot_ne), std::runtime_error);

            // 64-bit multiplication overflow in bank_local_nmajor banks * bank_stride_bytes.
            CardTensorDesc bank_ov{};
            bank_ov.layout = "bank_local_nmajor";
            bank_ov.banks = 0x80000000U;
            bank_ov.kt = 0x40000000U;
            bank_ov.nt = 0x80000000U;
            bank_ov.nt_per_bank = 1;
            bank_ov.tile_bytes = 1088;
            bank_ov.bank_stride_bytes = 1;
            const std::array<std::uint64_t, 2> bank_ne{std::uint64_t{bank_ov.kt} * 32, std::uint64_t{bank_ov.nt} * 32};
            CHECK_THROWS_AS(expected_card_tensor_bytes(bank_ov, gguf::Type::TTIOM_BFP8_B, bank_ne), std::runtime_error);

            // 64-bit multiplication overflow in slot_pages experts * slot_bytes.
            CardTensorDesc slot_ov{};
            slot_ov.layout = "slot_pages";
            slot_ov.banks = 1;
            slot_ov.kt = 0x40000000U;
            slot_ov.nt = 0x40000000U;
            slot_ov.nt_per_bank = slot_ov.nt;
            slot_ov.tile_bytes = 576;
            slot_ov.bank_stride_bytes = 1;
            slot_ov.experts = 4;
            const std::array<std::uint64_t, 3> slot_ne{
                std::uint64_t{slot_ov.kt} * 32, std::uint64_t{slot_ov.nt} * 32, 4};
            CHECK_THROWS_AS(expected_card_tensor_bytes(slot_ov, gguf::Type::TTIOM_BFP4_B, slot_ne), std::runtime_error);
        }

        SUBCASE("mixed routed expert Card types across matrices is refused") {
            const std::uint32_t hidden = 64;
            const std::uint32_t inter = 64;
            const std::uint32_t experts = 2;
            const std::uint32_t kt = 2;
            const std::uint32_t nt = 2;
            const json bfp4_desc = {
                {"layout", "slot_pages"},
                {"banks", 1},
                {"kt", kt},
                {"nt", nt},
                {"nt_per_bank", nt},
                {"bank_stride_bytes", 4 * 576},
                {"tile_bytes", 576},
                {"scale_offset_bytes", 0},
                {"group_k_tiles", 0},
                {"cols_per_worker", 0},
                {"experts", experts},
                {"pages_per_slot", 4},
                {"transforms", json::array({"slot_pages_bfp4"})},
            };
            const json mxfp4_desc = {
                {"layout", "slot_pages"},
                {"banks", 1},
                {"kt", kt},
                {"nt", nt},
                {"nt_per_bank", nt},
                {"bank_stride_bytes", 2 * 1088},
                {"tile_bytes", 1088},
                {"scale_offset_bytes", 0},
                {"group_k_tiles", 0},
                {"cols_per_worker", 0},
                {"experts", experts},
                {"pages_per_slot", 2},
                {"transforms", json::array({"slot_pages_mxfp4_coded"})},
            };
            const json tensors_json = {
                {"blk.0.ffn_gate_exps.weight", bfp4_desc},
                {"blk.0.ffn_up_exps.weight", mxfp4_desc},
                {"blk.0.ffn_down_exps.weight", bfp4_desc},
            };
            const json profile_json = {
                {"profile_name", "C3-GPTQ-v1"},
                {"cli_profile", "c3-gptq"},
                {"dense_dtype", "bfp8_b"},
                {"expert_dtype", "bfp4_b"},
                {"shared_expert_dtype", "q8_code"},
                {"kv_dtype", "bfp8_b"},
                {"index_dtype", "bfp8_b"},
                {"fp32_parts", json::array()},
                {"fidelity",
                 {{"bulk_dense", "HiFi2"},
                  {"shared_expert", "HiFi4"},
                  {"small_dense", "HiFi4"},
                  {"lm_head", "LoFi"},
                  {"routed_experts", "LoFi"}}},
                {"overrides", json::object()},
                {"profile_sha256", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
            };
            const json device_json = {
                {"arch", "blackhole"},
                {"dram_banks", 8},
                {"worker_grid", json::array({11, 10})},
                {"harvesting", "p150a_11x10"},
                {"page_alignment", 4096},
            };
            const json source_json = {
                {"source_file", "hf_ckpt"},
                {"source_format", "hf_bf16"},
                {"source_sha256", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
                {"converter_commit", "deadbeef1234"},
                {"gptq", {{"enabled", true}}},
            };
            const std::vector<RawKv> kvs{
                {"general.architecture", gguf::ValueType::STRING, 0, "qwen4exp"},
                {"qwen4exp.block_count", gguf::ValueType::UINT32, 1, ""},
                {"qwen4exp.expert_count", gguf::ValueType::UINT32, experts, ""},
                {"qwen4exp.embedding_length", gguf::ValueType::UINT32, hidden, ""},
                {"qwen4exp.expert_feed_forward_length", gguf::ValueType::UINT32, inter, ""},
                {"ttiom.card.layout_version", gguf::ValueType::UINT32, 2, ""},
                {"ttiom.card.profile", gguf::ValueType::STRING, 0, profile_json.dump()},
                {"ttiom.card.device", gguf::ValueType::STRING, 0, device_json.dump()},
                {"ttiom.card.source", gguf::ValueType::STRING, 0, source_json.dump()},
                {"ttiom.card.tensors", gguf::ValueType::STRING, 0, tensors_json.dump()},
            };
            const std::vector<RawTensor> tensors{
                {"blk.0.ffn_gate_exps.weight",
                 static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
                 {hidden, inter, experts},
                 experts * 4ULL * 576},
                {"blk.0.ffn_up_exps.weight",
                 static_cast<std::uint32_t>(gguf::Type::TTIOM_MXFP4_CODED),
                 {hidden, inter, experts},
                 experts * 2ULL * 1088},
                {"blk.0.ffn_down_exps.weight",
                 static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
                 {inter, hidden, experts},
                 experts * 4ULL * 576},
            };
            expect_refusal(
                write_raw_card_gguf("mixed_experts.gguf", kvs, tensors), runtime, "mixed routed expert", true);
        }

        SUBCASE("fused_gr_down descriptor validation and rejection") {
            // Valid non-Q8 fused_gr_down: K=256 (kt=8, 1/bank), N=288 (nt=9), 8 banks
            CardTensorDesc d{};
            d.layout = "fused_gr_down";
            d.banks = 8;
            d.kt = 8;
            d.nt = 9;
            d.nt_per_bank = 9;
            d.tile_bytes = 1088;
            const std::uint64_t want_stride = ((9ULL * 1088ULL) + 4095ULL) / 4096ULL * 4096ULL;
            d.bank_stride_bytes = want_stride;
            d.scale_offset_bytes = 0;
            const std::array<std::uint64_t, 2> ne{256ULL, 288ULL};
            CHECK(expected_card_tensor_bytes(d, gguf::Type::TTIOM_BFP8_B, ne) == 8ULL * want_stride);

            // Valid Q8 fused_gr_down: K=256 (kt=8), N=256 (nt=8), 8 banks
            CardTensorDesc q8 = d;
            q8.nt = 8;
            q8.nt_per_bank = 8;
            const std::uint64_t q8_code = 8ULL * 1088ULL;
            const std::uint64_t q8_scale_off = (q8_code + 4095ULL) / 4096ULL * 4096ULL;
            const std::uint64_t q8_stride = q8_scale_off + (((8ULL * 64ULL) + 4095ULL) / 4096ULL * 4096ULL);
            q8.scale_offset_bytes = q8_scale_off;
            q8.bank_stride_bytes = q8_stride;
            const std::array<std::uint64_t, 2> q8_ne{256ULL, 256ULL};
            CHECK(expected_card_tensor_bytes(q8, gguf::Type::TTIOM_Q8_CODE_SCALE, q8_ne) == 8ULL * q8_stride);

            // Reject kt % banks != 0
            CardTensorDesc bad_kt = d;
            bad_kt.kt = 7;
            const std::array<std::uint64_t, 2> bad_kt_ne{224ULL, 288ULL};
            CHECK_THROWS_AS(
                expected_card_tensor_bytes(bad_kt, gguf::Type::TTIOM_BFP8_B, bad_kt_ne), std::runtime_error);

            // Reject nt_per_bank != nt
            CardTensorDesc bad_ntpb = d;
            bad_ntpb.nt_per_bank = 2;
            CHECK_THROWS_AS(expected_card_tensor_bytes(bad_ntpb, gguf::Type::TTIOM_BFP8_B, ne), std::runtime_error);

            // Reject wrong bank_stride_bytes
            CardTensorDesc bad_stride = d;
            bad_stride.bank_stride_bytes = want_stride + 4096ULL;
            CHECK_THROWS_AS(expected_card_tensor_bytes(bad_stride, gguf::Type::TTIOM_BFP8_B, ne), std::runtime_error);

            // Reject wrong scale_offset_bytes on Q8
            CardTensorDesc bad_scale = q8;
            bad_scale.scale_offset_bytes = q8_scale_off + 4096ULL;
            CHECK_THROWS_AS(
                expected_card_tensor_bytes(bad_scale, gguf::Type::TTIOM_Q8_CODE_SCALE, q8_ne), std::runtime_error);
        }
    }

}  // namespace
