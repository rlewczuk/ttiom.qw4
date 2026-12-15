// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf_writer.hpp"
#include "loader_test.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace fs = std::filesystem;
using ttiom::GgufSet;
using ttiom::LoadError;
using ttiom::Matrix;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;

namespace {

struct MiniModelSpec {
    std::uint32_t layers = 2;
    std::uint32_t nextn_layers = 0;
    std::uint32_t experts = 3;
    std::uint32_t hidden = 256;
    std::uint32_t intermediate = 256;
    Type gate_type = Type::MXFP4;
    Type up_type = Type::MXFP4;
    Type down_type = Type::MXFP4;
    bool fused_gate_up = false;
    bool array_intermediate = false;
    std::uint32_t alignment = 4096;
    bool emit_alignment = true;
    // With nextn_layers 1: the Drafter layer `layers` gets nextn.eh_proj and its own expert tensors.
    bool drafter_fused_gate_up = false;
    Type drafter_type = Type::Q8_0;
    std::string drafter_omit;               // a Drafter expert tensor name suffix to leave out
    std::uint32_t drafter_wrong_inter = 0;  // nonzero: the Drafter's down tensor gets this ne0
    bool drafter_only = false;              // llama.cpp's MTP-only layout: no trunk layers, no PLE table
};

void add_arch_metadata(GgufWriter& w, const MiniModelSpec& spec, const std::string& arch = "qwen4exp") {
    if (spec.emit_alignment) {
        w.set_alignment(spec.alignment);
    }
    w.add_string("general.architecture", arch);
    w.add_u32("qwen4exp.block_count", spec.layers + spec.nextn_layers);
    if (spec.nextn_layers > 0) {
        w.add_u32("qwen4exp.nextn_predict_layers", spec.nextn_layers);
    }
    w.add_u32("qwen4exp.expert_count", spec.experts);
    w.add_u32("qwen4exp.embedding_length", spec.hidden);
    if (spec.array_intermediate) {
        w.add_array_u32(
            "qwen4exp.expert_feed_forward_length",
            std::vector<std::uint32_t>(spec.layers + spec.nextn_layers, spec.intermediate));
    } else {
        w.add_u32("qwen4exp.expert_feed_forward_length", spec.intermediate);
    }
}

std::vector<std::byte> pattern_bytes(std::size_t n, std::uint8_t seed) {
    std::vector<std::byte> buf(n);
    for (std::size_t i = 0; i < n; ++i) {
        buf[i] = static_cast<std::byte>((seed + i * 37U + (i >> 8) * 13U) & 0xFFU);
    }
    return buf;
}

std::uint64_t tensor_bytes(Type type, std::uint64_t ne0, std::uint64_t ne1, std::uint64_t ne2) {
    const auto tr = ttiom::gguf::traits(type);
    return (ne0 / tr.block_elems) * tr.block_bytes * ne1 * ne2;
}

// The Drafter layer's expert tensors, with payload seeds 80 (gate or fused gate_up), 90 (up), 100 (down).
void add_drafter_layer(GgufWriter& w, const MiniModelSpec& spec) {
    const auto pfx = "blk." + std::to_string(spec.layers) + ".";
    const Type t = spec.drafter_type;
    const auto add = [&](const std::string& suffix, std::vector<std::uint64_t> ne, std::uint8_t seed) {
        if (suffix == spec.drafter_omit) {
            return;
        }
        const auto sz = tensor_bytes(t, ne[0], ne[1], ne[2]);
        w.add_tensor(pfx + suffix, t, ne, pattern_bytes(sz, seed));
    };
    if (spec.drafter_fused_gate_up) {
        add("ffn_gate_up_exps.weight", {spec.hidden, 2 * spec.intermediate, spec.experts}, 80);
    } else {
        add("ffn_gate_exps.weight", {spec.hidden, spec.intermediate, spec.experts}, 80);
        add("ffn_up_exps.weight", {spec.hidden, spec.intermediate, spec.experts}, 90);
    }
    const std::uint64_t down_inter = spec.drafter_wrong_inter ? spec.drafter_wrong_inter : spec.intermediate;
    add("ffn_down_exps.weight", {down_inter, spec.hidden, spec.experts}, 100);
    if (spec.drafter_omit != "nextn.eh_proj.weight") {
        w.add_tensor(pfx + "nextn.eh_proj.weight", Type::BF16, {2 * spec.hidden, spec.hidden});
    }
    w.add_tensor(pfx + "nextn.enorm.weight", Type::F32, {spec.hidden});
}

fs::path write_single(const fs::path& path, const MiniModelSpec& spec, bool with_split_one = false) {
    GgufWriter w;
    add_arch_metadata(w, spec);
    if (with_split_one) {
        w.add_u16("split.no", 0);
        w.add_u16("split.count", 1);
    }
    w.add_tensor("token_embd.weight", Type::BF16, {spec.hidden, 8});
    if (spec.drafter_only) {
        w.add_tensor("output.weight", Type::BF16, {spec.hidden, 8});
        add_drafter_layer(w, spec);
        w.write(path);
        return path;
    }
    w.add_tensor("per_layer_token_embd.weight", Type::Q8_0, {128, 4});
    for (std::uint32_t l = 0; l < spec.layers; ++l) {
        const auto pfx = "blk." + std::to_string(l) + ".";
        if (spec.fused_gate_up) {
            const auto sz = tensor_bytes(spec.gate_type, spec.hidden, 2 * spec.intermediate, spec.experts);
            w.add_tensor(
                pfx + "ffn_gate_up_exps.weight",
                spec.gate_type,
                {spec.hidden, 2 * spec.intermediate, spec.experts},
                pattern_bytes(sz, static_cast<std::uint8_t>(10 + l)));
        } else {
            const auto gsz = tensor_bytes(spec.gate_type, spec.hidden, spec.intermediate, spec.experts);
            const auto usz = tensor_bytes(spec.up_type, spec.hidden, spec.intermediate, spec.experts);
            w.add_tensor(
                pfx + "ffn_gate_exps.weight",
                spec.gate_type,
                {spec.hidden, spec.intermediate, spec.experts},
                pattern_bytes(gsz, static_cast<std::uint8_t>(20 + l)));
            w.add_tensor(
                pfx + "ffn_up_exps.weight",
                spec.up_type,
                {spec.hidden, spec.intermediate, spec.experts},
                pattern_bytes(usz, static_cast<std::uint8_t>(40 + l)));
        }
        const auto dsz = tensor_bytes(spec.down_type, spec.intermediate, spec.hidden, spec.experts);
        w.add_tensor(
            pfx + "ffn_down_exps.weight",
            spec.down_type,
            {spec.intermediate, spec.hidden, spec.experts},
            pattern_bytes(dsz, static_cast<std::uint8_t>(60 + l)));
    }
    if (spec.nextn_layers > 0) {
        add_drafter_layer(w, spec);
    }
    w.write(path);
    return path;
}

std::vector<fs::path> write_sharded(const fs::path& dir, const std::string& prefix, const MiniModelSpec& spec) {
    const std::uint16_t count = 3;
    const std::int32_t expert_tensors_per_layer = spec.fused_gate_up ? 2 : 3;
    const std::int32_t total_tensors = static_cast<std::int32_t>(2 + expert_tensors_per_layer * spec.layers);
    std::vector<fs::path> paths;
    for (std::uint16_t s = 0; s < count; ++s) {
        paths.push_back(dir / std::format("{}-{:05d}-of-{:05d}.gguf", prefix, s + 1, count));
    }

    // Shard 0: metadata + token_embd + layer 0 gate/up (or fused gate_up)
    {
        GgufWriter w;
        add_arch_metadata(w, spec);
        w.add_u16("split.no", 0);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("token_embd.weight", Type::BF16, {spec.hidden, 8});
        if (spec.fused_gate_up) {
            w.add_tensor(
                "blk.0.ffn_gate_up_exps.weight", spec.gate_type, {spec.hidden, 2 * spec.intermediate, spec.experts});
        } else {
            w.add_tensor("blk.0.ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor("blk.0.ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
        }
        w.write(paths[0]);
    }
    // Shard 1: remaining expert tensors
    {
        GgufWriter w;
        if (spec.emit_alignment) {
            w.set_alignment(spec.alignment);
        }
        w.add_u16("split.no", 1);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("blk.0.ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        for (std::uint32_t l = 1; l < spec.layers; ++l) {
            const auto pfx = "blk." + std::to_string(l) + ".";
            if (spec.fused_gate_up) {
                w.add_tensor(
                    pfx + "ffn_gate_up_exps.weight",
                    spec.gate_type,
                    {spec.hidden, 2 * spec.intermediate, spec.experts});
            } else {
                w.add_tensor(
                    pfx + "ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
                w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
            }
            w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        }
        w.write(paths[1]);
    }
    // Shard 2: PLE table
    {
        GgufWriter w;
        if (spec.emit_alignment) {
            w.set_alignment(spec.alignment);
        }
        w.add_u16("split.no", 2);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("per_layer_token_embd.weight", Type::Q8_0, {128, 4});
        w.write(paths[2]);
    }
    return paths;
}

fs::path tmp_case_dir(const std::string& name) {
    const fs::path d = ttiom::test::loader::scratch_dir() / ("gguf-set-" + name);
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gguf_set: single-file GGUF with alignment 32, 4096, nextn_predict_layers, and array intermediate") {
        const fs::path dir = tmp_case_dir("single");
        for (const std::uint32_t align : {32U, 4096U}) {
            CAPTURE(align);
            MiniModelSpec spec;
            spec.alignment = align;
            spec.nextn_layers = 1;
            spec.array_intermediate = (align == 32U);
            const fs::path path = write_single(dir / ("model-a" + std::to_string(align) + ".gguf"), spec, align == 32U);

            const GgufSet set(path);
            CHECK(set.shard_count() == 1);
            CHECK(set.shard_paths().size() == 1);
            CHECK(set.shard_paths()[0] == path);
            CHECK(set.metadata().alignment() == align);
            CHECK(set.layers() == 2);
            CHECK(set.drafter_layer() == 2);
            CHECK(set.experts() == 3);
            CHECK(set.hidden_size() == 256);
            CHECK(set.intermediate_size() == 256);
            CHECK(set.all_experts_mxfp4());  // the Backbone's experts only; the Drafter's are Q8_0

            const auto emb = set.find("token_embd.weight");
            REQUIRE(emb.has_value());
            CHECK(emb->shard == 0);
            CHECK(set.find("no.such.tensor") == std::nullopt);

            // Verify split expert_slice offsets and exact read payloads
            const auto gate_t = set.find("blk.0.ffn_gate_exps.weight");
            REQUIRE(gate_t.has_value());
            const std::uint64_t expected_slice = (256ULL / 32ULL) * 17ULL * 256ULL;
            const auto expected_payload = pattern_bytes(expected_slice * 3, 20);
            ttiom::io::AlignedBuffer buf(expected_slice + 8192);
            for (int e = 0; e < 3; ++e) {
                const auto sl = set.expert_slice(0, Matrix::gate, e);
                CHECK(sl.file == 0);
                CHECK(sl.size == expected_slice);
                CHECK(sl.offset == gate_t->info->offset + static_cast<std::uint64_t>(e) * expected_slice);
                const auto got = set.read(sl, buf);
                REQUIRE(got.size() == expected_slice);
                CHECK(std::equal(
                    got.begin(),
                    got.end(),
                    expected_payload.begin() + static_cast<std::ptrdiff_t>(e * expected_slice)));
            }
        }
    }

    TEST_CASE("gguf_set: fused ffn_gate_up_exps slices and all_experts_mxfp4 across quant types") {
        const fs::path dir = tmp_case_dir("fused");
        MiniModelSpec spec;
        spec.fused_gate_up = true;
        spec.gate_type = Type::Q4_K;
        spec.down_type = Type::MXFP4;
        spec.alignment = 32;
        const fs::path path = write_single(dir / "fused.gguf", spec);

        const GgufSet set(path);
        CHECK_FALSE(set.all_experts_mxfp4());
        CHECK(set.expert_type(0, Matrix::gate) == Type::Q4_K);
        CHECK(set.expert_type(0, Matrix::up) == Type::Q4_K);
        CHECK(set.expert_type(0, Matrix::down) == Type::MXFP4);

        const auto fused_t = set.find("blk.1.ffn_gate_up_exps.weight");
        REQUIRE(fused_t.has_value());
        const std::uint64_t half_bytes = (256ULL / 256ULL) * 144ULL * 256ULL;
        const auto expected_payload = pattern_bytes(half_bytes * 2 * 3, 11);
        ttiom::io::AlignedBuffer buf(half_bytes + 8192);
        for (int e = 0; e < 3; ++e) {
            const auto g = set.expert_slice(1, Matrix::gate, e);
            const auto u = set.expert_slice(1, Matrix::up, e);
            CHECK(g.file == 0);
            CHECK(u.file == 0);
            CHECK(g.size == half_bytes);
            CHECK(u.size == half_bytes);
            CHECK(g.offset == fused_t->info->offset + static_cast<std::uint64_t>(2 * e) * half_bytes);
            CHECK(u.offset == fused_t->info->offset + static_cast<std::uint64_t>(2 * e + 1) * half_bytes);

            const auto got_g = set.read(g, buf);
            CHECK(std::equal(
                got_g.begin(),
                got_g.end(),
                expected_payload.begin() + static_cast<std::ptrdiff_t>((2 * e) * half_bytes)));
            const auto got_u = set.read(u, buf);
            CHECK(std::equal(
                got_u.begin(),
                got_u.end(),
                expected_payload.begin() + static_cast<std::ptrdiff_t>((2 * e + 1) * half_bytes)));
        }
    }

    TEST_CASE("gguf_set: multi-shard split.* discovery from any shard path") {
        const fs::path dir = tmp_case_dir("sharded");
        MiniModelSpec spec;
        spec.gate_type = Type::MXFP4;
        spec.up_type = Type::MXFP4;
        spec.down_type = Type::MXFP4;
        const auto paths = write_sharded(dir, "qwen4", spec);

        for (std::size_t open_idx = 0; open_idx < paths.size(); ++open_idx) {
            CAPTURE(open_idx);
            const GgufSet set(paths[open_idx]);
            CHECK(set.shard_count() == 3);
            REQUIRE(set.shard_paths().size() == 3);
            for (std::uint32_t s = 0; s < 3; ++s) {
                CHECK(set.shard_paths()[s] == paths[s]);
                CHECK(set.shard_header(s).path() == paths[s]);
            }
            CHECK(set.all_experts_mxfp4());
            CHECK(set.expert_slice(0, Matrix::gate, 0).file == 0);
            CHECK(set.expert_slice(0, Matrix::down, 0).file == 1);
            const auto ple = set.find("per_layer_token_embd.weight");
            REQUIRE(ple.has_value());
            CHECK(ple->shard == 2);

            // Out-of-range checks
            CHECK_THROWS_AS(set.shard_header(3), std::out_of_range);
            CHECK_THROWS_AS(set.reader(3), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(-1, Matrix::gate, 0), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(2, Matrix::gate, 0), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, -1), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, 3), std::out_of_range);
            CHECK_THROWS_AS(set.expert_type(0, static_cast<Matrix>(9)), std::out_of_range);
            CHECK(set.drafter_layer() == std::nullopt);
        }
    }

    TEST_CASE("gguf_set: the Drafter layer's expert slices, split and fused, and nullopt without a Drafter") {
        const fs::path dir = tmp_case_dir("drafter");
        for (const bool fused : {false, true}) {
            CAPTURE(fused);
            MiniModelSpec spec;
            spec.nextn_layers = 1;
            spec.drafter_fused_gate_up = fused;
            const GgufSet set(write_single(dir / (fused ? "fused.gguf" : "split.gguf"), spec));
            CHECK(set.layers() == 2);
            REQUIRE(set.drafter_layer() == 2);
            CHECK(set.expert_type(2, Matrix::gate) == Type::Q8_0);
            CHECK(set.expert_type(2, Matrix::down) == Type::Q8_0);
            CHECK_THROWS_AS(set.expert_slice(3, Matrix::gate, 0), std::out_of_range);

            // Q8_0 rows of 256: 8 blocks of 34 B; gate/up slices are 256 rows, down slices 256 rows.
            const std::uint64_t slice = 8ULL * 34ULL * 256ULL;
            ttiom::io::AlignedBuffer buf(slice + 8192);
            const auto gate_up = pattern_bytes(slice * 3 * (fused ? 2 : 1), 80);
            const auto up_split = pattern_bytes(slice * 3, 90);
            const auto down = pattern_bytes(slice * 3, 100);
            for (int e = 0; e < 3; ++e) {
                CAPTURE(e);
                const auto at = [&](const std::vector<std::byte>& v, std::uint64_t off) {
                    return v.begin() + static_cast<std::ptrdiff_t>(off);
                };
                const auto g = set.read(set.expert_slice(2, Matrix::gate, e), buf);
                REQUIRE(g.size() == slice);
                CHECK(std::equal(g.begin(), g.end(), at(gate_up, (fused ? 2 * e : e) * slice)));
                const auto u = set.read(set.expert_slice(2, Matrix::up, e), buf);
                REQUIRE(u.size() == slice);
                CHECK(
                    std::equal(u.begin(), u.end(), fused ? at(gate_up, (2 * e + 1) * slice) : at(up_split, e * slice)));
                const auto d = set.read(set.expert_slice(2, Matrix::down, e), buf);
                REQUIRE(d.size() == slice);
                CHECK(std::equal(d.begin(), d.end(), at(down, e * slice)));
            }
        }

        // nextn_predict_layers 1 without nextn.eh_proj: no Drafter, and layer 2 is out of range.
        {
            MiniModelSpec spec;
            spec.nextn_layers = 1;
            spec.drafter_omit = "nextn.eh_proj.weight";
            const GgufSet plain(write_single(dir / "no-eh-proj.gguf", spec));
            CHECK(plain.drafter_layer() == std::nullopt);
            CHECK_THROWS_AS(plain.expert_slice(2, Matrix::gate, 0), std::out_of_range);
        }
    }

    TEST_CASE("gguf_set: Drafter layer refusals name the key or tensor") {
        const fs::path dir = tmp_case_dir("drafter-errors");
        {
            MiniModelSpec spec;
            spec.layers = 1;
            spec.nextn_layers = 2;
            const auto p = write_single(dir / "nextn2.gguf", spec);
            CHECK_THROWS_WITH_AS(GgufSet{p}, doctest::Contains("qwen4exp.nextn_predict_layers"), LoadError);
        }
        for (const char* omit : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            CAPTURE(omit);
            MiniModelSpec spec;
            spec.nextn_layers = 1;
            spec.drafter_omit = omit;
            const auto p = write_single(dir / "missing.gguf", spec);
            CHECK_THROWS_WITH_AS(GgufSet{p}, doctest::Contains(("blk.2." + std::string(omit)).c_str()), LoadError);
        }
        {
            MiniModelSpec spec;
            spec.nextn_layers = 1;
            spec.drafter_wrong_inter = 512;
            const auto p = write_single(dir / "wrong-ne.gguf", spec);
            CHECK_THROWS_WITH_AS(GgufSet{p}, doctest::Contains("blk.2.ffn_down_exps.weight: ne"), LoadError);
        }
    }

    TEST_CASE("gguf_set: Drafter-only open of an MTP-only file and of a full file") {
        const fs::path dir = tmp_case_dir("drafter-only");
        MiniModelSpec spec;
        spec.layers = 40;
        spec.nextn_layers = 1;
        spec.experts = 2;
        spec.drafter_only = true;
        const auto mtp = write_single(dir / "mtp.gguf", spec);
        {
            const GgufSet set(mtp, GgufSet::Contents::drafter);
            CHECK(set.contents() == GgufSet::Contents::drafter);
            CHECK(set.layers() == 40);
            CHECK(set.drafter_layer() == 40);
            CHECK_FALSE(set.all_experts_mxfp4());
            CHECK(set.expert_type(40, Matrix::up) == Type::Q8_0);
            CHECK(set.expert_slice(40, Matrix::down, 1).size == 8ULL * 34ULL * 256ULL);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, 0), std::out_of_range);
        }
        CHECK_THROWS_AS(GgufSet{mtp}, LoadError);

        MiniModelSpec full;
        full.nextn_layers = 1;
        const auto full_path = write_single(dir / "full.gguf", full);
        const GgufSet from_full(full_path, GgufSet::Contents::drafter);
        CHECK(from_full.drafter_layer() == 2);
        CHECK_THROWS_AS(from_full.expert_slice(0, Matrix::gate, 0), std::out_of_range);

        const auto plain = write_single(dir / "plain.gguf", MiniModelSpec{});
        CHECK_THROWS_WITH_AS(
            GgufSet(plain, GgufSet::Contents::drafter), doctest::Contains("no Drafter layer"), LoadError);
    }

    TEST_CASE("gguf_set: rejects invalid architecture, sharding, duplicates, and expert layouts with LoadError") {
        const fs::path dir = tmp_case_dir("errors");
        const MiniModelSpec base;

        // Wrong general.architecture
        {
            GgufWriter w;
            add_arch_metadata(w, base, "llama");
            const auto p = dir / "wrong-arch.gguf";
            w.write(p);
            CHECK_THROWS_AS(GgufSet{p}, LoadError);
        }

        // Missing shard
        {
            const auto sub = dir / "missing-shard";
            const auto paths = write_sharded(sub, "m", base);
            fs::remove(paths[2]);
            CHECK_THROWS_AS(GgufSet{paths[0]}, LoadError);
        }

        // Bad multi-shard filename
        {
            GgufWriter w;
            add_arch_metadata(w, base);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 1);
            const auto p = dir / "not-a-shard-name.gguf";
            w.write(p);
            CHECK_THROWS_AS(GgufSet{p}, LoadError);
        }

        // Mismatched split.no on shard 1
        {
            const auto sub = dir / "bad-split-no";
            const auto paths = write_sharded(sub, "m", base);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);  // wrong: should be 1
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 8);
            w.write(paths[1]);
            CHECK_THROWS_AS(GgufSet{paths[0]}, LoadError);
        }

        // Mismatched split.count on shard > 0
        {
            const auto sub = dir / "bad-split-count";
            const auto paths = write_sharded(sub, "m", base);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 4);  // wrong: shard 0 has 3
            w.add_i32("split.tensors.count", 8);
            w.write(paths[1]);
            CHECK_THROWS_AS(GgufSet{paths[0]}, LoadError);
        }

        // Wrong split.tensors.count (shard disagreement)
        {
            const auto sub = dir / "bad-tensor-count";
            const auto paths = write_sharded(sub, "m", base);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 99);
            w.add_tensor("per_layer_token_embd.weight", Type::Q8_0, {128, 4});
            w.write(paths[2]);
            CHECK_THROWS_AS(GgufSet{paths[0]}, LoadError);
        }

        // Wrong split.tensors.count (all shards agree on 99, actual sum is 2)
        {
            const auto sub = dir / "bad-total-tensor-sum";
            const fs::path s0 = sub / "m-00001-of-00002.gguf";
            const fs::path s1 = sub / "m-00002-of-00002.gguf";
            MiniModelSpec s = base;
            s.layers = 1;
            {
                GgufWriter w;
                add_arch_metadata(w, s);
                w.add_u16("split.no", 0);
                w.add_u16("split.count", 2);
                w.add_i32("split.tensors.count", 99);
                w.add_tensor("blk.0.ffn_gate_up_exps.weight", Type::MXFP4, {s.hidden, 2 * s.intermediate, s.experts});
                w.write(s0);
            }
            {
                GgufWriter w;
                w.set_alignment(4096);
                w.add_u16("split.no", 1);
                w.add_u16("split.count", 2);
                w.add_i32("split.tensors.count", 99);
                w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {s.intermediate, s.hidden, s.experts});
                w.write(s1);
            }
            CHECK_THROWS_AS(GgufSet{s0}, LoadError);
        }

        // general.architecture or qwen4exp.* on shard > 0
        {
            const auto sub = dir / "arch-on-shard1";
            const auto paths = write_sharded(sub, "m", base);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "qwen4exp");
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 8);
            w.add_tensor("per_layer_token_embd.weight", Type::Q8_0, {128, 4});
            w.write(paths[2]);
            CHECK_THROWS_AS(GgufSet{paths[0]}, LoadError);
        }

        // Duplicate tensor across shards
        {
            const auto sub = dir / "dup-tensor";
            const auto paths = write_sharded(sub, "m", base);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 8);
            w.add_tensor("token_embd.weight", Type::BF16, {base.hidden, 8});
            w.write(paths[2]);
            CHECK_THROWS_AS(GgufSet{paths[0]}, LoadError);
        }

        // Ambiguous expert tensors (both fused and split gate)
        {
            GgufWriter w;
            MiniModelSpec s = base;
            s.layers = 1;
            add_arch_metadata(w, s);
            w.add_tensor("blk.0.ffn_gate_up_exps.weight", Type::MXFP4, {s.hidden, 2 * s.intermediate, s.experts});
            w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {s.hidden, s.intermediate, s.experts});
            w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {s.intermediate, s.hidden, s.experts});
            const auto p = dir / "ambiguous.gguf";
            w.write(p);
            CHECK_THROWS_AS(GgufSet{p}, LoadError);
        }

        // Missing split up tensor
        {
            GgufWriter w;
            MiniModelSpec s = base;
            s.layers = 1;
            add_arch_metadata(w, s);
            w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {s.hidden, s.intermediate, s.experts});
            w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {s.intermediate, s.hidden, s.experts});
            const auto p = dir / "missing-up.gguf";
            w.write(p);
            CHECK_THROWS_AS(GgufSet{p}, LoadError);
        }

        // Wrong stacked ne shape
        {
            GgufWriter w;
            MiniModelSpec s = base;
            s.layers = 1;
            add_arch_metadata(w, s);
            w.add_tensor("blk.0.ffn_gate_up_exps.weight", Type::MXFP4, {s.hidden, s.intermediate, s.experts});
            w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {s.intermediate, s.hidden, s.experts});
            const auto p = dir / "wrong-ne.gguf";
            w.write(p);
            CHECK_THROWS_AS(GgufSet{p}, LoadError);
        }

        // Non-uniform expert_feed_forward_length array
        {
            GgufWriter w;
            w.set_alignment(32);
            w.add_string("general.architecture", "qwen4exp");
            w.add_u32("qwen4exp.block_count", 2);
            w.add_u32("qwen4exp.expert_count", 2);
            w.add_u32("qwen4exp.embedding_length", 64);
            w.add_array_u32("qwen4exp.expert_feed_forward_length", {64, 128});
            const auto p = dir / "nonuniform-inter.gguf";
            w.write(p);
            CHECK_THROWS_AS(GgufSet{p}, LoadError);
        }
    }
}
