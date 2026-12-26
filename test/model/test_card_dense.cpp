// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/memory_report.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "model/dense/args.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/gr.hpp"
#include "model/dense/recipe.hpp"
#include "support/temp_dir.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/card.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gdn_proj.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_site_deferred.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/qsa_proj.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::models::qwen4;
using json = nlohmann::json;

std::filesystem::path loader_fixture(const std::string& rel) {
    return std::filesystem::path(TTIOM_LOADER_FIXTURES) / rel;
}

std::string card_fixture_rel(const char* key) {
    std::ifstream f(loader_fixture("record.json"));
    REQUIRE(f.good());
    const auto rec = json::parse(f);
    return rec.at("card").at(key).get<std::string>();
}

double rel_l2(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

std::vector<float> to_f32_vec(const ttnn::Tensor& t) {
    const ttnn::Tensor f32 = t.dtype() == ttnn::DataType::FLOAT32 ? t : ttnn::typecast(t, ttnn::DataType::FLOAT32);
    const ttnn::Tensor host = tt::tt_metal::to_layout(f32.cpu(), ttnn::Layout::ROW_MAJOR);
    const auto v = host.to_vector<float>();
    return {v.begin(), v.end()};
}

ttnn::Tensor make_device_bf16(
    ttnn::MeshDevice& dev, std::span<const float> vals, std::uint32_t rows, std::uint32_t cols) {
    std::vector<bfloat16> bf(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bf[i] = bfloat16(vals[i]);
    }
    const auto layout =
        tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), {});
    auto host = ttnn::Tensor::from_vector(std::move(bf), tt::tt_metal::TensorSpec(ttnn::Shape({rows, cols}), layout));
    return tt::tt_metal::to_layout(host, ttnn::Layout::TILE).to_device(&dev);
}

std::vector<float> host_matmul(
    std::span<const float> x, std::span<const float> w_kn, std::uint32_t M, std::uint32_t K, std::uint32_t N) {
    std::vector<float> y(std::size_t{M} * N, 0.0F);
    for (std::uint32_t r = 0; r < M; ++r) {
        for (std::uint32_t c = 0; c < N; ++c) {
            double acc = 0.0;
            for (std::uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(x[(std::size_t{r} * K) + k]) *
                       static_cast<double>(w_kn[(std::size_t{k} * N) + c]);
            }
            y[(std::size_t{r} * N) + c] = static_cast<float>(acc);
        }
    }
    return y;
}

float fp16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) >> 15) & 1U;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
    const std::uint32_t frac = static_cast<std::uint32_t>(h) & 0x3FFU;
    float mag = 0.0F;
    if (exp == 0U) {
        mag = std::ldexp(static_cast<float>(frac), -24);
    } else if (exp == 31U) {
        mag = frac == 0U ? INFINITY : NAN;
    } else {
        mag = std::ldexp(static_cast<float>(1024U + frac), static_cast<int>(exp) - 25);
    }
    return sign != 0U ? -mag : mag;
}

// Independent reference decoder: reads raw Card File bytes directly from disk and decodes [K, N] FP32
// without calling any loader/weights unpack or device readback helpers.
std::vector<float> decode_card_dense_from_file(
    const GgufSet& set, std::string_view gguf_name, std::uint32_t K, std::uint32_t N) {
    const auto st = set.find(gguf_name);
    REQUIRE(st.has_value());
    const auto* desc = set.card_metadata()->find_tensor(gguf_name);
    REQUIRE(desc != nullptr);
    REQUIRE(st->shard < set.shard_paths().size());
    const std::filesystem::path& shard_path = set.shard_paths()[st->shard];
    std::ifstream f(shard_path, std::ios::binary);
    REQUIRE(f.good());

    std::vector<std::uint8_t> raw(st->info->size);
    f.seekg(static_cast<std::streamoff>(st->info->offset));
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    REQUIRE(f.good());

    auto locate_tile = [&](std::uint32_t kt_i, std::uint32_t nt_i) -> std::pair<std::size_t, std::size_t> {
        if (desc->layout == "interleaved_tiles") {
            const std::size_t idx = (std::size_t{kt_i} * desc->nt) + nt_i;
            return {idx * desc->tile_bytes, 0U};
        }
        REQUIRE(desc->layout == "bank_local_nmajor");
        const std::uint32_t base = desc->nt / desc->banks;
        const std::uint32_t rem = desc->nt % desc->banks;
        for (std::uint32_t b = 0; b < desc->banks; ++b) {
            const std::uint32_t count = base + (b < rem ? 1U : 0U);
            const std::uint32_t off = (b * base) + std::min(b, rem);
            if (nt_i >= off && nt_i < off + count) {
                const std::uint32_t nl = nt_i - off;
                const std::size_t tile_idx = (std::size_t{nl} * desc->kt) + kt_i;
                const std::size_t bank_base = std::size_t{b} * desc->bank_stride_bytes;
                const std::size_t code_off = bank_base + (tile_idx * desc->tile_bytes);
                const std::size_t scale_off = bank_base + desc->scale_offset_bytes + (tile_idx * kQ8ScaleStripBytes);
                return {code_off, scale_off};
            }
        }
        FAIL("N-tile out of bank range");
        return {0U, 0U};
    };

    std::vector<float> out(std::size_t{K} * N, 0.0F);
    const std::uint32_t kt = (K + 31U) / 32U;
    const std::uint32_t nt = (N + 31U) / 32U;
    for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < nt; ++nt_i) {
            const auto [tile_off, scale_off] = locate_tile(kt_i, nt_i);
            const std::uint8_t* tile = raw.data() + tile_off;
            bool all_zero = true;
            for (std::uint32_t i = 0; i < desc->tile_bytes; ++i) {
                if (tile[i] != 0U) {
                    all_zero = false;
                    break;
                }
            }
            if (all_zero) {
                continue;
            }
            for (std::uint32_t kr = 0; kr < 32U && (kt_i * 32U) + kr < K; ++kr) {
                const std::uint32_t k = (kt_i * 32U) + kr;
                const std::uint32_t face_r = kr / 16U;
                const std::uint32_t r = kr % 16U;
                for (std::uint32_t nc = 0; nc < 32U && (nt_i * 32U) + nc < N; ++nc) {
                    const std::uint32_t n = (nt_i * 32U) + nc;
                    const std::uint32_t face_c = nc / 16U;
                    const std::uint32_t c = nc % 16U;
                    const std::uint32_t face = (face_r * 2U) + face_c;

                    float val = 0.0F;
                    if (st->info->type == gguf::Type::TTIOM_BFP8_B) {
                        const std::uint8_t exp = tile[(face * 16U) + r];
                        const std::uint8_t sm = tile[64U + (face * 256U) + (r * 16U) + c];
                        const std::uint8_t mag = sm & 0x7FU;
                        if (exp != 0U && mag != 0U) {
                            const float sign = (sm & 0x80U) != 0U ? -1.0F : 1.0F;
                            val = sign * std::ldexp(static_cast<float>(mag), static_cast<int>(exp) - 133);
                        }
                    } else if (st->info->type == gguf::Type::TTIOM_Q8_CODE_SCALE) {
                        const std::uint8_t exp = tile[(face * 16U) + r];
                        const std::uint8_t sm = tile[64U + (face * 256U) + (r * 16U) + c];
                        int q = (sm & 0x80U) != 0U ? -static_cast<int>(sm & 0x7FU) : static_cast<int>(sm & 0x7FU);
                        if (exp == 0U) {
                            q = 0;
                        } else if (exp == ops::kQ8CodeExponentTwo) {
                            q *= 2;
                        }
                        std::uint16_t d_bits = 0;
                        std::memcpy(&d_bits, raw.data() + scale_off + (std::size_t{nc} * 2U), sizeof(d_bits));
                        val = static_cast<float>(q) * fp16_bits_to_f32(d_bits);
                    } else if (st->info->type == gguf::Type::TTIOM_BF16_TILED) {
                        std::uint16_t bf_bits = 0;
                        std::memcpy(&bf_bits, tile + ((face * 256U) + (r * 16U) + c) * 2U, sizeof(bf_bits));
                        const std::uint32_t f_bits = static_cast<std::uint32_t>(bf_bits) << 16U;
                        val = std::bit_cast<float>(f_bits);
                    } else {
                        FAIL("unsupported Card type in decode_card_dense_from_file");
                    }
                    out[(std::size_t{k} * N) + n] = val;
                }
            }
        }
    }
    return out;
}

// Sparse full-dim synthetic Card File writer (writes only GGUF header + tiny non-zero patches; large tensor
// bodies are OS sparse zero holes so actual disk writes stay well under 1 MiB).
struct SparsePatch {
    std::uint64_t rel_offset = 0;
    std::vector<std::uint8_t> bytes;
};

struct SparseTensorSpec {
    std::string name;
    std::uint32_t type_id = 0;
    std::vector<std::uint64_t> ne;
    std::uint64_t nbytes = 0;
    std::vector<SparsePatch> patches;
};

void append_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void append_u64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void append_str(std::vector<std::uint8_t>& buf, std::string_view s) {
    append_u64(buf, s.size());
    buf.insert(
        buf.end(),
        reinterpret_cast<const std::uint8_t*>(s.data()),
        reinterpret_cast<const std::uint8_t*>(s.data() + s.size()));
}

std::filesystem::path write_sparse_full_card_file(const std::filesystem::path& path) {
    constexpr std::uint64_t kAlign = 4096;
    constexpr std::uint32_t kBanks = 8;
    constexpr std::uint32_t kLayers = 40;
    constexpr std::uint32_t kHidden = 2048;
    constexpr std::uint32_t kHcCount = 4;
    constexpr std::uint32_t kHcLowrank = 256;
    constexpr std::uint32_t kKHc = kHcCount * kHidden;  // 8192
    constexpr std::uint32_t kSharedInter = 512;
    constexpr std::uint32_t kExperts = 256;
    constexpr std::uint32_t kVocab = 248320;
    constexpr std::uint32_t kNk = 16;
    constexpr std::uint32_t kNv = 32;
    constexpr std::uint32_t kVd = 128;
    constexpr std::uint32_t kKDim = kNk * kVd;            // 2048
    constexpr std::uint32_t kVDim = kNv * kVd;            // 4096
    constexpr std::uint32_t kQkvDim = 2 * kKDim + kVDim;  // 8192
    constexpr std::uint32_t kNh = 16;
    constexpr std::uint32_t kNkv = 2;
    constexpr std::uint32_t kHd = 256;
    constexpr std::uint32_t kIxNh = 4;
    constexpr std::uint32_t kIxNkv = 1;
    constexpr std::uint32_t kIxHd = 128;

    const auto align_up = [](std::uint64_t n, std::uint64_t a) { return ((n + a - 1) / a) * a; };

    json tensors_json = json::object();
    std::vector<SparseTensorSpec> tensors;

    auto add_card_2d = [&](const std::string& name,
                           gguf::Type type,
                           std::uint32_t K,
                           std::uint32_t N,
                           bool bank_local = true) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        const std::uint32_t tile = card_tile_bytes(type);
        std::uint64_t nbytes = 0;
        if (bank_local) {
            const std::uint32_t nt_pb = (nt + kBanks - 1U) / kBanks;
            const std::uint64_t code_bytes = std::uint64_t{kt} * nt_pb * tile;
            std::uint64_t scale_off = 0;
            std::uint64_t stride = 0;
            if (type == gguf::Type::TTIOM_Q8_CODE_SCALE) {
                scale_off = align_up(code_bytes, kAlign);
                stride = scale_off + align_up(std::uint64_t{kt} * nt_pb * kQ8ScaleStripBytes, kAlign);
            } else {
                stride = align_up(code_bytes, kAlign);
            }
            nbytes = std::uint64_t{kBanks} * stride;
            tensors_json[name] = {
                {"layout", "bank_local_nmajor"},
                {"banks", kBanks},
                {"kt", kt},
                {"nt", nt},
                {"nt_per_bank", nt_pb},
                {"bank_stride_bytes", stride},
                {"tile_bytes", tile},
                {"scale_offset_bytes", scale_off},
                {"group_k_tiles", 0},
                {"cols_per_worker", 0},
                {"transforms", json::array({"transpose_kn"})},
            };
        } else {
            nbytes = std::uint64_t{kt} * nt * tile;
            tensors_json[name] = {
                {"layout", "interleaved_tiles"},
                {"banks", 1},
                {"kt", kt},
                {"nt", nt},
                {"nt_per_bank", nt},
                {"bank_stride_bytes", nbytes},
                {"tile_bytes", tile},
                {"scale_offset_bytes", 0},
                {"group_k_tiles", 0},
                {"cols_per_worker", 0},
                {"transforms", json::array({"transpose_kn"})},
            };
        }
        tensors.push_back(
            {name, static_cast<std::uint32_t>(type), {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U}, nbytes, {}});
    };

    auto add_std = [&](const std::string& name,
                       gguf::Type type,
                       std::vector<std::uint64_t> ne,
                       std::vector<SparsePatch> patches = {}) {
        std::uint64_t elems = 1;
        for (std::uint64_t d : ne) {
            elems *= d;
        }
        const std::uint64_t elem_bytes = type == gguf::Type::F32 ? 4ULL : 2ULL;
        tensors.push_back(
            {name, static_cast<std::uint32_t>(type), std::move(ne), elems * elem_bytes, std::move(patches)});
    };

    auto add_card_exp = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = K / 32U;
        const std::uint32_t nt = N / 32U;
        const std::uint32_t pages = kt * nt;
        const std::uint64_t slot_bytes = std::uint64_t{pages} * 576U;
        tensors_json[name] = {
            {"layout", "slot_pages"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", slot_bytes},
            {"tile_bytes", 576},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"experts", kExperts},
            {"pages_per_slot", pages},
            {"transforms", json::array({"slot_pages_bfp4"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
             {K, N, kExperts},
             std::uint64_t{kExperts} * slot_bytes,
             {}});
    };

    auto add_card_fused_gr_down = [&](const std::string& name, gguf::Type type, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        REQUIRE(kt % kBanks == 0U);
        const std::uint32_t kt_pb = kt / kBanks;
        const std::uint32_t tile = card_tile_bytes(type);
        const std::uint64_t code_bytes = std::uint64_t{nt} * kt_pb * tile;
        std::uint64_t scale_off = 0;
        std::uint64_t stride = 0;
        if (type == gguf::Type::TTIOM_Q8_CODE_SCALE) {
            scale_off = align_up(code_bytes, kAlign);
            stride = scale_off + align_up(std::uint64_t{nt} * kt_pb * kQ8ScaleStripBytes, kAlign);
        } else {
            stride = align_up(code_bytes, kAlign);
        }
        const std::uint64_t nbytes = std::uint64_t{kBanks} * stride;
        tensors_json[name] = {
            {"layout", "fused_gr_down"},
            {"banks", kBanks},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", stride},
            {"tile_bytes", tile},
            {"scale_offset_bytes", scale_off},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn", "scale_0.25"})},
        };
        tensors.push_back(
            {name, static_cast<std::uint32_t>(type), {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U}, nbytes, {}});
    };

    // Top tensors.
    add_std("token_embd.weight", gguf::Type::BF16, {kHidden, kVocab});
    add_card_2d("output.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kVocab, /*bank_local=*/false);
    add_std("output_hc_norm.weight", gguf::Type::F32, {kKHc});
    add_card_fused_gr_down("output_hc_down.weight", gguf::Type::TTIOM_BFP8_B, kKHc, kHcLowrank);
    add_card_2d("output_hc_up.weight", gguf::Type::TTIOM_BFP8_B, kHcLowrank, kKHc);

    // Negative ssm_a payload (-1.0f * kNv) for layer 1 (loaded by Recipe::load).
    std::vector<std::uint8_t> neg_ones(std::size_t{kNv} * sizeof(float));
    const float neg_one = -1.0F;
    for (std::uint32_t i = 0; i < kNv; ++i) {
        std::memcpy(neg_ones.data() + (std::size_t{i} * sizeof(float)), &neg_one, sizeof(float));
    }

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        for (const char* hc : {"hc_attn", "hc_ffn"}) {
            add_std(pfx + hc + "_norm.weight", gguf::Type::F32, {kKHc});
            add_card_fused_gr_down(
                pfx + hc + "_down_inject.weight", gguf::Type::TTIOM_BFP8_B, kKHc, kHcLowrank + kHcCount);
            add_card_2d(pfx + hc + "_up.weight", gguf::Type::TTIOM_BFP8_B, kHcLowrank, kKHc);
        }
        add_std(pfx + "ffn_gate_inp.weight", gguf::Type::BF16, {kHidden, kExperts});
        add_std(pfx + "ffn_gate_inp_shexp.weight", gguf::Type::F32, {kHidden});
        add_card_2d(pfx + "ffn_gate_shexp.weight", gguf::Type::TTIOM_Q8_CODE_SCALE, kHidden, kSharedInter);
        add_card_2d(pfx + "ffn_up_shexp.weight", gguf::Type::TTIOM_Q8_CODE_SCALE, kHidden, kSharedInter);
        add_card_2d(pfx + "ffn_down_shexp.weight", gguf::Type::TTIOM_Q8_CODE_SCALE, kSharedInter, kHidden);
        add_card_exp(pfx + "ffn_gate_exps.weight", kHidden, kSharedInter);
        add_card_exp(pfx + "ffn_up_exps.weight", kHidden, kSharedInter);
        add_card_exp(pfx + "ffn_down_exps.weight", kSharedInter, kHidden);

        const bool is_qsa = (l % 4U) == 3U;
        if (!is_qsa) {
            add_card_2d(pfx + "attn_qkv.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kQkvDim);
            add_card_2d(pfx + "attn_gate.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kVDim);
            add_card_2d(pfx + "ssm_conv1d.weight", gguf::Type::TTIOM_BF16_TILED, 4, kQkvDim, /*bank_local=*/false);
            add_std(pfx + "ssm_dt.bias", gguf::Type::F32, {kNv});
            add_std(
                pfx + "ssm_a",
                gguf::Type::F32,
                {kNv},
                l == 1U ? std::vector<SparsePatch>{{0U, neg_ones}} : std::vector<SparsePatch>{});
            add_card_2d(pfx + "ssm_beta.weight", gguf::Type::TTIOM_BF16_TILED, kHidden, kNv, /*bank_local=*/false);
            add_card_2d(pfx + "ssm_alpha.weight", gguf::Type::TTIOM_BF16_TILED, kHidden, kNv, /*bank_local=*/false);
            add_std(pfx + "ssm_norm.weight", gguf::Type::F32, {kVd});
            add_card_2d(pfx + "ssm_out.weight", gguf::Type::TTIOM_BFP8_B, kVDim, kHidden);
            if (l == 1U) {
                // Populate 2 non-zero BFP8_b tiles per bank (16 tiles = 17 KiB total) to verify bank_local_nmajor
                // WIDTH_SHARDED straight-copy + ops::dense_stream across all 8 DRAM banks.
                const std::uint32_t out_kt = kVDim / 32U;
                const std::uint32_t out_nt_pb = (kHidden / 32U) / kBanks;
                const std::uint64_t out_stride = align_up(std::uint64_t{out_kt} * out_nt_pb * 1088U, kAlign);
                for (std::uint32_t b = 0; b < kBanks; ++b) {
                    for (std::uint32_t nl : {0U, 3U}) {
                        const std::uint32_t kt_i = (b * 7U + nl * 5U) % out_kt;
                        std::vector<std::uint8_t> tile(1088, 0U);
                        for (std::uint32_t e = 0; e < 64U; ++e) {
                            tile[e] = static_cast<std::uint8_t>(124U + ((b + nl + e) % 4U));
                        }
                        for (std::uint32_t m = 0; m < 1024U; ++m) {
                            const std::uint8_t sign = ((b + m) & 1U) != 0U ? 0x80U : 0U;
                            const std::uint8_t mag = static_cast<std::uint8_t>(16U + ((b * 13U + nl * 7U + m) % 48U));
                            tile[64U + m] = static_cast<std::uint8_t>(sign | mag);
                        }
                        const std::uint64_t off =
                            (std::uint64_t{b} * out_stride) + ((std::uint64_t{nl} * out_kt + kt_i) * 1088U);
                        tensors.back().patches.push_back({off, std::move(tile)});
                    }
                }
            }
        } else {
            add_card_2d(pfx + "attn_q.weight", gguf::Type::TTIOM_BFP8_B, kHidden, 2U * kNh * kHd);
            add_card_2d(pfx + "attn_k.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kNkv * kHd);
            add_card_2d(pfx + "attn_v.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kNkv * kHd);
            add_card_2d(pfx + "attn_output.weight", gguf::Type::TTIOM_BFP8_B, kNh * kHd, kHidden);
            add_std(pfx + "attn_q_norm.weight", gguf::Type::F32, {kHd});
            add_std(pfx + "attn_k_norm.weight", gguf::Type::F32, {kHd});
            add_card_2d(
                pfx + "indexer.index_qk_proj.weight", gguf::Type::TTIOM_BFP8_B, kHidden, (kIxNh + kIxNkv) * kIxHd);
            add_std(pfx + "indexer.q_norm.weight", gguf::Type::F32, {kIxHd});
            add_std(pfx + "indexer.k_norm.weight", gguf::Type::F32, {kIxHd});
        }
        if (l == 1U) {
            add_card_2d(pfx + "ple_kv.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kKHc + kHidden, /*bank_local=*/false);
            add_std(pfx + "ple_norm_key.weight", gguf::Type::F32, {kKHc});
            add_std(pfx + "ple_norm_query.weight", gguf::Type::F32, {kKHc});
            add_std(pfx + "ple_norm_conv.weight", gguf::Type::F32, {kKHc});
            add_card_2d(pfx + "ple_conv1d.weight", gguf::Type::TTIOM_BF16_TILED, 4, kKHc, /*bank_local=*/false);
        }
    }

    const json profile_json = {
        {"profile_name", "C3-GPTQ-v1"},
        {"cli_profile", "c3-gptq"},
        {"dense_dtype", "bfp8_b"},
        {"expert_dtype", "bfp4_b"},
        {"shared_expert_dtype", "q8_code"},
        {"kv_dtype", "bfp8_b"},
        {"index_dtype", "bfp8_b"},
        {"fp32_parts", json::array({"hc", "gdn_state", "qsa_softmax", "router"})},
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
        {"dram_banks", kBanks},
        {"worker_grid", json::array({11, 10})},
        {"harvesting", "p150a_11x10"},
        {"page_alignment", kAlign},
    };
    const json source_json = {
        {"source_file", "synthetic_full"},
        {"source_format", "hf_bf16"},
        {"source_sha256", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
        {"converter_commit", "test"},
        {"gptq", {{"enabled", false}}},
    };

    std::vector<std::uint8_t> hdr;
    hdr.reserve(1 << 18);
    auto kv_str = [&](std::string_view k, std::string_view v) {
        append_str(hdr, k);
        append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::STRING));
        append_str(hdr, v);
    };
    auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
        append_str(hdr, k);
        append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::UINT32));
        append_u32(hdr, v);
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        append_str(hdr, k);
        append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::FLOAT32));
        append_u32(hdr, std::bit_cast<std::uint32_t>(v));
    };

    // Magic, version 3, tensor_count, kv_count (patched below).
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    append_u32(hdr, 3U);
    append_u64(hdr, tensors.size());
    const std::size_t kv_count_pos = hdr.size();
    append_u64(hdr, 0U);

    std::uint64_t kv_count = 0;
    auto count_str = [&](std::string_view k, std::string_view v) {
        kv_str(k, v);
        ++kv_count;
    };
    auto count_u32 = [&](std::string_view k, std::uint32_t v) {
        kv_u32(k, v);
        ++kv_count;
    };
    auto count_f32 = [&](std::string_view k, float v) {
        kv_f32(k, v);
        ++kv_count;
    };

    count_str("general.architecture", "qwen4exp");
    count_u32("general.alignment", static_cast<std::uint32_t>(kAlign));
    count_u32("qwen4exp.embedding_length", kHidden);
    count_u32("qwen4exp.hyper_connection.count", kHcCount);
    count_u32("qwen4exp.hyper_connection.low_rank", kHcLowrank);
    count_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6F);
    count_u32("qwen4exp.vocab_size", kVocab);
    count_u32("qwen4exp.block_count", kLayers);
    count_u32("qwen4exp.full_attention_interval", 4);
    count_u32("qwen4exp.ssm.group_count", kNk);
    count_u32("qwen4exp.ssm.time_step_rank", kNv);
    count_u32("qwen4exp.ssm.state_size", kVd);
    count_u32("qwen4exp.ssm.inner_size", kVDim);
    count_u32("qwen4exp.ssm.conv_kernel", 4);
    count_u32("qwen4exp.attention.head_count", kNh);
    count_u32("qwen4exp.attention.head_count_kv", kNkv);
    count_u32("qwen4exp.attention.key_length", kHd);
    count_f32("qwen4exp.rope.freq_base", 10000000.0F);
    count_u32("qwen4exp.rope.dimension_count", 64);
    count_u32("qwen4exp.attention.indexer.head_count", kIxNh);
    count_u32("qwen4exp.attention.indexer.key_length", kIxHd);
    // qwen4exp.attention.compress_ratios (INT32 array of kLayers: 4 on QSA layers, 0 on GDN)
    append_str(hdr, "qwen4exp.attention.compress_ratios");
    append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::ARRAY));
    append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::INT32));
    append_u64(hdr, kLayers);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        append_u32(hdr, (l % 4U) == 3U ? 4U : 0U);
    }
    ++kv_count;
    count_u32("qwen4exp.attention.indexer.top_k", 2048);
    count_u32("qwen4exp.expert_count", kExperts);
    count_u32("qwen4exp.expert_used_count", 8);
    count_u32("qwen4exp.expert_feed_forward_length", kSharedInter);
    count_u32("qwen4exp.expert_shared_feed_forward_length", kSharedInter);
    // qwen4exp.ple.layers = [1] (INT32 array)
    append_str(hdr, "qwen4exp.ple.layers");
    append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::ARRAY));
    append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::INT32));
    append_u64(hdr, 1U);
    append_u32(hdr, 1U);
    ++kv_count;
    count_u32("qwen4exp.embedding_length_per_layer_input", 128);
    count_u32("qwen4exp.ple.conv_kernel", 4);
    count_u32("qwen4exp.ple.ngram_size", 3);
    count_u32("qwen4exp.ple.heads_per_ngram", 8);
    count_u32("qwen4exp.ple.eos_token_id", 248044);
    // Card metadata keys
    count_u32("ttiom.card.layout_version", 2);
    count_str("ttiom.card.profile", profile_json.dump());
    count_str("ttiom.card.device", device_json.dump());
    count_str("ttiom.card.source", source_json.dump());
    count_str("ttiom.card.tensors", tensors_json.dump());

    std::memcpy(hdr.data() + kv_count_pos, &kv_count, sizeof(kv_count));

    std::uint64_t rel_off = 0;
    std::vector<std::uint64_t> rel_offsets;
    rel_offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        rel_offsets.push_back(rel_off);
        append_str(hdr, t.name);
        append_u32(hdr, static_cast<std::uint32_t>(t.ne.size()));
        for (const std::uint64_t d : t.ne) {
            append_u64(hdr, d);
        }
        append_u32(hdr, t.type_id);
        append_u64(hdr, rel_off);
        rel_off += align_up(t.nbytes, kAlign);
    }

    const std::uint64_t data_base = align_up(hdr.size(), kAlign);
    const std::uint64_t total_size = data_base + rel_off;

    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    REQUIRE(fd >= 0);
    const ssize_t nw = ::pwrite(fd, hdr.data(), hdr.size(), 0);
    REQUIRE(nw == static_cast<ssize_t>(hdr.size()));
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        for (const auto& patch : tensors[i].patches) {
            const ssize_t pw = ::pwrite(
                fd,
                patch.bytes.data(),
                patch.bytes.size(),
                static_cast<off_t>(data_base + rel_offsets[i] + patch.rel_offset));
            REQUIRE(pw == static_cast<ssize_t>(patch.bytes.size()));
        }
    }
    REQUIRE(::ftruncate(fd, static_cast<off_t>(total_size)) == 0);
    ::close(fd);
    return path;
}

std::vector<std::byte> make_synthetic_q8_0(std::uint32_t K, std::uint32_t N, std::uint32_t seed) {
    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> out(std::size_t{N} * kt * ops::kQ8BlockBytes, std::byte{0});
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t kb = 0; kb < kt; ++kb) {
            std::byte* blk = out.data() + ((std::size_t{n} * kt + kb) * ops::kQ8BlockBytes);
            const float scale = 0.03125F * static_cast<float>(((seed + n * 3U + kb * 5U) % 15U) + 1U);
            const std::uint16_t d_bits = ops::q8_narrow_binary16_rne(scale);
            std::memcpy(blk, &d_bits, sizeof(d_bits));
            for (std::uint32_t i = 0; i < 32U; ++i) {
                const int raw = static_cast<int>((seed * 11U + n * 7U + kb * 13U + i * 5U) % 199U) - 99;
                blk[2U + i] = static_cast<std::byte>(static_cast<std::int8_t>(raw));
            }
        }
    }
    return out;
}

// Compact (< 1 MiB) synthetic v2 GGUF-sourced Card File mixing TTIOM_Q8_CODE_SCALE across wired bulk
// (gr_hc fused_gr_down + bank_local, GDN, QSA), unwired (gdn_ab, qsa_indexer), and chunked lm_head
// under bulk_dense=HiFi2, lm_head=LoFi.
std::filesystem::path write_mini_gguf_q8_card_file(const std::filesystem::path& path) {
    constexpr std::uint64_t kAlign = 4096;
    constexpr std::uint32_t kBanks = 8;
    constexpr std::uint32_t kHidden = 64;
    constexpr std::uint32_t kHcCount = 4;
    constexpr std::uint32_t kHcLowrank = 32;
    constexpr std::uint32_t kKHc = kHidden * kHcCount;  // 256 (kt=8, divisible by kBanks=8 for fused_gr_down)
    constexpr std::uint32_t kVocab = 3200;              // 100 tiles -> 7 chunks of 16 tiles (512 cols)
    constexpr std::uint32_t kExperts = 4;
    constexpr std::uint32_t kSharedInter = 32;
    constexpr std::uint32_t kNk = 2;
    constexpr std::uint32_t kNv = 4;
    constexpr std::uint32_t kKd = 16;
    constexpr std::uint32_t kVd = 16;
    constexpr std::uint32_t kKDim = kNk * kKd;
    constexpr std::uint32_t kVDim = kNv * kVd;
    constexpr std::uint32_t kQkvDim = 2 * kKDim + kVDim;
    constexpr std::uint32_t kNh = 2;
    constexpr std::uint32_t kNkv = 1;
    constexpr std::uint32_t kHd = 32;
    constexpr std::uint32_t kIxNh = 2;
    constexpr std::uint32_t kIxNkv = 1;
    constexpr std::uint32_t kIxHd = 32;

    const auto align_up = [](std::uint64_t n, std::uint64_t a) { return ((n + a - 1U) / a) * a; };

    struct Entry {
        std::string name;
        std::uint32_t type_id = 0;
        std::vector<std::uint64_t> ne;
        std::vector<std::byte> payload;
    };
    json tensors_json = json::object();
    std::vector<Entry> tensors;

    auto add_q8_card = [&](const std::string& name, std::uint32_t K, std::uint32_t N, std::uint32_t seed) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        const std::uint32_t nt_pb = (nt + kBanks - 1U) / kBanks;
        const std::uint64_t code_bytes_pb = std::uint64_t{kt} * nt_pb * ops::kQ8CodeTileBytes;
        const std::uint64_t scale_off = align_up(code_bytes_pb, kAlign);
        const std::uint64_t scale_bytes_pb = std::uint64_t{kt} * nt_pb * ops::kQ8ScaleStripBytes;
        const std::uint64_t stride = scale_off + align_up(scale_bytes_pb, kAlign);
        std::vector<std::byte> payload(std::size_t{kBanks} * stride, std::byte{0});

        if (seed != 0U) {
            const std::vector<std::byte> raw_q8 = make_synthetic_q8_0(K, N, seed);
            const std::uint32_t n_pad = nt * 32U;
            std::vector<std::byte> padded_q8(std::size_t{n_pad} * kt * ops::kQ8BlockBytes, std::byte{0});
            std::memcpy(padded_q8.data(), raw_q8.data(), raw_q8.size());
            const auto geom = ops::q8_code_geometry(kt * 32U, n_pad, kBanks);
            std::vector<std::byte> packed_code(geom.padded_code_bytes, std::byte{0});
            std::vector<std::byte> packed_scale(geom.padded_scale_bytes, std::byte{0});
            const auto err = ops::pack_q8_0_bank_local(padded_q8, kt * 32U, n_pad, kBanks, packed_code, packed_scale);
            REQUIRE_FALSE(err.has_value());
            const std::size_t code_row = std::size_t{kt} * ops::kQ8CodeTileBytes;
            const std::size_t scale_row = std::size_t{kt} * ops::kQ8ScaleStripBytes;
            for (std::uint32_t b = 0; b < kBanks; ++b) {
                for (std::uint32_t nl = 0; nl < nt_pb; ++nl) {
                    const std::size_t src_idx = (std::size_t{nl} * kBanks) + b;
                    std::memcpy(
                        payload.data() + (std::size_t{b} * stride) + (std::size_t{nl} * code_row),
                        packed_code.data() + (src_idx * code_row),
                        code_row);
                    std::memcpy(
                        payload.data() + (std::size_t{b} * stride) + scale_off + (std::size_t{nl} * scale_row),
                        packed_scale.data() + (src_idx * scale_row),
                        scale_row);
                }
            }
        }

        tensors_json[name] = {
            {"layout", "bank_local_nmajor"},
            {"banks", kBanks},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt_pb},
            {"bank_stride_bytes", stride},
            {"tile_bytes", ops::kQ8CodeTileBytes},
            {"scale_offset_bytes", scale_off},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(gguf::Type::TTIOM_Q8_CODE_SCALE),
             {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
             std::move(payload)});
    };

    auto add_q8_fused_gr_down = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        REQUIRE(kt % kBanks == 0U);
        const std::uint32_t kt_pb = kt / kBanks;
        const std::uint64_t code_bytes_pb = std::uint64_t{nt} * kt_pb * ops::kQ8CodeTileBytes;
        const std::uint64_t scale_off = align_up(code_bytes_pb, kAlign);
        const std::uint64_t scale_bytes_pb = std::uint64_t{nt} * kt_pb * ops::kQ8ScaleStripBytes;
        const std::uint64_t stride = scale_off + align_up(scale_bytes_pb, kAlign);
        tensors_json[name] = {
            {"layout", "fused_gr_down"},
            {"banks", kBanks},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", stride},
            {"tile_bytes", ops::kQ8CodeTileBytes},
            {"scale_offset_bytes", scale_off},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(gguf::Type::TTIOM_Q8_CODE_SCALE),
             {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
             std::vector<std::byte>(std::size_t{kBanks} * stride, std::byte{0})});
    };

    auto add_std = [&](const std::string& name, gguf::Type type, std::vector<std::uint64_t> ne, float fill = 0.0F) {
        std::uint64_t elems = 1;
        for (std::uint64_t d : ne) {
            elems *= d;
        }
        const std::size_t eb = type == gguf::Type::F32 ? 4U : 2U;
        std::vector<std::byte> payload(elems * eb, std::byte{0});
        if (type == gguf::Type::F32 && fill != 0.0F) {
            for (std::uint64_t i = 0; i < elems; ++i) {
                std::memcpy(payload.data() + (i * 4U), &fill, 4U);
            }
        }
        tensors.push_back({name, static_cast<std::uint32_t>(type), std::move(ne), std::move(payload)});
    };

    auto add_bf16_card = [&](const std::string& name, std::uint32_t K, std::uint32_t N, std::uint32_t seed = 0U) {
        const std::uint32_t kt = (K + 31U) / 32U;
        const std::uint32_t nt = (N + 31U) / 32U;
        const std::uint64_t nbytes = std::uint64_t{kt} * nt * 2048U;
        std::vector<std::byte> payload(nbytes, std::byte{0});
        if (seed != 0U) {
            const std::size_t elems = static_cast<std::size_t>(nbytes / 2U);
            for (std::size_t i = 0; i < elems; ++i) {
                const float v = std::sin(static_cast<float>(i + 1U) * 0.031F + static_cast<float>(seed)) * 0.25F;
                const std::uint16_t bits = std::bit_cast<std::uint16_t>(bfloat16(v));
                std::memcpy(payload.data() + (i * 2U), &bits, sizeof(bits));
            }
        }
        tensors_json[name] = {
            {"layout", "interleaved_tiles"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", nbytes},
            {"tile_bytes", 2048},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"transforms", json::array({"transpose_kn"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(gguf::Type::TTIOM_BF16_TILED),
             {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
             std::move(payload)});
    };

    auto add_card_exp = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
        const std::uint32_t kt = K / 32U;
        const std::uint32_t nt = N / 32U;
        const std::uint32_t pages = kt * nt;
        const std::uint64_t slot_bytes = std::uint64_t{pages} * 576U;
        tensors_json[name] = {
            {"layout", "slot_pages"},
            {"banks", 1},
            {"kt", kt},
            {"nt", nt},
            {"nt_per_bank", nt},
            {"bank_stride_bytes", slot_bytes},
            {"tile_bytes", 576},
            {"scale_offset_bytes", 0},
            {"group_k_tiles", 0},
            {"cols_per_worker", 0},
            {"experts", kExperts},
            {"pages_per_slot", pages},
            {"transforms", json::array({"slot_pages_bfp4"})},
        };
        tensors.push_back(
            {name,
             static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
             {K, N, kExperts},
             std::vector<std::byte>(std::size_t{kExperts} * slot_bytes, std::byte{0})});
    };

    add_std("token_embd.weight", gguf::Type::BF16, {kHidden, kVocab});
    add_q8_card("output.weight", kHidden, kVocab, /*seed=*/11U);
    add_std("output_hc_norm.weight", gguf::Type::F32, {kKHc}, 1.0F);
    add_q8_fused_gr_down("output_hc_down.weight", kKHc, kHcLowrank);
    add_q8_card("output_hc_up.weight", kHcLowrank, kKHc, 0U);

    for (std::uint32_t l = 0; l < 2U; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        for (const char* hc : {"hc_attn", "hc_ffn"}) {
            const bool is_attn = std::string_view(hc) == "hc_attn";
            const std::uint32_t up_seed = (l == 0U && is_attn) ? 1U : 0U;
            add_std(pfx + hc + "_norm.weight", gguf::Type::F32, {kKHc}, 1.0F);
            add_q8_fused_gr_down(pfx + hc + "_down_inject.weight", kKHc, kHcLowrank + kHcCount);
            add_q8_card(pfx + hc + "_up.weight", kHcLowrank, kKHc, up_seed);
        }
        add_std(pfx + "ffn_gate_inp.weight", gguf::Type::BF16, {kHidden, kExperts});
        add_std(pfx + "ffn_gate_inp_shexp.weight", gguf::Type::F32, {kHidden}, 1.0F);
        add_q8_card(pfx + "ffn_gate_shexp.weight", kHidden, kSharedInter, 0U);
        add_q8_card(pfx + "ffn_up_shexp.weight", kHidden, kSharedInter, 0U);
        add_q8_card(pfx + "ffn_down_shexp.weight", kSharedInter, kHidden, 0U);
        add_card_exp(pfx + "ffn_gate_exps.weight", kHidden, kSharedInter);
        add_card_exp(pfx + "ffn_up_exps.weight", kHidden, kSharedInter);
        add_card_exp(pfx + "ffn_down_exps.weight", kSharedInter, kHidden);

        if (l == 0U) {
            add_q8_card(pfx + "attn_qkv.weight", kHidden, kQkvDim, /*seed=*/2U);
            add_q8_card(pfx + "attn_gate.weight", kHidden, kVDim, 0U);
            add_bf16_card(pfx + "ssm_conv1d.weight", 4, kQkvDim);
            add_std(pfx + "ssm_dt.bias", gguf::Type::F32, {kNv}, 0.0F);
            add_std(pfx + "ssm_a", gguf::Type::F32, {kNv}, -1.0F);
            add_q8_card(pfx + "ssm_beta.weight", kHidden, kNv, /*seed=*/3U);
            add_q8_card(pfx + "ssm_alpha.weight", kHidden, kNv, /*seed=*/4U);
            add_std(pfx + "ssm_norm.weight", gguf::Type::F32, {kVd}, 1.0F);
            add_q8_card(pfx + "ssm_out.weight", kVDim, kHidden, 0U);
        } else {
            add_q8_card(pfx + "attn_q.weight", kHidden, 2U * kNh * kHd, /*seed=*/5U);
            add_q8_card(pfx + "attn_k.weight", kHidden, kNkv * kHd, 0U);
            add_q8_card(pfx + "attn_v.weight", kHidden, kNkv * kHd, 0U);
            add_q8_card(pfx + "attn_output.weight", kNh * kHd, kHidden, 0U);
            add_std(pfx + "attn_q_norm.weight", gguf::Type::F32, {kHd}, 1.0F);
            add_std(pfx + "attn_k_norm.weight", gguf::Type::F32, {kHd}, 1.0F);
            add_q8_card(pfx + "indexer.index_qk_proj.weight", kHidden, (kIxNh + kIxNkv) * kIxHd, /*seed=*/6U);
            add_std(pfx + "indexer.q_norm.weight", gguf::Type::F32, {kIxHd}, 1.0F);
            add_std(pfx + "indexer.k_norm.weight", gguf::Type::F32, {kIxHd}, 1.0F);
        }
    }

    const json profile_json = {
        {"profile_name", "GGUF-Q8-Device-Test"},
        {"cli_profile", "gguf-q8"},
        {"dense_dtype", "bfp8_b"},
        {"expert_dtype", "bfp4_b"},
        {"shared_expert_dtype", "q8_code"},
        {"kv_dtype", "bfp8_b"},
        {"index_dtype", "bfp8_b"},
        {"fp32_parts", json::array({"hc", "gdn_state", "qsa_softmax", "router"})},
        {"fidelity",
         {{"bulk_dense", "HiFi2"},
          {"shared_expert", "HiFi4"},
          {"small_dense", "HiFi4"},
          {"lm_head", "LoFi"},
          {"routed_experts", "LoFi"}}},
        {"overrides", json::object()},
        {"profile_sha256", "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"},
    };
    const json device_json = {
        {"arch", "blackhole"},
        {"dram_banks", kBanks},
        {"worker_grid", json::array({11, 10})},
        {"harvesting", "p150a_11x10"},
        {"page_alignment", kAlign},
    };
    const json source_json = {
        {"source_file", "synthetic_gguf_q8_device"},
        {"source_format", "gguf"},
        {"source_sha256", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
        {"converter_commit", "test"},
        {"gptq", {{"enabled", false}}},
    };

    std::vector<std::uint8_t> out;
    out.reserve(1 << 20);
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_u32(out, 3U);
    append_u64(out, tensors.size());
    const std::size_t kv_pos = out.size();
    append_u64(out, 0U);

    std::uint64_t kv_count = 0;
    auto kv_str = [&](std::string_view k, std::string_view v) {
        append_str(out, k);
        append_u32(out, static_cast<std::uint32_t>(gguf::ValueType::STRING));
        append_str(out, v);
        ++kv_count;
    };
    auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
        append_str(out, k);
        append_u32(out, static_cast<std::uint32_t>(gguf::ValueType::UINT32));
        append_u32(out, v);
        ++kv_count;
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        append_str(out, k);
        append_u32(out, static_cast<std::uint32_t>(gguf::ValueType::FLOAT32));
        append_u32(out, std::bit_cast<std::uint32_t>(v));
        ++kv_count;
    };

    kv_str("general.architecture", "qwen4exp");
    kv_u32("general.alignment", static_cast<std::uint32_t>(kAlign));
    kv_u32("qwen4exp.embedding_length", kHidden);
    kv_u32("qwen4exp.hyper_connection.count", kHcCount);
    kv_u32("qwen4exp.hyper_connection.low_rank", kHcLowrank);
    kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6F);
    kv_u32("qwen4exp.vocab_size", kVocab);
    kv_u32("qwen4exp.block_count", 2U);
    kv_u32("qwen4exp.full_attention_interval", 2U);
    kv_u32("qwen4exp.ssm.group_count", kNk);
    kv_u32("qwen4exp.ssm.time_step_rank", kNv);
    kv_u32("qwen4exp.ssm.state_size", kVd);
    kv_u32("qwen4exp.ssm.inner_size", kVDim);
    kv_u32("qwen4exp.ssm.conv_kernel", 4U);
    kv_u32("qwen4exp.attention.head_count", kNh);
    kv_u32("qwen4exp.attention.head_count_kv", kNkv);
    kv_u32("qwen4exp.attention.key_length", kHd);
    kv_f32("qwen4exp.rope.freq_base", 10000000.0F);
    kv_u32("qwen4exp.rope.dimension_count", 8U);
    kv_u32("qwen4exp.attention.indexer.head_count", kIxNh);
    kv_u32("qwen4exp.attention.indexer.key_length", kIxHd);
    append_str(out, "qwen4exp.attention.compress_ratios");
    append_u32(out, static_cast<std::uint32_t>(gguf::ValueType::ARRAY));
    append_u32(out, static_cast<std::uint32_t>(gguf::ValueType::INT32));
    append_u64(out, 2U);
    append_u32(out, 0U);
    append_u32(out, 4U);
    ++kv_count;
    kv_u32("qwen4exp.attention.indexer.top_k", 32U);
    kv_u32("qwen4exp.expert_count", kExperts);
    kv_u32("qwen4exp.expert_used_count", 2U);
    kv_u32("qwen4exp.expert_feed_forward_length", kSharedInter);
    kv_u32("qwen4exp.expert_shared_feed_forward_length", kSharedInter);
    kv_u32("ttiom.card.layout_version", 2U);
    kv_str("ttiom.card.profile", profile_json.dump());
    kv_str("ttiom.card.device", device_json.dump());
    kv_str("ttiom.card.source", source_json.dump());
    kv_str("ttiom.card.tensors", tensors_json.dump());

    std::memcpy(out.data() + kv_pos, &kv_count, sizeof(kv_count));

    std::uint64_t rel_off = 0;
    for (const auto& t : tensors) {
        append_str(out, t.name);
        append_u32(out, static_cast<std::uint32_t>(t.ne.size()));
        for (const std::uint64_t d : t.ne) {
            append_u64(out, d);
        }
        append_u32(out, t.type_id);
        append_u64(out, rel_off);
        rel_off += align_up(t.payload.size(), kAlign);
    }

    out.resize(align_up(out.size(), kAlign), 0U);
    for (const auto& t : tensors) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(t.payload.data());
        out.insert(out.end(), p, p + t.payload.size());
        out.resize(align_up(out.size(), kAlign), 0U);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    REQUIRE(f.good());
    return path;
}

}  // namespace

TEST_SUITE("card_dense") {
    TEST_CASE("card dense: straight-copy upload, bank_local_nmajor WIDTH_SHARDED, and independent matmul parity") {
        const GgufSet set(loader_fixture(card_fixture_rel("bfp4_single")));
        REQUIRE(set.is_card_file());
        REQUIRE_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "test"));

        ttnn::MeshDevice& dev = test::dense::device();

        Qwen4Args args = Qwen4Args::from_gguf(set);
        // MiniShape sets ple_embed_dim == hidden_size (64), whereas Qwen4Args::from_gguf derives 2048 from engram_dim.
        args.ple_embed_dim = args.hidden_size;

        GgufPlanOptions opts{};
        opts.gr_fused = true;
        opts.qsa_fused = true;
        opts.engram_fused = true;
        opts.policy.stream = true;
        opts.dense_stream_device = ops::dense_stream_device_info(dev);

        const dense::GgufUploadPlan plan = qwen4_gguf_plan(set, args, /*engram=*/true, opts);
        REQUIRE(set.drafter_layer().has_value());
        const dense::GgufUploadPlan drafter_plan = qwen4_drafter_plan(set, args, *set.drafter_layer(), opts);

        const auto find_plan = [&](const dense::GgufUploadPlan& p, std::string_view name) -> const dense::MatrixPlan& {
            for (const auto& spec : p.tensors) {
                if (spec.internal_name == name) {
                    return spec.plan;
                }
            }
            FAIL("missing tensor in upload plan: " << name);
            return p.tensors[0].plan;
        };

        // Check Card Profile per-family fidelities and dtypes in the upload plan.
        const auto& bulk = find_plan(plan, "layers.0.linear_attn.in_proj_qkv.weight");
        CHECK(bulk.logical == dense::LogicalFormat::Bfp8B);
        CHECK(bulk.fidelity == dense::Fidelity::HiFi2);

        const auto& hc_di = find_plan(plan, "layers.0.attn_hyper_connection.down_inject.weight");
        CHECK(hc_di.logical == dense::LogicalFormat::Bfp8B);
        CHECK(hc_di.fidelity == dense::Fidelity::HiFi2);
        CHECK(hc_di.layout.kind == dense::LayoutKind::FusedGrDown);

        const auto& ple_kv = find_plan(plan, "layers.1.ple.kv_proj.weight");
        CHECK(ple_kv.logical == dense::LogicalFormat::Bfp8B);
        CHECK(ple_kv.fidelity == dense::Fidelity::HiFi2);
        CHECK(ple_kv.layout.kind == dense::LayoutKind::Interleaved);

        const auto& head = find_plan(plan, "lm_head.weight");
        CHECK(head.logical == dense::LogicalFormat::Bfp8B);
        CHECK(head.fidelity == dense::Fidelity::LoFi);

        const auto& shared = find_plan(plan, "layers.0.mlp.shared_expert.gate_proj.weight");
        CHECK(shared.logical == dense::LogicalFormat::Q8Code);
        CHECK(shared.fidelity == dense::Fidelity::HiFi4);
        CHECK(shared.layout.kind == dense::LayoutKind::BankOrder);

        const auto& small_d = find_plan(plan, "layers.0.linear_attn.in_proj_a.weight");
        CHECK(small_d.logical == dense::LogicalFormat::Bf16);
        CHECK(small_d.fidelity == dense::Fidelity::HiFi4);

        const auto& mtp_emb = find_plan(drafter_plan, "mtp.fc_embedding.weight");
        CHECK(mtp_emb.logical == dense::LogicalFormat::Bfp8B);
        CHECK(mtp_emb.fidelity == dense::Fidelity::HiFi2);

        // Upload to Blackhole via dense::Weights (zero-repack straight copy) and run device matmuls.
        const auto sharded = dram_sharded_table_for(
            ttnn::DataType::BFLOAT16,
            /*gr_fused=*/true,
            /*gdn_proj=*/true,
            /*qsa_fused=*/true,
            /*shared_expert_bank_order=*/false);
        dense::GgufUploadPlan upload_plan;
        upload_plan.top = {"lm_head.weight"};
        for (const auto& spec : plan.tensors) {
            const std::string_view n = spec.internal_name;
            if (n == "lm_head.weight" || n == "layers.0.attn_hyper_connection.hc_norm.weight" ||
                n == "layers.0.attn_hyper_connection.down_inject.weight" ||
                n == "layers.0.attn_hyper_connection.input_mix_weight_up.weight" || n == "layers.0.mlp.gate.weight" ||
                n == "layers.0.mlp.shared_expert.gate_proj.weight" || n == "layers.0.linear_attn.in_proj_a.weight" ||
                n == "layers.1.ple.kv_proj.weight") {
                upload_plan.tensors.push_back(spec);
            }
        }

        const std::vector<int> layers{0, 1};
        const dense::Weights weights(dev, set, sharded, upload_plan, layers, /*top=*/true);
        CHECK(weights.has_layer(0));
        CHECK(weights.has_layer(1));
        CHECK(weights.has_top());
        CHECK(!weights.top_chunks("lm_head.weight").empty());

        // 1. TTIOM_BFP8_B interleaved dense tensor (ple.kv_proj) device matmul vs independent file decode.
        {
            const ttnn::Tensor& w = weights.at(1, "ple.kv_proj.weight");
            CHECK(w.dtype() == ttnn::DataType::BFLOAT8_B);
            const std::uint32_t K = w.logical_shape()[-2];
            const std::uint32_t N = w.logical_shape()[-1];
            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::sin(static_cast<float>(i + 1) * 0.07F) * 0.5F;
            }
            const ttnn::Tensor x = make_device_bf16(dev, x_vals, 32U, K);
            const ttnn::Tensor y = ttnn::matmul(x, w);
            const std::vector<float> y_dev = to_f32_vec(y);
            const std::vector<float> w_ref = decode_card_dense_from_file(set, "blk.1.ple_kv.weight", K, N);
            const std::vector<float> y_ref = host_matmul(x_vals, w_ref, 32U, K, N);
            const double err = rel_l2(y_dev, y_ref);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        }

        // 3. TTIOM_Q8_CODE_SCALE shared_expert WIDTH_SHARDED DRAM + ops::q8_code_matmul vs independent file decode.
        {
            const ttnn::Tensor& w_code = weights.at(0, "mlp.shared_expert.gate_proj.weight");
            const ttnn::Tensor& w_scale = weights.scale_at(0, "mlp.shared_expert.gate_proj.weight");
            const auto& sp = weights.plan("layers.0.mlp.shared_expert.gate_proj.weight");
            CHECK(w_code.dtype() == ttnn::DataType::BFLOAT8_B);
            CHECK(w_scale.dtype() == ttnn::DataType::UINT16);
            const std::uint32_t K = sp.rows;
            const std::uint32_t N = sp.cols;
            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::cos(static_cast<float>(i + 1) * 0.11F) * 0.5F;
            }
            const tt::tt_metal::TensorSpec x_fp32_spec(
                ttnn::Shape({1, 1, 32, K}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            const ttnn::Tensor x =
                ttnn::typecast(ttnn::Tensor::from_vector(x_vals, x_fp32_spec, &dev), ttnn::DataType::BFLOAT16);
            ttnn::Tensor y =
                ttnn::zeros(ttnn::Shape({1, 1, 32, N}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ops::Q8CodeMatmulConfig cfg;
            cfg.m_live = 32U;
            ops::q8_code_matmul(x, w_code, w_scale, y, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> y_dev = y.to_vector<float>();
            REQUIRE(y_dev.size() == std::size_t{32U} * N);

            const std::vector<float> w_ref = decode_card_dense_from_file(set, "blk.0.ffn_gate_shexp.weight", K, N);
            const std::vector<float> y_ref = host_matmul(x_vals, w_ref, 32U, K, N);
            const double err = rel_l2(y_dev, y_ref);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        }

        // 4. TTIOM_BF16_TILED small dense tensor device matmul vs independent file decode.
        {
            const ttnn::Tensor& w = weights.at(0, "linear_attn.in_proj_a.weight");
            CHECK(w.dtype() == ttnn::DataType::BFLOAT16);
            const std::uint32_t K = w.logical_shape()[-2];
            const std::uint32_t N = w.logical_shape()[-1];
            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::sin(static_cast<float>(i + 1) * 0.13F) * 0.5F;
            }
            const ttnn::Tensor x = make_device_bf16(dev, x_vals, 32U, K);
            const ttnn::Tensor y = ttnn::matmul(x, w);
            const std::vector<float> y_dev = to_f32_vec(y);
            const std::vector<float> w_ref = decode_card_dense_from_file(set, "blk.0.ssm_alpha.weight", K, N);
            const std::vector<float> y_ref = host_matmul(x_vals, w_ref, 32U, K, N);
            const double err = rel_l2(y_dev, y_ref);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        }

        // 5. Drafter K-sliced eh_proj (mtp.fc_embedding / mtp.fc_hidden) uploads cleanly too.
        dense::GgufUploadPlan drafter_upload;
        drafter_upload.top = {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"};
        for (const auto& spec : drafter_plan.tensors) {
            if (spec.internal_name == "mtp.fc_embedding.weight" || spec.internal_name == "mtp.fc_hidden.weight") {
                drafter_upload.tensors.push_back(spec);
            }
        }
        const dense::Weights drafter_weights(dev, set, sharded, drafter_upload, std::nullopt, /*top=*/true);
        CHECK(drafter_weights.has_top());
        CHECK(drafter_weights.top("mtp.fc_embedding.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(drafter_weights.top("mtp.fc_hidden.weight").dtype() == ttnn::DataType::BFLOAT8_B);
    }

    TEST_CASE("card dense: Recipe::load with default Config on synthetic full-dim Card File") {
        const test::TempDir tmp;
        const std::filesystem::path card_path = write_sparse_full_card_file(tmp.path("full_dim_card.gguf"));
        const GgufSet set(card_path);
        REQUIRE(set.is_card_file());
        REQUIRE_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "test"));

        dense::Config cfg{};
        CHECK(cfg.gr_fused);
        CHECK(cfg.qsa_fused);
        CHECK(cfg.engram_fused);
        const Precision all_fp32{.hc = true, .qsa = true, .indexer = true, .router = true};
        RecipeOptions ropts{};
        ropts.layers = std::vector<int>{1, 3};  // layer 1 = GDN + Engram, layer 3 = QSA
        ropts.top = false;
        ropts.allocate_state = false;

        Recipe recipe(set, cfg, all_fp32, ropts);
        CHECK(recipe.engram_fused());
        CHECK(recipe.gr_fused());
        CHECK(recipe.qsa_fused());

        ttnn::MeshDevice& dev = test::dense::device();
        dense::Context ctx{.device = dev};
        ctx.gguf = &set;
        ctx.engram_layers = {1};
        dense::MemoryReport report{};
        REQUIRE_NOTHROW(recipe.load(ctx, report));
        REQUIRE(report.dense_plan != nullptr);

        const auto find_reported = [&](std::string_view name) -> const dense::MatrixPlan& {
            for (const auto& mp : report.dense_plan->matrices) {
                if (mp.internal_name == name) {
                    return mp;
                }
            }
            FAIL("missing matrix in report.dense_plan: " << name);
            return report.dense_plan->matrices[0];
        };

        // AC4: report.dense_plan reports FusedGrDown for GR down, BankOrder for GR up / QSA / GDN / ple.kv_proj
        // (Reordered under default dense_reordered=true), and zero "bank-order consumer unavailable" fallbacks on those
        // sites.
        for (const std::string_view name :
             {"layers.1.attn_hyper_connection.down_inject.weight",
              "layers.1.mlp_hyper_connection.down_inject.weight",
              "layers.3.attn_hyper_connection.down_inject.weight",
              "layers.3.mlp_hyper_connection.down_inject.weight"}) {
            const auto& mp = find_reported(name);
            CAPTURE(name);
            CHECK(mp.layout.kind == dense::LayoutKind::FusedGrDown);
            CHECK(mp.fallback_reason.empty());
        }
        for (const std::string_view name :
             {"layers.1.attn_hyper_connection.input_mix_weight_up.weight",
              "layers.1.mlp_hyper_connection.input_mix_weight_up.weight",
              "layers.3.attn_hyper_connection.input_mix_weight_up.weight",
              "layers.3.mlp_hyper_connection.input_mix_weight_up.weight",
              "layers.1.linear_attn.in_proj_qkv.weight",
              "layers.1.linear_attn.in_proj_z.weight",
              "layers.1.linear_attn.out_proj.weight",
              "layers.3.self_attn.q_proj.weight",
              "layers.3.self_attn.k_proj.weight",
              "layers.3.self_attn.v_proj.weight",
              "layers.3.self_attn.indexer.index_qk_proj.weight",
              "layers.3.self_attn.o_proj.weight"}) {
            const auto& mp = find_reported(name);
            CAPTURE(name);
            CHECK(mp.layout.kind == dense::LayoutKind::BankOrder);
            CHECK(mp.fallback_reason.find("bank-order consumer unavailable") == std::string::npos);
        }
        {
            const auto& mp = find_reported("layers.1.ple.kv_proj.weight");
            CHECK(mp.layout.kind == dense::LayoutKind::BankOrder);
            CHECK(mp.layout.k_order == dense::KOrder::Reordered);
            CHECK(mp.fallback_reason.empty());
        }

        const dense::Weights& w = recipe.weights();
        CHECK(w.has_layer(1));
        CHECK(w.has_layer(3));
        CHECK(w.at(1, "ple.kv_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        const auto& gr_di_plan = w.plan("layers.1.attn_hyper_connection.down_inject.weight");
        CHECK(gr_di_plan.rows == 8192U);
        CHECK(gr_di_plan.cols == 260U);
        CHECK(gr_di_plan.layout.kind == dense::LayoutKind::FusedGrDown);
        const auto& gr_di = w.at(1, "attn_hyper_connection.down_inject.weight");
        CHECK(gr_di.logical_shape()[-2] == 288U);
        CHECK(gr_di.logical_shape()[-1] == 8192U);
        const ttnn::Tensor& out_w = w.at(1, "linear_attn.out_proj.weight");
        CHECK(out_w.dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(out_w.memory_config().is_sharded());
        CHECK(w.plan("layers.1.mlp.shared_expert.gate_proj.weight").layout.kind == dense::LayoutKind::BankOrder);

        // Execute ops::dense_stream on the bank_local_nmajor WIDTH_SHARDED BFP8_B tensor and verify against
        // an independent FP32 decode directly from the Card File bytes on disk.
        {
            constexpr std::uint32_t K = 4096U;
            constexpr std::uint32_t N = 2048U;
            std::vector<float> x_vals(32U * K, 0.0F);
            for (std::uint32_t k = 0; k < K; ++k) {
                x_vals[k] = std::sin(static_cast<float>(k + 1) * 0.03F) * 0.5F;
            }
            const ttnn::Tensor x = make_device_bf16(dev, x_vals, 32U, K);
            ttnn::Tensor y =
                ttnn::zeros(ttnn::Shape({32U, N}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ops::DenseStreamConfig ds_cfg{};
            ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
            ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
            ds_cfg.fidelity = tt::tt_metal::MathFidelity::HiFi2;
            ds_cfg.m_live = 1U;
            ops::dense_stream(x, out_w, y, ds_cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> y_dev = to_f32_vec(y);
            const std::span<const float> y_dev_row0(y_dev.data(), N);

            const std::vector<float> w_ref = decode_card_dense_from_file(set, "blk.1.ssm_out.weight", K, N);
            const std::vector<float> y_ref = host_matmul(std::span<const float>(x_vals.data(), K), w_ref, 1U, K, N);
            double ref_norm = 0.0;
            for (float v : y_ref) {
                ref_norm += static_cast<double>(v) * static_cast<double>(v);
            }
            CHECK(ref_norm > 0.0);
            const double err = rel_l2(y_dev_row0, y_ref);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        }

        // Unfused QSA projections loaded cleanly.
        CHECK(w.at(3, "self_attn.q_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(w.at(3, "self_attn.k_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(w.at(3, "self_attn.v_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(w.at(3, "self_attn.indexer.index_qk_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
    }

    TEST_CASE(
        "card dense: v2 Card File vs portable GGUF device numerical parity (decode M_live=1..4 and prefill R>32)") {
        constexpr std::uint64_t kAlign = 4096;
        constexpr std::uint32_t kBanks = 8;
        constexpr std::uint32_t kLayers = 40;
        constexpr std::uint32_t kHidden = 2048;
        constexpr std::uint32_t kHcCount = 4;
        constexpr std::uint32_t kHcLowrank = 256;
        constexpr std::uint32_t kKHc = kHcCount * kHidden;  // 8192
        constexpr std::uint32_t kSharedInter = 512;
        constexpr std::uint32_t kExperts = 256;
        constexpr std::uint32_t kVocab = 248320;
        constexpr std::uint32_t kNk = 16;
        constexpr std::uint32_t kNv = 32;
        constexpr std::uint32_t kVd = 128;
        constexpr std::uint32_t kKDim = kNk * kVd;
        constexpr std::uint32_t kVDim = kNv * kVd;
        constexpr std::uint32_t kQkvDim = 2 * kKDim + kVDim;
        constexpr std::uint32_t kNh = 16;
        constexpr std::uint32_t kNkv = 2;
        constexpr std::uint32_t kHd = 256;
        constexpr std::uint32_t kIxNh = 4;
        constexpr std::uint32_t kIxNkv = 1;
        constexpr std::uint32_t kIxHd = 128;
        constexpr std::uint32_t kRopeR = 64;

        const auto align_up = [](std::uint64_t n, std::uint64_t a) { return ((n + a - 1) / a) * a; };
        const auto bf16_bits = [](float v) -> std::uint16_t { return std::bit_cast<std::uint16_t>(bfloat16(v)); };

        // Sparse [K, N] BF16 entries: (k, n, val_f32) — small footprint (< 256 KiB total disk writes).
        struct Entry {
            std::uint32_t k;
            std::uint32_t n;
            float v;
        };

        auto make_tile_entries = [](std::uint32_t kt_i,
                                    std::uint32_t nt_i,
                                    std::uint32_t n_limit,
                                    std::uint32_t seed,
                                    std::vector<Entry>& out) {
            for (std::uint32_t r = 0; r < 32U; ++r) {
                for (std::uint32_t c = 0; c < 32U; ++c) {
                    const std::uint32_t n = (nt_i * 32U) + c;
                    if (n >= n_limit) {
                        continue;
                    }
                    const float val = std::sin(static_cast<float>(seed + (r * 37U) + (c * 13U) + 1U) * 0.17F) * 0.25F;
                    out.push_back({(kt_i * 32U) + r, n, val});
                }
            }
        };

        // Pack sparse entries into a single 32x32 BF16 TILED_NFACES tile (2048 B).
        auto pack_bf16_tiles = [&](std::span<const Entry> entries, std::uint32_t K, std::uint32_t N, float scale)
            -> std::vector<std::pair<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::uint8_t>>> {
            (void)K;
            (void)N;
            std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::uint8_t>> tiles;
            for (const Entry& e : entries) {
                const std::uint32_t kt_i = e.k / 32U;
                const std::uint32_t nt_i = e.n / 32U;
                const std::uint32_t kr = e.k % 32U;
                const std::uint32_t nc = e.n % 32U;
                auto& buf = tiles[{kt_i, nt_i}];
                if (buf.empty()) {
                    buf.assign(2048U, 0U);
                }
                const std::uint32_t face = ((kr / 16U) * 2U) + (nc / 16U);
                const std::uint32_t idx = (face * 256U) + ((kr % 16U) * 16U) + (nc % 16U);
                const std::uint16_t bits = bf16_bits(e.v * scale);
                std::memcpy(buf.data() + (std::size_t{idx} * 2U), &bits, sizeof(bits));
            }
            return {tiles.begin(), tiles.end()};
        };

        auto portable_bf16_patches = [&](std::span<const Entry> entries, std::uint32_t K) -> std::vector<SparsePatch> {
            std::map<std::uint32_t, std::vector<std::pair<std::uint32_t, std::uint16_t>>> by_row;
            for (const Entry& e : entries) {
                by_row[e.n].push_back({e.k, bf16_bits(e.v)});
            }
            std::vector<SparsePatch> patches;
            for (auto& [row, cols] : by_row) {
                std::sort(cols.begin(), cols.end());
                std::size_t i = 0;
                while (i < cols.size()) {
                    const std::uint32_t k0 = cols[i].first;
                    std::size_t j = i + 1;
                    while (j < cols.size() && cols[j].first == cols[j - 1].first + 1U) {
                        ++j;
                    }
                    std::vector<std::uint8_t> bytes((j - i) * 2U);
                    for (std::size_t m = i; m < j; ++m) {
                        std::memcpy(bytes.data() + ((m - i) * 2U), &cols[m].second, 2U);
                    }
                    patches.push_back({((std::uint64_t{row} * K) + k0) * 2U, std::move(bytes)});
                    i = j;
                }
            }
            return patches;
        };

        // TT RoPE row mapper (matches gguf_weights.cpp rope_permute_rows): maps pre-RoPE row -> post-RoPE row.
        auto rope_dst_row = [&](std::uint32_t src_row, std::uint32_t head_dim, std::uint32_t head_stride) {
            const std::uint32_t h = src_row / head_stride;
            const std::uint32_t off = src_row % head_stride;
            if (off >= head_dim) {
                return src_row;
            }
            const std::uint32_t non_rot = head_dim - kRopeR;
            const std::uint32_t half = kRopeR / 2U;
            if (off >= kRopeR) {
                return (h * head_stride) + (off - kRopeR);
            }
            if (off < half) {
                return (h * head_stride) + non_rot + (2U * off);
            }
            return (h * head_stride) + non_rot + (2U * (off - half)) + 1U;
        };

        // Inverse of GDN V-head unreorder: maps HF-grouped row (k_i, r_i, d) -> GGUF row (r_i, k_i, d).
        auto gdn_gguf_vrow = [&](std::uint32_t grouped_row) {
            const std::uint32_t r = kNv / kNk;
            const std::uint32_t d = grouped_row % kVd;
            const std::uint32_t v_idx = grouped_row / kVd;
            const std::uint32_t k_i = v_idx / r;
            const std::uint32_t r_i = v_idx % r;
            return (((r_i * kNk) + k_i) * kVd) + d;
        };

        // Build sparse non-zero entries for all target matrices on layer 1 (GDN + GR + Engram) and layer 3 (QSA).
        std::vector<Entry> gr_down_entries;
        for (std::uint32_t b = 0; b < kBanks; ++b) {
            make_tile_entries(b * 32U + (b % 4U), b, kHcLowrank + kHcCount, 100U + b * 17U, gr_down_entries);
        }
        // Inject rows [256..259] in tile nt=8 across two banks.
        make_tile_entries(0U, 8U, kHcLowrank + kHcCount, 301U, gr_down_entries);
        make_tile_entries(128U, 8U, kHcLowrank + kHcCount, 319U, gr_down_entries);

        std::vector<Entry> gr_up_entries;
        for (std::uint32_t b = 0; b < kBanks; ++b) {
            make_tile_entries(b, b * 32U + 1U, kKHc, 400U + b * 23U, gr_up_entries);
        }

        std::vector<Entry> gdn_qkv_entries;
        for (std::uint32_t b = 0; b < kBanks; ++b) {
            make_tile_entries(b * 5U, b * 32U + 2U, kQkvDim, 500U + b * 29U, gdn_qkv_entries);
        }
        std::vector<Entry> gdn_qkv_portable;
        gdn_qkv_portable.reserve(gdn_qkv_entries.size());
        for (const Entry& e : gdn_qkv_entries) {
            const std::uint32_t pn = e.n >= (2U * kKDim) ? ((2U * kKDim) + gdn_gguf_vrow(e.n - (2U * kKDim))) : e.n;
            gdn_qkv_portable.push_back({e.k, pn, e.v});
        }

        std::vector<Entry> gdn_z_entries;
        for (std::uint32_t b = 0; b < kBanks; ++b) {
            make_tile_entries(b * 7U, b * 16U + 1U, kVDim, 600U + b * 31U, gdn_z_entries);
        }
        std::vector<Entry> gdn_z_portable;
        gdn_z_portable.reserve(gdn_z_entries.size());
        for (const Entry& e : gdn_z_entries) {
            gdn_z_portable.push_back({e.k, gdn_gguf_vrow(e.n), e.v});
        }

        std::vector<Entry> ple_key_entries;
        std::vector<Entry> ple_val_entries;
        make_tile_entries(3U, 5U, kKHc, 701U, ple_key_entries);
        make_tile_entries(11U, 130U, kKHc, 709U, ple_key_entries);
        make_tile_entries(7U, 2U, kHidden, 733U, ple_val_entries);
        std::vector<Entry> ple_kv_entries = ple_key_entries;
        for (const Entry& e : ple_val_entries) {
            ple_kv_entries.push_back({e.k, kKHc + e.n, e.v});
        }

        // QSA layer 3: pre-RoPE entries for portable GGUF, post-RoPE entries for Card File v2.
        std::vector<Entry> qsa_q_portable;
        make_tile_entries(1U, 0U, 2U * kNh * kHd, 801U, qsa_q_portable);
        make_tile_entries(9U, 8U, 2U * kNh * kHd, 811U, qsa_q_portable);
        std::vector<Entry> qsa_q_card;
        qsa_q_card.reserve(qsa_q_portable.size());
        for (const Entry& e : qsa_q_portable) {
            qsa_q_card.push_back({e.k, rope_dst_row(e.n, kHd, 2U * kHd), e.v});
        }

        std::vector<Entry> qsa_k_portable;
        make_tile_entries(2U, 0U, kNkv * kHd, 821U, qsa_k_portable);
        make_tile_entries(15U, 9U, kNkv * kHd, 829U, qsa_k_portable);
        std::vector<Entry> qsa_k_card;
        qsa_k_card.reserve(qsa_k_portable.size());
        for (const Entry& e : qsa_k_portable) {
            qsa_k_card.push_back({e.k, rope_dst_row(e.n, kHd, kHd), e.v});
        }

        std::vector<Entry> qsa_v_entries;
        make_tile_entries(4U, 3U, kNkv * kHd, 841U, qsa_v_entries);
        make_tile_entries(20U, 12U, kNkv * kHd, 853U, qsa_v_entries);

        // IndexQK: Q=[512, 2048] + K=[128, 2048] -> [640, 2048] (nt=20, uneven across 8 banks!).
        std::vector<Entry> ix_q_portable;
        std::vector<Entry> ix_k_portable;
        make_tile_entries(5U, 2U, kIxNh * kIxHd, 863U, ix_q_portable);
        make_tile_entries(12U, 3U, kIxNkv * kIxHd, 877U, ix_k_portable);  // nt=19 in combined [0..640) -> bank 7
        std::vector<Entry> ix_qk_card;
        for (const Entry& e : ix_q_portable) {
            ix_qk_card.push_back({e.k, rope_dst_row(e.n, kIxHd, kIxHd), e.v});
        }
        for (const Entry& e : ix_k_portable) {
            ix_qk_card.push_back({e.k, (kIxNh * kIxHd) + rope_dst_row(e.n, kIxHd, kIxHd), e.v});
        }

        // Write both sparse files (portable GGUF and v2 Card File) with identical underlying BF16 weights.
        auto write_sparse_gguf_file = [&](const std::filesystem::path& path, bool is_card) -> std::filesystem::path {
            json tensors_json = json::object();
            std::vector<SparseTensorSpec> tensors;

            auto add_std = [&](const std::string& name,
                               gguf::Type type,
                               std::vector<std::uint64_t> ne,
                               std::vector<SparsePatch> patches = {}) {
                std::uint64_t elems = 1;
                for (std::uint64_t d : ne) {
                    elems *= d;
                }
                const std::uint64_t eb = type == gguf::Type::F32 ? 4ULL : 2ULL;
                tensors.push_back(
                    {name, static_cast<std::uint32_t>(type), std::move(ne), elems * eb, std::move(patches)});
            };

            auto add_card_bf16 = [&](const std::string& name,
                                     std::uint32_t K,
                                     std::uint32_t N,
                                     std::string_view layout,
                                     std::span<const Entry> entries,
                                     float scale = 1.0F) {
                const std::uint32_t kt = (K + 31U) / 32U;
                const std::uint32_t nt = (N + 31U) / 32U;
                constexpr std::uint32_t tile = 2048U;
                std::uint64_t nbytes = 0;
                std::vector<SparsePatch> patches;
                auto packed = pack_bf16_tiles(entries, K, N, scale);

                if (layout == "fused_gr_down") {
                    const std::uint32_t kt_pb = kt / kBanks;
                    const std::uint64_t stride = align_up(std::uint64_t{nt} * kt_pb * tile, kAlign);
                    nbytes = std::uint64_t{kBanks} * stride;
                    tensors_json[name] = {
                        {"layout", "fused_gr_down"},
                        {"banks", kBanks},
                        {"kt", kt},
                        {"nt", nt},
                        {"nt_per_bank", nt},
                        {"bank_stride_bytes", stride},
                        {"tile_bytes", tile},
                        {"scale_offset_bytes", 0},
                        {"group_k_tiles", 0},
                        {"cols_per_worker", 0},
                        {"transforms", json::array({"transpose_kn", "scale_0.25"})},
                    };
                    for (auto& [kn, bytes] : packed) {
                        const std::uint32_t b = kn.first / kt_pb;
                        const std::uint32_t lk = kn.first % kt_pb;
                        const std::uint64_t off =
                            (std::uint64_t{b} * stride) + (((std::uint64_t{kn.second} * kt_pb) + lk) * tile);
                        patches.push_back({off, std::move(bytes)});
                    }
                } else if (layout == "bank_local_nmajor") {
                    const std::uint32_t nt_pb = (nt + kBanks - 1U) / kBanks;
                    const std::uint64_t stride = align_up(std::uint64_t{kt} * nt_pb * tile, kAlign);
                    nbytes = std::uint64_t{kBanks} * stride;
                    tensors_json[name] = {
                        {"layout", "bank_local_nmajor"},
                        {"banks", kBanks},
                        {"kt", kt},
                        {"nt", nt},
                        {"nt_per_bank", nt_pb},
                        {"bank_stride_bytes", stride},
                        {"tile_bytes", tile},
                        {"scale_offset_bytes", 0},
                        {"group_k_tiles", 0},
                        {"cols_per_worker", 0},
                        {"transforms", json::array({"transpose_kn"})},
                    };
                    const std::uint32_t base = nt / kBanks;
                    const std::uint32_t rem = nt % kBanks;
                    for (auto& [kn, bytes] : packed) {
                        for (std::uint32_t b = 0; b < kBanks; ++b) {
                            const std::uint32_t cnt = base + (b < rem ? 1U : 0U);
                            const std::uint32_t off_n = (b * base) + std::min(b, rem);
                            if (kn.second >= off_n && kn.second < off_n + cnt) {
                                const std::uint32_t nl = kn.second - off_n;
                                const std::uint64_t off =
                                    (std::uint64_t{b} * stride) + (((std::uint64_t{nl} * kt) + kn.first) * tile);
                                patches.push_back({off, std::move(bytes)});
                                break;
                            }
                        }
                    }
                } else {
                    nbytes = std::uint64_t{kt} * nt * tile;
                    tensors_json[name] = {
                        {"layout", "interleaved_tiles"},
                        {"banks", 1},
                        {"kt", kt},
                        {"nt", nt},
                        {"nt_per_bank", nt},
                        {"bank_stride_bytes", nbytes},
                        {"tile_bytes", tile},
                        {"scale_offset_bytes", 0},
                        {"group_k_tiles", 0},
                        {"cols_per_worker", 0},
                        {"transforms", json::array({"transpose_kn"})},
                    };
                    for (auto& [kn, bytes] : packed) {
                        const std::uint64_t off = ((std::uint64_t{kn.first} * nt) + kn.second) * tile;
                        patches.push_back({off, std::move(bytes)});
                    }
                }
                tensors.push_back(
                    {name,
                     static_cast<std::uint32_t>(gguf::Type::TTIOM_BF16_TILED),
                     {std::uint64_t{kt} * 32U, std::uint64_t{nt} * 32U},
                     nbytes,
                     std::move(patches)});
            };

            auto add_exp = [&](const std::string& name, std::uint32_t K, std::uint32_t N) {
                if (!is_card) {
                    const std::uint64_t nb = std::uint64_t{K} * N * kExperts * 2ULL;
                    tensors.push_back({name, static_cast<std::uint32_t>(gguf::Type::BF16), {K, N, kExperts}, nb, {}});
                    return;
                }
                const std::uint32_t kt = K / 32U;
                const std::uint32_t nt = N / 32U;
                const std::uint32_t pages = kt * nt;
                const std::uint64_t slot_bytes = std::uint64_t{pages} * 576U;
                tensors_json[name] = {
                    {"layout", "slot_pages"},
                    {"banks", 1},
                    {"kt", kt},
                    {"nt", nt},
                    {"nt_per_bank", nt},
                    {"bank_stride_bytes", slot_bytes},
                    {"tile_bytes", 576},
                    {"scale_offset_bytes", 0},
                    {"group_k_tiles", 0},
                    {"cols_per_worker", 0},
                    {"experts", kExperts},
                    {"pages_per_slot", pages},
                    {"transforms", json::array({"slot_pages_bfp4"})},
                };
                tensors.push_back(
                    {name,
                     static_cast<std::uint32_t>(gguf::Type::TTIOM_BFP4_B),
                     {K, N, kExperts},
                     std::uint64_t{kExperts} * slot_bytes,
                     {}});
            };

            std::vector<std::uint8_t> neg_ones(std::size_t{kNv} * sizeof(float));
            const float neg_one = -1.0F;
            for (std::uint32_t i = 0; i < kNv; ++i) {
                std::memcpy(neg_ones.data() + (std::size_t{i} * sizeof(float)), &neg_one, sizeof(float));
            }
            std::vector<std::uint8_t> norm_w_bytes(std::size_t{kKHc} * sizeof(float));
            for (std::uint32_t i = 0; i < kKHc; ++i) {
                const float v = 0.05F * std::sin(static_cast<float>(i + 1U) * 0.013F);
                std::memcpy(norm_w_bytes.data() + (std::size_t{i} * sizeof(float)), &v, sizeof(float));
            }

            add_std("token_embd.weight", gguf::Type::BF16, {kHidden, kVocab});
            if (is_card) {
                add_card_bf16("output.weight", kHidden, kVocab, "interleaved_tiles", {});
                add_std("output_hc_norm.weight", gguf::Type::F32, {kKHc});
                add_card_bf16("output_hc_down.weight", kKHc, kHcLowrank, "fused_gr_down", {}, 0.25F);
                add_card_bf16("output_hc_up.weight", kHcLowrank, kKHc, "bank_local_nmajor", {});
            } else {
                add_std("output.weight", gguf::Type::BF16, {kHidden, kVocab});
                add_std("output_hc_norm.weight", gguf::Type::F32, {kKHc});
                add_std("output_hc_down.weight", gguf::Type::BF16, {kKHc, kHcLowrank});
                add_std("output_hc_up.weight", gguf::Type::BF16, {kHcLowrank, kKHc});
            }

            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const std::string pfx = "blk." + std::to_string(l) + ".";
                for (const char* hc : {"hc_attn", "hc_ffn"}) {
                    const bool is_l1_attn = (l == 1U && std::string_view(hc) == "hc_attn");
                    add_std(
                        pfx + hc + "_norm.weight",
                        gguf::Type::F32,
                        {kKHc},
                        is_l1_attn ? std::vector<SparsePatch>{{0U, norm_w_bytes}} : std::vector<SparsePatch>{});
                    if (is_card) {
                        add_card_bf16(
                            pfx + hc + "_down_inject.weight",
                            kKHc,
                            kHcLowrank + kHcCount,
                            "fused_gr_down",
                            is_l1_attn ? std::span<const Entry>(gr_down_entries) : std::span<const Entry>{},
                            0.25F);
                        add_card_bf16(
                            pfx + hc + "_up.weight",
                            kHcLowrank,
                            kKHc,
                            "bank_local_nmajor",
                            is_l1_attn ? std::span<const Entry>(gr_up_entries) : std::span<const Entry>{});
                    } else {
                        add_std(
                            pfx + hc + "_down_inject.weight",
                            gguf::Type::BF16,
                            {kKHc, kHcLowrank + kHcCount},
                            is_l1_attn ? portable_bf16_patches(gr_down_entries, kKHc) : std::vector<SparsePatch>{});
                        add_std(
                            pfx + hc + "_up.weight",
                            gguf::Type::BF16,
                            {kHcLowrank, kKHc},
                            is_l1_attn ? portable_bf16_patches(gr_up_entries, kHcLowrank) : std::vector<SparsePatch>{});
                    }
                }
                add_std(pfx + "ffn_gate_inp.weight", gguf::Type::BF16, {kHidden, kExperts});
                add_std(pfx + "ffn_gate_inp_shexp.weight", gguf::Type::F32, {kHidden});
                if (is_card) {
                    add_card_bf16(pfx + "ffn_gate_shexp.weight", kHidden, kSharedInter, "bank_local_nmajor", {});
                    add_card_bf16(pfx + "ffn_up_shexp.weight", kHidden, kSharedInter, "bank_local_nmajor", {});
                    add_card_bf16(pfx + "ffn_down_shexp.weight", kSharedInter, kHidden, "bank_local_nmajor", {});
                } else {
                    add_std(pfx + "ffn_gate_shexp.weight", gguf::Type::BF16, {kHidden, kSharedInter});
                    add_std(pfx + "ffn_up_shexp.weight", gguf::Type::BF16, {kHidden, kSharedInter});
                    add_std(pfx + "ffn_down_shexp.weight", gguf::Type::BF16, {kSharedInter, kHidden});
                }
                add_exp(pfx + "ffn_gate_exps.weight", kHidden, kSharedInter);
                add_exp(pfx + "ffn_up_exps.weight", kHidden, kSharedInter);
                add_exp(pfx + "ffn_down_exps.weight", kSharedInter, kHidden);

                const bool is_qsa = (l % 4U) == 3U;
                if (!is_qsa) {
                    const bool is_l1 = (l == 1U);
                    if (is_card) {
                        add_card_bf16(
                            pfx + "attn_qkv.weight",
                            kHidden,
                            kQkvDim,
                            "bank_local_nmajor",
                            is_l1 ? std::span<const Entry>(gdn_qkv_entries) : std::span<const Entry>{});
                        add_card_bf16(
                            pfx + "attn_gate.weight",
                            kHidden,
                            kVDim,
                            "bank_local_nmajor",
                            is_l1 ? std::span<const Entry>(gdn_z_entries) : std::span<const Entry>{});
                        add_card_bf16(pfx + "ssm_conv1d.weight", 4, kQkvDim, "interleaved_tiles", {});
                        add_card_bf16(pfx + "ssm_beta.weight", kHidden, kNv, "interleaved_tiles", {});
                        add_card_bf16(pfx + "ssm_alpha.weight", kHidden, kNv, "interleaved_tiles", {});
                        add_card_bf16(pfx + "ssm_out.weight", kVDim, kHidden, "bank_local_nmajor", {});
                    } else {
                        add_std(
                            pfx + "attn_qkv.weight",
                            gguf::Type::BF16,
                            {kHidden, kQkvDim},
                            is_l1 ? portable_bf16_patches(gdn_qkv_portable, kHidden) : std::vector<SparsePatch>{});
                        add_std(
                            pfx + "attn_gate.weight",
                            gguf::Type::BF16,
                            {kHidden, kVDim},
                            is_l1 ? portable_bf16_patches(gdn_z_portable, kHidden) : std::vector<SparsePatch>{});
                        add_std(pfx + "ssm_conv1d.weight", gguf::Type::F32, {4, kQkvDim});
                        add_std(pfx + "ssm_beta.weight", gguf::Type::BF16, {kHidden, kNv});
                        add_std(pfx + "ssm_alpha.weight", gguf::Type::BF16, {kHidden, kNv});
                        add_std(pfx + "ssm_out.weight", gguf::Type::BF16, {kVDim, kHidden});
                    }
                    add_std(pfx + "ssm_dt.bias", gguf::Type::F32, {kNv});
                    add_std(
                        pfx + "ssm_a",
                        gguf::Type::F32,
                        {kNv},
                        is_l1 ? std::vector<SparsePatch>{{0U, neg_ones}} : std::vector<SparsePatch>{});
                    add_std(pfx + "ssm_norm.weight", gguf::Type::F32, {kVd});
                } else {
                    const bool is_l3 = (l == 3U);
                    if (is_card) {
                        add_card_bf16(
                            pfx + "attn_q.weight",
                            kHidden,
                            2U * kNh * kHd,
                            "bank_local_nmajor",
                            is_l3 ? std::span<const Entry>(qsa_q_card) : std::span<const Entry>{});
                        add_card_bf16(
                            pfx + "attn_k.weight",
                            kHidden,
                            kNkv * kHd,
                            "bank_local_nmajor",
                            is_l3 ? std::span<const Entry>(qsa_k_card) : std::span<const Entry>{});
                        add_card_bf16(
                            pfx + "attn_v.weight",
                            kHidden,
                            kNkv * kHd,
                            "bank_local_nmajor",
                            is_l3 ? std::span<const Entry>(qsa_v_entries) : std::span<const Entry>{});
                        add_card_bf16(pfx + "attn_output.weight", kNh * kHd, kHidden, "bank_local_nmajor", {});
                        add_card_bf16(
                            pfx + "indexer.index_qk_proj.weight",
                            kHidden,
                            (kIxNh + kIxNkv) * kIxHd,
                            "bank_local_nmajor",
                            is_l3 ? std::span<const Entry>(ix_qk_card) : std::span<const Entry>{});
                    } else {
                        add_std(
                            pfx + "attn_q.weight",
                            gguf::Type::BF16,
                            {kHidden, 2U * kNh * kHd},
                            is_l3 ? portable_bf16_patches(qsa_q_portable, kHidden) : std::vector<SparsePatch>{});
                        add_std(
                            pfx + "attn_k.weight",
                            gguf::Type::BF16,
                            {kHidden, kNkv * kHd},
                            is_l3 ? portable_bf16_patches(qsa_k_portable, kHidden) : std::vector<SparsePatch>{});
                        add_std(
                            pfx + "attn_v.weight",
                            gguf::Type::BF16,
                            {kHidden, kNkv * kHd},
                            is_l3 ? portable_bf16_patches(qsa_v_entries, kHidden) : std::vector<SparsePatch>{});
                        add_std(pfx + "attn_output.weight", gguf::Type::BF16, {kNh * kHd, kHidden});
                        add_std(
                            pfx + "indexer.q_proj.weight",
                            gguf::Type::BF16,
                            {kHidden, kIxNh * kIxHd},
                            is_l3 ? portable_bf16_patches(ix_q_portable, kHidden) : std::vector<SparsePatch>{});
                        add_std(
                            pfx + "indexer.k_proj.weight",
                            gguf::Type::BF16,
                            {kHidden, kIxNkv * kIxHd},
                            is_l3 ? portable_bf16_patches(ix_k_portable, kHidden) : std::vector<SparsePatch>{});
                    }
                    add_std(pfx + "attn_q_norm.weight", gguf::Type::F32, {kHd});
                    add_std(pfx + "attn_k_norm.weight", gguf::Type::F32, {kHd});
                    add_std(pfx + "indexer.q_norm.weight", gguf::Type::F32, {kIxHd});
                    add_std(pfx + "indexer.k_norm.weight", gguf::Type::F32, {kIxHd});
                }
                if (l == 1U) {
                    if (is_card) {
                        add_card_bf16(
                            pfx + "ple_kv.weight", kHidden, kKHc + kHidden, "interleaved_tiles", ple_kv_entries);
                        add_card_bf16(pfx + "ple_conv1d.weight", 4, kKHc, "interleaved_tiles", {});
                    } else {
                        add_std(
                            pfx + "ple_key.weight",
                            gguf::Type::BF16,
                            {kHidden, kKHc},
                            portable_bf16_patches(ple_key_entries, kHidden));
                        add_std(
                            pfx + "ple_value.weight",
                            gguf::Type::BF16,
                            {kHidden, kHidden},
                            portable_bf16_patches(ple_val_entries, kHidden));
                        add_std(pfx + "ple_conv1d.weight", gguf::Type::F32, {4, kKHc});
                    }
                    add_std(pfx + "ple_norm_key.weight", gguf::Type::F32, {kKHc});
                    add_std(pfx + "ple_norm_query.weight", gguf::Type::F32, {kKHc});
                    add_std(pfx + "ple_norm_conv.weight", gguf::Type::F32, {kKHc});
                }
            }

            std::vector<std::uint8_t> hdr;
            hdr.reserve(1 << 18);
            auto kv_str = [&](std::string_view k, std::string_view v) {
                append_str(hdr, k);
                append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::STRING));
                append_str(hdr, v);
            };
            auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
                append_str(hdr, k);
                append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::UINT32));
                append_u32(hdr, v);
            };
            auto kv_f32 = [&](std::string_view k, float v) {
                append_str(hdr, k);
                append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::FLOAT32));
                append_u32(hdr, std::bit_cast<std::uint32_t>(v));
            };

            hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
            append_u32(hdr, 3U);
            append_u64(hdr, tensors.size());
            const std::size_t kv_count_pos = hdr.size();
            append_u64(hdr, 0U);
            std::uint64_t kv_count = 0;
            auto count_str = [&](std::string_view k, std::string_view v) {
                kv_str(k, v);
                ++kv_count;
            };
            auto count_u32 = [&](std::string_view k, std::uint32_t v) {
                kv_u32(k, v);
                ++kv_count;
            };
            auto count_f32 = [&](std::string_view k, float v) {
                kv_f32(k, v);
                ++kv_count;
            };

            count_str("general.architecture", "qwen4exp");
            count_u32("general.alignment", static_cast<std::uint32_t>(kAlign));
            count_u32("qwen4exp.embedding_length", kHidden);
            count_u32("qwen4exp.hyper_connection.count", kHcCount);
            count_u32("qwen4exp.hyper_connection.low_rank", kHcLowrank);
            count_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6F);
            count_u32("qwen4exp.vocab_size", kVocab);
            count_u32("qwen4exp.block_count", kLayers);
            count_u32("qwen4exp.full_attention_interval", 4);
            count_u32("qwen4exp.ssm.group_count", kNk);
            count_u32("qwen4exp.ssm.time_step_rank", kNv);
            count_u32("qwen4exp.ssm.state_size", kVd);
            count_u32("qwen4exp.ssm.inner_size", kVDim);
            count_u32("qwen4exp.ssm.conv_kernel", 4);
            count_u32("qwen4exp.attention.head_count", kNh);
            count_u32("qwen4exp.attention.head_count_kv", kNkv);
            count_u32("qwen4exp.attention.key_length", kHd);
            count_f32("qwen4exp.rope.freq_base", 10000000.0F);
            count_u32("qwen4exp.rope.dimension_count", kRopeR);
            count_u32("qwen4exp.attention.indexer.head_count", kIxNh);
            count_u32("qwen4exp.attention.indexer.key_length", kIxHd);
            append_str(hdr, "qwen4exp.attention.compress_ratios");
            append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::ARRAY));
            append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::INT32));
            append_u64(hdr, kLayers);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                append_u32(hdr, (l % 4U) == 3U ? 4U : 0U);
            }
            ++kv_count;
            count_u32("qwen4exp.attention.indexer.top_k", 2048);
            count_u32("qwen4exp.expert_count", kExperts);
            count_u32("qwen4exp.expert_used_count", 8);
            count_u32("qwen4exp.expert_feed_forward_length", kSharedInter);
            count_u32("qwen4exp.expert_shared_feed_forward_length", kSharedInter);
            append_str(hdr, "qwen4exp.ple.layers");
            append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::ARRAY));
            append_u32(hdr, static_cast<std::uint32_t>(gguf::ValueType::INT32));
            append_u64(hdr, 1U);
            append_u32(hdr, 1U);
            ++kv_count;
            count_u32("qwen4exp.embedding_length_per_layer_input", 128);
            count_u32("qwen4exp.ple.conv_kernel", 4);
            count_u32("qwen4exp.ple.ngram_size", 3);
            count_u32("qwen4exp.ple.heads_per_ngram", 8);
            count_u32("qwen4exp.ple.eos_token_id", 248044);

            if (is_card) {
                const json profile_json = {
                    {"profile_name", "EXACT-MXFP4-v1"},
                    {"cli_profile", "exact-mxfp4"},
                    {"dense_dtype", "bf16"},
                    {"expert_dtype", "bfp4_b"},
                    {"shared_expert_dtype", "bf16"},
                    {"kv_dtype", "bfp8_b"},
                    {"index_dtype", "bfp8_b"},
                    {"fp32_parts", json::array({"hc", "gdn_state", "qsa_softmax", "router"})},
                    {"fidelity",
                     {{"bulk_dense", "HiFi4"},
                      {"shared_expert", "HiFi4"},
                      {"small_dense", "HiFi4"},
                      {"lm_head", "HiFi4"},
                      {"routed_experts", "LoFi"}}},
                    {"overrides", json::object()},
                    {"profile_sha256", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
                };
                const json device_json = {
                    {"arch", "blackhole"},
                    {"dram_banks", kBanks},
                    {"worker_grid", json::array({11, 10})},
                    {"harvesting", "p150a_11x10"},
                    {"page_alignment", kAlign},
                };
                const json source_json = {
                    {"source_file", "synthetic_parity"},
                    {"source_format", "hf_bf16"},
                    {"source_sha256", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
                    {"converter_commit", "test"},
                    {"gptq", {{"enabled", false}}},
                };
                count_u32("ttiom.card.layout_version", 2);
                count_str("ttiom.card.profile", profile_json.dump());
                count_str("ttiom.card.device", device_json.dump());
                count_str("ttiom.card.source", source_json.dump());
                count_str("ttiom.card.tensors", tensors_json.dump());
            }

            std::memcpy(hdr.data() + kv_count_pos, &kv_count, sizeof(kv_count));
            std::uint64_t rel_off = 0;
            std::vector<std::uint64_t> rel_offsets;
            rel_offsets.reserve(tensors.size());
            for (const auto& t : tensors) {
                rel_offsets.push_back(rel_off);
                append_str(hdr, t.name);
                append_u32(hdr, static_cast<std::uint32_t>(t.ne.size()));
                for (const std::uint64_t d : t.ne) {
                    append_u64(hdr, d);
                }
                append_u32(hdr, t.type_id);
                append_u64(hdr, rel_off);
                rel_off += align_up(t.nbytes, kAlign);
            }

            const std::uint64_t data_base = align_up(hdr.size(), kAlign);
            const std::uint64_t total_size = data_base + rel_off;
            const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
            REQUIRE(fd >= 0);
            REQUIRE(::pwrite(fd, hdr.data(), hdr.size(), 0) == static_cast<ssize_t>(hdr.size()));
            for (std::size_t i = 0; i < tensors.size(); ++i) {
                for (const auto& patch : tensors[i].patches) {
                    REQUIRE(
                        ::pwrite(
                            fd,
                            patch.bytes.data(),
                            patch.bytes.size(),
                            static_cast<off_t>(data_base + rel_offsets[i] + patch.rel_offset)) ==
                        static_cast<ssize_t>(patch.bytes.size()));
                }
            }
            REQUIRE(::ftruncate(fd, static_cast<off_t>(total_size)) == 0);
            ::close(fd);
            return path;
        };

        const test::TempDir tmp;
        const GgufSet portable_set(write_sparse_gguf_file(tmp.path("parity_portable.gguf"), /*is_card=*/false));
        const GgufSet card_set(write_sparse_gguf_file(tmp.path("parity_v2.card.gguf"), /*is_card=*/true));
        REQUIRE_FALSE(portable_set.is_card_file());
        REQUIRE(card_set.is_card_file());
        REQUIRE_NOTHROW(validate_card_file(card_set, CardRuntimeInfo{}, "test"));

        dense::Config cfg{};
        cfg.gr_fused = true;
        cfg.gr_deferred_norm = true;
        cfg.qsa_fused = true;
        cfg.engram_fused = true;
        cfg.dense_auto_bfp8 = false;
        const Precision all_fp32{.hc = true, .qsa = true, .indexer = true, .router = true};
        RecipeOptions ropts{};
        ropts.layers = std::vector<int>{1, 3};
        ropts.top = false;
        ropts.allocate_state = false;

        Recipe portable_recipe(portable_set, cfg, all_fp32, ropts);
        Recipe card_recipe(card_set, cfg, all_fp32, ropts);
        REQUIRE(portable_recipe.gr_fused());
        REQUIRE(portable_recipe.gr_deferred_norm());
        REQUIRE(portable_recipe.qsa_fused());
        REQUIRE(portable_recipe.engram_fused());
        REQUIRE(card_recipe.gr_fused());
        REQUIRE(card_recipe.gr_deferred_norm());
        REQUIRE(card_recipe.qsa_fused());
        REQUIRE(card_recipe.engram_fused());

        ttnn::MeshDevice& dev = test::dense::device();
        dense::Context pctx{.device = dev};
        pctx.gguf = &portable_set;
        pctx.engram_layers = {1};
        dense::MemoryReport prep{};
        REQUIRE_NOTHROW(portable_recipe.load(pctx, prep));

        dense::Context cctx{.device = dev};
        cctx.gguf = &card_set;
        cctx.engram_layers = {1};
        dense::MemoryReport crep{};
        REQUIRE_NOTHROW(card_recipe.load(cctx, crep));

        const dense::Weights& pw = portable_recipe.weights();
        const dense::Weights& cw = card_recipe.weights();

        auto make_fp32_tensor = [&](std::uint32_t R, std::uint32_t C, std::uint32_t seed) {
            std::vector<float> vals(std::size_t{R} * C);
            for (std::size_t i = 0; i < vals.size(); ++i) {
                vals[i] = std::sin(static_cast<float>(seed + i + 1U) * 0.031F) * 0.5F;
            }
            const tt::tt_metal::TensorSpec sp(
                ttnn::Shape({1, 1, R, C}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            return ttnn::Tensor::from_vector(vals, sp, &dev);
        };
        auto make_bf16_4d = [&](std::uint32_t R, std::uint32_t C, std::uint32_t seed) {
            return ttnn::typecast(make_fp32_tensor(R, C, seed), ttnn::DataType::BFLOAT16);
        };
        auto make_live_rows = [&](std::uint32_t m_live) {
            const tt::tt_metal::TensorSpec sp(
                ttnn::Shape({1}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::UINT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                    tt::tt_metal::MemoryConfig{}));
            return ttnn::Tensor::from_vector(std::vector<std::uint32_t>{m_live}, sp, &dev);
        };
        auto check_rows_parity = [&](const ttnn::Tensor& got,
                                     const ttnn::Tensor& ref,
                                     std::uint32_t live_rows,
                                     std::uint32_t cols,
                                     std::string_view label) {
            const std::vector<float> g = to_f32_vec(got);
            const std::vector<float> r = to_f32_vec(ref);
            const std::size_t n = std::size_t{live_rows} * cols;
            REQUIRE(g.size() >= n);
            REQUIRE(r.size() >= n);
            double ref_norm = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                ref_norm += static_cast<double>(r[i]) * static_cast<double>(r[i]);
            }
            CAPTURE(label);
            CHECK(ref_norm > 0.0);
            const double err = rel_l2(std::span<const float>(g.data(), n), std::span<const float>(r.data(), n));
            CAPTURE(err);
            CHECK(err <= 1e-3);
        };

        // 1. Fused GR: gr_down + gr_site_deferred (gr_deferred_norm) + gr_up at decode (M_live=1..4) and prefill
        // (R=64).
        {
            const ttnn::Tensor xn_dec = make_fp32_tensor(32U, kKHc, 11U);
            const ttnn::Tensor up_x_dec = make_bf16_4d(32U, kHcLowrank, 22U);
            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
                const ttnn::Tensor lr = make_live_rows(m_live);
                ttnn::Tensor p_act = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kHcLowrank}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor c_act = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kHcLowrank}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor p_post = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, 32}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor c_post = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, 32}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ops::GrDownConfig gcfg{};
                gcfg.emit_inject = true;
                gcfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
                ops::gr_down(xn_dec, pw.at(1, "attn_hyper_connection.down_inject.weight"), p_act, p_post, gcfg, lr);
                ops::gr_down(xn_dec, cw.at(1, "attn_hyper_connection.down_inject.weight"), c_act, c_post, gcfg, lr);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                check_rows_parity(c_act, p_act, m_live, kHcLowrank, "gr_down.act decode");
                check_rows_parity(c_post, p_post, m_live, 32U, "gr_down.post decode");

                // gr_deferred_norm (gr_site_deferred NormDownOnly)
                ttnn::Tensor p_xn = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kKHc}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor c_xn = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kKHc}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ops::GrSiteDeferredConfig dcfg{};
                dcfg.mode = ops::GrSiteDeferredMode::NormDownOnly;
                dcfg.emit_inject = true;
                dcfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
                ops::gr_site_deferred(
                    xn_dec,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    pw.at(1, "attn_hyper_connection.hc_norm.weight"),
                    pw.at(1, "attn_hyper_connection.down_inject.weight"),
                    std::nullopt,
                    p_xn,
                    p_act,
                    p_post,
                    dcfg,
                    lr);
                ops::gr_site_deferred(
                    xn_dec,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    cw.at(1, "attn_hyper_connection.hc_norm.weight"),
                    cw.at(1, "attn_hyper_connection.down_inject.weight"),
                    std::nullopt,
                    c_xn,
                    c_act,
                    c_post,
                    dcfg,
                    lr);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                check_rows_parity(c_xn, p_xn, m_live, kKHc, "gr_site_deferred.xn decode");
                check_rows_parity(c_act, p_act, m_live, kHcLowrank, "gr_site_deferred.act decode");
                check_rows_parity(c_post, p_post, m_live, 32U, "gr_site_deferred.post decode");

                // gr_up via dense_stream BankLocalNMajor
                ttnn::Tensor p_up = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kKHc}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor c_up = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kKHc}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ops::DenseStreamConfig ucfg{};
                ucfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
                ucfg.placement = ops::DenseStreamPlacement::Direct16c;
                ucfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
                ucfg.m_live = m_live;
                ops::dense_stream(up_x_dec, pw.at(1, "attn_hyper_connection.input_mix_weight_up.weight"), p_up, ucfg);
                ops::dense_stream(up_x_dec, cw.at(1, "attn_hyper_connection.input_mix_weight_up.weight"), c_up, ucfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                check_rows_parity(c_up, p_up, m_live, kKHc, "gr_up decode");
            }

            // Prefill R = 64 (> 32)
            const ttnn::Tensor xn_pre = make_fp32_tensor(64U, kKHc, 33U);
            ttnn::Tensor p_act = ttnn::zeros(
                ttnn::Shape({1, 1, 64, kHcLowrank}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor c_act = ttnn::zeros(
                ttnn::Shape({1, 1, 64, kHcLowrank}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor p_post =
                ttnn::zeros(ttnn::Shape({1, 1, 64, 32}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor c_post =
                ttnn::zeros(ttnn::Shape({1, 1, 64, 32}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ops::GrDownConfig gcfg{};
            gcfg.emit_inject = true;
            gcfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            ops::gr_down(xn_pre, pw.at(1, "attn_hyper_connection.down_inject.weight"), p_act, p_post, gcfg);
            ops::gr_down(xn_pre, cw.at(1, "attn_hyper_connection.down_inject.weight"), c_act, c_post, gcfg);
            const ttnn::Tensor up_x_pre = make_bf16_4d(64U, kHcLowrank, 44U);
            ttnn::Tensor p_up =
                ttnn::zeros(ttnn::Shape({1, 1, 64, kKHc}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor c_up =
                ttnn::zeros(ttnn::Shape({1, 1, 64, kKHc}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ops::DenseStreamConfig ucfg{};
            ucfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
            ucfg.placement = ops::DenseStreamPlacement::Direct16c;
            ucfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            ucfg.m_live = 32U;
            ops::dense_stream(up_x_pre, pw.at(1, "attn_hyper_connection.input_mix_weight_up.weight"), p_up, ucfg);
            ops::dense_stream(up_x_pre, cw.at(1, "attn_hyper_connection.input_mix_weight_up.weight"), c_up, ucfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            check_rows_parity(c_act, p_act, 64U, kHcLowrank, "gr_down.act prefill");
            check_rows_parity(c_post, p_post, 64U, 32U, "gr_down.post prefill");
            check_rows_parity(c_up, p_up, 64U, kKHc, "gr_up prefill");
        }

        // 2. Fused QSA (ops::qsa_proj with all 4 BankLocalNMajor weights) at decode (M_live=1..4) and prefill (R=64).
        {
            const std::array<ops::QsaProjBlock, 4> p_blocks{
                ops::QsaProjBlock{ops::QsaProjKind::QGate, &pw.at(3, "self_attn.q_proj.weight")},
                ops::QsaProjBlock{ops::QsaProjKind::K, &pw.at(3, "self_attn.k_proj.weight")},
                ops::QsaProjBlock{ops::QsaProjKind::V, &pw.at(3, "self_attn.v_proj.weight")},
                ops::QsaProjBlock{ops::QsaProjKind::IndexQK, &pw.at(3, "self_attn.indexer.index_qk_proj.weight")},
            };
            const std::array<ops::QsaProjBlock, 4> c_blocks{
                ops::QsaProjBlock{ops::QsaProjKind::QGate, &cw.at(3, "self_attn.q_proj.weight")},
                ops::QsaProjBlock{ops::QsaProjKind::K, &cw.at(3, "self_attn.k_proj.weight")},
                ops::QsaProjBlock{ops::QsaProjKind::V, &cw.at(3, "self_attn.v_proj.weight")},
                ops::QsaProjBlock{ops::QsaProjKind::IndexQK, &cw.at(3, "self_attn.indexer.index_qk_proj.weight")},
            };
            auto make_qsa_outs = [&](std::uint32_t R) -> ops::QsaProjOutputs {
                return {
                    .q = ttnn::zeros(
                        ttnn::Shape({1, 1, R, kNh * kHd}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev)),
                    .gate = ttnn::zeros(
                        ttnn::Shape({1, 1, R, kNh * kHd}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev)),
                    .k = ttnn::zeros(
                        ttnn::Shape({1, 1, R, kNkv * kHd}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev)),
                    .v = ttnn::zeros(
                        ttnn::Shape({1, 1, R, kNkv * kHd}),
                        ttnn::DataType::BFLOAT16,
                        ttnn::Layout::TILE,
                        std::ref(dev)),
                    .ix_qk = ttnn::zeros(
                        ttnn::Shape({1, 1, R, (kIxNh + kIxNkv) * kIxHd}),
                        ttnn::DataType::FLOAT32,
                        ttnn::Layout::TILE,
                        std::ref(dev)),
                };
            };
            const ttnn::Tensor x_dec = make_bf16_4d(32U, kHidden, 55U);
            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
                const ttnn::Tensor lr = make_live_rows(m_live);
                ops::QsaProjOutputs p_out = make_qsa_outs(32U);
                ops::QsaProjOutputs c_out = make_qsa_outs(32U);
                ops::qsa_proj(x_dec, p_blocks, p_out, {}, lr);
                ops::qsa_proj(x_dec, c_blocks, c_out, {}, lr);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                check_rows_parity(c_out.q, p_out.q, m_live, kNh * kHd, "qsa.q decode");
                check_rows_parity(c_out.gate, p_out.gate, m_live, kNh * kHd, "qsa.gate decode");
                check_rows_parity(c_out.k, p_out.k, m_live, kNkv * kHd, "qsa.k decode");
                check_rows_parity(c_out.v, p_out.v, m_live, kNkv * kHd, "qsa.v decode");
                check_rows_parity(c_out.ix_qk, p_out.ix_qk, m_live, (kIxNh + kIxNkv) * kIxHd, "qsa.ix_qk decode");
            }
            const ttnn::Tensor x_pre = make_bf16_4d(64U, kHidden, 66U);
            ops::QsaProjOutputs p_out = make_qsa_outs(64U);
            ops::QsaProjOutputs c_out = make_qsa_outs(64U);
            ops::qsa_proj(x_pre, p_blocks, p_out);
            ops::qsa_proj(x_pre, c_blocks, c_out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            check_rows_parity(c_out.q, p_out.q, 64U, kNh * kHd, "qsa.q prefill");
            check_rows_parity(c_out.gate, p_out.gate, 64U, kNh * kHd, "qsa.gate prefill");
            check_rows_parity(c_out.k, p_out.k, 64U, kNkv * kHd, "qsa.k prefill");
            check_rows_parity(c_out.v, p_out.v, 64U, kNkv * kHd, "qsa.v prefill");
            check_rows_parity(c_out.ix_qk, p_out.ix_qk, 64U, (kIxNh + kIxNkv) * kIxHd, "qsa.ix_qk prefill");
        }

        // 3. Fused Engram (ple.kv_proj.weight, BankOrder Reordered under default dense_reordered=true) at decode
        // (R=32) and prefill (R=64).
        for (const std::uint32_t R : {32U, 64U}) {
            const ttnn::Tensor x = make_bf16_4d(R, kHidden, 77U + R);
            ttnn::Tensor py = ttnn::zeros(
                ttnn::Shape({1, 1, R, kKHc + kHidden}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor cy = ttnn::zeros(
                ttnn::Shape({1, 1, R, kKHc + kHidden}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ops::DenseStreamConfig pcfg{};
            pcfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
            pcfg.placement = ops::DenseStreamPlacement::Direct16c;
            pcfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            pcfg.m_live = R == 32U ? 1U : 32U;
            ops::dense_stream(x, pw.at(1, "ple.kv_proj.weight"), py, pcfg);
            ops::dense_stream(x, cw.at(1, "ple.kv_proj.weight"), cy, pcfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            check_rows_parity(cy, py, R, kKHc + kHidden, "engram.ple_kv");
        }

        // 4. BankLocalNMajor gdn_qkv / gdn_z at decode (ops::gdn_proj, M_live=1..4) and prefill (ops::dense_stream,
        // R=64).
        {
            const ttnn::Tensor x_dec = make_bf16_4d(32U, kHidden, 88U);
            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
                ttnn::Tensor p_qkv = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kQkvDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor c_qkv = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kQkvDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor p_z = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kVDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
                ttnn::Tensor c_z = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, kVDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
                const std::array<ops::GdnProjBlock, 2> p_blocks{
                    ops::GdnProjBlock{
                        pw.at(1, "linear_attn.in_proj_qkv.weight"),
                        0U,
                        kQkvDim / 32U,
                        p_qkv,
                        0U,
                        std::nullopt,
                        nullptr,
                        std::nullopt},
                    ops::GdnProjBlock{
                        pw.at(1, "linear_attn.in_proj_z.weight"),
                        0U,
                        kVDim / 32U,
                        p_z,
                        0U,
                        std::nullopt,
                        nullptr,
                        std::nullopt},
                };
                const std::array<ops::GdnProjBlock, 2> c_blocks{
                    ops::GdnProjBlock{
                        cw.at(1, "linear_attn.in_proj_qkv.weight"),
                        0U,
                        kQkvDim / 32U,
                        c_qkv,
                        0U,
                        std::nullopt,
                        nullptr,
                        ops::GdnProjWeightLayout::BankLocalNMajor},
                    ops::GdnProjBlock{
                        cw.at(1, "linear_attn.in_proj_z.weight"),
                        0U,
                        kVDim / 32U,
                        c_z,
                        0U,
                        std::nullopt,
                        nullptr,
                        ops::GdnProjWeightLayout::BankLocalNMajor},
                };
                ops::gdn_proj(x_dec, p_blocks, tt::tt_metal::MathFidelity::HiFi4, m_live);
                ops::gdn_proj(x_dec, c_blocks, tt::tt_metal::MathFidelity::HiFi4, m_live);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                check_rows_parity(c_qkv, p_qkv, m_live, kQkvDim, "gdn.qkv decode");
                check_rows_parity(c_z, p_z, m_live, kVDim, "gdn.z decode");
            }

            // Prefill R = 64: portable GGUF via DsKMajor Linear vs Card File v2 via ops::dense_stream chunk mode.
            const ttnn::Tensor x_pre = make_bf16_4d(64U, kHidden, 99U);
            ttnn::Tensor p_qkv = ttnn::zeros(
                ttnn::Shape({1, 1, 64, kQkvDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor c_qkv = ttnn::zeros(
                ttnn::Shape({1, 1, 64, kQkvDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor p_z = ttnn::zeros(
                ttnn::Shape({1, 1, 64, kVDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
            ttnn::Tensor c_z = ttnn::zeros(
                ttnn::Shape({1, 1, 64, kVDim}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
            const auto ds_table = dram_sharded_table_for(
                ttnn::DataType::BFLOAT16,
                /*gr_fused=*/true,
                /*gdn_proj=*/true,
                /*qsa_fused=*/true,
                /*shared_expert_bank_order=*/false);
            const auto p_qkv_lin = dense::ds::Linear::of(
                dev,
                ds_table,
                "linear_attn.in_proj_qkv.weight",
                pw.at(1, "linear_attn.in_proj_qkv.weight"),
                64U,
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::BFLOAT16,
                ttnn::DataType::BFLOAT16);
            const auto p_z_lin = dense::ds::Linear::of(
                dev,
                ds_table,
                "linear_attn.in_proj_z.weight",
                pw.at(1, "linear_attn.in_proj_z.weight"),
                64U,
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::BFLOAT16,
                ttnn::DataType::BFLOAT16);
            p_qkv_lin.run(x_pre, std::span(&pw.at(1, "linear_attn.in_proj_qkv.weight"), 1), std::span(&p_qkv, 1));
            p_z_lin.run(x_pre, std::span(&pw.at(1, "linear_attn.in_proj_z.weight"), 1), std::span(&p_z, 1));
            ops::DenseStreamConfig dcfg{};
            dcfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
            dcfg.placement = ops::DenseStreamPlacement::Direct16c;
            dcfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            dcfg.m_live = 32U;
            ops::dense_stream(x_pre, cw.at(1, "linear_attn.in_proj_qkv.weight"), c_qkv, dcfg);
            ops::dense_stream(x_pre, cw.at(1, "linear_attn.in_proj_z.weight"), c_z, dcfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            check_rows_parity(c_qkv, p_qkv, 64U, kQkvDim, "gdn.qkv prefill");
            check_rows_parity(c_z, p_z, 64U, kVDim, "gdn.z prefill");
        }
    }

    TEST_CASE("card dense: GGUF-sourced Q8 Card File uploads wired bulk, unwired gdn_ab, and chunked lm_head") {
        const test::TempDir tmp;
        const std::filesystem::path card_path = write_mini_gguf_q8_card_file(tmp.path("gguf_q8_mini.card.gguf"));
        const GgufSet set(card_path);
        REQUIRE(set.is_card_file());
        REQUIRE_NOTHROW(validate_card_file(set, CardRuntimeInfo{}, "test"));

        ttnn::MeshDevice& dev = test::dense::device();
        const Qwen4Args args = Qwen4Args::from_gguf(set);

        GgufPlanOptions opts{};
        opts.gr_fused = true;
        opts.qsa_fused = true;
        opts.engram_fused = true;
        opts.policy.stream = true;
        opts.dense_stream_device = ops::dense_stream_device_info(dev);

        const dense::GgufUploadPlan full_plan = qwen4_gguf_plan(set, args, /*engram=*/false, opts);
        const auto sharded = dram_sharded_table_for(
            ttnn::DataType::BFLOAT16,
            /*gr_fused=*/true,
            /*gdn_proj=*/true,
            /*qsa_fused=*/true,
            /*shared_expert_bank_order=*/false);

        dense::GgufUploadPlan upload_plan;
        upload_plan.top = {"lm_head.weight"};
        for (const auto& spec : full_plan.tensors) {
            const std::string_view n = spec.internal_name;
            if (n == "lm_head.weight" || n == "layers.0.attn_hyper_connection.down_inject.weight" ||
                n == "layers.0.attn_hyper_connection.input_mix_weight_up.weight" ||
                n == "layers.0.linear_attn.in_proj_qkv.weight" || n == "layers.0.linear_attn.in_proj_b.weight" ||
                n == "layers.0.linear_attn.in_proj_a.weight" || n == "layers.1.self_attn.q_proj.weight" ||
                n == "layers.1.self_attn.indexer.index_qk_proj.weight") {
                upload_plan.tensors.push_back(spec);
            }
        }

        const std::vector<int> layers{0, 1};
        const dense::Weights weights(dev, set, sharded, upload_plan, layers, /*top=*/true);
        CHECK(weights.has_layer(0));
        CHECK(weights.has_layer(1));
        CHECK(weights.has_top());

        // Wired fused_gr_down Q8 tensor resolves to Q8Code / HiFi4 / FusedGrDown and uploads cleanly.
        {
            const auto& sp = weights.plan("layers.0.attn_hyper_connection.down_inject.weight");
            CHECK(sp.logical == dense::LogicalFormat::Q8Code);
            CHECK(sp.fidelity == dense::Fidelity::HiFi4);
            CHECK(sp.layout.kind == dense::LayoutKind::FusedGrDown);
            CHECK(weights.scale_at(0, "attn_hyper_connection.down_inject.weight").dtype() == ttnn::DataType::UINT16);
        }

        // Wired bulk Q8 tensors resolved to Q8Code / HiFi4 / BankOrder and match independent file decode on device.
        auto check_q8_device = [&](int layer, std::string_view rel_name, std::string_view gguf_name) {
            const std::string full_name = "layers." + std::to_string(layer) + "." + std::string(rel_name);
            const auto& sp = weights.plan(full_name);
            CHECK(sp.logical == dense::LogicalFormat::Q8Code);
            CHECK(sp.fidelity == dense::Fidelity::HiFi4);
            CHECK(sp.layout.kind == dense::LayoutKind::BankOrder);
            const ttnn::Tensor& w_code = weights.at(layer, rel_name);
            const ttnn::Tensor& w_scale = weights.scale_at(layer, rel_name);
            const std::uint32_t K = sp.rows;
            const std::uint32_t N = sp.cols;
            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::sin(static_cast<float>(i + 1) * 0.09F) * 0.5F;
            }
            const tt::tt_metal::TensorSpec x_fp32_spec(
                ttnn::Shape({1, 1, 32, K}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            const ttnn::Tensor x =
                ttnn::typecast(ttnn::Tensor::from_vector(x_vals, x_fp32_spec, &dev), ttnn::DataType::BFLOAT16);
            ttnn::Tensor y =
                ttnn::zeros(ttnn::Shape({1, 1, 32, N}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
            ops::Q8CodeMatmulConfig cfg;
            cfg.m_live = 32U;
            ops::q8_code_matmul(x, w_code, w_scale, y, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> y_dev = y.to_vector<float>();
            const std::vector<float> w_ref = decode_card_dense_from_file(set, gguf_name, K, N);
            const std::vector<float> y_ref = host_matmul(x_vals, w_ref, 32U, K, N);
            const double err = rel_l2(y_dev, y_ref);
            CAPTURE(full_name);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        };

        check_q8_device(0, "attn_hyper_connection.input_mix_weight_up.weight", "blk.0.hc_attn_up.weight");
        check_q8_device(0, "linear_attn.in_proj_qkv.weight", "blk.0.attn_qkv.weight");
        check_q8_device(1, "self_attn.q_proj.weight", "blk.1.attn_q.weight");

        // Unwired gdn_ab (ssm_beta) decoded to BF16 and matches independent file decode via ttnn::matmul.
        {
            const auto& sp = weights.plan("layers.0.linear_attn.in_proj_b.weight");
            CHECK(sp.logical == dense::LogicalFormat::Bf16);
            CHECK(sp.fidelity == dense::Fidelity::HiFi4);
            const ttnn::Tensor& w = weights.at(0, "linear_attn.in_proj_b.weight");
            CHECK(w.dtype() == ttnn::DataType::BFLOAT16);
            const std::uint32_t K = w.logical_shape()[-2];
            const std::uint32_t N = w.logical_shape()[-1];
            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::cos(static_cast<float>(i + 1) * 0.13F) * 0.5F;
            }
            const ttnn::Tensor x = make_device_bf16(dev, x_vals, 32U, K);
            const ttnn::Tensor y = ttnn::matmul(x, w);
            const std::vector<float> y_dev = to_f32_vec(y);
            const std::vector<float> w_ref = decode_card_dense_from_file(set, "blk.0.ssm_beta.weight", K, N);
            const std::vector<float> y_ref = host_matmul(x_vals, w_ref, 32U, K, N);
            const double err = rel_l2(y_dev, y_ref);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        }

        // Unwired qsa_indexer under qsa_fused=true decodes to BankOrder BF16 and matches via ops::dense_stream.
        {
            const auto& sp = weights.plan("layers.1.self_attn.indexer.index_qk_proj.weight");
            CHECK(sp.logical == dense::LogicalFormat::Bf16);
            CHECK(sp.fidelity == dense::Fidelity::HiFi4);
            CHECK(sp.layout.kind == dense::LayoutKind::BankOrder);
            const ttnn::Tensor& w = weights.at(1, "self_attn.indexer.index_qk_proj.weight");
            CHECK(w.dtype() == ttnn::DataType::BFLOAT16);
            const std::uint32_t K = sp.rows;
            const std::uint32_t N = sp.cols;
            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::sin(static_cast<float>(i + 1U) * 0.11F) * 0.5F;
            }
            const ttnn::Tensor x = make_device_bf16(dev, x_vals, 32U, K);
            ttnn::Tensor y =
                ttnn::zeros(ttnn::Shape({1, 1, 32, N}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(dev));
            ops::DenseStreamConfig ds_cfg{};
            ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
            ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
            ds_cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
            ds_cfg.m_live = 32U;
            ops::dense_stream(x, w, y, ds_cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const std::vector<float> y_dev = to_f32_vec(y);
            const std::vector<float> w_ref =
                decode_card_dense_from_file(set, "blk.1.indexer.index_qk_proj.weight", K, N);
            const std::vector<float> y_ref = host_matmul(x_vals, w_ref, 32U, K, N);
            const double err = rel_l2(y_dev, y_ref);
            CAPTURE(err);
            CHECK(err <= 1e-2);
        }

        // Chunked Q8 lm_head.weight: 7 chunks of 512 cols; verify chunk 0 and final partially-padded chunk 6 on device.
        {
            const auto& hp = weights.plan("lm_head.weight");
            CHECK(hp.logical == dense::LogicalFormat::Q8Code);
            CHECK(hp.fidelity == dense::Fidelity::HiFi4);
            CHECK(hp.layout.kind == dense::LayoutKind::BankOrder);
            CHECK(hp.layout.chunks == 7U);
            const auto code_chunks = weights.top_chunks("lm_head.weight");
            const auto scale_chunks = weights.top_scale_chunks("lm_head.weight");
            REQUIRE(code_chunks.size() == 7U);
            REQUIRE(scale_chunks.size() == 7U);

            const std::uint32_t K = hp.rows;
            const std::uint32_t N = hp.cols;
            const std::uint32_t chunk_cols = hp.layout.chunk_tiles * 32U;
            const std::vector<float> w_full = decode_card_dense_from_file(set, "output.weight", K, N);

            std::vector<float> x_vals(32U * K);
            for (std::size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = std::sin(static_cast<float>(i + 1) * 0.05F) * 0.5F;
            }
            const tt::tt_metal::TensorSpec x_fp32_spec(
                ttnn::Shape({1, 1, 32, K}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            const ttnn::Tensor x =
                ttnn::typecast(ttnn::Tensor::from_vector(x_vals, x_fp32_spec, &dev), ttnn::DataType::BFLOAT16);

            for (std::uint32_t c : {0U, 6U}) {
                ttnn::Tensor y = ttnn::zeros(
                    ttnn::Shape({1, 1, 32, chunk_cols}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
                ops::Q8CodeMatmulConfig cfg;
                cfg.m_live = 32U;
                ops::q8_code_matmul(x, code_chunks[c], scale_chunks[c], y, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                const std::vector<float> y_dev = y.to_vector<float>();
                REQUIRE(y_dev.size() == std::size_t{32U} * chunk_cols);

                const std::uint32_t first_col = c * chunk_cols;
                const std::uint32_t valid_cols = first_col < N ? std::min(chunk_cols, N - first_col) : 0U;
                std::vector<float> w_chunk(std::size_t{K} * chunk_cols, 0.0F);
                for (std::uint32_t k = 0; k < K; ++k) {
                    std::memcpy(
                        w_chunk.data() + (std::size_t{k} * chunk_cols),
                        w_full.data() + (std::size_t{k} * N) + first_col,
                        std::size_t{valid_cols} * sizeof(float));
                }
                const std::vector<float> y_ref = host_matmul(x_vals, w_chunk, 32U, K, chunk_cols);
                const double err = rel_l2(y_dev, y_ref);
                CAPTURE(c);
                CAPTURE(err);
                CHECK(err <= 1e-2);
                // Trailing padded columns on chunk 6 must be identically zero.
                for (std::uint32_t r = 0; r < 32U; ++r) {
                    for (std::uint32_t col = valid_cols; col < chunk_cols; ++col) {
                        REQUIRE(y_dev[(std::size_t{r} * chunk_cols) + col] == 0.0F);
                    }
                }
            }
        }
    }

    TEST_CASE("card dense: GrRead shared GrScratch::di promotion (BankOrder/Q8Code and Interleaved + WidthSharded)") {
        ttnn::MeshDevice& dev = test::dense::device();
        const test::TempDir tmp;
        // Reuse a compact Card File only as a GgufSet handle for dense::Weights; the 6 unfused GR specs below
        // produce their pages directly in memory so GrRead promotion stays independent of v2 Card gr_fused=true.
        const std::filesystem::path card_path = write_mini_gguf_q8_card_file(tmp.path("gr_share_handle.card.gguf"));
        const GgufSet set(card_path);
        const Qwen4Args args = Qwen4Args::from_gguf(set);

        constexpr std::uint32_t kBanks = 8U;
        const std::uint32_t kKHc = static_cast<std::uint32_t>(args.hc_count * args.hidden_size);       // 256
        const std::uint32_t kHcLowrank = static_cast<std::uint32_t>(args.hc_lowrank);                  // 32
        const std::uint32_t kDiCols = kHcLowrank + (32U * static_cast<std::uint32_t>(args.hc_count));  // 160

        const auto make_bf16_tiles = [](std::uint32_t K, std::uint32_t padded_cols, std::uint32_t seed) {
            const std::uint32_t kt = (K + 31U) / 32U;
            const std::uint32_t nt = (padded_cols + 31U) / 32U;
            std::vector<std::byte> buf(std::size_t{kt} * nt * 2048U, std::byte{0});
            const std::size_t elems = buf.size() / 2U;
            for (std::size_t i = 0; i < elems; ++i) {
                const float v = std::sin(static_cast<float>(i + 1U) * 0.031F + static_cast<float>(seed)) * 0.25F;
                const std::uint16_t bits = std::bit_cast<std::uint16_t>(bfloat16(v));
                std::memcpy(buf.data() + (i * 2U), &bits, sizeof(bits));
            }
            return buf;
        };

        GgufPlanOptions v2_opts{};
        v2_opts.gr_fused = true;
        v2_opts.qsa_fused = true;
        v2_opts.engram_fused = true;
        v2_opts.policy.stream = true;
        v2_opts.dense_stream_device = ops::dense_stream_device_info(dev);
        const dense::GgufUploadPlan v2_plan = qwen4_gguf_plan(set, args, /*engram=*/false, v2_opts);
        const auto find_v2_spec = [&](std::string_view name) {
            for (const auto& s : v2_plan.tensors) {
                if (s.internal_name == name) {
                    return s;
                }
            }
            throw std::logic_error("missing spec " + std::string(name));
        };

        const auto constraints_for = [&](std::string_view name, std::span<const dense::ds::Entry> table) {
            dense::MatrixConstraints c{.dram_banks = kBanks, .dram_cores = 110U};
            const std::size_t dot = name.find("layers.0.");
            const std::string_view key = (dot == 0U) ? name.substr(9U) : name;
            if (const dense::ds::Entry* e = dense::ds::entry(table, key); e != nullptr && e->readers > 0U) {
                c.readers = e->readers;
                c.chunks = e->chunks;
                c.out = e->out;
                c.pads = e->pads;
            }
            return c;
        };

        const auto make_bf16_spec = [&](std::string name,
                                        std::uint32_t K,
                                        std::uint32_t N,
                                        std::uint32_t seed,
                                        std::span<const dense::ds::Entry> table) {
            const dense::MatrixConstraints c = constraints_for(name, table);
            dense::MatrixRequest req{
                .internal_name = name,
                .family = "gr_hc",
                .sources = {dense::MatrixSource{.type = gguf::Type::BF16, .dims = {K, N}}},
                .rows = K,
                .cols = N,
                .stage_dtype = ttnn::DataType::BFLOAT16,
                .fidelity = dense::Fidelity::HiFi4,
                .layout = c.readers > 0U ? dense::LayoutKind::WidthSharded : dense::LayoutKind::Interleaved,
                .explicit_dtype_override = true};
            dense::MatrixPlan mp = dense::resolve_matrix_plan(req, dense::DensePolicy{}, c);
            return dense::GgufTensorSpec{
                .internal_name = std::move(name),
                .layer = 0,
                .rows = K,
                .cols = N,
                .dtype = ttnn::DataType::BFLOAT16,
                .produce_pages =
                    [K, seed, make_bf16_tiles](
                        const GgufSet&, std::uint32_t, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                        out = make_bf16_tiles(K, padded_cols, seed);
                    },
                .plan = std::move(mp)};
        };

        const auto make_q8_di_spec =
            [&](std::string name, std::uint32_t seed, std::span<const dense::ds::Entry> table) {
                const dense::MatrixConstraints c = constraints_for(name, table);
                dense::MatrixRequest q8_req{
                    .internal_name = name,
                    .family = "gr_hc",
                    .sources = {dense::MatrixSource{.type = gguf::Type::TTIOM_Q8_CODE_SCALE, .dims = {kKHc, kDiCols}}},
                    .rows = kKHc,
                    .cols = kDiCols,
                    .stage_dtype = ttnn::DataType::BFLOAT16,
                    .fidelity = dense::Fidelity::HiFi4,
                    .layout = c.readers > 0U ? dense::LayoutKind::WidthSharded : dense::LayoutKind::Interleaved,
                    .q8_scale_groups_intact = true,
                    .explicit_dtype_override = false};
                dense::MatrixPlan q8_plan = dense::resolve_matrix_plan(q8_req, dense::DensePolicy{}, c);
                dense::MatrixRequest fb_req = q8_req;
                fb_req.q8_scale_groups_intact = false;
                fb_req.explicit_dtype_override = true;
                dense::MatrixPlan fb_plan = dense::resolve_matrix_plan(fb_req, dense::DensePolicy{}, c);

                dense::Q8PageSpec q8{};
                q8.produce = [kKHc, kDiCols, seed](
                                 const GgufSet&,
                                 std::uint32_t,
                                 std::uint32_t,
                                 std::vector<std::byte>& code,
                                 std::vector<std::byte>& scale) -> std::optional<ops::Q8CodeError> {
                    const std::vector<std::byte> raw = make_synthetic_q8_0(kKHc, kDiCols, seed);
                    const ops::Q8CodeGeometry geom = ops::q8_code_geometry(kKHc, kDiCols, kBanks);
                    code.resize(geom.padded_code_bytes);
                    scale.resize(geom.padded_scale_bytes);
                    return ops::pack_q8_0_bank_local(raw, kKHc, kDiCols, kBanks, code, scale);
                };
                q8.code_device_spec = [kKHc, kDiCols](ttnn::MeshDevice& d) {
                    const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(d);
                    const ops::Q8CodeMatmulPlan p = ops::plan_q8_code_matmul(kKHc, kDiCols, info);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, p.geometry.nt_per_bank * 32U, p.geometry.banks * kKHc}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::BFLOAT8_B,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            ops::q8_code_weight_memory_config(p, d)));
                };
                q8.scale_device_spec = [kKHc, kDiCols](ttnn::MeshDevice& d) {
                    const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(d);
                    const ops::Q8CodeMatmulPlan p = ops::plan_q8_code_matmul(kKHc, kDiCols, info);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, p.geometry.nt_per_bank, p.geometry.banks * p.geometry.kt * 32U}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::UINT16,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            ops::q8_code_scale_memory_config(p, d)));
                };
                q8.fallback_dtype = ttnn::DataType::BFLOAT16;
                q8.fallback_produce_pages =
                    [kKHc, seed, make_bf16_tiles](
                        const GgufSet&, std::uint32_t, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                        out = make_bf16_tiles(kKHc, padded_cols, seed);
                    };
                q8.fallback_plan = std::move(fb_plan);
                q8.fallback_reason_prefix = "test";
                return dense::GgufTensorSpec{
                    .internal_name = std::move(name),
                    .layer = 0,
                    .rows = kKHc,
                    .cols = kDiCols,
                    .dtype = q8_plan.storage,
                    .plan = std::move(q8_plan),
                    .q8 = std::move(q8)};
            };

        // Exercise both owning-read layouts whose unpadded di width (logical_di = 32 + 128 = 160) is smaller than
        // the sharing WidthSharded read's padded width (8 banks * 32 = 256):
        //   1. attn = BankOrder/Q8Code, ffn = WidthSharded BF16 (UD-Q4_K_XL mix)
        //   2. attn = Interleaved BF16, ffn = WidthSharded BF16
        for (const bool attn_interleaved : {false, true}) {
            CAPTURE(attn_interleaved);
            auto sharded = dram_sharded_table_for(
                ttnn::DataType::BFLOAT16,
                /*gr_fused=*/false,
                /*gdn_proj=*/true,
                /*qsa_fused=*/false,
                /*shared_expert_bank_order=*/false);
            if (attn_interleaved) {
                std::erase_if(sharded, [](const dense::ds::Entry& e) {
                    return e.name == "attn_hyper_connection.down_inject.weight";
                });
            }

            dense::GgufUploadPlan upload_plan;
            upload_plan.tensors.push_back(find_v2_spec("layers.0.attn_hyper_connection.hc_norm.weight"));
            upload_plan.tensors.push_back(
                attn_interleaved
                    ? make_bf16_spec("layers.0.attn_hyper_connection.down_inject.weight", kKHc, kDiCols, 7U, sharded)
                    : make_q8_di_spec("layers.0.attn_hyper_connection.down_inject.weight", 7U, sharded));
            upload_plan.tensors.push_back(make_bf16_spec(
                "layers.0.attn_hyper_connection.input_mix_weight_up.weight", kHcLowrank, kKHc, 8U, sharded));
            upload_plan.tensors.push_back(find_v2_spec("layers.0.mlp_hyper_connection.hc_norm.weight"));
            upload_plan.tensors.push_back(
                make_bf16_spec("layers.0.mlp_hyper_connection.down_inject.weight", kKHc, kDiCols, 9U, sharded));
            upload_plan.tensors.push_back(make_bf16_spec(
                "layers.0.mlp_hyper_connection.input_mix_weight_up.weight", kHcLowrank, kKHc, 10U, sharded));
            REQUIRE(upload_plan.tensors.size() == 6U);

            const std::vector<int> layers{0};
            const dense::Weights weights(dev, set, sharded, upload_plan, layers, /*top=*/false);
            const auto& attn_plan = weights.plan("layers.0.attn_hyper_connection.down_inject.weight");
            const auto& ffn_plan = weights.plan("layers.0.mlp_hyper_connection.down_inject.weight");
            REQUIRE(
                attn_plan.layout.kind ==
                (attn_interleaved ? dense::LayoutKind::Interleaved : dense::LayoutKind::BankOrder));
            REQUIRE(ffn_plan.layout.kind == dense::LayoutKind::WidthSharded);
            REQUIRE(ffn_plan.layout.chunk_tiles * 32U > ffn_plan.cols);

            constexpr int kR = 32;
            const std::uint32_t streams = static_cast<std::uint32_t>(args.hc_count * args.hidden_size);
            const std::uint32_t hidden = static_cast<std::uint32_t>(args.hidden_size);

            auto make_fp32 = [&](std::uint32_t w, float seed) {
                std::vector<float> vals(static_cast<std::size_t>(kR) * w, 0.0F);
                if (seed != 0.0F) {
                    for (std::size_t i = 0; i < vals.size(); ++i) {
                        vals[i] = std::sin(static_cast<float>(i + 1U) * 0.07F + seed) * 0.5F;
                    }
                }
                const tt::tt_metal::TensorSpec spec(
                    ttnn::Shape({1, 1, static_cast<std::uint32_t>(kR), w}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        tt::tt_metal::MemoryConfig{}));
                return ttnn::Tensor::from_vector(vals, spec, &dev);
            };
            auto make_bf16_zero = [&](std::uint32_t w) {
                return ttnn::zeros(
                    ttnn::Shape({1, 1, static_cast<std::uint32_t>(kR), w}),
                    ttnn::DataType::BFLOAT16,
                    ttnn::Layout::TILE,
                    std::ref(dev));
            };

            const RecipeOptions rec_opts{.layers = layers, .top = false, .allocate_state = false};
            Buffers buffers(dev, kR);
            StepTables tables(dev, kR);
            const Precision prec{.hc = true};
            dense::Config cfg{};
            const dense::ShapeEnv shape_env{.device = dev, .R = kR, .config = cfg};
            SessionState session_state{};
            StageEnv env{
                .device = dev,
                .args = args,
                .weights = weights,
                .options = rec_opts,
                .buffers = buffers,
                .tables = tables,
                .R = kR,
                .precision = prec,
                .shape = shape_env,
                .state = session_state,
                .gr_fused = false};

            ttnn::Tensor in_attn = make_fp32(streams, 1.0F);
            ttnn::Tensor in_ffn = make_fp32(streams, 2.0F);

            // Shared pair: attn owns scratch (logical_di = 160), ffn shares and promotes di to 256.
            ttnn::Tensor sh_attn_x = make_bf16_zero(hidden);
            ttnn::Tensor sh_attn_x32 = make_fp32(hidden, 0.0F);
            ttnn::Tensor sh_attn_post = make_fp32(kPostWidth, 0.0F);
            ttnn::Tensor sh_ffn_x = make_bf16_zero(hidden);
            ttnn::Tensor sh_ffn_x32 = make_fp32(hidden, 0.0F);
            ttnn::Tensor sh_ffn_post = make_fp32(kPostWidth, 0.0F);

            auto sh_attn = make_gr_read(
                env,
                GrReadSpec{
                    .points = "attn",
                    .weights = "attn_hyper_connection.",
                    .top = false,
                    .in = in_attn,
                    .x = &sh_attn_x,
                    .x32 = sh_attn_x32,
                    .post = &sh_attn_post,
                    .share = nullptr});
            auto sh_ffn = make_gr_read(
                env,
                GrReadSpec{
                    .points = "ffn",
                    .weights = "mlp_hyper_connection.",
                    .top = false,
                    .in = in_ffn,
                    .x = &sh_ffn_x,
                    .x32 = sh_ffn_x32,
                    .post = &sh_ffn_post,
                    .share = sh_attn.get()});

            // Unshared references.
            ttnn::Tensor ref_attn_x = make_bf16_zero(hidden);
            ttnn::Tensor ref_attn_x32 = make_fp32(hidden, 0.0F);
            ttnn::Tensor ref_attn_post = make_fp32(kPostWidth, 0.0F);
            ttnn::Tensor ref_ffn_x = make_bf16_zero(hidden);
            ttnn::Tensor ref_ffn_x32 = make_fp32(hidden, 0.0F);
            ttnn::Tensor ref_ffn_post = make_fp32(kPostWidth, 0.0F);

            auto ref_attn = make_gr_read(
                env,
                GrReadSpec{
                    .points = "attn",
                    .weights = "attn_hyper_connection.",
                    .top = false,
                    .in = in_attn,
                    .x = &ref_attn_x,
                    .x32 = ref_attn_x32,
                    .post = &ref_attn_post,
                    .share = nullptr});
            auto ref_ffn = make_gr_read(
                env,
                GrReadSpec{
                    .points = "ffn",
                    .weights = "mlp_hyper_connection.",
                    .top = false,
                    .in = in_ffn,
                    .x = &ref_ffn_x,
                    .x32 = ref_ffn_x32,
                    .post = &ref_ffn_post,
                    .share = nullptr});

            REQUIRE_NOTHROW(sh_attn->run(0));
            REQUIRE_NOTHROW(sh_ffn->run(0));
            REQUIRE_NOTHROW(ref_attn->run(0));
            REQUIRE_NOTHROW(ref_ffn->run(0));
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto check_eq_nonzero = [](const ttnn::Tensor& got, const ttnn::Tensor& ref) {
                const std::vector<float> g = to_f32_vec(got);
                const std::vector<float> r = to_f32_vec(ref);
                REQUIRE(g.size() == r.size());
                CHECK(g == r);
                const bool any_nonzero = std::any_of(g.begin(), g.end(), [](float v) { return v != 0.0F; });
                CHECK(any_nonzero);
            };
            check_eq_nonzero(sh_attn_x32, ref_attn_x32);
            check_eq_nonzero(sh_attn_x, ref_attn_x);
            check_eq_nonzero(sh_attn_post, ref_attn_post);
            check_eq_nonzero(sh_ffn_x32, ref_ffn_x32);
            check_eq_nonzero(sh_ffn_x, ref_ffn_x);
            check_eq_nonzero(sh_ffn_post, ref_ffn_post);
        }
    }
}
