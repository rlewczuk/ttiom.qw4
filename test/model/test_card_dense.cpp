// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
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

#include "dense/memory_report.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "model/dense/args.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/recipe.hpp"
#include "support/temp_dir.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/card.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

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
                        const std::uint8_t sm = tile[64U + (face * 256U) + (r * 16U) + c];
                        const int q = (sm & 0x80U) != 0U ? -static_cast<int>(sm & 0x7FU) : static_cast<int>(sm & 0x7FU);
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

    // Top tensors.
    add_std("token_embd.weight", gguf::Type::BF16, {kHidden, kVocab});
    add_card_2d("output.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kVocab, /*bank_local=*/false);
    add_std("output_hc_norm.weight", gguf::Type::F32, {kKHc});
    add_card_2d("output_hc_down.weight", gguf::Type::TTIOM_BFP8_B, kKHc, kHcLowrank);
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
            add_card_2d(pfx + hc + "_down_inject.weight", gguf::Type::TTIOM_BFP8_B, kKHc, kHcLowrank + 32U * kHcCount);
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
            add_card_2d(pfx + "ple_key.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kKHc);
            add_card_2d(pfx + "ple_value.weight", gguf::Type::TTIOM_BFP8_B, kHidden, kHidden);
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
    count_u32("ttiom.card.layout_version", 1);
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
            /*gr_fused=*/false,
            /*gdn_proj=*/true,
            /*qsa_fused=*/false,
            /*shared_expert_bank_order=*/false);
        dense::GgufUploadPlan upload_plan;
        upload_plan.top = {"lm_head.weight"};
        for (const auto& spec : plan.tensors) {
            const std::string_view n = spec.internal_name;
            if (n == "lm_head.weight" || n == "layers.0.attn_hyper_connection.hc_norm.weight" ||
                n == "layers.0.attn_hyper_connection.down_inject.weight" ||
                n == "layers.0.attn_hyper_connection.input_mix_weight_up.weight" || n == "layers.0.mlp.gate.weight" ||
                n == "layers.0.mlp.shared_expert.gate_proj.weight" || n == "layers.0.linear_attn.in_proj_a.weight") {
                upload_plan.tensors.push_back(spec);
            }
        }

        const std::vector<int> layers{0};
        const dense::Weights weights(dev, set, sharded, upload_plan, layers, /*top=*/true);
        CHECK(weights.has_layer(0));
        CHECK(weights.has_top());
        CHECK(!weights.top_chunks("lm_head.weight").empty());

        // 1. TTIOM_BFP8_B interleaved dense tensor device matmul vs independent file decode (not to_f32_vec(w)).
        {
            const ttnn::Tensor& w = weights.at(0, "attn_hyper_connection.input_mix_weight_up.weight");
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
            const std::vector<float> w_ref = decode_card_dense_from_file(set, "blk.0.hc_attn_up.weight", K, N);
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
        CHECK_FALSE(recipe.engram_fused());
        CHECK_FALSE(recipe.gr_fused());
        CHECK_FALSE(recipe.qsa_fused());

        ttnn::MeshDevice& dev = test::dense::device();
        dense::Context ctx{.device = dev};
        ctx.gguf = &set;
        ctx.engram_layers = {1};
        dense::MemoryReport report{};
        REQUIRE_NOTHROW(recipe.load(ctx, report));

        const dense::Weights& w = recipe.weights();
        CHECK(w.has_layer(1));
        CHECK(w.has_layer(3));
        // Unfused Engram key/value projections present.
        CHECK(w.at(1, "ple.key_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(w.at(1, "ple.value_proj.weight").dtype() == ttnn::DataType::BFLOAT8_B);
        // Unfused GR down_inject plan [8192, 384] (hc_lowrank=256 + 32*hc_count=128; DRAM-sharded pads to 512).
        const auto& gr_di_plan = w.plan("layers.1.attn_hyper_connection.down_inject.weight");
        CHECK(gr_di_plan.rows == 8192U);
        CHECK(gr_di_plan.cols == 384U);
        const auto& gr_di = w.at(1, "attn_hyper_connection.down_inject.weight");
        CHECK(gr_di.logical_shape()[-2] == 8192U);
        CHECK(gr_di.logical_shape()[-1] == 512U);
        // BankOrder dense_stream (linear_attn.out_proj + self_attn.o_proj) and Q8Code shared_expert loaded cleanly.
        CHECK(w.plan("layers.1.linear_attn.out_proj.weight").layout.kind == dense::LayoutKind::BankOrder);
        CHECK(w.plan("layers.3.self_attn.o_proj.weight").layout.kind == dense::LayoutKind::BankOrder);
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
}
