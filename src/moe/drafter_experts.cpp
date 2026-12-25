// SPDX-License-Identifier: Apache-2.0

#include "ttiom/moe/drafter_experts.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/tensor_spec.hpp>
#include <ttnn/tensor/types.hpp>

#include "cache/bfp8_coded.hpp"
#include "cache/device_slot_writer.hpp"
#include "cache/expert_table.hpp"
#include "cache/mxfp4_coded.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

namespace ttiom {

namespace {

constexpr std::array<Matrix, 3> kMatrices = {Matrix::gate, Matrix::up, Matrix::down};
const char* const kNames[3] = {"gate", "up", "down"};

void check(const GgufSet& source, const moe::MoeShape& shape) {
    auto refuse = [](const std::string& what) { throw std::invalid_argument("DrafterExperts: " + what); };
    if (shape.drafter_layers != 1) {
        refuse("the MoeShape has drafter_layers " + std::to_string(shape.drafter_layers) + ", not 1");
    }
    const std::optional<int> layer = source.drafter_layer();
    if (!layer) {
        refuse("the source has no Drafter layer");
    }
    if (*layer != shape.backbone_layers) {
        refuse(
            "the source's Drafter layer is " + std::to_string(*layer) + ", the MoeShape's Backbone has " +
            std::to_string(shape.backbone_layers) + " layers");
    }
    if (shape.experts <= 0 || shape.experts > std::numeric_limits<std::uint16_t>::max()) {
        refuse(
            "the MoeShape has " + std::to_string(shape.experts) + " experts, outside [1, " +
            std::to_string(std::numeric_limits<std::uint16_t>::max()) + "]");
    }
    if (source.experts() != shape.experts || source.hidden_size() != static_cast<std::uint64_t>(shape.dim) ||
        source.intermediate_size() != static_cast<std::uint64_t>(shape.inter)) {
        refuse(
            "the source has " + std::to_string(source.experts()) + " experts of " +
            std::to_string(source.hidden_size()) + " x " + std::to_string(source.intermediate_size()) +
            ", the MoeShape " + std::to_string(shape.experts) + " of " + std::to_string(shape.dim) + " x " +
            std::to_string(shape.inter));
    }
}

}  // namespace

DrafterExperts::DrafterExperts(ttnn::MeshDevice& device, const GgufSet& source, const moe::MoeShape& shape) {
    namespace cd = cache::detail;
    check(source, shape);
    layer_ = *source.drafter_layer();
    form_ = form_of(source);
    const bool mxfp4 = form_.mode == moe::DeviceMode::bfp4_b;
    const std::array<cd::MatrixKind, 3> kinds = cd::layer_kinds(source, layer_, mxfp4);

    // The Expert Cache's slot layout: [1, experts, P, page_words] UINT32 ROW_MAJOR (144 words for bfp4_b, 272 for
    // coded/bfp8).
    const auto count = static_cast<std::uint32_t>(shape.experts);
    const tt::tt_metal::TensorLayout layout(
        tt::tt_metal::DataType::UINT32,
        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
        tt::tt_metal::MemoryConfig{});
    std::vector<SlotTensors> tensors(1);
    tensors[0].count = static_cast<std::uint16_t>(count);
    std::vector<std::array<std::uint64_t, 3>> matrix_bytes(1);
    for (int m = 0; m < 3; ++m) {
        const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, count, kinds[m].pages, kinds[m].page_words()}), layout);
        try {
            (m == 0   ? tensors[0].gate
             : m == 1 ? tensors[0].up
                      : tensors[0].down) = ttnn::create_device_tensor(spec, &device);
        } catch (const std::exception& e) {
            throw std::runtime_error(
                "DrafterExperts: cannot allocate " + std::to_string(count) + " " + kNames[m] + " slots: " + e.what());
        }
        matrix_bytes[0][m] = kinds[m].bytes();
        bytes_ += std::uint64_t{count} * kinds[m].bytes();
    }

    // One-shot fill: no slot was ever read, so DeviceSlotWriter's write_contiguous and finish suffice (no
    // E_free/E_ready). Matrix-major contiguous batches (up to kBatch same-shard experts per O_DIRECT read and CQ1
    // upload) with double-buffered host output overlap each CQ1 DMA with the next batch's read and conversion.
    cd::DeviceSlotWriter writer(device, tensors, matrix_bytes);
    io::AlignedBuffer in;
    std::array<std::vector<std::byte>, 2> batch_out;
    int buf_idx = 0;
    bool pending = false;
    struct DrainGuard {
        cd::DeviceSlotWriter& writer;
        bool& pending;
        ~DrainGuard() {
            if (pending) {
                try {
                    writer.finish();
                } catch (...) {
                }
            }
        }
    } drain{writer, pending};
    constexpr int kBatch = 16;
    for (int m = 0; m < 3; ++m) {
        const cd::MatrixKind& k = kinds[m];
        for (int first_e = 0; first_e < shape.experts;) {
            const FileRange s0 = source.expert_slice(layer_, kMatrices[m], first_e);
            int run = 1;
            while (run < kBatch && first_e + run < shape.experts) {
                const FileRange s = source.expert_slice(layer_, kMatrices[m], first_e + run);
                if (s.file != s0.file || s.size != s0.size ||
                    s.offset != s0.offset + static_cast<std::uint64_t>(run) * s0.size) {
                    break;
                }
                ++run;
            }
            const FileRange batch_range{
                .file = s0.file, .offset = s0.offset, .size = static_cast<std::uint64_t>(run) * s0.size};
            const std::span<const std::byte> raw_batch = source.read(batch_range, in);
            const std::size_t out_bytes = static_cast<std::size_t>(run) * k.bytes();
            std::vector<std::byte>& cur_out = batch_out[static_cast<std::size_t>(buf_idx)];
            cur_out.resize(out_bytes);
            if (gguf::is_card_type(k.type) && s0.size == k.bytes()) {
                std::memcpy(cur_out.data(), raw_batch.data(), out_bytes);
            } else {
                for (int i = 0; i < run; ++i) {
                    const std::span<const std::byte> raw =
                        raw_batch.subspan(static_cast<std::size_t>(i) * s0.size, s0.size);
                    const std::span<std::byte> dst =
                        std::span<std::byte>(cur_out).subspan(static_cast<std::size_t>(i) * k.bytes(), k.bytes());
                    const std::string where = "DrafterExperts: blk." + std::to_string(layer_) + ".ffn_" + kNames[m] +
                                              "_exps.weight[" + std::to_string(first_e + i) + "]";
                    if (gguf::is_card_type(k.type)) {
                        std::memcpy(dst.data(), raw.data(), k.bytes());
                    } else if (mxfp4) {
                        if (const auto err = cd::mxfp4_strips_to_coded(raw, dst, k.cols)) {
                            throw std::runtime_error(
                                where + ": row " + std::to_string(err->row) + " block " + std::to_string(err->block) +
                                ": MXFP4 scale " + std::to_string(err->scale) + " out of range");
                        }
                    } else if (const auto err = cd::bfp8_strips_from_gguf(k.type, raw, dst, k.cols)) {
                        throw std::runtime_error(
                            where + ": row " + std::to_string(err->row) + " column " + std::to_string(err->face_col) +
                            ": exponent " + std::to_string(err->exp) + " out of the bfp8_b range");
                    }
                }
            }
            if (pending) {
                writer.finish();  // drain the previous batch before its buffer is reused by the next iteration
                pending = false;
            }
            writer.write_contiguous(
                0, m, static_cast<std::uint16_t>(first_e), static_cast<std::uint16_t>(run), k.bytes(), cur_out);
            pending = true;
            buf_idx ^= 1;
            first_e += run;
        }
    }
    if (pending) {
        writer.finish();
        pending = false;
    }
    slots_ = std::move(tensors[0]);
}

DrafterExperts::~DrafterExperts() = default;

moe::DeviceForm DrafterExperts::form_of(const GgufSet& source) {
    const std::optional<int> layer = source.drafter_layer();
    if (!layer) {
        throw std::invalid_argument("DrafterExperts: the source has no Drafter layer");
    }
    const gguf::Type t0 = source.expert_type(*layer, Matrix::gate);
    if (t0 == gguf::Type::TTIOM_BFP4_B) {
        return {.hot = static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul), .mode = moe::DeviceMode::bfp4_native};
    }
    if (t0 == gguf::Type::TTIOM_MXFP4_CODED) {
        return {.hot = &ops::mxfp4_matmul, .mode = moe::DeviceMode::bfp4_b};
    }
    if (t0 == gguf::Type::TTIOM_BFP8_B) {
        return {.hot = &ops::bfp8_slot_matmul, .mode = moe::DeviceMode::bfp8_b};
    }
    bool mxfp4 = true;
    for (const Matrix m : kMatrices) {
        mxfp4 = mxfp4 && source.expert_type(*layer, m) == gguf::Type::MXFP4;
    }
    return mxfp4 ? moe::DeviceForm{.hot = &ops::mxfp4_matmul, .mode = moe::DeviceMode::bfp4_b}
                 : moe::DeviceForm{.hot = &ops::bfp8_slot_matmul, .mode = moe::DeviceMode::bfp8_b};
}

}  // namespace ttiom
