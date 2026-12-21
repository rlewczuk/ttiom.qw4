// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

// Exact Q8 code matmul (015-QW4-PERF/WEIGHTS/OP-Q8-CODE-MATMUL): signed int8 codes in 32x32 BFLOAT8_B kn
// tiles (1,088 B) plus one binary16 scale per (output, 32-K tile) in a 64 B strip per code tile.
constexpr std::uint32_t kQ8CodeTile = 32;
constexpr std::size_t kQ8CodeTileBytes = 1088;
constexpr std::size_t kQ8ScaleStripBytes = 64;
constexpr std::size_t kQ8ScaleWords = 32;
constexpr std::size_t kQ8BlockBytes = 34;  // GGML block_q8_0: binary16 d + 32 int8 q

// Shared exponents of the BFLOAT8_B code tiles: 133 gives q exactly for |q| <= 127; 134 gives q exactly when
// all 16 codes of the face-row group are even (so -128 is 64 * 2); 0 is an all-zero group.
constexpr std::uint8_t kQ8CodeExponentOne = 133;
constexpr std::uint8_t kQ8CodeExponentTwo = 134;

struct Q8CodeGeometry {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t banks = 0;
    std::uint32_t nt_per_bank = 0;
    std::uint32_t n_padded = 0;
    std::uint64_t useful_tiles = 0;
    std::uint64_t padded_tiles = 0;
    std::uint64_t useful_code_bytes = 0;
    std::uint64_t padded_code_bytes = 0;
    std::uint64_t useful_scale_bytes = 0;
    std::uint64_t padded_scale_bytes = 0;
    std::uint64_t useful_bytes = 0;
    std::uint64_t padded_bytes = 0;
};

// Geometry of a [K, N] weight chunk for `banks` DRAM banks; K and N must be positive multiples of 32.
Q8CodeGeometry q8_code_geometry(std::uint32_t k, std::uint32_t n, std::uint32_t banks);

// Validates that a packed chunk has exactly the bank-local padded code and scale byte sizes.
Q8CodeGeometry q8_code_checked_bytes(
    std::uint32_t k, std::uint32_t n, std::uint32_t banks, std::uint64_t code_bytes, std::uint64_t scale_bytes);

// Bank-local index (nl * banks * kt + bank * kt + k_tile) of the logical tile (k_tile, n_tile).
std::uint64_t q8_code_packed_tile_index(std::uint32_t k_tile, std::uint32_t n_tile, const Q8CodeGeometry& geom);

// Exact binary16 <-> float helpers (zero, subnormal, normal, inf, NaN, sign).
float q8_widen_binary16(std::uint16_t bits);
std::uint16_t q8_narrow_binary16_rne(float value);

struct Q8CodeMatmulConfig {
    DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t m_live = 1;
    std::uint32_t cores_per_bank = 0;
    std::uint32_t blk_k = 0;
    std::uint32_t ring_depth = 0;
};

struct Q8CodeMatmulPlan {
    DenseStreamPlan dense;
    Q8CodeGeometry geometry;
    std::uint64_t code_ring_bytes = 0;
    std::uint64_t scale_ring_bytes = 0;
    std::uint64_t l1_bytes = 0;
};

// Plans the Q8 code matmul: BankLocalNMajor layout, HiFi4, BF16/FP32 x and out; includes the FP32 scale CB in
// the blk_k / ring_depth L1 search.
Q8CodeMatmulPlan plan_q8_code_matmul(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const Q8CodeMatmulConfig& cfg = {},
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16,
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16);

// Memory configs of the code tensor ([nt_per_bank * 32, banks * K], BFLOAT8_B TILE, WIDTH_SHARDED DRAM) and
// scale tensor ([1, 1, nt_per_bank, banks * kt * 32], UINT16 ROW_MAJOR, WIDTH_SHARDED DRAM).
tt::tt_metal::MemoryConfig q8_code_weight_memory_config(const Q8CodeMatmulPlan& plan, ttnn::MeshDevice& dev);
tt::tt_metal::MemoryConfig q8_code_scale_memory_config(const Q8CodeMatmulPlan& plan, ttnn::MeshDevice& dev);

enum class Q8CodeError : std::uint8_t {
    NonRepresentableGroup,  // -128 in a face-row group with an odd code
    NonFinite,              // non-finite BF16 input
    ScaleOverflow,          // binary16 scale overflows to inf
    ScaleUnderflow,         // non-zero group's binary16 scale rounds to zero
    BadSize,                // dimension or buffer size mismatch
};

// Packs raw GGML Q8_0 blocks W [N, K] (row-major: row n has k/32 34-byte blocks) into bank-local padded code
// tiles and scale strips. Validates every group before writing; on error leaves both outputs untouched.
std::optional<Q8CodeError> pack_q8_0_bank_local(
    std::span<const std::byte> raw_blocks,
    std::uint32_t k,
    std::uint32_t n,
    std::uint32_t banks,
    std::span<std::byte> code,
    std::span<std::byte> scale);

// Packs BF16 W [K, N] (row-major, raw bf16 bits) into bank-local padded code tiles and scale strips:
// per 32-K group amax/127 -> RNE binary16 scale, nearest-even signed codes clamped to +/-127, zero groups as
// d = 0 / codes 0. Validates before writing; on error leaves both outputs untouched.
std::optional<Q8CodeError> pack_bf16_bank_local(
    std::span<const std::uint16_t> bf16_kn,
    std::uint32_t k,
    std::uint32_t n,
    std::uint32_t banks,
    std::span<std::byte> code,
    std::span<std::byte> scale);

// Bank-local permutation of logical [kt, nt] 64-byte scale strips (same permutation as pack_bank_local_nmajor_inplace).
void pack_q8_code_scales_bank_local_inplace(
    std::span<std::byte> strips, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks);

// Host readers of the packed layout.
std::int8_t q8_read_code(std::span<const std::byte> tile, std::uint32_t i, std::uint32_t j);
void q8_decode_tile(std::span<const std::byte> tile, std::span<std::int8_t> out_32x32);
std::uint16_t q8_read_scale_word(std::span<const std::byte> scale_bytes, std::uint64_t strip_index, std::uint32_t j);

// Reader over one packed chunk's code bytes and scale bytes.
class Q8CodeReader {
public:
    Q8CodeReader(
        std::span<const std::byte> code_bytes, std::span<const std::byte> scale_bytes, Q8CodeGeometry geometry);

    std::int8_t code(std::uint32_t k_tile, std::uint32_t n_tile, std::uint32_t i, std::uint32_t j) const;
    std::uint16_t scale_bits(std::uint32_t k_tile, std::uint32_t n_tile, std::uint32_t j) const;
    float scale(std::uint32_t k_tile, std::uint32_t n_tile, std::uint32_t j) const;
    void decode_code_tile(std::uint32_t k_tile, std::uint32_t n_tile, std::span<std::int8_t> out_32x32) const;
    // Dequantized W [K, N] in fp32, row-major.
    std::vector<float> dequantize() const;

private:
    std::span<const std::byte> code_;
    std::span<const std::byte> scale_;
    Q8CodeGeometry geom_;
};

// out = x @ dequantize(code, scale), on device. x/out are TILE tensors on the same device as the packed
// code/scale tensors; R > 32 (a multiple of 32, interleaved x/out) runs as internal 32-row batches.
void q8_code_matmul(
    const ttnn::Tensor& x,
    const ttnn::Tensor& code,
    const ttnn::Tensor& scale,
    const ttnn::Tensor& out,
    const Q8CodeMatmulConfig& cfg = {});

}  // namespace ttiom::ops
