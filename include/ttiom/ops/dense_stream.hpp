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

namespace ttiom::ops {

enum class DenseStreamLayout : std::uint8_t {
    BankLocalNMajor,  // WIDTH_SHARDED DRAM: [nt_per_bank * 32, banks * K], N-major per bank
    RotatingBank,     // INTERLEAVED DRAM: [K, N], worker-major rotating-bank K-groups
};

enum class DenseStreamPlacement : std::uint8_t {
    Direct16c,  // 2 cores/bank across 8 distinct DRAM-optimal rows
    Spread10,   // 2-3 cores/bank spread across all compute rows + West/East edges
};

enum class WeightFormat : std::uint8_t {
    Bf16,
    Bfp8B,
    Bfp4B,
    Q8Code,  // extension point for OP-Q8-CODE-MATMUL (int8 codes in bfp8_b tiles + per-(n,k) scale)
};

struct DenseStreamDeviceInfo {
    std::uint32_t banks = 8;
    std::uint32_t grid_x = 11;
    std::uint32_t grid_y = 10;
    std::uint64_t l1_available_bytes = 1200ULL << 10;
    std::vector<tt::tt_metal::CoreCoord> optimal_dram_workers;
};

struct DenseStreamConfig {
    DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t m_live = 1;          // active decode rows in [1, 32]; <= 4 uses live-face row reads
    std::uint32_t cores_per_bank = 0;  // 0 = auto (2 for Direct16c, 3 for Spread10)
    std::uint32_t blk_k = 0;           // 0 = auto-selected to divide kt and fit L1
    std::uint32_t ring_depth = 0;      // 0 = auto-selected in [3, 6]
    std::uint32_t group_k_tiles = 4;   // RotatingBank K-group size (default 4)
    bool use_trid_ring = false;        // default false (plain barrier per chunk, immune to short-job TRID bug)
    std::optional<WeightFormat> weight_format = std::nullopt;  // inferred from weight dtype when unset
};

struct DenseStreamPlan {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t kt = 0;
    std::uint32_t nt = 0;
    std::uint32_t banks = 0;
    std::uint32_t nt_per_bank = 0;
    std::uint32_t n_padded = 0;
    std::uint32_t cores_per_bank = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t blk_k = 0;
    std::uint32_t chunks_per_n = 0;
    std::uint32_t ring_depth = 0;
    std::uint32_t group_k_tiles = 4;
    std::uint32_t cols_per_worker = 0;
    std::uint32_t m_live = 1;
    DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    WeightFormat weight_format = WeightFormat::Bf16;
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool use_trid_ring = false;
    std::uint64_t cb_bytes = 0;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_n_start;
    std::vector<std::uint32_t> core_n_end;
    std::vector<std::uint32_t> core_out_tile_base;
};

// Queries device DRAM bank count, compute grid, available L1, and NOC_0 optimal DRAM workers.
DenseStreamDeviceInfo dense_stream_device_info(ttnn::MeshDevice& dev);

// Selects worker cores according to placement policy (Direct16c or Spread10).
// Returns banks * cores_per_bank cores ordered bank 0's group, bank 1's group, ...
std::vector<tt::tt_metal::CoreCoord> select_cores(
    const DenseStreamDeviceInfo& dev, DenseStreamPlacement placement, std::uint32_t cores_per_bank);

// Builds and validates a DenseStreamPlan on host without opening a device.
DenseStreamPlan plan_dense_stream(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const DenseStreamConfig& cfg = {},
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16,
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16,
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16);

// DRAM memory config for packed weights (WIDTH_SHARDED for BankLocalNMajor, INTERLEAVED for RotatingBank).
tt::tt_metal::MemoryConfig weight_memory_config(const DenseStreamPlan& plan, ttnn::MeshDevice& dev);

// Optional zero-copy L1-sharded memory configs for x (HEIGHT_SHARDED replicated) and out (WIDTH_SHARDED).
tt::tt_metal::MemoryConfig input_l1_memory_config(const DenseStreamPlan& plan);
tt::tt_metal::MemoryConfig output_l1_memory_config(const DenseStreamPlan& plan);

// In-place host tile packers (cycle-following permutation, 1-tile scratch + visited bitset).
// BankLocalNMajor: `tiles` has size kt * banks * ceil(nt / banks) * tile_bytes; first kt * nt tiles are
// [kt, nt] row-major tile order, trailing padding tiles are zeroed in unused bank slots.
void pack_bank_local_nmajor_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks);
void unpack_bank_local_nmajor_inplace(
    std::span<std::byte> tiles, std::size_t tile_bytes, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks);

// RotatingBank: `tiles` has size kt * nt * tile_bytes, [kt, nt] row-major tile order <-> rotating-bank layout.
void pack_rotating_bank_inplace(
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t kt,
    std::uint32_t nt,
    std::uint32_t banks,
    std::uint32_t group_k_tiles,
    std::uint32_t cols_per_worker);
void unpack_rotating_bank_inplace(
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t kt,
    std::uint32_t nt,
    std::uint32_t banks,
    std::uint32_t group_k_tiles,
    std::uint32_t cols_per_worker);

// Executes out = x @ W using Blackhole bank-order dense weight streaming.
// - For M <= 32 (one tile row), runs the streaming kernels on `w` (packed per cfg.layout).
// - For M > 32 (prefill), routes to interleaved ttnn::matmul when `w` is INTERLEAVED (unpacked),
//   or throws std::invalid_argument on decode-only packed weights.
// - `scales`: optional per-(n, k) scale tensor reserved for WeightFormat::Q8Code (OP-Q8-CODE-MATMUL).
void dense_stream(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w,
    const ttnn::Tensor& out,
    const DenseStreamConfig& cfg = {},
    std::optional<ttnn::Tensor> scales = std::nullopt);

}  // namespace ttiom::ops
