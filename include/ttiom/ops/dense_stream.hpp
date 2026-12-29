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

enum class DenseStreamRowMode : std::uint8_t {
    Decode,  // rows == 0 or rows <= 32: one 32-row tile with m_live live rows
    Chunk,   // rows > 32: every row covered by tile_rows = ceil(rows / 32) tile rows
};

struct DenseStreamSplitTask {
    std::uint32_t core = 0;  // index into DenseStreamPlan::cores
    std::uint32_t bank = 0;
    std::uint32_t n_local = 0;       // valid local N tile in the bank's packed shard
    std::uint32_t global_n = 0;      // logical N tile in [0, nt)
    std::uint32_t partition = 0;     // K partition in [0, split_k)
    std::uint32_t k_start = 0;       // first K tile of this partition
    std::uint32_t k_end = 0;         // one past the last K tile of this partition
    std::uint32_t reducer_core = 0;  // core index of the output tile's final writer
    std::uint32_t reducer_slot = 0;  // CB_RECV slot index on the reducer core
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

enum class DenseStreamSchedule : std::uint8_t { Default, Ascending, TwoReaders };

struct DenseStreamConfig {
    DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t m_live = 1;          // active decode rows in [1, 32]; <= 4 uses live-face row reads
    std::uint32_t cores_per_bank = 0;  // 0 = auto (2 for Direct16c, 3 for Spread10)
    std::uint32_t blk_k = 0;           // 0 = auto-selected to divide kt and fit L1 (unsplit decode only)
    std::uint32_t ring_depth = 0;      // 0 = auto-selected in [3, 6]; must be in [2, 8] when non-zero
    std::uint32_t group_k_tiles = 4;   // RotatingBank K-group size (default 4)
    bool use_trid_ring = false;        // unsplit decode only; default false (immune to short-job TRID bug)
    std::uint32_t split_k = 1;         // disjoint K partitions per logical output tile (BankLocalNMajor decode)
    std::uint32_t accum_k_block = 0;   // K-tile block accumulation size; 0 keeps whole-K sequential DEST
                                       // (BankLocalNMajor unsplit decode only; rejected for Chunk/Rotating/split-K)
    std::uint32_t reader_noc = 0;      // NOC used by weight/unpack reads
    std::uint32_t writer_noc = 1;      // NOC used by activation fanout, partial sends and output writes
    std::optional<WeightFormat> weight_format = std::nullopt;  // inferred from weight dtype when unset
    DenseStreamSchedule schedule = DenseStreamSchedule::Default;
};

struct DenseStreamPlan {
    bool stream_x = false;                    // one cyclic column per worker, live X faces in weight burst order
    std::vector<std::uint32_t> core_k_start;  // first K tile of each unsplit worker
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
    std::uint32_t rows = 0;
    std::uint32_t tile_rows = 1;
    DenseStreamRowMode row_mode = DenseStreamRowMode::Decode;
    std::uint32_t split_k = 1;
    std::uint32_t accum_k_block = 0;
    std::uint32_t reader_noc = 0;
    std::uint32_t writer_noc = 1;
    DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    WeightFormat weight_format = WeightFormat::Bf16;
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool use_trid_ring = false;
    // Circular-buffer byte sizes and peak call-local DRAM scratch (0 for direct decode and chunk paths).
    std::uint64_t cb_bytes = 0;
    std::uint64_t cb_in0 = 0;
    std::uint64_t cb_w = 0;
    std::uint64_t cb_part = 0;
    std::uint64_t cb_recv = 0;
    std::uint64_t cb_out = 0;
    std::uint64_t scratch_bytes = 0;
    // Chunk-mode (M > 32, BankLocalNMajor) 2D-multicast tiling parameters.
    std::uint32_t chunk_grid_x = 0;
    std::uint32_t chunk_grid_y = 0;
    std::uint32_t chunk_per_core_m = 0;
    std::uint32_t chunk_per_core_n = 0;
    std::uint32_t chunk_out_block_h = 0;
    std::uint32_t chunk_out_block_w = 0;
    std::uint32_t chunk_subblock_h = 0;
    std::uint32_t chunk_subblock_w = 0;
    std::uint32_t chunk_in0_block_w = 0;
    std::vector<tt::tt_metal::CoreCoord> cores;
    std::vector<std::uint32_t> core_bank;
    std::vector<std::uint32_t> core_n_start;
    std::vector<std::uint32_t> core_n_end;
    std::vector<std::uint32_t> core_out_tile_base;
    // Split-K assignment: tasks are grouped per core in [core_task_begin, core_task_end).
    std::vector<DenseStreamSplitTask> split_tasks;
    std::vector<std::uint32_t> core_task_begin;
    std::vector<std::uint32_t> core_task_end;
    // For each core, the global N tiles it reduces and finally writes, ascending; empty if not a reducer.
    std::vector<std::vector<std::uint32_t>> core_reduce_n;
    std::vector<std::uint32_t> core_recv_slots;          // core_reduce_n[c].size() * split_k
    std::vector<std::uint32_t> reducer_core_index;       // [nt] -> core index of the output tile's final writer
    std::vector<tt::tt_metal::CoreCoord> reducer_cores;  // [nt] -> CoreCoord of the output tile's final writer
};

// Queries device DRAM bank count, compute grid, available L1, and NOC_0 optimal DRAM workers.
DenseStreamDeviceInfo dense_stream_device_info(ttnn::MeshDevice& dev);

// Selects worker cores according to placement policy (Direct16c or Spread10).
// Returns banks * cores_per_bank cores ordered bank 0's group, bank 1's group, ...
std::vector<tt::tt_metal::CoreCoord> select_cores(
    const DenseStreamDeviceInfo& dev, DenseStreamPlacement placement, std::uint32_t cores_per_bank);

// Row mode selected for a row extent; 0 means one decode tile whose live rows come from cfg.m_live.
DenseStreamRowMode dense_stream_row_mode(std::uint32_t rows);

// Host-only capability query: whether dense_stream supports this config, dtypes and row extent.
bool dense_stream_supported(
    const DenseStreamConfig& cfg,
    ttnn::DataType x_dtype,
    ttnn::DataType w_dtype,
    ttnn::DataType out_dtype,
    std::uint32_t rows = 0);

// Builds and validates a DenseStreamPlan on host without opening a device.
DenseStreamPlan plan_dense_stream(
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    const DenseStreamConfig& cfg = {},
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16,
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16,
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16,
    std::uint32_t rows = 0);

// Host-only validator of a physical weight tensor shape for the planned packed layout and dtype.
// Throws std::invalid_argument on an unsupported layout/format or a malformed packed shape.
void validate_dense_stream_weight_shape(
    const DenseStreamConfig& cfg,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    ttnn::DataType w_dtype,
    std::uint32_t w_rows,
    std::uint32_t w_cols,
    std::uint32_t rows = 0);

// DRAM memory config for packed weights (WIDTH_SHARDED for BankLocalNMajor, INTERLEAVED for RotatingBank).
tt::tt_metal::MemoryConfig weight_memory_config(const DenseStreamPlan& plan, ttnn::MeshDevice& dev);

// For stream_x plans, x may also be a 32x4096 tiled L1 tensor with eight row-major 32x512 width shards.
// Optional zero-copy L1-sharded memory configs for x (HEIGHT_SHARDED replicated or WIDTH_SHARDED across plan.cores)
// and out (WIDTH_SHARDED).
tt::tt_metal::MemoryConfig input_l1_memory_config(const DenseStreamPlan& plan);
tt::tt_metal::MemoryConfig input_width_sharded_l1_memory_config(const DenseStreamPlan& plan);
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
// - For M <= 32 (one tile row), runs the streaming kernels on `w` (packed per cfg.layout), including the
//   split-K (cfg.split_k > 1) and matched K-block (cfg.accum_k_block) decode paths.
// - For M > 32 (prefill, Chunk rows):
//   * packed BankLocalNMajor BF16/BFP8_b weights: runs direct 2D-multicast chunk matmul over the bank-local
//     weight shards with matched K-block FP32 accumulation and zero DRAM scratch (`scratch_bytes == 0`);
//   * unpacked INTERLEAVED weights: routes directly to ttnn::linear with dense::matmul_config(cfg.fidelity);
//   * rejects RotatingBank, unsupported packed combinations (Bfp4B/Q8Code, other dtypes), non-INTERLEAVED
//     `x`/`out`, cfg.split_k > 1 and cfg.accum_k_block != 0 with std::invalid_argument.
// - `scales`: optional per-(n, k) scale tensor reserved for WeightFormat::Q8Code (OP-Q8-CODE-MATMUL).
void dense_stream(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w,
    const ttnn::Tensor& out,
    const DenseStreamConfig& cfg = {},
    std::optional<ttnn::Tensor> scales = std::nullopt);

}  // namespace ttiom::ops
