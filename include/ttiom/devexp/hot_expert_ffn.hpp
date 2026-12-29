// SPDX-License-Identifier: Apache-2.0

// The Hot Experts' FFN of one layer on the device (002-ENGINE/DEVEXP): for each row, the gate-weighted sum of its
// Hot picks' expert outputs, computed from the Expert Cache's Coded Form slot tensors, its GEMMs the DeviceForm's Hot
// kernel (ttiom::ops::mxfp4_matmul or bfp8_slot_matmul) over the run's Coded Pack's pages. A host part writes the pick
// tables (MoE route) and a device part enqueues the FFN (MoE hot); docs/architecture.md §§ 1.5, 3.4, 4.3, 5.2, 5.4.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/route_topk.hpp"

namespace ttiom {

struct HotPick {
    std::int32_t row;
    std::int16_t expert;
    std::int16_t slot;
    float weight;
};

class HotExpertFfn {
public:
    // Shared Expert inputs for Layout 2b (ops::expert_down_with_shared / ops::bfp4_expert_down_with_shared)
    // concurrent dispatch on compact MXFP4 or bfp4_native R == 32.
    struct SharedExpertInput {
        const ttnn::Tensor* x = nullptr;
        const ttnn::Tensor* w_gate = nullptr;
        const ttnn::Tensor* w_up = nullptr;
        const ttnn::Tensor* w_down = nullptr;
        const ttnn::Tensor* shared_gate = nullptr;
        ttnn::Tensor* out = nullptr;
        std::uint32_t m_live = 1U;
        bool allow_half_live = true;
        std::optional<tt::tt_metal::MathFidelity> fidelity = std::nullopt;
        std::optional<ops::WeightFormat> weight_format = std::nullopt;
        const ttnn::Tensor* w_gate_scales = nullptr;
        const ttnn::Tensor* w_up_scales = nullptr;
        const ttnn::Tensor* w_down_scales = nullptr;
    };
    // Fixed buffers for the 32-row shape and for max_rows rows with shape.k picks each (max_rows:
    // dense::Config::chunk_tokens, DENSE's prefill rows; a multiple of 32), at the shape's dims (multiples of 64) and
    // clamp (swiglu_limit; 0: none), its GEMMs on hot (the DeviceForm's).
    HotExpertFfn(
        ttnn::MeshDevice& device,
        const moe::MoeShape& shape,
        moe::HotKernel hot,
        int max_rows,
        bool fused_experts = false);
    HotExpertFfn(const HotExpertFfn&) = delete;
    HotExpertFfn& operator=(const HotExpertFfn&) = delete;
    ~HotExpertFfn();

    // Bytes allocate_scan() takes for a largest layer of `slots` slots at the shape, at the p150a's 8 DRAM banks, each
    // buffer in whole bank rows (32 rows × (6 inter + 4 dim) B per slot where its pages are whole bank rows: 1,097,728
    // B at larger shapes; more where they are not or 2 · inter > dim: 112 KiB at the mini Qwen's 64 / 64 with 1 to 4
    // slots), plus, under a Hot kernel other than mxfp4_matmul (whose grouped mode reads one shared x), the largest
    // compact bucket's G copies of x where a layer of `slots` has it (G × 32 rows × 2 dim B: up to 16 MiB at Qwen's
    // G = 128); MOE sizes the Expert Cache budget with it before Policy::initial() settles (ARCH § 4.3).
    static std::uint64_t scan_bytes(const moe::MoeShape& shape, int slots, moe::HotKernel hot);
    // The DRAM one set of the prefill shape's flat pick tables takes for a largest layer of `slots` slots, in the
    // Expert Cache budget's unit (free bytes per bank × banks); 0 at max_rows 32 or 0 slots. A Prefill Sweep's
    // W_max − 1 extra sets come out of the budget with the scan outputs (ARCH §§ 4.3, 4.4).
    std::uint64_t prefill_table_bytes(int slots) const;
    // After Policy::initial(), before the ExpertCache constructor, once: the scan outputs for the largest slots[l],
    // the per-layer pick tables and `prefill_sets` sets of the prefill shape's flat tables (one per Prefill Sweep
    // chunk), zero-filled. max_compact_buckets >= 0 caps the number of compact buckets kept per layer (e.g. 1 for
    // Drafter: G = 8 + scan); < 0 keeps all compact buckets.
    void allocate_scan(std::span<const std::uint16_t> slots, int prefill_sets = 1, int max_compact_buckets = -1);

    // Host part (MoE route): writes layer's pick tables on CQ0; R = 32 or max_rows. At R = 32 it also chooses the
    // layer's variant for the next enqueue (variant()): the smallest compact bucket >= distinct picked slots where
    // the layer has it, else the scan, and writes only the chosen variant's tables. Each pick's slot is below the
    // layer's slots, each (row, slot) at most once, rows below R, and at R = max_rows at most k picks per row;
    // otherwise std::invalid_argument, before any table changes. At max_rows the picks go into table set `set`, and
    // its prefill groups are also kept on the host for the next enqueue() of the layer from that set; at R = 32 only
    // set 0 exists. A set outside the allocated ones is std::out_of_range. Returns the number of host → device writes
    // it made (at R = 32 one per table of the chosen variant, mask and weights or slot indices and weights, whose
    // bytes differ from that variant's last write, 0 to 2; 4, 5, or 0 at max_rows; 0 for a layer without slots).
    int write_picks(int layer, int R, std::span<const HotPick> picks, int set = 0, std::uint64_t* bytes = nullptr);
    // The 32-row shape's variants of the layer (docs/architecture.md § 5.4), after allocate_scan(): 1 + the number of
    // compact buckets G ∈ {8, 16, 32, 64, 128} with slots > G when dim / 32 pages are whole DRAM bank rows (0, the
    // scan; 1..n, the compact buckets in ascending order), else 1 (the scan). Each is its own B_L capture.
    int variants(int layer) const;
    // The variant the layer's last 32-row write_picks() chose (0 before any); enqueue() at R = 32 takes it.
    int variant(int layer) const;
    // Invalidates the host-side compact table cache of every compact bucket of `layer`, forcing the next
    // write_picks() on a compact variant to rewrite both idx and weights (no-op for layers with no buckets).
    void invalidate_compact(int layer);
    struct Bfp4GateUpView {
        const ttnn::Tensor* w_gate = nullptr;
        const ttnn::Tensor* w_up = nullptr;
        const ttnn::Tensor* h_out = nullptr;
        float swiglu_limit = 0.0f;
    };

    // Read-only view of the layer's compact variant `variant` (1 .. variants(layer) - 1) for route_topk;
    // std::out_of_range otherwise. pad_with_last is false for mxfp4_matmul (0xFFFF padding groups) and true for
    // bfp8_slot_matmul (the last picked slot repeated); clear_unused_rows is false.
    ops::RouteTopkBTable compact_table(int layer, int variant) const;
    // Read-only bfp4_native gate+up view for router_proj_topk_with_gate_up, nullopt when ineligible.
    std::optional<Bfp4GateUpView> bfp4_gate_up_view(int layer, const SlotTensors& slots, int variant) const;
    // Device part (MoE hot): only enqueues device work, on the calling (step) thread; at R = 32 the same ops on the
    // same buffers whatever the picks, per variant, so DENSE captures each variant in segment B_L.
    // slots: Coded Form, [1, count, P, 272] UINT32 ROW_MAJOR per matrix (P: the matrix's pages in the hot kernel's
    // form). x: bf16 [1, 1, R, dim] TILE, the MoE input as the recipe made it. out: fp32 [1,
    // 1, R, dim] TILE, preallocated by the caller and overwritten:
    //      row r = sum over r's picks of weight * FFN_slot(x[r]), in ascending slot order; rows without picks
    //      are 0.
    // set: the table set write_picks wrote (max_rows only; std::out_of_range as there).
    // variant: at R = 32 the one write_picks chose (another reads the other variant's stale tables); below
    // variants(layer), 0 at max_rows, else std::out_of_range. Both variants give the same bits.
    void enqueue(
        int layer,
        const SlotTensors& slots,
        const ttnn::Tensor& x,
        ttnn::Tensor& out,
        int set = 0,
        int variant = 0,
        const ttnn::Tensor* live_rows = nullptr,
        const SharedExpertInput* shared = nullptr,
        bool skip_gate_up = false);
    // write_picks + enqueue at variant(layer), for tests and eager callers.
    void run(
        int layer,
        const SlotTensors& slots,
        const ttnn::Tensor& x,
        std::span<const HotPick> picks,
        ttnn::Tensor& out,
        const ttnn::Tensor* live_rows = nullptr);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
