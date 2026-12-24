// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>

#include "dense/weights.hpp"
#include "model/dense/args.hpp"
#include "model/dense/precision.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::models::qwen4 {

struct GgufPlanOptions {
    bool gr_fused = false;
    bool qsa_fused = false;
    bool gdn_proj = true;       // the effective table's linear_attn.in_proj_qkv.weight entry
    bool gdn_norm = true;       // qwen4.gdn_fuse includes norm (L1 norm-shard handoff to out_proj)
    bool engram_fused = false;  // concatenate ple_key + ple_value into ple.kv_proj.weight [2048, 10240]
    std::uint32_t dram_banks = 8;
    std::uint32_t dram_cores = 110;  // ttb1's 11x10 grid; Recipe::load passes ds::device_facts
    // Live device geometry for dense_stream_lookup (populated in Recipe::load; host callers synthesize from
    // dram_banks/dram_cores when unset).
    std::optional<ops::DenseStreamDeviceInfo> dense_stream_device;
    dense::MatrixRole role = dense::MatrixRole::Backbone;
    // The six qwen4.dense_* controls, parsed by Recipe from dense::Config.
    dense::DensePolicy policy;
    // Qwen4 stage precision (config qwen4.fp32): determines today's GR/router fidelity.
    Precision precision{true, true, true, true};
    // DENSE-PLAN per-matrix dtype hooks (015-QW4-PERF/WEIGHTS); empty or returning BFLOAT16 uses bf16.
    std::function<ttnn::DataType(std::string_view internal_name)> gr_dtype_for;
    std::function<ttnn::DataType(std::string_view internal_name)> qsa_dtype_for;
    // Explicit per-matrix format/fidelity override seam (015-QW4-PERF/WEIGHTS/COMPACT-DENSE).
    std::function<std::optional<dense::MatrixOverride>(dense::MatrixRole, std::string_view internal_name)>
        dense_override_for;
    // PERF § 6C shortlist dtype for lm_head.weight: BFLOAT16 (default), BFLOAT8_B, or BFLOAT4_B.
    ttnn::DataType head_dtype = ttnn::DataType::BFLOAT16;
    // Host producer tests (Q8-PAGES) opt in to unwired Q8 families; runtime paths gate Q8Code to wired consumers.
    bool q8_include_unwired_pages = false;
    // Pack Backbone mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight as BankLocalNMajor WIDTH_SHARDED DRAM
    // (015-QW4-PERF/MOE/SHARED-WIRE; H=2048, I_shared=512, 8 banks; always false for Drafter).
    bool shared_expert_bank_order = false;
};

// Builds the dense::GgufUploadPlan for a portable qwen4exp GgufSet: resolves all fused/split variants and tied
// output.weight, leaves out the Drafter's layer (L >= args.num_hidden_layers: qwen4_drafter_plan), and wires per-tensor
// host page producers applying Qwen4's on-the-fly transforms (norm -1, ssm_a -> A_log, V-head un-reorder, TT RoPE
// permutation, down_inject fusion/tile-pad or 288-col in-place GR packing, conv1d transpose, and row-sliced chunking
// for lm_head.weight). Throws std::invalid_argument if any required GGUF tensor is missing or has an incompatible
// shape.
dense::GgufUploadPlan qwen4_gguf_plan(
    const GgufSet& set, const Qwen4Args& args, bool engram, const GgufPlanOptions& options = {});

// The Drafter's dense plan from its source set (--model's own or a --drafter file), at the Backbone's shapes (`args`):
// layer `drafter_layer`'s QSA layer tensors as a Backbone QSA layer's ("layers.D.*", the same transforms), and the
// tops mtp.fc_embedding / mtp.fc_hidden (eh_proj's input columns 0..h-1 and h..2h-1, kn [h, h]),
// mtp.pre_fc_norm_embedding (enorm), mtp.pre_fc_norm_hidden (hnorm) and mtp.hyper_connection_mixer.* (nextn.hc_head_*),
// norms -1. Never token_embd or output: the Drafter uses the Backbone's.
dense::GgufUploadPlan qwen4_drafter_plan(
    const GgufSet& source, const Qwen4Args& args, int drafter_layer, const GgufPlanOptions& options = {});

// Loads lm_head.weight (output.weight, or tied token_embd.weight) into a host row-major BF16 [vocab, hidden] buffer
// (~970 MiB) for PERF § 6C exact FP32 CPU rescoring.
std::vector<std::uint16_t> load_host_head_bf16(const GgufSet& set, const Qwen4Args& args);

}  // namespace ttiom::models::qwen4
