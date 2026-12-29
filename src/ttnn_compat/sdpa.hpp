// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttnn::transformer::scaled_dot_product_attention is exported by _ttnncpp.so, but the installed
// <ttnn/operations/transformer/sdpa/sdpa.hpp> includes
// ttnn/operations/transformer/sdpa/device/exp_ring_joint_sdpa_device_operation.hpp which the deb packages do not
// ship (TTMETAL-DEV-HEADERS). Declare scaled_dot_product_attention directly; drop this file once the header builds.

#include <cstdint>
#include <optional>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/transformer/sdpa_config.hpp>
#include <ttnn/types.hpp>

namespace ttnn::transformer {

ttnn::Tensor scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const std::optional<ttnn::Tensor>& attn_mask = std::nullopt,
    bool is_causal = true,
    std::optional<float> scale = std::nullopt,
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    const std::optional<ttnn::Tensor>& cu_window_seqlens = std::nullopt,
    uint32_t windowed_q_token_offset = 0,
    const std::optional<ttnn::Tensor>& windowed_q_token_offset_tensor = std::nullopt,
    bool output_concat_heads = false,
    const std::optional<ttnn::Tensor>& attn_mask_block_map = std::nullopt);

}  // namespace ttnn::transformer
