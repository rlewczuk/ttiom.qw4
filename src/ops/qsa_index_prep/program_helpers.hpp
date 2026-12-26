// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ops/qsa_index_prep/plan.hpp"

namespace ttiom::ops::detail {

constexpr tt::tt_metal::KernelHandle kQsaIndexPrepQReaderOffset = 0;
constexpr tt::tt_metal::KernelHandle kQsaIndexPrepQWriterOffset = 1;
constexpr tt::tt_metal::KernelHandle kQsaIndexPrepQComputeOffset = 2;
constexpr tt::tt_metal::KernelHandle kQsaIndexPrepKReaderOffset = 3;
constexpr tt::tt_metal::KernelHandle kQsaIndexPrepKWriterOffset = 4;
constexpr tt::tt_metal::KernelHandle kQsaIndexPrepKComputeOffset = 5;
constexpr std::uint32_t kQsaIndexPrepKernelCount = 6;

struct QsaIndexPrepProgramTensors {
    const ttnn::Tensor& ix_qk;
    const ttnn::Tensor& ix_q_norm;
    const ttnn::Tensor& ix_k_norm;
    const ttnn::Tensor& cos_hi;
    const ttnn::Tensor& sin_hi;
    const ttnn::Tensor& cos_lo;
    const ttnn::Tensor& sin_lo;
    const ttnn::Tensor& positions;
    const ttnn::Tensor& pool_positions;
    const ttnn::Tensor& pool_sources;
    const ttnn::Tensor& pooled_rows;
    const ttnn::Tensor& tail_rows;
    const ttnn::Tensor& ix_q16_out;
    const ttnn::Tensor& tail_state;
    const ttnn::Tensor& pooled_state;
    const ttnn::Tensor* live_rows_table = nullptr;
};

// Appends the 5-core QsaIndexPrep CBs and 6 kernels (in kQsaIndexPrep*Offset order) to `desc`.
void append_qsa_index_prep_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const QsaIndexPrepPlan& plan,
    const QsaIndexPrepProgramTensors& tensors,
    std::uint32_t eps_bits,
    bool round_mean_bf16);

// Updates runtime arguments for the 6 QsaIndexPrep kernels starting at `base_kernel` in `program`.
void override_qsa_index_prep_runtime_args(
    tt::tt_metal::Program& program,
    tt::tt_metal::KernelHandle base_kernel,
    const QsaIndexPrepPlan& plan,
    const QsaIndexPrepProgramTensors& tensors);

}  // namespace ttiom::ops::detail
