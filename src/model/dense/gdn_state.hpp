// SPDX-License-Identifier: Apache-2.0

// Qwen's GDN state: the 30 GDN layers' Recurrent State and conv state over N sets, in
// ops::gdn_step's `state` / `conv_state` layouts. The gdn part of Qwen's SessionState; Step Thread only.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "model/dense/args.hpp"
#include "model/dense/session_state.hpp"

namespace ttiom::models::qwen4 {

class GdnState final : public StatePart {
public:
    // Allocates once (DRAM interleaved) and zero-fills on the device. std::invalid_argument, before any allocation,
    // for sessions < 1, verify_rows not 0 or in [2, 32], or a GDN layout other than 30 layers of 16 key and 32 value
    // heads of 128, conv kernel 4.
    GdnState(const Qwen4Args&, ttnn::MeshDevice&, int sessions, int verify_rows = 0);

    int sessions() const { return sessions_; }
    int sets() const { return sets_; }
    int stride() const { return stride_; }
    int slot_base(int session) const;
    int live_set(int session) const;
    void set_live(int session, int set);
    void commit_verify(int session, int rows);
    std::span<const int> live_sets() const { return live_; }
    // `layer` is the Backbone layer number; a QSA layer throws std::invalid_argument.
    // [N, 32, 128, 128] FLOAT32 TILE (gdn_step.hpp's `state`): set s is pages [512s, 512s + 512).
    const ttnn::Tensor& recurrent(int layer) const;
    // [1, 1, 3N, 8192] FLOAT32 ROW_MAJOR (gdn_step.hpp's `conv_state`): set s is rows 3s … 3s + 2.
    const ttnn::Tensor& conv(int layer) const;
    // Zeros the Session's home slot in every layer and makes it live (HF's start), enqueued on CQ0; allocates nothing.
    void reset(int session) override;
    std::size_t bytes_per_session() const override { return static_cast<std::size_t>(stride_) * kBytesPerSet; }
    // Blocking host copies of one set and layer, HF's layouts: [32, 128, 128] (head, K, V); [3, 8192] oldest first.
    void read(int set, int layer, std::span<float> recurrent, std::span<float> conv) const;
    void write(int set, int layer, std::span<const float> recurrent, std::span<const float> conv);

    static constexpr std::size_t kBytesPerSet = 65'863'680;  // 30 × (2,097,152 + 98,304)

private:
    int index(int layer) const;
    void check_session(int session, const char* what) const;
    // The layer's GDN index, after checking the layer, the set and the span sizes (std::invalid_argument).
    std::size_t check(int set, int layer, std::size_t recurrent, std::size_t conv) const;

    ttnn::MeshDevice* device_;
    int sessions_;
    int stride_;
    int sets_;
    std::vector<int> live_;   // per Session: live set in [session * stride_, (session + 1) * stride_)
    std::vector<int> index_;  // per Backbone layer: its GDN index, −1 for QSA
    std::vector<ttnn::Tensor> recurrent_, conv_;
    std::vector<ttnn::Tensor> recurrent_rows_;  // recurrent_[i] as [1, 1, 512N, 1024] fp32 ROW_MAJOR: one row a page
    ttnn::Tensor zero512_, ids512_, zero3_, ids3_;  // reset's sources and row ids
};

// nullptr when `layers` is given and holds no linear_attention layer (as make_engram_history); else
// GdnState(args, device, sessions, verify_rows), all 30 GDN layers.
std::unique_ptr<GdnState> make_gdn_state(
    const Qwen4Args&,
    ttnn::MeshDevice&,
    int sessions,
    const std::optional<std::vector<int>>& layers,
    int verify_rows = 0);

}  // namespace ttiom::models::qwen4
