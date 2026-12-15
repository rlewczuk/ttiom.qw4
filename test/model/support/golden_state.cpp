// SPDX-License-Identifier: Apache-2.0

#include "golden_state.hpp"

#include <cstddef>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "conv_history.hpp"
#include "device_fixture.hpp"
#include "model/dense/engram_history.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "qsa_state_io.hpp"

namespace ttiom::test::qwen4 {

namespace q = ttiom::models::qwen4;

void load_golden_state(
    q::SessionState& st,
    const q::Qwen4Args& args,
    const Golden& g,
    std::int64_t R,
    int session,
    const std::vector<int>& gdn,
    const std::vector<int>& qsa,
    bool engram) {
    st.reset(session);
    for (const int L : gdn) {
        auto& gdn_st = dynamic_cast<q::GdnState&>(*st.gdn);
        gdn_st.write(
            gdn_st.live_set(session),
            L,
            g.state(R, L, "gdn.state").data,
            gdn_hf_history(g.state(R, L, "gdn.conv").data));
    }
    if (engram) {
        auto& h = dynamic_cast<q::EngramHistory&>(*st.engram);
        const std::vector<float> slots =
            hf_to_slots(g.state(R, kEngramLayer, "engram.conv").data, R, q::EngramHistory::kWidth);
        auto& queue = dense::device().mesh_command_queue(0);
        constexpr std::size_t kRowBytes = std::size_t{q::EngramHistory::kWidth} * sizeof(float);
        const std::int64_t H = h.slots();
        if (H == q::EngramHistory::kSlots) {
            ttnn::copy_to_device(
                queue,
                reinterpret_cast<const std::byte*>(slots.data()),
                h.tensor(),
                tt::tt_metal::BufferRegion{
                    static_cast<std::size_t>(h.first_row(session)) * kRowBytes, slots.size() * sizeof(float)});
        } else {
            for (std::int64_t k = 0; k < q::EngramHistory::kSlots; ++k) {
                const std::int64_t q_pos = R - q::EngramHistory::kSlots + k;
                const std::int64_t rp_slot = ((q_pos % 9) + 9) % 9;
                const std::int64_t ring_slot = ((q_pos % H) + H) % H;
                ttnn::copy_to_device(
                    queue,
                    reinterpret_cast<const std::byte*>(slots.data()) + (static_cast<std::size_t>(rp_slot) * kRowBytes),
                    h.tensor(),
                    tt::tt_metal::BufferRegion{
                        static_cast<std::size_t>(h.first_row(session) + ring_slot) * kRowBytes, kRowBytes});
            }
        }
        tt::tt_metal::distributed::Finish(queue);
    }
    for (const int L : qsa) {
        load_qsa_rows(dynamic_cast<q::QsaState&>(*st.qsa), q::qsa_index(args, L), session, golden_qsa_rows(g, L, R));
    }
}

}  // namespace ttiom::test::qwen4
