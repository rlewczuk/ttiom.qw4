// SPDX-License-Identifier: Apache-2.0

#include "model/dense/drafter.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <tracy/Tracy.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>

#include "dense/tensor_helpers.hpp"
#include "model/dense/ffn_stages.hpp"
#include "model/dense/gr.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/recipe.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_read.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kDrafterR = 32;
constexpr int kMaxDraftK = 31;
constexpr std::uint32_t kIxDim = 128;

constexpr const char* kFromBackbone = "drafter.h_from_backbone";
constexpr const char* kFromPending = "drafter.h_from_pending";
constexpr const char* kFromStreams = "drafter.h_from_streams";
constexpr const char* kFromSessionPending = "drafter.h_from_session_pending";
constexpr const char* kFillFromBackbone = "drafter.fill_from_backbone";
constexpr const char* kSavePending = "drafter.save_pending";
constexpr const char* kSaveOut = "drafter.save_out";
constexpr const char* kHeadRows = "drafter.head_rows";
constexpr const char* kTailRestore = "drafter.tail_restore";
constexpr const char* kTailSave = "drafter.tail_save";

RecipeOptions drafter_options(const Recipe& recipe, int drafter_layer) {
    RecipeOptions opt = recipe.options();
    opt.layers = std::vector<int>{drafter_layer};
    opt.top = true;
    return opt;
}

QsaState& require_drafter_qsa(Recipe& recipe) {
    auto* qsa = dynamic_cast<QsaState*>(recipe.session_state().qsa.get());
    if (qsa == nullptr || qsa->layers() <= kDrafterQsa) {
        throw std::logic_error("qwen4::DrafterProgram: QsaState has no Drafter layer");
    }
    return *qsa;
}

PendingRowState& require_pending_row(Recipe& recipe) {
    auto* pr = dynamic_cast<PendingRowState*>(recipe.session_state().drafter_pending.get());
    if (pr == nullptr) {
        throw std::logic_error("qwen4::DrafterProgram: SessionState has no PendingRowState");
    }
    return *pr;
}

const dense::Weights& require_drafter_weights(const Recipe& recipe) {
    const dense::Weights* w = recipe.drafter_weights();
    if (w == nullptr) {
        throw std::logic_error("qwen4::DrafterProgram: recipe has no Drafter weights");
    }
    return *w;
}

ttnn::Tensor zeros_rm(ttnn::MeshDevice& device, std::uint32_t rows, std::uint32_t cols) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, cols}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

std::array<ttnn::Tensor, kStreams> stream_views(const ttnn::Tensor& full) {
    const std::uint32_t tiles_per_stream = static_cast<std::uint32_t>(kWidth / 32);
    return {
        dense::page_view(full, ttnn::Shape({1, 1, kDrafterR, kWidth}), 0U * tiles_per_stream),
        dense::page_view(full, ttnn::Shape({1, 1, kDrafterR, kWidth}), 1U * tiles_per_stream),
        dense::page_view(full, ttnn::Shape({1, 1, kDrafterR, kWidth}), 2U * tiles_per_stream),
        dense::page_view(full, ttnn::Shape({1, 1, kDrafterR, kWidth}), 3U * tiles_per_stream)};
}

}  // namespace

void validate_catch_up(
    std::span<const dense::CatchUp> parts,
    const LastStepInfo& last,
    int num_sessions,
    std::span<const std::int64_t> positions) {
    bool needs_last_step = false;
    for (const dense::CatchUp& p : parts) {
        if (!p.from_pending) {
            needs_last_step = true;
            break;
        }
    }
    if (needs_last_step) {
        if (!last.has_step) {
            throw std::logic_error("Drafter::catch_up: no preceding Step");
        }
        if (last.is_chunk) {
            throw std::logic_error("Drafter::catch_up: cannot follow a chunk Step (R > 32)");
        }
    }
    std::vector<bool> seen(static_cast<std::size_t>(std::max(num_sessions, 0)), false);
    int total_rows = 0;
    for (const dense::CatchUp& p : parts) {
        if (p.session < 0 || p.session >= num_sessions) {
            throw std::invalid_argument(
                "Drafter::catch_up: session " + std::to_string(p.session) + " outside [0, " +
                std::to_string(num_sessions) + ")");
        }
        if (seen[static_cast<std::size_t>(p.session)]) {
            throw std::invalid_argument("Drafter::catch_up: session " + std::to_string(p.session) + " listed twice");
        }
        seen[static_cast<std::size_t>(p.session)] = true;
        if (p.from_pending) {
            if (p.rows != 1) {
                throw std::invalid_argument(
                    "Drafter::catch_up: from_pending requires rows == 1, got " + std::to_string(p.rows));
            }
            if (p.next_tokens.size() != 1) {
                throw std::invalid_argument(
                    "Drafter::catch_up: from_pending next_tokens size " + std::to_string(p.next_tokens.size()) +
                    " != 1");
            }
            if (total_rows >= kDrafterR) {
                throw std::invalid_argument("Drafter::catch_up: total rows exceeds " + std::to_string(kDrafterR));
            }
            const std::int64_t pos = static_cast<std::size_t>(p.session) < positions.size()
                                         ? positions[static_cast<std::size_t>(p.session)]
                                         : 0;
            if (pos < 1) {
                throw std::logic_error(
                    "Drafter::catch_up: from_pending requires position(session) >= 1, got " + std::to_string(pos));
            }
            total_rows += 1;
            continue;
        }
        if (p.rows <= 0) {
            throw std::invalid_argument("Drafter::catch_up: rows " + std::to_string(p.rows) + " must be positive");
        }
        if (p.next_tokens.size() != static_cast<std::size_t>(p.rows)) {
            throw std::invalid_argument(
                "Drafter::catch_up: next_tokens size " + std::to_string(p.next_tokens.size()) + " != rows " +
                std::to_string(p.rows));
        }
        if (p.rows > kDrafterR - total_rows) {
            throw std::invalid_argument("Drafter::catch_up: total rows exceeds " + std::to_string(kDrafterR));
        }
        total_rows += p.rows;
        if (p.first_row < 0 || p.rows > last.valid_rows || p.first_row > last.valid_rows - p.rows) {
            throw std::invalid_argument(
                "Drafter::catch_up: rows [" + std::to_string(p.first_row) + ", +" + std::to_string(p.rows) +
                ") outside last Step's valid rows [0, " + std::to_string(last.valid_rows) + ")");
        }
        for (int r = p.first_row; r < p.first_row + p.rows; ++r) {
            if (last.row_session[static_cast<std::size_t>(r)] != p.session) {
                throw std::invalid_argument(
                    "Drafter::catch_up: row " + std::to_string(r) + " belongs to session " +
                    std::to_string(last.row_session[static_cast<std::size_t>(r)]) + ", not " +
                    std::to_string(p.session));
            }
        }
    }
}

DecodeFillPlan plan_decode_fill(const dense::Step& step, int sets) {
    if (sets < 1) {
        throw std::invalid_argument("plan_decode_fill: invalid sets " + std::to_string(sets));
    }
    const int rows = static_cast<int>(step.tokens.size());
    if (rows > kDrafterR) {
        throw std::invalid_argument(
            "plan_decode_fill: rows " + std::to_string(rows) + " exceeds " + std::to_string(kDrafterR));
    }
    DecodeFillPlan plan;
    plan.from_session_pending.assign(static_cast<std::size_t>(sets), ops::skip_row);
    plan.fill_from_backbone.assign(static_cast<std::size_t>(kDrafterR), ops::skip_row);
    plan.save_pending.assign(static_cast<std::size_t>(kDrafterR), ops::skip_row);

    struct Run {
        int first_row = -1;
        int last_row = -1;
        std::int64_t first_pos = 0;
    };
    std::vector<Run> runs(static_cast<std::size_t>(sets));
    for (int r = 0; r < rows; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        const dense::Mode mode = step.modes.empty() ? step.mode : step.modes[ur];
        if (mode != dense::Mode::Prefill) {
            continue;
        }
        const int u = step.sessions.empty() ? 0 : step.sessions[ur];
        const std::int64_t p = step.positions.empty() ? step.start_pos + r : step.positions[ur];
        if (u < 0 || u >= sets) {
            throw std::invalid_argument(
                "plan_decode_fill: session " + std::to_string(u) + " outside [0, " + std::to_string(sets) + ")");
        }
        Run& run = runs[static_cast<std::size_t>(u)];
        if (run.first_row < 0) {
            run = {.first_row = r, .last_row = r, .first_pos = p};
        } else {
            run.last_row = r;
        }
    }

    // Emit QSA rows in device-row order by iterating sessions in order of their first_row.
    std::vector<int> active_sessions;
    for (int u = 0; u < sets; ++u) {
        if (runs[static_cast<std::size_t>(u)].first_row >= 0) {
            active_sessions.push_back(u);
        }
    }
    std::sort(active_sessions.begin(), active_sessions.end(), [&](int a, int b) {
        return runs[static_cast<std::size_t>(a)].first_row < runs[static_cast<std::size_t>(b)].first_row;
    });

    for (const int u : active_sessions) {
        const Run& run = runs[static_cast<std::size_t>(u)];
        plan.has_prefill = true;
        plan.save_pending[static_cast<std::size_t>(run.last_row)] = static_cast<std::uint32_t>(u);
        if (run.first_pos > 0) {
            plan.from_session_pending[static_cast<std::size_t>(u)] = static_cast<std::uint32_t>(run.first_row);
            plan.qsa_rows.push_back(QsaRow{.row = run.first_row, .session = u, .pos = run.first_pos - 1});
        }
        for (int r = run.first_row + 1; r <= run.last_row; ++r) {
            plan.fill_from_backbone[static_cast<std::size_t>(r - 1)] = static_cast<std::uint32_t>(r);
            const std::int64_t pos = run.first_pos + (r - run.first_row) - 1;
            plan.qsa_rows.push_back(QsaRow{.row = r, .session = u, .pos = pos});
        }
    }
    return plan;
}

ChunkFillPlan plan_chunk_fill(int session, std::int64_t start_pos, int rows, int R) {
    if (session < 0) {
        throw std::invalid_argument("plan_chunk_fill: negative session " + std::to_string(session));
    }
    if (start_pos < 0) {
        throw std::invalid_argument("plan_chunk_fill: negative start_pos " + std::to_string(start_pos));
    }
    if (rows < 0 || rows > R) {
        throw std::invalid_argument(
            "plan_chunk_fill: rows " + std::to_string(rows) + " outside [0, " + std::to_string(R) + "]");
    }
    ChunkFillPlan plan;
    plan.session = session;
    if (rows == 0) {
        return plan;
    }
    plan.save_pending_row = rows - 1;
    if (start_pos == 0) {
        plan.has_boundary = false;
        plan.token_offset = 1;
        plan.fill_rows = std::max(0, rows - 1);
        plan.qsa_rows.reserve(static_cast<std::size_t>(plan.fill_rows));
        for (int i = 0; i < plan.fill_rows; ++i) {
            plan.qsa_rows.push_back(QsaRow{.row = i, .session = session, .pos = i});
        }
    } else {
        plan.has_boundary = true;
        plan.token_offset = 0;
        plan.fill_rows = rows;
        plan.qsa_rows.reserve(static_cast<std::size_t>(rows));
        for (int i = 0; i < rows; ++i) {
            plan.qsa_rows.push_back(QsaRow{.row = i, .session = session, .pos = start_pos - 1 + i});
        }
    }
    return plan;
}

void validate_draft(
    std::span<const int> sessions, int k, std::size_t out_size, std::span<const DrafterSessionState> state) {
    if (k < 1 || k > kMaxDraftK) {
        throw std::invalid_argument(
            "Drafter::draft: k " + std::to_string(k) + " outside [1, " + std::to_string(kMaxDraftK) + "]");
    }
    const std::size_t expected = sessions.size() * static_cast<std::size_t>(k);
    if (out_size != expected) {
        throw std::invalid_argument(
            "Drafter::draft: out size " + std::to_string(out_size) + " != sessions * k (" + std::to_string(expected) +
            ")");
    }
    const int num_sessions = static_cast<int>(state.size());
    std::vector<bool> seen(state.size(), false);
    for (const int s : sessions) {
        if (s < 0 || s >= num_sessions) {
            throw std::invalid_argument(
                "Drafter::draft: session " + std::to_string(s) + " outside [0, " + std::to_string(num_sessions) + ")");
        }
        if (seen[static_cast<std::size_t>(s)]) {
            throw std::invalid_argument("Drafter::draft: session " + std::to_string(s) + " listed twice");
        }
        seen[static_cast<std::size_t>(s)] = true;
        if (!state[static_cast<std::size_t>(s)].pending_draft) {
            throw std::logic_error(
                "Drafter::draft: session " + std::to_string(s) + " has no pending draft=true catch_up");
        }
    }
}

void fill_drafter_tail_copy_table(
    std::span<const int> sessions, int sets, int tail_slots, std::span<std::uint32_t> out) {
    if (sets < 1 || tail_slots < 1) {
        throw std::invalid_argument(
            "fill_drafter_tail_copy_table: invalid sets " + std::to_string(sets) + " or tail_slots " +
            std::to_string(tail_slots));
    }
    const std::size_t expected = static_cast<std::size_t>(sets) * static_cast<std::size_t>(tail_slots);
    if (out.size() != expected) {
        throw std::invalid_argument(
            "fill_drafter_tail_copy_table: out size " + std::to_string(out.size()) + " != sets * tail_slots (" +
            std::to_string(expected) + ")");
    }
    std::fill(out.begin(), out.end(), ops::skip_row);
    for (const int u : sessions) {
        if (u < 0 || u >= sets) {
            throw std::invalid_argument(
                "fill_drafter_tail_copy_table: session " + std::to_string(u) + " outside [0, " + std::to_string(sets) +
                ")");
        }
        const std::size_t base = static_cast<std::size_t>(u) * static_cast<std::size_t>(tail_slots);
        for (int j = 0; j < tail_slots; ++j) {
            out[base + static_cast<std::size_t>(j)] = static_cast<std::uint32_t>(base + static_cast<std::size_t>(j));
        }
    }
}

DrafterProgram::DrafterProgram(dense::ShapeEnv& shape, Recipe& recipe, Program& backbone, int head_slots) :
    recipe_(recipe),
    backbone_(backbone),
    drafter_layer_(recipe.args().num_hidden_layers),
    head_slots_(std::clamp(head_slots, 1, kDrafterR)),
    qsa_state_(require_drafter_qsa(recipe)),
    pending_row_(require_pending_row(recipe)),
    options_(drafter_options(recipe, drafter_layer_)),
    b_(backbone.buffers(), shape.device),
    tables_(shape.device, kDrafterR),
    env_{
        .device = shape.device,
        .args = recipe.args(),
        .weights = require_drafter_weights(recipe),
        .options = options_,
        .buffers = b_,
        .tables = tables_,
        .R = kDrafterR,
        .precision = recipe.precision(),
        .shape = shape,
        .state = recipe.session_state()},
    eps_(static_cast<float>(recipe.args().rms_norm_eps)),
    hnorm_group_(recipe.options().drafter_hnorm == DrafterHnorm::per_stream ? static_cast<std::uint32_t>(kWidth) : 0U),
    h_in_rm_(zeros_rm(shape.device, kDrafterR, kStreams * kWidth)),
    pending_out_(zeros_rm(shape.device, kDrafterR, kStreams * kWidth)),
    tail_save_(zeros_rm(shape.device, static_cast<std::uint32_t>(qsa_state_.tail_slots() * qsa_state_.sets()), kIxDim)),
    e0_f32_(scratch(env_, kWidth, ttnn::DataType::FLOAT32)),
    enorm_out_(scratch(env_, kWidth, recipe.precision().hc ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16)),
    hnorm_out_(
        scratch(env_, kStreams * kWidth, recipe.precision().hc ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16)),
    emb_proj_(scratch(env_, kWidth, ttnn::DataType::FLOAT32)),
    hid_proj_(scratch(env_, kWidth, ttnn::DataType::FLOAT32)),
    hnorm_streams_(stream_views(hnorm_out_)),
    in_streams_(stream_views(b_.streams)),
    fc_emb_mm_(
        env_,
        "mtp.fc_embedding.weight",
        &env_.top("mtp.fc_embedding.weight"),
        recipe.precision().hc ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2,
        ttnn::DataType::FLOAT32,
        recipe.precision().hc ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
    fc_hid_mm_(
        env_,
        "mtp.fc_hidden.weight",
        &env_.top("mtp.fc_hidden.weight"),
        recipe.precision().hc ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2,
        ttnn::DataType::FLOAT32,
        recipe.precision().hc ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16) {
    if (shape.R != kDrafterR) {
        throw std::invalid_argument("qwen4::DrafterProgram: requires R == 32, got " + std::to_string(shape.R));
    }
    const auto r = static_cast<std::uint32_t>(kDrafterR);
    const auto sets = static_cast<std::uint32_t>(qsa_state_.sets());
    const auto tail_rows = static_cast<std::uint32_t>(qsa_state_.tail_slots() * qsa_state_.sets());
    tables_.add(kFromBackbone, {r});
    tables_.add(kFromPending, {r});
    tables_.add(kFromStreams, {r});
    tables_.add(kFromSessionPending, {sets});
    tables_.add(kFillFromBackbone, {r});
    tables_.add(kSavePending, {r});
    tables_.add(kSaveOut, {r});
    tables_.add(kHeadRows, {r});
    tables_.add(kTailRestore, {tail_rows});
    tables_.add(kTailSave, {tail_rows});

    gr_read_attn_ = make_gr_read(env_, Sublayer::attn);
    qsa_ = make_drafter_qsa(env_, drafter_layer_);
    gr_write_attn_ = make_gr_write(env_, Sublayer::attn);
    gr_read_ffn_ = make_gr_read(env_, Sublayer::ffn, gr_read_attn_.get());
    router_ = make_router(env_);
    shared_expert_ = make_shared_expert(env_);
    ffn_combine_ = make_ffn_combine(env_);
    gr_write_ffn_ = make_gr_write(env_, Sublayer::ffn);
    hc_head_ = make_gr_read(
        env_,
        GrReadSpec{
            .points = "final",
            .weights = "mtp.hyper_connection_mixer.",
            .top = true,
            .in = b_.streams,
            .x = &b_.attn_x,
            .x32 = b_.attn_x32,
            .post = nullptr,
            .share = gr_read_attn_.get()});
}

void DrafterProgram::set_zero_tables() { set_tables(DrafterStepPlan{}); }

void DrafterProgram::set_tables(const DrafterStepPlan& plan) {
    const auto fill_skip = [&](const char* name) {
        auto& v = tables_.host(name, 0);
        std::fill(v.begin(), v.end(), ops::skip_row);
        return &v;
    };
    auto* fb = fill_skip(kFromBackbone);
    auto* fp = fill_skip(kFromPending);
    auto* fs = fill_skip(kFromStreams);
    auto* fsp = fill_skip(kFromSessionPending);
    (void)fill_skip(kFillFromBackbone);
    (void)fill_skip(kSavePending);
    auto* so = fill_skip(kSaveOut);
    auto* hr = fill_skip(kHeadRows);

    std::array<bool, kDrafterR> row_from_pending{};
    for (const auto& [u, dev_row] : plan.from_session_pending) {
        (*fsp)[static_cast<std::size_t>(u)] = static_cast<std::uint32_t>(dev_row);
        row_from_pending[static_cast<std::size_t>(dev_row)] = true;
    }

    std::vector<std::uint32_t>* active_src = nullptr;
    if (plan.h_source == DrafterStepPlan::Source::backbone) {
        active_src = fb;
    } else if (plan.h_source == DrafterStepPlan::Source::pending) {
        active_src = fp;
    } else if (plan.h_source == DrafterStepPlan::Source::streams) {
        active_src = fs;
    }
    if (active_src != nullptr) {
        for (const QsaRow& qr : plan.qsa_rows) {
            if (!row_from_pending[static_cast<std::size_t>(qr.row)]) {
                (*active_src)[static_cast<std::size_t>(qr.row)] = static_cast<std::uint32_t>(qr.row);
            }
        }
    }
    for (std::size_t i = 0; i < plan.head_rows.size() && i < static_cast<std::size_t>(head_slots_); ++i) {
        const int r = plan.head_rows[i];
        (*hr)[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(i);
        if (plan.save_out) {
            (*so)[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(r);
        }
    }

    const int sets = qsa_state_.sets();
    const int T = qsa_state_.tail_slots();
    fill_drafter_tail_copy_table(plan.tail_restore, sets, T, tables_.host(kTailRestore, 0));
    fill_drafter_tail_copy_table(plan.tail_save, sets, T, tables_.host(kTailSave, 0));

    const QsaTables q = qsa_tables_rows(plan.qsa_rows, kDrafterR, sets, qsa_state_.S(), T);
    fill_qsa_tables(*qsa_, q, 0, tables_);
}

void DrafterProgram::set_fill_tables(const DecodeFillPlan& plan, std::span<const int> tail_restore) {
    auto copy_into = [&](const char* name, std::span<const std::uint32_t> src) {
        auto& dst = tables_.host(name, 0);
        std::copy(src.begin(), src.end(), dst.begin());
    };
    copy_into(kFromSessionPending, plan.from_session_pending);
    copy_into(kFillFromBackbone, plan.fill_from_backbone);
    copy_into(kSavePending, plan.save_pending);
    const int sets = qsa_state_.sets();
    const int T = qsa_state_.tail_slots();
    fill_drafter_tail_copy_table(tail_restore, sets, T, tables_.host(kTailRestore, 0));
    const QsaTables q = qsa_tables_rows(plan.qsa_rows, kDrafterR, sets, qsa_state_.S(), T);
    fill_qsa_tables(*qsa_, q, 0, tables_);
}

void DrafterProgram::segment_a() {
    ZoneScopedN("ttiom.drafter.segment_a");
    ops::write_rows(tail_save_, tables_.tensor(kTailRestore), qsa_state_.tail(kDrafterQsa), 0);
    ops::write_rows(qsa_state_.tail(kDrafterQsa), tables_.tensor(kTailSave), tail_save_, 0);

    ops::write_rows(ttnn::untilize(backbone_.buffers().streams), tables_.tensor(kFromBackbone), h_in_rm_, 0);
    ops::write_rows(pending_out_, tables_.tensor(kFromPending), h_in_rm_, 0);
    ops::write_rows(ttnn::untilize(b_.streams), tables_.tensor(kFromStreams), h_in_rm_, 0);
    ops::write_rows(pending_row_.tensor(), tables_.tensor(kFromSessionPending), h_in_rm_, 0);
    ttnn::Tensor h_in = ttnn::tilize_with_zero_padding(h_in_rm_);
    env_.point("mtp.h", drafter_layer_, h_in);

    // Fuse: in[s] = fc_embedding(enorm(e)) + fc_hidden(hnorm(h)[s]).
    ttnn::typecast(ttnn::tilize_with_zero_padding(b_.e0), ttnn::DataType::FLOAT32, std::nullopt, e0_f32_);
    ops::block_norm(e0_f32_, env_.top("mtp.pre_fc_norm_embedding.weight"), eps_, enorm_out_, 0, true);
    env_.point("mtp.enorm", drafter_layer_, enorm_out_);
    ops::block_norm(h_in, env_.top("mtp.pre_fc_norm_hidden.weight"), eps_, hnorm_out_, hnorm_group_, true);
    env_.point("mtp.hnorm", drafter_layer_, hnorm_out_);
    fc_emb_mm_.run(enorm_out_, env_.top("mtp.fc_embedding.weight"), emb_proj_);
    env_.point("mtp.emb", drafter_layer_, emb_proj_);
    const ttnn::Tensor& fc_hid_w = env_.top("mtp.fc_hidden.weight");
    for (int s = 0; s < kStreams; ++s) {
        fc_hid_mm_.run(hnorm_streams_[static_cast<std::size_t>(s)], fc_hid_w, hid_proj_);
        add(emb_proj_, hid_proj_, in_streams_[static_cast<std::size_t>(s)]);
    }
    env_.point("in", drafter_layer_, b_.streams);

    gr_read_attn_->run(drafter_layer_);
    qsa_->run(drafter_layer_);
    env_.point("attn.y", drafter_layer_, b_.attn_y);
    gr_write_attn_->run(drafter_layer_);
    env_.point("mid", drafter_layer_, b_.mid);
    gr_read_ffn_->run(drafter_layer_);
    router_->run(drafter_layer_);
}

void DrafterProgram::segment_b(dense::SegmentHooks& hooks) {
    ZoneScopedN("ttiom.drafter.segment_b");
    shared_expert_->run(drafter_layer_);
    hooks.moe_hot(drafter_layer_);
}

void DrafterProgram::segment_h(dense::SegmentHooks& hooks) {
    ZoneScopedN("ttiom.drafter.segment_h");
    hooks.moe_combine(drafter_layer_, b_.routed);
    env_.point("routed.out", drafter_layer_, b_.routed);
    ffn_combine_->run(drafter_layer_);
    env_.point("ffn.y", drafter_layer_, b_.ffn_y);
    gr_write_ffn_->run(drafter_layer_);
    env_.point("out", drafter_layer_, b_.streams);
    ops::write_rows(ttnn::untilize(b_.streams), tables_.tensor(kSaveOut), pending_out_, 0);
    hc_head_->run(kTopLayer);
    backbone_.head().run_drafter(kTopLayer, b_.attn_x, tables_.tensor(kHeadRows), head_slots_);
}

void DrafterProgram::segment_fill() {
    ZoneScopedN("ttiom.drafter.segment_fill");
    ops::write_rows(tail_save_, tables_.tensor(kTailRestore), qsa_state_.tail(kDrafterQsa), 0);
    // Read boundary rows from PendingRowState before overwriting PendingRowState with this step's last rows.
    ops::write_rows(pending_row_.tensor(), tables_.tensor(kFromSessionPending), h_in_rm_, 0);
    ops::read_tile_rows(backbone_.buffers().streams, tables_.tensor(kFillFromBackbone), h_in_rm_, 0);
    ops::read_tile_rows(backbone_.buffers().streams, tables_.tensor(kSavePending), pending_row_.tensor(), 0);
    ttnn::Tensor h_in = ttnn::tilize_with_zero_padding(h_in_rm_);
    env_.point("mtp.h", drafter_layer_, h_in);

    // Fuse: in[s] = fc_embedding(enorm(e)) + fc_hidden(hnorm(h)[s]).
    // backbone_.buffers().e0 already holds the step's tokens at rows 0..rows-1.
    ttnn::typecast(
        ttnn::tilize_with_zero_padding(backbone_.buffers().e0), ttnn::DataType::FLOAT32, std::nullopt, e0_f32_);
    ops::block_norm(e0_f32_, env_.top("mtp.pre_fc_norm_embedding.weight"), eps_, enorm_out_, 0, true);
    env_.point("mtp.enorm", drafter_layer_, enorm_out_);
    ops::block_norm(h_in, env_.top("mtp.pre_fc_norm_hidden.weight"), eps_, hnorm_out_, hnorm_group_, true);
    env_.point("mtp.hnorm", drafter_layer_, hnorm_out_);
    fc_emb_mm_.run(enorm_out_, env_.top("mtp.fc_embedding.weight"), emb_proj_);
    env_.point("mtp.emb", drafter_layer_, emb_proj_);
    const ttnn::Tensor& fc_hid_w = env_.top("mtp.fc_hidden.weight");
    for (int s = 0; s < kStreams; ++s) {
        fc_hid_mm_.run(hnorm_streams_[static_cast<std::size_t>(s)], fc_hid_w, hid_proj_);
        add(emb_proj_, hid_proj_, in_streams_[static_cast<std::size_t>(s)]);
    }
    env_.point("in", drafter_layer_, b_.streams);

    gr_read_attn_->run(drafter_layer_);
    qsa_run_kv_only(*qsa_, drafter_layer_);
}

void DrafterProgram::restore_tail(std::span<const int> sessions) {
    if (sessions.empty()) {
        return;
    }
    fill_drafter_tail_copy_table(sessions, qsa_state_.sets(), qsa_state_.tail_slots(), tables_.host(kTailRestore, 0));
    tables_.write(0);
    ops::write_rows(tail_save_, tables_.tensor(kTailRestore), qsa_state_.tail(kDrafterQsa), 0);
}

}  // namespace ttiom::models::qwen4
