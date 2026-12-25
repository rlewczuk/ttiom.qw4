// SPDX-License-Identifier: Apache-2.0

// Modelled on Strata's swap worker and ready list (ds4_model.cu L6774-6862) and ds4's
// O_DIRECT staging ring (ds4_cuda.cu L2265-2310, L2389-2430), one thread over an asynchronous
// reader (docs/architecture.md § 5.3 step 3).

#include "cache/pipeline.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <exception>
#include <numeric>
#include <utility>

#include "cache/bfp8_coded.hpp"
#include "cache/mxfp4_coded.hpp"

namespace ttiom::cache::detail {

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Strip-aligned part step for raw GGUF matrices: chooses a whole number of 32-row strips so both
// input bytes (strips * in_strip) and output bytes (strips * out_strip) fit within `unit`,
// preferring 4 KiB-aligned input spans when they fit.
std::uint64_t gguf_strips_per_part(std::uint64_t unit, std::uint64_t in_strip, std::uint64_t out_strip) {
    const std::uint64_t max_in = unit / in_strip;
    const std::uint64_t max_out = unit / out_strip;
    const std::uint64_t max_strips = std::max<std::uint64_t>(1, std::min(max_in, max_out));
    const std::uint64_t aligned_in = std::lcm<std::uint64_t>(in_strip, io::AlignedBuffer::alignment);
    const std::uint64_t aligned_strips = aligned_in / in_strip;
    if (max_strips >= aligned_strips) {
        return (max_strips / aligned_strips) * aligned_strips;
    }
    return max_strips;
}

}  // namespace

bool WriteGate::enter() {
    for (;;) {
        busy_.fetch_add(1);
        if (open_.load()) {
            if (stopped_.load()) {
                busy_.fetch_sub(1);
                return false;
            }
            return true;
        }
        busy_.fetch_sub(1);
        if (stopped_.load()) {
            return false;
        }
        open_.wait(false);
    }
}

void WriteGate::close() {
    open_.store(false);
    while (busy_.load() != 0) {
        std::this_thread::yield();
    }
}

void WriteGate::open() {
    open_.store(true);
    open_.notify_all();
}

void WriteGate::stop() {
    stopped_.store(true);
    // Wakes the writers waiting at a closed gate; enter() then refuses them.
    open_.store(true);
    open_.notify_all();
}

std::uint64_t Pipeline::part_unit(std::uint64_t part_bytes, std::uint32_t page_bytes) {
    const std::uint64_t unit = std::lcm<std::uint64_t>(page_bytes, io::AlignedBuffer::alignment);
    return std::max(unit, part_bytes / unit * unit);
}

Pipeline::Pipeline(
    const ExpertCacheConfig& config,
    SlotWriter& writer,
    ExpertReader& reader,
    std::uint32_t page_bytes,
    bool needs_convert) :
    writer_(writer),
    reader_(reader),
    unit_(part_unit(config.part_bytes, page_bytes)),
    write_bytes_(config.write_bytes),
    cpus_(config.cpus),
    upload_(config.upload),
    convert_buf_(needs_convert ? unit_ : 0U) {
    for (int b = 0; b < staging_buffers; ++b) {
        buffers_.emplace_back(unit_);
        free_.push_back(b);
    }
    thread_ = std::thread([this] { run(); });
}

std::uint64_t Pipeline::allocated_staging_bytes() const {
    std::uint64_t total = convert_buf_.size();
    for (const io::AlignedBuffer& b : buffers_) {
        total += b.size();
    }
    return total;
}

Pipeline::~Pipeline() {
    {
        std::lock_guard lock(mu_);
        stop_ = true;
        for (auto& [id, job] : in_flight_) {
            job->cancel.store(true);
        }
        queue_.clear();
    }
    cv_.notify_all();
    loads_cv_.notify_all();
    gate_.stop();
    thread_.join();
    // No thread is left to report: the loads still counted were cancelled here.
    std::unique_lock lock(mu_);
    if (loads_started_ && !loads_reported_) {
        loads_report_.failed += static_cast<std::uint32_t>(loads_left_);
        loads_left_ = 0;
        report_loads(lock);
    }
}

void Pipeline::pin() {
    if (cpus_.empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string listed;
    for (int cpu : cpus_) {
        listed += (listed.empty() ? "" : ",") + std::to_string(cpu);
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
        }
    }
    // Linux keeps only the allowed CPUs of a mask, and refuses one with none of them.
    cpu_set_t got;
    CPU_ZERO(&got);
    const int set_error = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    const int get_error = pthread_getaffinity_np(pthread_self(), sizeof got, &got);
    if (set_error != 0 || get_error != 0 || !CPU_EQUAL(&set, &got)) {
        std::lock_guard lock(mu_);
        pin_errors_.push_back(
            "CACHE's thread could not be pinned to reader.cpus " + listed +
            (set_error != 0 ? ": none of them is allowed; it runs unpinned" : ": some of them are not allowed"));
    }
}

std::vector<std::string> Pipeline::take_pin_errors() {
    std::lock_guard lock(mu_);
    return std::exchange(pin_errors_, {});
}

void Pipeline::push(std::shared_ptr<Job> job) {
    {
        std::lock_guard lock(mu_);
        queue_.push_back(std::move(job));
    }
    cv_.notify_one();
}

Pipeline::Cancel Pipeline::cancel(std::uint32_t id) {
    std::unique_lock lock(mu_);
    if (auto it = in_flight_.find(id); it != in_flight_.end()) {
        it->second->cancel.store(true);
        return Cancel::in_flight;
    }
    for (auto it = queue_.begin(); it != queue_.end(); ++it) {
        const std::shared_ptr<Job>& job = *it;
        if (job->batch.empty()) {
            if (job->id != id) {
                continue;
            }
            const bool load = job->load;
            queue_.erase(it);
            if (load) {
                loads_progress(false, 1, lock);
            }
            return Cancel::queued;
        }
        const auto bit =
            std::find_if(job->batch.begin(), job->batch.end(), [id](const BatchItem& item) { return item.id == id; });
        if (bit == job->batch.end()) {
            continue;
        }
        const bool load = job->load;
        const auto make_slice = [&](auto first, auto last) {
            auto sub = std::make_shared<Job>();
            sub->id = first->id;
            sub->layer = job->layer;
            sub->slot = first->slot;
            sub->load = job->load;
            sub->mode = job->mode;
            sub->applied = job->applied;
            sub->pack = first->pack;
            if (std::distance(first, last) > 1) {
                sub->batch.assign(first, last);
            }
            return sub;
        };
        std::vector<std::shared_ptr<Job>> replacement;
        if (bit != job->batch.begin()) {
            replacement.push_back(make_slice(job->batch.begin(), bit));
        }
        if (std::next(bit) != job->batch.end()) {
            replacement.push_back(make_slice(std::next(bit), job->batch.end()));
        }
        auto pos = queue_.erase(it);
        queue_.insert(pos, replacement.begin(), replacement.end());
        if (load) {
            loads_progress(false, 1, lock);
        }
        return Cancel::queued;
    }
    return Cancel::unknown;
}

std::vector<Finished> Pipeline::take_finished() {
    std::lock_guard lock(mu_);
    return std::exchange(finished_, {});
}

void Pipeline::start_loads(
    std::size_t n, std::uint32_t already_failed, std::function<void(const InitialLoadReport&)> done) {
    std::unique_lock lock(mu_);
    loads_started_ = true;
    loads_left_ = n;
    loads_report_.failed = already_failed;
    loads_start_ = Clock::now();
    loads_done_ = std::move(done);
    if (n == 0) {
        report_loads(lock);
    }
}

void Pipeline::wait_loads() {
    std::unique_lock lock(mu_);
    loads_cv_.wait(lock, [this] { return stop_ || loads_reported_; });
}

// Called with lock held on mu_; releases it.
void Pipeline::loads_progress(bool done, std::size_t count, std::unique_lock<std::mutex>& lock) {
    (done ? loads_report_.experts : loads_report_.failed) += static_cast<std::uint32_t>(count);
    loads_left_ -= count;
    if (loads_left_ == 0) {
        report_loads(lock);
    }
}

// Called with lock held on mu_; releases it. wait_loads() returns only after done has returned.
void Pipeline::report_loads(std::unique_lock<std::mutex>& lock) {
    loads_report_.ms = ms_between(loads_start_, Clock::now());
    const InitialLoadReport report = loads_report_;
    auto callback = std::move(loads_done_);
    lock.unlock();
    if (callback) {
        callback(report);
    }
    lock.lock();
    loads_reported_ = true;
    lock.unlock();
    loads_cv_.notify_all();
}

void Pipeline::run() {
    pin();
    std::shared_ptr<Job> current;  // the job at the submission cursor
    for (;;) {
        if (stop_.load()) {
            // A pread in progress ends on its own; every buffer is waited for before it goes.
            for (const Part& p : parts_) {
                if (p.buffer >= 0) {
                    reader_.cancel(p.ticket);
                }
            }
            for (const Part& p : parts_) {
                if (p.buffer < 0) {
                    continue;
                }
                try {
                    reader_.wait(p.ticket);
                } catch (const std::exception&) {
                    // Stopping: its job reports nothing, so a failed read needs no cause.
                    continue;
                }
            }
            // No finish runs for the jobs in flight: their uploads end here.
            std::size_t uploading = 0;
            {
                std::lock_guard lock(mu_);
                for (const auto& [id, job] : in_flight_) {
                    if (id == job->id && job->uploading) {
                        ++uploading;
                    }
                }
            }
            for (std::size_t i = 0; i < uploading && upload_; ++i) {
                upload_(false);
            }
            return;
        }
        top_up(current);
        if (parts_.empty()) {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            continue;
        }
        Part part = std::move(parts_.front());
        parts_.pop_front();
        arrive(part);
        if (part.buffer >= 0) {
            free_.push_back(part.buffer);
        }
        end_if_settled(*part.job);
    }
}

void Pipeline::top_up(std::shared_ptr<Job>& current) {
    while (!free_.empty()) {
        if (current && (current->stopped || current->matrix == 3)) {
            current.reset();
        }
        if (!current) {
            std::lock_guard lock(mu_);
            if (stop_ || queue_.empty()) {
                return;
            }
            current = std::move(queue_.front());
            queue_.pop_front();
            if (current->batch.empty()) {
                in_flight_.emplace(current->id, current);
            } else {
                for (const BatchItem& item : current->batch) {
                    in_flight_.emplace(item.id, current);
                }
            }
        }
        // A part boundary: a cancelled Promotion stops here.
        if (current->cancel.load()) {
            stop(*current, placement::Result::Status::cancelled, {});
            end_if_settled(*current);
            continue;
        }
        if (!current->copy.empty()) {
            queue_copy(current);
            continue;
        }
        submit_part(current);
    }
}

// All of a copy's parts at once, on submit_part's grid: no buffer, no read, so they cost nothing to queue.
void Pipeline::queue_copy(const std::shared_ptr<Job>& job) {
    job->first_submit = Clock::now();
    for (int m = 0; m < 3; ++m) {
        const MatrixSource& matrix = job->pack->matrices[m];
        const std::uint64_t matrix_size = matrix.bytes.size;
        const std::uint64_t strips_step = gguf_strips_per_part(unit_, matrix.in_strip_bytes, matrix.out_strip_bytes);
        const std::uint64_t in_step = strips_step * matrix.in_strip_bytes;
        std::uint64_t out_offset = 0;
        for (std::uint64_t in_offset = 0; in_offset < matrix_size; in_offset += in_step) {
            const std::uint64_t in_size = std::min(in_step, matrix_size - in_offset);
            const std::uint64_t out_size = (in_size / matrix.in_strip_bytes) * matrix.out_strip_bytes;
            parts_.push_back(Part{job, -1, m, in_offset, in_size, out_offset, out_size, in_size, 0});
            ++job->outstanding;
            out_offset += out_size;
        }
    }
    job->matrix = 3;
    job->in_offset = 0;
    job->out_offset = 0;
}

void Pipeline::submit_part(const std::shared_ptr<Job>& job) {
    const MatrixSource& matrix = job->pack->matrices[job->matrix];
    const bool batched = !job->batch.empty();
    std::uint64_t in_size = 0;
    std::uint64_t out_size = 0;
    if (batched) {
        in_size = static_cast<std::uint64_t>(job->batch.size()) * matrix.bytes.size;
        out_size = in_size;
    } else {
        const std::uint64_t strips_step = gguf_strips_per_part(unit_, matrix.in_strip_bytes, matrix.out_strip_bytes);
        const std::uint64_t in_step = strips_step * matrix.in_strip_bytes;
        in_size = std::min(in_step, matrix.bytes.size - job->in_offset);
        out_size = (in_size / matrix.in_strip_bytes) * matrix.out_strip_bytes;
    }
    const std::uint64_t read_size = in_size;
    const int buffer = free_.back();
    if (job->first_submit == Clock::time_point{}) {
        job->first_submit = Clock::now();
    }
    Ticket ticket = 0;
    try {
        const FileRange range{matrix.bytes.file, matrix.bytes.offset + job->in_offset, read_size};
        ticket = reader_.submit(range, buffers_[buffer].span().first(read_size));
    } catch (const std::exception& e) {
        stop(*job, placement::Result::Status::failed, std::string("read error in ") + matrix.name + ": " + e.what());
        end_if_settled(*job);
        return;
    }
    free_.pop_back();
    parts_.push_back(
        Part{job, buffer, job->matrix, job->in_offset, in_size, job->out_offset, out_size, read_size, ticket});
    ++job->outstanding;
    job->in_offset += in_size;
    job->out_offset += out_size;
    if (batched || job->in_offset == matrix.bytes.size) {
        ++job->matrix;
        job->in_offset = 0;
        job->out_offset = 0;
    }
}

// The front part: waits for its read, checks it, converts if needed, then writes it. A part boundary,
// before the wait (so a cancel drops the job's unstarted parts at once) and after it.
void Pipeline::arrive(Part& part) {
    Job& job = *part.job;
    const MatrixSource& matrix = job.pack->matrices[part.matrix];
    const bool copy = part.buffer < 0;
    if (!job.stopped && job.cancel.load()) {
        stop(job, placement::Result::Status::cancelled, {});
        // run() popped this part from parts_ before arrive(), so stop() did not cancel it.
        if (!copy) {
            reader_.cancel(part.ticket);
        }
    }
    PartRead read{copy ? part.read_size : 0, 0};
    std::string error;
    if (!copy) {
        try {
            read = reader_.wait(part.ticket);
        } catch (const std::exception& e) {
            error = std::string("read error in ") + matrix.name + ": " + e.what();
        }
    }
    --job.outstanding;
    job.read_ms += read.read_ms;
    if (job.stopped) {
        return;
    }
    if (job.cancel.load()) {
        stop(job, placement::Result::Status::cancelled, {});
        return;
    }
    if (error.empty() && read.bytes < part.read_size) {
        error = "short read in " + matrix.name + ": " + std::to_string(read.bytes) + " of " +
                std::to_string(part.read_size) + " bytes at offset " + std::to_string(part.in_offset);
    }
    std::span<const std::byte> bytes =
        copy ? job.copy.subspan(matrix.copy_offset + part.in_offset, part.in_size)
             : std::span<const std::byte>(buffers_[part.buffer].span().first(part.in_size));
    if (error.empty() && job.mode == SourceMode::raw_gguf_mxfp4) {
        const auto out = convert_buf_.span().first(part.out_size);
        if (const auto err = mxfp4_strips_to_coded(bytes, out, matrix.cols)) {
            const std::size_t row_base = static_cast<std::size_t>(part.in_offset / matrix.in_strip_bytes) * kStripRows;
            error = "out-of-range MXFP4 scale " + std::to_string(err->scale) + " in " + matrix.name + " at row " +
                    std::to_string(row_base + err->row) + " block " + std::to_string(err->block) +
                    " (valid range 3..252)";
        } else {
            bytes = out;
        }
    } else if (error.empty() && job.mode == SourceMode::raw_gguf_bfp8) {
        const auto out = convert_buf_.span().first(part.out_size);
        if (const auto err = bfp8_strips_from_gguf(matrix.type, bytes, out, matrix.cols)) {
            const std::size_t row_base = static_cast<std::size_t>(part.in_offset / matrix.in_strip_bytes) * kStripRows;
            if (err->exp == 255) {
                error = "non-finite value in " + matrix.name + " at row " + std::to_string(row_base + err->row) +
                        " col " + std::to_string(err->face_col);
            } else {
                error = "out-of-range bfp8_b exponent " + std::to_string(err->exp) + " in " + matrix.name + " at row " +
                        std::to_string(row_base + err->row) + " col " + std::to_string(err->face_col) +
                        " (valid nonzero range 7..254)";
            }
        } else {
            bytes = out;
        }
    }
    if (!error.empty()) {
        stop(job, placement::Result::Status::failed, std::move(error));
        return;
    }
    write_part(part, bytes);
}

// No more parts of the job are submitted or written; those submitted are cancelled, and still waited for.
void Pipeline::stop(Job& job, placement::Result::Status status, std::string cause) {
    job.stopped = true;
    job.status = status;
    job.cause = std::move(cause);
    for (const Part& p : parts_) {
        if (p.job.get() == &job && p.buffer >= 0) {
            reader_.cancel(p.ticket);
        }
    }
}

// A job with no part outstanding and nothing more to submit finishes: ready after its last write.
void Pipeline::end_if_settled(Job& job) {
    if (job.outstanding != 0 || (!job.stopped && job.matrix < 3)) {
        return;
    }
    auto status = job.status;
    std::string cause = std::move(job.cause);
    if (status == placement::Result::Status::done && job.cancel.load()) {
        status = placement::Result::Status::cancelled;
    }
    if (status == placement::Result::Status::done) {
        try {
            if (!gated([&] { writer_.ready(job.ready_id()); })) {
                status = placement::Result::Status::cancelled;
            }
        } catch (const std::exception& e) {
            status = placement::Result::Status::failed;
            cause = std::string("E_ready: ") + e.what();
        }
    }
    finish(job, status, std::move(cause));
}

template <typename F>
bool Pipeline::gated(F&& f) {
    if (!gate_.enter()) {
        return false;
    }
    try {
        f();
    } catch (...) {
        gate_.leave();
        throw;
    }
    gate_.leave();
    return true;
}

void Pipeline::write_part(const Part& part, std::span<const std::byte> bytes) {
    Job& job = *part.job;
    const bool copy = !job.copy.empty();
    try {
        if (!job.fenced) {
            if (!gated([&] {
                    if (job.batch.empty()) {
                        writer_.wait_free(job.layer, job.slot);
                    } else {
                        for (const BatchItem& item : job.batch) {
                            writer_.wait_free(job.layer, item.slot);
                        }
                    }
                })) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            job.fenced = true;
        }
        const auto mark_uploading = [&] {
            if (!job.uploading) {
                job.uploading = true;
                job.upload_start = Clock::now();
                if (upload_) {
                    upload_(true);
                }
            }
        };
        if (!job.batch.empty()) {
            const std::uint64_t slot_bytes = job.pack->matrices[part.matrix].bytes.size;
            const bool ran = gated([&] {
                mark_uploading();
                writer_.write_contiguous(
                    job.layer, part.matrix, job.slot, static_cast<std::uint16_t>(job.batch.size()), slot_bytes, bytes);
                job.upload_end = Clock::now();
            });
            if (!ran) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            job.written += bytes.size();
            return;
        }
        const bool whole_part = job.load && is_card_source_mode(job.mode);
        const std::size_t page = job.pack->matrices[part.matrix].page_bytes;
        const std::size_t call =
            whole_part ? std::max<std::size_t>(page, bytes.size()) : std::max(page, write_bytes_ / page * page);
        for (std::size_t pos = 0; pos < bytes.size(); pos += call) {
            const auto chunk = bytes.subspan(pos, std::min(call, bytes.size() - pos));
            // A copy's call boundary: with no reads to wait for, its parts take no time to arrive.
            if (copy && job.cancel.load()) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            const bool ran = gated([&] {
                mark_uploading();
                writer_.write(job.layer, part.matrix, job.slot, part.out_offset + pos, chunk);
                job.upload_end = Clock::now();
            });
            if (!ran) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            job.written += chunk.size();
        }
    } catch (const std::exception& e) {
        stop(
            job,
            placement::Result::Status::failed,
            std::string("write error in ") + job.pack->matrices[part.matrix].name + ": " + e.what());
    }
}

void Pipeline::finish(Job& job, placement::Result::Status status, std::string cause) {
    if (job.uploading && upload_) {
        upload_(false);
    }
    const auto now = Clock::now();
    if (job.first_submit == Clock::time_point{}) {
        job.first_submit = now;  // stopped before its first part
    }
    const std::size_t n = job.count();
    const float queue_ms = static_cast<float>(ms_between(job.applied, job.first_submit));
    const float read_ms = static_cast<float>(job.read_ms / static_cast<double>(n));
    const float upload_ms =
        job.uploading ? static_cast<float>(ms_between(job.upload_start, job.upload_end) / static_cast<double>(n))
                      : 0.0f;
    const float total_ms = static_cast<float>(ms_between(job.applied, now));
    const std::uint64_t per_bytes = job.written / n;
    const std::uint64_t rem_bytes = job.written % n;

    std::unique_lock lock(mu_);
    if (job.batch.empty()) {
        in_flight_.erase(job.id);
        finished_.push_back(Finished{
            job.id,
            status,
            job.written,
            queue_ms,
            read_ms,
            upload_ms,
            total_ms,
            std::move(cause),
            !job.copy.empty(),
            true});
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const BatchItem& item = job.batch[i];
            const bool last = (i + 1 == n);
            in_flight_.erase(item.id);
            finished_.push_back(Finished{
                item.id,
                status,
                per_bytes + (last ? rem_bytes : 0U),
                queue_ms,
                read_ms,
                upload_ms,
                total_ms,
                last ? std::move(cause) : cause,
                false,
                last});
        }
    }
    if (job.load) {
        loads_progress(status == placement::Result::Status::done, n, lock);
    }
}

}  // namespace ttiom::cache::detail
