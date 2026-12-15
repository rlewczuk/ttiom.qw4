// SPDX-License-Identifier: Apache-2.0

#pragma once

// A handler's progress seen from the test thread, and the routes the disconnect cases of HTTP and TLS share:
// GET /wait (Response::wait) and GET /flood (writes to a client that never reads).

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "server/http_server.hpp"
#include "test_client.hpp"

namespace ttiom::test::server {

class Probe {
public:
    void enter(ttiom::server::Response& w) {
        const std::lock_guard<std::mutex> lock(mutex_);
        entered_ = true;
        waker_ = w.waker();
        cv_.notify_all();
    }
    void done(ttiom::server::Wake w) {
        const std::lock_guard<std::mutex> lock(mutex_);
        result_ = w;
        returned_ = Clock::now();
        cv_.notify_all();
    }
    void record_flood_failure(double seconds) {
        const std::lock_guard<std::mutex> lock(mutex_);
        failing_write_s_ = seconds;
        wrote_false_ = true;
    }
    bool wait_entered() {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, slack(std::chrono::seconds(3)), [&] { return entered_; });
    }
    bool wait_result() {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, slack(std::chrono::seconds(12)), [&] { return result_.has_value(); });
    }
    void reset() {
        const std::lock_guard<std::mutex> lock(mutex_);
        entered_ = false;
        waker_.reset();
        result_.reset();
        failing_write_s_ = -1;
        wrote_false_ = false;
    }
    std::shared_ptr<ttiom::server::Waker> waker() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return waker_;
    }
    std::optional<ttiom::server::Wake> result() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return result_;
    }
    Clock::time_point returned() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return returned_;
    }
    double failing_write_s() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return failing_write_s_;
    }
    bool wrote_false() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return wrote_false_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool entered_ = false;
    std::shared_ptr<ttiom::server::Waker> waker_;
    std::optional<ttiom::server::Wake> result_;
    Clock::time_point returned_;
    double failing_write_s_ = -1;  // /flood: how long the failing write took
    bool wrote_false_ = false;
};

// GET /wait?<seconds> (default 10): wait(now + seconds), then a short reply unless gone.
inline void add_wait_route(ttiom::server::Router& r, Probe& probe) {
    namespace srv = ttiom::server;
    r.add("GET", "/wait", [&probe](const srv::Request& q, srv::Response& w) {
        probe.enter(w);
        const double s = q.query.empty() ? 10.0 : std::stod(q.query);
        const auto res =
            w.wait(Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s)));
        probe.done(res);
        if (res != srv::Wake::gone) {
            w.send(200, "text/plain", res == srv::Wake::woken ? "woken" : "deadline");
        }
    });
}

// GET /flood: a chunked body of 64 KiB pieces (bounded at 64 MiB) until a write fails; the failing write's
// time goes into probe.failing_write_s(), then probe.done(gone).
inline void add_flood_route(ttiom::server::Router& r, Probe& probe) {
    namespace srv = ttiom::server;
    r.add("GET", "/flood", [&probe](const srv::Request&, srv::Response& w) {
        w.start_chunked(200, "application/octet-stream");
        const std::string piece(std::size_t{64} * 1024, 'f');
        for (int i = 0; i < 1024; ++i) {
            const auto t0 = Clock::now();
            if (!w.write(piece)) {
                probe.record_flood_failure(seconds_since(t0));
                break;
            }
        }
        probe.done(srv::Wake::gone);
    });
}

}  // namespace ttiom::test::server
