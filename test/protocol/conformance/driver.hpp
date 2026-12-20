// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "subprocess.hpp"
#include "ttiom/protocol/request.hpp"

// The conformance driver (003-SERVER/CONFORMANCE): one engine process, any argv prefix, driven through its pipes.
// Every line it writes is checked with the strict parse_event at finish(); a line that fails is a problem of the
// Outcome naming the engine, the stream and the line. Scenarios run on worker threads and only record: the doctest
// assertions run on the Outcome afterwards.
namespace ttiom::test::conformance {

using nlohmann::json;
using Clock = Subprocess::Clock;
using Stream = Subprocess::Stream;

struct Engine {
    std::string name;
    std::vector<std::string> argv;  // the prefix; a Run appends its --set keys
};

double timeout_factor();                // TTIOM_TEST_TIMEOUT_FACTOR, at least 1
Clock::duration bound(double seconds);  // seconds times the factor
double seconds(Clock::duration d);

struct Line {
    std::string text;
    json j;  // the parsed object, null when the line is not JSON
    Clock::time_point at;
};
using Pred = std::function<bool(const json&)>;

struct Outcome {
    Subprocess::Finished f;
    std::vector<Line> out, err;
    std::vector<std::string> problems;            // strict-parse failures and the scenario's own failures
    std::map<std::string, Clock::time_point> at;  // the scenario's instants (mark())
    json notes = json::object();                  // values the scenario derived (e.g. a stop string)
};

class Run {
public:
    Run(const Engine& engine, const std::vector<std::string>& sets);  // sets: "key=value", each after --set

    bool send(const ttiom::protocol::Request& r);  // serialize()'s line
    bool send_raw(std::string_view bytes);
    void close_stdin() { p_.close_stdin(); }
    void signal(int sig) { p_.signal(sig); }
    void hold_stdout() { p_.hold_stdout(); }  // stdout stays unread until finish()

    // Whether a line of `stream`, read so far or within bound(seconds), holds pred; false (and a problem naming
    // `what`) when none comes.
    bool wait(Stream stream, const Pred& pred, double seconds, std::string_view what);
    Clock::time_point mark(const std::string& name);  // now, kept as Outcome::at[name]
    void problem(const std::string& what);
    void note(const std::string& key, json value) { notes_[key] = std::move(value); }

    // Both pipes to EOF and the wait status, SIGKILL after bound(seconds); every line strictly checked.
    Outcome finish(double seconds);

private:
    std::string engine_;
    Subprocess p_;
    std::vector<std::string> problems_;
    std::map<std::string, Clock::time_point> at_;
    json notes_ = json::object();
};

// ---- patterns over parsed lines ----

// Every key of `fields` present in the line with an equal value.
Pred has(json fields);
std::vector<const Line*> select(const std::vector<Line>& lines, const Pred& pred);
std::ptrdiff_t first(const std::vector<Line>& lines, const Pred& pred);  // index, -1 when none
std::ptrdiff_t last(const std::vector<Line>& lines, const Pred& pred);
std::size_t count(const std::vector<Line>& lines, const Pred& pred);
// The one final of `id`, nullptr unless exactly one.
const Line* final_of(const std::vector<Line>& out, const std::string& id);
std::vector<const Line*> tokens_of(const std::vector<Line>& out, const std::string& id);
std::string text_of(const std::vector<Line>& out, const std::string& id);  // its token texts, concatenated

// Runs an immutable list of named tasks on a bounded worker pool, joining every worker on destruction.
template <typename T>
class ScenarioPool {
public:
    struct Task {
        std::string name;
        std::function<T()> run;
    };

    ScenarioPool(std::vector<Task> tasks, std::size_t max_concurrency) :
        tasks_(std::move(tasks)), promises_(tasks_.size()) {
        for (std::size_t i = 0; i < tasks_.size(); ++i) {
            const auto [it, inserted] = futures_.emplace(tasks_[i].name, promises_[i].get_future().share());
            if (!inserted) {
                throw std::invalid_argument("duplicate scenario name: " + tasks_[i].name);
            }
        }
        if (tasks_.empty()) {
            return;
        }
        const std::size_t worker_count = std::clamp<std::size_t>(max_concurrency, 1, tasks_.size());
        workers_.reserve(worker_count);
        try {
            for (std::size_t w = 0; w < worker_count; ++w) {
                workers_.emplace_back([this] { worker(); });
            }
        } catch (...) {
            next_.store(tasks_.size(), std::memory_order_relaxed);
            join();
            throw;
        }
    }

    ~ScenarioPool() { join(); }

    ScenarioPool(const ScenarioPool&) = delete;
    ScenarioPool& operator=(const ScenarioPool&) = delete;
    ScenarioPool(ScenarioPool&&) = delete;
    ScenarioPool& operator=(ScenarioPool&&) = delete;

    const T& get(const std::string& name) const { return futures_.at(name).get(); }

private:
    void worker() {
        for (;;) {
            const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks_.size()) {
                return;
            }
            try {
                promises_[i].set_value(tasks_[i].run());
            } catch (...) {
                promises_[i].set_exception(std::current_exception());
            }
        }
    }

    void join() {
        for (std::thread& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    std::vector<Task> tasks_;
    std::vector<std::promise<T>> promises_;
    std::map<std::string, std::shared_future<T>> futures_;
    std::atomic<std::size_t> next_{0};
    std::vector<std::thread> workers_;
};

}  // namespace ttiom::test::conformance
