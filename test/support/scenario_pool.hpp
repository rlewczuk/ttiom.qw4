// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ttiom::test {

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

}  // namespace ttiom::test
