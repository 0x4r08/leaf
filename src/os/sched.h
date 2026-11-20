#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace leaf::os {

// Persistent worker pool with a short spin before sleeping. The calling thread
// takes part in every parallel region so small jobs do not pay a wake-up cost.
class ThreadPool {
public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool & operator=(const ThreadPool &) = delete;

    int size() const;
    void parallel_for(int64_t count, const std::function<void(int64_t, int)> & fn);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int default_thread_count();

}  // namespace leaf::os
