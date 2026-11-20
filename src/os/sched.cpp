#include "os/sched.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define LEAF_PAUSE() _mm_pause()
#else
#define LEAF_PAUSE() std::this_thread::yield()
#endif

namespace leaf::os {

struct ThreadPool::Impl {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::vector<std::thread> workers;
    const std::function<void(int64_t, int)> * job = nullptr;
    std::atomic<int64_t> next{0};
    int64_t count = 0;
    int pending = 0;
    std::atomic<uint64_t> generation{0};
    std::atomic<bool> stop{false};

    void worker_loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            while (generation.load(std::memory_order_acquire) == seen &&
                   !stop.load(std::memory_order_relaxed) && spins < 4000) {
                LEAF_PAUSE();
                ++spins;
            }
            if (stop.load(std::memory_order_relaxed)) {
                return;
            }
            if (generation.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [&] {
                    return generation.load(std::memory_order_relaxed) != seen ||
                           stop.load(std::memory_order_relaxed);
                });
                if (stop.load(std::memory_order_relaxed)) {
                    return;
                }
            }
            seen = generation.load(std::memory_order_acquire);

            for (;;) {
                const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) {
                    break;
                }
                (*job)(i, id);
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (--pending == 0) {
                    done.notify_one();
                }
            }
        }
    }
};

ThreadPool::ThreadPool(int threads) : impl_(std::make_unique<Impl>()) {
    if (threads < 1) {
        threads = 1;
    }
    for (int i = 1; i < threads; ++i) {
        impl_->workers.emplace_back([this, i] { impl_->worker_loop(i); });
    }
}

ThreadPool::~ThreadPool() {
    impl_->stop.store(true, std::memory_order_relaxed);
    impl_->wake.notify_all();
    for (auto & t : impl_->workers) {
        t.join();
    }
}

int ThreadPool::size() const {
    return int(impl_->workers.size()) + 1;
}

void ThreadPool::parallel_for(int64_t count, const std::function<void(int64_t, int)> & fn) {
    if (count <= 0) {
        return;
    }
    if (impl_->workers.empty()) {
        for (int64_t i = 0; i < count; ++i) {
            fn(i, 0);
        }
        return;
    }

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->job = &fn;
        impl_->count = count;
        impl_->next.store(0, std::memory_order_relaxed);
        impl_->pending = int(impl_->workers.size());
        impl_->generation.fetch_add(1, std::memory_order_release);
    }
    impl_->wake.notify_all();

    for (;;) {
        const int64_t i = impl_->next.fetch_add(1, std::memory_order_relaxed);
        if (i >= count) {
            break;
        }
        fn(i, 0);
    }

    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->done.wait(lock, [&] { return impl_->pending == 0; });
}

namespace {

std::string read_small(const char * path) {
    std::FILE * f = std::fopen(path, "r");
    if (!f) return {};
    char buf[256];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    return std::string(buf);
}

int count_cpu_list(const std::string & text) {
    int count = 0;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ',' || text[i] == ' ' || text[i] == '\n')) ++i;
        if (i >= text.size()) break;
        char * end = nullptr;
        const long first = std::strtol(text.c_str() + i, &end, 10);
        if (end == text.c_str() + i) break;
        i = size_t(end - text.c_str());
        long last = first;
        if (i < text.size() && text[i] == '-') {
            ++i;
            last = std::strtol(text.c_str() + i, &end, 10);
            i = size_t(end - text.c_str());
        }
        if (last >= first) count += int(last - first + 1);
    }
    return count;
}

int physical_core_count() {
    std::set<std::pair<std::string, std::string>> cores;
    for (int cpu = 0; cpu < 256; ++cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        const std::string pkg = read_small((base + "physical_package_id").c_str());
        const std::string core = read_small((base + "core_id").c_str());
        if (pkg.empty() || core.empty()) {
            if (cpu > 0) break;
            continue;
        }
        cores.emplace(pkg, core);
    }
    return int(cores.size());
}

}  // namespace

int default_thread_count() {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc < 1) hc = 1;

    // On hybrid x86 the performance-core set carries the vector work best;
    // adding the atom cluster usually costs more in imbalance than it adds.
    const int perf = count_cpu_list(read_small("/sys/devices/cpu_core/cpus"));
    if (perf > 0 && perf <= int(hc)) {
        return perf;
    }
    const int physical = physical_core_count();
    if (physical > 0 && physical <= int(hc)) {
        return physical;
    }
    return int(hc);
}

}  // namespace leaf::os
