#ifndef WARPKIT_PARALLEL_H
#define WARPKIT_PARALLEL_H

// A process-wide worker pool for the warp kernels.
//
// One pool is shared by every call. A call runs chunks on its own thread as
// well as on the pool's workers (as ITK's pool multithreader did), so when
// Python runs N frames at once on its own threads (each call releases the
// GIL) at most N + size() - 1 threads compute, rather than N * size() with a
// pool per call.
//
// Pool size, in order of precedence:
//   1. WARPKIT_NUM_THREADS
//   2. ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS, then NSLOTS (the variables the
//      ITK-based kernels honoured, which pipelines may already set)
//   3. the CPUs this process may run on (sched_getaffinity on Linux,
//      std::thread::hardware_concurrency elsewhere)
// clamped to [1, 128].

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

namespace warpkit {

namespace detail {

inline int env_thread_count(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return 0;
    }
    return std::atoi(value);
}

inline std::size_t default_thread_count() {
    int count = env_thread_count("WARPKIT_NUM_THREADS");
    if (count <= 0) {
        // ITK read these in this order and let the later one win.
        const int nslots = env_thread_count("NSLOTS");
        const int itk = env_thread_count("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS");
        count = itk > 0 ? itk : nslots;
    }
    if (count <= 0) {
#if defined(__linux__)
        cpu_set_t mask;
        if (sched_getaffinity(0, sizeof(cpu_set_t), &mask) == 0) {
            count = CPU_COUNT(&mask);
        }
#endif
        if (count <= 0) {
            count = static_cast<int>(std::thread::hardware_concurrency());
        }
    }
    return static_cast<std::size_t>(std::clamp(count, 1, 128));
}

inline long current_pid() {
#if defined(_WIN32)
    return 0;
#else
    return static_cast<long>(getpid());
#endif
}

}  // namespace detail

class ThreadPool {
   public:
    explicit ThreadPool(std::size_t num_threads) : num_threads_(std::max<std::size_t>(num_threads, 1)) {
        // The calling thread works too, so start one fewer worker. Reserve
        // first so that only thread creation itself can throw below.
        workers_.reserve(num_threads_ - 1);
        for (std::size_t i = 1; i < num_threads_; ++i) {
            try {
                workers_.emplace_back([this] { work(); });
            } catch (...) {
                // Out of threads or memory (e.g. a process or container
                // limit): run with the workers that did start rather than let
                // the running ones be destroyed joinable, which would abort.
                // Results do not depend on the count.
                num_threads_ = workers_.size() + 1;
                break;
            }
        }
    }

    // Only a locally constructed pool is ever destroyed; global() leaks its own.
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const { return num_threads_; }

    /**
     * @brief The shared pool. Created on first use and deliberately leaked:
     * joining worker threads from a static destructor during interpreter
     * shutdown is unsafe. A forked child gets a fresh pool, since fork() copies
     * only the calling thread.
     */
    static ThreadPool& global() {
#if !defined(_WIN32)
        // fork() waits until no other thread holds create_mutex, so a child
        // never inherits it locked by a thread that does not exist there.
        static const bool fork_handlers = [] {
            pthread_atfork([] { create_mutex().lock(); }, [] { create_mutex().unlock(); },
                           [] { create_mutex().unlock(); });
            return true;
        }();
        (void)fork_handlers;
#endif
        static ThreadPool* pool = nullptr;
        static long owner_pid = 0;
        std::lock_guard<std::mutex> lock(create_mutex());
        const long pid = detail::current_pid();
        if (pool == nullptr || owner_pid != pid) {
            pool = new ThreadPool(detail::default_thread_count());
            owner_pid = pid;
        }
        return *pool;
    }

    /**
     * @brief Run body(begin, end) over [0, n) split into contiguous chunks,
     * using the pool's workers and the calling thread. Blocks until every
     * chunk is done; rethrows the first exception a chunk raised.
     */
    template <typename Body>
    void parallel_for(std::ptrdiff_t n, Body&& body) {
        if (n <= 0) {
            return;
        }
        const std::ptrdiff_t max_chunks = static_cast<std::ptrdiff_t>(4 * num_threads_);
        const std::ptrdiff_t num_chunks = std::min(n, max_chunks);
        if (num_threads_ == 1 || num_chunks == 1) {
            body(std::ptrdiff_t{0}, n);
            return;
        }

        struct Job {
            std::function<void(std::ptrdiff_t, std::ptrdiff_t)> body;
            std::ptrdiff_t n = 0;
            std::ptrdiff_t num_chunks = 0;
            std::atomic<std::ptrdiff_t> next{0};
            std::atomic<std::ptrdiff_t> done{0};
            std::mutex mutex;
            std::condition_variable cv;
            std::exception_ptr error;

            // Claim and run chunks until none are left.
            void run() {
                for (;;) {
                    const std::ptrdiff_t c = next.fetch_add(1);
                    if (c >= num_chunks) {
                        return;
                    }
                    const std::ptrdiff_t begin = n * c / num_chunks;
                    const std::ptrdiff_t end = n * (c + 1) / num_chunks;
                    try {
                        body(begin, end);
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (!error) {
                            error = std::current_exception();
                        }
                    }
                    if (done.fetch_add(1) + 1 == num_chunks) {
                        std::lock_guard<std::mutex> lock(mutex);
                        cv.notify_all();
                    }
                }
            }
        };

        auto job = std::make_shared<Job>();
        job->body = std::ref(body);
        job->n = n;
        job->num_chunks = num_chunks;

        const std::size_t helpers = std::min<std::size_t>(num_threads_ - 1, static_cast<std::size_t>(num_chunks - 1));
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (std::size_t i = 0; i < helpers; ++i) {
                // A helper that starts after every chunk is claimed returns at
                // once without touching body; the shared_ptr keeps job alive.
                tasks_.emplace_back([job] { job->run(); });
            }
        }
        cv_.notify_all();

        job->run();
        {
            std::unique_lock<std::mutex> lock(job->mutex);
            job->cv.wait(lock, [&] { return job->done.load() == job->num_chunks; });
        }
        if (job->error) {
            std::rethrow_exception(job->error);
        }
    }

   private:
    // Guards creation of the global pool; shared with the fork handlers.
    static std::mutex& create_mutex() {
        static std::mutex mutex;
        return mutex;
    }

    void work() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) {
                    return;
                }
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            task();
        }
    }

    std::size_t num_threads_;
    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;
};

/** Run body(begin, end) over [0, n) on the shared pool. */
template <typename Body>
void parallel_for(std::ptrdiff_t n, Body&& body) {
    ThreadPool::global().parallel_for(n, std::forward<Body>(body));
}

}  // namespace warpkit

#endif
