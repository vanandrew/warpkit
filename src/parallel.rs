//! A process-wide worker pool for the warp kernels.
//!
//! One pool is shared by every call. A call runs chunks on its own thread as
//! well as on the pool's workers, so when
//! Python runs N frames at once on its own threads (each call releases the
//! GIL) at most N + size() - 1 threads compute, rather than N * size() with a
//! pool per call. The limits below lower that further.
//!
//! A call uses at most `thread_count` threads, its own included: the limit of
//! the calling thread (see `set_thread_limit`), which Python sets from `n_cpus`
//! (`warpkit.concurrency.cpu_limit`), or else the CPUs this process may run on
//! (`sched_getaffinity` on Linux, the hardware thread count elsewhere),
//! clamped to [1, 128]. The pool is only started by a call that may use more
//! than one thread.
//!
//! Work is split into contiguous chunks whose bounds depend only on the
//! problem size and the number of threads, and every kernel either writes each output
//! element from exactly one chunk or combines per-chunk partials in chunk
//! order, so results do not depend on scheduling.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

type Task = Box<dyn FnOnce() + Send + 'static>;

#[cfg(target_os = "linux")]
fn affinity_cpu_count() -> i64 {
    // SAFETY: cpu_set_t is plain data; sched_getaffinity fills it.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask) == 0 {
            i64::from(libc::CPU_COUNT(&mask))
        } else {
            0
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn affinity_cpu_count() -> i64 {
    0
}

/// Upper bound of every thread count.
const MAX_THREADS: usize = 128;

/// The number of CPUs this process may run on.
fn available_cpu_count() -> usize {
    let mut count = affinity_cpu_count();
    if count <= 0 {
        count = std::thread::available_parallelism().map_or(1, |n| n.get() as i64);
    }
    count.clamp(1, MAX_THREADS as i64) as usize
}

thread_local! {
    /// Most threads a call made from this thread may use; 0 for no limit.
    static THREAD_LIMIT: Cell<usize> = const { Cell::new(0) };
}

/// Limit the threads used by later calls from the calling thread, itself
/// included; 0 removes the limit. Returns the limit it replaces.
pub fn set_thread_limit(limit: usize) -> usize {
    THREAD_LIMIT.replace(limit)
}

/// The number of threads a call from the calling thread uses. `default`
/// replaces the number of available CPUs if there is no limit.
pub fn thread_count(default: Option<usize>) -> usize {
    match THREAD_LIMIT.get() {
        0 => default.unwrap_or_else(available_cpu_count).max(1),
        limit => limit,
    }
}

struct Queue {
    tasks: Mutex<VecDeque<Task>>,
    ready: Condvar,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Tasks never panic while holding a pool lock (chunk panics are caught),
    // so a poisoned lock still guards consistent data.
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct ThreadPool {
    num_threads: usize,
    queue: Arc<Queue>,
}

/// One parallel_for call, shared between the caller and the helper tasks.
struct Job {
    /// The caller's body with its lifetime erased; see `ThreadPool::parallel_for`.
    body: *const (dyn Fn(usize, usize) + Sync),
    n: usize,
    num_chunks: usize,
    next: AtomicUsize,
    done: Mutex<usize>,
    all_done: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `body` points to a `Sync` closure that outlives every dereference
// (parallel_for waits for all chunks before returning); the rest is Sync.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Claim and run chunks until none are left.
    fn run(&self) {
        loop {
            let c = self.next.fetch_add(1, Ordering::Relaxed);
            if c >= self.num_chunks {
                // A helper that starts after every chunk is claimed returns
                // here without touching `body`.
                return;
            }
            let begin = self.n * c / self.num_chunks;
            let end = self.n * (c + 1) / self.num_chunks;
            // SAFETY: chunk c is unfinished, so the caller is still waiting
            // in parallel_for and the closure is alive.
            let body = unsafe { &*self.body };
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| body(begin, end))) {
                let mut slot = lock(&self.panic);
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
            let mut done = lock(&self.done);
            *done += 1;
            if *done == self.num_chunks {
                self.all_done.notify_all();
            }
        }
    }
}

impl ThreadPool {
    fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let queue = Arc::new(Queue {
            tasks: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
        });
        // The calling thread works too, so start one fewer worker.
        let mut started = 1;
        for i in 1..num_threads {
            let q = Arc::clone(&queue);
            let spawned = std::thread::Builder::new()
                .name(format!("warpkit-{i}"))
                .spawn(move || work(&q));
            if spawned.is_err() {
                // Out of threads or memory (e.g. a process or container
                // limit): run with the workers that did start. Results do not
                // depend on the count.
                break;
            }
            started += 1;
        }
        // Workers are detached and live as long as the process: the pool is
        // never dropped (see `global`).
        ThreadPool {
            num_threads: started,
            queue,
        }
    }

    /// Run `body(begin, end)` over `[0, n)` split into contiguous chunks, on
    /// the calling thread and at most `max_threads - 1` of the pool's workers.
    /// Blocks until every chunk is done; re-raises the first panic a chunk
    /// raised.
    pub fn parallel_for<F>(&self, n: usize, max_threads: usize, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if n == 0 {
            return;
        }
        let num_threads = self.num_threads.min(max_threads);
        let num_chunks = n.min(4 * num_threads);
        if num_threads <= 1 || num_chunks == 1 {
            body(0, n);
            return;
        }

        let body_ref: &(dyn Fn(usize, usize) + Sync) = &body;
        // SAFETY: erase the borrow's lifetime so helper tasks can hold it. Every
        // dereference happens while a chunk is unfinished, and this function
        // does not return (or unwind) until all chunks have finished, so the
        // closure outlives each use.
        let body_ptr: *const (dyn Fn(usize, usize) + Sync + 'static) =
            unsafe { std::mem::transmute(body_ref as *const (dyn Fn(usize, usize) + Sync)) };
        let job = Arc::new(Job {
            body: body_ptr,
            n,
            num_chunks,
            next: AtomicUsize::new(0),
            done: Mutex::new(0),
            all_done: Condvar::new(),
            panic: Mutex::new(None),
        });

        let helpers = (num_threads - 1).min(num_chunks - 1);
        {
            let mut tasks = lock(&self.queue.tasks);
            for _ in 0..helpers {
                let job = Arc::clone(&job);
                tasks.push_back(Box::new(move || job.run()));
            }
        }
        self.queue.ready.notify_all();

        job.run();
        {
            let mut done = lock(&job.done);
            while *done != num_chunks {
                done = job.all_done.wait(done).unwrap_or_else(|e| e.into_inner());
            }
        }
        let payload = lock(&job.panic).take();
        if let Some(payload) = payload {
            resume_unwind(payload);
        }
    }
}

fn work(queue: &Queue) {
    loop {
        let task = {
            let mut tasks = lock(&queue.tasks);
            loop {
                if let Some(task) = tasks.pop_front() {
                    break task;
                }
                tasks = queue.ready.wait(tasks).unwrap_or_else(|e| e.into_inner());
            }
        };
        task();
    }
}

// ---------------------------------------------------------------------------
// The shared pool.
//
// Created on first use and deliberately leaked: joining worker threads during
// interpreter shutdown is unsafe. fork() copies only the calling thread, so a
// child gets a fresh pool (the pool records the pid that made it). The mutex
// guarding creation is a raw pthread mutex taken around fork() by atfork
// handlers, so a child never inherits it locked by a thread it does not have.
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod global {
    use super::{ThreadPool, available_cpu_count};
    use std::cell::UnsafeCell;
    use std::sync::Once;

    struct Slot {
        mutex: UnsafeCell<libc::pthread_mutex_t>,
        pool: UnsafeCell<Option<(libc::pid_t, &'static ThreadPool)>>,
    }

    // SAFETY: `pool` is only touched with `mutex` held.
    unsafe impl Sync for Slot {}

    static SLOT: Slot = Slot {
        mutex: UnsafeCell::new(libc::PTHREAD_MUTEX_INITIALIZER),
        pool: UnsafeCell::new(None),
    };
    static FORK_HANDLERS: Once = Once::new();

    extern "C" fn lock_slot() {
        // SAFETY: a statically initialised mutex.
        unsafe { libc::pthread_mutex_lock(SLOT.mutex.get()) };
    }

    extern "C" fn unlock_slot() {
        // SAFETY: held by this thread since the prepare handler.
        unsafe { libc::pthread_mutex_unlock(SLOT.mutex.get()) };
    }

    /// Register the fork handlers that keep `SLOT` consistent across
    /// `fork()`. Module init calls this, so no thread can fork while another
    /// is inside the one-time registration (the child would wait on it
    /// forever); `pool` calls it too, for Rust callers outside the module.
    pub fn register_fork_handlers() {
        FORK_HANDLERS.call_once(|| {
            // SAFETY: registering plain extern "C" functions.
            unsafe { libc::pthread_atfork(Some(lock_slot), Some(unlock_slot), Some(unlock_slot)) };
        });
    }

    pub fn pool() -> &'static ThreadPool {
        register_fork_handlers();
        lock_slot();
        // SAFETY: SLOT.mutex is held.
        let slot = unsafe { &mut *SLOT.pool.get() };
        let pid = unsafe { libc::getpid() };
        let pool = match *slot {
            Some((owner, pool)) if owner == pid => pool,
            _ => {
                let pool: &'static ThreadPool =
                    Box::leak(Box::new(ThreadPool::new(available_cpu_count())));
                *slot = Some((pid, pool));
                pool
            }
        };
        unlock_slot();
        pool
    }
}

#[cfg(not(unix))]
mod global {
    use super::{ThreadPool, available_cpu_count};
    use std::sync::OnceLock;

    pub fn register_fork_handlers() {}

    pub fn pool() -> &'static ThreadPool {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| ThreadPool::new(available_cpu_count()))
    }
}

pub use global::register_fork_handlers;

/// Run `body(begin, end)` over `[0, n)` on the shared pool, with at most
/// `thread_count` threads.
pub fn parallel_for<F>(n: usize, body: F)
where
    F: Fn(usize, usize) + Sync,
{
    let max_threads = thread_count(None);
    if max_threads == 1 {
        // do not start a pool that will not be used
        if n > 0 {
            body(0, n);
        }
        return;
    }
    global::pool().parallel_for(n, max_threads, body);
}

/// A slice that parallel chunks write to at disjoint indices.
///
/// The kernels split their output so no two chunks touch the same element;
/// this wrapper lets each chunk hold a shared handle to the buffer.
pub struct SharedMut<'a, T> {
    ptr: *mut T,
    len: usize,
    _marker: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: callers guarantee that concurrent writes never overlap (see the
// type's docs).
unsafe impl<T: Send> Send for SharedMut<'_, T> {}
unsafe impl<T: Send> Sync for SharedMut<'_, T> {}

impl<'a, T: Copy> SharedMut<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        SharedMut {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _marker: std::marker::PhantomData,
        }
    }

    /// # Safety
    /// No other chunk may access index `i` concurrently.
    #[inline]
    pub unsafe fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }

    /// # Safety
    /// No other chunk may access index `i` concurrently.
    #[inline]
    pub unsafe fn set(&self, i: usize, value: T) {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) = value };
    }

    /// The `len` elements from `start` on, for a chunk that owns them all.
    ///
    /// # Safety
    /// Nothing else may access these elements while the slice is in use.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start <= self.len && len <= self.len - start);
        // SAFETY: in bounds as just checked, and the caller has them to itself.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_range_once() {
        let pool = ThreadPool::new(4);
        let mut hits = vec![0u32; 1000];
        let shared = SharedMut::new(&mut hits);
        pool.parallel_for(1000, 4, |b, e| {
            for i in b..e {
                unsafe { shared.set(i, shared.get(i) + 1) };
            }
        });
        assert!(hits.iter().all(|&h| h == 1));
    }

    #[test]
    fn uses_no_more_threads_than_allowed() {
        let pool = ThreadPool::new(8);
        for allowed in [1, 2, 3] {
            let running = AtomicUsize::new(0);
            let most = AtomicUsize::new(0);
            pool.parallel_for(64, allowed, |_, _| {
                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(2));
                running.fetch_sub(1, Ordering::SeqCst);
            });
            assert!(most.load(Ordering::SeqCst) <= allowed);
        }
    }

    #[test]
    fn limit_belongs_to_the_thread() {
        assert_eq!(set_thread_limit(3), 0);
        assert_eq!(thread_count(None), 3);
        assert_eq!(thread_count(Some(5)), 3);
        let other = std::thread::spawn(|| set_thread_limit(0)).join().unwrap();
        assert_eq!(other, 0);
        assert_eq!(set_thread_limit(0), 3);
    }

    #[test]
    fn panic_propagates() {
        let pool = ThreadPool::new(4);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(100, 4, |b, _| {
                if b > 50 {
                    panic!("boom");
                }
            })
        }));
        assert!(result.is_err());
    }
}
