"""Control how many CPUs are used, and run a function over many argument sets.

:func:`cpu_limit` is the one place that decides the number of CPUs. Functions that
take ``n_cpus`` apply it with :func:`limits_cpus`.

Also provides :func:`run_executor`, which maps a function over an iterator of
argument tuples using a thread pool or (for a single CPU) a synchronous
in-thread executor, and :class:`DummyExecutor`, the synchronous executor it
uses. Threads are enough because the compiled kernels release the GIL.
"""

import functools
import inspect
import logging
import os
import sys
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Executor,
    Future,
    ThreadPoolExecutor,
    wait,
)
from contextlib import contextmanager
from threading import BoundedSemaphore, Lock, Thread
from typing import Any

# threadpoolctl has no type information
import threadpoolctl  # pyright: ignore[reportMissingTypeStubs]

from ._core import set_thread_limit, thread_count

logger = logging.getLogger(__name__)


@contextmanager
def _kernel_limit(limit: int) -> Generator[None]:
    """Limit the threads of the compiled kernels this thread calls."""
    previous = set_thread_limit(limit)
    try:
        yield
    finally:
        set_thread_limit(previous)


class _BlasLimits:
    """The limits on numpy's linear algebra that are active in this process.

    BLAS has one setting for the whole process, so blocks that overlap on
    different threads share it: the lowest active limit applies, and the last
    block to end restores the original setting. The setting is never raised.

    On macOS, numpy may use Accelerate, which manages its own threads and is left
    alone.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._active: list[int] = []
        self._original: list[tuple[Any, int]] = []
        # a child process must not inherit the lock held by another thread
        if sys.platform != "win32":
            os.register_at_fork(
                before=self._lock.acquire,
                after_in_parent=self._lock.release,
                after_in_child=self._lock.release,
            )

    @contextmanager
    def limit(self, limit: int) -> Generator[None]:
        with self._lock:
            if not self._active:
                blas: Any = threadpoolctl.ThreadpoolController().select(user_api="blas")
                self._original = [
                    (lib, lib.num_threads) for lib in blas.lib_controllers
                ]
            self._active.append(limit)
            self._apply()
        try:
            yield
        finally:
            with self._lock:
                self._active.remove(limit)
                self._apply()

    def _apply(self) -> None:
        wanted = [min([original, *self._active]) for _, original in self._original]

        def differs() -> bool:
            return any(
                library.num_threads != number
                for (library, _), number in zip(self._original, wanted, strict=True)
            )

        def apply() -> None:
            for (library, _), number in zip(self._original, wanted, strict=True):
                library.set_num_threads(number)

        # While a thread that set the number is alive, OpenBLAS ignores what other
        # threads set. So do it from a thread that ends right away, and only if
        # that has no effect from this one, which may have set it before.
        if differs():
            setter = Thread(target=apply)
            setter.start()
            setter.join()
            if differs():
                apply()


_blas_limit = _BlasLimits().limit


def _within_limit(n_cpus: int) -> int:
    """Return ``n_cpus``, lowered to the limit of the current thread if it has one."""
    if n_cpus < 1:
        raise ValueError(f"n_cpus must be at least 1; got {n_cpus}")
    enclosing = set_thread_limit(0)
    set_thread_limit(enclosing)
    return min(n_cpus, enclosing) if enclosing else n_cpus


@contextmanager
def cpu_limit(n_cpus: int | None = None, default: int | None = None) -> Generator[int]:
    """Limit the CPUs that warpkit uses in a ``with`` block.

    The limit covers the threads that process frames, the threads inside the
    compiled kernels and those of numpy's linear algebra. It applies to calls made
    from the current thread. Limits can be nested: an inner one can only lower
    the number.

    Parameters
    ----------
    n_cpus : int or None, optional
        Number of CPUs. None keeps the limit of an enclosing block.
    default : int or None, optional
        Number of CPUs if there is neither. None stands for all CPUs available to
        the process.

    Yields
    ------
    int
        The number of CPUs that may be used.

    Raises
    ------
    ValueError
        If ``n_cpus`` is less than 1.
    """
    limit = thread_count(default) if n_cpus is None else _within_limit(n_cpus)
    if "WARPKIT_NUM_THREADS" in os.environ:
        logger.warning(
            "WARPKIT_NUM_THREADS has no effect; set n_cpus (--n-cpus) instead"
        )
    with _kernel_limit(limit), _blas_limit(limit):
        yield limit


def limits_cpus[**P, T](
    default: int | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Return a decorator that applies a function's ``n_cpus`` to all it does.

    The function runs in a :func:`cpu_limit` block and receives the resulting
    number as ``n_cpus``.

    Parameters
    ----------
    default : int or None, optional
        See :func:`cpu_limit`.

    Returns
    -------
    Callable
        Decorator for a function with an ``n_cpus`` parameter.
    """

    def decorate(fn: Callable[P, T]) -> Callable[P, T]:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def limited(*args: P.args, **kwargs: P.kwargs) -> T:
            bound = signature.bind(*args, **kwargs)
            with cpu_limit(bound.arguments.get("n_cpus"), default) as n_cpus:
                bound.arguments["n_cpus"] = n_cpus
                return fn(*bound.args, **bound.kwargs)

        return limited

    return decorate


class DummyExecutor(Executor):
    """Executor that runs each submitted call immediately in the calling thread.

    Implements the :class:`concurrent.futures.Executor` interface without any
    worker threads or processes: :meth:`submit` runs the function to completion
    before returning an already-resolved :class:`~concurrent.futures.Future`.
    """

    def __init__(self) -> None:
        self._shutdown = False
        self._shutdownLock = Lock()

    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        """Run ``fn(*args, **kwargs)`` synchronously and wrap the outcome in a future.

        Parameters
        ----------
        fn : Callable
            Function to call.
        *args : Any
            Positional arguments passed to ``fn``.
        **kwargs : Any
            Keyword arguments passed to ``fn``.

        Returns
        -------
        concurrent.futures.Future
            A completed future holding the return value of ``fn``, or the
            exception ``fn`` raised.

        Raises
        ------
        RuntimeError
            If :meth:`shutdown` has already been called.
        """
        with self._shutdownLock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")

            f: Future[T] = Future()
            try:
                result = fn(*args, **kwargs)
            except BaseException as e:
                f.set_exception(e)
            else:
                f.set_result(result)

            return f

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Mark the executor as shut down so that further submissions fail.

        Parameters
        ----------
        wait : bool, default True
            Ignored; accepted for compatibility with
            :meth:`concurrent.futures.Executor.shutdown`.
        cancel_futures : bool, default False
            Ignored; accepted for compatibility with
            :meth:`concurrent.futures.Executor.shutdown`.
        """
        with self._shutdownLock:
            self._shutdown = True


def run_executor[*Ts, T](
    ncpus: int,
    fn: Callable[[*Ts], T],
    iterator: Iterator[tuple[*Ts]],
    post_fn: Callable[[int, T], object] | None = None,
    n_items: int | None = None,
    in_order: bool = False,
) -> None:
    """Call a function on every argument tuple from an iterator, optionally in parallel.

    Each item yielded by ``iterator`` is unpacked as positional arguments to
    ``fn``. With ``ncpus == 1`` every call runs synchronously in the current
    thread (via :class:`DummyExecutor`); otherwise the calls are distributed
    over a :class:`~concurrent.futures.ThreadPoolExecutor` with ``ncpus`` workers.
    Results are passed to ``post_fn`` as they complete, which may be out of
    submission order unless ``in_order`` is set. The iterator is consumed lazily:
    at most ``2 * ncpus`` calls are queued, running or waiting for ``post_fn`` at a
    time, so only that many argument tuples and results are held in memory at once.

    No more than ``ncpus`` CPUs are busy at any time. That includes the calling
    thread, which runs ``iterator`` and ``post_fn``, and the threads that the
    compiled kernels start in any of them. Inside a :func:`cpu_limit` block,
    ``ncpus`` is lowered to that limit.

    Parameters
    ----------
    ncpus : int
        Number of CPUs to use. ``1`` runs everything serially in the current
        thread.
    fn : Callable
        Function to call once per item of ``iterator``, with the item unpacked
        as positional arguments.
    iterator : Iterator
        Iterator yielding one tuple of positional arguments per call.
    post_fn : Callable or None, optional
        Function called as ``post_fn(idx, result)`` for each completed call,
        where ``idx`` is the zero-based position of the call's arguments in
        ``iterator`` and ``result`` is the return value of ``fn``. When None,
        results are discarded.
    n_items : int or None, optional
        Number of items ``iterator`` yields, if known. When there are fewer than
        ``ncpus``, the compiled kernels share the CPUs that are left over.
    in_order : bool, default False
        Whether ``post_fn`` gets the results in the order of ``iterator``.

    Raises
    ------
    Exception
        Any exception raised by a call to ``fn`` is re-raised, whether or not
        ``post_fn`` is given. Calls that have not started by then never run.
    """
    ncpus = _within_limit(ncpus)
    workers = ncpus if n_items is None else min(ncpus, max(n_items, 1))
    threads_per_call = ncpus // workers
    # held by whatever is computing: a worker, or this thread
    busy = BoundedSemaphore(workers)
    # what went wrong; no call may start after that
    errors: list[BaseException] = []

    def call(*args: *Ts) -> T:
        with busy, _kernel_limit(threads_per_call):
            if errors:
                raise CancelledError
            try:
                return fn(*args)
            except BaseException as e:
                errors.append(e)
                raise

    # Keep a bounded window of jobs in flight rather than submitting the whole
    # iterator up front: the iterator typically builds a frame's arrays per
    # item, so draining it eagerly would hold every frame's inputs in memory.
    # Two jobs per worker keeps the pool busy while the next item is built.
    max_in_flight = 2 * workers
    jobs = enumerate(iterator)
    # keyed to the position of the arguments in the iterator
    futures: dict[Future[T], int] = {}
    # the limits also hold for this thread, and until the last worker is done
    with _kernel_limit(threads_per_call), _blas_limit(threads_per_call):
        executor = DummyExecutor() if workers == 1 else ThreadPoolExecutor(workers)
        try:
            while True:
                while len(futures) < max_in_flight and not errors:
                    with busy:
                        job = None if errors else next(jobs, None)
                    if job is None:
                        break
                    futures[executor.submit(call, *job[1])] = job[0]
                if errors:
                    raise errors[0]
                if not futures:
                    break
                # the first key is the oldest call
                awaited = [next(iter(futures))] if in_order else futures
                done, _ = wait(awaited, return_when=FIRST_COMPLETED)
                # Collect results as they complete, even without a post_fn
                for future in done:
                    if errors:
                        raise errors[0]
                    idx = futures.pop(future)
                    result = future.result()
                    if post_fn is not None:
                        with busy:
                            post_fn(idx, result)
        except BaseException as e:
            # Don't start queued work after a failure (or Ctrl+C)
            errors.append(e)
            raise
        finally:
            executor.shutdown(cancel_futures=True)
