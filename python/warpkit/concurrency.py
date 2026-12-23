"""Helpers for running a function over many argument sets, serially or in parallel.

Provides :func:`run_executor`, which maps a function over an iterator of
argument tuples using a thread pool or (for a single CPU) a synchronous
in-thread executor, and :class:`DummyExecutor`, the synchronous executor it
uses. Threads are enough because the compiled kernels release the GIL.
"""

from collections.abc import Callable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ThreadPoolExecutor,
    wait,
)
from itertools import islice
from threading import Lock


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
) -> None:
    """Call a function on every argument tuple from an iterator, optionally in parallel.

    Each item yielded by ``iterator`` is unpacked as positional arguments to
    ``fn``. With ``ncpus == 1`` every call runs synchronously in the current
    thread (via :class:`DummyExecutor`); otherwise the calls are distributed
    over a :class:`~concurrent.futures.ThreadPoolExecutor` with ``ncpus`` workers.
    Results are passed to ``post_fn`` as they complete, which may be out of
    submission order. The iterator is consumed lazily: at most
    ``2 * ncpus`` calls are queued or running at a time, so only that many
    argument tuples are held in memory at once.

    Parameters
    ----------
    ncpus : int
        Number of workers. ``1`` runs everything serially in the current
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

    Raises
    ------
    Exception
        Any exception raised by a call to ``fn`` is re-raised, whether or not
        ``post_fn`` is given. With a pool (``ncpus`` not 1), calls that have
        not started yet are cancelled; serially, every call has already run
        by the time the exception is raised.
    """
    executor = DummyExecutor() if ncpus == 1 else ThreadPoolExecutor(ncpus)

    # Keep a bounded window of jobs in flight rather than submitting the whole
    # iterator up front: the iterator typically builds a frame's arrays per
    # item, so draining it eagerly would hold every frame's inputs in memory.
    # Two jobs per worker keeps the pool busy while the next item is built.
    max_in_flight = 2 * max(ncpus, 1)
    jobs = enumerate(iterator)
    try:
        # keyed to the position of the arguments in the iterator
        futures: dict[Future[T], int] = {}
        while True:
            for idx, args in islice(jobs, max_in_flight - len(futures)):
                futures[executor.submit(fn, *args)] = idx
            if not futures:
                break
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            # Collect results as they complete. future.result() is called even
            # without a post_fn so that an exception raised by fn propagates.
            for future in done:
                idx = futures.pop(future)
                result = future.result()
                if post_fn is not None:
                    post_fn(idx, result)
    except BaseException:
        # Don't start queued work after a failure (or Ctrl+C)
        executor.shutdown(cancel_futures=True)
        raise
    executor.shutdown()
