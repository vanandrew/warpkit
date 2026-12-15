import threading

import numpy as np
import pytest

from warpkit.concurrency import DummyExecutor, run_executor


def _add(x, y):
    return x + y


def _raise():
    raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# DummyExecutor unit tests
# ---------------------------------------------------------------------------


def test_dummy_executor_submit_returns_future_with_result():
    executor = DummyExecutor()
    fut = executor.submit(_add, 2, 3)
    assert fut.result() == 5


def test_dummy_executor_captures_exceptions_on_future():
    executor = DummyExecutor()
    fut = executor.submit(_raise)
    with pytest.raises(RuntimeError, match="boom"):
        fut.result()


def test_dummy_executor_rejects_submit_after_shutdown():
    executor = DummyExecutor()
    executor.shutdown()
    with pytest.raises(RuntimeError, match="cannot schedule new futures"):
        executor.submit(_add, 1, 2)


# ---------------------------------------------------------------------------
# run_executor across all three executor backends
# ---------------------------------------------------------------------------


def _gather_results(ncpus, executor_type):
    out = np.zeros(10)

    def gen(n):
        for i in range(n):
            yield (i, 1)

    def post(idx, result):
        out[idx] = result

    run_executor(ncpus, executor_type, _add, gen(10), post_fn=post)
    return out


@pytest.mark.parametrize(
    "ncpus,executor_type",
    [(1, "thread"), (2, "thread"), (2, "process")],
)
def test_run_executor_backends(ncpus, executor_type):
    out = _gather_results(ncpus, executor_type)
    assert np.array_equal(out, np.arange(10) + 1)


def test_run_executor_rejects_unknown_type():
    with pytest.raises(ValueError, match="must be either"):
        run_executor(2, "magic", _add, iter([(1, 1)]))


def test_run_executor_calls_initializer_in_single_cpu_path():
    """ncpus=1 takes the DummyExecutor branch, which manually invokes the
    initializer once before submitting any work."""
    calls = []

    def init():
        calls.append("init")

    run_executor(1, "thread", _add, iter([(1, 1), (2, 2)]), initializer=init)
    assert calls == ["init"]


def test_run_executor_no_post_fn_smoke():
    """post_fn=None is allowed: results are simply discarded."""
    run_executor(1, "thread", _add, iter([(1, 2)]))


@pytest.mark.parametrize(
    ("ncpus", "executor_type"), [(1, "thread"), (2, "thread"), (2, "process")]
)
@pytest.mark.parametrize("with_post_fn", [False, True])
def test_run_executor_propagates_exceptions(ncpus, executor_type, with_post_fn):
    """An exception raised by fn reaches the caller, with or without post_fn."""
    post_fn = (lambda idx, result: None) if with_post_fn else None
    with pytest.raises(RuntimeError, match="boom"):
        run_executor(ncpus, executor_type, _raise, iter([()]), post_fn=post_fn)


def test_run_executor_cancels_queued_calls_after_failure():
    """After a call raises, calls still waiting in the pool's queue never run.

    Both workers are kept busy: one holds a call that never finishes on its
    own, the other is free only after the failing call, and every queued call
    blocks once it starts. So at most one queued call can start before the
    failure is seen. Without cancellation the idle workers would drain the
    whole queue once the blocked calls time out.
    """
    started = []
    lock = threading.Lock()
    never_set = threading.Event()

    def task(kind, i):
        if kind == "raise":
            raise RuntimeError("boom")
        if kind == "queued":
            with lock:
                started.append(i)
        # hold the worker; the timeout only bounds the test if the
        # cancellation is broken
        never_set.wait(timeout=1.0)

    n_queued = 4
    jobs = [("block", -1), ("raise", -1)] + [("queued", i) for i in range(n_queued)]
    with pytest.raises(RuntimeError, match="boom"):
        run_executor(2, "thread", task, iter(jobs))
    assert len(started) <= 1, f"queued calls ran after the failure: {started}"


@pytest.mark.parametrize(("ncpus", "executor_type"), [(1, "thread"), (2, "thread")])
def test_run_executor_consumes_iterator_lazily(ncpus, executor_type):
    """Only a bounded number of items are pulled ahead of completed calls.

    Each item stands in for a frame's input arrays: draining the iterator up
    front would hold every frame in memory at once.
    """
    lock = threading.Lock()
    counts = {"yielded": 0, "done": 0, "max_ahead": 0}

    def gen(n):
        for i in range(n):
            with lock:
                counts["yielded"] += 1
                ahead = counts["yielded"] - counts["done"]
                counts["max_ahead"] = max(counts["max_ahead"], ahead)
            yield (i,)

    def task(i):
        with lock:
            counts["done"] += 1
        return i

    results = {}
    run_executor(ncpus, executor_type, task, gen(50), post_fn=results.__setitem__)
    assert results == {i: i for i in range(50)}
    assert counts["max_ahead"] <= 2 * ncpus
