import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from warpkit import _core, api, distortion, unwrap, utilities
from warpkit.concurrency import (
    DummyExecutor,
    cpu_limit,
    limits_cpus,
    run_executor,
)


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
# run_executor, serial and on threads
# ---------------------------------------------------------------------------


def _gather_results(ncpus):
    out = np.zeros(10)

    def gen(n):
        for i in range(n):
            yield (i, 1)

    def post(idx, result):
        out[idx] = result

    run_executor(ncpus, _add, gen(10), post_fn=post)
    return out


@pytest.mark.parametrize("ncpus", [1, 2])
def test_run_executor_backends(ncpus):
    out = _gather_results(ncpus)
    assert np.array_equal(out, np.arange(10) + 1)


@pytest.mark.parametrize("ncpus", [1, 3])
def test_run_executor_in_order(ncpus):
    """Results are handed over in order, however long each call takes, and while
    one is late no more than the usual number are held."""
    created, finished, held = [], [], []

    def arguments():
        for i in range(24):
            created.append(i)
            yield (i,)

    def task(i):
        # every fourth call finishes after the ones that follow it
        time.sleep(0.02 if i % 4 == 0 else 0)
        return i

    def post(idx, result):
        assert idx == result
        held.append(len(created) - len(finished))
        finished.append(result)

    run_executor(ncpus, task, arguments(), post_fn=post, in_order=True)
    assert finished == list(range(24))
    assert max(held) <= 2 * ncpus


def test_run_executor_in_order_stops_at_an_error():
    finished = []

    def task(i):
        if i == 5:
            raise RuntimeError("boom")
        return i

    with pytest.raises(RuntimeError, match="boom"):
        run_executor(
            3,
            task,
            ((i,) for i in range(50)),
            post_fn=lambda _idx, result: finished.append(result),
            in_order=True,
        )
    assert finished == list(range(len(finished))) and len(finished) <= 5


def test_run_executor_no_post_fn_smoke():
    """post_fn=None is allowed: results are simply discarded."""
    run_executor(1, _add, iter([(1, 2)]))


@pytest.mark.parametrize("ncpus", [1, 2])
@pytest.mark.parametrize("with_post_fn", [False, True])
def test_run_executor_propagates_exceptions(ncpus, with_post_fn):
    """An exception raised by fn reaches the caller, with or without post_fn."""
    post_fn = (lambda idx, result: None) if with_post_fn else None
    with pytest.raises(RuntimeError, match="boom"):
        run_executor(ncpus, _raise, iter([()]), post_fn=post_fn)


@pytest.mark.parametrize("attempt", range(20))
def test_run_executor_cancels_queued_calls_after_failure(attempt):
    """After a call raises, calls still waiting in the pool's queue never run.

    One worker is held by a call that is still running when the other one fails, so
    every queued call would have to start after the failure.
    """
    started = []
    failing = threading.Event()

    def task(kind, i):
        if kind == "block":
            failing.wait()
            time.sleep(0.01)
        elif kind == "raise":
            failing.set()
            raise RuntimeError("boom")
        else:
            started.append(i)

    jobs = [("block", -1), ("raise", -1)] + [("queued", i) for i in range(4)]
    with pytest.raises(RuntimeError, match="boom"):
        run_executor(2, task, iter(jobs))
    assert started == []


@pytest.mark.parametrize("ncpus", [1, 2])
def test_run_executor_consumes_iterator_lazily(ncpus):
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
    run_executor(ncpus, task, gen(50), post_fn=results.__setitem__)
    assert results == {i: i for i in range(50)}
    assert counts["max_ahead"] <= 2 * ncpus


# ---------------------------------------------------------------------------
# the number of CPUs
# ---------------------------------------------------------------------------

AVAILABLE = _core.thread_count()


def _blas_threads() -> list[int]:
    return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]


def test_cpu_limit_applies_inside_the_block_only():
    before = _blas_threads()
    with cpu_limit(1) as n_cpus:
        assert n_cpus == _core.thread_count() == 1
        assert all(n == 1 for n in _blas_threads())
    assert _core.thread_count() == AVAILABLE
    assert _blas_threads() == before


def test_cpu_limit_never_raises_the_threads_of_blas():
    with cpu_limit(1), cpu_limit(8):
        assert all(n == 1 for n in _blas_threads())


@pytest.mark.skipif(not _blas_threads(), reason="numpy has no BLAS to control")
def test_overlapping_limits_on_blas_share_the_lowest():
    """Blocks on different threads may end in any order."""
    before = _blas_threads()
    first, second = cpu_limit(2), cpu_limit(1)
    with ThreadPoolExecutor(1) as one, ThreadPoolExecutor(1) as other:
        one.submit(first.__enter__).result()
        other.submit(second.__enter__).result()
        one.submit(first.__exit__, None, None, None).result()
        assert all(n == 1 for n in _blas_threads())
        other.submit(second.__exit__, None, None, None).result()
    assert _blas_threads() == before


@pytest.mark.skipif(not _blas_threads(), reason="numpy has no BLAS to control")
def test_limit_on_blas_works_inside_one_of_threadpoolctl():
    with threadpool_limits(2, user_api="blas"):
        before = _blas_threads()
        with cpu_limit(1):
            assert all(n == 1 for n in _blas_threads())
        assert _blas_threads() == before


def test_executor_stays_within_an_enclosing_limit():
    """However many CPUs it asks for, in fn, the iterator and post_fn alike."""
    seen = []

    def record(*_args: object) -> None:
        seen.append((threading.get_ident(), _core.thread_count()))

    def items():
        for _ in range(6):
            record()
            yield ()

    with cpu_limit(1):
        run_executor(8, record, items(), post_fn=record, n_items=1)
        run_executor(8, record, items(), post_fn=record)
    assert set(seen) == {(threading.get_ident(), 1)}

    seen.clear()
    with cpu_limit(4):
        run_executor(8, record, items(), post_fn=record, n_items=2)
    assert {threads for _, threads in seen} == {2}


@pytest.mark.parametrize("where", ["fn", "iterator", "post_fn"])
def test_limits_hold_until_the_last_call_is_done(where):
    """After a failure, calls that already started finish under the limit."""
    started = threading.Event()
    blas_at_end = []

    def slow_or_fail(i: int) -> None:
        if i == 0:
            started.set()
            time.sleep(0.1)
            blas_at_end.append(_blas_threads())
        elif where == "fn":
            started.wait()
            _raise()

    def items():
        yield (0,)
        yield (1,)
        if where == "iterator":
            started.wait()
            _raise()

    def post_fn(_i: int, _result: None) -> None:
        if where == "post_fn":
            started.wait()
            _raise()

    with pytest.raises(RuntimeError, match="boom"):
        run_executor(3, slow_or_fail, items(), post_fn=post_fn)
    assert [n for counts in blas_at_end for n in counts if n > 1] == []
    assert len(blas_at_end) == 1
    assert _core.thread_count() == AVAILABLE


def test_nested_limits_only_lower_the_number():
    with cpu_limit(3):
        for asked, expected in ((8, 3), (2, 2), (None, 3)):
            with cpu_limit(asked, default=5) as n_cpus:
                assert n_cpus == expected
        assert _core.thread_count() == 3


def test_default_is_used_without_a_limit():
    with cpu_limit(default=5) as n_cpus:
        assert n_cpus == 5
    with cpu_limit() as n_cpus:
        assert n_cpus == AVAILABLE


def test_limit_is_restored_after_an_error():
    with pytest.raises(RuntimeError), cpu_limit(1):
        _raise()
    assert _core.thread_count() == AVAILABLE


@pytest.mark.parametrize("n_cpus", [0, -1])
def test_cpu_limit_must_be_positive(n_cpus):
    with (
        pytest.raises(ValueError, match="n_cpus must be at least 1"),
        cpu_limit(n_cpus),
    ):
        pass


@pytest.mark.parametrize(
    "variable",
    ["WARPKIT_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "NSLOTS"],
)
def test_environment_variables_are_ignored(monkeypatch, caplog, variable):
    monkeypatch.setenv(variable, str(AVAILABLE + 1))
    with cpu_limit() as n_cpus:
        assert n_cpus == AVAILABLE
    warned = "WARPKIT_NUM_THREADS has no effect" in caplog.text
    assert warned == (variable == "WARPKIT_NUM_THREADS")


def test_decorated_function_gets_the_number():
    @limits_cpus(default=2)
    def function(x: str, n_cpus: int | None = None) -> tuple[str, int | None, int]:
        return x, n_cpus, _core.thread_count()

    assert function("a") == ("a", 2, 2)
    assert function("a", 3) == ("a", 3, 3)
    assert function("a", n_cpus=1) == ("a", 1, 1)


@pytest.mark.parametrize("module", [api, distortion, unwrap, utilities])
def test_every_function_with_n_cpus_applies_it(module):
    """n_cpus=0 is refused by cpu_limit, before the other arguments are used."""
    found = 0
    for name, function in inspect.getmembers(module, inspect.isfunction):
        parameters = inspect.signature(function).parameters
        if name.startswith("_") or "n_cpus" not in parameters:
            continue
        found += 1
        required = {
            p.name: None
            for p in parameters.values()
            if p.default is inspect.Parameter.empty
        }
        with pytest.raises(ValueError, match="n_cpus must be at least 1"):
            function(**{**required, "n_cpus": 0})
        assert parameters["n_cpus"].default is None, name
    assert found


@pytest.mark.parametrize("ncpus", [1, 2, 3])
def test_no_more_than_ncpus_calls_run_at_once(ncpus):
    """The iterator and post_fn, which run in the calling thread, count too."""
    lock = threading.Lock()
    running = most = 0

    def work(*_args: object) -> None:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.002)
        with lock:
            running -= 1

    def items():
        for i in range(20):
            work()
            yield (i,)

    run_executor(ncpus, work, items(), post_fn=work)
    assert most <= ncpus


@pytest.mark.parametrize(
    ("n_items", "threads"), [(None, 1), (1, 8), (3, 2), (8, 1), (100, 1)]
)
def test_kernels_share_the_cpus_that_are_left(n_items, threads):
    seen = []
    items = iter([()] * (n_items or 5))
    run_executor(8, lambda: seen.append(_core.thread_count()), items, n_items=n_items)
    assert set(seen) == {threads}


def test_one_cpu_is_one_cpu(test_data):
    """Everything MEDIC does fits in one CPU: CPU time stays below wall time."""
    first = [0, 1, 2]
    inputs = {k: v for k, v in test_data.items() if k != "metadata"}
    # let threads of earlier tests that wait actively go to sleep
    time.sleep(0.5)
    wall, cpu = time.perf_counter(), time.process_time()
    distortion.medic(**inputs, frames=first, n_cpus=1)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    assert cpu <= 1.1 * wall
