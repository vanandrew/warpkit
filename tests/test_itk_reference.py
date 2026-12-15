"""The warp kernels against outputs recorded from the ITK 5.4.5 build they
replaced (see scripts/generate-itk-reference.py).

On the platform the references were recorded on (macOS arm64, Apple clang),
axis-aligned grids reproduce ITK bit for bit. Oblique grids differ in the last
few bits: ITK inverted the index-to-physical matrix with an SVD, the
replacement uses the exact adjugate formula. Other platforms differ in their
libm and in how the compiler fuses multiply-adds. The tolerances below allow
for that and nothing more.
"""

import os
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from warpkit import warpkit_cpp as wk

REFERENCE = Path(__file__).parent / "data" / "itk_reference" / "reference.npz"
GEOMETRIES = ("ras", "lps", "perm", "oblique")


@pytest.fixture(scope="module")
def ref():
    with np.load(REFERENCE) as data:
        return dict(data)


def geometry(ref, name):
    return ref[f"{name}/origin"], ref[f"{name}/direction"], ref[f"{name}/spacing"]


def assert_close(actual, expected):
    """Equal up to floating-point noise relative to the data's magnitude."""
    scale = max(float(np.abs(expected).max()), 1.0)
    assert_allclose(actual, expected, rtol=0, atol=1e-10 * scale)


@pytest.mark.parametrize("name", GEOMETRIES)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_invert_displacement_map_matches_itk(ref, name, axis):
    inverted = wk.invert_displacement_map(
        ref[f"{name}/map"], *geometry(ref, name), axis=axis
    )
    assert_close(inverted, ref[f"{name}/inv_map_axis{axis}"])


@pytest.mark.parametrize("name", GEOMETRIES)
def test_invert_displacement_field_matches_itk(ref, name):
    field = ref[f"{name}/field"]
    assert_close(
        wk.invert_displacement_field(field, *geometry(ref, name)),
        ref[f"{name}/inv_field"],
    )
    assert_close(
        wk.invert_displacement_field(field, *geometry(ref, name), iterations=5),
        ref[f"{name}/inv_field_5iter"],
    )


@pytest.mark.parametrize("name", GEOMETRIES)
def test_compute_jacobian_determinant_matches_itk(ref, name):
    jacobian = wk.compute_jacobian_determinant(
        ref[f"{name}/field"], *geometry(ref, name)
    )
    assert_close(jacobian, ref[f"{name}/jacobian"])


@pytest.mark.parametrize("name", GEOMETRIES)
def test_resample_same_grid_matches_itk(ref, name):
    field = ref[f"{name}/field"]
    shape = np.array(field.shape[:3], dtype=np.float64)
    g = geometry(ref, name)
    resampled = wk.resample(ref[f"{name}/image"], *g, shape, *g, field, *g)
    assert_close(resampled, ref[f"{name}/resample_same"])


def test_resample_across_grids_matches_itk(ref):
    """Input, output and field on three different grids: the field is
    interpolated at the output points, and the output extends past it."""
    resampled = wk.resample(
        ref["oblique/image"], *geometry(ref, "oblique"),
        ref["cross/output_shape"], *geometry(ref, "perm"),
        ref["lps/field"], *geometry(ref, "lps"),
    )  # fmt: skip
    assert_close(resampled, ref["cross/resample"])


def test_resample_onto_part_of_the_field_grid_matches_itk(ref):
    resampled = wk.resample(
        ref["oblique/image"], *geometry(ref, "oblique"),
        ref["cross/small_shape"], *geometry(ref, "lps"),
        ref["lps/field"], *geometry(ref, "lps"),
    )  # fmt: skip
    assert_close(resampled, ref["cross/resample_small"])


@pytest.mark.parametrize("name", ["ras", "oblique"])
def test_compute_hausdorff_distance_matches_itk(ref, name):
    g = geometry(ref, name)
    distance = wk.compute_hausdorff_distance(
        ref[f"hausdorff/{name}/a"], *g, ref[f"hausdorff/{name}/b"], *g
    )
    assert distance == pytest.approx(float(ref[f"hausdorff/{name}/value"]), rel=1e-12)


def test_resample_output_larger_than_field_on_same_grid(ref):
    """An output grid that shares the field's geometry but extends past it.
    ITK 5.4 raised here (its same-grid shortcut assumed the field covered the
    output); the field is now interpolated, clamped at its edge."""
    field = ref["ras/field"]
    g = geometry(ref, "ras")
    image = ref["ras/image"]
    fitted = wk.resample(
        image, *g, np.array(field.shape[:3], dtype=np.float64), *g, field, *g
    )
    larger = wk.resample(
        image, *g, np.array(field.shape[:3], dtype=np.float64) + 3, *g, field, *g
    )
    nx, ny, nz = field.shape[:3]
    assert_allclose(larger[:nx, :ny, :nz], fitted, rtol=0, atol=1e-12)


def test_hausdorff_rejects_different_grids(ref):
    a = ref["hausdorff/ras/a"]
    origin, direction, spacing = geometry(ref, "ras")
    with pytest.raises(RuntimeError, match="same physical space"):
        wk.compute_hausdorff_distance(
            a, origin, direction, spacing, a, origin + 5.0, direction, spacing
        )
    with pytest.raises(RuntimeError, match="same physical space"):
        wk.compute_hausdorff_distance(
            a, origin, direction, spacing, a[:-1], origin, direction, spacing
        )
    with pytest.raises(RuntimeError, match="no nonzero voxels"):
        wk.compute_hausdorff_distance(
            a, origin, direction, spacing, np.zeros_like(a), origin, direction, spacing
        )


def test_resample_rejects_empty_transform(ref):
    """With no voxels in the field there is nothing to sample; clamping to its
    edge used to read outside the buffer."""
    image = ref["ras/image"]
    g = geometry(ref, "ras")
    shape = np.array(image.shape, dtype=np.float64)
    for empty in [(0, 4, 4, 3), (4, 0, 4, 3), (4, 4, 0, 3)]:
        with pytest.raises(ValueError, match="transform must not be empty"):
            wk.resample(image, *g, shape, *g, np.zeros(empty), *g)


def test_singular_direction_is_rejected(ref):
    origin, _, spacing = geometry(ref, "ras")
    with pytest.raises(ValueError, match="Singular matrix"):
        wk.invert_displacement_map(ref["ras/map"], origin, np.zeros((3, 3)), spacing)


_SUBPROCESS_SCRIPT = """
import sys
import numpy as np
from warpkit import warpkit_cpp as wk
with np.load(sys.argv[1]) as r:
    g = (r["oblique/origin"], r["oblique/direction"], r["oblique/spacing"])
    out = {
        "map": wk.invert_displacement_map(r["oblique/map"], *g, axis=1),
        "field": wk.invert_displacement_field(r["oblique/field"], *g),
        "jacobian": wk.compute_jacobian_determinant(r["oblique/field"], *g),
        "resample": wk.resample(r["oblique/image"], *g,
                                np.array(r["oblique/field"].shape[:3], dtype=float), *g,
                                r["oblique/field"], *g),
    }
np.savez(sys.argv[2], **out)
"""


def test_results_do_not_depend_on_thread_count(tmp_path):
    """The kernels reduce in a fixed order, so the pool size cannot change a bit."""
    results = []
    for threads in ("1", "3", "8"):
        out = tmp_path / f"threads{threads}.npz"
        env = {**os.environ, "WARPKIT_NUM_THREADS": threads}
        # `python -c` puts the working directory first on sys.path; run from
        # tmp_path so a source checkout's warpkit/ (no compiled extension, as
        # in the wheel and Docker test jobs) can't shadow the installed package
        subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_SCRIPT, str(REFERENCE), str(out)],
            check=True,
            env=env,
            cwd=tmp_path,
        )
        with np.load(out) as data:
            results.append(dict(data))
    for other in results[1:]:
        for key in results[0]:
            assert_array_equal(other[key], results[0][key])


_FORK_SCRIPT = """
import os
import sys
import threading
import numpy as np
from warpkit import warpkit_cpp as wk
# A tiny field, so the threads below spend most of their time getting the pool.
g = (np.zeros(3), np.eye(3), np.ones(3))
field = np.zeros((2, 2, 2, 3))
stop = threading.Event()

def hammer():
    while not stop.is_set():
        wk.compute_jacobian_determinant(field, *g)

threads = [threading.Thread(target=hammer) for _ in range(4)]
for t in threads:
    t.start()
try:
    for _ in range(int(sys.argv[1])):
        pid = os.fork()
        if pid == 0:
            # the child's first kernel call creates its own pool
            wk.compute_jacobian_determinant(field, *g)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert status == 0, status
finally:
    stop.set()
    for t in threads:
        t.join()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
@pytest.mark.skipif(
    bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    # On free-threaded builds pybind11 guards its internals with a PyMutex
    # taken as a critical section on every call. CPython can hand that mutex
    # to a waiting thread while fork() has the world stopped, so a child can
    # inherit it locked and hang in pybind11 before reaching warpkit code.
    # CPython warns that fork() in a multi-threaded process may deadlock.
    reason="fork() with running threads can deadlock in pybind11 on free-threaded builds",
)
def test_fork_while_other_threads_call_kernels(tmp_path):
    """fork() while other threads are inside kernels gives a child whose
    kernels still run. The pool's fork handlers keep a child from inheriting
    the pool-creation lock held by a thread it does not have; the race is
    too narrow to force here, so this checks the handlers do not hang."""
    subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _FORK_SCRIPT, "200"],
        check=True,
        cwd=tmp_path,
        timeout=120,
    )


def test_concurrent_calls_share_the_pool(ref):
    """Many Python threads inverting at once (the kernels release the GIL)
    give the same answers as one at a time."""
    g = geometry(ref, "lps")
    dmap = ref["lps/map"]
    expected = wk.invert_displacement_map(dmap, *g, axis=0)
    results = [None] * 8
    errors = []

    def work(i):
        try:
            results[i] = wk.invert_displacement_map(dmap, *g, axis=0)
        except Exception as e:  # pragma: no cover - surfaced by the assert below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(results))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for result in results:
        assert_array_equal(result, expected)
