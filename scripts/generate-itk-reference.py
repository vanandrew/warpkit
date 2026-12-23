"""Record the ITK-backed warp kernels' outputs as regression references.

warpkit's warp kernels (displacement inversion, resampling, Jacobian
determinant, Hausdorff distance) used to be thin wrappers around ITK 5.4.5.
They are now implemented in Rust under ``src/``. This script was run
against the last ITK-based build (``main`` at 25673ba) to freeze that
implementation's outputs in ``tests/data/itk_reference/reference.npz``; the
tests in ``tests/test_itk_reference.py`` check the replacements against them.

It cannot be rerun on the current code (which no longer has ITK); it is kept
to document how the references were made. To regenerate, check out 25673ba,
build it, and run (that build named the extension ``warpkit_cpp``)::

    uv run python scripts/generate-itk-reference.py
"""

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

euler2mat = import_module("transforms3d.euler").euler2mat
# The ITK build's extension; it does not exist in the current package.
wk = import_module("warpkit.warpkit_cpp")

OUT = (
    Path(__file__).parent.parent / "tests" / "data" / "itk_reference" / "reference.npz"
)
SHAPE = (12, 14, 10)


def geometries() -> dict[
    str,
    tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
]:
    """Image grids covering the orientation cases: RAS, an LPS-style flip, a
    permutation with a flip, and an oblique rotation with flips."""
    perm = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    oblique = euler2mat(*np.deg2rad([12.0, -8.0, 25.0])) @ np.diag([-1.0, 1.0, -1.0])
    return {
        "ras": (np.array([-5.0, 3.0, 1.5]), np.eye(3), np.array([1.0, 1.0, 1.0])),
        "lps": (
            np.array([10.0, 12.0, -4.0]),
            np.diag([-1.0, -1.0, 1.0]),
            np.array([2.0, 2.0, 2.5]),
        ),
        "perm": (np.array([0.5, -7.0, 3.0]), perm, np.array([1.5, 2.0, 3.0])),
        "oblique": (np.array([-3.0, 4.0, 9.0]), oblique, np.array([2.5, 1.2, 2.0])),
    }


def grid_coords(shape: tuple[int, ...]) -> tuple[npt.NDArray[np.float64], ...]:
    """Voxel coordinates normalised to [-1, 1] along each axis."""
    axes = [np.linspace(-1.0, 1.0, n) for n in shape]
    return np.meshgrid(*axes, indexing="ij")


def smooth_map(shape: tuple[int, ...], amplitude: float) -> npt.NDArray[np.float64]:
    x, y, z = grid_coords(shape)
    return amplitude * (
        np.sin(2.1 * x + 0.3) * np.cos(1.7 * y)
        + 0.5 * np.exp(-(x**2 + (y - 0.2) ** 2 + z**2) / 0.3)
    )


def smooth_field(shape: tuple[int, ...], amplitude: float) -> npt.NDArray[np.float64]:
    x, y, z = grid_coords(shape)
    u = np.stack(
        [
            np.sin(1.9 * x + 0.4 * z) * np.cos(1.3 * y),
            0.7 * np.cos(2.3 * y - 0.2) * np.sin(1.1 * z + x),
            0.5 * np.exp(-((x - 0.1) ** 2 + y**2 + (z + 0.2) ** 2) / 0.25),
        ],
        axis=-1,
    )
    return amplitude * u


def test_image(shape: tuple[int, ...]) -> npt.NDArray[np.float64]:
    x, y, z = grid_coords(shape)
    return 100.0 * np.exp(-(x**2 + y**2 + z**2) / 0.4) + 20.0 * np.cos(
        3.0 * x
    ) * np.sin(2.0 * y + z)


def blob(
    shape: tuple[int, ...], center: tuple[float, float, float], radius: float
) -> npt.NDArray[np.float64]:
    x, y, z = grid_coords(shape)
    return (
        ((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2) < radius**2
    ).astype(np.float64)


def f(a: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    return np.asfortranarray(a, dtype=np.float64)


def main() -> None:
    ref: dict[str, Any] = {}
    geoms = geometries()
    for name, (origin, direction, spacing) in geoms.items():
        ref[f"{name}/origin"] = origin
        ref[f"{name}/direction"] = direction
        ref[f"{name}/spacing"] = spacing

        # displacement maps along each axis (mm), padded as utilities does
        dmap = f(np.pad(smooth_map(SHAPE, 2.0 * spacing.min()), 1))
        ref[f"{name}/map"] = dmap
        for axis in range(3):
            ref[f"{name}/inv_map_axis{axis}"] = wk.invert_displacement_map(
                dmap, f(origin), f(direction), f(spacing), axis=axis
            )

        # full displacement field (mm)
        field = f(
            np.pad(
                smooth_field(SHAPE, 1.5 * spacing.min()),
                ((1, 1), (1, 1), (1, 1), (0, 0)),
            )
        )
        ref[f"{name}/field"] = field
        ref[f"{name}/inv_field"] = wk.invert_displacement_field(
            field, f(origin), f(direction), f(spacing)
        )
        ref[f"{name}/inv_field_5iter"] = wk.invert_displacement_field(
            field, f(origin), f(direction), f(spacing), iterations=5
        )
        ref[f"{name}/jacobian"] = wk.compute_jacobian_determinant(
            field, f(origin), f(direction), f(spacing)
        )

        # resampling: input, output and field all on the same grid (ITK's
        # same-information fast path)
        image = f(test_image(field.shape[:3]))
        ref[f"{name}/image"] = image
        ref[f"{name}/resample_same"] = wk.resample(
            image, f(origin), f(direction), f(spacing),
            f(np.array(field.shape[:3], dtype=np.float64)), f(origin), f(direction), f(spacing),
            field, f(origin), f(direction), f(spacing),
        )  # fmt: skip

    # resampling across grids: field sampled by interpolation (general path),
    # output larger than the field and partly outside it, input on a third grid
    o_in, d_in, s_in = geoms["oblique"]
    o_tr, d_tr, s_tr = geoms["lps"]
    o_out, d_out, s_out = geoms["perm"]
    out_shape = np.array([15.0, 13.0, 11.0])
    ref["cross/output_shape"] = out_shape
    ref["cross/resample"] = wk.resample(
        ref["oblique/image"], f(o_in), f(d_in), f(s_in),
        f(out_shape), f(o_out), f(d_out), f(s_out),
        ref["lps/field"], f(o_tr), f(d_tr), f(s_tr),
    )  # fmt: skip
    # output grid shares the field's origin, spacing and direction but is
    # smaller: ITK takes its same-information fast path and reads the field
    # by index rather than interpolating it
    small = np.array([10.0, 12.0, 8.0])
    ref["cross/small_shape"] = small
    ref["cross/resample_small"] = wk.resample(
        ref["oblique/image"], f(o_in), f(d_in), f(s_in),
        f(small), f(o_tr), f(d_tr), f(s_tr),
        ref["lps/field"], f(o_tr), f(d_tr), f(s_tr),
    )  # fmt: skip

    # Hausdorff distance between two overlapping blobs on anisotropic grids
    for name in ("ras", "oblique"):
        origin, direction, spacing = geoms[name]
        a = f(blob((20, 22, 18), (0.0, 0.1, -0.1), 0.5))
        b = f(blob((20, 22, 18), (0.2, -0.1, 0.1), 0.45))
        ref[f"hausdorff/{name}/a"] = a
        ref[f"hausdorff/{name}/b"] = b
        ref[f"hausdorff/{name}/value"] = np.array(
            wk.compute_hausdorff_distance(
                a,
                f(origin),
                f(direction),
                f(spacing),
                b,
                f(origin),
                f(direction),
                f(spacing),
            )
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **ref)
    print(f"wrote {len(ref)} arrays to {OUT} ({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
