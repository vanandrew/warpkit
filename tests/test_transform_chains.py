"""Chains of transforms (``wk-apply-warp --step``) against AFNI, FSL and ANTs.

Every chain runs from an EPI series, through a T1w grid, to a template grid. The
three grids differ in shape, voxel size, storage order and tilt, and each frame has
its own displacement map and motion. The same files go to warpkit and to the tool:

* AFNI: ``3dNwarpApply -nwarp``
* FSL: ``applywarp`` to the T1w grid, then ``applywarp`` to the template. This
  interpolates twice, but ``convertwarp`` could not be the reference: over part of
  these grids it leaves out the shift of ``--warp1``, where this route, AFNI, ANTs
  and warpkit agree.
* ANTs: ``antsApplyTransforms -t ... -t ...``

``tests/data/affines/chains.npz`` records where each tool samples the EPI, so the
comparison also runs without them. ``python tests/test_transform_chains.py`` makes
it again. Recorded with AFNI 26.1.02, fsl-warpfns 2501.0 and ANTs 2.6.5.
"""

import tempfile
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from test_transforms import _grid, _lps, _rotation, _run, needs  # noqa: F401
from test_warp_formats import _load

from warpkit import compose_transforms as compose_kernel
from warpkit.api import TransformStep, apply_warp
from warpkit.scripts._transform_chain import TransformChain
from warpkit.scripts.apply_warp import main
from warpkit.transforms import _afni_to_lps, _fsl_to_lps, field_to_itk
from warpkit.utilities import (
    compose_transforms,
    convert_warp,
    displacement_map_to_field,
    resample_image,
)

RECORDED = Path(__file__).parent / "data" / "affines" / "chains.npz"
FRAMES = 3
LPS_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])

EPI = _grid("LAS", (18, 0, 7), (32, 34, 24), (3.0, 3.0, 4.0))
# holds all of the other two
T1W = _grid("RSA", (-6, 4, 0), (54, 52, 53), (2.4, 2.3, 2.2))
TEMPLATE = _grid("LPI", (0, 0, 0), (26, 30, 25), (3.2, 3.1, 3.3))
FORMATS = ("afni", "fsl", "ants")
# the chains, in processing order
ORDERS = {
    "map-motion": ("map", "motion", "coreg", "template"),
    "motion-map": ("motion", "map", "coreg", "template"),
}
TO_LPS = {"afni": _afni_to_lps, "fsl": _fsl_to_lps, "ants": lambda _img: np.eye(4)}
SUFFIX = {"afni": ".aff12.1D", "fsl": ".mat", "ants": ".txt"}


def _rigid(degrees, shift) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = _rotation(degrees)
    matrix[:3, 3] = shift
    return matrix


# output to input, LPS mm
MOTION = [
    _rigid((1.5 * t - 1, -t, 2 * t), (1.2 * t, -0.9 * t, 0.6 - t))
    for t in range(FRAMES)
]
COREG = _rigid((4, -3, 5), (3.0, -2.0, 1.5)) @ np.diag([1.01, 0.99, 1.02, 1])


def _bump(shape, centre, width) -> np.ndarray:
    position = np.moveaxis(np.indices(shape), 0, -1) / (np.array(shape) - 1)
    return np.exp(-(((position - centre) / width) ** 2).sum(axis=-1))


def _maps() -> np.ndarray:
    """Displacement maps in mm along the EPI's j axis, one per frame."""
    return np.stack(
        [
            (4 + t) * _bump(EPI.shape, (0.4 + 0.1 * t, 0.6, 0.5), 0.4)
            for t in range(FRAMES)
        ],
        axis=-1,
    ).astype(np.float32)


def _write_affine(pull: np.ndarray, fmt: str, moving, reference, path: Path) -> None:
    """Save an LPS output-to-input matrix the way a tool would."""
    raw = np.linalg.inv(TO_LPS[fmt](moving)) @ pull @ TO_LPS[fmt](reference)
    if fmt == "afni":
        np.savetxt(path, raw[:3].reshape(1, 12), fmt="%.12g")
    elif fmt == "fsl":
        np.savetxt(path, np.linalg.inv(raw), fmt="%.12g")
    else:
        numbers = " ".join(f"{v:.12g}" for v in [*raw[:3, :3].ravel(), *raw[:3, 3]])
        path.write_text(
            "#Insight Transform File V1.0\n#Transform 0\n"
            "Transform: AffineTransform_double_3_3\n"
            f"Parameters: {numbers}\nFixedParameters: 0 0 0\n"
        )


def _save_field(vectors: np.ndarray, fmt: str, grid: nib.Nifti1Image, path) -> None:
    if fmt != "fsl":
        vectors = vectors[..., None, :]
    img = nib.Nifti1Image(vectors.astype(np.float32), grid.affine, grid.header)
    img.set_data_dtype(np.float32)
    cast(nib.Nifti1Header, img.header).set_intent("vector", (), "")
    img.to_filename(path)


def _template_field(fmt: str) -> np.ndarray:
    """T1w-to-template field: in FSL and AFNI, a difference of two coordinates."""
    ijk = np.moveaxis(np.indices(TEMPLATE.shape), 0, -1)
    x = ijk @ _lps(TEMPLATE)[:3, :3].T + _lps(TEMPLATE)[:3, 3]
    bump = _bump(TEMPLATE.shape, (0.5, 0.45, 0.55), 0.5)[..., None]
    y = x + bump * [4.0, -5.0, 3.0] + [1.0, 2.0, -1.0]
    from_x = np.linalg.inv(TO_LPS[fmt](TEMPLATE))
    from_y = np.linalg.inv(TO_LPS[fmt](T1W))
    return (y @ from_y[:3, :3].T + from_y[:3, 3]) - (
        x @ from_x[:3, :3].T + from_x[:3, 3]
    )


def _write_inputs(fmt: str, folder: Path) -> None:
    """Write every file the chains use, in one tool's format."""
    TEMPLATE.to_filename(folder / "template.nii")
    T1W.to_filename(folder / "t1w.nii")
    for t, matrix in enumerate(MOTION):
        _write_affine(matrix, fmt, EPI, EPI, folder / f"motion{t}{SUFFIX[fmt]}")
    _write_affine(COREG, fmt, EPI, T1W, folder / f"coreg{SUFFIX[fmt]}")
    _save_field(_template_field(fmt), fmt, TEMPLATE, folder / "t1w_to_template.nii")
    nib.Nifti1Image(_maps(), EPI.affine, EPI.header).to_filename(folder / "maps.nii")


def _steps(order: str, fmt: str, folder: Path) -> list[TransformStep]:
    steps = {
        "map": TransformStep("map", folder / "maps.nii", axis="j"),
        "motion": TransformStep(
            "affine",
            [folder / f"motion{t}{SUFFIX[fmt]}" for t in range(FRAMES)],
            format=fmt,
        ),
        "coreg": TransformStep(
            "affine",
            folder / f"coreg{SUFFIX[fmt]}",
            format=fmt,
            ref=folder / "t1w.nii",
        ),
        "template": TransformStep("field", folder / "t1w_to_template.nii", format=fmt),
    }
    return [steps[name] for name in ORDERS[order]]


def _voxel_indices(dtype: type = np.float32) -> np.ndarray:
    return np.moveaxis(np.indices(EPI.shape), 0, -1).astype(dtype)


def _tool_points(order: str, fmt: str, folder: Path) -> np.ndarray:
    """EPI voxel each template voxel is sampled from, per frame, by the tool."""
    # one volume per voxel axis, holding the index along it
    nib.Nifti1Image(_voxel_indices(), EPI.affine, EPI.header).to_filename(
        folder / "index.nii"
    )
    points = []
    for t in range(FRAMES):
        maps = nib.Nifti1Image(_maps(), EPI.affine, EPI.header)
        displacement_map_to_field(maps, axis="j", format=fmt, frame=t).to_filename(
            folder / "map.nii"
        )
        motion, coreg = f"motion{t}{SUFFIX[fmt]}", f"coreg{SUFFIX[fmt]}"
        # AFNI and ANTs take the output side first
        names = {
            "map": "map.nii",
            "motion": motion,
            "coreg": coreg,
            "template": "t1w_to_template.nii",
        }
        reverse = [names[name] for name in ORDERS[order]][::-1]
        out = folder / "out.nii"
        out.unlink(missing_ok=True)
        if fmt == "ants":
            _run(
                "antsApplyTransforms -d 3 -e 3 -i index.nii -r template.nii -n Linear "
                f"-o out.nii {' '.join(f'-t {name}' for name in reverse)}",
                folder,
            )
        elif fmt == "afni":
            command = "3dNwarpApply -overwrite -source index.nii -master template.nii"
            _run(
                [
                    *command.split(),
                    *["-interp", "linear", "-prefix", "out.nii", "-nwarp"],
                    " ".join(reverse),
                ],
                folder,
            )
        else:
            before, after = f"--premat={motion}", coreg
            if order == "map-motion":
                _run(f"convert_xfm -omat after.mat -concat {coreg} {motion}", folder)
                before, after = "", "after.mat"
            _run(
                f"applywarp --rel -i index.nii -r t1w.nii {before} -w map.nii "
                f"--postmat={after} -o in_t1w.nii --interp=trilinear",
                folder,
            )
            _run(
                "applywarp --rel -i in_t1w.nii -r template.nii -w t1w_to_template.nii "
                "-o out.nii --interp=trilinear",
                folder,
            )
        img = cast(nib.Nifti1Image, nib.load(out))
        points.append(np.array(img.get_fdata()).reshape(*TEMPLATE.shape, 3))
    return np.stack(points)


def _warpkit_points(steps, folder: Path, **kwargs) -> np.ndarray:
    """The same as ``_tool_points``, through ``apply_warp``."""
    components = []
    for axis in range(3):
        index = _voxel_indices()[..., axis]
        series = nib.Nifti1Image(
            np.repeat(index[..., None], FRAMES, axis=-1), EPI.affine, EPI.header
        )
        result = apply_warp(
            input=series,
            steps=steps,
            reference=TEMPLATE,
            output=folder / "ours.nii",
            interpolation="linear",
            **kwargs,
        )
        img = cast(nib.Nifti1Image, nib.load(result.output))
        components.append(np.moveaxis(np.array(img.get_fdata()), -1, 0))
    return np.stack(components, axis=-1)


# compared on every third template voxel, to keep the recording small
SUBSET = (slice(None), *[slice(1, None, 3)] * 3)


def _inside(points: np.ndarray, margin: float = 2.5) -> np.ndarray:
    """Well inside the EPI: at the edges the tools extend a field differently."""
    shape = np.array(EPI.shape)
    return ((points > margin) & (points < shape - 1 - margin)).all(axis=-1)


# 3dNwarpApply first puts the chain on one grid, and the FSL route interpolates
# twice, so those two are less exact
TOLERANCE = {"ants": 1e-3, "fsl": 3e-2, "afni": 2e-2}


# ---------------------------------------------------------------------------
# against the tools
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("order", ORDERS)
def test_chain_samples_where_the_tool_does(order, fmt, tmp_path):
    _write_inputs(fmt, tmp_path)
    ours = _warpkit_points(_steps(order, fmt, tmp_path), tmp_path)[SUBSET]
    with np.load(RECORDED) as recorded:
        theirs = recorded[f"{order} {fmt}"]
    inside = _inside(ours)
    assert inside.sum(axis=(1, 2, 3)).min() > 100
    assert np.abs(ours - theirs)[inside].max() < TOLERANCE[fmt]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("order", ORDERS)
def test_recorded_chain_is_what_the_tool_does(order, fmt, needs, tmp_path):  # noqa: F811
    needs(
        *{
            "afni": ["3dNwarpApply"],
            "fsl": ["applywarp", "convert_xfm"],
            "ants": ["antsApplyTransforms"],
        }[fmt]
    )
    _write_inputs(fmt, tmp_path)
    theirs = _tool_points(order, fmt, tmp_path)[SUBSET]
    with np.load(RECORDED) as recorded:
        assert_allclose(theirs, recorded[f"{order} {fmt}"], atol=1e-3)


@pytest.mark.parametrize("order", ORDERS)
def test_a_chain_may_mix_formats(order, tmp_path):
    """The same transforms from a different tool at each step."""
    for fmt in FORMATS:
        (tmp_path / fmt).mkdir()
        _write_inputs(fmt, tmp_path / fmt)
    expected = _warpkit_points(_steps(order, "ants", tmp_path / "ants"), tmp_path)
    for shift in range(3):
        mixed = [
            _steps(order, fmt, tmp_path / fmt)[number]
            for number in range(4)
            for fmt in [FORMATS[(number + shift) % 3]]
        ]
        found = _warpkit_points(mixed, tmp_path)
        inside = _inside(expected)
        assert np.abs(found - expected)[inside].max() < 1e-4


@pytest.mark.parametrize("fmt", ["afni", "fsl"])
def test_a_field_leads_to_its_own_grid(fmt, tmp_path):
    """So an affine after it starts from there, here on to a fourth grid."""
    final = _grid("ASR", (9, -5, 12), (24, 28, 26), (3.4, 3.3, 3.2))
    points = []
    for name in (fmt, "ants"):
        folder = tmp_path / name
        folder.mkdir()
        _write_inputs(name, folder)
        last = folder / f"last{SUFFIX[name]}"
        _write_affine(np.linalg.inv(COREG), name, TEMPLATE, final, last)
        steps = [
            *_steps("map-motion", name, folder),
            TransformStep("affine", last, format=name, ref=final),
        ]
        chain = TransformChain(steps, EPI, FRAMES)
        points.append(chain.displacements(final)(1).get_fdata())
    assert_allclose(points[0], points[1], atol=1e-3)


@pytest.mark.parametrize("fmt", ["afni", "fsl"])
def test_single_field_between_two_grids(fmt, tmp_path):
    """``--transform`` with a field that leads to another grid than its own."""
    t1w = nib.Nifti1Image(
        np.random.default_rng(0).random(T1W.shape, dtype=np.float32), T1W.affine
    )
    t1w.set_qform(T1W.affine, 1)
    images = []
    for name in (fmt, "ants"):
        path = tmp_path / f"{name}.nii"
        _save_field(_template_field(name), name, TEMPLATE, path)
        result = apply_warp(
            input=t1w,
            transform=[path],
            transform_type="field",
            format=name,
            reference=TEMPLATE,
            output=tmp_path / "out.nii",
            interpolation="linear",
        )
        images.append(_load(result.output))
    assert images[0].std() > 0.05
    assert_allclose(images[0], images[1], atol=1e-4)


# ---------------------------------------------------------------------------
# exact properties
# ---------------------------------------------------------------------------


def _field(vectors: np.ndarray, grid: nib.Nifti1Image) -> nib.Nifti1Image:
    return nib.Nifti1Image(vectors, grid.affine, grid.header)


def _random_field(grid: nib.Nifti1Image, seed: int = 0) -> nib.Nifti1Image:
    rng = np.random.default_rng(seed)
    return _field(rng.normal(size=(*grid.shape, 3)), grid)


def test_no_transforms_is_no_displacement():
    assert_array_equal(compose_transforms(T1W, []).get_fdata(), 0)


def test_whole_voxel_shift_is_exact(tmp_path):
    grid = _grid("RAS", (0, 0, 0), (12, 14, 10), (2.0, 2.0, 2.0))
    data = np.random.default_rng(0).random(grid.shape, dtype=np.float32)
    img = nib.Nifti1Image(data, grid.affine)
    path = tmp_path / "shift.txt"
    # LPS, so the input is sampled 2 voxels toward R and 1 toward S
    pull = np.eye(4)
    pull[:3, 3] = [-4, 0, 2]
    _write_affine(pull, "ants", grid, grid, path)
    result = apply_warp(
        input=img,
        steps=[TransformStep("affine", path, format="ants", ref=img)],
        output=tmp_path / "out.nii",
        interpolation="nearest",
    )
    out = _load(result.output)
    assert_array_equal(out[:-2, :, :-1], data[2:, :, 1:])
    assert not out[-2:].any() and not out[:, :, -1].any()


def test_matrix_then_its_inverse_cancels():
    matrix = LPS_FLIP @ COREG @ LPS_FLIP
    field = compose_transforms(EPI, [matrix, np.linalg.inv(matrix)])
    assert_allclose(field.get_fdata(), 0, atol=1e-10)


def test_field_on_the_output_grid_is_read_exactly():
    """By index, so no smoothing, whatever the storage order."""
    for grid in (EPI, T1W, TEMPLATE):
        field = _random_field(grid)
        composed = compose_transforms(grid, [field])
        assert composed.shape == field.shape
        assert_allclose(
            np.asarray(composed.affine), np.asarray(grid.affine), atol=1e-12
        )
        assert_allclose(composed.get_fdata(), field.get_fdata(), atol=1e-10)


def test_transforms_are_applied_output_side_first():
    shift = np.eye(4)
    shift[:3, 3] = [5, 0, 0]
    scale = np.diag([2.0, 1.0, 1.0, 1.0])
    ijk = np.moveaxis(np.indices(TEMPLATE.shape), 0, -1)
    affine = np.asarray(TEMPLATE.affine)
    x = (ijk @ affine[:3, :3].T + affine[:3, 3])[..., 0]
    first_shift = compose_transforms(TEMPLATE, [shift, scale]).get_fdata()[..., 0]
    first_scale = compose_transforms(TEMPLATE, [scale, shift]).get_fdata()[..., 0]
    assert_allclose(first_shift, 2 * (x + 5) - x, atol=1e-9)
    assert_allclose(first_scale, 2 * x + 5 - x, atol=1e-9)


def test_combining_unchanging_steps_once_changes_nothing(tmp_path):
    """The steps after the last varying one are combined before the frame loop."""
    _write_inputs("ants", tmp_path)
    steps = _steps("map-motion", "ants", tmp_path)
    chain = TransformChain(steps, EPI, FRAMES)
    displacements = chain.displacements(TEMPLATE)
    maps = nib.Nifti1Image(_maps(), EPI.affine, EPI.header)
    template = field_to_itk(
        cast(nib.Nifti1Image, nib.load(tmp_path / "t1w_to_template.nii")), "ants", T1W
    )
    for t in range(FRAMES):
        whole = compose_transforms(
            TEMPLATE,
            [
                template,
                LPS_FLIP @ COREG @ LPS_FLIP,
                LPS_FLIP @ MOTION[t] @ LPS_FLIP,
                displacement_map_to_field(maps, axis="j", frame=t),
            ],
        )
        assert_allclose(displacements(t).get_fdata(), whole.get_fdata(), atol=1e-9)


def test_one_map_or_field_is_the_same_as_transform(tmp_path):
    rng = np.random.default_rng(0)
    series = nib.Nifti1Image(
        rng.random((*EPI.shape, FRAMES), dtype=np.float32), EPI.affine, EPI.header
    )
    maps = nib.Nifti1Image(_maps(), EPI.affine, EPI.header)
    old = apply_warp(
        input=series,
        transform=[maps],
        transform_type="map",
        phase_encoding_axis="j",
        output=tmp_path / "old.nii",
    )
    new = apply_warp(
        input=series,
        steps=[TransformStep("map", maps, axis="j")],
        output=tmp_path / "new.nii",
    )
    assert old.output.read_bytes() == new.output.read_bytes()


def test_resampling_with_the_composed_field_equals_two_resamplings():
    """Nearest neighbour with whole-voxel moves, so neither route interpolates."""
    grid = _grid("LPS", (0, 0, 0), (16, 15, 14), (2.0, 2.0, 2.0))
    rng = np.random.default_rng(0)
    img = nib.Nifti1Image(rng.integers(0, 99, grid.shape).astype(np.int16), grid.affine)
    first = _field(2.0 * rng.integers(-1, 2, (*grid.shape, 3)), grid)
    second = _field(2.0 * rng.integers(-1, 2, (*grid.shape, 3)), grid)
    twice = resample_image(
        grid, resample_image(grid, img, first, "nearest"), second, "nearest"
    )
    once = resample_image(
        grid, img, compose_transforms(grid, [second, first]), "nearest"
    )
    inside = (slice(1, -1),) * 3
    assert_array_equal(
        np.asarray(once.dataobj)[inside], np.asarray(twice.dataobj)[inside]
    )


def test_outside_a_field_its_edge_value_holds():
    small = _grid("RAS", (0, 0, 0), (4, 4, 4), (2.0, 2.0, 2.0))
    large = _grid("RAS", (0, 0, 0), (20, 20, 20), (2.0, 2.0, 2.0))
    field = _field(np.full((4, 4, 4, 3), 1.5), small)
    assert_allclose(compose_transforms(large, [field]).get_fdata(), 1.5)


def test_thread_count_does_not_change_the_result(tmp_path):
    import os
    import subprocess
    import sys

    code = (
        "import sys, hashlib; sys.path.insert(0, sys.argv[1]);"
        "import test_transform_chains as c;"
        "f = c.compose_transforms(c.TEMPLATE, [c._random_field(c.T1W),"
        "c.COREG, c._random_field(c.EPI, 1)]);"
        "print(hashlib.sha256(f.get_fdata().tobytes()).hexdigest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code, str(Path(__file__).parent)],
            env={**os.environ, "WARPKIT_NUM_THREADS": threads},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for threads in ("1", "3", "8")
    }
    assert len(digests) == 1


# ---------------------------------------------------------------------------
# grids
# ---------------------------------------------------------------------------


def test_inverted_affine_is_the_registration_the_other_way(tmp_path):
    """A T1w-to-EPI file with invert=true acts as the EPI-to-T1w one."""
    for fmt in FORMATS:
        forward, backward = (tmp_path / f"{d}{SUFFIX[fmt]}" for d in ("to", "from"))
        _write_affine(COREG, fmt, EPI, T1W, forward)
        _write_affine(np.linalg.inv(COREG), fmt, T1W, EPI, backward)
        fields = [
            TransformChain(
                [TransformStep("affine", path, format=fmt, ref=T1W, invert=invert)],
                EPI,
                1,
            )
            .displacements(T1W)(0)
            .get_fdata()
            for path, invert in ((forward, False), (backward, True))
        ]
        assert_allclose(fields[0], fields[1], atol=1e-6)


def test_output_grid_defaults_to_the_input_only_if_the_steps_end_there(tmp_path):
    _write_inputs("ants", tmp_path)
    series = nib.Nifti1Image(
        np.zeros((*EPI.shape, FRAMES), np.float32), EPI.affine, EPI.header
    )
    steps = _steps("map-motion", "ants", tmp_path)
    out = tmp_path / "out.nii"
    assert apply_warp(input=series, steps=steps[:2], output=out).output == out.resolve()
    assert cast(nib.Nifti1Image, nib.load(out)).shape == series.shape
    for count in (3, 4):
        with pytest.raises(ValueError, match="give a reference"):
            apply_warp(input=series, steps=steps[:count], output=out)


def test_a_grid_that_is_not_known_must_be_given(tmp_path):
    """After one ANTs affine, which does not say what grid it leads to."""
    for fmt in FORMATS:
        _write_affine(COREG, fmt, EPI, T1W, tmp_path / f"coreg{SUFFIX[fmt]}")
        _save_field(_template_field(fmt), fmt, TEMPLATE, tmp_path / f"{fmt}.nii")
    unknown = TransformStep("affine", tmp_path / "coreg.txt", format="ants")
    known = TransformStep("affine", tmp_path / "coreg.txt", format="ants", ref=T1W)
    for fmt in ("afni", "fsl"):
        for step in (
            TransformStep(
                "affine", tmp_path / f"coreg{SUFFIX[fmt]}", format=fmt, ref=T1W
            ),
            TransformStep("field", tmp_path / f"{fmt}.nii", format=fmt),
        ):
            with pytest.raises(ValueError, match=r"step 2 .*add ref= to that step"):
                TransformChain([unknown, step], EPI, 1)
            TransformChain([known, step], EPI, 1)
    TransformChain(
        [unknown, TransformStep("field", tmp_path / "ants.nii", format="ants")], EPI, 1
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_one_field_file_per_frame(fmt, tmp_path):
    """As the tools store them: ANTs and AFNI fields have a fourth axis of size 1."""
    maps = nib.Nifti1Image(_maps(), EPI.affine, EPI.header)
    paths = [tmp_path / f"field{t}.nii" for t in range(FRAMES)]
    for t, path in enumerate(paths):
        displacement_map_to_field(maps, axis="j", format=fmt, frame=t).to_filename(path)
    chain = TransformChain([TransformStep("field", paths, format=fmt)], EPI, FRAMES)
    for t in range(FRAMES):
        assert_allclose(
            np.asarray(chain.displacements(EPI)(t).get_fdata()),
            np.asarray(displacement_map_to_field(maps, axis="j", frame=t).get_fdata()),
            atol=1e-5,
        )


def test_field_files_of_one_step_share_a_grid(tmp_path):
    """The step after them starts from one grid."""
    paths = [tmp_path / "a.nii", tmp_path / "b.nii"]
    for path, grid in zip(paths, (EPI, T1W), strict=True):
        _save_field(np.zeros((*grid.shape, 3)), "ants", grid, path)
    step = TransformStep("field", paths, format="ants")
    with pytest.raises(ValueError, match=r"b\.nii is not on the same grid as .*a\.nii"):
        TransformChain([step], EPI, 2)


@pytest.mark.parametrize("contradictory", ["field", "input"])
def test_fsl_field_refuses_a_contradictory_header(contradictory):
    """``applywarp`` moves such an image the other way along x."""
    images = {
        "field": _random_field(_grid("RAS", (0, 0, 0), (8, 9, 7), (2.0, 2.0, 2.0))),
        "input": _grid("RAS", (0, 0, 0), (8, 9, 7), (2.0, 2.0, 2.0)),
    }
    field_to_itk(images["field"], "fsl", images["input"])
    img = images[contradictory]
    img.set_qform(np.asarray(img.affine) @ np.diag([-1, 1, 1, 1]), 1)
    with pytest.raises(ValueError, match="disagree about left and right"):
        field_to_itk(images["field"], "fsl", images["input"])
    field_to_itk(images["field"], "ants", images["input"])


def test_field_to_itk_is_convert_warp_on_one_grid():
    for fmt in FORMATS:
        field = _random_field(EPI)
        assert_array_equal(
            field_to_itk(field, fmt, EPI).get_fdata(),
            convert_warp(field, fmt, "itk").get_fdata(),
        )


# ---------------------------------------------------------------------------
# input that must be refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "words, message",
    [
        ("warp a.nii", "one of map, field, affine"),
        ("map axis=j", "no files"),
        ("map a.nii", "needs axis="),
        ("map a.nii axis=q", "needs axis="),
        ("map a.nii axis=j format=fsl", "format= does not apply to a map"),
        ("field a.nii", "needs format="),
        ("field a.nii format=spm", "got 'spm'"),
        ("field a.nii format=fsl axis=j", "axis= does not apply"),
        ("field a.nii format=fsl ref=b.nii", "ref= does not apply"),
        ("field a.nii format=fsl invert=true", "invert= does not apply"),
        ("affine a.mat", "needs format="),
        ("affine a.mat format=fsl invert=yes", "true or false"),
        ("affine a.mat format=fsl format=afni", "given twice"),
        ("affine a.mat format=fsl reference=b.nii", "neither a file nor an option"),
    ],
)
def test_bad_steps_on_the_command_line(words, message):
    with pytest.raises(ValueError, match=message):
        TransformStep.parse(words.split())


def test_step_options_and_files_in_any_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("odd=name.mat").touch()
    step = TransformStep.parse(
        ["affine", "ref=t1=w.nii", "a.mat", "invert=TRUE", "odd=name.mat", "format=fsl"]
    )
    assert step == TransformStep(
        "affine", ["a.mat", "odd=name.mat"], format="fsl", ref="t1=w.nii", invert=True
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_wrong_number_of_frames(fmt, tmp_path):
    _write_inputs(fmt, tmp_path)
    steps = _steps("map-motion", fmt, tmp_path)
    for n_input in (1, FRAMES + 1):
        with pytest.raises(ValueError, match=rf"step 1 \(map\): has 3 .* {n_input} "):
            TransformChain(steps, EPI, n_input)
        with pytest.raises(ValueError, match=r"step 1 \(affine\): has 3 transforms"):
            TransformChain(steps[1:], EPI, n_input)


@pytest.mark.parametrize("fmt", ["afni", "fsl"])
def test_single_afni_or_fsl_affine_needs_ref(fmt, tmp_path):
    path = tmp_path / f"m{SUFFIX[fmt]}"
    _write_affine(COREG, fmt, EPI, T1W, path)
    with pytest.raises(ValueError, match="add ref= with the image"):
        TransformChain([TransformStep("affine", path, format=fmt)], EPI, FRAMES)


def test_transform_and_steps_are_alternatives(tmp_path):
    step = TransformStep("map", T1W, axis="j")
    common = {"input": T1W, "output": tmp_path / "out.nii"}
    with pytest.raises(ValueError, match="either transform or steps"):
        apply_warp(**common)
    with pytest.raises(ValueError, match="either transform or steps"):
        apply_warp(**common, transform=[T1W], transform_type="map", steps=[step])
    with pytest.raises(ValueError, match="do not apply to steps"):
        apply_warp(**common, steps=[step], phase_encoding_axis="j")
    with pytest.raises(ValueError, match="no steps"):
        apply_warp(**common, steps=[])
    with pytest.raises(ValueError, match="affines must be given as files"):
        apply_warp(**common, steps=[TransformStep("affine", T1W, format="ants")])


GEOMETRY = (np.zeros(3), np.eye(3), np.ones(3))


@pytest.mark.parametrize(
    "transforms, message",
    [
        ([(np.eye(3),)], "each transform must be a tuple"),
        ([np.eye(4)], "each transform must be a tuple"),
        ([(np.eye(4), np.zeros(3))], "matrix must be a 3x3"),
        ([(np.eye(3), np.zeros(2))], "offset must have 3"),
        ([(np.zeros((2, 2, 2)), *GEOMETRY)], "field must have shape"),
        ([(np.zeros((0, 2, 2, 3)), *GEOMETRY)], "field must not be empty"),
    ],
)
def test_kernel_refuses_bad_transforms(transforms, message):
    with pytest.raises(ValueError, match=message):
        compose_kernel((3, 3, 3), *GEOMETRY, transforms)


def test_compose_refuses_a_projective_matrix():
    with pytest.raises(ValueError, match="last row"):
        compose_transforms(EPI, [np.ones((4, 4))])


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def test_command_line_is_the_python_call(tmp_path, monkeypatch, capsys):
    _write_inputs("afni", tmp_path)
    np.savetxt(
        tmp_path / "motion.aff12.1D",
        np.vstack(
            [np.loadtxt(tmp_path / f"motion{t}.aff12.1D") for t in range(FRAMES)]
        ),
    )
    rng = np.random.default_rng(0)
    nib.Nifti1Image(
        rng.random((*EPI.shape, FRAMES), dtype=np.float32), EPI.affine, EPI.header
    ).to_filename(tmp_path / "bold.nii")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "wk-apply-warp",
            "--input",
            "bold.nii",
            "--reference",
            "template.nii",
            "--output",
            "cli.nii",
            "--step",
            "map",
            "maps.nii",
            "axis=j",
            "--step",
            "affine",
            "motion.aff12.1D",
            "format=afni",
            "--step",
            "affine",
            "coreg.aff12.1D",
            "format=afni",
            "ref=t1w.nii",
            "--step",
            "field",
            "t1w_to_template.nii",
            "format=afni",
        ],
    )
    main()
    printed = capsys.readouterr().out
    order = ["maps.nii (axis j)", "motion.aff12.1D (afni, grid unchanged), one per"]
    order += ["coreg.aff12.1D (afni, to t1w.nii), same", "t1w_to_template.nii (afni)"]
    chain = printed[printed.index("from input to output") :]
    positions = [chain.index(text) for text in order]
    assert positions == sorted(positions)

    result = apply_warp(
        input="bold.nii",
        steps=_steps("map-motion", "afni", tmp_path),
        reference="template.nii",
        output="python.nii",
    )
    found, expected = (_load(path) for path in ("cli.nii", result.output))
    assert expected.std() > 0.05
    assert_allclose(found, expected, atol=1e-5)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ("", "either transform or steps"),
        ("--step map a.nii", "needs axis="),
        ("--transform a.nii", "transform_type must be"),
    ],
)
def test_command_line_errors(arguments, message, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv", f"wk-apply-warp --input a --output b {arguments}".split()
    )
    with pytest.raises(SystemExit):
        main()
    assert message in capsys.readouterr().err


if __name__ == "__main__":
    table = {}
    for name in ORDERS:
        for tool in FORMATS:
            with tempfile.TemporaryDirectory() as directory:
                _write_inputs(tool, Path(directory))
                table[f"{name} {tool}"] = _tool_points(name, tool, Path(directory))[
                    SUBSET
                ].astype(np.float32)
    np.savez_compressed(RECORDED, **table)
