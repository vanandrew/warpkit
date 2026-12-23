"""Random chains of ``wk-apply-warp --step`` against AFNI, FSL and ANTs.

``test_transform_chains.py`` follows two realistic chains on one set of grids. Here
the seed decides everything: one to five steps in any order, one transform or one per
frame, affines stored inverted, the axis of the maps, and for every space a grid of
another shape, voxel size, storage order and tilt.

Each chain is also followed by ``_trace``, a few lines of numpy and scipy that share
no code with the kernel. It says where the EPI should be sampled, and which points
to compare: at the edge of a grid each tool extends a field its own way.

``tests/data/affines/random_chains.npz`` records where the tools sample, so the
comparison also runs without them. ``python tests/test_random_chains.py`` makes it
again. Recorded with AFNI 26.1.02, fsl-warpfns 2501.0 and ANTs 2.6.5.
"""

import itertools
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from nibabel.affines import apply_affine, voxel_sizes
from numpy.testing import assert_allclose
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from test_transform_chains import (
    FORMATS,
    SUFFIX,
    TO_LPS,
    _bump,
    _rigid,
    _save_field,
    _write_affine,
)
from test_transforms import _grid, _lps, _run
from test_warp_formats import _load

from warpkit.api import TransformStep, apply_warp, convert_affine, convert_warp
from warpkit.utilities import displacement_map_to_field

RECORDED = Path(__file__).parent / "data" / "affines" / "random_chains.npz"
SEEDS = range(40)
FRAMES = 2
N_POINTS = 60  # recorded for each frame
# In voxels, from the edge of every grid on the way. FSL needs an interpolation for
# each field, and those read voxels further away.
MARGIN = {"ants": 2.0, "afni": 2.0, "fsl": 4.0}
# in voxels. 3dNwarpApply first puts the chain on one grid.
TOLERANCE = {"ants": 1e-3, "afni": 3e-2, "fsl": 3e-2}


@dataclass
class Step:
    """A random step. ``truth`` has a matrix or a field per frame, or one for all.

    Both are in LPS mm and lead from the output side to the input side: a 4x4
    matrix, or displacements at the voxels of ``end``.
    """

    kind: str
    start: nib.Nifti1Image
    end: nib.Nifti1Image
    truth: list[np.ndarray]
    invert: bool = False
    axis: str | None = None
    maps: np.ndarray | None = None


def _random_grid(rng: np.random.RandomState, extent: float) -> nib.Nifti1Image:
    """A grid of about ``extent`` mm along each axis."""
    storage = "".join(("RL", "AP", "SI")[a][rng.randint(2)] for a in rng.permutation(3))
    limit = (0, 15, 30, 44)[rng.randint(4)]
    zooms = rng.uniform(2.6, 4.0, 3).round(2)
    shape = tuple(int(n) for n in np.round(extent / zooms))
    return _grid(storage, rng.uniform(-limit, limit, 3).round(1), shape, zooms)


def _random_field(rng: np.random.RandomState, grid: nib.Nifti1Image) -> np.ndarray:
    """Smooth displacements of a few mm in all directions."""
    vectors = np.zeros((*grid.shape, 3)) + rng.uniform(-3, 3, 3)
    for _ in range(3):
        bump = _bump(grid.shape, rng.uniform(0.3, 0.7, 3), rng.uniform(0.3, 0.6))
        vectors += bump[..., None] * rng.uniform(-6, 6, 3)
    return vectors


def _random_chain(seed: int) -> list[Step]:
    # RandomState gives the same numbers in every version of numpy
    rng = np.random.RandomState(seed)
    here = _random_grid(rng, 100)
    chain = []
    for _ in range(1 + seed % 5):
        kind = rng.choice(["map", "motion", "affine", "field"])
        count = FRAMES if kind == "motion" else (1, FRAMES)[rng.randint(2)]
        end = here if kind in ("map", "motion") else _random_grid(rng, 125)
        step = Step(kind, here, end, [])
        if kind == "map":
            step.axis = "ijkxyz"[rng.randint(6)] + ("", "-")[rng.randint(2)]
            step.maps = np.stack(
                [
                    rng.uniform(-6, 6)
                    * _bump(end.shape, rng.uniform(0.3, 0.7, 3), rng.uniform(0.3, 0.6))
                    for _ in range(count)
                ],
                axis=-1,
            ).astype(np.float32)
            # an ANTs field holds displacements in LPS mm
            step.truth = [
                np.asarray(_map_field(step, t, "ants").dataobj)[..., 0, :]
                for t in range(count)
            ]
        elif kind == "field":
            step.truth = [_random_field(rng, end) for _ in range(count)]
        else:
            step.invert = bool(rng.randint(2))
            size = (4, 3) if kind == "motion" else (15, 6)
            for _ in range(count):
                matrix = _rigid(
                    rng.uniform(-size[0], size[0], 3), rng.uniform(-size[1], size[1], 3)
                )
                if kind == "affine":
                    matrix[:3, :3] = matrix[:3, :3] @ (
                        np.eye(3) + rng.uniform(-0.05, 0.05, (3, 3))
                    )
                step.truth.append(matrix)
        chain.append(step)
        here = end
    return chain


def _map_field(step: Step, frame: int, fmt: str) -> nib.Nifti1Image:
    assert step.maps is not None and step.axis is not None
    maps = nib.Nifti1Image(step.maps, step.end.affine, step.end.header)
    return displacement_map_to_field(maps, axis=step.axis, format=fmt, frame=frame)


def _trace(
    chain: list[Step], frame: int, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the EPI voxel sampled for each output voxel, and which to compare."""
    output = chain[-1].end
    voxels = np.moveaxis(np.indices(output.shape), 0, -1).reshape(-1, 3)
    x = voxels @ _lps(output)[:3, :3].T + _lps(output)[:3, 3]
    good = np.ones(len(x), dtype=bool)

    def to_voxels(grid: nib.Nifti1Image, margin: float) -> np.ndarray:
        inverse = np.linalg.inv(_lps(grid))
        found = x @ inverse[:3, :3].T + inverse[:3, 3]
        size = np.array(grid.shape) - 1
        good[((found < margin) | (found > size - margin)).any(axis=1)] = False
        return found

    found = voxels
    for number, step in enumerate(reversed(chain)):
        truth = step.truth[frame if len(step.truth) > 1 else 0]
        if step.kind in ("map", "field"):
            # the output voxels themselves are as good at the edge
            at = to_voxels(step.end, margin if number else -1).T
            x = x + np.column_stack(
                [
                    map_coordinates(truth[..., i], at, order=1, mode="nearest")
                    for i in range(3)
                ]
            )
        else:
            x = x @ truth[:3, :3].T + truth[:3, 3]
        found = to_voxels(step.start, margin)
    return found.reshape(*output.shape, 3), good.reshape(output.shape)


def _write_chain(chain: list[Step], fmt: str, folder: Path) -> list[list[str]]:
    """Write a tool's files, and return the names for each step and transform."""
    names = []
    for number, step in enumerate(chain):
        step.end.to_filename(folder / f"grid{number}.nii")
        files = []
        for t, truth in enumerate(step.truth):
            if step.kind == "map":
                name = f"{number}map{t}.nii"
                _map_field(step, t, fmt).to_filename(folder / name)
            elif step.kind == "field":
                name = f"{number}field{t}.nii"
                x = np.moveaxis(np.indices(step.end.shape), 0, -1)
                x = x @ _lps(step.end)[:3, :3].T + _lps(step.end)[:3, 3]
                # FSL and AFNI: positions in each image's own coordinates
                ends = [np.linalg.inv(TO_LPS[fmt](g)) for g in (step.start, step.end)]
                y, x = (
                    p @ m[:3, :3].T + m[:3, 3]
                    for p, m in zip((x + truth, x), ends, strict=True)
                )
                _save_field(y - x, fmt, step.end, folder / name)
            else:
                name = f"{number}affine{t}{SUFFIX[fmt]}"
                moving, reference, matrix = step.start, step.end, truth
                if step.invert:
                    moving, reference = reference, moving
                    matrix = np.linalg.inv(truth)
                _write_affine(matrix, fmt, moving, reference, folder / name)
            files.append(name)
        if step.maps is not None:
            nib.Nifti1Image(
                step.maps if len(step.truth) > 1 else step.maps[..., 0],
                step.end.affine,
                step.end.header,
            ).to_filename(folder / f"{number}maps.nii")
        names.append(files)
    return names


def _index_image(grid: nib.Nifti1Image) -> np.ndarray:
    return np.moveaxis(np.indices(grid.shape), 0, -1).astype(np.float32)


def _tool_points(
    chain: list[Step], fmt: str, folder: Path, names: list[list[str]] | None = None
) -> np.ndarray:
    """EPI voxel sampled for each output voxel, per frame, by the tool.

    ``names`` are files to use instead of the chain's own, as from ``_write_chain``.
    """
    names = names or _write_chain(chain, fmt, folder)
    source = chain[0].start
    nib.Nifti1Image(_index_image(source), source.affine, source.header).to_filename(
        folder / "index.nii"
    )
    last = f"grid{len(chain) - 1}.nii"
    points = []
    for t in range(FRAMES):
        files = [f[t if len(f) > 1 else 0] for f in names]
        (folder / "out.nii").unlink(missing_ok=True)
        if fmt == "ants":
            words = "antsApplyTransforms -d 3 -e 3 -i index.nii -n Linear -o out.nii"
            command = [*words.split(), "-r", last]
            for step, name in zip(chain[::-1], files[::-1], strict=True):
                command += ["-t", f"[{name},1]" if step.invert else name]
            _run(command, folder)
        elif fmt == "afni":
            words = "3dNwarpApply -source index.nii -interp linear -prefix out.nii"
            # IDENT, no displacement: it wants at least one field
            nwarp = " ".join(
                [f"IDENT({last})"]
                + [
                    f"INV({name})" if step.invert else name
                    for step, name in zip(chain[::-1], files[::-1], strict=True)
                ]
            )
            _run([*words.split(), "-master", last, "-nwarp", nwarp], folder)
        else:
            _run_fsl(chain, files, folder)
        img = nib.Nifti1Image.from_filename(folder / "out.nii")
        points.append(np.array(img.get_fdata()).reshape(*chain[-1].end.shape, 3))
    return np.stack(points)


def _run_fsl(chain: list[Step], files: list[str], folder: Path) -> None:
    """One ``applywarp`` for each field, with the affines around it."""
    image, affine, warp = "index.nii", None, None
    before = None

    def apply(reference: str, out: str) -> None:
        command = f"applywarp --rel -i {image} -r {reference} -o {out}"
        command += " --interp=trilinear"
        command += f" -w {warp}" if warp else ""
        if warp and before:
            command += f" --premat={before}"
        if affine:
            command += f" --postmat={affine}" if warp else f" --premat={affine}"
        _run(command, folder)

    for number, (step, name) in enumerate(zip(chain, files, strict=True)):
        if step.kind in ("map", "field"):
            if warp:
                # the image so far, on the grid this field starts from
                apply(f"grid{number - 1}.nii", f"part{number}.nii")
                image, affine = f"part{number}.nii", None
            before, warp, affine = affine, name, None
            continue
        if step.invert:
            _run(f"convert_xfm -omat inv{number}.mat -inverse {name}", folder)
            name = f"inv{number}.mat"
        if affine:
            _run(f"convert_xfm -omat all{number}.mat -concat {name} {affine}", folder)
            name = f"all{number}.mat"
        affine = name
    apply(f"grid{len(chain) - 1}.nii", "out.nii")


def _warpkit_points(chain: list[Step], formats: list[str], folder: Path) -> np.ndarray:
    """The same through ``apply_warp``, with a tool's files for each step."""
    names = {}
    for fmt in set(formats):
        (folder / fmt).mkdir()
        names[fmt] = _write_chain(chain, fmt, folder / fmt)
    steps = []
    for number, (step, fmt) in enumerate(zip(chain, formats, strict=True)):
        files = [folder / fmt / name for name in names[fmt][number]]
        if step.kind == "map":
            maps = folder / fmt / f"{number}maps.nii"
            steps.append(TransformStep("map", maps, axis=step.axis))
        elif step.kind == "field":
            steps.append(TransformStep("field", files, format=fmt))
        else:
            ref = None if step.kind == "motion" else step.end
            steps.append(
                TransformStep("affine", files, format=fmt, ref=ref, invert=step.invert)
            )
    source, components = chain[0].start, []
    for axis in range(3):
        index = _index_image(source)[..., axis, None].repeat(FRAMES, axis=-1)
        result = apply_warp(
            input=nib.Nifti1Image(index, source.affine, source.header),
            steps=steps,
            reference=chain[-1].end,
            output=folder / "ours.nii",
            interpolation="linear",
        )
        img = nib.Nifti1Image.from_filename(result.output)
        components.append(np.moveaxis(np.array(img.get_fdata()), -1, 0))
    return np.stack(components, axis=-1)


def _all_frames(chain: list[Step], margin: float) -> tuple[np.ndarray, np.ndarray]:
    traces = [_trace(chain, t, margin) for t in range(FRAMES)]
    return np.stack([p for p, _ in traces]), np.stack([g for _, g in traces])


def _choose_voxels(seed: int, good: np.ndarray) -> np.ndarray:
    """Indices into the points of all frames: the same number from each frame.

    These are recorded too. Rounding, which is not the same on every platform,
    decides whether a point on the margin is good, and that changes the choice.
    """
    rng = np.random.RandomState(seed)
    return np.concatenate(
        [
            np.flatnonzero(frame)[rng.randint(frame.sum(), size=N_POINTS)]
            + t * frame.size
            for t, frame in enumerate(good)
        ]
    )


# ---------------------------------------------------------------------------
# where a chain samples
# ---------------------------------------------------------------------------


def test_the_seeds_cover_every_kind_of_step():
    chains = [_random_chain(seed) for seed in SEEDS]
    assert {len(chain) for chain in chains} == {1, 2, 3, 4, 5}
    steps = [step for chain in chains for step in chain]
    seen = {(step.kind, len(step.truth), step.invert) for step in steps}
    assert seen == {
        *(("map", n, False) for n in (1, FRAMES)),
        *(("field", n, False) for n in (1, FRAMES)),
        *(("affine", n, invert) for n in (1, FRAMES) for invert in (False, True)),
        *(("motion", FRAMES, invert) for invert in (False, True)),
    }
    pairs = {(a.kind, b.kind) for c in chains for a, b in itertools.pairwise(c)}
    assert len(pairs) == 16


@pytest.mark.parametrize("formats", [*FORMATS, "mixed"])
@pytest.mark.parametrize("seed", SEEDS)
def test_chain_samples_where_numpy_says(seed, formats, tmp_path):
    chain = _random_chain(seed)
    each = [formats] * len(chain)
    if formats == "mixed":
        each = list(np.random.RandomState(seed).choice(FORMATS, len(chain)))
    ours = _warpkit_points(chain, each, tmp_path)
    expected, good = _all_frames(chain, MARGIN["ants"])
    assert good.sum(axis=(1, 2, 3)).min() > 2000
    assert np.abs(ours - expected)[good].max() < 1e-3

    if formats in FORMATS:
        with np.load(RECORDED) as recorded:
            voxels = recorded[f"{seed} {formats} voxels"]
            theirs = recorded[f"{seed} {formats}"]
        found = ours.reshape(-1, 3)[voxels]
        assert np.abs(found - theirs).max() < TOLERANCE[formats]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("seed", SEEDS)
def test_tool_samples_where_numpy_says(seed, fmt, needs, tmp_path):
    needs(
        *{
            "afni": ["3dNwarpApply"],
            "fsl": ["applywarp", "convert_xfm"],
            "ants": ["antsApplyTransforms"],
        }[fmt]
    )
    chain = _random_chain(seed)
    theirs = _tool_points(chain, fmt, tmp_path)
    expected, good = _all_frames(chain, MARGIN[fmt])
    assert np.abs(theirs - expected)[good].max() < TOLERANCE[fmt]
    with np.load(RECORDED) as recorded:
        voxels = recorded[f"{seed} {fmt} voxels"]
        assert_allclose(
            theirs.reshape(-1, 3)[voxels], recorded[f"{seed} {fmt}"], atol=2e-3
        )


# ---------------------------------------------------------------------------
# how an image is interpolated there
# ---------------------------------------------------------------------------

# The modes that are the same in the tool. Its other ones have another definition:
# AFNI's cubic is not a spline, and each has its own window for the sinc.
MODES = {
    "ants": {"nearest": "NearestNeighbor", "linear": "Linear", "cubic": "BSpline[3]"},
    "fsl": {"nearest": "nn", "linear": "trilinear", "cubic": "spline"},
    "afni": {"nearest": "NN", "linear": "linear"},
}
APPLY = {
    "ants": "antsApplyTransforms -d 3 -i im.nii -r grid0.nii -n {} -t {} -o out.nii",
    "fsl": "applywarp --rel -i im.nii -r grid0.nii --interp={} -w {} -o out.nii",
    "afni": "3dNwarpApply -source im.nii -master grid0.nii -interp {} -nwarp {} "
    "-prefix out.nii",
}


@pytest.mark.parametrize(
    "fmt, mode", [(fmt, mode) for fmt, modes in MODES.items() for mode in modes]
)
def test_interpolation_is_the_tools(fmt, mode, needs, tmp_path):
    needs(APPLY[fmt].split()[0])
    rng = np.random.RandomState(0)
    start, end = _random_grid(rng, 100), _random_grid(rng, 100)
    step = Step("field", start, end, [_random_field(rng, end)])
    noise = gaussian_filter(rng.normal(size=start.shape), 0.7).astype(np.float32)
    noise /= noise.std()
    nib.Nifti1Image(noise, start.affine, start.header).to_filename(tmp_path / "im.nii")
    ((name,),) = _write_chain([step], fmt, tmp_path)
    _run(APPLY[fmt].format(MODES[fmt][mode], name), tmp_path)
    theirs = _load(tmp_path / "out.nii").reshape(end.shape)
    result = apply_warp(
        input=tmp_path / "im.nii",
        steps=[TransformStep("field", tmp_path / name, format=fmt)],
        reference=end,
        output=tmp_path / "ours.nii",
        interpolation=mode,
    )
    # a spline takes in the whole image: far enough in, its edges do not matter
    good = _trace([step], 0, 6.0)[1]
    assert good.sum() > 2000
    assert np.abs(_load(result.output) - theirs)[good].max() < 1e-3


# ---------------------------------------------------------------------------
# registrations by the tools themselves
# ---------------------------------------------------------------------------


@pytest.fixture
def register(test_data, tmp_path):
    """Make ``mov.nii`` and ``fix.nii``: a brain, and the same one deformed."""

    def make(tilt) -> Path:
        source = test_data["mag"][0]
        data = np.asarray(source.dataobj[..., 0]).astype(np.float32)[::2, ::2]
        affine = source.affine @ np.diag([2.0, 2.0, 1.0, 1.0])
        moving = nib.Nifti1Image(data, affine)
        extent = np.array(data.shape) * voxel_sizes(affine)
        shape = tuple(int(n) for n in np.round(extent / 4.5))
        fixed = _grid("LPI", tilt, shape, (4.5, 4.5, 4.5))
        # put the two centres 4 mm apart
        middle = [
            apply_affine(i.affine, (np.array(i.shape) - 1) / 2) for i in (moving, fixed)
        ]
        to = np.array(fixed.affine)
        to[:3, 3] += middle[0] - middle[1] + [2, -3, 1]
        fixed = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), to)
        for img in (moving, fixed):
            img.set_sform(img.affine, 1)
            img.set_qform(img.affine, 1)
        moving.to_filename(tmp_path / "mov.nii")
        warp = _random_field(np.random.RandomState(5), fixed)
        _save_field(warp, "ants", fixed, tmp_path / "true.nii")
        apply_warp(
            input=moving,
            steps=[TransformStep("field", tmp_path / "true.nii", format="ants")],
            reference=fixed,
            output=tmp_path / "fix.nii",
            interpolation="cubic",
        )
        return tmp_path

    return make


def _assert_same_as_tool(steps, folder: Path, moving: str, fixed: str) -> None:
    """Compare with the tool's ``tool.nii``, inside the moving image."""
    img = nib.Nifti1Image.from_filename(folder / moving)
    index = nib.Nifti1Image(_index_image(img), img.affine)
    size = np.array(img.shape) - 1
    results = []
    for source in (img, *nib.four_to_three(index)):
        result = apply_warp(
            input=source,
            steps=steps,
            reference=folder / fixed,
            output=folder / "ours.nii",
            interpolation="linear",
        )
        results.append(_load(result.output))
    ours, points = results[0], np.stack(results[1:], axis=-1)
    # at the very edge it depends on rounding whether a point is outside
    inside = ((points > 0.05) & (points < size - 0.05)).all(axis=-1)
    theirs, target = (
        _load(folder / name).reshape(ours.shape) for name in ("tool.nii", fixed)
    )
    assert inside.mean() > 0.5
    assert np.abs(ours - theirs)[inside].max() < 0.02 * target.std()
    # and the registration did something
    assert np.corrcoef(ours[inside], target[inside])[0, 1] > 0.97


def test_ants_syn_registration(register, needs):
    """The affine and the warp, and their inverses, as the ANTs manual lists them."""
    needs("antsRegistration", "antsApplyTransforms")
    folder = register((6, -4, 5))
    _run(
        "antsRegistration -d 3 -o w_ -r [fix.nii,mov.nii,1] "
        "-m MI[fix.nii,mov.nii,1,32,Regular,0.5] -t Affine[0.1] -c [100x50,1e-6,10] "
        "-s 1x0vox -f 2x1 -m CC[fix.nii,mov.nii,1,2] -t SyN[0.2,3,0] "
        "-c [30x20,1e-6,10] -s 1x0vox -f 2x1",
        folder,
    )
    affine, warp = folder / "w_0GenericAffine.mat", folder / "w_1Warp.nii.gz"
    _run(
        "antsApplyTransforms -d 3 -i mov.nii -r fix.nii -n Linear -o tool.nii "
        f"-t {warp.name} -t {affine.name}",
        folder,
    )
    steps = [
        TransformStep("affine", affine, format="ants", ref=folder / "fix.nii"),
        TransformStep("field", warp, format="ants"),
    ]
    _assert_same_as_tool(steps, folder, "mov.nii", "fix.nii")

    inverse = folder / "w_1InverseWarp.nii.gz"
    _run(
        "antsApplyTransforms -d 3 -i fix.nii -r mov.nii -n Linear -o tool.nii "
        f"-t [{affine.name},1] -t {inverse.name}",
        folder,
    )
    steps = [
        TransformStep("field", inverse, format="ants"),
        TransformStep(
            "affine", affine, format="ants", ref=folder / "mov.nii", invert=True
        ),
    ]
    _assert_same_as_tool(steps, folder, "fix.nii", "mov.nii")


def test_afni_qwarp_registration(register, needs):
    needs("3dAllineate", "3dQwarp", "3dNwarpApply")
    folder = register((0, 0, 0))
    for command in (
        "3dAllineate -base fix.nii -source mov.nii -1Dmatrix_save al.aff12.1D "
        "-prefix al.nii -float -cost lpa",
        "3dQwarp -base fix.nii -source al.nii -prefix q.nii -minpatch 9 -quiet",
    ):
        _run(command, folder)
    command = "3dNwarpApply -source mov.nii -master fix.nii -interp linear"
    nwarp = ["-nwarp", "q_WARP.nii al.aff12.1D"]
    _run([*command.split(), "-prefix", "tool.nii", *nwarp], folder)
    affine, base = folder / "al.aff12.1D", folder / "fix.nii"
    steps = [
        TransformStep("affine", affine, format="afni", ref=base),
        TransformStep("field", folder / "q_WARP.nii", format="afni"),
    ]
    _assert_same_as_tool(steps, folder, "mov.nii", "fix.nii")


def test_fnirt_registration(register, needs):
    """Coefficients, converted to a field as the README says."""
    needs("flirt", "fnirt", "applywarp", "fnirtfileutils")
    folder = register((6, -4, 5))
    for command in (
        "flirt -in mov.nii -ref fix.nii -omat f.mat",
        "fnirt --in=mov.nii --ref=fix.nii --aff=f.mat --cout=coefficients "
        "--iout=warped --subsamp=2,1 --miter=5,5 --infwhm=4,2 --reffwhm=2,0 "
        "--lambda=100,50 --warpres=15,15,15 --estint=0 --applyrefmask=0 "
        "--applyinmask=0 --intmod=none",
        "applywarp -i mov.nii -r fix.nii -w coefficients --interp=trilinear -o tool",
        "fnirtfileutils --in=coefficients --ref=fix.nii --withaff --out=field",
    ):
        _run(command, folder)
    steps = [TransformStep("field", folder / "field.nii", format="fsl")]
    _assert_same_as_tool(steps, folder, "mov.nii", "fix.nii")


def _apply_field(tool: str, field: str, folder: Path) -> np.ndarray:
    """The moving image through one field, by the tool itself, on the fixed grid."""
    fixed = nib.Nifti1Image.from_filename(folder / "fix.nii")
    warp = nib.Nifti1Image.from_filename(folder / field)
    # applywarp takes the warp to be on the grid of -r, and 3dQwarp pads its own
    grid = nib.Nifti1Image(np.zeros(warp.shape[:3], dtype=np.float32), warp.affine)
    for form in (grid.set_qform, grid.set_sform):
        form(warp.affine, 1)
    grid.to_filename(folder / "grid.nii")
    _run(
        {
            "ants": "antsApplyTransforms -d 3 -i mov.nii -r fix.nii -n Linear "
            f"-t {field} -o {tool}.nii",
            "afni": "3dNwarpApply -source mov.nii -master fix.nii -interp linear "
            f"-nwarp {field} -prefix {tool}.nii",
            "fsl": "applywarp --rel -i mov.nii -r grid.nii --interp=trilinear "
            f"-w {field} -o {tool}.nii",
        }[tool],
        folder,
    )
    image = _load(folder / f"{tool}.nii").squeeze()
    if tool != "fsl":
        return image
    first = (
        np.linalg.solve(np.asarray(warp.affine), np.asarray(fixed.affine))[:3, 3]
        .round()
        .astype(int)
    )
    return image[
        tuple(slice(i, i + n) for i, n in zip(first, fixed.shape, strict=True))
    ]


@pytest.mark.parametrize("made_by", FORMATS)
def test_registration_converted_for_the_other_tools(made_by, register, needs):
    """Warps with the affine in them, so between two grids: the tools agree."""
    needs("antsApplyTransforms", "3dNwarpApply", "applywarp")
    folder = register((0, 0, 0))
    if made_by == "ants":
        needs("antsRegistration")
        _run(
            "antsRegistration -d 3 -o w_ -r [fix.nii,mov.nii,1] "
            "-m MI[fix.nii,mov.nii,1,32,Regular,0.5] -t Affine[0.1] "
            "-c [100x50,1e-6,10] -s 1x0vox -f 2x1 -m CC[fix.nii,mov.nii,1,2] "
            "-t SyN[0.2,3,0] -c [30x20,1e-6,10] -s 1x0vox -f 2x1",
            folder,
        )
        _run(
            "antsApplyTransforms -d 3 -i mov.nii -r fix.nii -o [warp.nii,1] "
            "-t w_1Warp.nii.gz -t w_0GenericAffine.mat",
            folder,
        )
    elif made_by == "afni":
        needs("3dAllineate", "3dQwarp", "3dNwarpCat")
        for command in (
            "3dAllineate -base fix.nii -source mov.nii -1Dmatrix_save al.aff12.1D "
            "-prefix al.nii -float -cost lpa",
            "3dQwarp -base fix.nii -source al.nii -prefix q.nii -minpatch 9 -quiet",
            "3dNwarpCat -prefix warp.nii -warp1 q_WARP.nii -warp2 al.aff12.1D",
        ):
            _run(command, folder)
    else:
        needs("flirt", "fnirt", "fnirtfileutils")
        for command in (
            "flirt -in mov.nii -ref fix.nii -omat f.mat",
            "fnirt --in=mov.nii --ref=fix.nii --aff=f.mat --cout=coefficients "
            "--iout=warped --subsamp=2,1 --miter=5,5 --infwhm=4,2 --reffwhm=2,0 "
            "--lambda=100,50 --warpres=15,15,15 --estint=0 --applyrefmask=0 "
            "--applyinmask=0 --intmod=none",
            "fnirtfileutils --in=coefficients --ref=fix.nii --withaff --out=warp",
        ):
            _run(command, folder)
    images = {made_by: _apply_field(made_by, "warp.nii", folder)}
    for tool in FORMATS:
        if tool != made_by:
            convert_warp(
                input=[folder / "warp.nii"],
                output=[folder / f"for_{tool}.nii"],
                from_type="field",
                from_format=made_by,
                to_format=tool,
                source=folder / "mov.nii",
            )
            images[tool] = _apply_field(tool, f"for_{tool}.nii", folder)
    target = _load(folder / "fix.nii")
    # the tools fill in the outside of the moving image differently
    inside = np.logical_and.reduce([image != 0 for image in images.values()])
    inside = binary_erosion(inside)
    assert inside.mean() > 0.4
    assert np.corrcoef(images[made_by][inside], target[inside])[0, 1] > 0.97
    for image in images.values():
        difference = np.abs(image - images[made_by])[inside]
        assert difference.max() < 0.02 * target.std()


def test_registered_affine_converted_for_the_other_tools(register, needs):
    """FLIRT's matrix, used by ``antsApplyTransforms`` and ``3dAllineate``."""
    needs("flirt", "antsApplyTransforms", "3dAllineate")
    folder = register((0, 0, 0))
    _run("flirt -in mov.nii -ref fix.nii -omat f.mat", folder)
    for tool, name in (("ants", "a.mat"), ("afni", "a.aff12.1D")):
        convert_affine(
            input=[folder / "f.mat"],
            output=[folder / name],
            from_format="fsl",
            to_format=tool,
            source=folder / "mov.nii",
            reference=folder / "fix.nii",
        )
    commands = {
        "fsl": "flirt -in mov.nii -ref fix.nii -applyxfm -init f.mat "
        "-interp trilinear -noresampblur -datatype float -out fsl.nii",
        "ants": "antsApplyTransforms -d 3 -i mov.nii -r fix.nii -n Linear -t a.mat "
        "-o ants.nii",
        "afni": "3dAllineate -source mov.nii -master fix.nii -1Dmatrix_apply "
        "a.aff12.1D -final linear -float -prefix afni.nii",
    }
    images = {}
    for tool, command in commands.items():
        _run(command, folder)
        images[tool] = _load(folder / f"{tool}.nii").squeeze()
    inside = np.logical_and.reduce([image != 0 for image in images.values()])
    inside = binary_erosion(inside)
    assert inside.mean() > 0.4
    for image in images.values():
        difference = np.abs(image - images["fsl"])[inside]
        assert difference.max() < 0.02 * images["fsl"].std()


def test_absolute_fsl_warp_converted_to_relative(needs, tmp_path):
    """As the README says."""
    needs("convertwarp")
    rng = np.random.RandomState(1)
    grid = _random_grid(rng, 80)
    step = Step("field", grid, grid, [_random_field(rng, grid)])
    ((name,),) = _write_chain([step], "fsl", tmp_path)
    relative = _load(tmp_path / name)
    # a position in FSL's coordinates: LPS mm to them
    to_fsl = np.linalg.inv(TO_LPS["fsl"](grid)) @ _lps(grid)
    voxels = np.moveaxis(np.indices(grid.shape), 0, -1)
    absolute = relative + voxels @ to_fsl[:3, :3].T + to_fsl[:3, 3]
    _save_field(absolute, "fsl", grid, tmp_path / "absolute.nii")
    _run(
        "convertwarp --ref=grid0.nii --warp1=absolute.nii --abs --relout --out=field",
        tmp_path,
    )
    assert_allclose(_load(tmp_path / "field.nii"), relative, atol=1e-3)


def _record() -> dict[str, Any]:
    table = {}
    for seed in SEEDS:
        chain = _random_chain(seed)
        for fmt in FORMATS:
            good = _all_frames(chain, MARGIN[fmt])[1]
            with tempfile.TemporaryDirectory() as folder:
                points = _tool_points(chain, fmt, Path(folder)).reshape(-1, 3)
            voxels = _choose_voxels(seed, good)
            table[f"{seed} {fmt} voxels"] = voxels.astype(np.int32)
            table[f"{seed} {fmt}"] = points[voxels].astype(np.float32)
    return table


if __name__ == "__main__":
    np.savez_compressed(RECORDED, **_record())
