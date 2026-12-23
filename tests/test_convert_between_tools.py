"""``wk-convert-affine``, and ``wk-convert-warp --source``, between AFNI, FSL and ANTs.

A conversion that is only checked with warpkit's own readers could be wrong both
ways. So converted files are compared with

* where the tools themselves sampled, recorded for ``test_transforms.py``;
* the files of the random chains in ``test_random_chains.py``, which the tools
  sampled as expected, also recorded;
* what the other tool does with the converted file, if it is installed.
"""

import itertools
import json
import logging
import tomllib
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from test_random_chains import (
    FRAMES,
    MARGIN,
    SEEDS,
    TOLERANCE,
    Step,
    _all_frames,
    _random_chain,
    _random_field,
    _random_grid,
    _tool_points,
    _write_chain,
)
from test_transform_chains import SUFFIX, _rigid, _write_affine
from test_transforms import (
    DATA,
    GRID_CASES,
    ITK_TRANSFORMS,
    MATRIX,
    PROGRAMS,
    REGISTERED,
    _grids,
    _itk_text,
    _lps,
    _registration_error,
    _run,
    _tool_voxel_matrix,
    _voxel_matrix,
    _worst_offset,
    _write,
)

from warpkit.api import TransformStep, apply_warp, convert_affine, convert_warp
from warpkit.scripts.convert_affine import main as affine_main
from warpkit.scripts.convert_warp import main as warp_main
from warpkit.transforms import (
    field_from_itk,
    field_to_itk,
    read_affines,
    write_affines,
)

FORMATS = ("afni", "fsl", "ants")
PAIRS = list(itertools.permutations(FORMATS, 2))
ROOT = Path(__file__).parents[1]


def _rows(path: Path) -> np.ndarray:
    """The numbers in an AFNI or FSL file as a 4x4 matrix."""
    matrix = np.eye(4)
    values = np.loadtxt(path).ravel()
    matrix[:3] = values[:12].reshape(3, 4)
    return matrix


# ---------------------------------------------------------------------------
# affines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["afni", "fsl"])
@pytest.mark.parametrize("storage, tilt", GRID_CASES)
def test_affine_converts_to_what_the_tool_did(tool, storage, tilt, tmp_path):
    """A tool sampled these points with ``MATRIX`` in its own file.

    So an ANTs affine to the same points must convert to ``MATRIX``, and back.
    """
    recorded = json.loads((DATA / "sampling.json").read_text())
    moving, reference = _grids(storage, tilt)
    voxels = np.vstack([recorded[f"{tool} {storage} {tilt}"], [0, 0, 0, 1]])
    pull = _lps(moving) @ voxels @ np.linalg.inv(_lps(reference))
    ants = tmp_path / "ants.txt"
    parameters = [*pull[:3, :3].ravel(), *pull[:3, 3]]
    ants.write_text(_itk_text([("AffineTransform_double_3_3", parameters, [0, 0, 0])]))
    out = tmp_path / f"out{SUFFIX[tool]}"
    images: dict[str, Any] = {"source": moving, "reference": reference}
    convert_affine(
        input=[ants], output=[out], from_format="ants", to_format=tool, **images
    )
    assert _worst_offset(_rows(out), MATRIX, (80, 80, 80)) < 2e-3

    # and through the third tool to ANTs
    other = "fsl" if tool == "afni" else "afni"
    between, back = tmp_path / f"between{SUFFIX[other]}", tmp_path / "back.mat"
    convert_affine(
        input=[_write(tool, tmp_path)],
        output=[between],
        from_format=tool,
        to_format=other,
        **images,
    )
    convert_affine(
        input=[between], output=[back], from_format=other, to_format="itk", **images
    )
    found = _voxel_matrix(read_affines(back, "itk")[0], moving, reference)
    assert _worst_offset(found, voxels) < 1e-3


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("before, after", PAIRS)
def test_affines_of_the_random_chains(before, after, invert, tmp_path):
    """Against the same affine written for the other tool, which read it right."""
    count = 0
    for seed in SEEDS:
        for number, step in enumerate(_random_chain(seed)):
            if step.kind not in ("affine", "motion"):
                continue
            count += 1
            folders = [tmp_path / f"{seed} {number} {name}" for name in "ab"]
            for folder in folders:
                folder.mkdir()
            step.invert = False
            (names,) = _write_chain([step], before, folders[0])
            step.invert = invert
            (expected,) = _write_chain([step], after, folders[1])
            outputs = [folders[0] / f"out{t}{SUFFIX[after]}" for t in range(len(names))]
            result = convert_affine(
                input=[folders[0] / name for name in names],
                output=outputs,
                from_format=before,
                to_format=after,
                source=step.start,
                reference=step.end,
                invert=invert,
            )
            assert result.output == [path.resolve() for path in outputs]
            for path, name in zip(outputs, expected, strict=True):
                if after == "ants":
                    a, b = (
                        read_affines(p, "ants")[0] for p in (path, folders[1] / name)
                    )
                else:
                    a, b = _rows(path), _rows(folders[1] / name)
                assert _worst_offset(a, b, (200, 200, 200)) < 1e-6
    assert count > 40


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("storage, tilt", [("LPS", "flat"), ("PIL", "oblique")])
@pytest.mark.parametrize("before, after", PAIRS)
def test_tool_applies_a_converted_affine(
    before, after, storage, tilt, invert, needs, tmp_path
):
    needs(PROGRAMS[after])
    moving, reference = _grids(storage, tilt)
    pull = _rigid((9, -14, 11), (3.0, -4.0, 5.0)) @ np.diag([1.04, 0.97, 1.02, 1])
    path = tmp_path / f"in{SUFFIX[before]}"
    _write_affine(pull, before, moving, reference, path)
    images = (reference, moving) if invert else (moving, reference)
    matrix = np.linalg.inv(pull) if invert else pull
    for suffix in (".txt", ".mat") if after == "ants" else (SUFFIX[after],):
        convert_affine(
            input=[path],
            output=[tmp_path / f"out{suffix}"],
            from_format=before,
            to_format=after,
            source=moving,
            reference=reference,
            invert=invert,
        )
        measured = _tool_voxel_matrix(after, f"out{suffix}", *images, tmp_path)
        found = _voxel_matrix(matrix, *images)
        assert _worst_offset(measured, found, images[1].shape) < 1e-3


@pytest.mark.parametrize("kind", ITK_TRANSFORMS)
def test_every_itk_transform_type_converts(kind, tmp_path):
    moving, reference = _grids("PIL", "oblique")
    path = _write(kind, tmp_path)
    for after in FORMATS:
        out = tmp_path / f"out{SUFFIX[after]}"
        convert_affine(
            input=[path],
            output=[out],
            from_format="itk",
            to_format=after,
            source=moving,
            reference=reference,
        )
        assert_allclose(
            read_affines(out, after, moving, reference),
            read_affines(path, "itk"),
            atol=1e-9,
        )


@pytest.mark.parametrize(
    "name, before, frames",
    [
        ("3dvolreg.aff12.1D", "afni", range(4)),
        ("mcflirt.mat", "fsl", range(4)),
        ("flirt.mat", "fsl", [2]),
        ("ants_0GenericAffine.mat", "ants", [2]),
    ],
)
@pytest.mark.parametrize("after", [*FORMATS, "itk"])
def test_real_files_keep_the_known_motion(name, before, frames, after, tmp_path):
    """Files the tools wrote, with all frames in one output."""
    out = tmp_path / {"afni": "m.aff12.1D", "fsl": "m.mat"}.get(after, "m.txt")
    convert_affine(
        input=[DATA / name],
        output=[out],
        from_format=before,
        to_format=after,
        source=REGISTERED,
        reference=REGISTERED,
    )
    assert out.is_dir() == (after == "fsl" and len(frames) > 1)
    matrices = read_affines(out, after, REGISTERED, REGISTERED)
    assert len(matrices) == len(frames)
    for matrix, frame in zip(matrices, frames, strict=True):
        assert _registration_error(matrix, frame) < 0.3
    # nothing is lost
    original = read_affines(DATA / name, before, REGISTERED, REGISTERED)
    assert_allclose(matrices, original, atol=1e-9)


def _shifting_series() -> tuple[nib.Nifti1Image, np.ndarray]:
    """A series of an x ramp, and motion with another shift in each frame."""
    grid = _grids("LPS", "flat")[0]
    ramp = np.indices(grid.shape)[0].astype(np.float32)
    series = nib.Nifti1Image(ramp[..., None].repeat(12, axis=-1), grid.affine)
    series.set_qform(grid.affine, 1)
    series.set_sform(grid.affine, 1)
    pulls = np.tile(np.eye(4), (12, 1, 1))
    pulls[:, 0, 3] = 0.4 * np.arange(12)
    return series, pulls


@pytest.mark.parametrize("after", ["afni", "fsl"])
def test_tool_applies_a_converted_series_in_order(after, needs, tmp_path):
    """More than ten frames, so that sorting by name would show."""
    needs({"afni": "3dAllineate", "fsl": "applyxfm4D"}[after])
    series, pulls = _shifting_series()
    series.to_filename(tmp_path / "in.nii")
    out = tmp_path / {"afni": "m.aff12.1D", "fsl": "m.mat"}[after]
    write_affines(tmp_path / "m.txt", pulls, "ants")
    convert_affine(
        input=[tmp_path / "m.txt"],
        output=[out],
        from_format="ants",
        to_format=after,
        source=series,
    )
    nib.Nifti1Image(
        np.asarray(series.dataobj)[..., 0], series.affine, None
    ).to_filename(tmp_path / "ref.nii")
    command = {
        "afni": "3dAllineate -source in.nii -master ref.nii -final linear -float "
        "-1Dmatrix_apply m.aff12.1D -prefix out.nii",
        "fsl": "applyxfm4D in.nii ref.nii out.nii m.mat -fourdigit",
    }[after]
    _run(command, tmp_path)
    img = nib.Nifti1Image.from_filename(tmp_path / "out.nii")
    middle = np.asarray(img.get_fdata())[13, 14, 15]
    # LPS mm along x to voxels of 2 mm: stored right to left
    assert_allclose(middle, 13 + pulls[:, 0, 3] / 2, atol=0.02)


@pytest.mark.parametrize("after", FORMATS)
def test_apply_warp_takes_a_converted_series(after, tmp_path):
    series, pulls = _shifting_series()
    write_affines(tmp_path / "m.txt", pulls, "ants")
    out = tmp_path / {"afni": "m.1D", "fsl": "m.mat", "ants": "all.txt"}[after]
    convert_affine(
        input=[tmp_path / "m.txt"],
        output=[out],
        from_format="ants",
        to_format=after,
        source=series,
    )
    results = []
    for path, fmt in ((tmp_path / "m.txt", "ants"), (out, after)):
        result = apply_warp(
            input=series,
            steps=[TransformStep("affine", path, format=fmt)],
            output=tmp_path / "out.nii",
            interpolation="linear",
        )
        img = nib.Nifti1Image.from_filename(result.output)
        results.append(np.array(img.get_fdata()))
    assert_allclose(results[1], results[0], atol=1e-4)
    assert_allclose(results[0][13, 14, 15], 13 + pulls[:, 0, 3] / 2, atol=1e-4)


@pytest.mark.parametrize("fmt", [*FORMATS, "itk"])
def test_one_file_per_frame(fmt, tmp_path):
    images = _grids("PIL", "oblique")
    matrices = np.stack([_rigid((t, -t, 2 * t), (t, 1, 2)) for t in range(3)])
    suffix = SUFFIX.get(fmt, ".mat")
    paths = [tmp_path / f"{t}{suffix}" for t in range(3)]
    assert write_affines(paths, matrices, fmt, *images) == paths
    assert_allclose(read_affines(paths, fmt, *images), matrices, atol=1e-9)
    assert_allclose(read_affines(paths[1], fmt, *images)[0], matrices[1], atol=1e-9)


def test_input_can_be_replaced(tmp_path):
    images = _grids("PIL", "oblique")
    path = tmp_path / "m.mat"
    write_affines(path, MATRIX[None], "fsl", *images)
    options: dict[str, Any] = {"source": images[0], "reference": images[1]}
    for before, after in (("fsl", "ants"), ("ants", "fsl")):
        convert_affine(
            input=[path], output=[path], from_format=before, to_format=after, **options
        )
    assert_allclose(read_affines(path, "fsl", *images)[0], MATRIX, atol=1e-9)


def test_a_folder_of_a_longer_series_is_refused(tmp_path):
    """Its last matrices would be read as frames of the new one."""
    img = _grids("LPS", "flat")[0]
    folder = tmp_path / "m.mat"
    series = np.tile(np.eye(4), (5, 1, 1))
    for _ in range(2):  # the same length is replaced
        write_affines(folder, series, "fsl", img, img)
    with pytest.raises(ValueError, match="other matrices in it, such as MAT_0003"):
        write_affines(folder, series[:3], "fsl", img, img)
    assert len(read_affines(folder, "fsl", img, img)) == 5
    with pytest.raises(ValueError, match="is a folder"):
        write_affines(folder, series[:1], "fsl", img, img)
    (tmp_path / "file").touch()
    with pytest.raises(ValueError, match="is a file"):
        write_affines(tmp_path / "file", series, "fsl", img, img)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"format": "spm"}, "'spm' not recognized"),
        ({"matrices": np.eye(4)}, r"shape \(N, 4, 4\)"),
        ({"matrices": np.zeros((0, 4, 4))}, r"shape \(N, 4, 4\)"),
        ({"matrices": np.zeros((1, 4, 4))}, "last row"),
        ({"matrices": np.diag([1.0, 0, 1, 1])[None]}, "singular"),
        ({"matrices": np.diag([1.0, np.nan, 1, 1])[None]}, "not finite"),
        ({"path": ["a.1D", "b.1D"]}, r"2 output path\(s\) for 1 transform"),
        (
            {"path": ["a.1D", "./a.1D"], "matrices": np.stack([np.eye(4)] * 2)},
            "a.1D is given more than once",
        ),
        ({"reference": None}, "both the moving and the reference"),
        ({"path": "m.mat"}, "must end in .1D"),
        ({"path": "m.h5", "format": "ants"}, "must end in .txt or .tfm or .mat"),
        (
            {"path": "m.mat", "format": "ants", "matrices": np.stack([np.eye(4)] * 2)},
            "holds one transform",
        ),
    ],
)
def test_what_cannot_be_written(change, message, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    img = _grids("LPS", "flat")[0]
    arguments: dict[str, Any] = {
        "path": "m.1D",
        "matrices": np.eye(4)[None],
        "format": "afni",
        "moving": img,
        "reference": img,
    }
    write_affines(**arguments)
    Path("m.1D").unlink()
    with pytest.raises(ValueError, match=message):
        write_affines(**{**arguments, **change})
    assert not list(tmp_path.iterdir())


def test_affine_command_line(tmp_path, monkeypatch, capsys, caplog):
    series, pulls = _shifting_series()
    monkeypatch.chdir(tmp_path)
    series.to_filename("bold.nii")
    for name, img in zip(("mov.nii", "ref.nii"), _grids("PIL", "oblique"), strict=True):
        img.to_filename(name)
    write_affines("motion.txt", pulls, "ants")

    def run(words: str) -> None:
        monkeypatch.setattr("sys.argv", ["wk-convert-affine", *words.split()])
        affine_main()

    # the reference is the source for a series, but not for a single affine
    run(
        "--input motion.txt --from-format ants --to-format fsl --output m.mat "
        "--source bold.nii"
    )
    assert_allclose(read_affines("m.mat", "fsl", series, series), pulls, atol=1e-9)
    single = "--input m.mat/MAT_0001 --from-format fsl --to-format afni --output a.1D"
    for words, message in (
        (single, "give --source"),
        (f"{single} --source mov.nii", "give --reference"),
        (f"{single} --reference ref.nii", "give --source"),
        (
            "--input a.mat --from-format spm --to-format fsl --output b",
            "invalid choice",
        ),
        (f"{single} b.1D --source mov.nii --reference ref.nii", "2 output path"),
    ):
        with pytest.raises(SystemExit) as error:
            run(words)
        assert error.value.code == 2
        assert message in capsys.readouterr().err
    assert not Path("a.1D").exists()

    run(
        "--input m.mat --from-format fsl --to-format ants --output i.txt --invert "
        "--source bold.nii"
    )
    assert "give an output path for each" in caplog.text
    assert_allclose(read_affines("i.txt", "itk"), np.linalg.inv(pulls), atol=1e-9)
    # ANTs files need no images
    run("--input i.txt --from-format itk --to-format ants --output same.txt")
    assert_array_equal(read_affines("same.txt", "itk"), read_affines("i.txt", "itk"))


# ---------------------------------------------------------------------------
# warps between two grids
# ---------------------------------------------------------------------------


def _vectors(path: Path) -> np.ndarray:
    img = nib.Nifti1Image.from_filename(path)
    assert img.get_data_dtype() == np.float32
    return np.asarray(img.get_fdata())


def _field_steps() -> list[tuple[str, Step]]:
    return [
        (f"{seed} {number}", step)
        for seed in SEEDS
        for number, step in enumerate(_random_chain(seed))
        if step.kind in ("field", "map")
    ]


def _expected(step: Step, fmt: str, folder: Path) -> list[np.ndarray]:
    """The step's fields as a tool must have them, one per frame."""
    if fmt == "itk":  # warpkit's own: displacements in RAS mm
        return [truth * [-1, -1, 1] for truth in step.truth]
    folder.mkdir()
    (names,) = _write_chain([step], fmt, folder)
    return [_vectors(folder / name).reshape(*step.end.shape, 3) for name in names]


@pytest.mark.parametrize(
    "before, after", list(itertools.permutations((*FORMATS, "itk"), 2))
)
def test_warps_of_the_random_chains(before, after, tmp_path):
    """Against the same warp written for the other tool, which read it right."""
    seen = set()
    for label, step in _field_steps():
        folder = tmp_path / label
        folder.mkdir()
        n_frames = len(step.truth)
        fields = [
            nib.Nifti1Image(data.astype(np.float32), step.end.affine, step.end.header)
            for data in _expected(step, before, folder / "in")
        ]
        outputs = [folder / f"{t}.nii" for t in range(n_frames)]
        options: dict[str, Any] = {
            "from_type": "field",
            "from_format": before,
            "to_format": after,
            "source": step.start,
        }
        convert_warp(input=fields, output=outputs, **options)
        expected = _expected(step, after, folder / "out")
        for path, data in zip(outputs, expected, strict=True):
            assert _vectors(path).shape[3:] == (
                (1, 3) if after in ("ants", "afni") else (3,)
            )
            found = _vectors(path).reshape(data.shape)
            assert_allclose(found, data, atol=1e-3)
        if n_frames > 1:
            convert_warp(input=fields, output=[folder / "all.nii"], **options)
            found = _vectors(folder / "all.nii")
            assert_allclose(np.moveaxis(found, 3, 0), expected, atol=1e-3)
        seen.add((step.kind, n_frames))
    assert seen == {("field", 1), ("field", FRAMES), ("map", 1), ("map", FRAMES)}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("before, after", PAIRS)
def test_tool_applies_a_converted_warp(before, after, seed, needs, tmp_path):
    needs(
        {"afni": "3dNwarpApply", "fsl": "applywarp", "ants": "antsApplyTransforms"}[
            after
        ]
    )
    rng = np.random.RandomState(seed)
    start, end = _random_grid(rng, 100), _random_grid(rng, 100)
    step = Step("field", start, end, [_random_field(rng, end) for _ in range(FRAMES)])
    (tmp_path / before).mkdir()
    ((*names,),) = _write_chain([step], before, tmp_path / before)
    (tmp_path / after).mkdir()
    end.to_filename(tmp_path / after / "grid0.nii")
    converted = [f"{t}converted.nii" for t in range(FRAMES)]
    convert_warp(
        input=[tmp_path / before / name for name in names],
        output=[tmp_path / after / name for name in converted],
        from_type="field",
        from_format=before,
        to_format=after,
        source=start,
    )
    points = _tool_points([step], after, tmp_path / after, [converted])
    expected, good = _all_frames([step], MARGIN[after])
    assert good.sum() > 2000
    assert np.abs(points - expected)[good].max() < TOLERANCE[after]


@pytest.mark.parametrize("fmt", FORMATS)
def test_field_from_itk_undoes_field_to_itk(fmt):
    rng = np.random.RandomState(0)
    for _ in range(10):
        start, end = _random_grid(rng, 60), _random_grid(rng, 60)
        for moving in (start, end):
            data = _random_field(rng, end)
            field = nib.Nifti1Image(data, end.affine, end.header)
            back = field_from_itk(field_to_itk(field, fmt, moving), fmt, moving)
            assert_allclose(back.get_fdata().reshape(data.shape), data, atol=1e-9)


@pytest.mark.parametrize("fmt", [*FORMATS, "itk"])
def test_maps_and_fields_with_a_source_on_another_grid(fmt, tmp_path):
    """A map leads to its own grid; here the field made of it, to another image's."""
    rng = np.random.RandomState(3)
    grid, other = _random_grid(rng, 60), _random_grid(rng, 60)
    data = rng.uniform(-5, 5, (*grid.shape, 2)).astype(np.float32)
    maps = nib.Nifti1Image(data, grid.affine, grid.header)
    fields = [tmp_path / f"{t}.nii" for t in range(2)]
    convert_warp(
        input=[maps],
        output=fields,
        from_type="map",
        to_type="field",
        to_format=fmt,
        axis="j",
        source=other,
    )
    convert_warp(
        input=[maps],
        output=[tmp_path / "itk.nii"],
        from_type="map",
        to_type="field",
        axis="j",
        frame=1,
    )
    itk = field_to_itk(nib.Nifti1Image.from_filename(fields[1]), fmt, other)
    assert_allclose(np.asarray(itk.dataobj), _vectors(tmp_path / "itk.nii"), atol=1e-4)
    convert_warp(
        input=fields,
        output=[tmp_path / "maps.nii"],
        from_type="field",
        from_format=fmt,
        to_type="map",
        axis="j",
        source=other,
    )
    assert_allclose(_vectors(tmp_path / "maps.nii"), data, atol=1e-4)


@pytest.mark.parametrize("before, after", PAIRS)
def test_source_on_the_same_grid_changes_nothing(before, after, tmp_path):
    rng = np.random.RandomState(4)
    grid = _random_grid(rng, 60)
    field = nib.Nifti1Image(
        _random_field(rng, grid).astype(np.float32), grid.affine, grid.header
    )
    for name, source in (("a.nii", None), ("b.nii", grid)):
        convert_warp(
            input=[field],
            output=[tmp_path / name],
            from_type="field",
            from_format=before,
            to_format=after,
            source=source,
        )
    assert_allclose(
        _vectors(tmp_path / "a.nii"), _vectors(tmp_path / "b.nii"), atol=2e-6
    )


def test_warp_source_on_the_command_line(tmp_path, monkeypatch, capsys, caplog):
    rng = np.random.RandomState(5)
    start, end = _random_grid(rng, 60), _random_grid(rng, 60)
    step = Step("field", start, end, [_random_field(rng, end)])
    monkeypatch.chdir(tmp_path)
    start.to_filename("source.nii.gz")
    for fmt in ("ants", "fsl"):
        Path(fmt).mkdir()
        _write_chain([step], fmt, Path(fmt))
    maps = nib.Nifti1Image(np.zeros((*end.shape, 2), np.float32), end.affine)
    maps.to_filename("maps.nii")

    def run(words: str) -> None:
        monkeypatch.setattr("sys.argv", ["wk-convert-warp", *words.split()])
        warp_main()

    words = "--input ants/0field0.nii --from field --from-format ants --to-format fsl"
    with caplog.at_level(logging.WARNING):
        run(f"{words} --output out.nii.gz --source source.nii.gz")
        assert not caplog.records
        # without the source, it says what it assumes
        run(f"{words} --output wrong.nii.gz")
        assert "give that image as --source" in caplog.text
        caplog.clear()
        run(
            "--input maps.nii --from map --to field --to-format fsl --axis j "
            "--output maps_fsl.nii"
        )
        run(f"{words[:-3]}itk --output itk.nii")
        assert not caplog.records
    expected = _vectors(Path("fsl/0field0.nii"))
    assert_allclose(_vectors(Path("out.nii.gz")), expected, atol=1e-3)
    assert np.abs(_vectors(Path("wrong.nii.gz")) - expected).max() > 5

    for wrong, message in (
        (f"{words} --invert", "cannot be used with --invert if"),
        ("--input maps.nii --from map", "between maps"),
    ):
        with pytest.raises(SystemExit) as error:
            run(f"{wrong} --output bad.nii --source source.nii.gz")
        assert error.value.code == 2
        assert message in capsys.readouterr().err
    assert not Path("bad.nii").exists()


@pytest.mark.parametrize("which", ["source", "warp"])
def test_fsl_source_with_a_contradictory_header_is_refused(which, tmp_path):
    images = dict(zip(("source", "warp"), _grids("LPS", "flat"), strict=True))
    field = np.zeros((*images["warp"].shape, 3), dtype=np.float32)
    images["warp"] = nib.Nifti1Image(field, images["warp"].affine)
    img = images[which]
    img.set_sform(img.affine, 1)
    img.set_qform(np.asarray(img.affine) @ np.diag([-1, 1, 1, 1]), 1)
    with pytest.raises(ValueError, match="disagree about left and right"):
        convert_warp(
            input=[images["warp"]],
            output=[tmp_path / "out.nii"],
            from_type="field",
            from_format="ants",
            to_format="fsl",
            source=images["source"],
        )


# ---------------------------------------------------------------------------
# the commands themselves
# ---------------------------------------------------------------------------


def test_every_command_is_in_the_standalone_bundle_and_the_docs():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    commands = set(project["project"]["scripts"])
    assert "wk-convert-affine" in commands
    bundle = ROOT / "packaging" / "pyinstaller"
    assert {p.stem for p in (bundle / "launchers").glob("wk-*.py")} == commands
    for path in (
        bundle / "warpkit.spec",
        bundle / "build_bundle.py",
        bundle / "bundle_README.md",
        ROOT / "README.md",
        ROOT / "CLAUDE.md",
    ):
        text = path.read_text()
        assert [c for c in sorted(commands) if c not in text] == [], path
