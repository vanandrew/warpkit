"""Image interpolation modes of the resampler, checked against scipy and, for
Lanczos, a plain numpy sum."""

import sys
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from nibabel.affines import apply_affine
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import map_coordinates

from warpkit import _core
from warpkit.concurrency import cpu_limit
from warpkit.scripts._transform_chain import TransformStep
from warpkit.scripts.apply_warp import apply_warp
from warpkit.scripts.apply_warp import main as apply_warp_main
from warpkit.utilities import (
    INTERPOLATIONS,
    displacement_map_to_field,
    resample_image,
)

SHAPE = (14, 11, 9)

# scipy's equivalent of each mode: spline order and boundary handling
SCIPY: dict[str, dict[str, Any]] = {
    "nearest": {"order": 0, "mode": "nearest"},
    "linear": {"order": 1, "mode": "nearest"},
    "cubic": {"order": 3, "mode": "mirror"},
}

LABELS = np.array([0, 1, 2, 17, 1035, 2035])


def _tilted_affine(zooms, origin) -> np.ndarray:
    c, s = np.cos(0.3), np.sin(0.3)
    affine = np.eye(4)
    affine[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag(zooms)
    affine[:3, 3] = origin
    return affine


def _field(shape, affine, scale=4.0, seed=1) -> nib.Nifti1Image:
    data = np.random.default_rng(seed).uniform(-scale, scale, (*shape, 3))
    return nib.Nifti1Image(data, affine)


def _source_index(image_affine, out_affine, field) -> np.ndarray:
    """Continuous input index each output voxel samples, shape (3, x, y, z)."""
    index = np.moveaxis(np.indices(field.shape[:3]), 0, -1)
    points = apply_affine(out_affine, index) + field.get_fdata()
    source = apply_affine(np.linalg.inv(image_affine), points)
    return np.moveaxis(source, -1, 0)


def _lanczos(image, source) -> np.ndarray:
    """Lanczos-windowed sinc, radius 5, at the points `source` (3, n), with zeros
    around the image."""
    weights = []
    for size, x in zip(image.shape, source, strict=True):
        base = np.floor(x)[:, None]
        voxel = np.arange(size)
        distance = x[:, None] - voxel
        used = (voxel >= base - 4) & (voxel <= base + 5)
        weights.append(np.where(used, np.sinc(distance) * np.sinc(distance / 5), 0))
    return np.einsum("ijk,ni,nj,nk->n", image, *weights, optimize=True)


def _load(path) -> nib.Nifti1Image:
    return nib.Nifti1Image.from_filename(path)


@pytest.mark.parametrize("mode", INTERPOLATIONS)
@pytest.mark.parametrize("shape", [SHAPE, (14, 11, 1), (2, 3, 9)])
def test_matches_reference_across_grids(mode, shape):
    """Different input and output grids, both tilted, with points inside, in the
    outer half voxel and outside the input."""
    in_affine = _tilted_affine((2.0, 2.5, 3.0), (3.0, -4.0, 5.0))
    out_affine = _tilted_affine((2.2, 2.1, 2.6), (1.0, -5.0, 4.0))
    image = np.random.default_rng(0).standard_normal(shape) * 100
    reference = nib.Nifti1Image(np.zeros((13, 12, 10), np.float32), out_affine)
    field = _field(reference.shape, out_affine)
    out = resample_image(
        reference, nib.Nifti1Image(image, in_affine), field, mode
    ).get_fdata()

    source = _source_index(in_affine, out_affine, field)
    size = np.array(shape).reshape(3, 1, 1, 1)
    inside = ((source >= -0.5) & (source < size - 0.5)).all(axis=0)
    beyond_centers = ((source < 0) | (source > size - 1)).any(axis=0)
    assert inside.any() and (~inside).any() and (inside & beyond_centers).any()
    if mode == "lanczos":
        expected = _lanczos(image, source[:, inside])
    else:
        expected = map_coordinates(image, source[:, inside], **SCIPY[mode])
    assert_allclose(out[inside], expected, atol=1e-9)
    assert_array_equal(out[~inside], 0)


@pytest.mark.parametrize("mode", INTERPOLATIONS)
def test_identity_and_whole_voxel_shift_return_the_input(mode):
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    image = nib.Nifti1Image(np.random.default_rng(0).random(SHAPE), affine)
    field = np.zeros((*SHAPE, 3))
    same = resample_image(image, image, nib.Nifti1Image(field, affine), mode)
    assert_allclose(same.get_fdata(), image.get_fdata(), atol=1e-14)
    field[..., 0] = 4.0  # two voxels
    shifted = resample_image(image, image, nib.Nifti1Image(field, affine), mode)
    assert_allclose(shifted.get_fdata()[:-2], image.get_fdata()[2:], atol=1e-14)
    assert_array_equal(shifted.get_fdata()[-2:], 0)


@pytest.mark.parametrize(
    "offset",
    # -1e-17 is so close to voxel 0 that its distance from voxel -1 rounds to 1
    [-1e-17, -1e-300, 1e-300, 1e-160, 1e-100, 1e-14, 1e-6, 0.5, 1 - 1e-6, 1 - 1e-14],
)
def test_lanczos_next_to_a_voxel(offset):
    """Points at, or a rounding error away from, a voxel's centre."""
    image = np.random.default_rng(0).standard_normal(SHAPE)
    field = np.zeros((*SHAPE, 3))
    field[..., 1] = offset
    out = _core.resample(
        image, np.zeros(3), np.eye(3), np.ones(3), np.array(SHAPE, dtype=float),
        np.zeros(3), np.eye(3), np.ones(3), field,
        np.zeros(3), np.eye(3), np.ones(3),
    )  # fmt: skip
    source = np.indices(SHAPE).astype(float)
    source[1] += offset
    inside = source[1] < SHAPE[1] - 0.5
    assert_allclose(out[inside], _lanczos(image, source[:, inside]), atol=1e-13)
    assert_array_equal(out[~inside], 0)


@pytest.mark.parametrize("mode", INTERPOLATIONS)
def test_undisplaced_voxels_keep_their_value(mode):
    """To the last bit, on a tilted grid too, and whatever is next to them."""
    affine = _tilted_affine((2.0, 2.5, 3.0), (3.0, -4.0, 5.0))
    data = np.random.default_rng(0).standard_normal(SHAPE)
    data[5, 5, 5] = np.nan
    image = nib.Nifti1Image(data, affine)
    field = np.zeros((*SHAPE, 3))
    field[8:, ..., 1] = 1.0
    out = resample_image(image, image, nib.Nifti1Image(field, affine), mode)
    assert_array_equal(out.get_fdata()[:8], data[:8])


@pytest.mark.parametrize("mode", ["nearest", "linear"])
@pytest.mark.parametrize("shift", [0, 1])
def test_nan_reaches_only_points_that_use_it(mode, shift):
    affine = np.eye(4)
    data = np.ones(SHAPE)
    data[5, 5, 5] = np.nan
    image = nib.Nifti1Image(data, affine)
    field = np.zeros((*SHAPE, 3))
    field[..., 0] = shift
    out = resample_image(image, image, nib.Nifti1Image(field, affine), mode)
    expected = np.zeros(SHAPE, bool)
    expected[5 - shift, 5, 5] = True
    assert_array_equal(np.isnan(out.get_fdata()), expected)


def test_lanczos_is_the_default():
    affine = np.eye(4)
    image = nib.Nifti1Image(np.random.default_rng(0).random(SHAPE), affine)
    field = _field(SHAPE, affine, 0.4)
    default = resample_image(image, image, field).get_fdata()
    assert_array_equal(
        default, resample_image(image, image, field, "lanczos").get_fdata()
    )
    for mode in SCIPY:
        assert (
            np.abs(
                default - resample_image(image, image, field, mode).get_fdata()
            ).max()
            > 0.01
        )


def test_unknown_mode_is_rejected(tmp_path):
    image = nib.Nifti1Image(np.zeros(SHAPE, np.float32), np.eye(4))
    field = nib.Nifti1Image(np.zeros((*SHAPE, 3), np.float32), np.eye(4))
    with pytest.raises(ValueError, match="interpolation must be one of"):
        resample_image(image, image, field, "bogus")
    with pytest.raises(ValueError, match="interpolation must be one of"):
        apply_warp(
            input=image,
            transform=[field],
            output=tmp_path / "out.nii",
            transform_type="field",
            interpolation="bogus",
        )
    assert not (tmp_path / "out.nii").exists()


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
@pytest.mark.parametrize("kind", ["map", "field", "steps"])
def test_series_do_not_depend_on_thread_count(tmp_path, extension, kind):
    """Frames are resampled several at a time and written in order, each as
    resample_image gives it, on a grid that is not stored in RAS order."""
    rng = np.random.default_rng(0)
    shape, n_frames = (12, 10, 9), 23
    affine = _tilted_affine((2.0, 2.5, 3.0), (3.0, -4.0, 5.0)) @ np.diag([-1, 1, 1, 1])
    series = nib.Nifti1Image(
        rng.integers(-900, 900, (*shape, n_frames)).astype(np.int16), affine
    )
    maps = nib.Nifti1Image(
        rng.uniform(-4, 4, (*shape, n_frames)).astype(np.float32), affine
    )
    nib.save(series, tmp_path / f"in{extension}")
    nib.save(maps, tmp_path / f"map{extension}")
    # a file holds the affine in float32
    series, maps = (
        _load(tmp_path / f"in{extension}"),
        _load(tmp_path / f"map{extension}"),
    )
    affine = series.affine
    fields = [
        displacement_map_to_field(maps, axis="j", frame=t) for t in range(n_frames)
    ]
    stacked = np.stack([f.get_fdata() for f in fields], axis=3)
    nib.save(nib.Nifti1Image(stacked, affine), tmp_path / f"field{extension}")

    transform = tmp_path / f"{'field' if kind == 'field' else 'map'}{extension}"
    how: dict[str, Any] = {
        "map": {
            "transform": [transform],
            "transform_type": "map",
            "phase_encoding_axis": "j",
        },
        "field": {"transform": [transform], "transform_type": "field"},
        "steps": {"steps": [TransformStep("map", [transform], axis="j")]},
    }[kind]
    outputs = []
    for n_cpus in (1, 4):
        out = tmp_path / f"out{n_cpus}{extension}"
        apply_warp(input=tmp_path / f"in{extension}", output=out, n_cpus=n_cpus, **how)
        outputs.append(np.asarray(_load(out).dataobj))
    assert_array_equal(outputs[1], outputs[0])

    first = nib.Nifti1Image(np.asarray(series.dataobj)[..., 0], affine)
    for t in range(n_frames):
        frame = nib.Nifti1Image(np.asarray(series.dataobj)[..., t], affine)
        expected = resample_image(first, frame, fields[t]).get_fdata()
        assert_array_equal(outputs[0][..., t], expected.astype(np.float32))


def test_no_output_is_left_when_a_frame_cannot_be_read(tmp_path, monkeypatch):
    """The error comes from one of the threads."""
    series = nib.Nifti1Image(np.ones((6, 5, 4, 12), np.float32), np.eye(4))
    maps = nib.Nifti1Image(np.ones((6, 5, 4, 12), np.float32), np.eye(4))

    def fail(*_args) -> None:
        raise OSError("cannot read")

    monkeypatch.setattr("warpkit.scripts._transform_chain._map_to_vectors", fail)
    with pytest.raises(OSError, match="cannot read"):
        apply_warp(
            input=series,
            transform=[maps],
            output=tmp_path / "out.nii",
            transform_type="map",
            phase_encoding_axis="j",
            n_cpus=4,
        )
    assert list(tmp_path.iterdir()) == []


def test_results_do_not_depend_on_thread_count():
    rng = np.random.default_rng(0)
    shape = (21, 18, 15)
    g = (np.zeros(3), np.eye(3), np.ones(3))
    field = rng.uniform(-2, 2, (*shape, 3))
    args = (rng.random(shape), *g, np.array(shape, float), *g, field, *g)
    for mode in INTERPOLATIONS:
        results = []
        for n_cpus in (1, 3, 8):
            with cpu_limit(n_cpus):
                results.append(_core.resample(*args, mode))
        np.testing.assert_array_equal(results[1], results[0])
        np.testing.assert_array_equal(results[2], results[0])


def test_core_and_python_accept_the_same_modes():
    g = (np.zeros(3), np.eye(3), np.ones(3))
    for mode in INTERPOLATIONS:
        out = _core.resample(
            np.ones((3, 3, 3)), *g, np.full(3, 3.0), *g, np.zeros((3, 3, 3, 3)), *g,
            interpolation=mode,
        )  # fmt: skip
        assert_allclose(out, 1.0)


# ---------------------------------------------------------------------------
# labels, through the command
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frames", [None, 3])
@pytest.mark.parametrize("label_type", [np.uint8, np.int16, np.int32])
@pytest.mark.parametrize("reference_type", [np.uint8, np.float32])
def test_nearest_saves_labels_exactly(
    label_type, reference_type, frames, monkeypatch, tmp_path
):
    """The output takes its header from the reference, whose data type must not
    rescale the labels."""
    labels = LABELS[np.iinfo(label_type).max >= LABELS]
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = SHAPE if frames is None else (*SHAPE, frames)
    data = np.random.default_rng(0).choice(labels, shape).astype(label_type)
    nib.Nifti1Image(data, affine).to_filename(tmp_path / "labels.nii")
    nib.Nifti1Image(np.zeros(SHAPE, reference_type), affine).to_filename(
        tmp_path / "ref.nii"
    )
    field = np.zeros((*SHAPE, 3), np.float32)
    field[..., 1] = 2.6  # rounds to one voxel
    nib.Nifti1Image(field, affine).to_filename(tmp_path / "field.nii")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wk-apply-warp",
            "--input",
            "labels.nii",
            "--reference",
            "ref.nii",
            "--transform",
            "field.nii",
            "--transform-type",
            "field",
            "--interpolation",
            "nearest",
            "--output",
            "out.nii",
        ],
    )
    apply_warp_main()

    out = _load(tmp_path / "out.nii")
    assert out.get_data_dtype() == label_type
    values = np.asarray(out.dataobj)
    assert values.dtype == label_type  # no scale factor
    assert_array_equal(values[:, :-1], data[:, 1:])
    assert_array_equal(values[:, -1], 0)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_nearest_keeps_integers_too_large_for_float64(dtype, tmp_path):
    """Between 2**53 and 2**64, float64 cannot hold every integer."""
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    top = np.iinfo(dtype).max
    labels = np.array([0, 7, 2**53 + 1, 2**53 + 3, top - 1, top], dtype=dtype)
    if dtype is np.int64:
        labels = np.concatenate([labels, -labels])
    data = np.random.default_rng(0).choice(labels, SHAPE)
    nib.Nifti1Image(data, affine, dtype=dtype).to_filename(tmp_path / "labels.nii")
    field = np.zeros((*SHAPE, 3), np.float32)
    field[..., 1] = 2.0  # one voxel along y
    result = apply_warp(
        input=tmp_path / "labels.nii",
        transform=[nib.Nifti1Image(field, affine)],
        output=tmp_path / "out.nii",
        transform_type="field",
        interpolation="nearest",
    )
    out = np.asanyarray(_load(result.output).dataobj)
    assert out.dtype == dtype
    assert_array_equal(out[:, :-1], data[:, 1:])
    assert_array_equal(out[:, -1], 0)


def test_nearest_keeps_scaled_integers_as_real_values(tmp_path):
    """Integers with a scale factor are measurements, not labels."""
    affine = np.eye(4)
    image = nib.Nifti1Image(np.random.default_rng(0).random(SHAPE), affine)
    image.set_data_dtype(np.int16)
    image.to_filename(tmp_path / "scaled.nii")
    apply_warp(
        input=tmp_path / "scaled.nii",
        transform=[nib.Nifti1Image(np.zeros((*SHAPE, 3), np.float32), affine)],
        output=tmp_path / "out.nii",
        transform_type="field",
        interpolation="nearest",
    )
    assert_allclose(
        _load(tmp_path / "out.nii").get_fdata(), image.get_fdata(), atol=1e-4
    )


@pytest.mark.parametrize("mode", INTERPOLATIONS)
def test_command_applies_the_mode_to_every_frame(mode, monkeypatch, tmp_path):
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    frames = np.random.default_rng(0).random((*SHAPE, 3), np.float32)
    maps = np.random.default_rng(1).uniform(-1, 1, (*SHAPE, 3)).astype(np.float32)
    nib.Nifti1Image(frames, affine).to_filename(tmp_path / "in.nii")
    field = np.zeros((*SHAPE, 3, 3), np.float32)
    field[..., 1] = maps
    nib.Nifti1Image(field, affine).to_filename(tmp_path / "field.nii")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        "wk-apply-warp --input in.nii --transform field.nii --transform-type field "
        f"--interpolation {mode} --output out.nii".split(),
    )
    apply_warp_main()
    out = _load(tmp_path / "out.nii").get_fdata()
    for i in range(3):
        one = nib.Nifti1Image(frames[..., i], affine)
        expected = resample_image(
            one, one, nib.Nifti1Image(field[..., i, :], affine), mode
        )
        assert_allclose(out[..., i], expected.get_fdata(), atol=1e-6)
