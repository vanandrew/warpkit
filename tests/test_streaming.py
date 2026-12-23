"""``wk-apply-warp`` holds a few frames at a time, never the whole series."""

import tracemalloc
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Extension
from numpy.testing import assert_allclose, assert_array_equal

from warpkit.scripts import apply_warp as apply_warp_module
from warpkit.scripts._frame_writer import FrameWriter
from warpkit.scripts.apply_warp import apply_warp
from warpkit.utilities import displacement_map_to_field, resample_image

SHAPE = (12, 14, 10)
# LAS: not RAS, so every image is reoriented on the way through
AFFINE = np.diag([-2.0, 2.0, 3.0, 1.0])


def _load(path) -> nib.Nifti1Image:
    return nib.Nifti1Image.from_filename(path)


def _bold(frames, shape=SHAPE, dtype=np.int16) -> nib.Nifti1Image:
    data = np.random.default_rng(0).integers(0, 3000, (*shape, frames)).astype(dtype)
    img = nib.Nifti1Image(data, AFFINE)
    header = img.header
    header.set_zooms((2.0, 2.0, 3.0, 1.8))
    header.set_xyzt_units("mm", "sec")
    return img


def _maps(frames, shape=SHAPE) -> nib.Nifti1Image:
    data = np.random.default_rng(1).uniform(-3, 3, (*shape, frames))
    return nib.Nifti1Image(data.astype(np.float32), AFFINE)


def _apply(bold, transform, output, **kwargs):
    options: dict[str, Any] = {
        "transform_type": "map",
        "phase_encoding_axis": "j",
        **kwargs,
    }
    return apply_warp(input=bold, transform=transform, output=output, **options)


# ---------------------------------------------------------------------------
# FrameWriter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
@pytest.mark.parametrize("dtype", [np.float32, np.int16])
@pytest.mark.parametrize("byte_order", ["<", ">"])
def test_writer_makes_the_file_nibabel_would(byte_order, dtype, extension, tmp_path):
    source = _bold(4)
    header = source.header.as_byteswapped(byte_order)
    data = np.asarray(source.dataobj).astype(dtype)
    whole = nib.Nifti1Image(data, AFFINE, header)
    whole.set_data_dtype(dtype)
    whole.to_filename(tmp_path / f"whole{extension}")

    path = tmp_path / f"frames{extension}"
    with FrameWriter(path, data.shape, AFFINE, header, dtype) as writer:
        for i in range(data.shape[3]):
            writer.write(data[..., i])
    assert writer.path == path

    if extension == ".nii":
        assert path.read_bytes() == (tmp_path / "whole.nii").read_bytes()
    written, expected = _load(path), _load(tmp_path / f"whole{extension}")
    assert_array_equal(np.asarray(written.dataobj), np.asarray(expected.dataobj))
    assert written.header == expected.header


def test_writer_keeps_header_extensions(tmp_path):
    header = _bold(2).header.copy()
    header.extensions.append(Nifti1Extension("comment", b"note" * 20))
    data = np.random.default_rng(0).random((*SHAPE, 2)).astype(np.float32)
    with FrameWriter(
        tmp_path / "x.nii", data.shape, AFFINE, header, np.float32
    ) as writer:
        writer.write(data[..., 0])
        writer.write(data[..., 1])
    out = _load(tmp_path / "x.nii")
    assert_array_equal(np.asarray(out.dataobj), data)
    assert len(out.header.extensions) == 1


@pytest.mark.parametrize("problem", ["error", "missing", "extra", "shape"])
def test_failed_write_leaves_the_existing_output_alone(problem, tmp_path):
    path = tmp_path / "out.nii"
    path.write_bytes(b"previous result")
    frame = np.zeros(SHAPE, np.float32)
    header = _bold(2).header
    with (
        pytest.raises((ValueError, KeyboardInterrupt)),
        FrameWriter(path, (*SHAPE, 2), AFFINE, header, np.float32) as writer,
    ):
        writer.write(frame)
        if problem == "error":
            raise KeyboardInterrupt
        if problem == "shape":
            writer.write(frame[1:])
        if problem == "extra":
            writer.write(frame)
            writer.write(frame)
    assert path.read_bytes() == b"previous result"
    assert [p.name for p in tmp_path.iterdir()] == ["out.nii"]


def _writer(path) -> FrameWriter:
    header = nib.Nifti1Image(np.zeros(SHAPE), AFFINE).header
    return FrameWriter(path, SHAPE, AFFINE, header, np.float32)


def test_overlapping_writers_do_not_mix(tmp_path):
    """The last to finish wins, with a complete file."""
    path = tmp_path / "out.nii"
    with _writer(path) as first:
        with _writer(path) as second:
            first.write(np.full(SHAPE, 1.0))
            second.write(np.full(SHAPE, 2.0))
        assert_array_equal(np.asanyarray(_load(path).dataobj), 2)
    assert_array_equal(np.asanyarray(_load(path).dataobj), 1)
    assert [p.name for p in tmp_path.iterdir()] == ["out.nii"]


def test_writer_does_not_follow_a_link_at_its_temporary_name(tmp_path, monkeypatch):
    monkeypatch.setattr("secrets.token_hex", lambda _n: "known")
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (tmp_path / ".tmp-known-out.nii").symlink_to(victim)
    with pytest.raises(FileExistsError), _writer(tmp_path / "out.nii"):
        pass
    assert victim.read_text() == "keep"


def test_output_has_the_usual_permissions(tmp_path):
    (tmp_path / "plain").touch()
    with _writer(tmp_path / "out.nii") as writer:
        writer.write(np.zeros(SHAPE))
    modes = {(tmp_path / name).stat().st_mode for name in ("plain", "out.nii")}
    assert len(modes) == 1


def test_output_name_is_completed_and_reported(tmp_path):
    result = _apply(_bold(2), [_maps(2)], tmp_path / "corrected")
    assert result.output == (tmp_path / "corrected.nii").resolve()
    assert result.output.exists()


# ---------------------------------------------------------------------------
# apply_warp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
@pytest.mark.parametrize("transform", ["map", "field", "files"])
def test_each_frame_gets_its_own_transform(transform, extension, tmp_path):
    bold, maps = _bold(5), _maps(5)
    bold.to_filename(tmp_path / f"bold{extension}")
    fields = [displacement_map_to_field(maps, axis="j", frame=i) for i in range(5)]
    kwargs = {}
    if transform == "map":
        maps.to_filename(tmp_path / f"maps{extension}")
        paths = [tmp_path / f"maps{extension}"]
    else:
        kwargs = {"transform_type": "field", "phase_encoding_axis": None}
        if transform == "field":
            paths = [tmp_path / f"field{extension}"]
            data = np.stack([f.get_fdata() for f in fields], axis=3)
            nib.Nifti1Image(data, AFFINE).to_filename(paths[0])
        else:
            paths = [tmp_path / f"field{i}{extension}" for i in range(5)]
            for field, path in zip(fields, paths, strict=True):
                field.to_filename(path)
    _apply(tmp_path / f"bold{extension}", paths, tmp_path / f"o{extension}", **kwargs)

    out = _load(tmp_path / f"o{extension}").get_fdata()
    for i in range(5):
        frame = nib.Nifti1Image(np.asarray(bold.dataobj)[..., i], AFFINE)
        expected = resample_image(frame, frame, fields[i]).get_fdata()
        assert_allclose(out[..., i], expected, atol=2e-3)


@pytest.mark.parametrize("reference_type", [np.uint8, np.int16, np.float64])
@pytest.mark.parametrize("frames", [None, 2])
def test_output_is_float32_whatever_the_reference(frames, reference_type, tmp_path):
    """An 8-bit mask as the reference must not leave the output with 256 levels."""
    bold = _bold(2) if frames else nib.Nifti1Image(_bold(1).get_fdata()[..., 0], AFFINE)
    reference = nib.Nifti1Image(np.ones(SHAPE, reference_type), AFFINE)
    zero = nib.Nifti1Image(np.zeros(SHAPE, np.float32), AFFINE)
    _apply(bold, [zero], tmp_path / "out.nii", reference=reference)
    out = _load(tmp_path / "out.nii")
    assert out.get_data_dtype() == np.float32
    assert_allclose(out.get_fdata(), bold.get_fdata(), atol=1e-3)


def test_resample_image_does_not_inherit_a_coarse_type():
    image = nib.Nifti1Image(np.random.default_rng(0).random(SHAPE), AFFINE)
    reference = nib.Nifti1Image(np.ones(SHAPE, np.uint8), AFFINE)
    field = nib.Nifti1Image(np.zeros((*SHAPE, 3)), AFFINE)
    out = resample_image(reference, image, field)
    assert out.get_data_dtype() == np.float32


@pytest.mark.parametrize("with_reference", [False, True])
def test_repetition_time_is_kept(with_reference, tmp_path):
    reference = nib.Nifti1Image(np.ones(SHAPE, np.float32), AFFINE)
    _apply(
        _bold(3),
        [_maps(3)],
        tmp_path / "out.nii",
        reference=reference if with_reference else None,
    )
    header = _load(tmp_path / "out.nii").header
    assert_allclose(header.get_zooms(), (2.0, 2.0, 3.0, 1.8))
    assert header.get_xyzt_units()[1] == "sec"


def test_series_of_one_frame(tmp_path):
    _apply(_bold(1), [_maps(1)], tmp_path / "out.nii")
    assert _load(tmp_path / "out.nii").shape == (*SHAPE, 1)


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
def test_output_can_replace_the_input(extension, tmp_path):
    path = tmp_path / f"bold{extension}"
    _bold(4).to_filename(path)
    _maps(4).to_filename(tmp_path / "maps.nii")
    _apply(path, [tmp_path / "maps.nii"], tmp_path / "separate.nii")
    _apply(path, [tmp_path / "maps.nii"], path)
    assert_array_equal(
        _load(path).get_fdata(), _load(tmp_path / "separate.nii").get_fdata()
    )


def test_interrupted_run_leaves_no_output(monkeypatch, tmp_path):
    calls = []

    def fail_on_third(*args):
        calls.append(None)
        if len(calls) == 3:
            raise RuntimeError("stop")
        return resample_frame(*args)

    resample_frame = apply_warp_module._resample_frame
    monkeypatch.setattr(apply_warp_module, "_resample_frame", fail_on_third)
    with pytest.raises(RuntimeError, match="stop"):
        _apply(_bold(5), [_maps(5)], tmp_path / "out.nii")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
@pytest.mark.parametrize("transform", ["map", "field", "files"])
@pytest.mark.parametrize(
    ("n_cpus", "lengths", "allowed"),
    # At most two frames per CPU are held, so both series must be longer than that.
    # How far the threads overlap varies, so several CPUs need a longer series to
    # tell growth from chance.
    [(1, (4, 24), 2), (3, (12, 132), 20)],
)
def test_memory_does_not_grow_with_the_series(
    n_cpus, lengths, allowed, transform, extension, tmp_path
):
    shape = (32, 32, 20)
    frame_bytes = int(np.prod(shape)) * 8
    peaks = []
    for frames in lengths:
        folder = tmp_path / str(frames)
        folder.mkdir()
        # scaled integers, as MEDIC's maps are: they cannot be memory-mapped
        bold, maps = _bold(frames, shape), _maps(frames, shape)
        maps.set_data_dtype(np.int16)
        bold.to_filename(folder / f"bold{extension}")
        kwargs = {}
        if transform == "map":
            paths = [folder / f"maps{extension}"]
            maps.to_filename(paths[0])
        else:
            kwargs = {"transform_type": "field", "phase_encoding_axis": None}
            data = np.zeros((*shape, frames, 3), np.float32)
            data[..., 1] = maps.get_fdata()
            if transform == "field":
                paths = [folder / f"field{extension}"]
                nib.Nifti1Image(data, AFFINE).to_filename(paths[0])
            else:
                paths = [folder / f"field{i}{extension}" for i in range(frames)]
                for i, path in enumerate(paths):
                    nib.Nifti1Image(data[..., i, :], AFFINE).to_filename(path)
            del data
        del bold, maps
        tracemalloc.start()
        _apply(
            folder / f"bold{extension}",
            paths,
            folder / "out.nii",
            interpolation="linear",
            n_cpus=n_cpus,
            **kwargs,
        )
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    # holding the extra frames of anything, even in float32, would exceed this
    assert peaks[1] - peaks[0] < allowed * frame_bytes
