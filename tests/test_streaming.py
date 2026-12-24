"""``wk-apply-warp`` holds a few frames at a time, never the whole series."""

import bz2
import gzip
import tracemalloc
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest
from indexed_gzip import IndexedGzipFile
from nibabel.nifti1 import Nifti1Extension
from nibabel.openers import ImageOpener, Opener
from numpy.testing import assert_allclose, assert_array_equal

from warpkit.scripts import apply_warp as apply_warp_module
from warpkit.scripts._frame_writer import FrameWriter
from warpkit.scripts._transform_chain import TransformStep
from warpkit.scripts.apply_warp import apply_warp
from warpkit.utilities import displacement_map_to_field, resample_image

SHAPE = (12, 14, 10)
# LAS: not RAS, so every image is reoriented on the way through
AFFINE = np.diag([-2.0, 2.0, 3.0, 1.0])


def _load(path) -> nib.Nifti1Image:
    return nib.Nifti1Image.from_filename(path)


def _bold(frames, shape=SHAPE, dtype: npt.DTypeLike = np.int16) -> nib.Nifti1Image:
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


@pytest.mark.parametrize("level", [1, 6])
@pytest.mark.parametrize("shape", [(5, 4, 3), (5, 4, 3, 1), (40, 30, 20, 7)])
def test_gzipped_file_is_one_valid_stream(shape, level, tmp_path, monkeypatch):
    """Frames compressed on other threads, in any order, are written in order."""
    monkeypatch.setattr(ImageOpener, "default_compresslevel", level)
    data = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    data[2:4] = 0
    header = nib.Nifti1Image(data, AFFINE).header
    frames = [data[..., i] for i in range(shape[3])] if len(shape) > 3 else [data]
    files = []
    for name in ("out.nii", "out.nii.gz"):
        with (
            FrameWriter(tmp_path / name, shape, AFFINE, header, np.float32) as writer,
            ThreadPoolExecutor(4) as pool,
        ):
            encoded = list(pool.map(writer.encode, frames[::-1]))[::-1]
            for i, frame in enumerate(encoded):
                # arrays can be mixed in
                writer.write(frames[i] if i == 1 else frame)
        files.append((tmp_path / name).read_bytes())
    plain, gzipped = files
    # a decompressor for a single stream checks the checksum and size at its end
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    assert stream.decompress(gzipped) == plain
    assert stream.eof
    assert stream.unused_data == b""
    assert gzip.decompress(gzipped) == plain
    loaded = _load(tmp_path / "out.nii.gz")
    for i in reversed(range(len(frames))):
        index = (..., i) if len(shape) > 3 else ...
        assert_array_equal(np.asarray(loaded.dataobj[index]), frames[i])


@pytest.mark.parametrize("n_cpus", [1, 4])
def test_compressed_output_holds_the_same_data(n_cpus, tmp_path):
    outputs = [tmp_path / "out.nii", tmp_path / "out.nii.gz", tmp_path / "out.nii.bz2"]
    for output in outputs:
        _apply(_bold(9), [_maps(9)], output, n_cpus=n_cpus)
    plain, gzipped, bzipped = (path.read_bytes() for path in outputs)
    assert gzip.decompress(gzipped) == plain
    assert bz2.decompress(bzipped) == plain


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
    (tmp_path / ".tmp-known.nii").symlink_to(victim)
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


@pytest.mark.parametrize("n_cpus", [1, 4])
@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
def test_several_images_are_as_if_resampled_one_by_one(extension, n_cpus, tmp_path):
    echoes = [_bold(9), _bold(9, dtype=np.float32), _bold(9)]
    echoes[1] = nib.Nifti1Image(np.asarray(echoes[1].dataobj) * 0.3, AFFINE)
    paths = [tmp_path / f"echo{e}{extension}" for e in range(3)]
    for echo, path in zip(echoes, paths, strict=True):
        echo.to_filename(path)
    _maps(9).to_filename(tmp_path / f"maps{extension}")
    maps = [tmp_path / f"maps{extension}"]

    outputs = [tmp_path / f"out{e}.nii" for e in range(3)]
    result = _apply(paths, maps, outputs, n_cpus=n_cpus)
    assert result.outputs == tuple(outputs)
    assert hash(result) == hash(type(result)(tuple(outputs)))
    assert result.output == outputs[0]
    for path, output in zip(paths, outputs, strict=True):
        alone = _apply(path, maps, tmp_path / "alone.nii", n_cpus=n_cpus)
        assert alone.outputs == (tmp_path / "alone.nii",)
        assert output.read_bytes() == alone.output.read_bytes()


def test_command_takes_several_images(tmp_path, monkeypatch):
    names = ["a.nii", "b.nii", "maps.nii", "out_a.nii", "out_b.nii"]
    a, b, maps, *outputs = [str(tmp_path / name) for name in names]
    _bold(3).to_filename(a)
    _bold(3, dtype=np.float32).to_filename(b)
    _maps(3).to_filename(maps)
    command = ["wk-apply-warp", "--input", a, b, "--output", *outputs]
    command += ["--transform", maps, "--transform-type", "map"]
    monkeypatch.setattr("sys.argv", [*command, "--phase-encoding-axis", "j"])
    apply_warp_module.main()
    for path, output in zip((a, b), outputs, strict=True):
        alone = _apply(path, [maps], tmp_path / "alone.nii").output
        assert _load(output).dataobj[:].tobytes() == _load(alone).dataobj[:].tobytes()


def test_several_images_go_through_a_chain(tmp_path):
    steps = [TransformStep("map", _maps(3), axis="j")]
    echoes = [_bold(3), _bold(3, dtype=np.float32)]
    outputs = [tmp_path / "a.nii", tmp_path / "b.nii"]
    apply_warp(input=echoes, steps=steps, output=outputs)
    for echo, output in zip(echoes, outputs, strict=True):
        alone = _apply(echo, [_maps(3)], tmp_path / "alone.nii").output
        assert output.read_bytes() == alone.read_bytes()


@pytest.mark.parametrize(
    ("second", "outputs", "message"),
    [
        (_bold(4), ["a.nii", "b.nii"], "same grid and number of frames"),
        (_bold(3, shape=(12, 14, 9)), ["a.nii", "b.nii"], "same grid and number"),
        (
            nib.Nifti1Image(np.asarray(_bold(3).dataobj), np.diag([2.0, 2, 3, 1])),
            ["a.nii", "b.nii"],
            "same grid and number of frames",
        ),
        (_bold(3), ["a.nii"], "one output per input"),
        (_bold(3), ["a.nii", "a.nii"], "more than once"),
    ],
)
def test_several_images_must_match(second, outputs, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        _apply([_bold(3), second], [_maps(3)], [tmp_path / name for name in outputs])
    assert not list(tmp_path.iterdir())


def _with_header(img, change) -> nib.Nifti1Image:
    """A copy of an image with another qform, voxel size or affine."""
    copy = nib.Nifti1Image(np.asarray(img.dataobj), img.affine, img.header)
    if change == "zooms":
        # nearer to the affine's than what FSL transforms are refused for
        copy.header.set_zooms((2.0018, 2.0, 3.0, 1.8))
    elif change == "nearly the same grid":
        shifted = AFFINE.copy()
        shifted[:3, 3] += 1e-3
        copy = nib.Nifti1Image(np.asarray(img.dataobj), shifted, img.header)
    return copy


@pytest.mark.parametrize("change", ["zooms", "nearly the same grid"])
@pytest.mark.parametrize("fmt", ["fsl", "itk"])
def test_images_with_different_headers_do_not_share_a_transform(fmt, change, tmp_path):
    """FSL's coordinates depend on the voxel size in the header."""
    first = _bold(3)
    second = _with_header(first, change)
    field_data = np.random.default_rng(2).normal(size=(*SHAPE, 3)).astype(np.float32)
    # on another grid, which is when the coordinates of both images matter
    field_affine = AFFINE.copy()
    field_affine[:3, 3] += 1
    steps = [
        TransformStep("map", _maps(3), axis="j"),
        TransformStep("field", nib.Nifti1Image(field_data, field_affine), format=fmt),
    ]
    options: dict[str, Any] = {"steps": steps, "reference": _bold(1).slicer[..., 0]}
    if fmt == "fsl":
        # only the field, which starts from the grid of the image itself
        del steps[0]

    outputs = [tmp_path / "a.nii", tmp_path / "b.nii"]
    apply_warp(input=[first, second], output=outputs, **options)
    for img, output in zip([first, second], outputs, strict=True):
        alone = apply_warp(input=img, output=tmp_path / "alone.nii", **options).output
        assert output.read_bytes() == alone.read_bytes()
    if fmt == "fsl" and change == "zooms":
        assert outputs[0].read_bytes() != outputs[1].read_bytes()
        second.header.set_zooms((2.2, 2.0, 3.0, 1.8))
        with pytest.raises(ValueError, match="voxel sizes"):
            apply_warp(input=[first, second], output=outputs, **options)


@pytest.mark.parametrize("transform_type", ["map", "field"])
def test_a_single_transform_is_read_once_for_all_images(
    transform_type, monkeypatch, tmp_path
):
    """Maps and ITK fields do not depend on the headers of the images."""
    first = _bold(3)
    images = [
        first,
        *(_with_header(first, c) for c in ("zooms", "nearly the same grid")),
    ]
    if transform_type == "map":
        transform = _maps(3)
    else:
        vectors = np.random.default_rng(3).normal(size=(*SHAPE, 3, 3))
        transform = nib.Nifti1Image(vectors.astype(np.float32), AFFINE)
    calls = []
    get_transforms = apply_warp_module.build_transform_getter

    def count(*args, **kwargs):
        calls.append(None)
        return get_transforms(*args, **kwargs)

    outputs = [tmp_path / f"{i}.nii" for i in range(3)]
    options: dict[str, Any] = {
        "transform": [transform],
        "transform_type": transform_type,
        "phase_encoding_axis": "j" if transform_type == "map" else None,
    }
    with monkeypatch.context() as patch:
        patch.setattr(apply_warp_module, "build_transform_getter", count)
        apply_warp(input=images, output=outputs, **options)
    assert len(calls) == 1
    for img, output in zip(images, outputs, strict=True):
        alone = apply_warp(input=img, output=tmp_path / "alone.nii", **options)
        assert output.read_bytes() == alone.output.read_bytes()


def test_a_3d_image_and_a_series_of_one_frame(tmp_path):
    series = _bold(1)
    images = [series.slicer[..., 0], series]
    outputs = [tmp_path / "3d.nii", tmp_path / "4d.nii"]
    for inputs, paths in ((images, outputs), (images[::-1], outputs[::-1])):
        _apply(inputs, [_maps(1)], paths)
        assert _load(outputs[0]).shape == SHAPE
        assert _load(outputs[1]).shape == (*SHAPE, 1)
        for img, output in zip(images, outputs, strict=True):
            alone = _apply(img, [_maps(1)], tmp_path / "alone.nii").output
            assert output.read_bytes() == alone.read_bytes()


def test_an_invalid_orientation_that_is_not_used(tmp_path):
    """The affine comes from the sform, so the qform does not matter."""
    good = _bold(2)
    good.set_sform(AFFINE, 1)
    bad = nib.Nifti1Image(np.asarray(good.dataobj), AFFINE, good.header)
    bad.header["qform_code"] = 1
    bad.header["quatern_b"] = bad.header["quatern_c"] = 0.9
    with pytest.raises(ValueError, match="w2"):
        bad.header.get_qform()
    bad.to_filename(tmp_path / "bad.nii")
    steps = [TransformStep("map", _maps(2), axis=axis) for axis in "ij"]
    outputs = [tmp_path / "a.nii", tmp_path / "b.nii"]
    reference = nib.Nifti1Image(np.ones(SHAPE, np.float32), AFFINE)
    apply_warp(
        input=[good, tmp_path / "bad.nii"],
        output=outputs,
        steps=steps,
        reference=reference,
    )
    assert outputs[0].read_bytes() == outputs[1].read_bytes()


def test_default_output_grid_is_that_of_each_image(tmp_path):
    first = _bold(3)
    second = _with_header(first, "nearly the same grid")
    # two steps, as one is not combined on the output grid
    steps = [TransformStep("map", _maps(3), axis=axis) for axis in "ij"]
    outputs = [tmp_path / "a.nii", tmp_path / "b.nii"]
    apply_warp(input=[first, second], output=outputs, steps=steps)
    for img, output in zip([first, second], outputs, strict=True):
        alone = apply_warp(input=img, output=tmp_path / "alone.nii", steps=steps)
        assert output.read_bytes() == alone.output.read_bytes()


@pytest.mark.parametrize("names", [("out", "out.nii"), ("out.nii", "./out")])
def test_outputs_that_become_the_same_file_are_refused(names, tmp_path):
    with pytest.raises(ValueError, match="more than once"):
        _apply([_bold(3), _bold(3)], [_maps(3)], [tmp_path / name for name in names])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("names", [("echo.nii", "Echo.nii"), ("a/e.nii", "A/e.nii")])
def test_outputs_that_differ_in_case(names, tmp_path):
    """They are one file or two, depending on the file system."""
    outputs = [tmp_path / name for name in names]
    for output in outputs:
        output.parent.mkdir(exist_ok=True)
    (tmp_path / "probe").touch()
    if (tmp_path / "PROBE").exists():
        with pytest.raises(ValueError, match="more than once"):
            _apply([_bold(3), _bold(3)], [_maps(3)], outputs)
        assert not list(tmp_path.rglob("*.nii"))
    else:
        _apply([_bold(3), _bold(3)], [_maps(3)], outputs)
        assert len(list(tmp_path.rglob("*.nii"))) == 2


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
@pytest.mark.parametrize("failing", [0, 1])
def test_no_output_is_replaced_if_one_cannot_be_completed(
    failing, extension, monkeypatch, tmp_path
):
    outputs = [tmp_path / f"{name}{extension}" for name in "ab"]
    for output in outputs:
        output.write_bytes(b"previous result")
    finish = FrameWriter._finish

    def disk_full(writer):
        if writer.path == outputs[failing]:
            raise OSError("no space left")
        finish(writer)

    monkeypatch.setattr(FrameWriter, "_finish", disk_full)
    with pytest.raises(OSError, match="no space left"):
        _apply([_bold(3), _bold(3)], [_maps(3)], outputs)
    assert [output.read_bytes() for output in outputs] == [b"previous result"] * 2
    assert sorted(tmp_path.iterdir()) == outputs


@pytest.mark.parametrize("folder", [0, 1])
def test_a_folder_as_output_leaves_the_others_alone(folder, tmp_path):
    outputs = [tmp_path / "a.nii", tmp_path / "b.nii"]
    outputs[folder].mkdir()
    outputs[1 - folder].write_bytes(b"previous result")
    with pytest.raises(ValueError, match="folder"):
        _apply([_bold(3), _bold(3)], [_maps(3)], outputs)
    assert outputs[1 - folder].read_bytes() == b"previous result"
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("n_cpus", [1, 4])
def test_input_files_are_closed_after_a_failure(n_cpus, monkeypatch, tmp_path):
    _bold(9).to_filename(tmp_path / "bold.nii.gz")
    _maps(9).to_filename(tmp_path / "maps.nii.gz")
    files = []

    class Recorded(gzip.GzipFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            files.append(self)

    def fail(*_args):
        raise RuntimeError("stop")

    monkeypatch.setattr("warpkit._dataobj.gzip.GzipFile", Recorded)
    monkeypatch.setattr(apply_warp_module, "_resample_frame", fail)
    with pytest.raises(RuntimeError, match="stop"):
        _apply(
            tmp_path / "bold.nii.gz",
            [tmp_path / "maps.nii.gz"],
            tmp_path / "out.nii",
            n_cpus=n_cpus,
        )
    assert len(files) == 2
    assert all(file.closed for file in files)


def test_no_image_is_an_error():
    with pytest.raises(ValueError, match="no input image"):
        _apply([], [_maps(3)], [])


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
    n_cpus, lengths, allowed, transform, extension, tmp_path, monkeypatch
):
    # nibabel's reader of gzipped files has a buffer of 4 MiB, as much as 25 frames.
    # Threads that first read a file at the same moment each open it, so the number
    # of buffers varies by chance.
    small_buffer = partial(IndexedGzipFile, buffer_size=1 << 16)
    # which module opens the files depends on the version of nibabel
    opener = Opener.gz_def[0]
    monkeypatch.setitem(opener.__globals__, "IndexedGzipFile", small_buffer)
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


@pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
def test_reference_in_another_format(extension, tmp_path):
    """nibabel gives the shape of an MGH image as int32, which sizes overflow."""
    reference = nib.Nifti1Image(np.zeros(SHAPE, dtype=np.float32), AFFINE)
    nib.MGHImage.from_image(reference).to_filename(tmp_path / "ref.mgz")
    output = tmp_path / f"out{extension}"
    _apply(_bold(3), [_maps(3)], output, reference=tmp_path / "ref.mgz")
    _apply(_bold(3), [_maps(3)], tmp_path / "plain.nii")
    found, expected = (
        nib.Nifti1Image.from_filename(path).get_fdata()
        for path in (output, tmp_path / "plain.nii")
    )
    np.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-2)
