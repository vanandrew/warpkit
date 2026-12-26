"""Damaged and unsupported inputs, and outputs that cannot be completed."""

import gzip
import os
import resource
import shutil
import stat
import sys
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from warpkit._dataobj import FrameReader, _check_gzip
from warpkit.debug import DebugOptions, DebugWriter
from warpkit.scripts._frame_writer import _create_temporary
from warpkit.scripts._metadata import ensure_image
from warpkit.scripts._outputs import save_series
from warpkit.scripts._warp_io import write_output
from warpkit.scripts.apply_warp import apply_warp
from warpkit.scripts.apply_warp import main as apply_warp_main
from warpkit.scripts.compute_fieldmap import compute_fieldmap
from warpkit.scripts.compute_jacobian import compute_jacobian
from warpkit.scripts.convert_fieldmap import convert_fieldmap
from warpkit.scripts.convert_warp import convert_warp
from warpkit.scripts.convert_warp import main as convert_warp_main
from warpkit.scripts.medic import medic
from warpkit.scripts.unwrap_phase import unwrap_phase
from warpkit.unwrap import unwrap_phases

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
# opening a gzipped file reads up to 4 MiB of it
GRID = (128, 110, 90)


@pytest.fixture(scope="module")
def damaged(tmp_path_factory):
    """Files that decompress, but not to what their checksum is of."""
    folder = tmp_path_factory.mktemp("damaged")
    rng = np.random.default_rng(0)
    paths = {}
    for name, shape in {
        "map": GRID,
        "maps": (*GRID, 2),
        "field": (*GRID, 3),
        "fields": (*GRID, 2, 3),
    }.items():
        data = rng.normal(0, 0.1, shape).astype(np.float32)
        raw = bytearray(nib.Nifti1Image(data, AFFINE).to_bytes())
        checksum = zlib.crc32(raw)
        raw[len(raw) // 2 + 3] ^= 0x01
        compressed = bytearray(gzip.compress(bytes(raw), 1))
        compressed[-8:-4] = checksum.to_bytes(4, "little")
        paths[name] = folder / f"{name}.nii.gz"
        paths[name].write_bytes(compressed)
        nib.Nifti1Image.from_filename(paths[name])  # nibabel sees no problem
    return paths


def _still(shape=GRID):
    return nib.Nifti1Image(np.zeros(shape, np.float32), AFFINE)


@pytest.mark.parametrize("kind", ["map", "maps", "field", "fields"])
@pytest.mark.parametrize("command", ["convert", "jacobian", "fieldmap", "apply"])
def test_a_wrong_checksum_is_an_error(damaged, tmp_path, command, kind):
    path, out = damaged[kind], tmp_path / "out.nii"
    from_type = kind.removesuffix("s")
    axis = "j" if from_type == "map" else None
    with pytest.raises(gzip.BadGzipFile, match=f"{path.name} is damaged"):
        if command == "convert":
            # in a file cut to one frame, the damage may be anywhere
            convert_warp(
                input=[path],
                output=[out],
                from_type=from_type,
                to_format="ants",
                axis="j",
                frame=0,
            )
        elif command == "jacobian":
            compute_jacobian(input=[path], output=[out], from_type=from_type, axis=axis)
        elif command == "fieldmap":
            convert_fieldmap(
                input=[path],
                output=[out],
                from_type=from_type,
                to_type="fieldmap",
                total_readout_time=0.05,
                phase_encoding_direction="j",
            )
        else:
            apply_warp(
                input=_still((*GRID, 2)),
                transform=[path],
                transform_type=from_type,
                phase_encoding_axis=axis,
                output=out,
                interpolation="nearest",
            )
    assert list(tmp_path.iterdir()) == []


def test_a_wrong_checksum_in_a_field_per_frame_is_an_error(damaged, tmp_path):
    with pytest.raises(gzip.BadGzipFile, match="is damaged"):
        apply_warp(
            input=_still((*GRID, 2)),
            transform=[_still((*GRID, 3)), damaged["field"]],
            transform_type="field",
            output=tmp_path / "out.nii",
            interpolation="nearest",
        )


@pytest.mark.parametrize("command", [medic, unwrap_phase, compute_fieldmap])
def test_a_wrong_checksum_in_a_mask_is_an_error(damaged, tmp_path, command):
    series = [_still((*GRID, 2))] * 2
    images = (
        {"unwrapped": series, "masks": damaged["maps"]}
        if command is compute_fieldmap
        else {"phase": series, "mask": damaged["maps"]}
    )
    if command is not unwrap_phase:
        images |= {"total_readout_time": 0.05, "phase_encoding_direction": "j"}
    with pytest.raises(gzip.BadGzipFile, match="is damaged"):
        command(magnitude=series, tes=[10.0, 20.0], out_prefix=tmp_path / "x", **images)


@pytest.mark.parametrize("damaged_input", ["magnitude", "unwrapped"])
def test_a_wrong_checksum_in_an_echo_is_an_error(damaged, tmp_path, damaged_input):
    series = [_still((*GRID, 2))] * 2
    with_damage = [series[0], damaged["maps"]]
    with pytest.raises(gzip.BadGzipFile, match="is damaged"):
        compute_fieldmap(
            magnitude=with_damage if damaged_input == "magnitude" else series,
            unwrapped=with_damage if damaged_input == "unwrapped" else series,
            masks=series[0],
            tes=[10.0, 20.0],
            total_readout_time=0.05,
            phase_encoding_direction="j",
            out_prefix=tmp_path / "x",
        )


@pytest.mark.parametrize("command", [medic, unwrap_phase])
@pytest.mark.parametrize("damaged_input", ["magnitude", "phase"])
@pytest.mark.parametrize("kind", ["map", "maps"])
def test_a_wrong_checksum_is_an_error_if_not_all_is_used(
    damaged, tmp_path, command, damaged_input, kind
):
    """In a series, the last frame is noise; in a single volume, there is no series."""
    # without a signal, there would be nothing to unwrap
    signal = np.zeros(GRID if kind == "map" else (*GRID, 2), np.float32)
    signal[40:50, 40:50, 40:50] = 1
    good = nib.Nifti1Image(signal, AFFINE)
    images = {"phase": [good, good], "magnitude": [good, good]}
    images[damaged_input] = [good, damaged[kind]]
    options = {"noise_frames": 0 if kind == "map" else 1, "phase_in_radians": True}
    if command is medic:
        options |= {"total_readout_time": 0.05, "phase_encoding_direction": "j"}
        options["decompress"] = False
    with pytest.raises(gzip.BadGzipFile, match="is damaged"):
        command(**images, tes=[10.0, 20.0], out_prefix=tmp_path / "x", **options)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("damaged_input", ["magnitude", "phase"])
def test_a_wrong_checksum_is_an_error_if_frames_are_chosen(damaged, damaged_input):
    signal = np.zeros((*GRID, 2), np.float32)
    signal[40:50, 40:50, 40:50] = 1
    good = nib.Nifti1Image(signal, AFFINE)
    images = {"phase": [good, good], "magnitude": [good, good]}
    images[damaged_input] = [
        good,
        nib.Nifti1Image.from_filename(damaged["maps"]),
    ]
    with pytest.raises(gzip.BadGzipFile, match="is damaged"):
        unwrap_phases(
            images["phase"],
            images["magnitude"],
            [10.0, 20.0],
            frames=[1],
            phase_in_radians=True,
        )


def _fails_after_some_bytes(self, filename, **_options):
    with open(filename, "wb") as file:
        file.write(b"part")
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("n_outputs", [1, 2])
def test_an_unfinished_output_leaves_the_old_one(
    tmp_path, monkeypatch, suffix, n_outputs
):
    old = [tmp_path / f"{i}{suffix}" for i in range(n_outputs)]
    for path in old:
        path.write_bytes(b"old")
    fields = [_still((5, 5, 5, 3))] * 2
    monkeypatch.setattr(nib.Nifti1Image, "to_filename", _fails_after_some_bytes)
    with pytest.raises(OSError, match="No space left"):
        write_output(fields, old, "field")
    assert sorted(tmp_path.iterdir()) == old
    assert all(path.read_bytes() == b"old" for path in old)


@pytest.mark.parametrize("compress", [False, True])
def test_series_are_replaced_together(tmp_path, compress):
    suffix = ".nii.gz" if compress else ".nii"
    old = [tmp_path / f"{name}{suffix}" for name in "ab"]
    for path in old:
        path.write_bytes(b"old")

    class Unreadable:
        shape = (5, 5, 5, 2)
        ndim = 4
        dtype = np.dtype(np.float32)

        def __getitem__(self, _index):
            raise OSError(5, "Input/output error")

    good = _still((5, 5, 5, 2))
    bad = nib.Nifti1Image(Unreadable(), AFFINE, good.header)
    stems = [str(tmp_path / name) for name in "ab"]
    with pytest.raises(OSError, match="Input/output"):
        save_series([(good, stems[0]), (bad, stems[1])], compress)
    assert sorted(tmp_path.iterdir()) == old
    assert all(path.read_bytes() == b"old" for path in old)

    assert save_series([(good, stem) for stem in stems], compress) == old
    good.to_filename(tmp_path / "nibabel.nii")
    expected = (tmp_path / "nibabel.nii").read_bytes()
    for path in old:
        content = path.read_bytes()
        assert (gzip.decompress(content) if compress else content) == expected


def test_outputs_can_replace_inputs_in_another_order(tmp_path):
    """No frame is read from a file that has been replaced already."""
    paths = [tmp_path / name for name in ("a.nii", "b.nii")]
    for value, path in enumerate(paths):
        nib.Nifti1Image(np.full((5, 5, 5), value, np.float32), AFFINE).to_filename(path)
    convert_warp(
        input=paths, output=paths[::-1], from_type="map", to_type="map", axis="j"
    )
    values = [nib.Nifti1Image.from_filename(p).get_fdata()[0, 0, 0] for p in paths]
    assert values == [1, 0]


def test_many_files_can_be_replaced(tmp_path):
    """The files that are read first are not kept open."""
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    n_open = len(os.listdir("/dev/fd"))
    paths = [tmp_path / f"{i}.nii" for i in range(60)]
    for path in paths:
        _still((5, 5, 5)).to_filename(path)
    resource.setrlimit(resource.RLIMIT_NOFILE, (n_open + 40, limits[1]))
    try:
        convert_warp(
            input=paths, output=paths, from_type="map", to_type="map", axis="j"
        )
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    assert sorted(tmp_path.iterdir()) == sorted(paths)


def _write_with(writer, path):
    if writer == "frames":
        save_series([(_still((5, 5, 5, 2)), str(path).removesuffix(".nii"))], False)
    else:
        write_output([_still((5, 5, 5))], [path], "map")


@pytest.mark.parametrize("writer", ["frames", "image"])
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664])
def test_a_replaced_file_keeps_its_permissions(tmp_path, writer, mode):
    path = tmp_path / "out.nii"
    path.touch()
    path.chmod(mode)
    groups = [g for g in os.getgroups() if g != path.stat().st_gid]
    if groups:
        os.chown(path, -1, groups[0])
    before = path.stat()
    _write_with(writer, path)
    after = path.stat()
    assert after.st_size > 352
    assert (stat.S_IMODE(after.st_mode), after.st_gid) == (mode, before.st_gid)


def test_a_group_that_cannot_be_kept_gives_no_access_to_another(tmp_path, monkeypatch):
    path = tmp_path / "out.nii"
    path.touch()
    path.chmod(0o664)

    def refuse(*_args):
        raise PermissionError(1, "Operation not permitted")

    real = os.fstat

    def in_another_group(file):
        return os.stat_result(
            [*real(file)[:5], path.stat().st_gid + 1, *real(file)[6:10]]
        )

    monkeypatch.setattr(os, "fchown", refuse)
    monkeypatch.setattr(os, "fstat", in_another_group)
    temporary, _ = _create_temporary(path)
    assert stat.S_IMODE(temporary.stat().st_mode) == 0o644


@pytest.mark.parametrize("writer", ["frames", "image"])
def test_output_names_can_be_as_long_as_the_file_system_allows(tmp_path, writer):
    path = tmp_path / ("x" * 251 + ".nii")
    _write_with(writer, path)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("name", ["link.nii", "link"])
def test_a_link_is_followed(tmp_path, name):
    target = tmp_path / "target.nii"
    target.touch()
    (tmp_path / "link.nii").symlink_to(target)
    write_output([_still((5, 5, 5))], [tmp_path / name], "map")
    assert (tmp_path / "link.nii").is_symlink()
    assert target.stat().st_size > 352


@pytest.mark.parametrize("command", ["image", "frames", "apply"])
@pytest.mark.parametrize("name", ["out.nii", "out.nii.gz"])
@pytest.mark.parametrize("target", ["data", "data.nii", "data.nii.gz", "data.v1"])
def test_the_name_of_a_link_decides_the_format(tmp_path, command, name, target):
    """Tools that store data under keys link to files with any name, or none."""
    old, link = tmp_path / "store" / target, tmp_path / name
    old.parent.mkdir()
    old.write_bytes(b"old")
    link.symlink_to(old)
    img = nib.Nifti1Image(np.ones((5, 5, 5, 2), np.float32), AFFINE)
    if command == "image":
        write_output([img.slicer[..., 0]], [link], "map")
    elif command == "frames":
        save_series([(img, str(tmp_path / "out"))], name.endswith(".gz"))
    else:
        apply_warp(
            input=img,
            transform=[_still((5, 5, 5, 3))],
            transform_type="field",
            output=link,
        )
    assert link.is_symlink() and list(old.parent.iterdir()) == [old]
    assert (old.read_bytes()[:2] == b"\x1f\x8b") == name.endswith(".gz")
    np.testing.assert_array_equal(nib.Nifti1Image.from_filename(link).get_fdata(), 1)


def test_a_debug_image_is_replaced_only_when_complete(tmp_path, monkeypatch):
    path = tmp_path / "masks.nii"
    path.write_bytes(b"old")
    writer = DebugWriter(DebugOptions(tmp_path), _still((5, 5, 5)))
    with monkeypatch.context() as patch:
        patch.setattr(nib.Nifti1Image, "to_filename", _fails_after_some_bytes)
        with pytest.raises(OSError):
            writer.save("masks", np.ones((5, 5, 5), np.int8))
    assert path.read_bytes() == b"old" and list(tmp_path.iterdir()) == [path]
    writer.save("masks", np.ones((5, 5, 5), np.int8))
    np.testing.assert_array_equal(nib.Nifti1Image.from_filename(path).get_fdata(), 1)


def _run(monkeypatch, main, *arguments):
    monkeypatch.setattr(sys, "argv", ["wk", *map(str, arguments)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2


def test_an_unknown_data_type_is_a_usage_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "in.nii"
    _still((5, 5, 5)).to_filename(path)
    raw = bytearray(path.read_bytes())
    raw[70:72] = (999).to_bytes(2, "little")
    path.write_bytes(raw)
    _run(
        *(monkeypatch, convert_warp_main, "--input", path, "--from", "map"),
        *("--to", "field", "--axis", "j", "--output", tmp_path / "out.nii"),
    )
    error = " ".join(capsys.readouterr().err.split())
    assert f"cannot read {path}" in error and "999" in error


def test_an_image_too_long_for_nifti1_is_a_usage_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "in.nii"
    data = np.zeros((40000, 2, 2), np.float32)
    nib.Nifti2Image(data, AFFINE).to_filename(path)
    _run(
        *(monkeypatch, convert_warp_main, "--input", path, "--from", "map"),
        *("--to", "field", "--axis", "j", "--output", tmp_path / "out.nii"),
    )
    assert "40000" in capsys.readouterr().err


@pytest.mark.parametrize("which", ["input", "output"])
def test_zstandard_files_are_a_usage_error(tmp_path, monkeypatch, capsys, which):
    pytest.importorskip("nibabel", minversion="5")
    paths = {"input": tmp_path / "in.nii", "output": tmp_path / "out.nii"}
    _still((5, 5, 5)).to_filename(paths["input"])
    if which == "input":
        if sys.version_info >= (3, 14):
            pytest.skip("Python can read them")
        paths["input"] = paths["input"].rename(tmp_path / "in.nii.zst")
    else:
        paths["output"] = tmp_path / "out.nii.zst"
    before = sorted(tmp_path.iterdir())
    _run(
        *(monkeypatch, convert_warp_main, "--input", paths["input"], "--from", "map"),
        *("--to", "field", "--axis", "j", "--output", paths["output"]),
    )
    assert paths[which].name in " ".join(capsys.readouterr().err.split())
    assert sorted(tmp_path.iterdir()) == before


def test_format_is_not_ignored_with_steps(tmp_path, monkeypatch, capsys):
    path = tmp_path / "in.nii"
    _still((5, 5, 5)).to_filename(path)
    _run(
        *(monkeypatch, apply_warp_main, "--input", path, "--format", "fsl"),
        *("--step", "map", path, "axis=j", "--output", tmp_path / "out.nii"),
    )
    assert "--format do not apply to steps" in " ".join(capsys.readouterr().err.split())


def _afni(folder, damage=False):
    """Copy nibabel's AFNI series, whose data file is gzipped."""
    source = Path(nib.__file__).parent / "tests" / "data" / "example4d+orig.HEAD"
    shutil.copy(source, folder)
    data = bytearray(source.with_suffix(".BRIK.gz").read_bytes())
    data[-8] ^= damage  # the checksum
    (folder / "example4d+orig.BRIK.gz").write_bytes(data)
    return folder / source.name


@pytest.mark.parametrize("check", [_check_gzip, FrameReader])
def test_a_wrong_checksum_in_an_afni_file_is_an_error(tmp_path, check):
    check(ensure_image(_afni(tmp_path)).dataobj)
    with pytest.raises(gzip.BadGzipFile, match="is damaged"):
        check(ensure_image(_afni(tmp_path, damage=True)).dataobj)


def test_series_keep_the_units_of_their_format(tmp_path):
    mgh = nib.MGHImage.from_image(_still((4, 4, 4, 3)))
    mgh.header.set_zooms((2, 2, 2, 1500))
    mgh.to_filename(tmp_path / "a.mgz")
    for path, units, time in (
        (tmp_path / "a.mgz", ("mm", "msec"), 1500),
        (_afni(tmp_path), ("mm", "sec"), 3),
    ):
        header = ensure_image(path).header
        assert header.get_xyzt_units() == units
        assert np.asarray(header.get_zooms())[3] == time


@pytest.mark.parametrize("name", ["folder", "folder/", "new/", ""])
def test_the_name_of_a_folder_is_refused(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()
    img = _still((5, 5, 5))
    with pytest.raises(ValueError, match="it is a folder"):
        write_output([img], [name], "map")
    with pytest.raises(ValueError, match="it is a folder"):
        apply_warp(
            input=img,
            transform=[_still((5, 5, 5, 3))],
            transform_type="field",
            output=name,
        )
    assert [p.name for p in tmp_path.iterdir()] == ["folder"]
