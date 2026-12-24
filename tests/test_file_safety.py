"""Damaged and unsupported inputs, and outputs that cannot be completed."""

import gzip
import sys
import zlib

import nibabel as nib
import numpy as np
import pytest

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
