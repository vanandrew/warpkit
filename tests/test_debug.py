"""Debugging options: what is saved, where, and which stages are skipped."""

import argparse
import sys

import nibabel as nib
import numpy as np
import pytest

from warpkit import unwrap
from warpkit.api import DebugOptions, unwrap_phase
from warpkit.debug import DEBUG_IMAGES, DEBUG_STAGES, DebugWriter
from warpkit.distortion import medic
from warpkit.scripts._cli import add_debug_args, debug_from_args
from warpkit.scripts.medic import main as medic_main
from warpkit.scripts.unwrap_phase import main as unwrap_phase_main

SHAPE = (14, 14, 12)
TES = [14.0, 30.0, 46.0]
N_FRAMES = 12


@pytest.fixture(scope="module")
def series():
    """Phase and magnitude of a ball in a field that drifts, with noise."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij"))
    inside = np.sqrt((grid**2).sum(0)) < 0.75
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    drift = np.linspace(0, 6, N_FRAMES)
    field = 25 * grid[1][..., np.newaxis] + drift
    phase, mag = [], []
    for te in TES:
        signal = np.where(inside, 1000 * np.exp(-te / 40), 5)[..., np.newaxis]
        noise = rng.normal(0, 0.05, field.shape)
        angle = 2 * np.pi * field * te / 1000 + noise
        wrapped = np.angle(np.exp(1j * angle)) * 4096 / np.pi
        wrapped[0, 0, 0], wrapped[0, 0, 1] = -4096, 4096
        strength = signal * (1 + rng.normal(0, 0.01, field.shape))
        phase.append(nib.Nifti1Image(wrapped.astype(np.float32), affine))
        mag.append(nib.Nifti1Image(strength.astype(np.float32), affine))
    return phase, mag


@pytest.fixture(autouse=True)
def in_empty_folder(tmp_path, monkeypatch):
    folder = tmp_path / "cwd"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def _names(folder):
    return {p.name for p in folder.iterdir()}


def _load(path):
    return nib.Nifti1Image.from_filename(path)


def _file_names(images):
    frames, echoes = range(N_FRAMES), range(len(TES))
    names = {
        "offset": {f"phase_offset{i}.nii" for i in frames},
        "difference": {f"ud{i}.nii" for i in frames},
        "unwrapped": {f"phase{i}.nii" for i in echoes},
        "masks": {"masks.nii"},
    }
    return set().union(*(names[image] for image in images))


def _medic(series, **kwargs):
    phase, mag = series
    results = medic(phase, mag, TES, 0.05, "j", n_cpus=2, **kwargs)
    return [np.asarray(img.dataobj) for img in results]


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_saving_does_not_change_the_results(series, tmp_path, in_empty_folder):
    folder = tmp_path / "new" / "folder"
    saved = _medic(series, debug=DebugOptions(directory=folder))
    assert _same(saved, _medic(series))
    assert _names(folder) == _file_names(DEBUG_IMAGES)
    assert not _names(in_empty_folder)


@pytest.mark.parametrize("image", DEBUG_IMAGES)
def test_one_kind_of_image_can_be_saved(series, tmp_path, image):
    phase, mag = series
    options = DebugOptions(directory=tmp_path / "out", save=[image])
    unwrap.unwrap_phases(phase, mag, TES, debug=options)
    assert _names(tmp_path / "out") == _file_names([image])


def test_saved_images_are_the_intermediate_results(series, tmp_path):
    phase, mag = series
    unwrapped, masks = unwrap.unwrap_phases(
        phase, mag, TES, debug=DebugOptions(directory=tmp_path)
    )
    for echo, img in enumerate(unwrapped):
        saved = _load(tmp_path / f"phase{echo}.nii")
        np.testing.assert_array_equal(saved.get_fdata(), img.get_fdata())
        np.testing.assert_array_equal(saved.affine, phase[0].affine)
    saved_masks = _load(tmp_path / "masks.nii").get_fdata()
    np.testing.assert_array_equal(saved_masks, masks.get_fdata())


def test_true_saves_all_here_and_skips_the_temporal_stage(series, in_empty_folder):
    shorthand = _medic(series, debug=True)
    assert _names(in_empty_folder) == _file_names(DEBUG_IMAGES)
    skipped = _medic(series, debug=DebugOptions(save=(), skip=["temporal"]))
    assert _same(shorthand, skipped)


def test_skipping_nothing_or_saving_nothing_writes_nothing(series, in_empty_folder):
    _medic(series, debug=DebugOptions(save=(), directory="unused"))
    assert not _names(in_empty_folder)


def test_filtering_can_be_skipped(series):
    raw = _medic(series, debug=DebugOptions(save=(), skip=["filtering"]))[0]
    filtered = _medic(series)[0]
    assert not np.array_equal(raw, filtered)
    # more components than frames turn the filters off too
    wide = _medic(series, border_filt=(1000, 1000), svd_filt=1000)[0]
    np.testing.assert_array_equal(raw, wide)


def test_the_temporal_stage_runs_unless_skipped(series, monkeypatch):
    phase, mag = series
    frames = []
    monkeypatch.setattr(
        unwrap,
        "check_temporal_consistency_corr",
        lambda *args, **kwargs: (frames.append(args[4]), args[0])[1],
    )
    unwrap.unwrap_phases(phase, mag, TES, debug=DebugOptions(save=("masks",)))
    assert sorted(frames) == list(range(N_FRAMES))
    frames.clear()
    unwrap.unwrap_phases(phase, mag, TES, debug=DebugOptions(skip=("temporal",)))
    assert not frames
    _medic(series)
    assert sorted(frames) == list(range(N_FRAMES))
    frames.clear()
    _medic(series, debug=DebugOptions(save=(), skip=["temporal"]))
    assert not frames


def test_one_frame_can_be_debugged_alone(series, tmp_path):
    """unwrap_phase needs nothing that unwrap_phases has to set up first."""
    phase, mag = series
    first = [np.stack([img.get_fdata()[..., 0] for img in x], -1) for x in (phase, mag)]
    unwrap.unwrap_phase(
        (first[0] * np.pi / 4096).astype(np.float32),
        first[1].astype(np.float32),
        np.array(TES, dtype=np.float32),
        np.ones(SHAPE, dtype=bool),
        idx=7,
        debug=DebugWriter(DebugOptions(directory=tmp_path / "one"), phase[0]),
    )
    assert _names(tmp_path / "one") == {"phase_offset7.nii", "ud7.nii"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"save": ["mask"]}, "debug save must be from .*; got mask"),
        ({"skip": ["temporal", "svd"]}, "debug skip must be from .*; got svd"),
        ({"save": "masks"}, "debug save must be a list of names"),
    ],
)
def test_unknown_names_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DebugOptions(**kwargs)


def _parse(*arguments, stages=DEBUG_STAGES):
    parser = argparse.ArgumentParser()
    add_debug_args(parser, stages)
    options = debug_from_args(parser.parse_args(arguments), stages)
    return str(options.directory), tuple(options.save), tuple(options.skip)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("", (".", (), ())),
        ("--debug", (".", DEBUG_IMAGES, DEBUG_STAGES)),
        ("--debug-dir d", ("d", DEBUG_IMAGES, ())),
        ("--debug --debug-dir d", ("d", DEBUG_IMAGES, DEBUG_STAGES)),
        ("--debug --debug-skip", (".", DEBUG_IMAGES, ())),
        ("--debug --debug-save", (".", (), DEBUG_STAGES)),
        ("--debug-save masks offset", (".", ("masks", "offset"), ())),
        ("--debug-skip filtering", (".", (), ("filtering",))),
    ],
)
def test_command_line_options(arguments, expected):
    assert _parse(*arguments.split()) == expected


def test_command_line_only_offers_the_stages_of_the_command(monkeypatch, capsys):
    command = "wk-unwrap-phase --magnitude m --phase p --out-prefix o"
    monkeypatch.setattr(sys, "argv", [*command.split(), "--debug-skip", "filtering"])
    with pytest.raises(SystemExit):
        unwrap_phase_main()
    assert "invalid choice: 'filtering'" in capsys.readouterr().err


@pytest.mark.parametrize("main", [medic_main, unwrap_phase_main])
def test_commands_save_to_the_debug_folder(main, series, tmp_path, monkeypatch):
    phase, mag = series
    files = {"phase": [], "magnitude": []}
    for kind, images in (("phase", phase), ("magnitude", mag)):
        for echo, img in enumerate(images):
            path = tmp_path / f"{kind}{echo}.nii"
            img.to_filename(path)
            files[kind].append(str(path))
    arguments = ["wk", "--phase", *files["phase"], "--magnitude", *files["magnitude"]]
    arguments += ["--TEs", *map(str, TES), "--out-prefix", str(tmp_path / "out")]
    if main is medic_main:
        arguments += ["--total-readout-time", "0.05"]
        arguments += ["--phase-encoding-direction", "j"]
    arguments += ["--debug-dir", str(tmp_path / "debug"), "--debug-save", "masks"]
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    assert _names(tmp_path / "debug") == {"masks.nii"}


def test_api_takes_the_options(series, tmp_path):
    phase, mag = series
    unwrap_phase(
        phase=phase,
        magnitude=mag,
        out_prefix=tmp_path / "out",
        tes=TES,
        debug=DebugOptions(directory=tmp_path / "debug", save=["unwrapped"]),
    )
    assert _names(tmp_path / "debug") == _file_names(["unwrapped"])


@pytest.mark.parametrize("name", ["phase1.nii", "masks.nii", "phase_offset0.nii"])
def test_debug_images_never_replace_an_input(series, tmp_path, name, monkeypatch):
    """Whether it is phase, magnitude or mask, and for both functions."""
    monkeypatch.setattr(unwrap, "_unwrap_frames", None)
    phase, mag = series
    path = tmp_path / name
    nib.Nifti1Image(np.asarray(mag[0].dataobj), mag[0].affine).to_filename(path)
    before = path.read_bytes()
    saved = _load(path)
    options = DebugOptions(directory=tmp_path)
    for function in (unwrap.unwrap_phases, unwrap.unwrap_and_compute_field_maps):
        for images, mask in (((phase, [saved, *mag[1:]]), None), ((phase, mag), saved)):
            with pytest.raises(ValueError, match=f"would overwrite the input .*{name}"):
                function(*images, TES, mask=mask, debug=options)
    assert path.read_bytes() == before
    # another folder, other images, or an old one that is no input
    DebugOptions(tmp_path / "other").check_inputs([saved])
    DebugOptions(tmp_path, save=["difference"]).check_inputs([saved])
    options.check_inputs([*mag, None])
