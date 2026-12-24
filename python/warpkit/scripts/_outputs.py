"""Shared output handling for the MEDIC field-map scripts.

``wk-medic`` and ``wk-compute-fieldmap`` write the same three NIfTI files from
an output prefix (native-space field maps, displacement maps and
undistorted-space field maps) and return their absolute paths. This module
provides the result type and the writer they share, and :func:`save_series`, with
which ``wk-unwrap-phase`` saves its images too.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib

from warpkit._core import thread_count
from warpkit._dataobj import _data_dtype, _first_among, _read_slice, _source_file
from warpkit.concurrency import run_executor
from warpkit.transforms import check_distinct_paths

from ._frame_writer import EncodedFrame, FrameWriter, complete_path, write_together

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MedicResult:
    """Absolute paths of the three NIfTI files written by the MEDIC field-map scripts.

    Parameters
    ----------
    fieldmap_native : pathlib.Path
        Path to the field maps in Hz in native (distorted) space
        (``<prefix>_fieldmaps_native.nii`` or ``.nii.gz``).
    displacement_map : pathlib.Path
        Path to the displacement maps in mm in undistorted space
        (``<prefix>_displacementmaps.nii`` or ``.nii.gz``).
    fieldmap : pathlib.Path
        Path to the field maps in Hz in undistorted space
        (``<prefix>_fieldmaps.nii`` or ``.nii.gz``).

    Attributes
    ----------
    fieldmap_native : pathlib.Path
        Path to the native-space field maps (Hz).
    displacement_map : pathlib.Path
        Path to the undistorted-space displacement maps (mm).
    fieldmap : pathlib.Path
        Path to the undistorted-space field maps (Hz).
    """

    fieldmap_native: Path
    displacement_map: Path
    fieldmap: Path


def medic_stems(out_prefix: PathLike[str] | str) -> tuple[str, str, str]:
    """Return the paths, without extension, that :func:`write_medic_outputs` uses.

    They are those of the native field maps, the displacement maps and the field
    maps.
    """
    return (
        f"{out_prefix}_fieldmaps_native",
        f"{out_prefix}_displacementmaps",
        f"{out_prefix}_fieldmaps",
    )


def _series_path(stem: str, compress: bool) -> Path:
    """Return the path that :func:`save_series` saves to."""
    return Path(f"{stem}.nii.gz" if compress else f"{stem}.nii").resolve()


def check_series_outputs(
    stems: Iterable[str],
    compress: bool,
    inputs: Iterable[nib.Nifti1Image | None],
) -> None:
    """Raise a :class:`ValueError` if an output cannot be written, or not safely.

    It must not be an input, nor the same file as another output.

    Call it before the processing, which would otherwise be lost.

    Parameters
    ----------
    stems : iterable of str
        Output paths without their extension.
    compress : bool
        Whether the outputs are ``.nii.gz`` files.
    inputs : iterable of nibabel.Nifti1Image or None
        The input images. None is skipped.
    """
    paths = [complete_path(_series_path(stem, compress)) for stem in stems]
    check_distinct_paths(paths)
    files = [_source_file(img.dataobj) for img in inputs if img is not None]
    overwritten = _first_among(paths, [file for file in files if file is not None])
    if overwritten is not None:
        raise ValueError(
            f"the outputs would overwrite the input {overwritten}; give another "
            "output prefix"
        )


def _write_frames(img: nib.Nifti1Image, writer: FrameWriter) -> None:
    """Write the frames of a 4D image, which are encoded in parallel."""

    def encode(t: int) -> EncodedFrame:
        return writer.encode(_read_slice(img.dataobj, (..., t)))

    run_executor(
        thread_count(),
        encode,
        ((t,) for t in range(img.shape[3])),
        post_fn=lambda _, frame: writer.write(frame),
        in_order=True,
    )


def save_series(
    images: Sequence[tuple[nib.Nifti1Image, str]], compress: bool
) -> list[Path]:
    """Save 4D images as ``<stem>.nii`` or ``<stem>.nii.gz``.

    Existing files are replaced when all the new ones are complete. If one cannot be
    written, they are left as they were. The frames of a ``.nii.gz`` are compressed
    in parallel.

    Parameters
    ----------
    images : Sequence[tuple[nibabel.Nifti1Image, str]]
        Images to save, each with its output path without the extension. They are
        saved in the data type of their header, which must hold their values without
        a scale factor.
    compress : bool
        Whether to write ``.nii.gz`` files.

    Returns
    -------
    list[pathlib.Path]
        Absolute paths of the files.
    """
    writers: list[FrameWriter] = []
    for img, stem in images:
        assert img.affine is not None  # the images made here have one
        path = _series_path(stem, compress)
        dtype = _data_dtype(img.header)
        writers.append(FrameWriter(path, img.shape, img.affine, img.header, dtype))
    with write_together(writers):
        for (img, _), writer in zip(images, writers, strict=True):
            _write_frames(img, writer)
    for writer in writers:
        logger.info("Saved %s", writer.path)
    return [writer.path for writer in writers]


def write_medic_outputs(
    out_prefix: PathLike[str] | str,
    fieldmap_native: nib.Nifti1Image,
    displacement_map: nib.Nifti1Image,
    fieldmap: nib.Nifti1Image,
    compress: bool = False,
) -> MedicResult:
    """Write the three MEDIC output images to disk under an output prefix.

    Writes ``<prefix>_fieldmaps_native.nii``, ``<prefix>_displacementmaps.nii``
    and ``<prefix>_fieldmaps.nii``, or the same with ``.nii.gz``. Existing files are
    replaced when all three are complete.

    Parameters
    ----------
    out_prefix : os.PathLike[str] or str
        Output path prefix; the file suffixes above are appended to it
        directly. Relative prefixes are resolved against the current working
        directory.
    fieldmap_native : nibabel.Nifti1Image
        Field maps in Hz in native (distorted) space.
    displacement_map : nibabel.Nifti1Image
        Displacement maps in mm in undistorted space.
    fieldmap : nibabel.Nifti1Image
        Field maps in Hz in undistorted space.
    compress : bool, default False
        Whether to write ``.nii.gz`` files.

    Returns
    -------
    MedicResult
        Absolute paths of the three written files.
    """
    native, displacement, undistorted = medic_stems(out_prefix)
    images = (
        (fieldmap_native, native),
        (displacement_map, displacement),
        (fieldmap, undistorted),
    )
    return MedicResult(*save_series(images, compress))
