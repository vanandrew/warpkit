"""Shared IO helpers for the warpkit warp scripts.

``wk-convert-warp`` and ``wk-compute-jacobian`` accept one or more input files
of displacement maps or displacement fields, and write either one bundled
output file or one file per frame; ``wk-convert-fieldmap`` does the same with
field maps. This module provides the argument checks and the frame splitting,
selection, conversion, bundling and writing helpers they share. Validation
errors are raised as :class:`ValueError`.
"""

# The CLI shims catch ``ValueError`` and forward it to ``parser.error`` so the
# user-visible behaviour (``SystemExit(2)`` with ``error: ...`` on stderr) is
# preserved.

from __future__ import annotations

from collections.abc import Iterable, Sequence
from os import PathLike
from typing import cast

import nibabel as nib
import numpy as np

from warpkit._warp_formats import (
    _store_as_float,
    convert_warp,
    displacement_map_to_field,
)

from ._metadata import ensure_image


def check_choice(name: str, value: str, choices: Iterable[str]) -> None:
    """Check that an argument has one of its accepted values.

    Parameters
    ----------
    name : str
        Name of the argument, for the error message.
    value : str
        Value given.
    choices : Iterable[str]
        Accepted values.

    Raises
    ------
    ValueError
        If ``value`` is not in ``choices``.
    """
    accepted = tuple(choices)
    if value not in accepted:
        raise ValueError(f"{name} must be one of {accepted}; got {value!r}")


def read_input_frames(
    inputs: Sequence[PathLike[str] | str | nib.Nifti1Image],
    from_type: str,
) -> list[nib.Nifti1Image]:
    """Load displacement maps or fields and split them into single-frame images.

    Frames are returned in input order, and within each input in frame
    order.

    Parameters
    ----------
    inputs : Sequence[os.PathLike[str] or str or nibabel.Nifti1Image]
        Input images, given as paths or already-loaded images. For maps,
        each input is a 3D map ``(X, Y, Z)`` or a 4D map series
        ``(X, Y, Z, T)``. For fields, each input is a 4D field
        ``(X, Y, Z, 3)`` or a 5D field series ``(X, Y, Z, T, 3)``, where
        ``T`` may be 1.
    from_type : str
        Input type: ``"map"`` for 1-channel displacement maps; any other
        value (normally ``"field"``) is treated as a 3-channel displacement
        field.

    Returns
    -------
    list[nibabel.Nifti1Image]
        One image per frame: 3D ``(X, Y, Z)`` for maps and 4D
        ``(X, Y, Z, 3)`` for fields. Split frames keep the affine and header
        of the image they came from.

    Raises
    ------
    ValueError
        If an input does not have one of the accepted shapes for
        ``from_type``.
    """
    frames: list[nib.Nifti1Image] = []
    for idx, p in enumerate(inputs):
        img = ensure_image(p)
        label = str(p) if not isinstance(p, nib.Nifti1Image) else f"input #{idx}"
        if from_type == "map":
            if img.ndim == 3:
                frames.append(img)
            elif img.ndim == 4:
                for i in range(img.shape[-1]):
                    fd = np.asarray(img.dataobj[..., i])
                    frames.append(nib.Nifti1Image(fd, img.affine, img.header))
            else:
                raise ValueError(
                    f"map input must be 3D or 4D; got shape {img.shape} for {label}"
                )
        else:  # field
            if img.ndim == 4 and img.shape[-1] == 3:
                frames.append(img)
            elif img.ndim == 5 and img.shape[-1] == 3:
                # ANTs/AFNI single = (X, Y, Z, 1, 3); series = (X, Y, Z, T, 3)
                for i in range(img.shape[3]):
                    fd = np.asarray(img.dataobj[..., i, :])
                    frames.append(nib.Nifti1Image(fd, img.affine, img.header))
            else:
                raise ValueError(
                    "field input must be 4D (X,Y,Z,3) or 5D (X,Y,Z,T,3); "
                    f"got shape {img.shape} for {label}"
                )
    return frames


def select_frame(
    frames: list[nib.Nifti1Image], frame: int | None
) -> list[nib.Nifti1Image]:
    """Keep a single frame, or all of them.

    Parameters
    ----------
    frames : list[nibabel.Nifti1Image]
        One image per frame.
    frame : int or None
        Index of the frame to keep. None keeps every frame.

    Returns
    -------
    list[nibabel.Nifti1Image]
        The selected frame, or ``frames`` itself.

    Raises
    ------
    ValueError
        If ``frame`` is negative or beyond the last frame.
    """
    if frame is None:
        return frames
    if frame < 0 or frame >= len(frames):
        raise ValueError(
            f"frame {frame} is out of range; input has {len(frames)} frame(s)"
        )
    return [frames[frame]]


def frame_to_itk_field(
    img: nib.Nifti1Image,
    in_type: str,
    in_format: str,
    axis: str | None,
) -> nib.Nifti1Image:
    """Convert a single displacement frame to an ITK-format displacement field.

    Parameters
    ----------
    img : nib.Nifti1Image
        Single-frame displacement map (3D) or field (4D ``(X, Y, Z, 3)``).
    in_type : str
        Type of ``img``: ``"map"`` or ``"field"``.
    in_format : str
        Convention of ``img`` when it is a field: ``"itk"``, ``"fsl"``,
        ``"ants"`` or ``"afni"``.
    axis : str or None
        Axis the map is along (a key of :data:`warpkit.utilities.AXIS_MAP`).
        Required when ``in_type`` is ``"map"``.

    Returns
    -------
    nib.Nifti1Image
        ITK-format 3-channel displacement field. An ITK-format field input is
        returned unchanged.
    """
    if in_type == "map":
        assert axis is not None
        return displacement_map_to_field(img, axis=axis, format="itk", frame=0)
    if in_format == "itk":
        return img
    return cast(nib.Nifti1Image, convert_warp(img, in_type=in_format, out_type="itk"))


def bundle_frames_to_3d_series(frames: list[nib.Nifti1Image]) -> nib.Nifti1Image:
    """Stack 3D scalar frames into a 4D ``(X, Y, Z, T)`` series.

    Used for both 1-channel displacement maps and scalar Jacobian
    determinants.

    Parameters
    ----------
    frames : list[nibabel.Nifti1Image]
        Non-empty list of 3D images with identical shapes.

    Returns
    -------
    nibabel.Nifti1Image
        4D float32 image with the frames stacked along the last axis, using
        the affine and a copy of the header of the first frame with its
        intent code set to none.
    """
    # The frame headers may have inherited a vector intent code from an
    # upstream field operation; clear it so downstream tools don't misread the
    # bundled scalar series as a field.
    data = np.stack([f.get_fdata() for f in frames], axis=-1).astype(np.float32)
    header = cast(nib.Nifti1Header, frames[0].header.copy())
    header.set_intent("none", (), "")
    return nib.Nifti1Image(data, frames[0].affine, header)


def bundle_frames_to_field_series(frames: list[nib.Nifti1Image]) -> nib.Nifti1Image:
    """Stack displacement-field frames into a 5D ``(X, Y, Z, T, 3)`` series.

    Parameters
    ----------
    frames : list[nibabel.Nifti1Image]
        Non-empty list of field frames with identical shapes, each
        ``(X, Y, Z, 3)`` or ``(X, Y, Z, 1, 3)``.

    Returns
    -------
    nibabel.Nifti1Image
        5D float32 image with the frames stacked along axis 3, using the
        affine and header of the first frame with its intent code set to
        vector.
    """
    arrs: list[np.ndarray] = []
    for f in frames:
        a = f.get_fdata()
        if a.ndim == 5 and a.shape[3] == 1:
            a = a[..., 0, :]
        arrs.append(a)
    data = np.stack(arrs, axis=-2).astype(np.float32)
    out = nib.Nifti1Image(data, frames[0].affine, frames[0].header)
    cast(nib.Nifti1Header, out.header).set_intent("vector", (), "")
    _store_as_float(out)
    return out


def write_output(
    frames: list[nib.Nifti1Image],
    out_paths: list[str] | list[PathLike[str]],
    out_type: str,
) -> None:
    """Write frames either bundled into one file or as one file per frame.

    If a single output path is given for more than one frame, the frames are
    bundled into one series (see :func:`bundle_frames_to_3d_series` and
    :func:`bundle_frames_to_field_series`). If the number of output paths
    equals the number of frames, frame ``i`` is written to ``out_paths[i]``;
    per-frame map outputs have their header intent code set to none. Fields are
    always saved as floating point.

    Parameters
    ----------
    frames : list[nibabel.Nifti1Image]
        Images to write, one per frame.
    out_paths : list[str] or list[os.PathLike[str]]
        Output file paths: either one path, or one path per frame.
    out_type : str
        Output type: ``"map"`` for scalar outputs (1-channel displacement
        maps or Jacobian determinants); any other value (normally
        ``"field"``) is treated as a 3-channel displacement field.

    Raises
    ------
    ValueError
        If the number of output paths is neither 1 nor the number of frames.
    """
    n = len(frames)
    n_out = len(out_paths)
    if n_out == 1 and n > 1:
        bundled = (
            bundle_frames_to_3d_series(frames)
            if out_type == "map"
            else bundle_frames_to_field_series(frames)
        )
        bundled.to_filename(str(out_paths[0]))
    elif n_out == n:
        for path, img in zip(out_paths, frames, strict=True):
            # Per-frame map outputs may carry a vector intent inherited from an
            # upstream field operation — drop it so downstream tools don't
            # misread the file as a field.
            if out_type == "map":
                header = cast(nib.Nifti1Header, img.header.copy())
                header.set_intent("none", (), "")
                img = nib.Nifti1Image(np.asarray(img.dataobj), img.affine, header)
            else:
                # a copy: the frame may be the caller's own image
                img = nib.Nifti1Image(np.asarray(img.dataobj), img.affine, img.header)
                _store_as_float(img)
            img.to_filename(str(path))
    else:
        raise ValueError(
            f"got {n_out} --output path(s) for {n} frame(s); must be 1 "
            f"(bundle into a single file) or {n} (one per frame)"
        )
