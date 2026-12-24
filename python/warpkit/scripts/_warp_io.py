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

from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from warpkit._dataobj import (
    _check_gzip,
    _first_among,
    _frame_time,
    _read_slice,
    _require_real,
)
from warpkit._warp_formats import (
    _as_new_data,
    _forget_old_data,
    convert_warp,
    displacement_map_to_field,
)
from warpkit.transforms import check_distinct_paths, field_to_itk, same_grid

from ._frame_writer import FrameWriter, complete_path, save_image
from ._metadata import ensure_image

# for an FSL field given without the image it is applied to
SOURCE_WARNING = (
    "The image this warp is applied to is taken to be on the warp's grid. If it is on "
    "another, as for a T1w-to-template warp, give that image as --source"
)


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


class FrameSeries:
    """Single-frame images that are read or computed when they are asked for.

    A long series does not fit in memory in float64, so go through it once and
    keep no frame.

    Parameters
    ----------
    n_frames : int
        Number of frames.
    get : Callable[[int], nibabel.Nifti1Image]
        Returns a frame, given its index.
    files : Sequence[pathlib.Path], optional
        Files the frames are read from.
    zoom_t : float or None, optional
        Time between frames, in the time unit of their headers, if known.
    """

    def __init__(
        self,
        n_frames: int,
        get: Callable[[int], nib.Nifti1Image],
        files: Sequence[Path] = (),
        zoom_t: float | None = None,
    ) -> None:
        self._n_frames = n_frames
        self._get = get
        self.files = tuple(files)
        self.zoom_t = zoom_t

    def __len__(self) -> int:
        return self._n_frames

    def __getitem__(self, index: int) -> nib.Nifti1Image:
        if not 0 <= index < self._n_frames:
            raise IndexError(index)
        return self._get(index)

    def __iter__(self) -> Iterator[nib.Nifti1Image]:
        return (self._get(i) for i in range(self._n_frames))

    def map(self, fn: Callable[[nib.Nifti1Image], nib.Nifti1Image]) -> FrameSeries:
        """Return the series of ``fn(frame)``, computed when asked for."""
        return FrameSeries(
            self._n_frames, lambda i: fn(self._get(i)), self.files, self.zoom_t
        )


def read_input_frames(
    inputs: Sequence[PathLike[str] | str | nib.Nifti1Image],
    from_type: str,
    one_grid: bool = False,
) -> FrameSeries:
    """Split displacement maps or fields into single-frame images.

    Frames are in input order, and within each input in frame order. The data is
    read later, but gzipped files are checked for damage here.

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
    one_grid : bool, default False
        Whether the frames will form a series, and so must all have the same grid.

    Returns
    -------
    FrameSeries
        One image per frame: 3D ``(X, Y, Z)`` for maps and 4D
        ``(X, Y, Z, 3)`` for fields. Split frames keep the affine and header
        of the image they came from.

    Raises
    ------
    ValueError
        If an input does not have one of the accepted shapes for
        ``from_type``, or if ``one_grid`` is True and their grids differ.
    gzip.BadGzipFile
        If a gzipped input is damaged or cut short.
    """
    first: nib.Nifti1Image | None = None
    getters: list[Callable[[], nib.Nifti1Image]] = []
    files: list[Path] = []
    zooms_t: set[float] = set()
    checks: list[Callable[[], None]] = []

    def read(img: nib.Nifti1Image, index: tuple[Any, ...]) -> nib.Nifti1Image:
        data = np.asarray(_read_slice(img.dataobj, index))
        return nib.Nifti1Image(data, img.affine, img.header)

    for idx, source in enumerate(inputs):
        img = ensure_image(source)
        _require_real(img)
        label = (
            str(source) if not isinstance(source, nib.Nifti1Image) else f"input #{idx}"
        )
        if (filename := img.get_filename()) is not None:
            files.append(Path(filename))
        if from_type == "map":
            if img.ndim not in (3, 4):
                raise ValueError(
                    f"map input must be 3D or 4D; got shape {img.shape} for {label}"
                )
            series = img.ndim == 4
        else:  # field
            if img.ndim not in (4, 5) or img.shape[-1] != 3:
                raise ValueError(
                    "field input must be 4D (X,Y,Z,3) or 5D (X,Y,Z,T,3); "
                    f"got shape {img.shape} for {label}"
                )
            # ANTs/AFNI single = (X, Y, Z, 1, 3); series = (X, Y, Z, T, 3)
            series = img.ndim == 5
        checks.append(partial(_check_gzip, img.dataobj))
        if one_grid:
            if first is None:
                # its grid alone, so that no file is kept open
                empty = np.broadcast_to(np.float32(0), img.shape)
                first = nib.Nifti1Image(empty, img.affine)
            check_same_grid(first, img)
        if series:
            zooms_t.add(_frame_time(img))
            last = () if from_type == "map" else (slice(None),)
            getters += [
                partial(read, img, (..., i, *last)) for i in range(img.shape[3])
            ]
        else:
            # opened again when it is needed: an open compressed file has a
            # buffer of several MB, and there can be one file per frame
            getters.append(partial(ensure_image, source))
    # last, because each takes as long as decompressing the file
    for check in checks:
        check()
    zoom_t = zooms_t.pop() if len(zooms_t) == 1 else None
    return FrameSeries(len(getters), lambda i: getters[i](), files, zoom_t)


def select_frame(frames: FrameSeries, frame: int | None) -> FrameSeries:
    """Keep a single frame, or all of them.

    Parameters
    ----------
    frames : FrameSeries
        One image per frame.
    frame : int or None
        Index of the frame to keep. None keeps every frame.

    Returns
    -------
    FrameSeries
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
    return FrameSeries(1, lambda _i: frames[frame], frames.files)


def frame_to_itk_field(
    img: nib.Nifti1Image,
    in_type: str,
    in_format: str,
    axis: str | None,
    source: nib.Nifti1Image | None = None,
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
    source : nib.Nifti1Image or None, optional
        Image a field leads to. None stands for one on the grid of ``img``.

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
    if source is not None:
        return field_to_itk(img, in_format, source)
    return convert_warp(img, in_type=in_format, out_type="itk")


def check_same_grid(first: nib.Nifti1Image, frame: nib.Nifti1Image) -> None:
    """Raise a :class:`ValueError` if a frame cannot be in a series with the first."""
    shapes = first.shape[:3], frame.shape[:3]
    if shapes[0] != shapes[1]:
        raise ValueError(
            f"all frames must have the same shape; got {shapes[0]} and {shapes[1]}"
        )
    if not same_grid(frame, first):
        raise ValueError(
            "all frames of a series must be on the same grid, but their affines "
            "differ; process the files one at a time"
        )


def bundle_frames_to_field_series(
    frames: FrameSeries | Sequence[nib.Nifti1Image],
) -> nib.Nifti1Image:
    """Stack displacement-field frames into a 5D ``(X, Y, Z, T, 3)`` series.

    Parameters
    ----------
    frames : FrameSeries or Sequence[nibabel.Nifti1Image]
        At least one field frame, all on the same grid, ``(X, Y, Z, 3)`` or
        ``(X, Y, Z, 1, 3)``. Only one at a time is held in memory.

    Returns
    -------
    nibabel.Nifti1Image
        5D float32 image with the frames stacked along axis 3, using the
        affine and header of the first frame with its intent code set to
        vector.

    Raises
    ------
    ValueError
        If the frames differ in shape or grid.
    """

    def vectors(frame: nib.Nifti1Image) -> npt.NDArray[Any]:
        data = np.asarray(frame.dataobj)
        return data[..., 0, :] if data.ndim == 5 and data.shape[3] == 1 else data

    remaining = iter(frames)
    first = next(remaining)
    x, y, z, _ = vectors(first).shape
    # Held as a whole: a NIfTI file has all of the first component before the
    # second, so the frames cannot be appended to it one after the other.
    data = np.empty((x, y, z, len(frames), 3), dtype=np.float32, order="F")
    data[:, :, :, 0] = vectors(first)
    for t, frame in enumerate(remaining, 1):
        check_same_grid(first, frame)
        data[:, :, :, t] = vectors(frame)
    out = nib.Nifti1Image(data, first.affine, first.header)
    out.header.set_intent("vector", (), "")
    if (zoom_t := _zoom_t(frames)) is not None:
        out.header.set_zooms((*out.header.get_zooms()[:3], zoom_t, 1.0))
    _as_new_data(out)
    return out


def _zoom_t(frames: FrameSeries | Sequence[nib.Nifti1Image]) -> float | None:
    """Return the time between frames, or None if it is not known."""
    return frames.zoom_t if isinstance(frames, FrameSeries) else None


def _write_map_series(
    frames: FrameSeries | Sequence[nib.Nifti1Image], path: str
) -> None:
    """Write 3D frames as a 4D float32 ``(X, Y, Z, T)`` series, one at a time.

    The affine and header are those of the first frame.
    """
    remaining = iter(frames)
    first = next(remaining)
    writer = FrameWriter(
        path,
        (*first.shape, len(frames)),
        np.asarray(first.affine),
        _map_header(first.header),
        np.float32,
        zoom_t=_zoom_t(frames),
    )
    with writer:
        writer.write(np.asarray(first.dataobj))
        for frame in remaining:
            check_same_grid(first, frame)
            writer.write(np.asarray(frame.dataobj))


def _map_header(header: nib.Nifti1Header) -> nib.Nifti1Header:
    """Return a copy of a header for a map, with its intent code set to none.

    What it says about the values of the image it came from is left out. Maps may have
    inherited a vector intent from an upstream field operation, and other tools would
    misread them as a field.
    """
    header = header.copy()
    header.set_intent("none", (), "")
    _forget_old_data(header)
    return header


def _overwrites_input(
    frames: FrameSeries | Sequence[nib.Nifti1Image],
    out_paths: Sequence[PathLike[str] | str],
) -> bool:
    """Return whether an output path is a file that ``frames`` are read from."""
    if not isinstance(frames, FrameSeries):
        return False
    return _first_among(out_paths, frames.files) is not None


def check_outputs(
    n: int, out_paths: Sequence[PathLike[str] | str], out_type: str
) -> list[Path]:
    """Return the absolute paths of the files that ``n`` frames are written to.

    Call it before the processing, which would be lost if they cannot be written.

    Parameters
    ----------
    n : int
        Number of frames.
    out_paths : Sequence[os.PathLike[str] or str]
        Output paths as given: either one path, or one path per frame.
    out_type : str
        Output type, as for :func:`write_output`.

    Returns
    -------
    list[pathlib.Path]
        The paths, with ``.nii`` added to a name without extension.

    Raises
    ------
    ValueError
        If the number of paths is neither 1 nor ``n``, if a path is given twice, or
        if one cannot be written.
    """
    n_out = len(out_paths)
    if n_out != n and not (n_out == 1 and n > 1):
        raise ValueError(
            f"got {n_out} --output path(s) for {n} frame(s); must be 1 "
            f"(bundle into a single file) or {n} (one per frame)"
        )
    completed = [complete_path(Path(path).resolve()) for path in out_paths]
    check_distinct_paths(completed)
    return completed


def write_output(
    frames: FrameSeries | Sequence[nib.Nifti1Image],
    out_paths: Sequence[PathLike[str] | str],
    out_type: str,
) -> None:
    """Write frames either bundled into one file or as one file per frame.

    If a single output path is given for more than one frame, the frames are
    bundled into one series. If the number of output paths equals the number of
    frames, frame ``i`` is written to ``out_paths[i]``. Maps have their header
    intent code set to none. Everything is saved as floating point.

    A file is written under a temporary name in the same folder and put in place when
    it is complete. Each frame is read once and let go when it is written, except that a series
    of fields is put together in memory, and that everything is read before
    anything is written if a frame's file replaces an input.

    Parameters
    ----------
    frames : FrameSeries or Sequence[nibabel.Nifti1Image]
        Images to write, one per frame.
    out_paths : Sequence[os.PathLike[str] or str]
        Output file paths: either one path, or one path per frame.
    out_type : str
        Output type: ``"map"`` for scalar outputs (1-channel displacement
        maps or Jacobian determinants); any other value (normally
        ``"field"``) is treated as a 3-channel displacement field.

    Raises
    ------
    ValueError
        If the output paths cannot be used (see :func:`check_outputs`), or if the
        frames of a series differ in shape or grid.
    """
    out_paths = check_outputs(len(frames), out_paths, out_type)
    if len(out_paths) == 1 and len(frames) > 1:
        if out_type == "map":
            _write_map_series(frames, str(out_paths[0]))
        else:
            save_image(bundle_frames_to_field_series(frames), out_paths[0])
        return

    if _overwrites_input(frames, out_paths):
        # a frame that is read later may be in a file that is replaced by then
        frames = [
            # a copy, because an array that is mapped from a file keeps it open
            nib.Nifti1Image(np.asarray(img.dataobj).copy(), img.affine, img.header)
            for img in frames
        ]
    for path, img in zip(out_paths, frames, strict=True):
        header = _map_header(img.header) if out_type == "map" else img.header
        # a copy: the frame may be the caller's own image
        img = nib.Nifti1Image(np.asarray(img.dataobj), img.affine, header)
        _as_new_data(img)
        save_image(img, path)
