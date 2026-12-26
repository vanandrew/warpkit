"""Shared input and acquisition-metadata helpers for the warpkit scripts.

Provides helpers to:

* coerce user-supplied images (``Path`` / ``str`` / ``Nifti1Image``) into
  ``Nifti1Image`` objects,
* load echo times, total readout time and phase-encoding direction from
  BIDS-style JSON sidecars,
* resolve those acquisition parameters from either sidecars or direct
  arguments (the "``--metadata`` or direct arguments, not both" rule shared
  by ``wk-medic``, ``wk-unwrap-phase`` and ``wk-compute-fieldmap``),
* leave out trailing noise frames,
* log what is about to be processed.

Validation errors are raised as :class:`ValueError`.
"""

# The CLI shims forward ``ValueError`` to ``parser.error`` so the user-visible
# behaviour (``SystemExit(2)``) is preserved.

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from os import PathLike
from typing import Any

import nibabel as nib
from nibabel.brikhead import AFNIImage
from nibabel.spatialimages import HeaderDataError
from nibabel.tripwire import TripWireError

from warpkit import __version__
from warpkit._core import thread_count
from warpkit._dataobj import _require_grid
from warpkit._fieldmaps import _validate_acquisition
from warpkit._progress import count_of

logger = logging.getLogger(__name__)


def _units(img: object) -> tuple[str, str] | None:
    """Return the units of space and time of a format that nibabel copies none from."""
    if isinstance(img, nib.MGHImage):
        return "mm", "msec"
    if isinstance(img, AFNIImage):
        header: Any = img.header
        codes = {77001: "msec", 77002: "sec"}
        return "mm", codes.get(header.info.get("TAXIS_NUMS", (0, 0, 0))[2], "unknown")
    return None


def ensure_image(x: PathLike[str] | str | nib.Nifti1Image) -> nib.Nifti1Image:
    """Return an in-memory image, loading it from disk if given a path.

    Parameters
    ----------
    x : os.PathLike[str] or str or nibabel.Nifti1Image
        Path to an image file, or an already-loaded image.

    Returns
    -------
    nibabel.Nifti1Image
        ``x`` itself if it is already an image, otherwise the image loaded
        with :func:`nibabel.load`.

    Raises
    ------
    ValueError
        If the image has fewer than 3 dimensions or no valid affine, or if its header
        or compression is not supported.
    """
    try:
        img = x if isinstance(x, nib.Nifti1Image) else nib.load(str(x))
        if not isinstance(img, nib.Nifti1Image):
            # another format (a .hdr/.img pair, MGH) becomes NIfTI-1 with the same data
            units = _units(img)
            img = nib.Nifti1Image.from_image(img)
            if units is not None:
                img.header.set_xyzt_units(*units)
    except (HeaderDataError, TripWireError) as error:
        name = "an image" if isinstance(x, nib.Nifti1Image) else x
        raise ValueError(f"cannot read {name}: {error}") from error
    _require_grid(img)
    return img


def ensure_images(
    xs: Sequence[PathLike[str] | str | nib.Nifti1Image],
) -> list[nib.Nifti1Image]:
    """Return in-memory images, loading any that are given as paths.

    Parameters
    ----------
    xs : Sequence[os.PathLike[str] or str or nibabel.Nifti1Image]
        Paths to image files and/or already-loaded images.

    Returns
    -------
    list[nibabel.Nifti1Image]
        One image per element of ``xs``, in the same order (see
        :func:`ensure_image`).
    """
    return [ensure_image(x) for x in xs]


def log_inputs(
    echoes: Sequence[nib.Nifti1Image], frames: Sequence[int] | None = None
) -> None:
    """Log the warpkit version and the size of the input.

    Parameters
    ----------
    echoes : Sequence[nibabel.Nifti1Image]
        One 3D or 4D image per echo.
    frames : Sequence[int] or None, optional
        Indices of the frames to be processed. None stands for all.
    """
    if frames is not None:
        n_frames = len(frames)
    else:
        n_frames = echoes[0].shape[3] if echoes and echoes[0].ndim > 3 else 1
    logger.info(
        "warpkit %s | %d %s, %s, %s",
        __version__,
        len(echoes),
        "echo" if len(echoes) == 1 else "echoes",
        count_of(n_frames, "frames"),
        count_of(thread_count(), "CPUs"),
    )


def _seconds(metadata: dict[str, Any], key: str, path: PathLike[str] | str) -> float:
    """Return a time from a sidecar, whose ``path`` is for the error messages."""
    value = metadata.get(key)
    if value is None:
        raise ValueError(f"metadata sidecar is missing required key: {key!r} ({path}).")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"metadata sidecar has {value!r} for {key!r}, not a number ({path})."
        ) from None


def load_acquisition_from_metadata(
    metadata_paths: Sequence[PathLike[str] | str],
    *,
    require_trt_pe: bool = True,
) -> tuple[list[float], float | None, str | None]:
    """Read acquisition parameters from BIDS-style JSON sidecars.

    ``EchoTime`` is read from every sidecar (one per echo) and converted from
    seconds to milliseconds. ``TotalReadoutTime`` and
    ``PhaseEncodingDirection`` are read from the first sidecar only, and only
    when ``require_trt_pe`` is True.

    Parameters
    ----------
    metadata_paths : Sequence[os.PathLike[str] or str]
        Paths to the JSON sidecars, one per echo, in echo order.
    require_trt_pe : bool, default True
        Whether to read and require ``TotalReadoutTime`` and
        ``PhaseEncodingDirection``. Set to False when only echo times are
        needed, so sidecars without those keys are accepted.

    Returns
    -------
    tes : list[float]
        Echo times in milliseconds, one per sidecar.
    total_readout_time : float or None
        ``TotalReadoutTime`` in seconds from the first sidecar, or None when
        ``require_trt_pe`` is False.
    phase_encoding_direction : str or None
        ``PhaseEncodingDirection`` from the first sidecar (for example
        ``"j-"``), or None when ``require_trt_pe`` is False.

    Raises
    ------
    ValueError
        If no sidecar is given, if any is not a JSON object or lacks ``EchoTime``, or if
        ``require_trt_pe`` is True and the first sidecar lacks
        ``TotalReadoutTime`` or ``PhaseEncodingDirection`` or has an invalid value
        for either.
    """
    if not metadata_paths:
        raise ValueError("no metadata sidecar given")
    metadatas: list[dict[str, Any]] = []
    for j in metadata_paths:
        try:
            with open(j) as f:
                metadata: Any = json.load(f)
        except ValueError as e:
            raise ValueError(f"metadata sidecar is not valid JSON: {e} ({j}).") from e
        if not isinstance(metadata, dict):
            raise ValueError(f"metadata sidecar is not a JSON object ({j}).")
        metadatas.append(metadata)  # pyright: ignore[reportUnknownArgumentType]
    tes_ms = [
        _seconds(m, "EchoTime", path) * 1000
        for m, path in zip(metadatas, metadata_paths, strict=True)
    ]
    if not require_trt_pe:
        return tes_ms, None, None
    missing = [
        k
        for k in ("TotalReadoutTime", "PhaseEncodingDirection")
        if metadatas[0].get(k) is None
    ]
    if missing:
        raise ValueError(
            "metadata sidecar is missing required key(s): "
            f"{', '.join(repr(k) for k in missing)} ({metadata_paths[0]})."
        )
    trt = _seconds(metadatas[0], "TotalReadoutTime", metadata_paths[0])
    ped = str(metadatas[0]["PhaseEncodingDirection"])
    try:
        _validate_acquisition(ped, trt)
    except ValueError as e:
        raise ValueError(f"invalid metadata sidecar {metadata_paths[0]}: {e}") from None
    return tes_ms, trt, ped


def resolve_acquisition(
    *,
    metadata: Sequence[PathLike[str] | str] | None,
    tes: Sequence[float] | None,
    total_readout_time: float | None = None,
    phase_encoding_direction: str | None = None,
    require_trt_pe: bool = True,
) -> tuple[list[float], float | None, str | None]:
    """Resolve acquisition parameters from either BIDS sidecars or direct arguments.

    Exactly one source must be used: either ``metadata``, or all of the
    direct arguments (``tes``, plus ``total_readout_time`` and
    ``phase_encoding_direction`` when ``require_trt_pe`` is True). Error
    messages name the corresponding CLI flags (``--metadata``, ``--TEs``,
    ``--total-readout-time``, ``--phase-encoding-direction``).

    Parameters
    ----------
    metadata : Sequence[os.PathLike[str] or str] or None
        Paths to BIDS-style JSON sidecars, one per echo, read with
        :func:`load_acquisition_from_metadata`; or None to use the direct
        arguments.
    tes : Sequence[float] or None
        Echo times in milliseconds, or None when ``metadata`` is given.
    total_readout_time : float or None, optional
        Total readout time in seconds, or None when ``metadata`` is given.
        Not checked when ``require_trt_pe`` is False.
    phase_encoding_direction : str or None, optional
        Phase-encoding direction, or None when ``metadata`` is given. Not
        checked when ``require_trt_pe`` is False.
    require_trt_pe : bool, default True
        Whether the total readout time and phase-encoding direction are
        required. Set to False when only echo times are needed.

    Returns
    -------
    tes : list[float]
        Echo times in milliseconds.
    total_readout_time : float or None
        Total readout time in seconds. When ``metadata`` is given and
        ``require_trt_pe`` is False this is None; when the direct arguments
        are used it is the ``total_readout_time`` argument unchanged.
    phase_encoding_direction : str or None
        Phase-encoding direction. When ``metadata`` is given and
        ``require_trt_pe`` is False this is None; when the direct arguments
        are used it is the ``phase_encoding_direction`` argument unchanged.

    Raises
    ------
    ValueError
        If ``metadata`` is given together with any of the checked direct
        arguments, if ``metadata`` is None and any checked direct argument is
        missing, or if a sidecar lacks a required key.
    """
    # Error messages use the dash-form CLI flags so CLI tests match; library
    # callers (e.g. nipype) see the same text via ``ValueError``.
    flag_map = {
        "tes": "--TEs",
        "total_readout_time": "--total-readout-time",
        "phase_encoding_direction": "--phase-encoding-direction",
    }
    if require_trt_pe:
        direct_vals = {
            "tes": tes,
            "total_readout_time": total_readout_time,
            "phase_encoding_direction": phase_encoding_direction,
        }
    else:
        direct_vals = {"tes": tes}
    direct_supplied = [k for k, v in direct_vals.items() if v is not None]

    if metadata is not None and direct_supplied:
        names = ", ".join(flag_map[k] for k in direct_supplied)
        raise ValueError(
            f"--metadata is mutually exclusive with {names}; pass one or the "
            "other, not both."
        )
    if metadata is None and len(direct_supplied) != len(direct_vals):
        if require_trt_pe:
            missing = [flag_map[k] for k in direct_vals if k not in direct_supplied]
            raise ValueError(
                "either --metadata or all of --TEs, --total-readout-time, and "
                f"--phase-encoding-direction must be provided (missing: {', '.join(missing)})."
            )
        raise ValueError("either --metadata or --TEs must be provided.")

    if metadata is not None:
        return load_acquisition_from_metadata(metadata, require_trt_pe=require_trt_pe)

    return list(tes or []), total_readout_time, phase_encoding_direction


def frames_without_noise(images: Sequence[nib.Nifti1Image], n: int) -> list[int] | None:
    """Return the indices of all but the last ``n`` frames.

    Pass them on as ``frames``, so that each frame is only read when its turn
    comes. Cutting the images instead would hold whole series in memory, as
    float64 where the file has a scale factor.

    Parameters
    ----------
    images : Sequence[nibabel.Nifti1Image]
        Images with the same number of frames. When ``n`` is greater than 0,
        each must be 4D with more than ``n`` frames.
    n : int
        Number of trailing frames to leave out (for example noise frames). Must
        be non-negative.

    Returns
    -------
    list[int] or None
        Indices of the frames to keep, or None, for all, when ``n`` is 0.

    Raises
    ------
    ValueError
        If ``n`` is negative, or if ``n`` is greater than 0 and any image is
        not 4D or has ``n`` or fewer frames.
    """
    if n == 0:
        return None
    if n < 0:
        raise ValueError(f"noise_frames must be non-negative; got {n}.")
    for idx, img in enumerate(images):
        if img.ndim != 4:
            raise ValueError(
                f"noise_frames={n} requires 4D images; image #{idx} has "
                f"ndim={img.ndim}."
            )
        n_frames = img.shape[-1]
        if n >= n_frames:
            raise ValueError(
                f"noise_frames={n} would leave 0 frames in image #{idx} "
                f"(has {n_frames} frame(s))."
            )
    logger.info("Leaving out the last %s of each file", count_of(n, "frames"))
    return list(range(images[0].shape[-1] - n))
