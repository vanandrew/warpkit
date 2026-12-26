"""Prepare the input images of MEDIC: checks, frame selection, decompression."""

import gzip
import logging
import math
import shutil
import tempfile
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from ._dataobj import (
    _gzipped_source,
    _naming_damaged_gzip,
    _read_from,
    _require_grid,
    _require_real,
    _Sliceable,
    _zero_non_finite,
)
from ._progress import Stage

logger = logging.getLogger(__name__)


def _check_images(imgs: Sequence[nib.Nifti1Image]) -> None:
    """Raise a :class:`ValueError` if an image has no valid grid or real numbers."""
    _require_real(*imgs)
    if any(img.affine is None for img in imgs):
        raise ValueError("All input images must have a non-None affine.")
    _require_grid(*imgs)


def _same_affine(a: nib.Nifti1Image, b: nib.Nifti1Image) -> bool:
    """Return whether two images have the same affine, to within 1e-3."""
    if a.affine is None or b.affine is None:
        return False
    return np.allclose(a.affine, b.affine, rtol=1e-3, atol=1e-3)


def _check_echo_times(tes: Sequence[float] | npt.NDArray[np.floating[Any]]) -> None:
    """Raise a :class:`ValueError` unless there are two or more echo times, all different.

    They must also be valid; see :func:`_check_echo_time_values`.
    """
    if len(tes) < 2:
        raise ValueError(f"at least two echoes are needed; got {len(tes)}")
    _check_echo_time_values(tes)
    if len(np.unique(tes)) < len(tes):
        raise ValueError(
            f"every echo must have its own echo time; got {_list_times(tes)}"
        )


def _check_echo_time_values(
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
) -> None:
    """Raise a :class:`ValueError` unless all echo times are finite and above 0."""
    if not all(math.isfinite(te) and te > 0 for te in tes):
        raise ValueError(
            f"echo times must be finite and above 0; got {_list_times(tes)}"
        )


def _warn_unlikely_echo_times(
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
) -> None:
    """Log a warning if the echo times, in ms, look like they had another unit."""
    if any(0 < te < 0.1 for te in tes):
        logger.warning(
            "tes are unusually small. Your inputs may be incorrect. Did you forget to convert to ms?"
        )
    elif any(te >= 1000 for te in tes):
        logger.warning(
            "the echo times are %s, which is unusually long. Your inputs may be "
            "incorrect. EchoTime in a metadata sidecar must be in seconds, and echo "
            "times given directly in ms",
            _list_times(tes),
        )


def _list_times(tes: Sequence[float] | npt.NDArray[np.floating[Any]]) -> str:
    """Return echo times as text."""
    return ", ".join(f"{te:g}" for te in tes) + " ms"


def _check_frames(frames: Sequence[int] | None, img: nib.Nifti1Image) -> None:
    """Raise a :class:`ValueError` if ``frames`` is empty or not all in ``img``.

    None stands for every frame. A 3D image has one frame.
    """
    if frames is None:
        return
    if len(frames) == 0:
        raise ValueError("frames is empty; give at least one, or None for all")
    n_frames = img.shape[3] if img.ndim > 3 else 1
    outside = [int(f) for f in frames if not -n_frames <= f < n_frames]
    if outside:
        raise ValueError(
            f"frames {outside} are out of range; the images have {n_frames} frame(s)"
        )


def _check_unwrap_settings(automask_dilation: int, temporal_threshold: float) -> None:
    """Raise a :class:`ValueError` if a setting of the unwrapping is out of range."""
    if automask_dilation < 0:
        raise ValueError(
            f"automask_dilation must be 0 voxels or more; got {automask_dilation}"
        )
    # nothing correlates better than a frame with itself, at 1
    if not -1 <= temporal_threshold < 1:
        raise ValueError(
            f"temporal_threshold must be at least -1 and below 1; got "
            f"{temporal_threshold:g}"
        )


def _check_mask(
    mask: nib.Nifti1Image | SimpleNamespace | None, img: nib.Nifti1Image
) -> None:
    """Raise a :class:`ValueError` if a mask does not fit an image.

    It must have the grid of the image, and one frame or as many as the image.
    """
    if mask is None:
        return
    _require_real(mask)
    shape = tuple(mask.dataobj.shape)
    n_frames = img.shape[3] if img.ndim > 3 else 1
    grid = img.shape[:3]
    if shape not in (grid, (*grid, 1), (*grid, n_frames)):
        raise ValueError(
            f"mask has shape {shape}, which does not fit images of shape {img.shape}"
        )
    if isinstance(mask, nib.Nifti1Image) and not _same_affine(mask, img):
        raise ValueError("mask has another affine than the images")


def _mask_series(
    mask: nib.Nifti1Image | SimpleNamespace, img: nib.Nifti1Image
) -> _Sliceable:
    """Return the data of a mask with a frame axis, repeating a single frame.

    ``img`` is the 4D image it is for; see :func:`_check_mask`.
    """
    shape = tuple(mask.dataobj.shape)
    if len(shape) > 3 and shape[3] > 1:
        return mask.dataobj
    volume = _zero_non_finite(np.asarray(mask.dataobj).reshape(shape[:3]))
    if not volume.any():
        raise ValueError("mask is empty: all its values are 0")
    return np.broadcast_to(volume[..., np.newaxis], img.shape)


def _as_series(imgs: list[nib.Nifti1Image]) -> list[nib.Nifti1Image]:
    """Return 3D images as 4D ones of a single frame, and 4D images unchanged."""
    return [
        nib.Nifti1Image(
            np.asanyarray(img.dataobj)[..., np.newaxis], img.affine, img.header
        )
        if img.ndim == 3
        else img
        for img in imgs
    ]


@contextmanager
def _decompressed_inputs(
    imgs: Sequence[nib.Nifti1Image], n_cpus: int
) -> Generator[list[nib.Nifti1Image]]:
    """Give gzipped images an uncompressed copy of their data for the duration.

    MEDIC reads every magnitude frame three times (unwrapping, the temporal
    consistency check and the field-map fit) and every phase frame once. Read
    from a ``.nii.gz``, each of those reads decompresses the frame again. This
    decompresses each gzipped file once, into a temporary directory, and
    returns images that read the same bytes from there: their data proxies
    keep the shape, dtype, offset and scaling of the originals, and their
    affines and headers are the originals', so the arrays read are identical.

    Images that are not file-backed ``.nii.gz`` images are returned unchanged,
    and so is everything when the temporary directory lacks the space.

    Parameters
    ----------
    imgs : Sequence[nibabel.Nifti1Image]
        Input images.
    n_cpus : int
        Number of files decompressed at once.

    Yields
    ------
    list[nibabel.Nifti1Image]
        The images, in the same order. The uncompressed copies are deleted
        when the context exits, so the images must not be read after that.
    """
    gzipped = {
        i: source
        for i, img in enumerate(imgs)
        if (source := _gzipped_source(img.dataobj)) is not None
    }
    if not gzipped:
        yield list(imgs)
        return
    with tempfile.TemporaryDirectory(prefix="warpkit-") as tmp:
        needed = 0
        for _, proxy in gzipped.values():
            needed += proxy.offset + math.prod(proxy.shape) * proxy.dtype.itemsize
        free = shutil.disk_usage(tmp).free
        # leave room for whatever else wants the temporary directory
        if needed > free // 2:
            logger.info(
                "Not decompressing inputs: %d bytes needed, %d free in %s",
                needed,
                free,
                tmp,
            )
            yield list(imgs)
            return

        def decompress(i: int) -> nib.Nifti1Image:
            source, proxy = gzipped[i]
            path = Path(tmp) / f"{i}.nii"
            with (
                _naming_damaged_gzip(source),
                gzip.open(source, "rb") as src,
                open(path, "wb") as dst,
            ):
                shutil.copyfileobj(src, dst, 1 << 22)
            new_proxy = _read_from(str(path), proxy)
            return nib.Nifti1Image(new_proxy, imgs[i].affine, imgs[i].header)

        out = list(imgs)
        with (
            Stage("Decompressing inputs", len(gzipped), "files") as stage,
            ThreadPoolExecutor(max(1, min(n_cpus, len(gzipped)))) as pool,
        ):
            for i, img in zip(gzipped, pool.map(decompress, gzipped), strict=True):
                out[i] = img
                stage.step()
        yield out
