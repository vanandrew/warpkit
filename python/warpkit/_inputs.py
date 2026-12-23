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
from typing import Any, Protocol

import nibabel as nib
import numpy as np
import numpy.typing as npt
from nibabel.arrayproxy import ArrayProxy

from ._dataobj import _read_slice
from ._progress import Stage

logger = logging.getLogger(__name__)


class _FileData(Protocol):
    """The attributes of nibabel's ``ArrayProxy`` used here, which it leaves untyped."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    @property
    def offset(self) -> int: ...
    @property
    def slope(self) -> float: ...
    @property
    def inter(self) -> float: ...
    @property
    def order(self) -> str | None: ...


def _require_affines(imgs: Sequence[nib.Nifti1Image]) -> None:
    """Raise a :class:`ValueError` if an image has no affine."""
    if any(img.affine is None for img in imgs):
        raise ValueError("All input images must have a non-None affine.")


def _same_affine(a: nib.Nifti1Image, b: nib.Nifti1Image) -> bool:
    """Return whether two images have the same affine, to within 1e-3."""
    if a.affine is None or b.affine is None:
        return False
    return np.allclose(a.affine, b.affine, rtol=1e-3, atol=1e-3)


def _check_echo_times(tes: Sequence[float] | npt.NDArray[np.floating[Any]]) -> None:
    """Raise a :class:`ValueError` unless there are two or more echo times, all different."""
    if len(tes) < 2:
        raise ValueError(f"at least two echoes are needed; got {len(tes)}")
    if len(np.unique(tes)) < len(tes):
        listed = ", ".join(f"{te:g}" for te in tes)
        raise ValueError(f"every echo must have its own echo time; got {listed} ms")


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


def _select_frames(
    imgs: list[nib.Nifti1Image], frames: list[int] | None
) -> list[nib.Nifti1Image]:
    """Return images holding only the requested frames, as 4D.

    A 3D image is treated as a single frame and gains a trailing frame axis
    of length 1. With ``frames`` None, every frame is kept and 4D images are
    returned unchanged.

    Parameters
    ----------
    imgs : list[nibabel.Nifti1Image]
        3D ``(x, y, z)`` or 4D ``(x, y, z, n_frames)`` images.
    frames : list[int] or None
        Indices of the frames to keep, in output order. None keeps every
        frame.

    Returns
    -------
    list[nibabel.Nifti1Image]
        4D images whose frame ``i`` is input frame ``frames[i]``.
    """
    selected: list[nib.Nifti1Image] = []
    data: npt.NDArray[Any]
    for img in imgs:
        if img.ndim == 3:
            frame_list = frames if frames is not None else [0]
            data = np.asanyarray(img.dataobj)[..., np.newaxis][..., frame_list]
        elif frames is None:
            selected.append(img)
            continue
        else:
            data = np.stack(
                [_read_slice(img.dataobj, (..., f)) for f in frames], axis=-1
            )
        selected.append(nib.Nifti1Image(data, img.affine, img.header))
    return selected


def _gzipped_source(img: nib.Nifti1Image) -> tuple[str | Path, _FileData] | None:
    """Return the gzipped file an image reads and its proxy, or None if there is none."""
    proxy = img.dataobj
    if type(proxy) is not ArrayProxy:
        return None
    file_like = proxy.file_like
    if not isinstance(file_like, str | Path) or not str(file_like).endswith(".gz"):
        return None
    return file_like, proxy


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
        if (source := _gzipped_source(img)) is not None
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
            with gzip.open(source, "rb") as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            spec = (proxy.shape, proxy.dtype, proxy.offset, proxy.slope, proxy.inter)
            new_proxy = ArrayProxy(str(path), spec, order=proxy.order)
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
