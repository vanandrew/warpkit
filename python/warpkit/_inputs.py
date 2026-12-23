"""Prepare the input images of MEDIC: checks, frame selection, decompression."""

import gzip
import logging
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
from nibabel.arrayproxy import ArrayProxy


def _require_affines(imgs: Sequence[nib.Nifti1Image]) -> None:
    """Raise a :class:`ValueError` if an image has no affine."""
    if any(img.affine is None for img in imgs):
        raise ValueError("All input images must have a non-None affine.")


def _same_affine(a: nib.Nifti1Image, b: nib.Nifti1Image) -> bool:
    """Return whether two images have the same affine, to within 1e-3."""
    return np.allclose(
        cast(np.ndarray, a.affine), cast(np.ndarray, b.affine), rtol=1e-3, atol=1e-3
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
    selected = []
    for img in imgs:
        if img.ndim == 3:
            frame_list = frames if frames is not None else [0]
            data = np.asanyarray(img.dataobj)[..., np.newaxis][..., frame_list]
        elif frames is None:
            selected.append(img)
            continue
        else:
            data = np.stack([img.dataobj[..., f] for f in frames], axis=-1)
        selected.append(nib.Nifti1Image(data, img.affine, img.header))
    return selected


def _gzipped_proxy(img: nib.Nifti1Image) -> ArrayProxy | None:
    """Return the image's data proxy if it reads a gzipped file, else None."""
    proxy = img.dataobj
    if type(proxy) is not ArrayProxy:
        return None
    file_like = proxy.file_like
    if not isinstance(file_like, str | Path) or not str(file_like).endswith(".gz"):
        return None
    return proxy


@contextmanager
def _decompressed_inputs(
    imgs: Sequence[nib.Nifti1Image], n_cpus: int
) -> Iterator[list[nib.Nifti1Image]]:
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
    proxies = [_gzipped_proxy(img) for img in imgs]
    gzipped = [i for i, p in enumerate(proxies) if p is not None]
    if not gzipped:
        yield list(imgs)
        return
    with tempfile.TemporaryDirectory(prefix="warpkit-") as tmp:
        needed = 0
        for i in gzipped:
            proxy = cast(ArrayProxy, proxies[i])
            needed += proxy.offset + int(np.prod(proxy.shape)) * proxy.dtype.itemsize
        free = shutil.disk_usage(tmp).free
        # leave room for whatever else wants the temporary directory
        if needed > free // 2:
            logging.info(
                "Not decompressing inputs: %d bytes needed, %d free in %s",
                needed,
                free,
                tmp,
            )
            yield list(imgs)
            return

        def decompress(i: int) -> nib.Nifti1Image:
            proxy = cast(ArrayProxy, proxies[i])
            path = Path(tmp) / f"{i}.nii"
            with gzip.open(proxy.file_like, "rb") as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            spec = (proxy.shape, proxy.dtype, proxy.offset, proxy.slope, proxy.inter)
            new_proxy = ArrayProxy(str(path), spec, order=proxy.order)
            return nib.Nifti1Image(new_proxy, imgs[i].affine, imgs[i].header)

        out = list(imgs)
        with ThreadPoolExecutor(max(1, min(n_cpus, len(gzipped)))) as pool:
            for i, img in zip(gzipped, pool.map(decompress, gzipped), strict=True):
                out[i] = img
        yield out
