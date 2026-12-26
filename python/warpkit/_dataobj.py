"""Typed access to image data, which nibabel leaves partly unannotated."""

from __future__ import annotations

import gzip
import os
import zlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import EllipsisType, SimpleNamespace, TracebackType
from typing import Any, Protocol

import nibabel as nib
import numpy as np
import numpy.typing as npt
from nibabel.arrayproxy import ArrayProxy

type _Index = int | slice | EllipsisType


class _Sliceable(Protocol):
    """What is needed of an image's data: an array, or a proxy for a file.

    nibabel's own protocol does not say what type its arrays hold.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...
    def __getitem__(
        self, index: _Index | tuple[_Index, ...], /
    ) -> npt.NDArray[Any]: ...


class _HasDataType(Protocol):
    """An image or header, whose data type nibabel leaves untyped."""

    def get_data_dtype(self) -> np.dtype[Any]: ...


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


def _data_dtype(source: _HasDataType) -> np.dtype[Any]:
    """Return the data type an image is stored in, with its byte order."""
    return source.get_data_dtype()


def _read_slice(
    dataobj: _Sliceable, index: _Index | tuple[_Index, ...]
) -> npt.NDArray[Any]:
    """Return ``dataobj[index]``, reading only that part of a file on disk.

    Parameters
    ----------
    dataobj : numpy.ndarray or nibabel.arrayproxy.ArrayProxy
        Data of an image, ``img.dataobj``: an array, or a proxy for a file.
    index : int, slice, Ellipsis or tuple of these
        Part to read; ``(..., t)`` is frame ``t`` of a 4D image.

    Returns
    -------
    numpy.ndarray
        The values, scaled as the header says, in the image's own dtype.

    Raises
    ------
    ValueError
        If the file is cut short.
    """
    try:
        return dataobj[index]
    except (ValueError, OSError) as error:
        # For a file that is cut short, nibabel raises a ValueError that does not
        # name it, or an OSError. Those of the operating system have a number.
        path = _source_file(dataobj)
        if path is None or getattr(error, "errno", None) is not None:
            raise
        raise ValueError(f"cannot read {path}: {error}") from error


@contextmanager
def _naming_damaged_gzip(path: os.PathLike[str] | str) -> Iterator[None]:
    """Name the gzipped file ``path`` in the error if it is cut short or damaged.

    Raises
    ------
    gzip.BadGzipFile
        In place of the errors of ``gzip`` and ``zlib``, which do not name it.
    """
    try:
        yield
    except (EOFError, gzip.BadGzipFile, zlib.error) as error:
        raise gzip.BadGzipFile(f"{path} is damaged or cut short ({error})") from error


def _require_real(*images: nib.Nifti1Image | SimpleNamespace) -> None:
    """Raise a :class:`ValueError` unless voxels hold one real number each.

    Reading a complex image as floating point would leave out its imaginary part.
    """
    for img in images:
        dtype = getattr(img.dataobj, "dtype", None)
        if isinstance(dtype, np.dtype) and dtype.kind not in "biuf":
            raise ValueError(
                f"cannot use an image of type {dtype}: its voxels must hold one real "
                "number each"
            )


def _require_grid(*images: nib.Nifti1Image) -> None:
    """Raise a :class:`ValueError` unless images are 3D or more with a valid affine.

    An affine is valid if it gives every voxel a place of its own.
    """
    for img in images:
        file = _source_file(img.dataobj)
        name = "an image" if file is None else str(file)
        if len(img.shape) < 3:
            raise ValueError(f"{name} must have 3 dimensions or more; got {img.shape}")
        if img.affine is None:
            raise ValueError(f"{name} has no affine")
        affine = np.asarray(img.affine, dtype=np.float64)
        if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) < 3:
            raise ValueError(
                f"{name} has an affine that cannot be used: {affine[:3].tolist()}"
            )


def _frame_time(img: nib.Nifti1Image) -> float:
    """Return the time between the frames of a series, or 0 if its header has none."""
    # nibabel refuses to write a negative one; 0 also replaces NaN
    return max(0.0, float(np.asarray(img.header.get_zooms())[3]))


def _source_file(dataobj: object) -> Path | None:
    """Return the file that ``img.dataobj`` reads, or None for other data."""
    if not isinstance(dataobj, ArrayProxy):
        return None
    file_like: object = getattr(dataobj, "file_like", None)
    return Path(file_like) if isinstance(file_like, str | Path) else None


def _file_identity(path: os.PathLike[str] | str) -> tuple[int, int] | None:
    """Return what tells a file from all others on the computer, or None if missing."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def _first_among(
    paths: Iterable[os.PathLike[str] | str], files: Iterable[os.PathLike[str] | str]
) -> Path | None:
    """Return the first of ``paths`` that is one of ``files``, or None.

    Files are told apart by what is on the disk, not by name: links and, where the
    file system ignores case, names in another case lead to the same one.
    """
    known = {_file_identity(file) for file in files} - {None}
    return next((Path(path) for path in paths if _file_identity(path) in known), None)


def _gzipped_source(dataobj: object) -> tuple[Path, _FileData] | None:
    """Return the gzipped file that ``img.dataobj`` reads and its proxy, or None.

    None also for the proxies of other formats, such as AFNI's, which has a scale
    factor for each frame: :func:`_read_from` cannot make another like them.
    """
    path = _gzipped_file(dataobj)
    if path is None or type(dataobj) is not ArrayProxy:
        return None
    return path, dataobj


def _gzipped_file(dataobj: object) -> Path | None:
    """Return the gzipped file that ``img.dataobj`` reads, or None for other data."""
    path = _source_file(dataobj)
    return path if path is not None and path.suffix.lower() == ".gz" else None


def _check_gzip(dataobj: object) -> None:
    """Read a gzipped file that ``img.dataobj`` reads to its end, to compare its checksum.

    nibabel stops at the last voxel, which is before the checksum. Does nothing for
    other data. :class:`FrameReader` compares it by itself.

    Raises
    ------
    gzip.BadGzipFile
        If the file is damaged or cut short.
    """
    if (path := _gzipped_file(dataobj)) is None:
        return
    with _naming_damaged_gzip(path), gzip.GzipFile(path, "rb") as file:
        while file.read(1 << 20):
            pass


def _read_from(file: str | gzip.GzipFile, proxy: _FileData) -> ArrayProxy:
    """Return a proxy that reads what ``proxy`` does from another copy of its file."""
    spec = (proxy.shape, proxy.dtype, proxy.offset, proxy.slope, proxy.inter)
    return ArrayProxy(file, spec, order=proxy.order)


class FrameReader:
    """Read the frames of an image, each once and in about their order in the file.

    nibabel reads a ``.nii.gz`` through ``indexed_gzip``, which notes how to
    resume in the middle of the file. Without that, decompression takes less than
    half the time, but only goes forward. So this decompresses the file from start
    to end, and sets aside frames that it passes on the way to the one asked for.

    Any thread may read. While one decompresses, others that need the same file
    wait. Use it as a context manager if not every frame may be read: when the block
    ends without an error, the rest of the file is read to compare its checksum. Or
    call :meth:`close`, which only closes the file.

    Parameters
    ----------
    dataobj : numpy.ndarray or nibabel.arrayproxy.ArrayProxy
        Data of a 3D or 4D image, ``img.dataobj``. A 3D image is one frame. Only
        gzipped files are treated as described; other data is read directly. Gzipped
        files of AFNI are too, after their checksum was compared.

    Raises
    ------
    gzip.BadGzipFile
        If a gzipped file of AFNI is damaged or cut short.
    """

    def __init__(self, dataobj: _Sliceable) -> None:
        self._dataobj = dataobj
        self._source = _gzipped_source(dataobj)
        if self._source is None:
            _check_gzip(dataobj)
        self._is_series = len(dataobj.shape) > 3
        self._n_frames = dataobj.shape[3] if self._is_series else 1
        self._lock = Lock()
        self._file: gzip.GzipFile | None = None
        self._next = 0
        self._passed: dict[int, npt.NDArray[Any]] = {}

    def read(self, i: int) -> npt.NDArray[Any]:
        """Return frame ``i``, as :func:`_read_slice` does.

        Asking for a frame again works, but decompresses the file up to there once
        more.

        Raises
        ------
        gzip.BadGzipFile
            If a gzipped file is cut short or damaged. Its checksum is compared
            when the last frame is read, or else at the end of the ``with`` block.
        """
        if self._source is None:
            return self._frame(self._dataobj, i)
        with self._lock, _naming_damaged_gzip(self._source[0]):
            if i in self._passed:
                return self._passed.pop(i)
            if self._file is None:
                path, proxy = self._source
                self._file = gzip.GzipFile(path, "rb")
                self._dataobj = _read_from(self._file, proxy)
            while self._next < i:
                self._passed[self._next] = self._frame(self._dataobj, self._next)
                self._next += 1
            frame = self._frame(self._dataobj, i)
            self._next = max(self._next, i + 1)
            if self._next == self._n_frames:
                self._read_to_end()
            return frame

    def close(self) -> None:
        """Close the file and forget frames that were set aside."""
        with self._lock:
            self._close_file()
            self._passed.clear()
            self._next = 0

    def _read_to_end(self) -> None:
        """Read the rest of the file, where its checksum is compared, and close it."""
        if self._file is not None:
            while self._file.read(1 << 20):
                pass
        self._close_file()

    def _close_file(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> FrameReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if exc_type is None and self._source is not None:
                with self._lock, _naming_damaged_gzip(self._source[0]):
                    self._read_to_end()
        finally:
            self.close()

    def _frame(self, dataobj: _Sliceable, i: int) -> npt.NDArray[Any]:
        return np.asarray(_read_slice(dataobj, (..., i) if self._is_series else ...))


def _zero_non_finite(data: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return ``data`` with NaN and infinite values set to 0.

    ``data`` is not modified, and is returned as it is if all of it is finite.
    """
    finite = np.isfinite(data)
    if finite.all():
        return data
    data = data.copy()
    data[~finite] = 0
    return data
