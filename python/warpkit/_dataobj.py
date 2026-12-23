"""Typed access to image data, which nibabel leaves partly unannotated."""

from types import EllipsisType
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

type _Index = int | slice | EllipsisType


class _Sliceable(Protocol):
    """What is needed of an image's data: an array, or a proxy for a file.

    nibabel's own protocol does not say what type its arrays hold.
    """

    def __getitem__(
        self, index: _Index | tuple[_Index, ...], /
    ) -> npt.NDArray[Any]: ...


class _HasDataType(Protocol):
    """An image or header, whose data type nibabel leaves untyped."""

    def get_data_dtype(self) -> np.dtype[Any]: ...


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
    """
    return dataobj[index]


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
