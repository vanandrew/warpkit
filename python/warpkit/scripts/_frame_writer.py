"""Write a NIfTI image one frame at a time.

nibabel saves an image from an array that holds all of it. ``wk-apply-warp``
makes its output frame by frame, and a long run does not fit in memory, so it
appends each frame to the file as it is finished.
"""

from __future__ import annotations

import os
import secrets
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
from nibabel.openers import ImageOpener

from warpkit._dataobj import _data_dtype


class FrameWriter:
    """Write a 3D image, or a 4D image frame by frame, to a NIfTI file.

    Use it as a context manager. The data goes to a temporary file next to the
    output, which replaces the output when the block ends. If the block raises,
    the temporary file is removed and any existing output is left as it was. The
    output can therefore be a file that is still being read as input.

    Parameters
    ----------
    path : os.PathLike[str] or str
        Output path. The name is completed and checked, and compression chosen,
        as nibabel does: ``.nii`` is added if there is no extension.
    shape : tuple[int, ...]
        Shape of the image, ``(X, Y, Z)`` or ``(X, Y, Z, T)``.
    affine : numpy.ndarray
        Affine of the image.
    header : nibabel.Nifti1Header
        Header to take the other fields from. It is not modified.
    dtype : numpy.typing.DTypeLike
        Data type on disk. Values are cast to it without a scale factor.
    zoom_t : float or None, optional
        Time between frames, in the header's time unit, for a 4D image.

    Attributes
    ----------
    path : pathlib.Path
        Path of the finished file.
    """

    def __init__(
        self,
        path: PathLike[str] | str,
        shape: tuple[int, ...],
        affine: npt.NDArray[Any],
        header: nib.Nifti1Header,
        dtype: npt.DTypeLike,
        zoom_t: float | None = None,
    ) -> None:
        file_map = nib.Nifti1Image.filespec_to_file_map(str(path))
        filename = file_map["image"].filename
        assert filename is not None  # made from a path
        self.path = Path(filename)
        self._frame_shape = shape[:3]
        self._frames_left = shape[3] if len(shape) == 4 else 1

        # an image of the right shape that takes no memory, for its header
        placeholder = np.broadcast_to(np.zeros((), dtype=np.float32), shape)
        img = nib.Nifti1Image(placeholder, affine, header)
        self._header = img.header
        self._header.set_data_dtype(dtype)
        self._header.set_slope_inter(1, 0)
        if zoom_t is not None and len(shape) == 4:
            self._header.set_zooms((*self._header.get_zooms()[:3], zoom_t))

    def __enter__(self) -> FrameWriter:
        # the name must keep its extension, which selects the compression
        self._temporary = self.path.with_name(
            f".tmp-{secrets.token_hex(8)}-{self.path.name}"
        )
        # O_EXCL makes this a new file: never another writer's, nor a link to
        # somewhere else. Unlike tempfile's, it gets the usual permissions.
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        os.close(os.open(self._temporary, flags, 0o666))
        self._file = ImageOpener(str(self._temporary), "wb")
        try:
            self._header.write_to(self._file)
            padding = self._header.get_data_offset() - self._file.tell()
            self._file.write(b"\0" * padding)
        except BaseException:
            self._discard()
            raise
        return self

    def write(self, frame: npt.NDArray[Any]) -> None:
        """Append the next frame.

        Parameters
        ----------
        frame : numpy.ndarray
            Data of the frame, shape ``(X, Y, Z)``.

        Raises
        ------
        ValueError
            If the frame has the wrong shape, or the image already has all its
            frames.
        """
        if frame.shape != self._frame_shape:
            raise ValueError(
                f"frame has shape {frame.shape}; expected {self._frame_shape}"
            )
        if self._frames_left == 0:
            raise ValueError("the image already has all its frames")
        self._frames_left -= 1
        # get_data_dtype carries the header's byte order
        dtype = _data_dtype(self._header)
        self._file.write(frame.astype(dtype).tobytes("F"))

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self._discard()
            return
        if self._frames_left:
            self._discard()
            raise ValueError(f"{self._frames_left} frame(s) were not written")
        try:
            self._file.close()
            os.replace(self._temporary, self.path)
        except BaseException:
            self._temporary.unlink(missing_ok=True)
            raise

    def _discard(self) -> None:
        """Close and remove the temporary file."""
        try:
            self._file.close()
        finally:
            self._temporary.unlink(missing_ok=True)
