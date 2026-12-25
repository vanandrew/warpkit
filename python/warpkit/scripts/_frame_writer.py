"""Write a NIfTI image one frame at a time.

nibabel saves an image from an array that holds all of it. ``wk-apply-warp``
makes its output frame by frame, and a long run does not fit in memory, so it
appends each frame to the file as it is finished.

Compressing a ``.nii.gz`` takes far longer than resampling the frames in it, so
each frame can be compressed on the thread that made it. The pieces add up to one
ordinary gzip stream: every piece ends on a whole byte and refers to no other.
"""

from __future__ import annotations

import io
import math
import os
import secrets
import stat
import struct
import zlib
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import IO, Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
from isal import isal_zlib
from nibabel.filebasedimages import ImageFileError
from nibabel.openers import ImageOpener

from warpkit._dataobj import _data_dtype

# magic number, deflate, no name or time, fastest compression, unknown system
_GZIP_HEADER = b"\x1f\x8b\x08\x00" + bytes(4) + b"\x04\xff"
# an empty deflate block marked as the last
_GZIP_LAST_BLOCK = b"\x03\x00"


def complete_path(path: PathLike[str] | str) -> Path:
    """Return the absolute path that nibabel saves an image to when given ``path``.

    ``.nii`` is added if there is no extension. If the path is a link, it is returned
    as such, because its name decides the format and not that of the file it leads to.
    An existing file is replaced by a new one, not written to, so the user must be able
    to write in its folder.

    Raises
    ------
    ValueError
        If the name has another extension than a NIfTI file, if it is a folder's, if
        the folder it is in does not exist, or if the user may not write there.
    """
    # before the extension is added, which would make another name of a folder's
    if str(path).endswith(("/", os.sep)) or Path(path).is_dir():
        raise ValueError(f"cannot write output {str(path)!r}: it is a folder")
    try:
        file_map = nib.Nifti1Image.filespec_to_file_map(str(path))
        filename = file_map["image"].filename
        assert filename is not None  # made from a path
        completed = Path(filename)
        completed = completed.parent.resolve() / completed.name
        if completed.suffix.lower() == ".zst":
            raise ImageFileError("needs a package that may not be installed")
    except ImageFileError:
        raise ValueError(
            f"cannot write output {path}: the name must end in .nii or .nii.gz"
        ) from None
    if completed.is_dir():
        raise ValueError(f"cannot write output {completed}: it is a folder")
    target = _follow_link(completed)
    if not target.parent.is_dir():
        raise ValueError(f"the output folder does not exist: {target.parent}")
    # replacing a file takes no permission for the file itself, but one that is
    # write-protected is not to be lost
    if (target.exists() and not os.access(target, os.W_OK)) or not os.access(
        target.parent, os.W_OK
    ):
        raise ValueError(f"no permission to write output {completed}")
    return completed


def _follow_link(path: Path) -> Path:
    """Return the file that is replaced when an image is saved to ``path``."""
    return path.resolve() if path.is_symlink() else path


def _create_temporary(path: Path) -> tuple[Path, Path]:
    """Create an empty file, to replace the one at ``path`` when complete.

    Returns its path and that of the file to replace, which is in the same folder. It
    gets the permissions and, if possible, the group of an existing file.
    """
    target = _follow_link(path)
    # The extension selects the compression. The rest of the name is left out, or a
    # long one would exceed what the file system allows.
    extension = "".join(path.suffixes[-2:]) if path.suffix.lower() != ".nii" else ".nii"
    temporary = target.with_name(f".tmp-{secrets.token_hex(8)}{extension}")
    try:
        old = target.stat()
    except FileNotFoundError:
        old = None
    # O_EXCL makes this a new file: never another writer's, nor a link to
    # somewhere else. Unlike tempfile's, it gets the usual permissions.
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    file = os.open(temporary, flags, 0o666 if old is None else 0o600)
    try:
        if old is not None:
            _copy_permissions(old, file)
    finally:
        os.close(file)
    return temporary, target


def _copy_permissions(old: os.stat_result, file: int) -> None:
    """Give an open file the group and permissions of another."""
    mode = stat.S_IMODE(old.st_mode) & 0o777
    if os.fstat(file).st_gid != old.st_gid:
        try:
            os.fchown(file, -1, old.st_gid)
        except OSError:
            # its own group may do no more than everybody else
            mode = mode & ~0o070 | (mode & 0o007) << 3
    # some file systems have no permissions for each file
    with suppress(OSError):
        os.fchmod(file, mode)


def save_image(img: nib.Nifti1Image, path: Path) -> None:
    """Save an image that is in memory, as :class:`FrameWriter` does.

    An existing file is replaced once the new one is complete, and left as it was if
    that fails.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image to save.
    path : pathlib.Path
        Output path, from :func:`complete_path`.
    """
    temporary, target = _create_temporary(path)
    try:
        img.to_filename(str(temporary))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class EncodedFrame:
    """A frame as :class:`FrameWriter` puts it in the file.

    Attributes
    ----------
    data : bytes
        The bytes to write.
    checksum : int
        CRC-32 of the uncompressed frame, for a gzipped file.
    """

    data: bytes
    checksum: int = 0


class _GzipFile:
    """Write a gzip file from pieces that are already compressed."""

    def __init__(self, file: IO[bytes]) -> None:
        self._file = file
        self._checksum = 0
        self._size = 0
        file.write(_GZIP_HEADER)

    @staticmethod
    def compress(data: bytes) -> EncodedFrame:
        """Compress a piece. Any thread may call this."""
        level = ImageOpener.default_compresslevel
        # ISA-L takes about a third of the time of zlib for files as small, but
        # has no levels like zlib's higher ones
        library = isal_zlib if level == 1 else zlib
        compressor = library.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS)
        compressed = compressor.compress(data) + compressor.flush(zlib.Z_SYNC_FLUSH)
        return EncodedFrame(compressed, zlib.crc32(data))

    def append(self, piece: EncodedFrame, size: int) -> None:
        """Append a piece that has ``size`` bytes uncompressed."""
        self._file.write(piece.data)
        # The checksum of two pieces together, from that of each. The effect of the
        # first on the result depends only on the size of the second, so zeros
        # show it: they give this effect XOR their own checksum.
        zeros = bytes(size)
        effect = zlib.crc32(zeros, self._checksum) ^ zlib.crc32(zeros)
        self._checksum = effect ^ piece.checksum
        self._size += size

    def close(self) -> None:
        """Write the end of the stream and close the file, unless it is closed."""
        if self._file.closed:
            return
        try:
            size = self._size % 2**32
            self._file.write(_GZIP_LAST_BLOCK)
            self._file.write(struct.pack("<II", self._checksum, size))
        finally:
            self._file.close()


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

    Raises
    ------
    ValueError
        If ``path`` cannot be written; see :func:`complete_path`.

    Attributes
    ----------
    path : pathlib.Path
        Absolute path of the finished file, or of the link to it.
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
        self.path = complete_path(path)
        # nibabel gives the shapes of some formats as int32, which sizes overflow
        shape = tuple(int(n) for n in shape)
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
        # get_data_dtype carries the header's byte order
        self._dtype = _data_dtype(self._header)
        self._frame_size = math.prod(self._frame_shape) * self._dtype.itemsize
        self._is_gzip = self.path.suffix.lower() == ".gz"

    def __enter__(self) -> FrameWriter:
        start = io.BytesIO()
        self._header.write_to(start)
        start.write(bytes(self._header.get_data_offset() - start.tell()))
        self._file: _GzipFile | ImageOpener | None = None
        self._temporary, self._target = _create_temporary(self.path)
        try:
            if self._is_gzip:
                self._file = _GzipFile(open(self._temporary, "wb"))
            else:
                self._file = ImageOpener(str(self._temporary), "wb")
            self._append(self._encode(start.getvalue()), len(start.getvalue()))
        except BaseException:
            self._discard()
            raise
        return self

    def encode(self, frame: npt.NDArray[Any]) -> EncodedFrame:
        """Convert a frame to the bytes of the file, compressed if that is gzipped.

        Any thread may call this, for frames in any order.

        Parameters
        ----------
        frame : numpy.ndarray
            Data of the frame, shape ``(X, Y, Z)``.

        Returns
        -------
        EncodedFrame
            The frame, for :meth:`write`.

        Raises
        ------
        ValueError
            If the frame has the wrong shape.
        """
        if frame.shape != self._frame_shape:
            raise ValueError(
                f"frame has shape {frame.shape}; expected {self._frame_shape}"
            )
        return self._encode(frame.astype(self._dtype, copy=False).tobytes("F"))

    def write(self, frame: npt.NDArray[Any] | EncodedFrame) -> None:
        """Append the next frame.

        Parameters
        ----------
        frame : numpy.ndarray or EncodedFrame
            Data of the frame, shape ``(X, Y, Z)``, or what :meth:`encode` made of
            it.

        Raises
        ------
        ValueError
            If the frame has the wrong shape, or the image already has all its
            frames.
        """
        if not isinstance(frame, EncodedFrame):
            frame = self.encode(frame)
        if self._frames_left == 0:
            raise ValueError("the image already has all its frames")
        self._frames_left -= 1
        self._append(frame, self._frame_size)

    def _encode(self, data: bytes) -> EncodedFrame:
        return _GzipFile.compress(data) if self._is_gzip else EncodedFrame(data)

    def _append(self, piece: EncodedFrame, size: int) -> None:
        if isinstance(self._file, _GzipFile):
            self._file.append(piece, size)
        else:
            assert self._file is not None  # opened by __enter__
            self._file.write(piece.data)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if exc_type is None:
                self._finish()
                self._publish()
        finally:
            self._discard()

    def _finish(self) -> None:
        """Complete the temporary file."""
        if self._frames_left:
            raise ValueError(f"{self._frames_left} frame(s) were not written")
        assert self._file is not None  # opened by __enter__
        self._file.close()

    def _publish(self) -> None:
        """Put the finished file in place."""
        os.replace(self._temporary, self._target)

    def _discard(self) -> None:
        """Close and remove the temporary file, if it is still there."""
        try:
            if self._file is not None:
                self._file.close()
        finally:
            self._temporary.unlink(missing_ok=True)


@contextmanager
def write_together(writers: Sequence[FrameWriter]) -> Generator[None]:
    """Open several writers, and replace their outputs only when all are complete.

    If the block raises, or one of the files cannot be completed, every existing
    output is left as it was.

    Parameters
    ----------
    writers : Sequence[FrameWriter]
        Writers that are not open yet, each with an output of its own. They are closed
        when the block ends.

    Raises
    ------
    ValueError
        If one was not given all its frames.
    """
    with ExitStack() as opened:
        for writer in writers:
            writer.__enter__()
            opened.callback(writer._discard)
        yield
        for writer in writers:
            writer._finish()
        for writer in writers:
            writer._publish()
