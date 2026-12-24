"""Options for inspecting MEDIC's intermediate results.

:class:`DebugOptions` says which intermediate images to save, where, and which
processing stages to skip. Every function and command with a ``debug`` argument
takes one. Saving images does not change any result; skipping a stage does.
"""

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from ._dataobj import _first_among, _source_file
from ._warp_formats import _as_new_data, _forget_old_data
from .scripts._frame_writer import complete_path, save_image

# Intermediate images that can be saved, with the names of their files.
_FILE_NAMES = {
    "offset": "phase_offset{}.nii",
    "difference": "ud{}.nii",
    "unwrapped": "phase{}.nii",
    "masks": "masks.nii",
}

DEBUG_IMAGES = tuple(_FILE_NAMES)
DEBUG_STAGES = ("temporal", "filtering")


@dataclass(frozen=True, slots=True)
class DebugOptions:
    """What to save and what to skip in a debugging run.

    Parameters
    ----------
    directory : str or os.PathLike, default "."
        Folder the intermediate images are written to. Created if needed.
    save : collection of str, default all
        Intermediate images to save, as uncompressed NIfTI files:

        * ``"offset"``: phase offset removed from each frame, in radians
          (``phase_offset{frame}.nii``).
        * ``"difference"``: unwrapped phase difference of the first two echoes
          of each frame, in radians (``ud{frame}.nii``).
        * ``"unwrapped"``: unwrapped phase of each echo, all frames, as the
          field maps are computed from it (``phase{echo}.nii``).
        * ``"masks"``: masks of all frames (``masks.nii``).
    skip : collection of str, default none
        Processing stages to leave out:

        * ``"temporal"``: the temporal-consistency correction of the unwrapped
          phase.
        * ``"filtering"``: the border and SVD filters of the field maps.

    Raises
    ------
    ValueError
        If ``save`` or ``skip`` holds an unknown name.
    """

    directory: PathLike[str] | str = "."
    save: Collection[str] = DEBUG_IMAGES
    skip: Collection[str] = ()

    def __post_init__(self) -> None:
        """Check the names in ``save`` and ``skip``."""
        for field, names, known in (
            ("save", self.save, DEBUG_IMAGES),
            ("skip", self.skip, DEBUG_STAGES),
        ):
            # a lone string is a collection too, of its letters
            if isinstance(names, str):
                raise ValueError(f"debug {field} must be a list of names, not a string")
            unknown = [name for name in names if name not in known]
            if unknown:
                raise ValueError(
                    f"debug {field} must be from {known}; got {', '.join(unknown)}"
                )

    @classmethod
    def resolve(
        cls, debug: "bool | DebugOptions", skip: Collection[str]
    ) -> "DebugOptions":
        """Turn a ``debug`` argument into options.

        Parameters
        ----------
        debug : bool or DebugOptions
            The argument. True saves everything in the working directory.
        skip : collection of str
            Stages that True skips.

        Returns
        -------
        DebugOptions
            ``debug`` itself if it holds options already. For False, options
            that save and skip nothing.
        """
        if isinstance(debug, DebugOptions):
            return debug
        return cls(skip=skip) if debug else cls(save=())

    def check_inputs(
        self, imgs: Iterable[nib.Nifti1Image | SimpleNamespace | None]
    ) -> None:
        """Raise a :class:`ValueError` if saving would overwrite an input image.

        Parameters
        ----------
        imgs : iterable of nibabel.Nifti1Image, types.SimpleNamespace or None
            The input images. None is skipped.
        """
        folder = Path(self.directory)
        if not self.save or not folder.is_dir():
            return
        names = "|".join(
            re.escape(_FILE_NAMES[name]).replace(r"\{\}", r"\d+") for name in self.save
        )
        # in lower case, as the images are saved: elsewhere it may be another file
        existing = {entry.name.lower() for entry in folder.iterdir()}
        saved = [folder / name for name in existing if re.fullmatch(names, name)]
        files = [_source_file(img.dataobj) for img in imgs if img is not None]
        overwritten = _first_among(saved, [file for file in files if file is not None])
        if overwritten is not None:
            raise ValueError(
                f"the debug images would overwrite the input {overwritten}; save them "
                "in another folder"
            )


class DebugWriter:
    """Save the intermediate images that a :class:`DebugOptions` asks for.

    Parameters
    ----------
    options : DebugOptions
        What to save, and where.
    grid : nibabel.Nifti1Image
        Image whose affine and header the saved images get.
    """

    def __init__(self, options: DebugOptions, grid: nib.Nifti1Image) -> None:
        self._options = options
        self._affine = grid.affine
        self._header = grid.header
        if options.save:
            Path(options.directory).mkdir(parents=True, exist_ok=True)

    def save(self, name: str, data: npt.NDArray[Any], index: int | None = None) -> None:
        """Save one image, unless the options leave it out.

        Parameters
        ----------
        name : str
            Which image it is, one of :data:`DEBUG_IMAGES`.
        data : numpy.ndarray
            The voxel values.
        index : int or None, default None
            Frame or echo number that goes into the file name.
        """
        if name not in self._options.save:
            return
        path = Path(self._options.directory) / _FILE_NAMES[name].format(index)
        img = nib.Nifti1Image(np.asarray(data), self._affine, self._header)
        # the header is an input's: its data type does not suit these images
        if np.issubdtype(data.dtype, np.integer):
            _forget_old_data(img.header)
            img.set_data_dtype(np.uint8)  # masks, with values up to 2
        else:
            _as_new_data(img)
        save_image(img, complete_path(path))
