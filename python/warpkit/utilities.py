"""Provide utilities for field maps, displacement maps and warps.

This module is where to import the helpers shared by the MEDIC pipeline and the
``wk-*`` command-line tools from. They are grouped by subject in private modules:

* ``_masks``: brain masks and binary morphology.
* ``_warp_formats``: displacement maps, displacement fields and the
  ITK/FSL/ANTs/AFNI warp conventions.
* ``_warp_kernels``: warp inversion, composition and resampling, Jacobian
  determinants and Hausdorff distance.
* ``_fieldmaps``: field maps (Hz) to and from displacement maps (mm).

Phase rescaling and logging setup are defined here.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ._fieldmaps import (
    displacement_maps_to_field_maps,
    field_maps_to_displacement_maps,
    reconstruct_displacement_and_field_maps,
)
from ._masks import (
    create_brain_mask,
    fill_holes,
    get_largest_connected_component,
)
from ._progress import PROGRESS, TerminalHandler
from ._warp_formats import (
    AXIS_MAP,
    PE_DIRECTIONS,
    WARP_ITK_FLIPS,
    afni_orientation,
    convert_warp,
    displacement_field_to_map,
    displacement_map_to_field,
    get_ras_orient_transform,
    get_x_orient_transform,
)
from ._warp_kernels import (
    INTERPOLATIONS,
    compose_transforms,
    compute_hausdorff_distance,
    compute_jacobian_determinant,
    invert_displacement_field,
    invert_displacement_maps,
    resample_image,
)

__all__ = [
    "AXIS_MAP",
    "INTERPOLATIONS",
    "PE_DIRECTIONS",
    "WARP_ITK_FLIPS",
    "afni_orientation",
    "compose_transforms",
    "compute_hausdorff_distance",
    "compute_jacobian_determinant",
    "convert_warp",
    "create_brain_mask",
    "displacement_field_to_map",
    "displacement_map_to_field",
    "displacement_maps_to_field_maps",
    "field_maps_to_displacement_maps",
    "fill_holes",
    "get_largest_connected_component",
    "get_ras_orient_transform",
    "get_x_orient_transform",
    "invert_displacement_field",
    "invert_displacement_maps",
    "reconstruct_displacement_and_field_maps",
    "resample_image",
    "rescale_phase",
    "setup_logging",
]


def setup_logging(log_file: str | None = None, verbose: bool = False) -> None:
    """Configure the root logger to write messages to standard output.

    On a terminal, each processing stage is one line that updates in place.
    Elsewhere, and in ``log_file``, messages are formatted as ``[time] LEVEL:
    message``. It has no effect if the root logger already has handlers.

    warpkit logs to the ``warpkit`` logger. Programs that set up logging
    themselves can use it to filter or silence the messages, and do not need
    this function.

    Parameters
    ----------
    log_file : str or None, optional
        Path to a log file that also receives the messages. Parent directories
        are created as needed and an existing file is overwritten. If None, log
        only to standard output.
    verbose : bool, default False
        Whether to include warpkit's messages about each frame (DEBUG level).
    """
    root = logging.getLogger()
    if root.handlers:
        return

    # create handlers list
    handlers: list[logging.Handler] = []

    # create file write handler if log file specified
    if log_file:
        # get log file path
        log_file_path = Path(log_file).resolve()

        # create path to log if needed
        log_file_path.parent.mkdir(parents=True, exist_ok=True)

        # append to handlers
        handlers.append(
            logging.FileHandler(str(log_file_path), mode="w")
        )  # will overwrite logs if they exist at path

    # add stdout streaming to handlers
    on_terminal = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    if on_terminal:
        handlers.append(TerminalHandler(sys.stdout))
    else:
        handlers.append(logging.StreamHandler(sys.stdout))

    # only the terminal wants a record for every step of a stage
    for handler in handlers:
        if verbose:
            handler.setLevel(logging.DEBUG)
        elif isinstance(handler, TerminalHandler):
            handler.setLevel(PROGRESS)
        else:
            handler.setLevel(logging.INFO)
    logging.getLogger("warpkit").setLevel(logging.DEBUG if verbose else PROGRESS)

    # setup log output config
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=handlers,
    )


def rescale_phase(
    data: npt.NDArray[Any], min: float = -4096, max: float = 4096
) -> npt.NDArray[Any]:
    """Linearly rescale phase data to radians in the range [-pi, pi].

    Parameters
    ----------
    data : numpy.ndarray
        Phase data in scanner units (for example, integer values from a
        DICOM-converted phase image).
    min : float, default -4096
        Input value that is mapped to -pi.
    max : float, default 4096
        Input value that is mapped to pi.

    Returns
    -------
    numpy.ndarray
        Phase data in radians, float64, same shape as ``data``. Values
        outside ``[min, max]`` map outside ``[-pi, pi]``.

    Raises
    ------
    ValueError
        If ``min`` equals ``max``.
    """
    # compute in float64: integer phase (e.g. int16 with a wide value range)
    # would otherwise overflow in the subtractions
    data = np.asarray(data, dtype=np.float64)
    span = float(max) - float(min)
    if span == 0:
        raise ValueError(
            f"cannot rescale phase: min and max are both {min}, so the phase "
            "range is empty (is the first frame constant?)"
        )
    return (data - float(min)) / span * 2 * np.pi - np.pi
