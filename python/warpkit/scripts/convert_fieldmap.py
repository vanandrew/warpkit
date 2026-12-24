"""Implement the ``wk-convert-fieldmap`` command (displacements to and from field maps).

``wk-convert-fieldmap`` converts displacement maps or fields (mm) to B0 field
maps (Hz) and back, using the total readout time and the phase-encoding
direction. :func:`convert_fieldmap` is the Python entry point; :func:`main` is
the command-line interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib

from warpkit._fieldmaps import _validate_acquisition, _warn_long_readout
from warpkit._progress import count_of
from warpkit.concurrency import limits_cpus
from warpkit.utilities import (
    PE_DIRECTIONS,
    WARP_ITK_FLIPS,
    displacement_field_to_map,
    displacement_map_to_field,
    displacement_maps_to_field_maps,
    field_maps_to_displacement_maps,
)

from . import epilog
from ._cli import (
    add_n_cpus_arg,
    add_verbose_arg,
    add_version_arg,
    name_frame_flag,
    replace_names,
    start_logging,
    usage_errors,
)
from ._warp_io import (
    check_choice,
    check_outputs,
    read_input_frames,
    select_frame,
    write_output,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ConvertFieldmapResult:
    """Output paths written by :func:`convert_fieldmap`.

    Parameters
    ----------
    output : list[Path]
        Absolute paths of the written NIfTIs.

    Attributes
    ----------
    output : list[Path]
        Absolute paths of the written NIfTIs, in the order given to
        :func:`convert_fieldmap`.
    """

    output: list[Path]


@limits_cpus()
def convert_fieldmap(
    *,
    input: Sequence[PathLike[str] | str | nib.Nifti1Image],
    output: Sequence[PathLike[str] | str],
    from_type: str,
    to_type: str,
    total_readout_time: float,
    phase_encoding_direction: str,
    from_format: str = "itk",
    to_format: str = "itk",
    flip_sign: bool = False,
    frame: int | None = None,
    n_cpus: int | None = None,
) -> ConvertFieldmapResult:
    """Convert between displacement maps or fields (mm) and B0 field maps (Hz).

    Exactly one of ``from_type`` and ``to_type`` must be ``"fieldmap"``.
    Every input is split into single frames and all frames form one flat
    series; each frame is converted with
    ``displacement = fieldmap * total_readout_time * voxel_size``, where
    ``voxel_size`` is the signed voxel size along the phase-encoding
    direction.

    Parameters
    ----------
    input : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Input images, as file paths or loaded images. Displacement maps (mm)
        and field maps (Hz) may be 3D or 4D with frames along the last axis;
        displacement fields (mm) may be 4D ``(X, Y, Z, 3)`` or 5D
        ``(X, Y, Z, T, 3)``.
    output : Sequence[PathLike[str] or str]
        Output paths. Give one path per frame, or one path to bundle several
        frames into a single file (4D for maps and field maps, 5D for fields).
        A lone frame is written in its per-frame shape: 3D for a map or field map,
        and for a field ``(X, Y, Z, 3)``, or ``(X, Y, Z, 1, 3)`` if it is ``"ants"``
        or ``"afni"``.
    from_type : str
        Input type: ``"map"`` (1-channel, mm), ``"field"`` (3-channel, mm) or
        ``"fieldmap"`` (1-channel, Hz).
    to_type : str
        Output type: ``"map"``, ``"field"`` or ``"fieldmap"``.
    total_readout_time : float
        Total readout time in s.
    phase_encoding_direction : str
        Phase-encoding direction with sign: one of ``i``, ``j``, ``k``,
        ``x``, ``y``, ``z``, optionally followed by ``-``. Maps and fields
        are taken along this axis.
    from_format : str, default "itk"
        Convention of input fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``. Used only when ``from_type`` is ``"field"``.
    to_format : str, default "itk"
        Convention of output fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``. Used only when ``to_type`` is ``"field"``.
    flip_sign : bool, default False
        Negate the output. Needed between MEDIC's displacement maps and its field
        maps in undistorted space, in either direction, because its displacement
        maps are inverted.
    frame : int or None, optional
        0-based index of a single frame to convert. Defaults to all frames.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: all available).

    Returns
    -------
    ConvertFieldmapResult
        Absolute paths of the written files.

    Raises
    ------
    ValueError
        If ``from_type``, ``to_type``, ``phase_encoding_direction``,
        ``from_format`` or ``to_format`` is not an accepted value; if
        ``total_readout_time`` is not a positive number; if neither
        or both of ``from_type`` and ``to_type`` are ``"fieldmap"``; if
        ``frame`` is out of range; if an input has an unsupported shape; or
        if the number of output paths is neither 1 nor the number of frames.

    See Also
    --------
    warpkit.scripts.convert_warp.convert_warp : Convert between maps and
        fields or between field conventions without changing units.
    """
    if from_type not in ("map", "field", "fieldmap"):
        raise ValueError(
            f"from_type must be 'map', 'field' or 'fieldmap'; got {from_type!r}"
        )
    if to_type not in ("map", "field", "fieldmap"):
        raise ValueError(
            f"to_type must be 'map', 'field' or 'fieldmap'; got {to_type!r}"
        )
    _validate_acquisition(phase_encoding_direction, total_readout_time)
    check_choice("from_format", from_format, WARP_ITK_FLIPS)
    check_choice("to_format", to_format, WARP_ITK_FLIPS)

    if from_type == to_type:
        raise ValueError(
            f"from_type={from_type} and to_type={to_type} are the same; use "
            "convert_warp for representation/format conversions on the mm side."
        )

    crosses_units = (from_type == "fieldmap") != (to_type == "fieldmap")
    if not crosses_units:
        raise ValueError(
            "convert_fieldmap converts between mm (map/field) and Hz "
            "(fieldmap); both --from and --to are on the mm side. Use "
            "convert_warp instead."
        )

    _warn_long_readout(total_readout_time)

    # _warp_io.read_input_frames knows about map/field only; remap "fieldmap"
    # to "map" since on disk a Hz field map is shaped like a 1-channel map.
    from_io = "map" if from_type == "fieldmap" else from_type
    one_grid = frame is None and len(output) == 1
    frames = select_frame(read_input_frames(list(input), from_io, one_grid), frame)

    logger.info(
        f"{count_of(len(frames), 'frames')}: "
        f"{from_type} -> {to_type} "
        f"(trt={total_readout_time}s, pe={phase_encoding_direction})"
    )

    def convert(img: nib.Nifti1Image) -> nib.Nifti1Image:
        if to_type == "fieldmap":
            # mm side -> Hz fieldmap
            if from_type == "field":
                img = displacement_field_to_map(
                    img, axis=phase_encoding_direction, format=from_format
                )
            return displacement_maps_to_field_maps(
                img, total_readout_time, phase_encoding_direction, flip_sign=flip_sign
            )
        # Hz fieldmap -> mm side
        map_img = field_maps_to_displacement_maps(
            img, total_readout_time, phase_encoding_direction, flip_sign=flip_sign
        )
        if to_type == "map":
            return map_img
        return displacement_map_to_field(
            map_img, axis=phase_encoding_direction, format=to_format, frame=0
        )

    out_writer_type = "field" if to_type == "field" else "map"
    out_paths_resolved = check_outputs(len(frames), output, out_writer_type)
    write_output(frames.map(convert), out_paths_resolved, out_writer_type)
    for path in out_paths_resolved:
        logger.info("Saved %s", path)
    return ConvertFieldmapResult(output=out_paths_resolved)


def _name_flags(message: str) -> str:
    """Word an error of :func:`convert_fieldmap` for the command line."""
    message = replace_names(
        message,
        {
            "from_type": "--from",
            "to_type": "--to",
            "convert_fieldmap": "wk-convert-fieldmap",
            "convert_warp": "wk-convert-warp",
        },
    )
    return name_frame_flag(message)


def main() -> None:
    """Run the ``wk-convert-fieldmap`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`convert_fieldmap`
    with them. Missing ``--total-readout-time`` or
    ``--phase-encoding-direction`` and other invalid arguments are reported
    as an argparse usage error (exit status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Convert between mm displacement maps/fields and Hz B0 field "
            "maps. The conversion uses the EPI total readout time and the "
            "phase-encoding direction (with sign): "
            "displacement = fieldmap * total_readout_time * voxel_size. "
            "Accepts the same per-frame input model as wk-convert-warp "
            "(1+ files, 3D/4D/5D series) and writes one output volume per "
            "input frame (bundled into a single file if given one --output, "
            "or one per frame if given N)."
        ),
        epilog=epilog,
    )
    add_version_arg(parser)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help=(
            "Input file(s). 1-channel (3D/4D) for displacement maps (mm) or "
            "B0 field maps (Hz); 4D/5D 3-channel for displacement fields (mm)."
        ),
    )
    parser.add_argument(
        "--output",
        nargs="+",
        required=True,
        help="Output path(s). Pass one for a bundled series, or N for one per frame.",
    )
    parser.add_argument(
        "--from",
        dest="from_type",
        choices=("map", "field", "fieldmap"),
        required=True,
        help=(
            "Input type: 'map' (1-channel mm), 'field' (3-channel mm), or "
            "'fieldmap' (1-channel Hz)."
        ),
    )
    parser.add_argument(
        "--to",
        dest="to_type",
        choices=("map", "field", "fieldmap"),
        required=True,
        help="Output type.",
    )
    parser.add_argument(
        "--total-readout-time",
        type=float,
        help="Total readout time in seconds. Required.",
    )
    parser.add_argument(
        "--phase-encoding-direction",
        choices=PE_DIRECTIONS,
        metavar="DIR",
        help=(
            f"Phase encoding direction with sign (one of: "
            f"{', '.join(PE_DIRECTIONS)}). Required."
        ),
    )
    parser.add_argument(
        "--from-format",
        choices=tuple(WARP_ITK_FLIPS),
        default="itk",
        help="Input field format. Used only when --from=field.",
    )
    parser.add_argument(
        "--to-format",
        choices=tuple(WARP_ITK_FLIPS),
        default="itk",
        help="Output field format. Used only when --to=field.",
    )
    parser.add_argument(
        "--flip-sign",
        action="store_true",
        help=(
            "Flip the sign of the output. Give it to convert between the "
            "_displacementmaps and _fieldmaps of wk-medic, in either direction, but "
            "not for its _fieldmaps_native."
        ),
    )
    parser.add_argument(
        "--frame",
        type=int,
        help="Optional: convert a single 0-indexed frame from the input.",
    )
    add_n_cpus_arg(parser)
    add_verbose_arg(parser)

    args = parser.parse_args()
    start_logging(args)

    if args.total_readout_time is None or not args.phase_encoding_direction:
        parser.error(
            "--total-readout-time and --phase-encoding-direction are "
            "required for mm <-> Hz conversion."
        )

    with usage_errors(parser, _name_flags):
        convert_fieldmap(
            input=args.input,
            output=args.output,
            from_type=args.from_type,
            to_type=args.to_type,
            total_readout_time=args.total_readout_time,
            phase_encoding_direction=args.phase_encoding_direction,
            from_format=args.from_format,
            to_format=args.to_format,
            flip_sign=args.flip_sign,
            frame=args.frame,
            n_cpus=args.n_cpus,
        )
