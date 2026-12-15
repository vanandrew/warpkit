"""Implement the ``wk-compute-jacobian`` command (Jacobian determinant of a warp).

``wk-compute-jacobian`` computes the Jacobian determinant of displacement maps
or fields, one scalar volume per frame. :func:`compute_jacobian` is the Python
entry point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import cast

import nibabel as nib

from warpkit.utilities import (
    AXIS_MAP,
    WARP_ITK_FLIPS,
    compute_jacobian_determinant,
    convert_warp,
    displacement_map_to_field,
    setup_logging,
)

from . import epilog
from ._cli import add_version_arg
from ._warp_io import read_input_frames, write_output


@dataclass(frozen=True, slots=True)
class ComputeJacobianResult:
    """Output paths written by :func:`compute_jacobian`.

    Parameters
    ----------
    output : list[Path]
        Absolute paths of the written NIfTIs.

    Attributes
    ----------
    output : list[Path]
        Absolute paths of the written NIfTIs, in the order given to
        :func:`compute_jacobian`.
    """

    output: list[Path]


def _frame_to_itk_field(
    img: nib.Nifti1Image,
    in_type: str,
    in_format: str,
    axis: str | None,
) -> nib.Nifti1Image:
    """Convert a single displacement frame to an ITK-format displacement field.

    Parameters
    ----------
    img : nib.Nifti1Image
        Single-frame displacement map (3D) or field (4D ``(X, Y, Z, 3)``).
    in_type : str
        Type of ``img``: ``"map"`` or ``"field"``.
    in_format : str
        Convention of ``img`` when it is a field: ``"itk"``, ``"fsl"``,
        ``"ants"`` or ``"afni"``.
    axis : str or None
        Axis the map is along (a key of :data:`warpkit.utilities.AXIS_MAP`).
        Required when ``in_type`` is ``"map"``.

    Returns
    -------
    nib.Nifti1Image
        ITK-format 3-channel displacement field. An ITK-format field input is
        returned unchanged.
    """
    if in_type == "map":
        assert axis is not None
        return displacement_map_to_field(img, axis=axis, format="itk", frame=0)
    if in_format == "itk":
        return img
    return cast(nib.Nifti1Image, convert_warp(img, in_type=in_format, out_type="itk"))


def compute_jacobian(
    *,
    input: Sequence[PathLike[str] | str | nib.Nifti1Image],
    output: Sequence[PathLike[str] | str],
    from_type: str,
    from_format: str = "itk",
    axis: str | None = None,
    frame: int | None = None,
) -> ComputeJacobianResult:
    """Compute the Jacobian determinant of each frame of a displacement warp.

    Every input is split into single frames and all frames form one flat
    series. Each output frame is a 3D scalar volume: 1 means no local volume
    change, values below 1 mean compression and values above 1 mean
    expansion.

    Parameters
    ----------
    input : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Input warps, as file paths or loaded images. Displacement maps (mm)
        may be 3D or 4D with frames along the last axis; displacement fields
        (mm) may be 4D ``(X, Y, Z, 3)`` or 5D ``(X, Y, Z, T, 3)``.
    output : Sequence[PathLike[str] or str]
        Output paths. Give one path per frame, or one path to bundle several
        frames into a single 4D file. A lone frame is written as a 3D volume,
        not as a one-frame 4D series.
    from_type : str
        Input type: ``"map"`` (1-channel along ``axis``) or ``"field"``
        (3-channel).
    from_format : str, default "itk"
        Convention of input fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``. Used only when ``from_type`` is ``"field"``.
    axis : str or None, optional
        Axis the maps are along: one of ``i``, ``j``, ``k``, ``x``, ``y``,
        ``z``, optionally followed by ``-``. Required when ``from_type`` is
        ``"map"``.
    frame : int or None, optional
        0-based index of a single frame to process. Defaults to all frames.

    Returns
    -------
    ComputeJacobianResult
        Absolute paths of the written files.

    Raises
    ------
    ValueError
        If ``from_type``, ``from_format`` or ``axis`` is not an accepted
        value; if ``frame`` is out of range; if ``axis`` is missing for a map
        input; if an input has an unsupported shape; or if the number of
        output paths is neither 1 nor the number of frames.
    """
    if from_type not in ("map", "field"):
        raise ValueError(f"from_type must be 'map' or 'field'; got {from_type!r}")
    if from_format not in WARP_ITK_FLIPS:
        raise ValueError(
            f"from_format must be one of {tuple(WARP_ITK_FLIPS)}; got {from_format!r}"
        )
    if axis is not None and axis not in AXIS_MAP:
        raise ValueError(f"axis must be one of {tuple(AXIS_MAP)}; got {axis!r}")

    frames = read_input_frames(list(input), from_type)

    if frame is not None:
        if frame < 0 or frame >= len(frames):
            raise ValueError(
                f"frame {frame} is out of range; input has {len(frames)} frame(s)"
            )
        frames = [frames[frame]]

    if from_type == "map" and not axis:
        raise ValueError("--axis is required when the input is a displacement map.")

    in_fmt_label = from_format if from_type == "field" else "n/a"
    print(
        f"wk-compute-jacobian: {len(frames)} frame(s); {from_type}({in_fmt_label}) "
        "-> jacobian"
    )

    jacobians: list[nib.Nifti1Image] = []
    for img in frames:
        field_itk = _frame_to_itk_field(img, from_type, from_format, axis)
        jacobians.append(compute_jacobian_determinant(field_itk))

    out_paths_resolved = [Path(str(p)).resolve() for p in output]
    write_output(jacobians, [str(p) for p in out_paths_resolved], "map")
    print("Done.")
    return ComputeJacobianResult(output=out_paths_resolved)


def main():
    """Run the ``wk-compute-jacobian`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`compute_jacobian`
    with them. Invalid arguments are reported as an argparse usage error
    (exit status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compute the Jacobian determinant of a displacement warp. The "
            "input may be 1-channel displacement maps along --axis, or "
            "3-channel displacement fields in any of the ITK / FSL / ANTs / "
            "AFNI conventions; single-frame and multi-frame series are both "
            "accepted with the same input model as wk-convert-warp. The "
            "output is one scalar (Jacobian) volume per input frame: pass "
            "one --output path to bundle into a 4D series, or pass N output "
            "paths for one file per frame. A Jacobian of 1 means no local "
            "volume change; <1 = compression, >1 = expansion."
        ),
        epilog=f"{epilog} 04/25/2026",
    )
    add_version_arg(parser)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input map(s) or field(s). One or more files; any 4D/5D series is split into frames.",
    )
    parser.add_argument(
        "--output",
        nargs="+",
        required=True,
        help=(
            "Output path(s). Pass a single path to bundle Jacobian volumes "
            "into a 4D series, or pass one path per frame."
        ),
    )
    parser.add_argument(
        "--from",
        dest="from_type",
        choices=("map", "field"),
        required=True,
        help="Input type: 'map' (1-channel along --axis) or 'field' (3-channel).",
    )
    parser.add_argument(
        "--from-format",
        choices=tuple(WARP_ITK_FLIPS),
        default="itk",
        help="Input field format (itk/fsl/ants/afni). Used only when --from=field.",
    )
    parser.add_argument(
        "--axis",
        choices=tuple(AXIS_MAP),
        metavar="AXIS",
        help=(
            f"Axis the 1-channel maps are along (one of: {', '.join(AXIS_MAP)}). "
            "Required when the input is a displacement map."
        ),
    )
    parser.add_argument(
        "--frame",
        type=int,
        help="Optional: compute the Jacobian of a single 0-indexed frame from the input.",
    )

    args = parser.parse_args()
    setup_logging()

    try:
        compute_jacobian(
            input=args.input,
            output=args.output,
            from_type=args.from_type,
            from_format=args.from_format,
            axis=args.axis,
            frame=args.frame,
        )
    except ValueError as e:
        msg = str(e)
        msg = msg.replace("frame ", "--frame ", 1) if msg.startswith("frame ") else msg
        parser.error(msg)
