"""Implement the ``wk-compute-jacobian`` command (Jacobian determinant of a warp).

``wk-compute-jacobian`` computes the Jacobian determinant of displacement maps
or fields, one scalar volume per frame. :func:`compute_jacobian` is the Python
entry point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib

from warpkit._progress import Stage, count_of
from warpkit.concurrency import limits_cpus
from warpkit.utilities import (
    AXIS_MAP,
    WARP_ITK_FLIPS,
    compute_jacobian_determinant,
)

from . import epilog
from ._cli import (
    add_n_cpus_arg,
    add_verbose_arg,
    add_version_arg,
    name_frame_flag,
    start_logging,
)
from ._warp_io import (
    check_choice,
    frame_to_itk_field,
    read_input_frames,
    select_frame,
    write_output,
)

logger = logging.getLogger(__name__)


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


@limits_cpus()
def compute_jacobian(
    *,
    input: Sequence[PathLike[str] | str | nib.Nifti1Image],
    output: Sequence[PathLike[str] | str],
    from_type: str,
    from_format: str = "itk",
    axis: str | None = None,
    frame: int | None = None,
    n_cpus: int | None = None,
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
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: all available).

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
    check_choice("from_format", from_format, WARP_ITK_FLIPS)
    if axis is not None:
        check_choice("axis", axis, AXIS_MAP)

    frames = select_frame(read_input_frames(list(input), from_type), frame)

    if from_type == "map" and not axis:
        raise ValueError("--axis is required when the input is a displacement map.")

    in_fmt_label = from_format if from_type == "field" else "n/a"
    logger.info(
        f"{count_of(len(frames), 'frames')}: {from_type}({in_fmt_label}) -> jacobian"
    )

    out_paths_resolved = [Path(str(p)).resolve() for p in output]
    with Stage("Computing Jacobians", len(frames)) as stage:

        def jacobian(img: nib.Nifti1Image) -> nib.Nifti1Image:
            field_itk = frame_to_itk_field(img, from_type, from_format, axis)
            result = compute_jacobian_determinant(field_itk)
            stage.step()
            return result

        write_output(frames.map(jacobian), out_paths_resolved, "map")
    for path in out_paths_resolved:
        logger.info("Saved %s", path)
    return ComputeJacobianResult(output=out_paths_resolved)


def main() -> None:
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
        epilog=epilog,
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
    add_n_cpus_arg(parser)
    add_verbose_arg(parser)

    args = parser.parse_args()
    start_logging(args)

    try:
        compute_jacobian(
            input=args.input,
            output=args.output,
            from_type=args.from_type,
            from_format=args.from_format,
            axis=args.axis,
            frame=args.frame,
            n_cpus=args.n_cpus,
        )
    except ValueError as e:
        parser.error(name_frame_flag(str(e)))
