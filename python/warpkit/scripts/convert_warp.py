"""Implement the ``wk-convert-warp`` command (convert or invert displacement warps).

``wk-convert-warp`` converts between 1-channel displacement maps and 3-channel
displacement fields, converts fields between the ITK, FSL, ANTs and AFNI
conventions, and can invert the warp. :func:`convert_warp` is the Python entry
point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from os import PathLike
from pathlib import Path

import nibabel as nib
import numpy as np

from warpkit._progress import count_of
from warpkit.concurrency import limits_cpus
from warpkit.transforms import field_from_itk, field_to_itk, same_grid
from warpkit.utilities import (
    AXIS_MAP,
    WARP_ITK_FLIPS,
    displacement_field_to_map,
    displacement_map_to_field,
    invert_displacement_field,
    invert_displacement_maps,
)
from warpkit.utilities import (
    convert_warp as _convert_warp_image,
)

from . import epilog
from ._cli import (
    add_n_cpus_arg,
    add_verbose_arg,
    add_version_arg,
    name_frame_flag,
    start_logging,
)
from ._metadata import ensure_image
from ._warp_io import (
    FrameSeries,
    check_choice,
    frame_to_itk_field,
    read_input_frames,
    select_frame,
    write_output,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ConvertWarpResult:
    """Output paths written by :func:`convert_warp`.

    Parameters
    ----------
    output : list[Path]
        Absolute paths of the written NIfTIs.

    Attributes
    ----------
    output : list[Path]
        Absolute paths of the written NIfTIs, in the order given to
        :func:`convert_warp`.
    """

    output: list[Path]


def _invert_frames(
    frames: FrameSeries,
    in_type: str,
    in_format: str,
    axis: str | None,
    verbose: bool,
) -> tuple[FrameSeries, str, str]:
    """Invert displacement frames.

    A single frame is converted to an ITK-format displacement field (a map is
    expanded along ``axis``) and inverted in 3D. Several frames are converted
    to 1-channel maps along ``axis`` (dropping the off-axis components of
    fields) and inverted together.

    Parameters
    ----------
    frames : FrameSeries
        Single-frame displacement maps (3D) or fields (4D ``(X, Y, Z, 3)``).
    in_type : str
        Type of ``frames``: ``"map"`` or ``"field"``.
    in_format : str
        Convention of the input fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.
    axis : str or None
        Axis the maps are along (a key of
        :data:`warpkit.utilities.AXIS_MAP`). Required for a map input and
        for more than one frame.
    verbose : bool
        Print diagnostic output from the inverter.

    Returns
    -------
    frames : FrameSeries
        Inverted frames, in input order.
    post_type : str
        Type of the inverted frames: ``"field"`` for a single frame, ``"map"``
        for several.
    post_format : str
        Convention of the inverted frames: ``"itk"`` for a single frame,
        otherwise ``in_format``.
    """
    n = len(frames)
    if n == 1:
        field_itk = frame_to_itk_field(frames[0], in_type, in_format, axis)
        inverted = invert_displacement_field(field_itk, verbose=verbose)
        return FrameSeries(1, lambda _i: inverted), "field", "itk"

    # N > 1: per-frame -> 1-channel maps -> single batched inversion.
    assert axis is not None
    if in_type == "field":
        maps = frames.map(
            lambda f: displacement_field_to_map(f, axis=axis, format=in_format)
        )
    else:
        maps = frames
    remaining = iter(maps)
    first = next(remaining)
    stacked = np.empty((*first.shape, n), dtype=np.float32, order="F")
    stacked[..., 0] = first.dataobj
    for t, frame in enumerate(remaining, 1):
        if frame.shape != first.shape:
            raise ValueError(
                "all frames must have the same shape; "
                f"got {first.shape} and {frame.shape}"
            )
        stacked[..., t] = frame.dataobj
    stacked_img = nib.Nifti1Image(stacked, first.affine, first.header)
    # the maps are along a voxel axis, so invert in the grid's own frame; with the
    # affine's rotation an oblique grid would be inverted along the wrong direction
    inverted_4d = invert_displacement_maps(
        stacked_img, axis=axis, verbose=verbose, ignore_rotation=True
    )
    inv_data = np.asarray(inverted_4d.dataobj)

    def get(t: int) -> nib.Nifti1Image:
        return nib.Nifti1Image(inv_data[..., t], inverted_4d.affine, inverted_4d.header)

    return FrameSeries(n, get), "map", in_format


def _convert_frame(
    img: nib.Nifti1Image,
    in_type: str,
    out_type: str,
    in_format: str,
    out_format: str,
    axis: str | None,
    source: nib.Nifti1Image | None,
) -> nib.Nifti1Image:
    """Convert a displacement frame to another type or field convention.

    Parameters
    ----------
    img : nib.Nifti1Image
        Single-frame displacement map (3D) or field (4D ``(X, Y, Z, 3)``).
    in_type : str
        Type of ``img``: ``"map"`` or ``"field"``.
    out_type : str
        Output type: ``"map"`` or ``"field"``.
    in_format : str
        Convention of an input field: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.
    out_format : str
        Convention of an output field: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.
    axis : str or None
        Axis the maps are along (a key of
        :data:`warpkit.utilities.AXIS_MAP`). Required when converting between
        maps and fields.
    source : nib.Nifti1Image or None
        Image the field leads to. None stands for one on the grid of ``img``.

    Returns
    -------
    nib.Nifti1Image
        The converted frame, or ``img`` itself if it needs no conversion.
    """
    if source is not None:
        if in_type == "map":
            assert axis is not None
            itk = displacement_map_to_field(img, axis=axis, format="itk", frame=0)
        else:
            itk = field_to_itk(img, in_format, source)
        if out_type == "field":
            return field_from_itk(itk, out_format, source)
        assert axis is not None
        return displacement_field_to_map(itk, axis=axis, format="itk")
    if in_type == out_type:
        if in_type == "map" or in_format == out_format:
            return img
        return _convert_warp_image(img, in_type=in_format, out_type=out_format)
    assert axis is not None
    if in_type == "map":
        return displacement_map_to_field(img, axis=axis, format=out_format, frame=0)
    return displacement_field_to_map(img, axis=axis, format=in_format)


@limits_cpus()
def convert_warp(
    *,
    input: Sequence[PathLike[str] | str | nib.Nifti1Image],
    output: Sequence[PathLike[str] | str],
    from_type: str,
    to_type: str | None = None,
    from_format: str = "itk",
    to_format: str = "itk",
    axis: str | None = None,
    frame: int | None = None,
    invert: bool = False,
    source: PathLike[str] | str | nib.Nifti1Image | None = None,
    verbose: bool = False,
    n_cpus: int | None = None,
) -> ConvertWarpResult:
    """Convert displacement warps between types and conventions, optionally inverting.

    Every input is split into single frames and all frames form one flat
    series. With ``invert``, each frame is inverted before the type and
    format conversion: a single frame is inverted as a full 3D field (a map
    is first expanded along ``axis``), while several frames are inverted as
    1-channel maps along ``axis``, so only the ``axis`` component of
    multi-frame fields is kept.

    Parameters
    ----------
    input : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Input warps, as file paths or loaded images. Displacement maps (mm)
        may be 3D or 4D with frames along the last axis; displacement fields
        (mm) may be 4D ``(X, Y, Z, 3)`` or 5D ``(X, Y, Z, T, 3)``.
    output : Sequence[PathLike[str] or str]
        Output paths. Give one path per frame, or one path to bundle several
        frames into a single file (4D for maps, 5D for fields). A lone frame
        is written in its per-frame shape (3D for a map, 4D ``(X, Y, Z, 3)``
        for a field), not as a one-frame series.
    from_type : str
        Input type: ``"map"`` (1-channel along ``axis``) or ``"field"``
        (3-channel).
    to_type : str or None, optional
        Output type: ``"map"`` or ``"field"``. Defaults to ``from_type``.
    from_format : str, default "itk"
        Convention of input fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``. Used only when ``from_type`` is ``"field"``.
    to_format : str, default "itk"
        Convention of output fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``. Used only when the output type is ``"field"``.
    axis : str or None, optional
        Axis the maps are along: one of ``i``, ``j``, ``k``, ``x``, ``y``,
        ``z``, optionally followed by ``-``. Required when converting between
        maps and fields, when inverting a map, and when inverting more than
        one frame.
    frame : int or None, optional
        0-based index of a single frame to convert. Defaults to all frames.
    invert : bool, default False
        Invert each frame before the type and format conversion.
    source : PathLike[str] or str or nib.Nifti1Image or None, optional
        Image the warp is applied to (``applywarp -i``), if it is on another grid
        than the warp, as for a T1w-to-template warp. Only its grid is used. An FSL
        field cannot be converted without it, nor can an AFNI one if either grid is
        oblique, because their vectors include the change from one image's
        coordinates to the other's. By default the two grids are taken to be the
        same. Cannot be used with ``invert``.
    verbose : bool, default False
        Print diagnostic output from the inverter. Has no effect without
        ``invert``.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: all available).

    Returns
    -------
    ConvertWarpResult
        Absolute paths of the written files.

    Raises
    ------
    ValueError
        If ``from_type``, ``to_type``, ``from_format``, ``to_format`` or
        ``axis`` is not an accepted value; if ``frame`` is out of range; if
        ``axis`` is required but missing; if ``source`` is given for a
        conversion between maps, or with ``invert`` and on another grid than the
        warp; if an input has an unsupported shape; or if the number of output paths is neither 1 nor the number
        of frames.
    """
    if from_type not in ("map", "field"):
        raise ValueError(f"from_type must be 'map' or 'field'; got {from_type!r}")
    if to_type is not None and to_type not in ("map", "field"):
        raise ValueError(f"to_type must be 'map' or 'field'; got {to_type!r}")
    check_choice("from_format", from_format, WARP_ITK_FLIPS)
    check_choice("to_format", to_format, WARP_ITK_FLIPS)
    if axis is not None:
        check_choice("axis", axis, AXIS_MAP)

    out_type = to_type or from_type
    frames = select_frame(read_input_frames(list(input), from_type), frame)

    multi_frame = len(frames) > 1
    needs_axis = (
        (from_type == "map" and out_type == "field")
        or (from_type == "field" and out_type == "map")
        or (invert and (from_type == "map" or multi_frame))
    )
    if needs_axis and not axis:
        raise ValueError(
            "--axis is required when converting between maps and fields, "
            "when inverting a single-frame map, or when inverting a "
            "multi-frame series (the multi-frame inverter operates along a "
            "single axis)."
        )

    source_img = None if source is None else ensure_image(source)
    if source_img is not None:
        if from_type == out_type == "map":
            raise ValueError("--source does not apply to a conversion between maps")
        if invert and not same_grid(frames[0], source_img):
            raise ValueError(
                "--source cannot be used with --invert if it is on another grid than "
                "the warp: the inverse is computed on the warp's own grid. Invert it "
                "with the tool that made it"
            )
    elif (
        from_type == "field"
        and "fsl" in (from_format, to_format if out_type == "field" else None)
        and (out_type == "map" or from_format != to_format or invert)
    ):
        logger.warning(
            "An FSL field depends on the grid of the image it is applied to, which "
            "is taken to be that of the field. If it is another, as for a "
            "T1w-to-template warp, give that image as --source"
        )

    in_fmt_label = from_format if from_type == "field" else "n/a"
    out_fmt_label = to_format if out_type == "field" else "n/a"
    invert_label = " (inverted)" if invert else ""
    logger.info(
        f"{count_of(len(frames), 'frames')}: "
        f"{from_type}({in_fmt_label}) -> {out_type}({out_fmt_label}){invert_label}"
    )

    post_type, post_format = from_type, from_format
    if invert:
        frames, post_type, post_format = _invert_frames(
            frames,
            in_type=from_type,
            in_format=from_format,
            axis=axis,
            verbose=verbose,
        )

    converted = frames.map(
        partial(
            _convert_frame,
            in_type=post_type,
            out_type=out_type,
            in_format=post_format,
            out_format=to_format,
            axis=axis,
            source=source_img,
        )
    )

    out_paths_resolved = [Path(str(p)).resolve() for p in output]
    write_output(converted, out_paths_resolved, out_type)
    for path in out_paths_resolved:
        logger.info("Saved %s", path)
    return ConvertWarpResult(output=out_paths_resolved)


def main() -> None:
    """Run the ``wk-convert-warp`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`convert_warp` with
    them. Invalid arguments are reported as an argparse usage error (exit
    status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Interconvert displacement maps and displacement fields, convert "
            "displacement fields between ITK / FSL / ANTs / AFNI format "
            "conventions, and (with --invert) invert the warp along the way. "
            "A single input file may be a 3D map, a 4D map series, a 4D "
            "field, or a 5D field (single or series); multiple input files "
            "are read as a flat series. Outputs are either bundled into one "
            "file (pass one --output path) or written one-per-frame (pass N "
            "output paths). Replaces the older extract_field_from_maps "
            "script."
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
            "Output path(s). Pass a single path to bundle all frames into "
            "one file (4D for maps, 5D for fields), or pass one path per "
            "frame for split output."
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
        "--to",
        dest="to_type",
        choices=("map", "field"),
        help="Output type. Defaults to --from (no type conversion).",
    )
    parser.add_argument(
        "--from-format",
        choices=tuple(WARP_ITK_FLIPS),
        default="itk",
        help="Input field format (itk/fsl/ants/afni). Used only when --from=field.",
    )
    parser.add_argument(
        "--to-format",
        choices=tuple(WARP_ITK_FLIPS),
        default="itk",
        help="Output field format (itk/fsl/ants/afni). Used only when --to=field.",
    )
    parser.add_argument(
        "--axis",
        choices=tuple(AXIS_MAP),
        metavar="AXIS",
        help=(
            f"Axis the 1-channel maps are along (one of: {', '.join(AXIS_MAP)}). "
            "Required when converting between map and field."
        ),
    )
    parser.add_argument(
        "--frame",
        type=int,
        help="Optional: extract a single 0-indexed frame from the input series.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help=(
            "Invert each frame before any type/format conversion. Routing is "
            "by frame count, not by --from: a single-frame input is inverted "
            "with the full 3D field inverter (a map is first promoted to a "
            "field via --axis), and a multi-frame input is routed through "
            "the per-frame 1D map inverter. For a multi-frame field input, "
            "only the --axis component is inverted and off-axis components "
            "are dropped (fine for EPI distortion correction, where "
            "displacement is along the phase-encoding axis). --axis is "
            "required for any map input and for multi-frame inversion; "
            "single-frame field inversion does not require --axis, but "
            "downstream map output still does."
        ),
    )
    parser.add_argument(
        "--source",
        help=(
            "Image the warp is applied to (applywarp -i), if it is on another grid "
            "than the warp, as for a T1w-to-template warp. Needed then to convert "
            "from or to FSL, and AFNI if either grid is oblique; without it the "
            "result is wrong. Only its grid is used. Cannot be used with --invert."
        ),
    )
    add_n_cpus_arg(parser)
    add_verbose_arg(parser)

    args = parser.parse_args()
    start_logging(args)

    try:
        convert_warp(
            input=args.input,
            output=args.output,
            from_type=args.from_type,
            to_type=args.to_type,
            from_format=args.from_format,
            to_format=args.to_format,
            axis=args.axis,
            frame=args.frame,
            invert=args.invert,
            source=args.source,
            verbose=args.verbose,
            n_cpus=args.n_cpus,
        )
    except ValueError as e:
        parser.error(name_frame_flag(str(e)))
