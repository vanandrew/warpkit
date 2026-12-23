"""Implement the ``wk-apply-warp`` command (resample an image through a warp).

``wk-apply-warp`` resamples a 3D or 4D image through a 1-channel displacement
map or a 3-channel displacement field, frame by frame for time series.
:func:`apply_warp` is the Python entry point; :func:`main` is the command-line
interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from warpkit._dataobj import _read_slice
from warpkit._progress import Stage
from warpkit._warp_formats import _apply_orientation, _ras_grid
from warpkit._warp_kernels import _resample_frame
from warpkit.concurrency import limits_cpus, run_executor, thread_count
from warpkit.transforms import same_grid
from warpkit.utilities import (
    AXIS_MAP,
    INTERPOLATIONS,
    WARP_ITK_FLIPS,
)

from . import epilog
from ._cli import add_n_cpus_arg, add_verbose_arg, add_version_arg, start_logging
from ._frame_writer import FrameWriter
from ._metadata import ensure_image
from ._transform_chain import TransformChain, TransformStep, build_transform_getter
from ._warp_io import check_choice

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ApplyWarpResult:
    """Output path written by :func:`apply_warp`.

    Parameters
    ----------
    output : Path
        Absolute path of the resampled NIfTI.

    Attributes
    ----------
    output : Path
        Absolute path of the resampled NIfTI.
    """

    output: Path


@limits_cpus()
def apply_warp(
    *,
    input: PathLike[str] | str | nib.Nifti1Image,
    transform: Sequence[PathLike[str] | str | nib.Nifti1Image] | None = None,
    output: PathLike[str] | str,
    transform_type: str | None = None,
    reference: PathLike[str] | str | nib.Nifti1Image | None = None,
    phase_encoding_axis: str | None = None,
    format: str = "itk",
    interpolation: str = "lanczos",
    steps: Sequence[TransformStep] | None = None,
    n_cpus: int | None = None,
) -> ApplyWarpResult:
    """Resample an image through one transform or a chain of them and write it.

    A 3D input is resampled once. A 4D input is resampled frame by frame:
    with an N-frame transform, input frame i uses transform frame i; a
    single-frame transform is applied to every input frame. Several frames are
    resampled at a time, at most two per CPU, so memory use does not grow with the
    length of a series given as files.

    Give either ``transform``, for one displacement transform, or ``steps``, for a
    chain that may mix displacement maps, fields and affines. A chain is combined
    first, so the image is interpolated only once.

    Parameters
    ----------
    input : PathLike[str] or str or nib.Nifti1Image
        Image to resample (3D or 4D), as a file path or a loaded image.
    transform : Sequence[PathLike[str] or str or nib.Nifti1Image]
        One or more displacement transforms, as file paths or loaded images.
        A single transform may be a displacement map (3D, or 4D with frames
        along the last axis) or a displacement field (4D ``(X, Y, Z, 3)``,
        or 5D ``(X, Y, Z, T, 3)`` for a series). Several transforms form a
        per-frame series and must each be a 4D ``(X, Y, Z, 3)`` field.
        Not used with ``steps``.
    output : PathLike[str] or str
        Path of the output NIfTI. It is written under a temporary name in the
        same folder and put in place when complete. Saved as float32, except for
        integer labels resampled with ``"nearest"``.
    transform_type : str
        ``"map"`` for 1-channel displacement maps (mm) along
        ``phase_encoding_axis``, or ``"field"`` for 3-channel displacement
        fields (mm). Must be ``"field"`` when several transforms are given.
        Required with ``transform``.
    reference : PathLike[str] or str or nib.Nifti1Image or None, optional
        Image that defines the output grid. Defaults to ``input`` (its first
        frame if ``input`` is 4D). Required when ``steps`` lead to another grid.
    phase_encoding_axis : str or None, optional
        Axis the displacement maps are along: one of ``i``, ``j``, ``k``,
        ``x``, ``y``, ``z``, optionally followed by ``-``. Required when
        ``transform_type`` is ``"map"``.
    format : str, default "itk"
        Convention of 3-channel displacement fields: ``"itk"``, ``"fsl"``,
        ``"ants"`` or ``"afni"``. Not used for displacement maps. FSL and AFNI
        fields are taken to lead to the grid of ``input``. FSL fields must hold
        relative displacements in mm, not absolute ones or FNIRT coefficients.
    interpolation : str, default "lanczos"
        How the input image is interpolated: ``"nearest"``, ``"linear"``,
        ``"cubic"`` or ``"lanczos"``; see
        :func:`warpkit.utilities.resample_image`. Use ``"nearest"`` for label
        images and masks: integer labels are then saved exactly.
    steps : Sequence[TransformStep] or None, optional
        Transforms in processing order, from ``input`` to the output: the first
        is the first one the data went through. A MEDIC map belongs before
        motion correction if it was computed from uncorrected data.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: all available).

    Returns
    -------
    ApplyWarpResult
        Absolute path of the written image. A 4D input gives a 4D
        output with one frame per input frame.

    Raises
    ------
    ValueError
        If ``transform_type``, ``format``, ``phase_encoding_axis`` or
        ``interpolation`` is not an accepted value; if ``phase_encoding_axis`` is
        missing for a map; if both or neither of ``transform`` and ``steps`` are
        given; if a step cannot be used;
        if the input or a transform has an unsupported shape; or if a
        multi-frame transform is applied to a 3D input or its frame count
        differs from the input's.
    """
    if (transform is None) == (steps is None):
        raise ValueError("give either transform or steps, and not both")
    if steps is not None and (transform_type or phase_encoding_axis):
        raise ValueError(
            "transform_type and phase_encoding_axis do not apply to steps, which "
            "each have their own"
        )
    if transform is not None and transform_type not in ("map", "field"):
        raise ValueError(
            f"transform_type must be 'map' or 'field'; got {transform_type!r}"
        )
    check_choice("format", format, WARP_ITK_FLIPS)
    if phase_encoding_axis is not None:
        check_choice("phase_encoding_axis", phase_encoding_axis, AXIS_MAP)
    check_choice("interpolation", interpolation, INTERPOLATIONS)

    input_img = ensure_image(input)

    if input_img.ndim == 3:
        n_input = 1
    elif input_img.ndim == 4:
        n_input = input_img.shape[-1]
    else:
        raise ValueError(
            f"input image must be 3D or 4D; got {input_img.ndim}D shape "
            f"{input_img.shape}"
        )

    chain = None
    if steps is not None:
        chain = TransformChain(steps, input_img, n_input)
        if reference is None and (
            chain.grid is None or not same_grid(chain.grid, input_img)
        ):
            raise ValueError(
                "the steps lead to another grid than the input's; give a reference "
                "image for the output grid"
            )

    reference_img: nib.Nifti1Image
    if reference is not None:
        reference_img = ensure_image(reference)
    elif input_img.ndim == 3:
        reference_img = input_img
    else:
        reference_img = nib.Nifti1Image(
            np.asarray(_read_slice(input_img.dataobj, (..., 0))),
            input_img.affine,
            input_img.header,
        )

    if chain is not None:
        n_transform, kind = chain.n_frames, "steps"
        logger.info("Steps, from input to output:\n%s", chain.describe())
        get_transform = chain.displacements(reference_img)
    else:
        # checked at the top
        assert transform is not None and transform_type is not None
        n_transform, kind, get_transform = build_transform_getter(
            transform,
            transform_type=transform_type,
            phase_encoding_axis=phase_encoding_axis,
            in_format=format,
            moving=input_img,
        )

    if n_transform > 1 and n_input == 1:
        raise ValueError(
            f"got a {n_transform}-frame transform but input is 3D; input "
            "must be 4D when applying a series of transforms."
        )
    if n_transform > 1 and n_transform != n_input:
        raise ValueError(
            f"transform has {n_transform} frame(s) but input has {n_input}; "
            "they must match (or pass a single-frame transform to broadcast)."
        )

    logger.info(
        f"Input frames: {n_input}; transform frames: {n_transform} "
        f"(type={kind}); interpolation: {interpolation}"
    )

    is_series = input_img.ndim == 4
    # "nearest" keeps integer labels as they are. Anything else is saved as
    # float32: the reference's data type may be too coarse, and scaling to an
    # integer type would need the range of the whole series.
    in_dtype = np.asarray(
        _read_slice(input_img.dataobj, (slice(1),) * input_img.ndim)
    ).dtype
    keep_integers = interpolation == "nearest" and np.issubdtype(in_dtype, np.integer)
    header = reference_img.header.copy()
    zoom_t = None
    if is_series:
        in_header = input_img.header
        zoom_t = float(np.asarray(in_header.get_zooms())[3])
        header.set_xyzt_units(header.get_xyzt_units()[0], in_header.get_xyzt_units()[1])

    out_dtype = in_dtype if keep_integers else np.dtype(np.float32)
    writer = FrameWriter(
        Path(str(output)).resolve(),
        (*reference_img.shape[:3], n_input) if is_series else reference_img.shape[:3],
        np.asarray(reference_img.affine),
        header,
        out_dtype,
        zoom_t=zoom_t,
    )

    output_grid, input_grid = _ras_grid(reference_img), _ras_grid(input_img)

    def read_frames() -> Iterator[tuple[int, npt.NDArray[Any]]]:
        # read here, one after the other: a compressed file cannot be read in
        # any other order without starting over
        for i in range(n_input):
            index = (..., i) if is_series else ...
            yield i, np.asarray(_read_slice(input_img.dataobj, index))

    def resample(i: int, data: npt.NDArray[Any]) -> npt.NDArray[Any]:
        resampled = _resample_frame(
            output_grid,
            data,
            input_grid,
            get_transform(i if n_transform > 1 else 0),
            interpolation,
        )
        # in the output's data type, so that waiting frames take less memory
        return _apply_orientation(
            resampled.astype(out_dtype, copy=False), output_grid.from_ras
        )

    with writer, Stage("Resampling", n_input) as stage:

        def write(_i: int, frame: npt.NDArray[Any]) -> None:
            writer.write(frame)
            stage.step()

        run_executor(
            thread_count(),
            resample,
            read_frames(),
            post_fn=write,
            n_items=n_input,
            in_order=True,
        )
    logger.info("Saved %s", writer.path)
    return ApplyWarpResult(output=writer.path)


def main() -> None:
    """Run the ``wk-apply-warp`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`apply_warp` with
    them. Invalid arguments are reported as an argparse usage error (exit
    status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Resample an image through a displacement transform. Supports "
            "single-frame and time-series resampling with either 1-channel "
            "displacement maps (warpkit/medic output, along a single phase-"
            "encoding axis) or 3-channel displacement fields "
            "(ITK/FSL/ANTs/AFNI). When the transform has N frames, frame i "
            "of the input is resampled with frame i of the transform; a "
            "single-frame transform broadcasts across all input frames. Give "
            "--step repeatedly instead of --transform to combine displacements "
            "with AFNI, FSL or ANTs affines and fields in a single resampling."
        ),
        epilog=epilog,
    )
    add_version_arg(parser)
    parser.add_argument(
        "--input",
        required=True,
        help="Image to resample (3D or 4D).",
    )
    parser.add_argument(
        "--reference",
        help="Reference 3D grid for the output. Defaults to the input (frame 0 if 4D).",
    )
    parser.add_argument(
        "--transform",
        nargs="+",
        help=(
            "One or more displacement transforms. A single file may be a "
            "displacement map (1-channel along --phase-encoding-axis) or a "
            "displacement field (3-channel); the type must be declared via "
            "--transform-type. Pass multiple 4D fields (X,Y,Z,3) to apply a "
            "per-frame field series to a 4D input."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output NIfTI path.",
    )
    parser.add_argument(
        "--transform-type",
        choices=("map", "field"),
        help=(
            "Transform type, required with --transform. 'map' = 1-channel displacement magnitudes along "
            "--phase-encoding-axis. 'field' = 3-channel displacement vectors. "
            "Multi-file --transform must be 'field'."
        ),
    )
    parser.add_argument(
        "--phase-encoding-axis",
        choices=list(AXIS_MAP),
        metavar="AXIS",
        help=(
            "Axis the 1-channel displacement maps are along (one of: "
            f"{', '.join(AXIS_MAP)}). Required when the transform is a "
            "displacement map."
        ),
    )
    parser.add_argument(
        "--format",
        choices=list(WARP_ITK_FLIPS),
        default="itk",
        help=(
            "Format of the input transform when it is a 3-channel field (default: "
            "itk). FSL fields must hold relative displacements in mm, not absolute "
            "ones or FNIRT coefficients."
        ),
    )
    parser.add_argument(
        "--step",
        nargs="+",
        action="append",
        metavar=("KIND", "FILE|NAME=VALUE"),
        help=(
            "One transform of a chain; repeat it for each, in processing order "
            "from input to output. 'map FILE axis=AXIS' is a displacement map; "
            "'field FILE format=itk|fsl|ants|afni' a displacement field (from FSL, "
            "relative displacements in mm, not absolute ones or FNIRT "
            "coefficients); 'affine FILE "
            "format=afni|fsl|ants [ref=IMAGE] [invert=true]' an AFNI .aff12.1D, a "
            "FLIRT .mat or mcflirt folder, or an ANTs .mat/.txt. Each has one "
            "transform or one per input frame. ref= is the image an affine leads "
            "to: required for a single AFNI or FSL affine, and by default the "
            "grid is unchanged for one affine per frame. Put a MEDIC map before "
            "motion correction if it was computed from uncorrected data, and "
            "after it otherwise."
        ),
    )
    parser.add_argument(
        "--interpolation",
        choices=INTERPOLATIONS,
        default="lanczos",
        help=(
            "Interpolation of the input image (default: lanczos). Use 'nearest' "
            "for label images and masks. 'linear' and 'cubic' are faster than "
            "'lanczos' and keep less detail."
        ),
    )
    add_n_cpus_arg(parser)
    add_verbose_arg(parser)

    args = parser.parse_args()
    start_logging(args)

    # Report a ValueError as a usage error, naming the command-line options.
    try:
        steps = args.step and [TransformStep.parse(words) for words in args.step]
        apply_warp(
            input=args.input,
            transform=args.transform,
            output=args.output,
            transform_type=args.transform_type,
            reference=args.reference,
            phase_encoding_axis=args.phase_encoding_axis,
            format=args.format,
            interpolation=args.interpolation,
            steps=steps,
            n_cpus=args.n_cpus,
        )
    except ValueError as e:
        msg = str(e)
        msg = msg.replace("transform_type=", "--transform-type=")
        msg = msg.replace("phase_encoding_axis", "--phase-encoding-axis")
        parser.error(msg)
