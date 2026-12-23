"""Implement the ``wk-apply-warp`` command (resample an image through a warp).

``wk-apply-warp`` resamples a 3D or 4D image through a 1-channel displacement
map or a 3-channel displacement field, frame by frame for time series.
:func:`apply_warp` is the Python entry point; :func:`main` is the command-line
interface.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np

from warpkit.utilities import (
    AXIS_MAP,
    INTERPOLATIONS,
    WARP_ITK_FLIPS,
    convert_warp,
    displacement_map_to_field,
    resample_image,
    setup_logging,
)

from . import epilog
from ._cli import add_version_arg
from ._frame_writer import FrameWriter
from ._metadata import ensure_image, ensure_images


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


def _build_transform_getter(
    sources: Sequence[PathLike[str] | str | nib.Nifti1Image],
    transform_type: str,
    phase_encoding_axis: str | None,
    in_format: str,
) -> tuple[int, str, Callable[[int], nib.Nifti1Image]]:
    """Validate the transforms and return a per-frame accessor for them.

    Parameters
    ----------
    sources : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Transforms, as file paths or loaded images. More than one is a per-frame
        series of 4D ``(X, Y, Z, 3)`` displacement fields.
    transform_type : str
        ``"map"`` for a 1-channel displacement map or ``"field"`` for a
        3-channel displacement field.
    phase_encoding_axis : str or None
        Axis a displacement map is along (a key of
        :data:`warpkit.utilities.AXIS_MAP`). Required when
        ``transform_type`` is ``"map"``.
    in_format : str
        Convention of 3-channel fields: ``"itk"``, ``"fsl"``, ``"ants"`` or
        ``"afni"``.

    Returns
    -------
    n_frames : int
        Number of transform frames. 1 means a single transform to apply to
        every input frame.
    transform_type : str
        ``"map"`` or ``"field"``, describing the input transform.
    get_transform : Callable[[int], nib.Nifti1Image]
        Function that takes a 0-based frame index and returns that frame as an
        ITK-format displacement field ready for
        :func:`warpkit.utilities.resample_image`.

    Raises
    ------
    ValueError
        If several transform files are given with ``transform_type="map"`` or
        any of them is not 4D with 3 channels; if ``phase_encoding_axis`` is
        missing for a map; or if a map is not 3D/4D or a field is not
        ``(X, Y, Z, 3)`` or ``(X, Y, Z, T, 3)``.
    """
    transforms = ensure_images(sources)
    # Single-frame transforms are converted to ITK once, up front. The frames of
    # a series are read and converted on each call, so only one is in memory.
    if len(transforms) > 1:
        if transform_type != "field":
            raise ValueError(
                "transform_type='map' is incompatible with a multi-file "
                "transform series (each file must be a 3-channel field). "
                "Pass a single 4D map series or use transform_type='field'."
            )
        for t in transforms:
            if t.ndim != 4 or t.shape[-1] != 3:
                raise ValueError(
                    "when transform is a series, each file must be a 4D "
                    f"3-channel field (X,Y,Z,3); got shape {t.shape}"
                )

        def get_series(i: int) -> nib.Nifti1Image:
            # Load the file again rather than reading through transforms[i],
            # which would keep hold of its data and, for a compressed file, of
            # a buffer of several MB.
            t = ensure_image(sources[i])
            frame_img = nib.Nifti1Image(np.asarray(t.dataobj), t.affine, t.header)
            return convert_warp(frame_img, in_type=in_format, out_type="itk")

        return len(transforms), "field", get_series

    t = transforms[0]

    if transform_type == "map":
        if not phase_encoding_axis:
            raise ValueError(
                "phase_encoding_axis is required when the transform is a "
                "1-channel displacement map."
            )
        axis = cast(str, phase_encoding_axis)
        if t.ndim == 3:
            cached = displacement_map_to_field(t, axis=axis, format="itk", frame=0)
            return 1, "map", lambda _i: cached
        if t.ndim == 4:
            n = t.shape[-1]
            if n == 1:
                cached = displacement_map_to_field(t, axis=axis, format="itk", frame=0)
                return 1, "map", lambda _i: cached
            return (
                n,
                "map",
                lambda i: displacement_map_to_field(
                    t, axis=axis, format="itk", frame=i
                ),
            )
        raise ValueError(
            f"displacement map must be 3D or 4D; got {t.ndim}D shape {t.shape}"
        )

    # field
    if t.ndim == 4 and t.shape[-1] == 3:
        cached = convert_warp(t, in_type=in_format, out_type="itk")
        return 1, "field", lambda _i: cached
    if t.ndim == 5 and t.shape[-1] == 3:
        if t.shape[3] == 1:
            # ANTs / AFNI single-field convention (X,Y,Z,1,3)
            cached = convert_warp(t, in_type=in_format, out_type="itk")
            return 1, "field", lambda _i: cached
        n = t.shape[3]

        def get_5d_frame(i: int) -> nib.Nifti1Image:
            frame_data = np.asarray(t.dataobj[..., i, :])
            frame_img = nib.Nifti1Image(frame_data, t.affine, t.header)
            return convert_warp(frame_img, in_type=in_format, out_type="itk")

        return n, "field", get_5d_frame
    raise ValueError(
        "displacement field must be 4D (X,Y,Z,3) or 5D (X,Y,Z,T,3); "
        f"got shape {t.shape}"
    )


def apply_warp(
    *,
    input: PathLike[str] | str | nib.Nifti1Image,
    transform: Sequence[PathLike[str] | str | nib.Nifti1Image],
    output: PathLike[str] | str,
    transform_type: str,
    reference: PathLike[str] | str | nib.Nifti1Image | None = None,
    phase_encoding_axis: str | None = None,
    format: str = "itk",
    interpolation: str = "lanczos",
) -> ApplyWarpResult:
    """Resample an image through a displacement transform and write it.

    A 3D input is resampled once. A 4D input is resampled frame by frame:
    with an N-frame transform, input frame i uses transform frame i; a
    single-frame transform is applied to every input frame. Frames are read,
    resampled and written one at a time, so memory use does not grow with the
    length of a series given as files.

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
    output : PathLike[str] or str
        Path of the output NIfTI. It is written under a temporary name in the
        same folder and put in place when complete. Saved as float32, except for
        integer labels resampled with ``"nearest"``.
    transform_type : str
        ``"map"`` for 1-channel displacement maps (mm) along
        ``phase_encoding_axis``, or ``"field"`` for 3-channel displacement
        fields (mm). Must be ``"field"`` when several transforms are given.
    reference : PathLike[str] or str or nib.Nifti1Image or None, optional
        Image that defines the output grid. Defaults to ``input`` (its first
        frame if ``input`` is 4D).
    phase_encoding_axis : str or None, optional
        Axis the displacement maps are along: one of ``i``, ``j``, ``k``,
        ``x``, ``y``, ``z``, optionally followed by ``-``. Required when
        ``transform_type`` is ``"map"``.
    format : str, default "itk"
        Convention of 3-channel displacement fields: ``"itk"``, ``"fsl"``,
        ``"ants"`` or ``"afni"``. Not used for displacement maps.
    interpolation : str, default "lanczos"
        How the input image is interpolated: ``"nearest"``, ``"linear"``,
        ``"cubic"`` or ``"lanczos"``; see
        :func:`warpkit.utilities.resample_image`. Use ``"nearest"`` for label
        images and masks: integer labels are then saved exactly.

    Returns
    -------
    ApplyWarpResult
        Absolute path of the written image. A 4D input gives a 4D
        output with one frame per input frame.

    Raises
    ------
    ValueError
        If ``transform_type``, ``format``, ``phase_encoding_axis`` or
        ``interpolation`` is not an accepted value; if ``phase_encoding_axis`` is missing for a map;
        if the input or a transform has an unsupported shape; or if a
        multi-frame transform is applied to a 3D input or its frame count
        differs from the input's.
    """
    if transform_type not in ("map", "field"):
        raise ValueError(
            f"transform_type must be 'map' or 'field'; got {transform_type!r}"
        )
    if format not in WARP_ITK_FLIPS:
        raise ValueError(
            f"format must be one of {tuple(WARP_ITK_FLIPS)}; got {format!r}"
        )
    if phase_encoding_axis is not None and phase_encoding_axis not in AXIS_MAP:
        raise ValueError(
            f"phase_encoding_axis must be one of {tuple(AXIS_MAP)}; "
            f"got {phase_encoding_axis!r}"
        )
    if interpolation not in INTERPOLATIONS:
        raise ValueError(
            f"interpolation must be one of {INTERPOLATIONS}; got {interpolation!r}"
        )

    input_img = ensure_image(input)

    reference_img: nib.Nifti1Image
    if reference is not None:
        reference_img = ensure_image(reference)
    elif input_img.ndim == 3:
        reference_img = input_img
    else:
        reference_img = nib.Nifti1Image(
            np.asarray(input_img.dataobj[..., 0]),
            input_img.affine,
            input_img.header,
        )

    n_transform, post_transform_type, get_transform = _build_transform_getter(
        transform,
        transform_type=transform_type,
        phase_encoding_axis=phase_encoding_axis,
        in_format=format,
    )

    if input_img.ndim == 3:
        n_input = 1
    elif input_img.ndim == 4:
        n_input = input_img.shape[-1]
    else:
        raise ValueError(
            f"input image must be 3D or 4D; got {input_img.ndim}D shape "
            f"{input_img.shape}"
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

    print(
        f"  input frames: {n_input}; transform frames: {n_transform} "
        f"(type={post_transform_type}); interpolation: {interpolation}"
    )

    is_series = input_img.ndim == 4
    # "nearest" keeps integer labels as they are. Anything else is saved as
    # float32: the reference's data type may be too coarse, and scaling to an
    # integer type would need the range of the whole series.
    in_dtype = np.asarray(input_img.dataobj[(slice(1),) * input_img.ndim]).dtype
    keep_integers = interpolation == "nearest" and np.issubdtype(in_dtype, np.integer)
    header = cast(nib.Nifti1Header, reference_img.header).copy()
    zoom_t = None
    if is_series:
        in_header = cast(nib.Nifti1Header, input_img.header)
        zoom_t = float(np.asarray(in_header.get_zooms())[3])
        header.set_xyzt_units(header.get_xyzt_units()[0], in_header.get_xyzt_units()[1])

    writer = FrameWriter(
        Path(str(output)).resolve(),
        (*reference_img.shape[:3], n_input) if is_series else reference_img.shape[:3],
        np.asarray(reference_img.affine),
        header,
        in_dtype if keep_integers else np.float32,
        zoom_t=zoom_t,
    )
    print(f"Saving resampled image to {writer.path}...")
    with writer:
        for i in range(n_input):
            data = input_img.dataobj[..., i] if is_series else input_img.dataobj
            frame_img = nib.Nifti1Image(
                np.asarray(data), input_img.affine, input_img.header
            )
            resampled = resample_image(
                reference_img,
                frame_img,
                get_transform(i if n_transform > 1 else 0),
                interpolation,
            )
            writer.write(np.asarray(resampled.dataobj))
            if (i + 1) % 10 == 0 or (i + 1) == n_input:
                print(f"  resampled frame {i + 1}/{n_input}")
    print("Done.")
    return ApplyWarpResult(output=writer.path)


def main():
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
            "single-frame transform broadcasts across all input frames."
        ),
        epilog=f"{epilog} 04/24/2026",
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
        required=True,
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
        required=True,
        help=(
            "Transform type. 'map' = 1-channel displacement magnitudes along "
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
        help="Format of the input transform when it is a 3-channel field (default: itk).",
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

    args = parser.parse_args()
    setup_logging()
    print(f"wk-apply-warp: {args}")

    # Map ValueError messages onto the dash-form CLI flags so existing
    # parser.error-style error text continues to make sense to CLI users.
    try:
        apply_warp(
            input=args.input,
            transform=args.transform,
            output=args.output,
            transform_type=args.transform_type,
            reference=args.reference,
            phase_encoding_axis=args.phase_encoding_axis,
            format=args.format,
            interpolation=args.interpolation,
        )
    except ValueError as e:
        msg = str(e)
        msg = msg.replace("transform_type=", "--transform-type=")
        msg = msg.replace("phase_encoding_axis", "--phase-encoding-axis")
        parser.error(msg)
