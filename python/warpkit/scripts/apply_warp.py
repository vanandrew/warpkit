"""Implement the ``wk-apply-warp`` command (resample an image through a warp).

``wk-apply-warp`` resamples a 3D or 4D image through a 1-channel displacement
map or a 3-channel displacement field, frame by frame for time series.
:func:`apply_warp` is the Python entry point; :func:`main` is the command-line
interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib
import numpy as np

from warpkit._dataobj import FrameReader, _frame_time, _read_slice, _require_real
from warpkit._progress import Stage
from warpkit._warp_formats import (
    _apply_orientation,
    _forget_old_data,
    _ras_grid,
    _RasGrid,
)
from warpkit._warp_kernels import _resample_frame
from warpkit.concurrency import limits_cpus, run_executor, thread_count
from warpkit.transforms import check_distinct_paths, same_grid
from warpkit.utilities import (
    AXIS_MAP,
    INTERPOLATIONS,
    WARP_ITK_FLIPS,
)

from . import epilog
from ._cli import (
    add_n_cpus_arg,
    add_verbose_arg,
    add_version_arg,
    replace_names,
    start_logging,
    usage_errors,
)
from ._frame_writer import EncodedFrame, FrameWriter, write_together
from ._metadata import ensure_image, ensure_images
from ._transform_chain import (
    ImageSource,
    TransformChain,
    TransformStep,
    build_transform_getter,
)
from ._warp_io import check_choice

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ApplyWarpResult:
    """Output paths written by :func:`apply_warp`.

    Parameters
    ----------
    outputs : tuple[Path, ...]
        Absolute paths of the resampled NIfTIs.

    Attributes
    ----------
    outputs : tuple[Path, ...]
        Absolute paths of the resampled NIfTIs, in the order of the inputs.
    """

    outputs: tuple[Path, ...]

    @property
    def output(self) -> Path:
        """Absolute path of the resampled NIfTI, or of the first of several."""
        return self.outputs[0]


@dataclass(frozen=True, slots=True)
class _Job:
    """One image to resample: where its frames come from and go to.

    ``transform`` is the position of its transform among those of all images.
    """

    transform: int
    frames: FrameReader
    input_grid: _RasGrid
    output_grid: _RasGrid
    writer: FrameWriter


# The header fields with the voxel sizes and the two orientations.
_GRID_FIELDS = (
    "pixdim",
    *("sform_code", "srow_x", "srow_y", "srow_z"),
    *("qform_code", "quatern_b", "quatern_c", "quatern_d"),
    *("qoffset_x", "qoffset_y", "qoffset_z"),
)


def _grid_key(img: nib.Nifti1Image) -> tuple[object, ...]:
    """All that a transform may depend on in the image it is applied to.

    FSL's coordinates also depend on the voxel sizes in the header, and are refused
    if its two orientations disagree. The header is compared as it is stored: an
    orientation that is not used may be invalid.
    """
    pixdim, *orientations = (np.asarray(img.header[name]) for name in _GRID_FIELDS)
    return (
        img.shape[:3],
        np.asarray(img.affine).tobytes(),
        pixdim[:4].tobytes(),
        *(field.tobytes() for field in orientations),
    )


def _count_frames(img: nib.Nifti1Image) -> int:
    """Return the number of frames of an input image, 1 if it is 3D."""
    if img.ndim not in (3, 4):
        raise ValueError(
            f"input image must be 3D or 4D; got {img.ndim}D shape {img.shape}"
        )
    return img.shape[3] if img.ndim == 4 else 1


# The header fields that say something about the values or the timing of an image,
# rather than its grid.
_DATA_FIELDS = (
    *("cal_min", "cal_max", "descrip", "aux_file"),
    *("intent_code", "intent_name", "intent_p1", "intent_p2", "intent_p3"),
    "toffset",
)
_SLICE_FIELDS = ("slice_start", "slice_end", "slice_code", "slice_duration")
_AFNI_EXTENSION = 4
# The lowest three bits of ``xyzt_units`` are the unit of length, the next three that
# of time.
_LENGTH_UNITS = (0, 1, 2, 3)
_TIME_UNITS = (0, 8, 16, 24, 32, 40, 48)


def _output_header(
    input_img: nib.Nifti1Image, reference: nib.Nifti1Image | None
) -> nib.Nifti1Header:
    """Return a header for a resampled image.

    The grid is the reference's, and all else that the header says is the input's.
    """
    in_header = input_img.header
    if reference is None:
        header = in_header.copy()
        # it holds the range of the values, which resampling changes
        for i in reversed(range(len(header.extensions))):
            if header.extensions[i].get_code() == _AFNI_EXTENSION:
                del header.extensions[i]
    else:
        header = reference.header.copy()
        _forget_old_data(header)
        for field in _DATA_FIELDS:
            header[field] = in_header[field]
        for field in _SLICE_FIELDS:
            header[field] = 0
    # nibabel refuses codes that do not exist
    length = int(header["xyzt_units"]) & 0b111
    time = int((in_header if input_img.ndim == 4 else header)["xyzt_units"]) & 0b111000
    header["xyzt_units"] = (length if length in _LENGTH_UNITS else 0) | (
        time if time in _TIME_UNITS else 0
    )
    return header


def _prepare(
    transform: int,
    input_img: nib.Nifti1Image,
    reference: nib.Nifti1Image | None,
    output: PathLike[str] | str,
    interpolation: str,
) -> _Job:
    """Work out the grids, header and data type of an output image.

    ``reference`` defines the output grid; None stands for the input's own.
    """
    is_series = input_img.ndim == 4
    grid_img = input_img if reference is None else reference
    # "nearest" keeps integer labels as they are. Anything else is saved as
    # float32: the reference's data type may be too coarse, and scaling to an
    # integer type would need the range of the whole series.
    dtype = np.asarray(
        _read_slice(input_img.dataobj, (slice(1),) * input_img.ndim)
    ).dtype
    if interpolation != "nearest" or not np.issubdtype(dtype, np.integer):
        dtype = np.dtype(np.float32)
    header = _output_header(input_img, reference)
    zoom_t = _frame_time(input_img) if is_series else None
    shape = grid_img.shape[:3]
    writer = FrameWriter(
        Path(str(output)).resolve(),
        (*shape, input_img.shape[3]) if is_series else shape,
        np.asarray(grid_img.affine),
        header,
        dtype,
        zoom_t=zoom_t,
    )
    return _Job(
        transform,
        FrameReader(input_img.dataobj),
        _ras_grid(input_img),
        _ras_grid(grid_img),
        writer,
    )


def _as_list(images: ImageSource | Sequence[ImageSource]) -> list[ImageSource]:
    """Return one image, or several, as a list."""
    if isinstance(images, str | PathLike | nib.Nifti1Image):
        return [images]
    return list(images)


@limits_cpus()
def apply_warp(
    *,
    input: ImageSource | Sequence[ImageSource],
    transform: Sequence[PathLike[str] | str | nib.Nifti1Image] | None = None,
    output: PathLike[str] | str | Sequence[PathLike[str] | str],
    transform_type: str | None = None,
    reference: PathLike[str] | str | nib.Nifti1Image | None = None,
    phase_encoding_axis: str | None = None,
    format: str | None = None,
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

    Several inputs on the same grid, such as the echoes of a run, can be resampled
    through the same transform in one call, which is faster than one call for each.

    Give either ``transform``, for one displacement transform, or ``steps``, for a
    chain that may mix displacement maps, fields and affines. A chain is combined
    first, so the image is interpolated only once.

    Parameters
    ----------
    input : PathLike[str] or str or nib.Nifti1Image, or a sequence of them
        Image to resample (3D or 4D), as a file path or a loaded image. Several
        images must have the same grid and number of frames.
    transform : Sequence[PathLike[str] or str or nib.Nifti1Image]
        One or more displacement transforms, as file paths or loaded images.
        A single transform may be a displacement map (3D, or 4D with frames
        along the last axis) or a displacement field (4D ``(X, Y, Z, 3)``,
        or 5D ``(X, Y, Z, T, 3)`` for a series). Several transforms form a
        per-frame series and must each be a 4D ``(X, Y, Z, 3)`` field.
        Not used with ``steps``.
    output : PathLike[str] or str, or a sequence of them
        Path of the output NIfTI, one for each input. It is written under a temporary name in the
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
    format : str or None, optional
        Convention of 3-channel displacement fields: ``"itk"`` (the default),
        ``"fsl"``, ``"ants"`` or ``"afni"``. Not used for displacement maps, and not
        to be given with ``steps``. FSL and AFNI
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
        Absolute paths of the written images. A 4D input gives a 4D
        output with one frame per input frame.

    Raises
    ------
    ValueError
        If ``transform_type``, ``format``, ``phase_encoding_axis`` or
        ``interpolation`` is not an accepted value; if ``phase_encoding_axis`` is
        missing for a map; if both or neither of ``transform`` and ``steps`` are
        given; if a step cannot be used; if the inputs differ in grid or number of
        frames, or there is not one output for each;
        if the input or a transform has an unsupported shape; or if a
        multi-frame transform has another number of frames than the input.
    """
    if (transform is None) == (steps is None):
        raise ValueError("give either transform or steps, and not both")
    if steps is not None and (transform_type or phase_encoding_axis or format):
        raise ValueError(
            "transform_type, phase_encoding_axis and format do not apply to steps, "
            "which each have their own"
        )
    if format is None:
        format = "itk"
    if transform is not None and transform_type is None:
        raise ValueError("transform_type is required: 'map' or 'field'")
    if transform is not None and transform_type not in ("map", "field"):
        raise ValueError(
            f"transform_type must be 'map' or 'field'; got {transform_type!r}"
        )
    check_choice("format", format, WARP_ITK_FLIPS)
    if phase_encoding_axis is not None:
        check_choice("phase_encoding_axis", phase_encoding_axis, AXIS_MAP)
    check_choice("interpolation", interpolation, INTERPOLATIONS)

    input_imgs = ensure_images(_as_list(input))
    output_paths = [output] if isinstance(output, str | PathLike) else list(output)
    if not input_imgs:
        raise ValueError("no input image given")
    _require_real(*input_imgs)
    if len(output_paths) != len(input_imgs):
        raise ValueError(
            f"got {len(input_imgs)} input image(s) but {len(output_paths)} output "
            "path(s); give one output per input"
        )
    input_img = input_imgs[0]

    n_input = _count_frames(input_img)
    for number, other in enumerate(input_imgs[1:], start=2):
        if _count_frames(other) != n_input or not same_grid(other, input_img):
            raise ValueError(
                "input images must have the same grid and number of frames; image "
                f"{number}, of shape {other.shape}, differs from the first, of shape "
                f"{input_img.shape}"
            )

    reference_img = None if reference is None else ensure_image(reference)

    def read_transforms(
        img: nib.Nifti1Image, resources: ExitStack
    ) -> tuple[int, str, Callable[[int], nib.Nifti1Image]]:
        """Return the number, kind and accessor of the transforms for an input."""
        if steps is None:
            # checked at the top
            assert transform is not None and transform_type is not None
            return build_transform_getter(
                transform,
                transform_type=transform_type,
                phase_encoding_axis=phase_encoding_axis,
                in_format=format,
                moving=img,
                resources=resources,
            )
        chain = TransformChain(steps, img, n_input, resources)
        if reference_img is None and (
            chain.grid is None or not same_grid(chain.grid, img)
        ):
            raise ValueError(
                "the steps lead to another grid than the input's; give a reference "
                "image for the output grid"
            )
        if img is input_img:
            logger.info("Steps, from input to output:\n%s", chain.describe())
        output_grid = img if reference_img is None else reference_img
        return chain.n_frames, "steps", chain.displacements(output_grid)

    # closes the files that are read, also after an error
    with ExitStack() as resources:
        # Images share a transform only if it is exactly the same for them, so that
        # each comes out as it would alone. A single map, ITK or ANTs field does not
        # depend on the image.
        same_for_all = steps is None and (
            transform_type == "map" or format in ("itk", "ants")
        )
        keys = [() if same_for_all else _grid_key(img) for img in input_imgs]
        distinct = list(dict.fromkeys(keys))
        transforms = [
            read_transforms(input_imgs[keys.index(key)], resources) for key in distinct
        ]
        n_transform, kind, _ = transforms[0]

        if n_transform > 1 and n_transform != n_input:
            raise ValueError(
                f"transform has {n_transform} frame(s) but input has {n_input}; "
                "they must match (or pass a single-frame transform to broadcast)."
            )

        logger.info(
            f"Input images: {len(input_imgs)}; frames: {n_input}; transform frames: "
            f"{n_transform} (type={kind}); interpolation: {interpolation}"
        )

        jobs = [
            _prepare(distinct.index(key), img, reference_img, path, interpolation)
            for key, img, path in zip(keys, input_imgs, output_paths, strict=True)
        ]
        # the paths that are written: ".nii" is added to a name without extension
        check_distinct_paths([job.writer.path for job in jobs])
        for job in jobs:
            resources.enter_context(job.frames)

        def resample(i: int) -> list[EncodedFrame]:
            """Return frame ``i`` of every image, ready to be written."""
            fields = [get(i if n_transform > 1 else 0) for _, _, get in transforms]
            encoded: list[EncodedFrame] = []
            for job in jobs:
                frame = _resample_frame(
                    job.output_grid,
                    job.frames.read(i),
                    job.input_grid,
                    fields[job.transform],
                    interpolation,
                )
                frame = _apply_orientation(frame, job.output_grid.from_ras)
                encoded.append(job.writer.encode(frame))
            return encoded

        writers = [job.writer for job in jobs]
        with write_together(writers), Stage("Resampling", n_input) as stage:

            def write(_i: int, frames: list[EncodedFrame]) -> None:
                for job, frame in zip(jobs, frames, strict=True):
                    job.writer.write(frame)
                stage.step()

            run_executor(
                thread_count(),
                resample,
                zip(range(n_input)),
                post_fn=write,
                n_items=n_input,
                in_order=True,
            )
    for job in jobs:
        logger.info("Saved %s", job.writer.path)
    return ApplyWarpResult(outputs=tuple(job.writer.path for job in jobs))


def _name_flags(message: str) -> str:
    """Word an error of :func:`apply_warp` for the command line."""
    return replace_names(
        message,
        {
            "transform_type": "--transform-type",
            "phase_encoding_axis": "--phase-encoding-axis",
            "and format do": "and --format do",
        },
    )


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
        nargs="+",
        help=(
            "Image to resample (3D or 4D). Give several, such as the echoes of a "
            "run, to resample them all through the same transform; they must have "
            "the same grid and number of frames."
        ),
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
        nargs="+",
        help="Output NIfTI path, one for each --input in the same order.",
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
        help=(
            "Format of a --transform that is a 3-channel field (default: itk). FSL fields must hold relative displacements in mm, not absolute "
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

    with usage_errors(parser, _name_flags):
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
