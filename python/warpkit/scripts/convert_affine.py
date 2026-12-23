"""Implement the ``wk-convert-affine`` command (convert affine transform files).

``wk-convert-affine`` converts affines between the files of AFNI, FSL and ANTs/ITK,
one or a series with one per frame, and can invert them. :func:`convert_affine` is
the Python entry point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib
import numpy as np

from warpkit._progress import count_of
from warpkit.transforms import AFFINE_FORMATS, read_affines, write_affines

from . import epilog
from ._cli import add_verbose_arg, add_version_arg, start_logging
from ._metadata import ensure_image
from ._warp_io import check_choice

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ConvertAffineResult:
    """Output paths written by :func:`convert_affine`.

    Parameters
    ----------
    output : list[Path]
        Absolute paths of the written files.

    Attributes
    ----------
    output : list[Path]
        Absolute paths of the written files, or of the folder for a series of FSL
        matrices, in the order given to :func:`convert_affine`.
    """

    output: list[Path]


def convert_affine(
    *,
    input: Sequence[PathLike[str] | str],
    output: Sequence[PathLike[str] | str],
    from_format: str,
    to_format: str,
    source: PathLike[str] | str | nib.Nifti1Image | None = None,
    reference: PathLike[str] | str | nib.Nifti1Image | None = None,
    invert: bool = False,
) -> ConvertAffineResult:
    """Convert affine transform files between AFNI, FSL and ANTs/ITK.

    Parameters
    ----------
    input : Sequence[PathLike[str] or str]
        The affines: one file, an ``mcflirt -mats`` folder, or a file for each
        frame. An AFNI ``.aff12.1D`` file has a row for each frame.
    output : Sequence[PathLike[str] or str]
        Where to save them: one path for each, or one for all. One path for several
        is an AFNI file with a row for each, a folder like that of
        ``mcflirt -mats`` for FSL, or an ITK text file, which
        ``antsApplyTransforms`` cannot use as a series. AFNI names must end in
        ``.1D``, and ANTs/ITK names in ``.txt``, ``.tfm`` or ``.mat``.
    from_format : str
        Format of the input: ``"afni"``, ``"fsl"``, ``"ants"`` or ``"itk"``. The last
        two are the same.
    to_format : str
        Format of the output, as for ``from_format``.
    source : PathLike[str] or str or nib.Nifti1Image or None, optional
        Image that was registered: AFNI's ``-source``, FLIRT's ``-in``, ANTs' moving
        image. Only its grid is used. Required if either format is ``"afni"`` or
        ``"fsl"``, whose files depend on the grids.
    reference : PathLike[str] or str or nib.Nifti1Image or None, optional
        Image it was registered to: AFNI's ``-base``, FLIRT's ``-ref``, ANTs' fixed
        image. Only its grid is used. Required like ``source``, but for a series the
        default is ``source``, as in motion correction.
    invert : bool, default False
        Save the inverse, which leads from ``reference`` to ``source``. The two
        images still describe the input.

    Returns
    -------
    ConvertAffineResult
        Absolute paths of the written files.

    Raises
    ------
    ValueError
        If a format is unknown, an image is needed but missing or has a
        contradictory header, a file cannot be read, or the output paths do not suit
        the number of transforms or the format.
    """
    check_choice("from_format", from_format, AFFINE_FORMATS)
    check_choice("to_format", to_format, AFFINE_FORMATS)
    if not input or not output:
        raise ValueError("give at least one input and one output")
    needs_grids = [f for f in (from_format, to_format) if f in ("afni", "fsl")]
    if needs_grids and source is None:
        raise ValueError(
            f"{needs_grids[0]} affines depend on the image grids: give --source, the "
            "image that was registered, and --reference, the one it was registered to"
        )
    source_img = None if source is None else ensure_image(source)
    # without a reference, taken as motion correction: checked below
    reference_img = source_img if reference is None else ensure_image(reference)
    matrices = read_affines(
        input[0] if len(input) == 1 else input,
        from_format,
        moving=source_img,
        reference=reference_img,
    )
    if needs_grids and reference is None and len(matrices) == 1:
        raise ValueError(
            f"{needs_grids[0]} affines depend on the image grids: give --reference, "
            "the image this one was registered to"
        )
    if invert:
        matrices = np.linalg.inv(matrices)
        # exact, whatever the inverse rounded it to
        matrices[:, 3] = [0, 0, 0, 1]
        source_img, reference_img = reference_img, source_img
    logger.info(
        "%s: %s -> %s%s",
        count_of(len(matrices), "affines"),
        from_format,
        to_format,
        " (inverted)" if invert else "",
    )
    if to_format in ("ants", "itk") and len(output) == 1 < len(matrices):
        logger.warning(
            "antsApplyTransforms applies all %d transforms in a file one after "
            "another; to use them per frame there, give an output for each",
            len(matrices),
        )
    paths = write_affines(
        [Path(p).resolve() for p in output],
        matrices,
        to_format,
        moving=source_img,
        reference=reference_img,
    )
    for path in paths:
        logger.info("Saved %s", path)
    return ConvertAffineResult(output=paths)


def main() -> None:
    """Run the ``wk-convert-affine`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`convert_affine` with
    them. Invalid arguments are reported as an argparse usage error (exit
    status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Convert affine transform files between AFNI (.aff12.1D), FSL (FLIRT "
            ".mat or an mcflirt -mats folder) and ANTs/ITK (.txt or .mat), one or "
            "a series with one per frame, and (with --invert) invert them."
        ),
        epilog=epilog,
    )
    add_version_arg(parser)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Affine file, mcflirt -mats folder, or a file for each frame.",
    )
    parser.add_argument(
        "--output",
        nargs="+",
        required=True,
        help=(
            "Output path for each affine, or one for all of a series: an AFNI file "
            "with a row for each, a folder of MAT_0000, MAT_0001, ... for FSL, or an "
            "ITK text file (which antsApplyTransforms cannot use as a series). AFNI "
            "names must end in .1D, ANTs/ITK names in .txt, .tfm or .mat."
        ),
    )
    parser.add_argument(
        "--from-format",
        choices=AFFINE_FORMATS,
        required=True,
        help="Format of the input. 'itk' and 'ants' are the same.",
    )
    parser.add_argument(
        "--to-format",
        choices=AFFINE_FORMATS,
        required=True,
        help="Format of the output.",
    )
    parser.add_argument(
        "--source",
        help=(
            "Image that was registered (3dAllineate -source, flirt -in). Only its "
            "grid is used. Required if either format is afni or fsl."
        ),
    )
    parser.add_argument(
        "--reference",
        help=(
            "Image it was registered to (3dAllineate -base, flirt -ref). Only its "
            "grid is used. Required like --source; for a series, such as motion "
            "correction, the default is --source."
        ),
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help=(
            "Save the inverse, from --reference to --source. The two images still "
            "describe the input."
        ),
    )
    add_verbose_arg(parser)

    args = parser.parse_args()
    start_logging(args)
    try:
        convert_affine(
            input=args.input,
            output=args.output,
            from_format=args.from_format,
            to_format=args.to_format,
            source=args.source,
            reference=args.reference,
            invert=args.invert,
        )
    except ValueError as error:
        parser.error(str(error))
