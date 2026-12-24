"""Shared argparse argument builders for the warpkit CLI scripts.

Provides builders for options that are defined identically in several
``wk-*`` scripts: ``--version``, ``-n/--n-cpus``, the EPI
``--total-readout-time`` / ``--phase-encoding-direction`` pair,
``--phase-in-radians``, ``-z/--compress``, the masking and SVD settings,
``-v/--verbose``, and the ``--debug`` family. Also words errors for the command line.
"""

# Args whose help text is worded per script (``--magnitude``, ``--metadata``,
# ...) stay inline in each script so their wording can diverge.

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager

from nibabel.filebasedimages import ImageFileError
from nibabel.spatialimages import HeaderDataError

from warpkit import __version__
from warpkit.debug import DEBUG_IMAGES, DebugOptions
from warpkit.utilities import PE_DIRECTIONS, setup_logging

logger = logging.getLogger(__name__)


def add_version_arg(parser: argparse.ArgumentParser) -> None:
    """Add the standard ``--version`` option to an argument parser.

    The option prints the program name and the installed warpkit version, then
    exits.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the option to; modified in place.
    """
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )


def add_n_cpus_arg(parser: argparse.ArgumentParser, default: str = "all") -> None:
    """Add the standard ``-n/--n-cpus`` option to an argument parser.

    The option takes an integer number of CPUs. Without it the value is None, which
    leaves the number to the Python function.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the option to; modified in place.
    default : str, default "all"
        The number the Python function uses for None, for the help text.
    """
    parser.add_argument(
        "-n",
        "--n-cpus",
        type=int,
        help=f"Most CPUs to use (default: {default}).",
    )


def add_verbose_arg(parser: argparse.ArgumentParser) -> None:
    """Add the standard ``-v/--verbose`` option to an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the option to; modified in place.
    """
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print the arguments and a message for each frame.",
    )


def start_logging(args: argparse.Namespace) -> None:
    """Set up logging as asked for with :func:`add_verbose_arg`.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; logged at DEBUG level.
    """
    setup_logging(verbose=args.verbose)
    logger.debug("arguments: %s", vars(args))


@contextmanager
def usage_errors(
    parser: argparse.ArgumentParser, reword: Callable[[str], str] = str
) -> Iterator[None]:
    """Report errors about the arguments or input files as usage errors.

    Covers every ``ValueError``, files that are missing, damaged, may not be read or
    are not images, and images that do not fit in a NIfTI header. Other exceptions pass through.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser that prints the error and exits with status 2.
    reword : Callable[[str], str], optional
        Words the message of a ``ValueError`` for the command line. Messages about
        files are left as they are.
    """
    try:
        yield
    except ValueError as error:
        parser.error(reword(str(error)))
    except (ImageFileError, HeaderDataError) as error:
        parser.error(str(error))
    except OSError as error:
        # Errors about a damaged file have no number. Of those that have one, some
        # are not about the paths given, such as a full disk.
        about_paths = (
            FileNotFoundError,
            FileExistsError,
            IsADirectoryError,
            NotADirectoryError,
            PermissionError,
        )
        if error.errno is not None and not isinstance(error, about_paths):
            raise
        parser.error(str(error))


def replace_names(message: str, names: Mapping[str, str]) -> str:
    """Replace names in an error message, but not inside file names and paths.

    Parameters
    ----------
    message : str
        Error message of a Python entry point.
    names : Mapping[str, str]
        What to replace, and by what: ``svd_filt`` is replaced in
        ``svd_filt must be at least 1``, but not in ``svd_filt.json``.

    Returns
    -------
    str
        The message with the names replaced.
    """
    words = "|".join(re.escape(name) for name in names)
    return re.sub(
        rf"(?<![\w./\\-])({words})(?![\w/\\-]|\.\w)",
        lambda match: names[match[1]],
        message,
    )


def add_phase_in_radians_arg(parser: argparse.ArgumentParser) -> None:
    """Add the ``--phase-in-radians`` option to an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the option to; modified in place.
    """
    parser.add_argument(
        "--phase-in-radians",
        action="store_true",
        help=(
            "Use the phase as it is, because it is in radians already. By default "
            "its lowest and highest values are rescaled to -pi and pi."
        ),
    )


def add_compress_arg(parser: argparse.ArgumentParser) -> None:
    """Add the ``-z/--compress`` option to an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the option to; modified in place.
    """
    parser.add_argument(
        "-z",
        "--compress",
        action="store_true",
        help="Write the outputs as .nii.gz instead of .nii.",
    )


def add_unwrap_args(parser: argparse.ArgumentParser) -> None:
    """Add the settings of the phase unwrapping to an argument parser.

    They are ``--mask``, ``--automask-dilation`` and ``--temporal-threshold``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the options to; modified in place.
    """
    parser.add_argument(
        "--mask",
        metavar="FILE",
        help=(
            "Mask of the voxels to process, on the grid of the phase: 3D, or 4D "
            "with a mask for each frame. By default a mask is made from the data "
            "of each frame."
        ),
    )
    parser.add_argument(
        "--automask-dilation",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Voxels by which the mask made for each frame is grown (default: 3). "
            "Raise it if the edge of the brain is cut off; 0 turns it off. Not "
            "used with --mask."
        ),
    )
    parser.add_argument(
        "--temporal-threshold",
        type=float,
        default=0.98,
        metavar="R",
        help=(
            "How alike two frames must be, as a correlation, to be used to correct "
            "each other's unwrapping errors (default: 0.98). Lower it if a run "
            "with much motion leaves jumps between frames."
        ),
    )


def add_trt_pe_args(parser: argparse.ArgumentParser) -> None:
    """Add the ``--total-readout-time`` and ``--phase-encoding-direction`` options.

    Both options are optional at the parser level; their help text states
    that they are required unless ``--metadata`` is given.
    ``--total-readout-time`` takes a float in seconds and
    ``--phase-encoding-direction`` accepts one of
    :data:`warpkit.utilities.PE_DIRECTIONS`.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the options to; modified in place.
    """
    parser.add_argument(
        "--total-readout-time",
        type=float,
        help="Total readout time in seconds. Required unless --metadata is given.",
    )
    parser.add_argument(
        "--phase-encoding-direction",
        choices=PE_DIRECTIONS,
        metavar="DIR",
        help=(
            f"Phase encoding direction (one of: {', '.join(PE_DIRECTIONS)}). "
            "Required unless --metadata is given."
        ),
    )


def add_svd_args(parser: argparse.ArgumentParser) -> None:
    """Add the options of the SVD filters to an argument parser.

    They are ``--border-filt``, ``--border-fwhm`` and ``--svd-filt``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the options to; modified in place.
    """
    parser.add_argument(
        "--border-filt",
        nargs=2,
        type=int,
        default=(1, 5),
        metavar=("PASS1", "PASS2"),
        help=(
            "SVD components kept in the two passes of the border filter, which "
            "smooths the field maps around the edge of the brain (default: 1 5). "
            "Runs with fewer frames than the larger number skip it."
        ),
    )
    parser.add_argument(
        "--border-fwhm",
        type=float,
        default=4.0,
        metavar="MM",
        help=(
            "Width (FWHM) in mm of the Gaussian that smooths the field maps for "
            "the border filter (default: 4). 0 turns the smoothing off."
        ),
    )
    parser.add_argument(
        "--svd-filt",
        type=int,
        default=10,
        metavar="N",
        help=(
            "SVD components kept when denoising the field maps over time "
            "(default: 10). Fewer give smoother field maps, more keep faster "
            "changes. Runs with fewer frames than this skip it."
        ),
    )


def name_flags(message: str) -> str:
    """Name command-line options in an error about the arguments they set.

    Covers the options of :func:`add_svd_args`, :func:`add_unwrap_args` and
    :func:`add_phase_in_radians_arg`.

    Parameters
    ----------
    message : str
        Error message of a Python entry point.

    Returns
    -------
    str
        The message, worded for the command line.
    """
    names = (
        "border_filt",
        "border_fwhm",
        "svd_filt",
        "automask_dilation",
        "temporal_threshold",
        "phase_in_radians",
    )
    message = replace_names(message, {n: "--" + n.replace("_", "-") for n in names})
    return f"--{message}" if message.startswith("mask ") else message


def add_debug_args(parser: argparse.ArgumentParser, stages: Sequence[str]) -> None:
    """Add the ``--debug`` options to an argument parser.

    Read them back with :func:`debug_from_args`.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the options to; modified in place.
    stages : sequence of str
        Processing stages of this script that can be skipped.
    """
    group = parser.add_argument_group("debugging")
    group.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Save all intermediate images to the working directory and skip these "
            f"stages: {', '.join(stages)}. The options below control each part; "
            "without --debug they save images but skip nothing unless told to."
        ),
    )
    group.add_argument(
        "--debug-dir",
        metavar="DIR",
        help="Save intermediate images to this folder, created if needed.",
    )
    group.add_argument(
        "--debug-save",
        nargs="*",
        choices=DEBUG_IMAGES,
        metavar="IMAGE",
        help=(
            f"Intermediate images to save, from: {', '.join(DEBUG_IMAGES)} "
            "(default: all). Give no name to save none."
        ),
    )
    group.add_argument(
        "--debug-skip",
        nargs="*",
        choices=stages,
        metavar="STAGE",
        help=(
            f"Stages to skip, from: {', '.join(stages)} (default: all with "
            "--debug, none otherwise). Skipping changes the results."
        ),
    )


def debug_from_args(args: argparse.Namespace, stages: Sequence[str]) -> DebugOptions:
    """Collect the options of :func:`add_debug_args`.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    stages : sequence of str
        The stages given to :func:`add_debug_args`.

    Returns
    -------
    DebugOptions
        What to save and skip; nothing if none of the options was given.
    """
    if args.debug_save is not None:
        save = args.debug_save
    else:
        save = DEBUG_IMAGES if args.debug or args.debug_dir is not None else ()
    if args.debug_skip is not None:
        skip = args.debug_skip
    else:
        skip = stages if args.debug else ()
    return DebugOptions(directory=args.debug_dir or ".", save=save, skip=skip)


def name_frame_flag(message: str) -> str:
    """Name the ``--frame`` flag in an error that starts with ``frame``.

    Parameters
    ----------
    message : str
        Error message of a Python entry point.

    Returns
    -------
    str
        The message, worded for the command line.
    """
    return f"--{message}" if message.startswith("frame ") else message
