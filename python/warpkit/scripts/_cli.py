"""Shared argparse argument builders for the warpkit CLI scripts.

Provides builders for options that are defined identically in several
``wk-*`` scripts: ``--version``, ``-n/--n-cpus``, and the EPI
``--total-readout-time`` / ``--phase-encoding-direction`` pair.
"""

# Args whose help text is worded per script (``--magnitude``, ``--metadata``,
# ``--debug``, ...) stay inline in each script so their wording can diverge.

from __future__ import annotations

import argparse

from warpkit import __version__
from warpkit.utilities import PE_DIRECTIONS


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


def add_n_cpus_arg(parser: argparse.ArgumentParser) -> None:
    """Add the standard ``-n/--n-cpus`` option to an argument parser.

    The option takes an integer number of CPUs and defaults to 4.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the option to; modified in place.
    """
    parser.add_argument(
        "-n", "--n-cpus", type=int, default=4, help="Number of CPUs to use."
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
