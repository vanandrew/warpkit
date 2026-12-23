"""Implement the ``wk-unwrap-phase`` command (ROMEO multi-echo phase unwrapping).

``wk-unwrap-phase`` runs the phase-unwrapping stage of MEDIC and writes one
unwrapped-phase NIfTI per echo plus a per-frame mask NIfTI. Pass its outputs to
``wk-compute-fieldmap`` to get B0 field maps. :func:`unwrap_phase` is the
Python entry point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib

from warpkit._progress import count_of
from warpkit.concurrency import limits_cpus
from warpkit.debug import DebugOptions
from warpkit.unwrap import unwrap_phases

from . import epilog
from ._cli import (
    add_debug_args,
    add_n_cpus_arg,
    add_phase_in_radians_arg,
    add_verbose_arg,
    add_version_arg,
    debug_from_args,
    start_logging,
)
from ._metadata import ensure_images, log_inputs, resolve_acquisition, trim_noise_frames

logger = logging.getLogger(__name__)

# the stages of warpkit.debug.DEBUG_STAGES that are part of phase unwrapping
_STAGES = ("temporal",)


@dataclass(frozen=True, slots=True)
class UnwrapPhaseResult:
    """Output paths written by :func:`unwrap_phase`.

    Parameters
    ----------
    unwrapped : list[Path]
        Absolute paths of the unwrapped-phase NIfTIs, one per echo.
    masks : Path
        Absolute path of the per-frame mask NIfTI.

    Attributes
    ----------
    unwrapped : list[Path]
        Absolute paths of the unwrapped-phase NIfTIs, one per echo in input
        order (``<out_prefix>_unwrapped_echo-01.nii``, ``..._echo-02.nii``,
        ...).
    masks : Path
        Absolute path of the per-frame mask NIfTI (``<out_prefix>_masks.nii``).
    """

    unwrapped: list[Path]
    masks: Path


@limits_cpus(default=4)
def unwrap_phase(
    *,
    phase: Sequence[PathLike[str] | str | nib.Nifti1Image],
    magnitude: Sequence[PathLike[str] | str | nib.Nifti1Image],
    out_prefix: PathLike[str] | str,
    tes: Sequence[float] | None = None,
    metadata: Sequence[PathLike[str] | str] | None = None,
    noise_frames: int = 0,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
) -> UnwrapPhaseResult:
    """Unwrap multi-echo phase with ROMEO and write the results.

    Echo times come either from ``metadata`` (one BIDS sidecar per echo) or
    from ``tes``; the two options are mutually exclusive.

    Parameters
    ----------
    phase : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Phase images, one per echo, as file paths or loaded images. Each image
        may be 3D (one frame) or 4D with frames along the last axis. All
        images must share the same affine and shape.
    magnitude : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Magnitude images, one per echo, in the same order and with the same
        shape as ``phase``.
    out_prefix : PathLike[str] or str
        Output path prefix. ``_unwrapped_echo-NN.nii`` (``NN`` is the 1-based,
        zero-padded echo number) and ``_masks.nii`` are appended to it.
    tes : Sequence[float] or None, optional
        Echo times in ms, one per echo, in the same order as ``phase``.
        Required unless ``metadata`` is given.
    metadata : Sequence[PathLike[str] or str] or None, optional
        BIDS-style JSON sidecars, one per echo. ``EchoTime`` (s) is read from
        each file.
    noise_frames : int, default 0
        Number of frames to remove from the end of every phase and magnitude
        image before unwrapping. When greater than 0, every image must be 4D
        with more than ``noise_frames`` frames.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.api.DebugOptions, default False
        Which intermediate images to save, where, and whether to skip the
        temporal-consistency pass. True saves all of them to the current
        working directory and skips that pass.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.

    Returns
    -------
    UnwrapPhaseResult
        Absolute paths of the written files. Each unwrapped-phase image is 4D
        ``(x, y, z, n_frames)`` in radians. The mask image has the same shape;
        0 marks voxels outside the mask, 1 the dilated border and 2 the brain
        core.

    Raises
    ------
    ValueError
        If the numbers of phase images, magnitude images, sidecars or echo
        times differ; if both or neither of ``metadata`` and ``tes`` are
        given; if a sidecar lacks ``EchoTime``; if ``noise_frames`` is
        negative or incompatible with the image shapes; or if
        ``phase_in_radians`` is True but the phase spans more than 2*pi.

    See Also
    --------
    warpkit.unwrap.unwrap_phases : Unwrap in-memory images.
    warpkit.scripts.compute_fieldmap.compute_fieldmap : Compute field maps
        from these outputs.
    """
    if len(magnitude) != len(phase):
        raise ValueError(
            f"got {len(magnitude)} magnitude file(s) but {len(phase)} phase "
            "file(s); they must match (one mag/phase pair per echo)."
        )
    if metadata is not None and len(metadata) != len(phase):
        raise ValueError(
            f"got {len(metadata)} metadata file(s) but {len(phase)} phase "
            "file(s); they must match (one sidecar per echo)."
        )

    tes_ms, _, _ = resolve_acquisition(metadata=metadata, tes=tes, require_trt_pe=False)

    if len(tes_ms) != len(phase):
        raise ValueError(
            f"got {len(tes_ms)} echo time(s) but --phase has {len(phase)} "
            "file(s); they must match."
        )

    mag_data = ensure_images(magnitude)
    phase_data = ensure_images(phase)

    if noise_frames > 0:
        logger.info(
            "Leaving out the last %s of each file", count_of(noise_frames, "frames")
        )
    mag_data = trim_noise_frames(mag_data, noise_frames)
    phase_data = trim_noise_frames(phase_data, noise_frames)
    log_inputs(phase_data)

    unwrapped_imgs, masks_img = unwrap_phases(
        phase_data,
        mag_data,
        list(tes_ms),
        n_cpus=n_cpus,
        debug=debug,
        phase_in_radians=phase_in_radians,
    )

    out_prefix_str = str(out_prefix)
    unwrapped_paths: list[Path] = []
    for i_echo, img in enumerate(unwrapped_imgs, start=1):
        out_path = Path(f"{out_prefix_str}_unwrapped_echo-{i_echo:02d}.nii").resolve()
        img.to_filename(str(out_path))
        logger.info("Saved %s", out_path)
        unwrapped_paths.append(out_path)
    masks_path = Path(f"{out_prefix_str}_masks.nii").resolve()
    masks_img.to_filename(str(masks_path))
    logger.info("Saved %s", masks_path)
    return UnwrapPhaseResult(unwrapped=unwrapped_paths, masks=masks_path)


def main() -> None:
    """Run the ``wk-unwrap-phase`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`unwrap_phase` with
    them. Invalid arguments are reported as an argparse usage error (exit
    status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "ROMEO multi-echo phase unwrapping (the unwrap stage of MEDIC). "
            "Outputs one unwrapped phase NIfTI per echo plus the per-frame "
            "automask. Pair with `wk-compute-fieldmap` to obtain a "
            "native-space B0 field map."
        ),
        epilog=epilog,
    )
    add_version_arg(parser)
    parser.add_argument("--magnitude", nargs="+", required=True, help="Magnitude data")
    parser.add_argument("--phase", nargs="+", required=True, help="Phase data")
    parser.add_argument(
        "--metadata",
        nargs="+",
        help=(
            "BIDS-style JSON sidecar for each echo. EchoTime (s) is read per "
            "file. Mutually exclusive with --TEs."
        ),
    )
    parser.add_argument(
        "--TEs",
        dest="tes",
        nargs="+",
        type=float,
        help=(
            "Echo times in milliseconds, one per echo (must match --phase "
            "order). Required unless --metadata is given."
        ),
    )
    parser.add_argument(
        "--out-prefix",
        required=True,
        help="Prefix for output unwrapped phase and mask files.",
    )
    parser.add_argument(
        "-f", "--noiseframes", type=int, default=0, help="Number of noise frames"
    )
    add_n_cpus_arg(parser, default="4")
    add_phase_in_radians_arg(parser)
    add_verbose_arg(parser)
    add_debug_args(parser, _STAGES)

    args = parser.parse_args()
    start_logging(args)

    try:
        unwrap_phase(
            phase=args.phase,
            magnitude=args.magnitude,
            out_prefix=args.out_prefix,
            tes=args.tes,
            metadata=args.metadata,
            noise_frames=args.noiseframes,
            n_cpus=args.n_cpus,
            debug=debug_from_args(args, _STAGES),
            phase_in_radians=args.phase_in_radians,
        )
    except ValueError as e:
        parser.error(str(e).replace("phase_in_radians", "--phase-in-radians"))
