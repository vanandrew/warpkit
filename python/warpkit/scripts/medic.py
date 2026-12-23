"""Implement the ``wk-medic`` command (full MEDIC distortion-correction pipeline).

``wk-medic`` unwraps multi-echo phase with ROMEO, computes B0 field maps and
writes the native-space field maps, the displacement maps and the
undistorted-space field maps as NIfTI files. :func:`medic` is the Python entry
point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from os import PathLike

import nibabel as nib

from warpkit.concurrency import limits_cpus
from warpkit.debug import DEBUG_STAGES, DebugOptions
from warpkit.distortion import medic as _medic_distortion

from . import epilog
from ._cli import (
    add_debug_args,
    add_n_cpus_arg,
    add_phase_in_radians_arg,
    add_svd_args,
    add_trt_pe_args,
    add_verbose_arg,
    add_version_arg,
    debug_from_args,
    name_svd_flags,
    start_logging,
)
from ._metadata import (
    ensure_images,
    frames_without_noise,
    log_inputs,
    resolve_acquisition,
)
from ._outputs import MedicResult, write_medic_outputs

logger = logging.getLogger(__name__)


@limits_cpus(default=4)
def medic(
    *,
    phase: Sequence[PathLike[str] | str | nib.Nifti1Image],
    magnitude: Sequence[PathLike[str] | str | nib.Nifti1Image],
    out_prefix: PathLike[str] | str,
    tes: Sequence[float] | None = None,
    total_readout_time: float | None = None,
    phase_encoding_direction: str | None = None,
    metadata: Sequence[PathLike[str] | str] | None = None,
    noise_frames: int = 0,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    border_fwhm: float = 4.0,
) -> MedicResult:
    """Run the full MEDIC pipeline and write the three output NIfTIs.

    Acquisition parameters come either from ``metadata`` (one BIDS sidecar per
    echo) or from all three of ``tes``, ``total_readout_time`` and
    ``phase_encoding_direction``; the two options are mutually exclusive.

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
        Output path prefix. ``_fieldmaps_native.nii``,
        ``_displacementmaps.nii`` and ``_fieldmaps.nii`` are appended to it.
    tes : Sequence[float] or None, optional
        Echo times in ms, one per echo, in the same order as ``phase``.
        Required unless ``metadata`` is given.
    total_readout_time : float or None, optional
        Total readout time in s. Required unless ``metadata`` is given.
    phase_encoding_direction : str or None, optional
        Phase-encoding direction: one of ``i``, ``j``, ``k``, ``x``, ``y``,
        ``z``, optionally followed by ``-`` (for example ``j-``). Required
        unless ``metadata`` is given.
    metadata : Sequence[PathLike[str] or str] or None, optional
        BIDS-style JSON sidecars, one per echo. ``EchoTime`` (s) is read from
        each file; ``TotalReadoutTime`` (s) and ``PhaseEncodingDirection``
        are read from the first file.
    noise_frames : int, default 0
        Number of frames to remove from the end of every phase and magnitude
        image before processing. When greater than 0, every image must be 4D
        with more than ``noise_frames`` frames.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.api.DebugOptions, default False
        Which intermediate images to save, where, and which stages to skip.
        True saves all of them to the current working directory and skips both
        the temporal-consistency pass of the phase unwrapping and the filtering
        of the field maps.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the two passes of the border filter.
        It runs only when at least ``max(border_filt)`` frames are processed.
    svd_filt : int, default 10
        Number of SVD components kept when denoising the field maps over time.
        This runs only when at least ``svd_filt`` frames are processed.
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.

    Returns
    -------
    MedicResult
        Absolute paths of the written files: the native-space (distorted)
        field maps in Hz (``<out_prefix>_fieldmaps_native.nii``), the
        displacement maps in mm (``<out_prefix>_displacementmaps.nii``) and
        the undistorted-space field maps in Hz (``<out_prefix>_fieldmaps.nii``).

    Raises
    ------
    ValueError
        If the numbers of phase images, magnitude images and echo times
        differ; if ``metadata`` is combined with any of ``tes``,
        ``total_readout_time`` or ``phase_encoding_direction``, or neither
        source is complete; if a sidecar lacks a required key; if
        ``noise_frames`` is negative or incompatible with the image shapes; if
        ``border_filt`` or ``svd_filt`` is less than 1; if ``border_fwhm`` is
        negative; or if ``phase_in_radians`` is True but the phase spans more
        than 2*pi.

    See Also
    --------
    warpkit.distortion.medic : Run MEDIC on in-memory images.
    """
    if len(phase) != len(magnitude):
        raise ValueError(
            f"got {len(phase)} phase file(s) but {len(magnitude)} magnitude "
            "file(s); they must match (one mag/phase pair per echo)."
        )

    tes_ms, trt, ped = resolve_acquisition(
        metadata=metadata,
        tes=tes,
        total_readout_time=total_readout_time,
        phase_encoding_direction=phase_encoding_direction,
        require_trt_pe=True,
    )
    # require_trt_pe=True guarantees both are populated.
    assert trt is not None and ped is not None

    if len(tes_ms) != len(phase):
        raise ValueError(
            f"got {len(tes_ms)} echo time(s) but --phase has {len(phase)} "
            "file(s); they must match."
        )

    mag_data = ensure_images(magnitude)
    phase_data = ensure_images(phase)

    frames = frames_without_noise([*phase_data, *mag_data], noise_frames)
    log_inputs(phase_data, frames)

    fmaps_native, dmaps, fmaps = _medic_distortion(
        phase_data,
        mag_data,
        tes_ms,
        trt,
        ped,
        frames=frames,
        n_cpus=n_cpus,
        debug=DebugOptions.resolve(debug, skip=DEBUG_STAGES),
        phase_in_radians=phase_in_radians,
        border_filt=border_filt,
        svd_filt=svd_filt,
        border_fwhm=border_fwhm,
    )

    return write_medic_outputs(out_prefix, fmaps_native, dmaps, fmaps)


def main() -> None:
    """Run the ``wk-medic`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`medic` with them.
    Invalid arguments are reported as an argparse usage error (exit
    status 2).
    """
    parser = argparse.ArgumentParser(
        description="Multi-Echo DIstortion Correction", epilog=epilog
    )
    add_version_arg(parser)
    parser.add_argument("--magnitude", nargs="+", required=True, help="Magnitude data")
    parser.add_argument("--phase", nargs="+", required=True, help="Phase data")
    parser.add_argument(
        "--metadata",
        nargs="+",
        help=(
            "BIDS-style JSON sidecar for each echo. EchoTime (s) is read per file; "
            "TotalReadoutTime and PhaseEncodingDirection are taken from the first. "
            "Mutually exclusive with --TEs / --total-readout-time / "
            "--phase-encoding-direction."
        ),
    )
    parser.add_argument(
        "--TEs",
        dest="tes",
        nargs="+",
        type=float,
        help=(
            "Echo times in milliseconds, one per echo (must match --phase order). "
            "Required unless --metadata is given."
        ),
    )
    add_trt_pe_args(parser)
    parser.add_argument(
        "--out-prefix",
        required=True,
        help="Prefix for output field maps and displacement maps.",
    )
    parser.add_argument(
        "-f", "--noiseframes", type=int, default=0, help="Number of noise frames"
    )
    add_svd_args(parser)
    add_n_cpus_arg(parser, default="4")
    add_phase_in_radians_arg(parser)
    add_verbose_arg(parser)
    add_debug_args(parser, DEBUG_STAGES)

    args = parser.parse_args()
    start_logging(args)

    try:
        medic(
            phase=args.phase,
            magnitude=args.magnitude,
            out_prefix=args.out_prefix,
            tes=args.tes,
            total_readout_time=args.total_readout_time,
            phase_encoding_direction=args.phase_encoding_direction,
            metadata=args.metadata,
            noise_frames=args.noiseframes,
            n_cpus=args.n_cpus,
            debug=debug_from_args(args, DEBUG_STAGES),
            phase_in_radians=args.phase_in_radians,
            border_filt=(args.border_filt[0], args.border_filt[1]),
            svd_filt=args.svd_filt,
            border_fwhm=args.border_fwhm,
        )
    except ValueError as e:
        message = str(e).replace("phase_in_radians", "--phase-in-radians")
        parser.error(name_svd_flags(message))
