"""Implement the ``wk-medic`` command (full MEDIC distortion-correction pipeline).

``wk-medic`` unwraps multi-echo phase with ROMEO, computes B0 field maps and
writes the native-space field maps, the displacement maps and the
undistorted-space field maps as NIfTI files. :func:`medic` is the Python entry
point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from os import PathLike

import nibabel as nib

from warpkit.distortion import medic as _medic_distortion
from warpkit.utilities import setup_logging

from . import epilog
from ._cli import add_n_cpus_arg, add_trt_pe_args, add_version_arg
from ._metadata import ensure_images, resolve_acquisition, trim_noise_frames
from ._outputs import MedicResult, write_medic_outputs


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
    n_cpus: int = 4,
    debug: bool = False,
) -> MedicResult:
    """Run the full MEDIC pipeline and write the three output NIfTIs.

    Acquisition parameters come either from ``metadata`` (one BIDS sidecar per
    echo) or from all three of ``tes``, ``total_readout_time`` and
    ``phase_encoding_direction``; the two options are mutually exclusive.

    Parameters
    ----------
    phase : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Phase images, one per echo, as file paths or loaded images. Each image
        must be 4D with frames along the last axis; a single volume needs a
        trailing frame axis of length 1. All images must share the same affine
        and shape.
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
    n_cpus : int, default 4
        Number of CPUs to use.
    debug : bool, default False
        Run in debug mode: skip the temporal-consistency pass of the phase
        unwrapping, write intermediate files, and use 1000 SVD components for
        the border and global field-map filters.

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
        source is complete; if a sidecar lacks a required key; or if
        ``noise_frames`` is negative or incompatible with the image shapes.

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

    if noise_frames > 0:
        print(f"Removing {noise_frames} noise frames from the end of each file...")
    mag_data = trim_noise_frames(mag_data, noise_frames)
    phase_data = trim_noise_frames(phase_data, noise_frames)

    if debug:
        fmaps_native, dmaps, fmaps = _medic_distortion(
            phase_data,
            mag_data,
            tes_ms,
            trt,
            ped,
            n_cpus=n_cpus,
            border_filt=(1000, 1000),
            svd_filt=1000,
            debug=True,
        )
    else:
        fmaps_native, dmaps, fmaps = _medic_distortion(
            phase_data,
            mag_data,
            tes_ms,
            trt,
            ped,
            n_cpus=n_cpus,
            svd_filt=10,
            border_size=5,
        )

    return write_medic_outputs(out_prefix, fmaps_native, dmaps, fmaps)


def main():
    """Run the ``wk-medic`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`medic` with them.
    Invalid arguments are reported as an argparse usage error (exit
    status 2).
    """
    parser = argparse.ArgumentParser(
        description="Multi-Echo DIstortion Correction", epilog=f"{epilog}"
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
    add_n_cpus_arg(parser)
    parser.add_argument("--debug", action="store_true", help="Debug mode")

    args = parser.parse_args()
    setup_logging()
    print(f"medic: {args}")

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
            debug=args.debug,
        )
    except ValueError as e:
        parser.error(str(e))
