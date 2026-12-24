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

from warpkit._dataobj import _check_gzip
from warpkit.concurrency import limits_cpus
from warpkit.debug import DEBUG_STAGES, DebugOptions
from warpkit.distortion import medic as _medic_distortion

from . import epilog
from ._cli import (
    add_compress_arg,
    add_debug_args,
    add_n_cpus_arg,
    add_phase_in_radians_arg,
    add_svd_args,
    add_trt_pe_args,
    add_unwrap_args,
    add_verbose_arg,
    add_version_arg,
    debug_from_args,
    name_flags,
    start_logging,
    usage_errors,
)
from ._metadata import (
    ensure_image,
    ensure_images,
    frames_without_noise,
    log_inputs,
    resolve_acquisition,
)
from ._outputs import (
    MedicResult,
    check_series_outputs,
    medic_stems,
    write_medic_outputs,
)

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
    mask: PathLike[str] | str | nib.Nifti1Image | None = None,
    automask_dilation: int = 3,
    temporal_threshold: float = 0.98,
    decompress: bool = True,
    compress: bool = False,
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
    mask : PathLike[str] or str or nib.Nifti1Image or None, optional
        Mask of the voxels to unwrap, those that are not 0, on the grid of the
        phase: 3D for all frames, or 4D with as many frames. By default a mask is
        made from the data of each frame. A mask given here has no border region,
        so the border filter has nothing to do.
    automask_dilation : int, default 3
        Number of voxels by which the mask made for each frame is grown into its
        border region; 0 for no border. Not used with ``mask``.
    temporal_threshold : float, default 0.98
        Minimum correlation, over the brain, between the first echo of a frame
        and of another for the temporal consistency step to average them. At
        least -1 and below 1.
    decompress : bool, default True
        Whether to decompress ``.nii.gz`` inputs to temporary files first. If
        False, they are read as they are, which is slower but takes no disk
        space. The results are the same.
    compress : bool, default False
        Whether to write ``.nii.gz`` files instead of ``.nii``.

    Returns
    -------
    MedicResult
        Absolute paths of the written files: the native-space (distorted)
        field maps in Hz (``<out_prefix>_fieldmaps_native.nii``), the
        displacement maps in mm (``<out_prefix>_displacementmaps.nii``) and
        the undistorted-space field maps in Hz (``<out_prefix>_fieldmaps.nii``).
        With ``compress`` they end in ``.nii.gz``.

    Raises
    ------
    ValueError
        If the outputs cannot be written or would overwrite an input;
        if the numbers of phase images, magnitude images and echo times
        differ; if ``metadata`` is combined with any of ``tes``,
        ``total_readout_time`` or ``phase_encoding_direction``, or neither
        source is complete; if a sidecar lacks a required key; if
        ``noise_frames`` is negative or incompatible with the image shapes; if
        ``border_filt`` or ``svd_filt`` is less than 1; if ``border_fwhm`` or
        ``automask_dilation`` is negative; if ``temporal_threshold`` is out of
        range; if ``mask`` does not fit the images or is 3D and empty; or if ``phase_in_radians`` is True but the phase spans more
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

    mask_img = None if mask is None else ensure_image(mask)
    check_series_outputs(
        medic_stems(out_prefix), compress, [*mag_data, *phase_data, mask_img]
    )

    if mask_img is not None:
        _check_gzip(mask_img.dataobj)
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
        mask=mask_img,
        automask_dilation=automask_dilation,
        temporal_threshold=temporal_threshold,
        decompress=decompress,
    )

    return write_medic_outputs(out_prefix, fmaps_native, dmaps, fmaps, compress)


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
    add_compress_arg(parser)
    add_unwrap_args(parser)
    add_svd_args(parser)
    add_n_cpus_arg(parser, default="4")
    add_phase_in_radians_arg(parser)
    parser.add_argument(
        "--no-decompress",
        dest="decompress",
        action="store_false",
        help=(
            "Read .nii.gz inputs as they are. By default they are first "
            "decompressed to temporary files, which is faster but takes disk "
            "space."
        ),
    )
    add_verbose_arg(parser)
    add_debug_args(parser, DEBUG_STAGES)

    args = parser.parse_args()
    start_logging(args)

    with usage_errors(parser, name_flags):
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
            mask=args.mask,
            automask_dilation=args.automask_dilation,
            temporal_threshold=args.temporal_threshold,
            decompress=args.decompress,
            compress=args.compress,
        )
