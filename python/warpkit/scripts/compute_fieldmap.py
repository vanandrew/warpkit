"""Implement the ``wk-compute-fieldmap`` command (field maps from unwrapped phase).

``wk-compute-fieldmap`` runs the post-unwrap stage of MEDIC on the outputs of
``wk-unwrap-phase`` and writes the same three NIfTIs as ``wk-medic``:
native-space field maps (Hz), displacement maps (mm) and undistorted-space
field maps (Hz). :func:`compute_fieldmap` is the Python entry point;
:func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from os import PathLike

import nibabel as nib

from warpkit._dataobj import _check_gzip
from warpkit._fieldmaps import _warn_long_readout
from warpkit.concurrency import limits_cpus
from warpkit.unwrap import compute_field_maps
from warpkit.utilities import reconstruct_displacement_and_field_maps

from . import epilog
from ._cli import (
    add_compress_arg,
    add_n_cpus_arg,
    add_svd_args,
    add_trt_pe_args,
    add_verbose_arg,
    add_version_arg,
    name_flags,
    start_logging,
    usage_errors,
)
from ._metadata import ensure_image, ensure_images, log_inputs, resolve_acquisition
from ._outputs import (
    MedicResult,
    check_series_outputs,
    medic_stems,
    write_medic_outputs,
)

# wk-compute-fieldmap writes and returns the same three NIfTIs as wk-medic.
ComputeFieldmapResult = MedicResult


@limits_cpus(default=4)
def compute_fieldmap(
    *,
    unwrapped: Sequence[PathLike[str] | str | nib.Nifti1Image],
    magnitude: Sequence[PathLike[str] | str | nib.Nifti1Image],
    masks: PathLike[str] | str | nib.Nifti1Image,
    out_prefix: PathLike[str] | str,
    tes: Sequence[float] | None = None,
    total_readout_time: float | None = None,
    phase_encoding_direction: str | None = None,
    metadata: Sequence[PathLike[str] | str] | None = None,
    border_filt: Sequence[int] = (1, 5),
    svd_filt: int = 10,
    n_cpus: int | None = None,
    border_fwhm: float = 4.0,
    compress: bool = False,
) -> ComputeFieldmapResult:
    """Compute field maps and displacement maps from unwrapped multi-echo phase.

    Acquisition parameters come either from ``metadata`` (one BIDS sidecar per
    echo) or from all three of ``tes``, ``total_readout_time`` and
    ``phase_encoding_direction``; the two options are mutually exclusive.

    Parameters
    ----------
    unwrapped : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Unwrapped phase images in radians, one per echo, each 4D
        ``(x, y, z, n_frames)``, as file paths or loaded images. Usually the
        ``unwrapped`` output of
        :func:`~warpkit.scripts.unwrap_phase.unwrap_phase`.
    magnitude : Sequence[PathLike[str] or str or nib.Nifti1Image]
        Magnitude images, one per echo, in the same order as ``unwrapped``.
        They are used as regression weights.
    masks : PathLike[str] or str or nib.Nifti1Image
        Per-frame mask image ``(x, y, z, n_frames)`` with values 0 (outside),
        1 (dilated border) and 2 (brain core). Usually the ``masks`` output of
        :func:`~warpkit.scripts.unwrap_phase.unwrap_phase`.
    out_prefix : PathLike[str] or str
        Output path prefix. ``_fieldmaps_native.nii``,
        ``_displacementmaps.nii`` and ``_fieldmaps.nii`` are appended to it.
    tes : Sequence[float] or None, optional
        Echo times in ms, one per echo, in the same order as ``unwrapped``.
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
    border_filt : Sequence[int], default (1, 5)
        Number of SVD components for the two passes of the border filter.
        Must have exactly two elements.
    svd_filt : int, default 10
        Number of SVD components for global denoising of the field maps.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.
    compress : bool, default False
        Whether to write ``.nii.gz`` files instead of ``.nii``.

    Returns
    -------
    ComputeFieldmapResult
        Absolute paths of the written files: the native-space (distorted)
        field maps in Hz (``<out_prefix>_fieldmaps_native.nii``), the
        displacement maps in mm (``<out_prefix>_displacementmaps.nii``) and
        the undistorted-space field maps in Hz (``<out_prefix>_fieldmaps.nii``).
        With ``compress`` they end in ``.nii.gz``.
        ``ComputeFieldmapResult`` is the same type that
        :func:`~warpkit.scripts.medic.medic` returns.

    Raises
    ------
    ValueError
        If the outputs cannot be written or would overwrite an input;
        if the numbers of echo times, unwrapped images and magnitude images
        differ; if ``border_filt`` does not have exactly two elements; if it
        or ``svd_filt`` is less than 1; if ``border_fwhm`` is negative; if
        ``metadata`` is combined with any of ``tes``, ``total_readout_time``
        or ``phase_encoding_direction``, or neither source is complete; or if
        a sidecar lacks a required key.

    See Also
    --------
    warpkit.unwrap.compute_field_maps : Compute field maps from in-memory
        images.
    """
    tes_ms, trt, ped = resolve_acquisition(
        metadata=metadata,
        tes=tes,
        total_readout_time=total_readout_time,
        phase_encoding_direction=phase_encoding_direction,
        require_trt_pe=True,
    )
    assert trt is not None and ped is not None
    _warn_long_readout(trt)

    if len(tes_ms) != len(unwrapped) or len(tes_ms) != len(magnitude):
        raise ValueError(
            f"got {len(tes_ms)} echo time(s), {len(unwrapped)} unwrapped "
            f"file(s), and {len(magnitude)} magnitude file(s); all three "
            "must match."
        )

    mag_imgs = ensure_images(magnitude)
    unwrapped_imgs = ensure_images(unwrapped)
    masks_img = ensure_image(masks)
    check_series_outputs(
        medic_stems(out_prefix), compress, [*mag_imgs, *unwrapped_imgs, masks_img]
    )
    for img in (*unwrapped_imgs, *mag_imgs, masks_img):
        _check_gzip(img.dataobj)
    log_inputs(unwrapped_imgs)

    border_filt_list = list(border_filt)
    if len(border_filt_list) != 2:
        raise ValueError(
            f"border_filt must have exactly 2 elements; got {len(border_filt_list)}."
        )
    border_filt_tuple: tuple[int, int] = (border_filt_list[0], border_filt_list[1])

    fmaps_native = compute_field_maps(
        unwrapped_imgs,
        masks_img,
        mag_imgs,
        list(tes_ms),
        border_filt=border_filt_tuple,
        svd_filt=svd_filt,
        border_fwhm=border_fwhm,
        n_cpus=n_cpus,
    )

    # Convert native-space field maps to displacement maps in distorted space,
    # invert to get distorted -> undistorted, then re-derive an undistorted-
    # space field map. Shared with warpkit.distortion.medic.
    dmaps, fmaps = reconstruct_displacement_and_field_maps(
        fmaps_native, trt, ped, n_cpus=n_cpus
    )

    return write_medic_outputs(out_prefix, fmaps_native, dmaps, fmaps, compress)


def main() -> None:
    """Run the ``wk-compute-fieldmap`` command-line interface.

    Read the arguments from ``sys.argv`` and run :func:`compute_fieldmap`
    with them. Invalid arguments are reported as an argparse usage error
    (exit status 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compute B0 field maps and EPI distortion-correction displacement "
            "maps from previously unwrapped multi-echo phase. The unwrapped "
            "phase and masks are the outputs of `wk-unwrap-phase`. This is "
            "the post-unwrap half of `wk-medic` and writes the same three "
            "NIfTIs: native-space field map (Hz), displacement maps (mm) and "
            "undistorted-space field map (Hz)."
        ),
        epilog=epilog,
    )
    add_version_arg(parser)
    parser.add_argument(
        "--magnitude",
        nargs="+",
        required=True,
        help="Magnitude data, one per echo (used as regression weights).",
    )
    parser.add_argument(
        "--unwrapped",
        nargs="+",
        required=True,
        help="Unwrapped phase data, one per echo (output of `wk-unwrap-phase`).",
    )
    parser.add_argument(
        "--masks",
        required=True,
        help="Per-frame masks NIfTI (output of `wk-unwrap-phase`).",
    )
    parser.add_argument(
        "--metadata",
        nargs="+",
        help=(
            "BIDS-style JSON sidecar for each echo. EchoTime (s) is read per "
            "file; TotalReadoutTime and PhaseEncodingDirection are taken from "
            "the first. Mutually exclusive with --TEs / "
            "--total-readout-time / --phase-encoding-direction."
        ),
    )
    parser.add_argument(
        "--TEs",
        dest="tes",
        nargs="+",
        type=float,
        help=(
            "Echo times in milliseconds, one per echo (must match "
            "--unwrapped order). Required unless --metadata is given."
        ),
    )
    add_trt_pe_args(parser)
    parser.add_argument(
        "--out-prefix",
        required=True,
        help="Prefix for output field maps and displacement maps.",
    )
    add_compress_arg(parser)
    add_svd_args(parser)
    add_n_cpus_arg(parser, default="4")
    add_verbose_arg(parser)

    args = parser.parse_args()
    start_logging(args)

    with usage_errors(parser, name_flags):
        compute_fieldmap(
            unwrapped=args.unwrapped,
            magnitude=args.magnitude,
            masks=args.masks,
            out_prefix=args.out_prefix,
            tes=args.tes,
            total_readout_time=args.total_readout_time,
            phase_encoding_direction=args.phase_encoding_direction,
            metadata=args.metadata,
            border_filt=tuple(args.border_filt),
            svd_filt=args.svd_filt,
            border_fwhm=args.border_fwhm,
            n_cpus=args.n_cpus,
            compress=args.compress,
        )
