"""Implement the ``wk-unwrap-phase`` command (ROMEO multi-echo phase unwrapping).

``wk-unwrap-phase`` runs the phase-unwrapping stage of MEDIC and writes one
unwrapped-phase NIfTI per echo plus a per-frame mask NIfTI. Pass its outputs to
``wk-compute-fieldmap`` to get B0 field maps. :func:`unwrap_phase` is the
Python entry point; :func:`main` is the command-line interface.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import nibabel as nib

from warpkit._dataobj import _check_gzip
from warpkit.concurrency import limits_cpus
from warpkit.debug import DebugOptions
from warpkit.unwrap import unwrap_phases

from . import epilog
from ._cli import (
    add_compress_arg,
    add_debug_args,
    add_n_cpus_arg,
    add_phase_in_radians_arg,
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
from ._outputs import check_series_outputs, save_series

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

    Notes
    -----
    Compressed files end in ``.nii.gz``.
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
    mask: PathLike[str] | str | nib.Nifti1Image | None = None,
    automask_dilation: int = 3,
    temporal_threshold: float = 0.98,
    compress: bool = False,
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
    mask : PathLike[str] or str or nib.Nifti1Image or None, optional
        Mask of the voxels to unwrap, those that are not 0, on the grid of the
        phase: 3D for all frames, or 4D with as many frames. By default a mask is
        made from the data of each frame. A mask given here has no border region.
    automask_dilation : int, default 3
        Number of voxels by which the mask made for each frame is grown into its
        border region; 0 for no border. Not used with ``mask``.
    temporal_threshold : float, default 0.98
        Minimum correlation, over the brain, between the first echo of a frame
        and of another for the temporal consistency step to average them. At
        least -1 and below 1.
    compress : bool, default False
        Whether to write ``.nii.gz`` files instead of ``.nii``.

    Returns
    -------
    UnwrapPhaseResult
        Absolute paths of the written files. Each unwrapped-phase image is 4D
        ``(x, y, z, n_frames)`` in radians. The mask image has the same shape;
        0 marks voxels outside the mask, 1 the dilated border and 2 the brain
        core. With ``mask``, 1 marks all voxels inside it.

    Raises
    ------
    ValueError
        If the outputs cannot be written or would overwrite an input;
        if the numbers of phase images, magnitude images, sidecars or echo
        times differ; if both or neither of ``metadata`` and ``tes`` are
        given; if a sidecar lacks ``EchoTime``; if ``noise_frames`` is
        negative or incompatible with the image shapes; if ``mask`` does not fit
        the images or is 3D and empty; if ``automask_dilation`` is negative; if
        ``temporal_threshold`` is out of range; or if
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

    mask_img = None if mask is None else ensure_image(mask)
    echo_stems = [
        f"{out_prefix}_unwrapped_echo-{number:02d}"
        for number in range(1, len(phase_data) + 1)
    ]
    masks_stem = f"{out_prefix}_masks"
    check_series_outputs(
        [*echo_stems, masks_stem], compress, [*mag_data, *phase_data, mask_img]
    )

    if mask_img is not None:
        _check_gzip(mask_img.dataobj)
    frames = frames_without_noise([*phase_data, *mag_data], noise_frames)
    log_inputs(phase_data, frames)

    unwrapped_imgs, masks_img = unwrap_phases(
        phase_data,
        mag_data,
        list(tes_ms),
        mask=mask_img,
        automask=mask is None,
        automask_dilation=automask_dilation,
        frames=frames,
        n_cpus=n_cpus,
        debug=debug,
        phase_in_radians=phase_in_radians,
        temporal_threshold=temporal_threshold,
    )

    images = [*zip(unwrapped_imgs, echo_stems, strict=True), (masks_img, masks_stem)]
    *unwrapped_paths, masks_path = save_series(images, compress)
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
    add_compress_arg(parser)
    add_unwrap_args(parser)
    add_n_cpus_arg(parser, default="4")
    add_phase_in_radians_arg(parser)
    add_verbose_arg(parser)
    add_debug_args(parser, _STAGES)

    args = parser.parse_args()
    start_logging(args)

    with usage_errors(parser, name_flags):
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
            mask=args.mask,
            automask_dilation=args.automask_dilation,
            temporal_threshold=args.temporal_threshold,
            compress=args.compress,
        )
