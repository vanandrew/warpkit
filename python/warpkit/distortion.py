"""Multi-Echo DIstortion Correction (MEDIC) entry point.

Provides :func:`medic`, which computes framewise B0 field maps and
displacement maps from multi-echo phase and magnitude images.
"""

from collections.abc import Sequence
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from warpkit._fieldmaps import _validate_acquisition, _warn_long_readout
from warpkit._inputs import (
    _check_echo_times,
    _check_frames,
    _check_images,
    _check_mask,
    _check_unwrap_settings,
    _same_affine,
)
from warpkit._svd_filter import _check_filter_settings
from warpkit.concurrency import limits_cpus
from warpkit.debug import DebugOptions
from warpkit.unwrap import unwrap_and_compute_field_maps
from warpkit.utilities import reconstruct_displacement_and_field_maps


@limits_cpus(default=4)
def medic(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    total_readout_time: float,
    phase_encoding_direction: str,
    frames: list[int] | None = None,
    border_size: int = 5,
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
    border_fwhm: float = 4.0,
    mask: nib.Nifti1Image | None = None,
    automask_dilation: int = 3,
    temporal_threshold: float = 0.98,
    decompress: bool = True,
) -> tuple[nib.Nifti1Image, nib.Nifti1Image, nib.Nifti1Image]:
    """Run Multi-Echo DIstortion Correction (MEDIC) on multi-echo phase and magnitude images.

    Unwraps the phase of every echo and frame with a Rust port of ROMEO, fits a
    B0 field map per frame from the unwrapped phase, converts it to a
    displacement map along the phase-encoding axis, and inverts that map to
    obtain framewise correction maps.

    Parameters
    ----------
    phase : list[nibabel.Nifti1Image]
        Wrapped phase images, one per echo, each 3D ``(x, y, z)`` or 4D
        ``(x, y, z, n_frames)``; a 3D image is treated as a single frame. All
        echoes must share the same shape and affine. Values may be in radians
        or any linear scaling of them (for example scanner integer units):
        they are linearly rescaled to [-pi, pi], unless ``phase_in_radians`` is
        True. The values that stand for -pi and pi are the most common minimum and
        maximum across echoes of the first requested frame that is not constant and
        has finite values in every echo.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo and in the same order as ``phase``, with
        the same shape and affine as the phase images.
    tes : Sequence[float] or numpy.ndarray
        Echo time of each echo, in milliseconds, in the same order as
        ``phase``. Echoes need not be sorted by echo time. A warning is logged
        if any echo time is below 0.1, which usually means the values were
        given in seconds.
    total_readout_time : float
        Total readout time of the EPI acquisition, in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis with optional polarity: one of
        ``"i"``, ``"j"``, ``"k"``, ``"i-"``, ``"j-"``, ``"k-"``. ``"x"``,
        ``"y"``, ``"z"`` (with optional ``"-"``) are accepted as aliases for
        ``"i"``, ``"j"``, ``"k"`` and likewise refer to voxel axes, not world
        axes.
    frames : list[int] or None, optional
        Indices of the frames to process, in output order. None (the default)
        processes every frame.
    border_size : int, default 5
        Accepted for backward compatibility; has no effect.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the first and second passes of the
        spatiotemporal filter applied to voxels at the mask border. The filter
        runs only when at least ``max(border_filt)`` frames are processed.
    svd_filt : int, default 10
        Number of SVD components kept when temporally denoising the field
        maps inside the mask. The filter runs only when at least ``svd_filt``
        frames are processed.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.debug.DebugOptions, default False
        Which intermediate images to save, where, and which stages to skip.
        True saves all of them to the current working directory and skips the
        temporal phase-consistency correction across frames.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.
    mask : nibabel.Nifti1Image or None, optional
        Mask of the voxels to unwrap, those that are not 0, instead of one made
        from the data for each frame: 3D for all frames, or 4D with as many
        frames as the images, on the same grid. It has no border region, so the
        border filter has nothing to do.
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

    Returns
    -------
    field_maps_native : nibabel.Nifti1Image
        B0 field maps in Hz in native (distorted) space, shape
        ``(x, y, z, n_frames)``.
    displacement_maps : nibabel.Nifti1Image
        Correction displacement maps in mm along the phase-encoding voxel
        axis, in undistorted space, shape ``(x, y, z, n_frames)``. Convert a
        frame to a warp field with
        :func:`warpkit.utilities.displacement_map_to_field` to resample the
        distorted data into undistorted space.
    field_maps : nibabel.Nifti1Image
        B0 field maps in Hz in undistorted space, shape
        ``(x, y, z, n_frames)``; the framewise equivalent of a topup or fugue
        field map.

    Raises
    ------
    ValueError
        If ``phase_encoding_direction`` is not one of
        ``warpkit.utilities.PE_DIRECTIONS``, if ``total_readout_time`` is not
        positive, if any input image has no valid affine, if ``phase`` and ``mag``
        have different lengths, or another number of images than there are echo
        times, if the affines or shapes differ between
        echoes, if there are fewer than two echoes or two with the same echo
        time, if ``frames`` is empty or out of range, if ``border_filt`` or
        ``svd_filt`` is less than 1, if ``border_fwhm`` or
        ``automask_dilation`` is negative, if ``temporal_threshold`` is out of
        range, if ``mask`` does not fit the images, if it is 3D and empty, if no
        requested frame has finite phase values in every echo, if
        ``phase_in_radians`` is True but the phase spans more than 2*pi, or if no
        frame has any signal inside its mask. All but the last four are checked
        before any processing.
    IndexError
        If phase unwrapping fails with an :class:`IndexError`, which commonly
        happens when noise frames have been left in the data.

    See Also
    --------
    warpkit.utilities.displacement_map_to_field : Convert a displacement map to a warp field.
    warpkit.unwrap.unwrap_and_compute_field_maps : Compute only ``field_maps_native``.

    References
    ----------
    .. [1] Van, A.N., Montez, D.F., Laumann, T.O., et al., 2026. Frame-wise
       multi-echo distortion correction for superior functional MRI. Imaging
       Neuroscience 4. https://doi.org/10.1162/IMAG.a.1262
    .. [2] Dymerska, B., Eckstein, K., Bachrata, B., Siow, B., Trattnig, S.,
       Shmueli, K., Robinson, S.D., 2020. Phase Unwrapping with a Rapid
       Opensource Minimum Spanning TreE AlgOrithm (ROMEO). Magnetic Resonance
       in Medicine. https://doi.org/10.1002/mrm.28563
    """
    # reject bad acquisition parameters before the (slow) unwrapping
    _validate_acquisition(phase_encoding_direction, total_readout_time)
    _warn_long_readout(total_readout_time)
    _check_echo_times(tes)
    _check_filter_settings(border_filt, svd_filt, border_fwhm)
    _check_unwrap_settings(automask_dilation, temporal_threshold)

    # make sure affines/shapes are all correct
    _check_images((*phase, *mag))
    for i, (p1, m1) in enumerate(zip(phase, mag, strict=True), 1):
        for j, (p2, m2) in enumerate(zip(phase, mag, strict=True), 1):
            if not (
                _same_affine(p1, p2)
                and _same_affine(m1, m2)
                and p1.shape == p2.shape
                and m1.shape == m2.shape
            ):
                raise ValueError(
                    f"Affines and shapes must match; echoes {i} and {j} differ"
                )
        if not (_same_affine(p1, m1) and p1.shape == m1.shape):
            raise ValueError(
                "Affines and shapes must match; the phase and magnitude of echo "
                f"{i} differ"
            )

    _check_frames(frames, phase[0])
    _check_mask(mask, phase[0])

    # unwrap phase and compute field maps
    try:
        field_maps_native = unwrap_and_compute_field_maps(
            phase,
            mag,
            tes,
            mask=mask,
            automask=mask is None,
            automask_dilation=automask_dilation,
            border_size=border_size,
            border_filt=border_filt,
            svd_filt=svd_filt,
            border_fwhm=border_fwhm,
            frames=frames,
            n_cpus=n_cpus,
            debug=debug,
            phase_in_radians=phase_in_radians,
            temporal_threshold=temporal_threshold,
            decompress=decompress,
        )
    except IndexError as e:
        raise IndexError(
            "An IndexError was encountered while unwrapping phase images. "
            "This tends to happen if you have noise frames left in your data. "
            "You should remove these frames and try again. "
            "Though, if you already have removed the noise frames from your data, "
            "then I'm out of ideas... Sorry! "
            "But, I'm just a error message that was written to anticipate a common "
            "error after all, not a psychic! "
            ":("
        ) from e

    # reconstruct displacement maps and undistorted-space field maps
    displacement_maps, field_maps = reconstruct_displacement_and_field_maps(
        field_maps_native, total_readout_time, phase_encoding_direction, n_cpus=n_cpus
    )

    # return correction maps
    return field_maps_native, displacement_maps, field_maps
