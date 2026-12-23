"""Multi-Echo DIstortion Correction (MEDIC) entry point.

Provides :func:`medic`, which computes framewise B0 field maps and
displacement maps from multi-echo phase and magnitude images.
"""

from typing import cast

import nibabel as nib
import numpy as np

from warpkit._fieldmaps import _validate_acquisition
from warpkit.debug import DebugOptions
from warpkit.unwrap import unwrap_and_compute_field_maps
from warpkit.utilities import reconstruct_displacement_and_field_maps


def medic(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: list[float] | tuple[float],
    total_readout_time: float,
    phase_encoding_direction: str,
    frames: list[int] | None = None,
    border_size: int = 5,
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    n_cpus: int = 4,
    debug: bool | DebugOptions = False,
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
        they are linearly rescaled to [-pi, pi] using the minimum and maximum
        of the first processed frame.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo and in the same order as ``phase``, with
        the same shape and affine as the phase images.
    tes : list[float] or tuple[float]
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
    n_cpus : int, default 4
        Number of threads used for phase unwrapping, field-map fitting and
        displacement-map inversion.
    debug : bool or warpkit.debug.DebugOptions, default False
        Which intermediate images to save, where, and which stages to skip.
        True saves all of them to the current working directory and skips the
        temporal phase-consistency correction across frames.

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
        positive, if any input image has no affine, if ``phase`` and ``mag``
        have different lengths, or if the affines or shapes differ between
        echoes. These are checked before any processing.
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

    # make sure affines/shapes are all correct
    for img in (*phase, *mag):
        if img.affine is None:
            raise ValueError("All input images must have a non-None affine.")
    for p1, m1 in zip(phase, mag, strict=True):
        p1_aff = cast(np.ndarray, p1.affine)
        m1_aff = cast(np.ndarray, m1.affine)
        for p2, m2 in zip(phase, mag, strict=True):
            p2_aff = cast(np.ndarray, p2.affine)
            m2_aff = cast(np.ndarray, m2.affine)
            if not (
                np.allclose(p1_aff, p2_aff, rtol=1e-3, atol=1e-3)
                and np.allclose(m1_aff, m2_aff, rtol=1e-3, atol=1e-3)
                and p1.shape == p2.shape
                and m1.shape == m2.shape
            ):
                print(p1_aff, p2_aff)
                print(p1_aff - p2_aff)
                print(p1.shape, p2.shape)
                print(m1_aff, m2_aff)
                print(m1_aff - m2_aff)
                print(m1.shape, m2.shape)
                raise ValueError("Affines and shapes must match")

    # unwrap phase and compute field maps
    try:
        field_maps_native = unwrap_and_compute_field_maps(
            phase,
            mag,
            tes,
            border_size=border_size,
            border_filt=border_filt,
            svd_filt=svd_filt,
            frames=frames,
            n_cpus=n_cpus,
            debug=debug,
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
