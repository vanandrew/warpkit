"""Conversion between field maps in Hz and displacement maps in mm.

Includes the last step of MEDIC, which turns native-space field maps into
displacement maps and undistorted-space field maps.
"""

import logging
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt

from ._dataobj import _read_slice, _require_real
from ._warp_formats import AXIS_MAP, PE_DIRECTIONS, _as_new_data, _voxel_sizes
from ._warp_kernels import _invert_maps
from .concurrency import limits_cpus

logger = logging.getLogger(__name__)


def _validate_acquisition(
    phase_encoding_direction: str, total_readout_time: float
) -> None:
    """Raise ValueError for an unknown PE direction or non-positive readout time.

    Parameters
    ----------
    phase_encoding_direction : str
        Phase-encoding direction; must be one of ``PE_DIRECTIONS``.
    total_readout_time : float
        Total readout time in seconds; must be finite and positive.

    Raises
    ------
    ValueError
        If either value is invalid.
    """
    if phase_encoding_direction not in PE_DIRECTIONS:
        raise ValueError(
            f"phase encoding direction must be one of {', '.join(PE_DIRECTIONS)}; "
            f"got {phase_encoding_direction!r}"
        )
    if not (np.isfinite(total_readout_time) and total_readout_time > 0):
        raise ValueError(
            "total readout time must be a positive number of seconds; "
            f"got {total_readout_time!r}"
        )


def _warn_long_readout(total_readout_time: float) -> None:
    """Log a warning if a total readout time looks like milliseconds.

    EPI readouts take 10 to 200 ms. A time over 1 s is not an error, because it
    cancels out where the same one is used in both directions.
    """
    if total_readout_time > 1:
        logger.warning(
            "the total readout time is %g seconds, which is unusually long. "
            "Did you forget to convert it from ms?",
            total_readout_time,
        )


def _signed_pe_voxel_size(img: nib.Nifti1Image, phase_encoding_direction: str) -> float:
    """Return the voxel size along the phase-encoding axis, signed by polarity.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        Image whose voxel size it is.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of the keys of
        ``AXIS_MAP`` (``"i"``, ``"j"``, ``"k"``, ``"x"``, ``"y"``, ``"z"``,
        optionally with a trailing ``"-"``).

    Returns
    -------
    float
        Voxel size in mm along the phase-encoding voxel axis, negated when
        ``phase_encoding_direction`` ends with ``"-"``. The value depends only
        on the voxel grid, not on the image orientation.
    """
    # This is a pure data-space quantity: the displacement magnitude is
    # fieldmap * total_readout_time * |voxel| along the PE voxel axis, as a
    # content shift. The sign change to ITK's sampling-offset convention
    # (_MAP_FIELD_SIGN) is applied where maps become fields instead
    # (invert_displacement_maps / displacement_map_to_field /
    # displacement_field_to_map), after reorienting to RAS.
    axis_code = AXIS_MAP[phase_encoding_direction]
    voxel_size = _voxel_sizes(img)[axis_code]
    if "-" in phase_encoding_direction:
        voxel_size *= -1
    return voxel_size


def field_maps_to_displacement_maps(
    field_maps: nib.Nifti1Image,
    total_readout_time: float,
    phase_encoding_direction: str,
    flip_sign: bool = False,
) -> nib.Nifti1Image:
    """Convert field maps (Hz) to displacement maps (mm).

    Each value is computed as ``field_map * total_readout_time * voxel_size``,
    where ``voxel_size`` is the voxel size along the phase-encoding voxel axis,
    negated if ``phase_encoding_direction`` ends with ``"-"``.

    Parameters
    ----------
    field_maps : nibabel.Nifti1Image
        Field maps in Hz, 3D or 4D (one frame per volume).
    total_readout_time : float
        Total readout time in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of ``PE_DIRECTIONS``
        (for example ``"j"`` or ``"j-"``).
    flip_sign : bool, default False
        If True, negate the displacement maps. MEDIC's field maps in undistorted
        space need it to give its displacement maps, which are inverted ones; its
        native-space field maps do not.

    Returns
    -------
    nibabel.Nifti1Image
        Displacement maps in mm along the phase-encoding voxel axis, with the
        same shape, affine and grid as ``field_maps``.
    """
    _require_real(field_maps)
    voxel_size = _signed_pe_voxel_size(field_maps, phase_encoding_direction)

    # convert field maps to displacement maps
    data = field_maps.get_fdata(caching="unchanged")

    new_data = data * total_readout_time * voxel_size
    if flip_sign:
        new_data *= -1

    result = nib.Nifti1Image(new_data, field_maps.affine, field_maps.header)
    _as_new_data(result)
    return result


def displacement_maps_to_field_maps(
    displacement_maps: nib.Nifti1Image,
    total_readout_time: float,
    phase_encoding_direction: str,
    flip_sign: bool = False,
) -> nib.Nifti1Image:
    """Convert displacement maps (mm) to field maps (Hz).

    This is the inverse of :func:`field_maps_to_displacement_maps`: each value
    is computed as ``displacement / (total_readout_time * voxel_size)``.

    Parameters
    ----------
    displacement_maps : nibabel.Nifti1Image
        Displacement maps in mm along the phase-encoding voxel axis, 3D or 4D.
    total_readout_time : float
        Total readout time in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of ``PE_DIRECTIONS``
        (for example ``"j"`` or ``"j-"``).
    flip_sign : bool, default False
        If True, negate the resulting field maps. MEDIC's displacement maps need it
        to give its field maps in undistorted space.

    Returns
    -------
    nibabel.Nifti1Image
        Field maps in Hz, with the same shape, affine and grid as
        ``displacement_maps``.
    """
    _require_real(displacement_maps)
    voxel_size = _signed_pe_voxel_size(displacement_maps, phase_encoding_direction)

    # convert displacement maps to field maps
    data = displacement_maps.get_fdata(caching="unchanged")
    new_data = data / (total_readout_time * voxel_size)
    if flip_sign:
        new_data *= -1

    result = nib.Nifti1Image(
        new_data, displacement_maps.affine, displacement_maps.header
    )
    _as_new_data(result)
    return result


@limits_cpus()
def reconstruct_displacement_and_field_maps(
    field_maps_native: nib.Nifti1Image,
    total_readout_time: float,
    phase_encoding_direction: str,
    n_cpus: int | None = None,
) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """Compute distortion-correction displacement maps and undistorted field maps.

    The native-space field maps are converted to displacement maps, which are
    inverted frame by frame in the voxel grid to give the correction maps.
    The correction maps are then converted back to field maps in undistorted
    space, which have the sign of the native ones.

    Parameters
    ----------
    field_maps_native : nibabel.Nifti1Image
        4D field maps in Hz, shape ``(X, Y, Z, frames)``, in native
        (distorted) space.
    total_readout_time : float
        Total readout time in seconds.
    phase_encoding_direction : str
        Phase-encoding direction as a voxel axis, one of ``PE_DIRECTIONS``
        (for example ``"j"`` or ``"j-"``).
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: all available).
        The result does not depend on it.

    Returns
    -------
    displacement_maps : nibabel.Nifti1Image
        Distortion-correction displacement maps in mm along the
        phase-encoding voxel axis, same shape as ``field_maps_native``.
    field_maps : nibabel.Nifti1Image
        Field maps in Hz in undistorted space, same shape as
        ``field_maps_native``.

    Raises
    ------
    ValueError
        If ``field_maps_native`` is not 4D, ``phase_encoding_direction`` is
        not one of ``PE_DIRECTIONS``, or ``total_readout_time`` is not
        positive.

    See Also
    --------
    warpkit.distortion.medic : Full MEDIC pipeline that returns these maps.
    """
    # Shared reconstruction tail of warpkit.distortion.medic and
    # warpkit.scripts.compute_fieldmap.compute_fieldmap.
    # Require a 4D (x, y, z, frame) series: invert_displacement_maps() iterates
    # over the trailing axis as frames, so a 3D input would be silently treated
    # as a stack of 2D slices and fed to the Rust inverter as such.
    if field_maps_native.ndim != 4:
        raise ValueError(
            "field_maps_native must be 4D (x, y, z, frames); got "
            f"{field_maps_native.ndim}D with shape {field_maps_native.shape}."
        )

    _validate_acquisition(phase_encoding_direction, total_readout_time)

    voxel_size = _signed_pe_voxel_size(field_maps_native, phase_encoding_direction)

    # Hz to mm as in field_maps_to_displacement_maps. In float64, but one frame
    # at a time: a float64 copy of a long series does not fit in memory.
    def to_mm(frame: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
        return frame.astype(np.float64) * total_readout_time * voxel_size

    # convert to displacement maps (these are in distorted space) and invert them
    # (these are in undistorted space). The maps are composed along the
    # phase-encode voxel axis, so invert in the voxel grid frame
    # (ignore_rotation=True) rather than the affine's physical frame — otherwise
    # oblique acquisitions pick up an obliquity-dependent error.
    displacement_maps = _invert_maps(
        field_maps_native,
        phase_encoding_direction,
        verbose=False,
        ignore_rotation=True,
        to_mm=to_mm,
    )

    # convert correction maps back to undistorted-space field maps, as
    # displacement_maps_to_field_maps does but in float32: the displacement maps
    # have no more precision than that. Inverting a map turns its sign around, so
    # it is divided by the negative of the factor that to_mm multiplies with.
    dmaps = displacement_maps.dataobj
    field_maps = np.empty(dmaps.shape, dtype=np.float32, order="F")
    for t in range(dmaps.shape[-1]):
        frame = _read_slice(dmaps, (..., t)).astype(np.float64)
        field_maps[..., t] = frame / -(total_readout_time * voxel_size)

    return displacement_maps, nib.Nifti1Image(
        field_maps, displacement_maps.affine, displacement_maps.header
    )
