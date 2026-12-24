"""Multi-echo phase unwrapping and field map estimation for MEDIC.

This module unwraps multi-echo EPI phase frame by frame with ROMEO (via the
compiled ``warpkit._core`` bindings), removes the per-voxel phase offset
with MCPC-3D-S, enforces temporal consistency across frames, and fits
per-frame B0 field maps in Hz from the unwrapped phase. The main entry points
are :func:`unwrap_phases`, :func:`compute_field_maps` and
:func:`unwrap_and_compute_field_maps`.

The phase offset (``_phase_offset``), the field-map filters (``_svd_filter``) and
the handling of input files (``_inputs``) are in private modules.
"""

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy.ndimage import generate_binary_structure

from ._core import (
    average_frame_groups,
    correlated_frames,
    echo_turns,
    largest_connected_component,
    phase_slopes,
    romeo_unwrap_echoes,
    romeo_voxelquality,
    temporal_consistency,
    thread_count,
)
from ._dataobj import (
    FrameReader,
    _check_gzip,
    _read_slice,
    _require_real,
    _zero_non_finite,
)
from ._frame_groups import FrameGroups, pack_mask
from ._inputs import (
    _as_series,
    _check_echo_time_values,
    _check_echo_times,
    _check_frames,
    _check_images,
    _check_mask,
    _check_unwrap_settings,
    _decompressed_inputs,
    _mask_series,
    _same_affine,
    _warn_unlikely_echo_times,
)
from ._masks import (
    _binary_dilation,
    _binary_erosion,
    _brain_mask_base,
    _finish_brain_mask,
    _otsu_threshold,
    create_brain_mask,
    fill_holes,
    get_largest_connected_component,
)
from ._phase_offset import _mcpc_3d_s
from ._progress import Stage
from ._svd_filter import _check_filter_settings, svd_filtering
from ._warp_formats import _as_new_data, _forget_old_data, _voxel_sizes
from .concurrency import limits_cpus, run_executor
from .debug import DebugOptions, DebugWriter
from .utilities import rescale_phase

logger = logging.getLogger(__name__)


def unwrap_phase(
    phase_data: npt.NDArray[np.float32],
    mag_data: npt.NDArray[np.float32],
    tes: npt.NDArray[np.float32],
    mask_data: npt.NDArray[np.bool_],
    automask: bool = True,
    automask_dilation: int = 3,
    idx: int | None = None,
    debug: DebugWriter | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int8]]:
    """Unwrap the phase of a single frame of multi-echo EPI data.

    The per-voxel phase offset is estimated from the first two echoes with
    MCPC-3D-S and subtracted from every echo. All echoes are then
    unwrapped jointly with ROMEO, and each echo after the first is shifted by
    the global multiple of 2*pi that best matches a magnitude-weighted linear
    fit through the preceding echoes, evaluated over a brain mask from the
    shortest-echo magnitude. Voxels outside the unwrapping mask are set to 0.

    Parameters
    ----------
    phase_data : numpy.ndarray
        Wrapped phase in radians for one frame, shape ``(x, y, z, echo)``,
        float32, with at least two echoes. Modified in place: the MCPC-3D-S
        phase offset is subtracted from it.
    mag_data : numpy.ndarray
        Magnitude for one frame, shape ``(x, y, z, echo)``, float32.
    tes : numpy.ndarray
        Echo times in milliseconds, one per echo, float32.
    mask_data : numpy.ndarray
        Boolean mask of voxels to unwrap, shape ``(x, y, z)``. Ignored when
        ``automask`` is True.
    automask : bool, default True
        If True, build the unwrapping mask from the data: the union of an
        Otsu-thresholded ROMEO voxel-quality mask and a magnitude brain mask
        of the shortest echo, cleaned up morphologically and then dilated by
        ``automask_dilation`` voxels.
    automask_dilation : int, default 3
        Number of binary dilation iterations used to grow the automask into
        its border region. Only used when ``automask`` is True.
    idx : int or None, default None
        Frame index, used for logging and for naming debug output files.
    debug : warpkit.debug.DebugWriter or None, default None
        Saves this frame's phase offset and unwrapped phase difference, if
        given.

    Returns
    -------
    unwrapped : numpy.ndarray
        Unwrapped phase in radians, shape ``(x, y, z, echo)``, float32, with
        voxels outside the unwrapping mask set to 0.
    final_mask : numpy.ndarray
        Unwrapping mask, shape ``(x, y, z)``, int8. With ``automask`` it is 0
        outside the mask, 1 in the dilated border and 2 in the core mask;
        otherwise it is ``mask_data`` as 0/1. A frame without signal inside its
        mask cannot be unwrapped: both arrays are then 0.
    """
    unwrapped, final_mask, _ = _unwrap_frame(
        phase_data, mag_data, tes, mask_data, automask, automask_dilation, idx, debug
    )
    return unwrapped, final_mask


def _unwrap_frame(
    phase_data: npt.NDArray[np.float32],
    mag_data: npt.NDArray[np.float32],
    tes: npt.NDArray[np.float32],
    mask_data: npt.NDArray[np.bool_],
    automask: bool,
    automask_dilation: int,
    idx: int | None,
    debug: DebugWriter | None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int8], npt.NDArray[np.bool_]]:
    """Do the work of :func:`unwrap_phase`, which describes the parameters.

    Fortran-ordered data is faster. Also returns the brain mask over which the
    temporal-consistency check compares the frame with others.
    """
    if idx is not None:
        logger.debug("Unwrapping frame %d", idx)

    # the brain mask of the shortest echo is used up to four times below;
    # the morphology behind it is the costly part, so build it once
    echo_idx = int(np.argmin(tes))
    brain_mask_base = _brain_mask_base(mag_data[..., echo_idx])

    # if automask is True, generate a mask for the frame, instead of using mask_data
    if not automask:
        final_mask = mask_data.astype(np.int8)
        unwrap_mask = _join_pieces(mask_data, mag_data)
    else:
        # the magnitude/otsu base mask can occasionally be too aggressive, and
        # the voxel quality mask picks up extra non-brain voxels but is noisy,
        # so the two masks are combined
        vq = romeo_voxelquality(
            phase_data, tes, np.ones(shape=mag_data.shape, dtype=np.float32)
        )

        vq_mask = vq > _otsu_threshold(vq)
        # a background that was set to a constant is of perfect quality
        vq_mask &= mag_data[..., echo_idx] > 0
        vq_mask &= ~_is_constant(phase_data[..., echo_idx])
        strel = generate_binary_structure(3, 2)
        vq_mask = fill_holes(vq_mask, strel)
        # get largest connected component
        vq_mask = get_largest_connected_component(vq_mask)

        # combine masks
        brain_mask = _finish_brain_mask(brain_mask_base)
        combined_mask = brain_mask | vq_mask
        combined_mask = get_largest_connected_component(combined_mask)

        # erode then dilate. Eroded from its outer faces too, a volume of up to four
        # slices would have nothing left.
        combined_mask = _binary_erosion(
            combined_mask, strel, iterations=2, border_value=min(vq.shape) <= 4
        )
        combined_mask = get_largest_connected_component(combined_mask)
        combined_mask = _binary_dilation(combined_mask, strel, iterations=2)

        # get a dilated version of the mask
        combined_mask_dilated = combined_mask
        if automask_dilation > 0:  # scipy takes 0 for "until nothing changes"
            combined_mask_dilated = _binary_dilation(
                combined_mask, strel, iterations=automask_dilation
            )

        # get sum of masks (we can select dilated vs original version by indexing)
        final_mask = combined_mask.astype(np.int8) + combined_mask_dilated.astype(
            np.int8
        )

        # let mask_data be the dilated version
        mask_data = unwrap_mask = final_mask > 0

    signal = mag_data[..., 0] * mag_data[..., 1]
    # the way between the voxels of a sparse mask may lie outside it
    if not (signal[mask_data].any() and _can_unwrap(unwrap_mask, signal)):
        # a constant frame is like no other in the temporal-consistency check
        everywhere = np.ones_like(mask_data)
        return np.zeros_like(phase_data), np.zeros_like(final_mask), everywhere

    def within_mask(brain_mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Leave out what a mask given by the caller leaves out."""
        if automask:
            return brain_mask
        inside = brain_mask & mask_data
        return inside if inside.any() else mask_data

    # _mcpc_3d_s scores branches over the eroded brain mask of echo 0
    base = brain_mask_base if echo_idx == 0 else _brain_mask_base(mag_data[..., 0])
    score_mask = within_mask(_finish_brain_mask(base, -2))

    # Do MCPC-3D-S algo to compute phase offset
    phase_offset, unwrapped_diff, unwrapped_pair = _mcpc_3d_s(
        mag_data[..., 0],
        mag_data[..., 1],
        phase_data[..., 0],
        phase_data[..., 1],
        tes[0],
        tes[1],
        unwrap_mask,
        voxel_mask=score_mask,
    )
    if debug is not None:
        debug.save("offset", phase_offset, idx)
        debug.save("difference", unwrapped_diff, idx)

    # remove phase offset from data
    phase_data -= phase_offset[..., np.newaxis]

    # unwrap the phase data. Branch selection already unwrapped the first two
    # offset-corrected echoes: the first spatially, the second voxel by voxel
    # against it. Unwrap the remaining echoes, each against the one before
    unwrapped = np.array(phase_data, dtype=np.float32, order="F")
    unwrapped[..., :2] = unwrapped_pair
    unwrapped = romeo_unwrap_echoes(unwrapped, tes, start_echo=2)

    # shift each echo after the first by the whole turns that bring most of the
    # brain in line with the echoes before it
    brain_mask = within_mask(_finish_brain_mask(brain_mask_base))
    turns = echo_turns(unwrapped, mag_data, tes, brain_mask)
    for i_echo in np.flatnonzero(turns):
        unwrapped[..., i_echo] += 2 * np.pi * turns[i_echo]

    # set anything outside of mask_data to 0
    unwrapped[~mask_data] = 0

    return unwrapped, final_mask, within_mask(_finish_brain_mask(brain_mask_base, -1))


def _is_constant(volume: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """Return where a volume has the same value as in all voxels that share a face."""
    constant = np.ones(volume.shape, dtype=np.bool_, order="F")
    for axis in range(volume.ndim):
        v, c = np.moveaxis(volume, axis, 0), np.moveaxis(constant, axis, 0)
        same = v[1:] == v[:-1]
        c[1:] &= same
        c[:-1] &= same
    return constant


def _join_pieces(
    mask: npt.NDArray[np.bool_], mag: npt.NDArray[np.float32]
) -> npt.NDArray[np.bool_]:
    """Grow a mask of several pieces by 3 voxels, and return any other as it is.

    Pieces that then touch are unwrapped together. The others are unwrapped each on
    its own, and may come out whole turns wrong if their field is strong.

    The mask only grows into voxels with signal in the first two echoes of ``mag``
    (its last axis): the number of turns is lost on a way through noise.
    """
    # ROMEO goes from a voxel to those that share a face with it
    largest = largest_connected_component(mask, connectivity=1)
    if np.count_nonzero(largest) == np.count_nonzero(mask):
        return mask
    grown = _binary_dilation(mask, generate_binary_structure(3, 2), iterations=3)
    for echo in range(2):
        # the background has a few percent of the signal of the brain
        grown &= mag[..., echo] > 0.2 * np.median(mag[..., echo][mask])
    return grown | mask


def _can_unwrap(mask: npt.NDArray[np.bool_], mag: npt.NDArray[np.float32]) -> bool:
    """Return whether ROMEO finds an edge to unwrap along.

    That takes two neighbouring voxels in the mask, one of them with signal.
    """
    signal = mag != 0
    for axis in range(mask.ndim):
        m, s = np.moveaxis(mask, axis, 0), np.moveaxis(signal, axis, 0)
        if np.any(m[1:] & m[:-1] & (s[1:] | s[:-1])):
            return True
    return False


def _stack_echoes(echoes: Sequence[npt.NDArray[Any]]) -> npt.NDArray[Any]:
    """Join the echoes of a frame along a new last axis, in Fortran order.

    Each echo is then contiguous, as the compiled kernels need it.
    """
    shape = (*echoes[0].shape, len(echoes))
    stacked = np.empty(shape, dtype=np.result_type(*echoes), order="F")
    for i, echo in enumerate(echoes):
        stacked[..., i] = echo
    return stacked


def _read_echoes(images: list[nib.Nifti1Image], frame: int) -> npt.NDArray[Any]:
    """Read a frame of every echo, shape ``(x, y, z, echo)``, in Fortran order."""
    return _stack_echoes([_read_slice(img.dataobj, (..., frame)) for img in images])


def _regression_precision(
    weights: npt.NDArray[np.floating[Any]],
    x: npt.NDArray[np.floating[Any]],
    y: npt.NDArray[np.floating[Any]],
) -> dict[str, bool]:
    """Say which products :func:`weighted_regression` would form in float32.

    The compiled fits take float64 weights and are told which of ``w * x``
    and ``w * y`` numpy computes in float32 for these dtypes, so that they
    round them the same way.
    """
    return {
        "wx_float32": np.result_type(weights.dtype, x.dtype) == np.float32,
        "wy_float32": np.result_type(weights.dtype, y.dtype) == np.float32,
    }


def check_temporal_consistency_corr(
    frame: npt.NDArray[np.float32],
    unwrapped_echo_1: npt.NDArray[np.float32],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mag: list[nib.Nifti1Image],
    t: int,
    frame_idx: int,
    mask: npt.NDArray[Any],
    threshold: float = 0.98,
    average: npt.NDArray[np.float32] | None = None,
    masks: npt.NDArray[np.int8] | None = None,
) -> npt.NDArray[np.float32]:
    """Make one frame's unwrapping solution temporally consistent.

    The first echo of frame ``t`` is compared, by spatial correlation over a
    brain mask, with the first echo of every frame. Frames whose correlation
    exceeds ``threshold`` are averaged voxelwise, leaving out those whose mask
    does not hold the voxel, and each voxel of frame
    ``t`` is shifted by the integer multiple of 2*pi that brings its first
    echo closest to that average. Each later echo is then shifted voxelwise
    by the integer multiple of 2*pi closest to the prediction of a
    magnitude-weighted, through-origin linear fit of phase against echo time
    over the preceding echoes. The work is done by the compiled
    :func:`warpkit._core.temporal_consistency`, with the GIL released.

    Parameters
    ----------
    frame : numpy.ndarray
        Unwrapped phase of frame ``t`` in radians, shape ``(x, y, z, echo)``.
        Not modified.
    unwrapped_echo_1 : numpy.ndarray
        Unwrapped first-echo phase in radians for all frames, before any
        correction, shape ``(x, y, z, frame)``. Used as the reference for the
        correlation and the voxelwise average; not modified. Pass it
        Fortran-ordered (as :func:`numpy.asfortranarray` makes it): any other
        layout is copied.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one 4D image per echo, in the same order as
        ``tes``.
    t : int
        Index of the frame along the frame axis of ``unwrapped_echo_1``.
    frame_idx : int
        Index of the same frame along the frame axis of the ``mag`` images.
    mask : numpy.ndarray
        Mask of the frame, shape ``(x, y, z)``. Voxels with a value greater
        than 0 are corrected.
    threshold : float, default 0.98
        Minimum correlation with frame ``t`` for a frame to contribute to the
        voxelwise average. Not used with ``average``.
    average : numpy.ndarray or None, default None
        Average of ``unwrapped_echo_1`` over the frames that correlate with frame
        ``t``, shape ``(x, y, z)``, if it is known already. For many frames, get
        them from :class:`warpkit._frame_groups.FrameGroups`, which is much faster
        than finding them for one frame at a time.
    masks : numpy.ndarray or None, default None
        Mask of every frame, int8, in the shape and layout of
        ``unwrapped_echo_1``; a frame is averaged in the voxels where its mask is
        above 0. If None, those where its phase is not 0. Not used with
        ``average``.

    Returns
    -------
    numpy.ndarray
        The corrected frame, shape ``(x, y, z, echo)``.
    """
    logger.debug("Checking the temporal consistency of frame %d", t)

    if average is None:
        # brain mask, eroded by one voxel
        shortest = mag[int(np.argmin(tes))]
        mag_shortest = _zero_non_finite(_read_slice(shortest.dataobj, (..., frame_idx)))
        brain_mask = create_brain_mask(mag_shortest, -1)
        members = correlated_frames(
            unwrapped_echo_1, t, brain_mask[..., np.newaxis], threshold=threshold
        )
        inside = (unwrapped_echo_1 != 0).astype(np.int8) if masks is None else masks
        average = average_frame_groups(unwrapped_echo_1, inside, members)[..., 0]

    # weights for the regression through the earlier echoes
    weights = _zero_non_finite(_read_echoes(mag, frame_idx))
    tes = np.asarray(tes)
    return temporal_consistency(
        frame,
        average,
        mask > 0,
        weights,
        tes,
        **_regression_precision(weights, tes, frame),
    )


def compute_field_map(
    unwrapped_mat: npt.NDArray[np.floating[Any]],
    mag: list[nib.Nifti1Image],
    num_echos: int,
    tes_mat: npt.NDArray[np.floating[Any]],
    frame_num: int,
) -> npt.NDArray[np.floating[Any]]:
    """Compute the field map for one frame from its unwrapped phase.

    In each voxel, the unwrapped phase is fit against echo time with a
    magnitude-weighted, through-origin linear regression; the slope is
    converted from radians per millisecond to Hz. The fit is the compiled
    :func:`warpkit._core.phase_slopes`, which gives the same result as
    :func:`warpkit.model.weighted_regression` (bit for bit with fewer than 8
    echoes) with the GIL released.

    Parameters
    ----------
    unwrapped_mat : numpy.ndarray
        Unwrapped phase in radians for one frame, shape
        ``(x, y, z, num_echos)``.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one 4D image per echo, used as regression weights.
    num_echos : int
        Number of echoes.
    tes_mat : numpy.ndarray
        Echo times in milliseconds, shape ``(num_echos, 1)``.
    frame_num : int
        Index of the frame along the frame axis of the ``mag`` images.

    Returns
    -------
    numpy.ndarray
        Field map in Hz, shape ``(x, y, z)``.
    """
    logger.debug("Computing the field map of frame %d", frame_num)
    mag_data = _zero_non_finite(_read_echoes(mag, frame_num)).astype(np.float32)
    unwrapped_mat = np.reshape(unwrapped_mat, (*mag_data.shape[:3], num_echos))
    tes = np.asarray(tes_mat).ravel()
    b0 = phase_slopes(
        unwrapped_mat,
        mag_data,
        tes,
        **_regression_precision(mag_data, tes, unwrapped_mat),
    )
    b0 *= 1000 / (2 * np.pi)
    return b0


def _shared_end(
    ends: Sequence[float], extreme: Callable[[Iterable[float]], float]
) -> float:
    """Return the value that most echoes end at, the ``extreme`` one of several.

    ``ends`` has the lowest or the highest phase of each echo. Wrapped phase reaches
    both ends of its range, but an echo in which nothing wraps may not.
    """
    counts = Counter(ends)
    most = max(counts.values())
    return extreme(value for value, count in counts.items() if count == most)


def _phase_range(
    phase: list[nib.Nifti1Image], frames: Sequence[int], in_radians: bool
) -> tuple[float, float] | None:
    """Return the values that stand for -pi and pi, or None for phase in radians.

    They are the most common minimum and maximum across echoes of the first of
    ``frames`` in which they differ; of several as common, the lowest minimum and
    the highest maximum. NaN and infinite values are left out.

    Raises
    ------
    ValueError
        If ``in_radians`` is True but an echo spans clearly more than 2*pi, or
        if no frame has finite values in every echo.
    """

    # dropped volumes may have a constant phase, or none
    ranges: tuple[list[float], list[float]] | None = None
    low = high = 0.0
    for frame in frames:
        echoes = [_read_slice(p.dataobj, (..., frame)) for p in phase]
        echoes = [e[np.isfinite(e)] for e in echoes]
        if any(e.size == 0 for e in echoes):
            continue
        ranges = [float(e.min()) for e in echoes], [float(e.max()) for e in echoes]
        if ranges[0] == ranges[1]:
            low = high = ranges[0][0]
            continue
        low, high = _shared_end(ranges[0], min), _shared_end(ranges[1], max)
        if low != high:
            break
    if ranges is None:
        raise ValueError("no frame has finite phase values in every echo")

    if in_radians:
        for lowest, highest in zip(*ranges, strict=True):
            if highest - lowest > 2 * np.pi * 1.01:
                raise ValueError(
                    f"the phase goes from {lowest:g} to {highest:g}, which is more "
                    "than 2*pi, so it is not wrapped phase in radians; leave out "
                    "phase_in_radians to have it rescaled"
                )
        logger.info("Phase is in radians: not rescaled")
        return None
    logger.info("Phase rescaled from [%g, %g] to [-pi, pi]", low, high)
    if np.pi < high - low < 2 * np.pi * 0.99:
        logger.warning(
            "the phase spans a little less than 2*pi. If it is in radians already, "
            "rescaling changes it: use phase_in_radians (--phase-in-radians)"
        )
    return low, high


@dataclass(slots=True)
class _UnwrappedPhase:
    """Unwrapped phase of every frame, before the temporal-consistency check.

    Parameters
    ----------
    echoes : list[numpy.ndarray]
        Phase in radians of each echo, in ascending echo-time order, float32,
        shape ``(x, y, z, frame)``. Fortran order keeps each frame contiguous.
    masks : numpy.ndarray
        Masks of every frame, int8, shape ``(x, y, z, frame)``.
    brain_masks : numpy.ndarray
        :func:`warpkit._frame_groups.pack_mask` of the brain mask of every frame,
        for the temporal-consistency check, shape ``(bytes, frame)``.
    mag : list[nibabel.Nifti1Image]
        4D magnitude images, in the order of ``echoes``.
    tes : numpy.ndarray
        Echo times in milliseconds, in the order of ``echoes``.
    given_order : list[int]
        Position in ``echoes`` of each echo as the caller ordered them.
    frames : list[int]
        Index in ``mag`` of each unwrapped frame.
    grid : nibabel.Nifti1Image
        The caller's first phase image, for its affine and header.
    temporal_threshold : float
        Minimum correlation for the temporal-consistency check to average a frame
        with another.
    """

    echoes: list[npt.NDArray[np.float32]]
    masks: npt.NDArray[np.int8]
    brain_masks: npt.NDArray[np.uint8]
    mag: list[nib.Nifti1Image]
    tes: npt.NDArray[np.floating[Any]]
    given_order: list[int]
    frames: list[int]
    grid: nib.Nifti1Image
    temporal_threshold: float

    def frame(self, t: int) -> npt.NDArray[np.float32]:
        """Return a copy of frame ``t``, shape ``(x, y, z, echo)``."""
        return _stack_echoes([echo[..., t] for echo in self.echoes])

    def for_each_consistent_frame(
        self,
        title: str,
        use: Callable[[int, npt.NDArray[np.float32]], None],
        echo_1: npt.NDArray[np.float32],
    ) -> None:
        """Run the temporal-consistency check on every frame, in parallel.

        Parameters
        ----------
        title : str
            What the progress messages call this stage.
        use : Callable
            Called as ``use(t, frame)`` with each corrected frame, on the thread
            that corrected it. It may overwrite frame ``t`` of ``echoes``.
        echo_1 : numpy.ndarray
            First echo of every frame as it was unwrapped, shape
            ``(x, y, z, frame)``. Must not be changed by ``use``.
        """
        with Stage(title, len(self.frames)) as stage:
            groups = FrameGroups(
                echo_1, self.masks, self.brain_masks, self.temporal_threshold
            )
            batches = groups.batches()

            def check(batch: range) -> None:
                for t, average in groups.averages(batch):
                    corrected = check_temporal_consistency_corr(
                        self.frame(t),
                        echo_1,
                        self.tes,
                        self.mag,
                        t,
                        self.frames[t],
                        self.masks[..., t],
                        average=average,
                    )
                    use(t, corrected)

            def count(i: int, _result: None) -> None:
                for _ in batches[i]:
                    stage.step()

            run_executor(
                thread_count(),
                check,
                ((batch,) for batch in batches),
                post_fn=count,
                n_items=len(batches),
            )


def _check_unwrap_inputs(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None,
    automask_dilation: int,
    frames: list[int] | None,
    temporal_threshold: float,
) -> None:
    """Raise a :class:`ValueError` if the inputs do not fit each other.

    Reads no image data. The parameters are described at :func:`unwrap_phases`.
    """
    _check_echo_times(tes)
    _check_unwrap_settings(automask_dilation, temporal_threshold)
    if len(tes) != len(phase) or len(tes) != len(mag):
        raise ValueError(
            "Number of echo times must equal number of mag and phase images."
        )
    _check_images((*phase, *mag))
    first = phase[0]
    for img in (*phase, *mag):
        if not (_same_affine(first, img) and first.shape == img.shape):
            raise ValueError("Affines/Shapes of images do not all match.")
    if first.ndim not in (3, 4):
        raise ValueError("Data must be 3D or 4D.")
    _check_frames(frames, first)
    _check_mask(mask, first)


def _unwrap_frames(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None,
    automask: bool,
    automask_dilation: int,
    frames: list[int] | None,
    options: DebugOptions,
    phase_in_radians: bool,
    temporal_threshold: float,
) -> _UnwrappedPhase:
    """Check the inputs and unwrap each frame on its own.

    The first part of :func:`unwrap_phases`, which describes the parameters and
    the errors raised. Saves the masks if ``options`` asks for them.
    """
    _check_unwrap_inputs(
        phase,
        mag,
        tes,
        None if automask else mask,
        automask_dilation,
        frames,
        temporal_threshold,
    )
    _warn_unlikely_echo_times(tes)

    # convert tes to np array
    tes = np.array(tes)

    # check if data is 4D or 3D
    if len(phase[0].shape) == 3:
        for img in (*phase, *mag):
            _check_gzip(img.dataobj)
        # convert data to 4D
        phase = [
            nib.Nifti1Image(
                p.get_fdata(caching="unchanged")[..., np.newaxis], p.affine, p.header
            )
            for p in phase
        ]
        mag = [
            nib.Nifti1Image(
                m.get_fdata(caching="unchanged")[..., np.newaxis], m.affine, m.header
            )
            for m in mag
        ]
        if frames is None:
            frames = [0]
    elif frames is None:
        # if frames is None, set it to all frames
        frames = list(range(phase[0].shape[-1]))

    debug_writer = DebugWriter(options, phase[0])

    # Process echoes in ascending echo-time order: MCPC-3D-S, the ROMEO
    # template echo and the temporal-consistency fit all treat the first
    # echoes as the shortest. The unwrapped output is returned in the
    # caller's echo order.
    grid = phase[0]
    echo_order = np.argsort(tes, kind="stable")
    tes = tes[echo_order]
    phase = [phase[i] for i in echo_order]
    mag = [mag[i] for i in echo_order]

    phase_range = _phase_range(phase, frames, phase_in_radians)

    # allocate space for unwrapped phases and per-frame masks
    # Fortran order keeps each frame contiguous: frames are written and read one
    # at a time, and the outputs are NIfTI volumes. Each echo has an array of
    # its own, so that it can be freed or reused on its own.
    shape = (*grid.shape[:3], len(frames))
    echoes = [np.zeros(shape, dtype=np.float32, order="F") for _ in tes]
    new_masks = np.zeros(shape, dtype=np.int8, order="F")
    n_bytes = (int(np.prod(shape[:3])) + 7) // 8
    brain_masks = np.zeros((n_bytes, len(frames)), dtype=np.uint8, order="F")

    # with no mask, every voxel is unwrapped (automasking ignores the mask)
    if automask or mask is None:
        mask_series = np.broadcast_to(np.True_, phase[0].shape)
    else:
        mask_series = _mask_series(mask, phase[0])

    # frames with NaN or infinite values, and without signal, to warn about once
    non_finite: list[int] = []
    blank: list[int] = []
    # FrameReader is fast on gzipped files, but keeps the frames that it passes
    in_order = list(frames) == list(range(len(frames)))

    def open_echoes(
        imgs: list[nib.Nifti1Image], files: ExitStack
    ) -> Callable[[int], npt.NDArray[Any]]:
        """Return a function that reads a frame of every echo."""
        if not in_order:
            for img in imgs:
                _check_gzip(img.dataobj)
            return lambda frame: _read_echoes(imgs, frame)
        readers = [files.enter_context(FrameReader(img.dataobj)) for img in imgs]
        return lambda frame: _stack_echoes([r.read(frame) for r in readers])

    def unwrap(
        idx: int, frame_idx: int
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int8], npt.NDArray[np.bool_]]:
        """Unwrap frame ``frame_idx`` of the images, which is number ``idx`` here."""
        raw_phase = read_phase(frame_idx)
        if phase_range is not None:
            raw_phase = rescale_phase(raw_phase, min=phase_range[0], max=phase_range[1])
        raw_mag = read_mag(frame_idx)
        # after rescaling, so that 0 is a phase of 0
        finite_phase = _zero_non_finite(raw_phase)
        finite_mag = _zero_non_finite(raw_mag)
        if finite_phase is not raw_phase or finite_mag is not raw_mag:
            non_finite.append(frame_idx)
        return _unwrap_frame(
            finite_phase.astype(np.float32),
            finite_mag.astype(np.float32),
            tes.astype(np.float32),
            _zero_non_finite(_read_slice(mask_series, (..., frame_idx))).astype(bool),
            automask,
            automask_dilation,
            # as counted from the start: a negative index counts from the end
            frame_idx % grid.shape[3],
            debug_writer,
        )

    def save_unwrapped_and_mask(
        idx: int,
        result: tuple[
            npt.NDArray[np.float32], npt.NDArray[np.int8], npt.NDArray[np.bool_]
        ],
    ) -> None:
        unwrapped, new_masks[..., idx], brain_mask = result
        if not new_masks[..., idx].any():
            blank.append(frames[idx])
        brain_masks[:, idx] = pack_mask(brain_mask)
        for i, echo in enumerate(echoes):
            echo[..., idx] = unwrapped[..., i]
        stage.step()

    # unwrap the phase of each frame. romeo_unwrap* releases the GIL around the
    # Rust kernel, so threads parallelize it as well as processes while avoiding
    # per-frame array pickling and per-worker memory copies.
    with Stage("Unwrapping phase", len(frames)) as stage, ExitStack() as files:
        read_phase, read_mag = open_echoes(phase, files), open_echoes(mag, files)
        run_executor(
            ncpus=thread_count(),
            fn=unwrap,
            iterator=iter(enumerate(frames)),
            post_fn=save_unwrapped_and_mask,
        )

    if non_finite:
        logger.warning(
            "the phase or magnitude has NaN or infinite values in %d of %d frames; "
            "they were taken as 0",
            len(non_finite),
            len(frames),
        )
    if len(blank) == len(frames):
        raise ValueError("no frame has any signal inside its mask")
    if blank:
        logger.warning(
            "%d of %d frames have no signal inside their mask, and their field maps "
            "will be 0: %s",
            len(blank),
            len(frames),
            ", ".join(str(int(frame)) for frame in sorted(blank)),
        )

    debug_writer.save("masks", new_masks)
    return _UnwrappedPhase(
        echoes,
        new_masks,
        brain_masks,
        mag,
        tes,
        np.argsort(echo_order).tolist(),
        frames,
        grid,
        temporal_threshold,
    )


@limits_cpus(default=4)
def unwrap_phases(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None = None,
    automask: bool = True,
    automask_dilation: int = 3,
    frames: list[int] | None = None,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
    temporal_threshold: float = 0.98,
) -> tuple[list[nib.Nifti1Image], nib.Nifti1Image]:
    """Unwrap multi-echo phase frame by frame and enforce temporal consistency.

    Each frame is unwrapped with :func:`unwrap_phase` (MCPC-3D-S phase offset
    removal followed by ROMEO), then each frame is made consistent with the
    others with :func:`check_temporal_consistency_corr`. Frames are processed
    in a thread pool. The unwrapped phase can be passed to
    :func:`compute_field_maps` to obtain B0 field maps.

    Input phase may be in any linear units: it is rescaled to ``[-pi, pi]``
    using the most common minimum and maximum across echoes of the first
    requested frame that is not constant (of several as common, the lowest minimum
    and the highest maximum), unless ``phase_in_radians`` is True. NaN and infinite
    values in the phase or magnitude are taken as 0, with a warning. A frame
    without signal inside its mask comes out as 0, also with a warning.

    Parameters
    ----------
    phase : list[nibabel.Nifti1Image]
        Wrapped phase images, one per echo, at least two echoes. All images
        must be 3D ``(x, y, z)`` or all 4D ``(x, y, z, n_frames)``.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo, in the same order and with the same
        shape and affine as ``phase``.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo. A warning is logged if any
        echo time is below 0.1. Echoes may be given in any order: they are
        processed in ascending echo-time order and the outputs are returned
        in the order given.
    mask : nibabel.Nifti1Image or types.SimpleNamespace or None, optional
        Unwrapping mask, true where it is not 0: 3D ``(x, y, z)`` for all
        frames, or 4D ``(x, y, z, n_frames)``, indexed by the values in
        ``frames``. Any object with a ``dataobj`` attribute is accepted. Ignored
        when ``automask`` is True. If None and ``automask`` is False, every
        voxel is unwrapped.
    automask : bool, default True
        If True, compute an unwrapping mask for each frame from the data
        instead of using ``mask``.
    automask_dilation : int, default 3
        Number of binary dilation iterations used to grow each automask into
        its border region; 0 for no border.
    frames : list[int] or None, optional
        Indices of the frames to process. If None, all frames are processed
        (a 3D input is treated as a single frame).
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.debug.DebugOptions, default False
        Which intermediate images to save, where, and whether to skip the
        temporal consistency step. True saves all of them to the current
        working directory and skips that step.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.
    temporal_threshold : float, default 0.98
        Minimum correlation, over the brain, between the first echo of a frame
        and of another for the temporal consistency step to average them. At
        least -1 and below 1.

    Returns
    -------
    unwrapped_imgs : list[nibabel.Nifti1Image]
        Unwrapped phase in radians, one float32 image per echo, each of shape
        ``(x, y, z, len(frames))``, with the affine and header of
        ``phase[0]``. Voxels outside each frame's mask are 0. The frame axis
        follows the order of ``frames``.
    masks_img : nibabel.Nifti1Image
        Per-frame masks, int8, shape ``(x, y, z, len(frames))``, with the
        affine and header of ``mag[0]``. With ``automask`` the values are
        0 = outside, 1 = dilated border, 2 = core mask; otherwise 0/1.

    Raises
    ------
    ValueError
        If any input image has no valid affine, if the affines or shapes of the
        phase and magnitude images do not all match, if the images are not
        3D or 4D, if the number of echo times differs from the number of
        phase or magnitude images, if there are fewer than two echoes or two
        with the same echo time, if one is not finite and above 0, if the images
        to save for ``debug`` would overwrite an input, if ``frames`` is empty or out of range, if
        ``mask`` does not fit the images or is 3D and empty, if
        ``automask_dilation`` is negative, if ``temporal_threshold`` is out of
        range, if no requested frame has finite phase values, if
        ``phase_in_radians`` is True but the phase spans more than 2*pi, or if
        no frame has any signal inside its mask.
    """
    options = DebugOptions.resolve(debug, skip=("temporal",))
    options.check_inputs((*phase, *mag, mask))
    unwrapped = _unwrap_frames(
        phase,
        mag,
        tes,
        mask,
        automask,
        automask_dilation,
        frames,
        options,
        phase_in_radians,
        temporal_threshold,
    )

    if "temporal" not in options.skip:
        # Make a copy of the first echo data, as frames are corrected in place
        # while others still read it.
        echo_1 = unwrapped.echoes[0].copy(order="F")

        def store(t: int, frame: npt.NDArray[np.float32]) -> None:
            for i, echo in enumerate(unwrapped.echoes):
                echo[..., t] = frame[..., i]

        unwrapped.for_each_consistent_frame("Checking consistency", store, echo_1)

    # one 4D image per echo, in the caller's order
    grid = unwrapped.grid
    echoes = [unwrapped.echoes[i] for i in unwrapped.given_order]
    debug_writer = DebugWriter(options, grid)
    for i_echo, echo in enumerate(echoes):
        debug_writer.save("unwrapped", echo, i_echo)
    unwrapped_imgs = [
        nib.Nifti1Image(echo, grid.affine, grid.header) for echo in echoes
    ]
    for img in unwrapped_imgs:
        _as_new_data(img)
    mag_grid = unwrapped.mag[unwrapped.given_order[0]]
    masks_img = nib.Nifti1Image(unwrapped.masks, mag_grid.affine, mag_grid.header)
    # not in the data type of the magnitude, which can take 8 bytes per voxel
    _forget_old_data(masks_img.header)
    masks_img.set_data_dtype(np.uint8)
    return unwrapped_imgs, masks_img


@limits_cpus(default=4)
def compute_field_maps(
    unwrapped: list[nib.Nifti1Image],
    masks: nib.Nifti1Image,
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    n_cpus: int | None = None,
    filtering: bool = True,
    border_fwhm: float = 4.0,
) -> nib.Nifti1Image:
    """Compute native-space B0 field maps from unwrapped phase.

    For each frame, the field map is the slope of a magnitude-weighted,
    through-origin linear fit of unwrapped phase against echo time,
    converted to Hz. The field maps are then denoised with
    :func:`svd_filtering` using ``masks``, with the smoothing kernel sized
    from the voxel size along the first axis of ``unwrapped[0]``. Frames are
    processed in a thread pool.

    Parameters
    ----------
    unwrapped : list[nibabel.Nifti1Image]
        Unwrapped phase in radians, one 4D image of shape ``(x, y, z, n_frames)`` per
        echo, in the same order as ``mag`` and ``tes``. Where it is not finite, the
        field map is 0. Typically the first output of :func:`unwrap_phases`.
    masks : nibabel.Nifti1Image
        Per-frame masks of shape ``(x, y, z, n_frames)``, either binary or
        with values 0 = outside, 1 = border, 2 = core as returned by
        :func:`unwrap_phases`. Any other value counts as 1.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo, used as regression weights, on the grid
        of ``unwrapped``. Frame ``i`` of the output uses frame ``i`` of these
        images, which may have more frames; a 3D image is a single frame.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int, default 10
        Number of SVD components kept in the global denoising stage.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    filtering : bool, default True
        Whether to denoise the field maps. If False, ``border_filt`` and
        ``svd_filt`` are not used.
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.

    Returns
    -------
    nibabel.Nifti1Image
        Field maps in Hz, float32, shape ``(x, y, z, n_frames)``, with the
        affine and header of ``unwrapped[0]``.

    Raises
    ------
    ValueError
        If ``unwrapped``, ``mag`` and ``tes`` differ in length, if the images in
        ``unwrapped`` differ in shape, if ``masks``
        is not 4D with the spatial shape and frame count of ``unwrapped``, if
        ``mag`` has another spatial shape or fewer frames, if the affines of the
        images differ, if an echo time is not finite and above 0, if
        ``border_filt`` or ``svd_filt`` is not a whole number or less than 1, or if
        ``border_fwhm`` is negative.
    """
    _warn_unlikely_echo_times(tes)
    return _fit_unwrapped(
        unwrapped,
        masks,
        mag,
        tes,
        border_filt,
        svd_filt,
        filtering,
        border_fwhm,
        mag_frames=None,
    )


def _fit_unwrapped(
    unwrapped: list[nib.Nifti1Image],
    masks: nib.Nifti1Image,
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    border_filt: tuple[int, int],
    svd_filt: int,
    filtering: bool,
    border_fwhm: float,
    mag_frames: list[int] | None,
) -> nib.Nifti1Image:
    """Do the work of :func:`compute_field_maps`.

    ``mag_frames`` says which frame of ``mag`` belongs to each frame of
    ``unwrapped``; None stands for the same one.
    """
    _check_filter_settings(border_filt, svd_filt, border_fwhm)
    if len(unwrapped) != len(mag) or len(unwrapped) != len(tes):
        raise ValueError(
            "Number of unwrapped phase images, magnitude images, and echo "
            "times must all match."
        )
    _check_echo_time_values(tes)
    _require_real(*unwrapped, masks, *mag)
    shapes = [tuple(u.shape) for u in unwrapped]
    if len(set(shapes)) > 1:
        raise ValueError(
            "the unwrapped phase must have the same shape for every echo; got "
            f"{', '.join(map(str, shapes))}"
        )

    tes = np.array(tes, dtype=np.float32)

    # float32 data in memory is used as it is, without a copy
    echoes = [np.asarray(u.dataobj, dtype=np.float32) for u in unwrapped]
    new_masks = _as_frame_masks(masks)
    shape = echoes[0].shape

    if len(shape) != 4 or new_masks.shape != shape:
        raise ValueError(
            "masks must have shape (x, y, z, n_frames) matching the spatial "
            "dimensions and frame count of the unwrapped data; got masks shape "
            f"{new_masks.shape} and expected {shape}."
        )
    mag = _as_series(mag)
    n_needed = shape[3] if mag_frames is None else 1
    for img in mag:
        if img.shape[:3] != shape[:3] or img.shape[3] < n_needed:
            raise ValueError(
                f"magnitude image has shape {img.shape}, which does not fit "
                f"unwrapped phase of shape {shape}"
            )
    if not all(_same_affine(img, unwrapped[0]) for img in (*unwrapped, masks, *mag)):
        raise ValueError(
            "the unwrapped phase, masks and magnitude images must have the same affine"
        )

    field_maps = np.zeros(shape, dtype=np.float32, order="F")
    tes_mat = tes[:, np.newaxis]

    def fit_frame(t: int) -> npt.NDArray[np.floating[Any]]:
        frame = _stack_echoes([echo[..., t] for echo in echoes])
        mag_frame = t if mag_frames is None else mag_frames[t]
        # the filters cannot use a NaN, even outside the masks
        return _zero_non_finite(
            compute_field_map(frame, mag, len(tes), tes_mat, mag_frame)
        )

    _fill_field_maps(field_maps, fit_frame)
    # read from a file, they are not needed again: make room for the filters
    echoes.clear()

    return _finish_field_maps(
        field_maps,
        new_masks,
        unwrapped[0],
        border_filt,
        svd_filt,
        filtering,
        border_fwhm,
    )


def _as_frame_masks(masks: nib.Nifti1Image) -> npt.NDArray[np.int8]:
    """Return masks as int8 with the values 0, 1 (border) and 2 (core).

    Values other than those stand for 1, except NaN and infinity, for 0.
    """
    data = np.asarray(masks.dataobj)
    known = np.issubdtype(data.dtype, np.integer) and 0 <= data.min() <= data.max() <= 2
    if not known:
        core = data == 2
        data = (_zero_non_finite(data) != 0).astype(np.int8)
        data[core] = 2
    return data.astype(np.int8, copy=False)


def _fill_field_maps(
    field_maps: npt.NDArray[np.float32],
    fit_frame: Callable[[int], npt.NDArray[np.floating[Any]]],
) -> None:
    """Fit the field map of every frame, in parallel.

    Parameters
    ----------
    field_maps : numpy.ndarray
        Where to put the field maps, shape ``(x, y, z, frame)``. Frame ``t`` is
        written after ``fit_frame(t)`` has returned.
    fit_frame : Callable
        Returns the field map of a frame, given its position in ``field_maps``.
    """

    def store(t: int, field_map: npt.NDArray[np.floating[Any]]) -> None:
        field_maps[..., t] = field_map
        stage.step()

    n_frames = field_maps.shape[-1]
    with Stage("Computing field maps", n_frames) as stage:
        run_executor(
            ncpus=thread_count(),
            fn=fit_frame,
            iterator=((t,) for t in range(n_frames)),
            post_fn=store,
        )


def _finish_field_maps(
    field_maps: npt.NDArray[np.float32],
    masks: npt.NDArray[np.int8],
    grid: nib.Nifti1Image,
    border_filt: tuple[int, int],
    svd_filt: int,
    filtering: bool,
    border_fwhm: float,
) -> nib.Nifti1Image:
    """Filter field maps in place, if asked to, and make an image of them.

    ``grid`` is the image whose affine and header the result gets; the other
    parameters are those of :func:`compute_field_maps`.
    """
    # border-aware + global SVD filtering of the field maps
    if filtering:
        with Stage("Filtering field maps"):
            svd_filtering(
                field_maps,
                masks,
                _voxel_sizes(grid)[0],
                field_maps.shape[-1],
                border_filt,
                svd_filt,
                border_fwhm,
            )
    result = nib.Nifti1Image(field_maps, grid.affine, grid.header)
    _as_new_data(result)
    return result


def _correct_and_fit(
    unwrapped: _UnwrappedPhase, temporal: bool
) -> npt.NDArray[np.float32]:
    """Compute field maps straight from unwrapped phase, reusing its memory.

    Gives what the temporal-consistency check of :func:`unwrap_phases` followed
    by the fit of :func:`compute_field_maps` gives, but keeps no corrected
    phase. All a frame needs of the other frames is their first echo as it was
    unwrapped, so that one is left alone, and the field map of each frame
    replaces its last echo.

    Parameters
    ----------
    unwrapped : _UnwrappedPhase
        Unwrapped phase of at least two echoes. Its echoes are taken out: only
        the returned array is left of them.
    temporal : bool
        Whether to run the temporal-consistency check.

    Returns
    -------
    numpy.ndarray
        Unfiltered field maps in Hz, float32, shape ``(x, y, z, frame)``.
    """
    echo_1, field_maps = unwrapped.echoes[0], unwrapped.echoes[-1]
    # fit the echoes in the caller's order, which the last bits depend on
    order = unwrapped.given_order
    mag = [unwrapped.mag[i] for i in order]
    tes_mat = unwrapped.tes[order].astype(np.float32)[:, np.newaxis]

    def fit(t: int, frame: npt.NDArray[np.float32]) -> npt.NDArray[np.floating[Any]]:
        if order != sorted(order):
            frame = _stack_echoes([frame[..., i] for i in order])
        return compute_field_map(frame, mag, len(order), tes_mat, unwrapped.frames[t])

    def store(t: int, frame: npt.NDArray[np.float32]) -> None:
        field_maps[..., t] = fit(t, frame)

    if temporal:
        unwrapped.for_each_consistent_frame("Computing field maps", store, echo_1)
    else:
        _fill_field_maps(field_maps, lambda t: fit(t, unwrapped.frame(t)))
    unwrapped.echoes.clear()
    return field_maps


@limits_cpus(default=4)
def unwrap_and_compute_field_maps(
    phase: list[nib.Nifti1Image],
    mag: list[nib.Nifti1Image],
    tes: Sequence[float] | npt.NDArray[np.floating[Any]],
    mask: nib.Nifti1Image | SimpleNamespace | None = None,
    automask: bool = True,
    automask_dilation: int = 3,
    border_size: int = 5,
    border_filt: tuple[int, int] = (1, 5),
    svd_filt: int = 10,
    frames: list[int] | None = None,
    n_cpus: int | None = None,
    debug: bool | DebugOptions = False,
    phase_in_radians: bool = False,
    border_fwhm: float = 4.0,
    temporal_threshold: float = 0.98,
    decompress: bool = True,
) -> nib.Nifti1Image:
    """Unwrap multi-echo phase and compute native-space field maps.

    Gives the same result as passing the outputs of :func:`unwrap_phases` to
    :func:`compute_field_maps`, with less memory: apart from the inputs, at its
    peak it holds one float32 series per echo and the masks. Saving the
    ``"unwrapped"`` images of ``debug`` takes about as much as the two
    functions.

    Parameters
    ----------
    phase : list[nibabel.Nifti1Image]
        Wrapped phase images, one per echo, at least two echoes. All images
        must be 3D ``(x, y, z)`` or all 4D ``(x, y, z, n_frames)``; a 3D image
        is treated as a single frame.
    mag : list[nibabel.Nifti1Image]
        Magnitude images, one per echo, in the same order and with the same
        shape and affine as ``phase``. The magnitude frames selected by
        ``frames`` weight the field-map fit for the matching phase frames.
    tes : Sequence[float] or numpy.ndarray
        Echo times in milliseconds, one per echo, in any order.
    mask : nibabel.Nifti1Image or types.SimpleNamespace or None, optional
        Unwrapping mask of shape ``(x, y, z)`` or ``(x, y, z, n_frames)``.
        Ignored when ``automask`` is True. See :func:`unwrap_phases`.
    automask : bool, default True
        If True, compute an unwrapping mask for each frame from the data.
    automask_dilation : int, default 3
        Number of binary dilation iterations used to grow each automask into
        its border region; 0 for no border.
    border_size : int, default 5
        Unused; accepted for backwards compatibility.
    border_filt : tuple[int, int], default (1, 5)
        Number of SVD components kept in the first and second border
        filtering passes.
    svd_filt : int, default 10
        Number of SVD components kept in the global denoising stage.
    frames : list[int] or None, optional
        Indices of the frames to process. If None, all frames are processed.
    n_cpus : int or None, optional
        Most CPUs to use, for everything (default: 4).
    debug : bool or warpkit.debug.DebugOptions, default False
        Which intermediate images to save, where, and which stages to skip.
        True saves all of them to the current working directory and skips the
        temporal consistency step.
    phase_in_radians : bool, default False
        Whether the phase is in radians already. It is then used as it is;
        otherwise it is rescaled to ``[-pi, pi]``.
    border_fwhm : float, default 4.0
        Width (FWHM) in mm of the Gaussian that smooths the field maps for the
        border filter. 0 turns the smoothing off. Converted to voxels with the
        voxel size along the first axis.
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
    nibabel.Nifti1Image
        Field maps in Hz, float32, shape ``(x, y, z, len(frames))``; output
        frame ``i`` corresponds to input frame ``frames[i]``.

    See Also
    --------
    unwrap_phases : Phase unwrapping stage.
    compute_field_maps : Field map fitting and SVD filtering stage.
    """
    del border_size  # accepted for back-compat; not consumed by either stage
    _check_filter_settings(border_filt, svd_filt, border_fwhm)
    _check_unwrap_settings(automask_dilation, temporal_threshold)
    debug = DebugOptions.resolve(debug, skip=("temporal",))
    # before decompressing, which changes the files that the images are read from
    debug.check_inputs((*phase, *mag, mask))
    _check_unwrap_inputs(
        phase,
        mag,
        tes,
        None if automask else mask,
        automask_dilation,
        frames,
        temporal_threshold,
    )
    n_phase = len(phase)
    with ExitStack() as files:
        if decompress:
            copies = _decompressed_inputs([*phase, *mag], thread_count())
            imgs = files.enter_context(copies)
            phase, mag = imgs[:n_phase], imgs[n_phase:]
        if "unwrapped" not in debug.save:
            unwrapped = _unwrap_frames(
                phase,
                mag,
                tes,
                mask,
                automask,
                automask_dilation,
                frames,
                debug,
                phase_in_radians,
                temporal_threshold,
            )
            return _finish_field_maps(
                _correct_and_fit(unwrapped, "temporal" not in debug.skip),
                unwrapped.masks,
                unwrapped.grid,
                border_filt,
                svd_filt,
                "filtering" not in debug.skip,
                border_fwhm,
            )

        # the corrected phase is to be saved, so all of it has to be kept
        unwrapped_imgs, masks_img = unwrap_phases(
            phase,
            mag,
            tes,
            mask=mask,
            automask=automask,
            automask_dilation=automask_dilation,
            frames=frames,
            n_cpus=n_cpus,
            debug=debug,
            phase_in_radians=phase_in_radians,
            temporal_threshold=temporal_threshold,
        )
        return _fit_unwrapped(
            unwrapped_imgs,
            masks_img,
            _as_series(mag),
            tes,
            border_filt,
            svd_filt,
            "filtering" not in debug.skip,
            border_fwhm,
            mag_frames=frames,
        )
