"""Find the frames whose unwrapped first echo is alike, and add them up.

The temporal-consistency check compares each frame with the average of the frames
like it. Every frame is compared with every other, so on a long run most of the
time goes into reading the first echo, which is far larger than the cache. Frames
are therefore done in batches that share each read.
"""

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from ._core import correlated_frames, sum_frame_groups
from .concurrency import run_executor, thread_count

# Frames compared with all others at a time. Rounding depends on which frames
# share a batch, so this must not depend on the number of CPUs.
_COMPARED_TOGETHER = 16

# Most frames whose sums are held at a time by each thread: a volume for each
_SUMMED_TOGETHER = 8


class FrameGroups:
    """The frames like each frame of a run.

    Parameters
    ----------
    echo_1 : numpy.ndarray
        Unwrapped first echo of every frame, float32, shape ``(x, y, z, frame)``,
        Fortran-ordered. Must not change while this is in use.
    packed_brain_masks : numpy.ndarray
        :func:`pack_mask` of the brain mask of every frame, shape
        ``(bytes, frame)``.
    threshold : float, default 0.98
        Minimum correlation over the brain mask of a frame for another to be like
        it.
    """

    def __init__(
        self,
        echo_1: npt.NDArray[np.float32],
        packed_brain_masks: npt.NDArray[np.uint8],
        threshold: float = 0.98,
    ) -> None:
        *shape, n_frames = echo_1.shape
        self._echo_1 = echo_1
        self._members = np.empty((n_frames, n_frames), dtype=np.bool_, order="F")

        def compare(start: int) -> None:
            batch = slice(start, start + _COMPARED_TOGETHER)
            packed = packed_brain_masks[:, batch]
            masks = np.unpackbits(packed, axis=0, count=int(np.prod(shape)))
            masks = masks.reshape((*shape, -1), order="F").astype(np.bool_)
            self._members[:, batch] = correlated_frames(
                echo_1, start, masks, threshold=threshold
            )

        starts = range(0, n_frames, _COMPARED_TOGETHER)
        run_executor(
            thread_count(), compare, ((s,) for s in starts), n_items=len(starts)
        )
        # most runs have frames like all others, whose sum is the same
        everything = np.ones((n_frames, 1), dtype=np.bool_)
        self._total = sum_frame_groups(echo_1, everything)[..., 0]

    def batches(self) -> list[range]:
        """Split the frames into batches for :meth:`sums`, some for each CPU."""
        n_frames = len(self._members)
        size = n_frames // (4 * thread_count())
        size = min(max(size, 1), _SUMMED_TOGETHER)
        return [
            range(start, min(start + size, n_frames))
            for start in range(0, n_frames, size)
        ]

    def sums(
        self, frames: range
    ) -> Iterator[tuple[int, tuple[npt.NDArray[np.float32], int]]]:
        """Yield each frame with the sum over the frames like it and their number."""
        members = self._members[:, frames.start : frames.stop]
        sizes = np.count_nonzero(members, axis=0)
        partial = np.flatnonzero(sizes < len(members))
        sums = sum_frame_groups(self._echo_1, members[:, partial])
        columns = {int(i): column for column, i in enumerate(partial)}
        for i, t in enumerate(frames):
            total = sums[..., columns[i]] if i in columns else self._total
            yield t, (total, int(sizes[i]))


def pack_mask(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    """Store a mask in one bit per voxel, in Fortran order."""
    return np.packbits(mask.ravel(order="F"))
