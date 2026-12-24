"""Find the frames whose unwrapped first echo is alike, and average them.

The temporal-consistency check compares each frame with the average of the frames
like it. Every frame is compared with every other, so on a long run most of the
time goes into reading the first echo, which is far larger than the cache. Frames
are therefore done in batches that share each read.
"""

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from ._core import average_frame_groups, correlated_frames
from .concurrency import run_executor, thread_count

# Frames compared with all others at a time. Rounding depends on which frames
# share a batch, so this must not depend on the number of CPUs.
_COMPARED_TOGETHER = 16

# Most frames whose averages are held at a time by each thread: a volume for each
_AVERAGED_TOGETHER = 8


class FrameGroups:
    """The frames like each frame of a run.

    Parameters
    ----------
    echo_1 : numpy.ndarray
        Unwrapped first echo of every frame, float32, shape ``(x, y, z, frame)``,
        Fortran-ordered. Must not change while this is in use.
    masks : numpy.ndarray
        Mask of every frame, int8, shape ``(x, y, z, frame)``, Fortran-ordered. A
        frame has a say in the average of a voxel where its mask is above 0.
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
        masks: npt.NDArray[np.int8],
        packed_brain_masks: npt.NDArray[np.uint8],
        threshold: float = 0.98,
    ) -> None:
        *shape, n_frames = echo_1.shape
        self._echo_1, self._masks = echo_1, masks
        self._members = np.empty((n_frames, n_frames), dtype=np.bool_, order="F")

        def compare(start: int) -> None:
            batch = slice(start, start + _COMPARED_TOGETHER)
            packed = packed_brain_masks[:, batch]
            brains = np.unpackbits(packed, axis=0, count=int(np.prod(shape)))
            brains = brains.reshape((*shape, -1), order="F").astype(np.bool_)
            self._members[:, batch] = correlated_frames(
                echo_1, start, brains, threshold=threshold
            )

        starts = range(0, n_frames, _COMPARED_TOGETHER)
        run_executor(
            thread_count(), compare, ((s,) for s in starts), n_items=len(starts)
        )
        # most runs have frames like all others, whose average is the same
        everything = np.ones((n_frames, 1), dtype=np.bool_)
        self._overall = average_frame_groups(echo_1, masks, everything)[..., 0]

    def batches(self) -> list[range]:
        """Split the frames into batches for :meth:`averages`, some for each CPU."""
        n_frames = len(self._members)
        size = n_frames // (4 * thread_count())
        size = min(max(size, 1), _AVERAGED_TOGETHER)
        return [
            range(start, min(start + size, n_frames))
            for start in range(0, n_frames, size)
        ]

    def averages(self, frames: range) -> Iterator[tuple[int, npt.NDArray[np.float32]]]:
        """Yield each frame with the average over the frames like it.

        A frame counts only where the voxel is in its mask. The average is NaN
        where that is so for none.
        """
        members = self._members[:, frames.start : frames.stop]
        partial = np.flatnonzero(~members.all(axis=0))
        averages = average_frame_groups(self._echo_1, self._masks, members[:, partial])
        columns = {int(i): column for column, i in enumerate(partial)}
        for i, t in enumerate(frames):
            yield t, averages[..., columns[i]] if i in columns else self._overall


def pack_mask(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    """Store a mask in one bit per voxel, in Fortran order."""
    return np.packbits(mask.ravel(order="F"))
