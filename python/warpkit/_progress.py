"""Report the progress of the processing stages through :mod:`logging`.

A :class:`Stage` logs records to the ``warpkit`` logger. Each carries a
:class:`Progress`, which :class:`TerminalHandler` draws as one line that updates
in place. Any other handler sees ordinary messages: one per finished stage at INFO
level, and one per quarter of a long one. Steps in between have level
:data:`PROGRESS`, below INFO, so they only appear where they are asked for.
"""

import logging
import shutil
import time
from dataclasses import dataclass
from types import TracebackType
from typing import Self, TextIO

#: Level of the progress records between those at INFO level.
PROGRESS = 15
logging.addLevelName(PROGRESS, "PROGRESS")

# a stage with fewer steps than this only logs its end
_MIN_STEPS_FOR_QUARTERS = 20
_BAR_WIDTH = 20
_TITLE_WIDTH = 28
_SECONDS_BETWEEN_DRAWS = 0.05

_logger = logging.getLogger("warpkit")


@dataclass(frozen=True, slots=True)
class Progress:
    """How far a stage is; the ``progress`` attribute of its log records."""

    title: str
    done: int
    total: int | None
    unit: str
    seconds: float
    state: str  # "running", "finished" or "failed"


def count_of(number: int, unit: str) -> str:
    """Return ``"1 frame"`` or ``"2 frames"`` for the unit ``"frames"``."""
    return f"{number} {unit.removesuffix('s') if number == 1 else unit}"


class Stage:
    """Context manager that reports one processing stage.

    Parameters
    ----------
    title : str
        What the stage does, for example ``"Unwrapping phase"``.
    total : int or None, optional
        Number of steps. Call :meth:`step` after each. None for a stage that
        cannot tell how far it is.
    unit : str, default "frames"
        What a step is, in the plural.
    """

    def __init__(
        self, title: str, total: int | None = None, unit: str = "frames"
    ) -> None:
        self._title = title
        self._total = total
        self._unit = unit
        self._done = 0
        self._start = 0.0

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        self._log(PROGRESS, "running", "started")
        return self

    def step(self) -> None:
        """Report that one more step is done."""
        self._done += 1
        total = self._total or 0
        quarter = self._done < total and (
            4 * self._done // total > 4 * (self._done - 1) // total
        )
        level = (
            logging.INFO if quarter and total >= _MIN_STEPS_FOR_QUARTERS else PROGRESS
        )
        self._log(level, "running", f"{self._done}/{self._total} {self._unit}")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        seconds = time.perf_counter() - self._start
        if exc_type is not None:
            self._log(logging.INFO, "failed", f"stopped after {seconds:.1f} s")
        elif self._total is None:
            self._log(logging.INFO, "finished", f"done in {seconds:.1f} s")
        else:
            count = count_of(self._total, self._unit)
            self._log(logging.INFO, "finished", f"{count} in {seconds:.1f} s")

    def _log(self, level: int, state: str, message: str) -> None:
        if not _logger.isEnabledFor(level):
            return
        seconds = time.perf_counter() - self._start
        progress = Progress(
            self._title, self._done, self._total, self._unit, seconds, state
        )
        _logger.log(level, "%s: %s", self._title, message, extra={"progress": progress})


class TerminalHandler(logging.StreamHandler[TextIO]):
    """Log handler for a terminal: draws each stage as a line updated in place.

    Other messages are written above the line of the running stage.
    """

    def __init__(self, stream: TextIO) -> None:
        super().__init__(stream)
        self.setFormatter(logging.Formatter("%(message)s"))
        self._running: Progress | None = None
        self._drawn_at = 0.0

    def format(self, record: logging.LogRecord) -> str:
        """Return the message, with its level if it is a warning or worse."""
        text = super().format(record)
        if record.levelno >= logging.WARNING:
            return f"{record.levelname}: {text}"
        return text

    def emit(self, record: logging.LogRecord) -> None:
        """Draw or write one record; the logging module holds the lock."""
        try:
            progress = getattr(record, "progress", None)
            if isinstance(progress, Progress):
                self._draw(progress)
            else:
                self.stream.write(f"\r\x1b[K{self.format(record)}\n")
                if self._running is not None:
                    self.stream.write(self._line(self._running))
            self.flush()
        except Exception:
            self.handleError(record)

    def _draw(self, progress: Progress) -> None:
        now = time.monotonic()
        if progress.state != "running":
            self._running = None
            self.stream.write(f"\r\x1b[K{self._line(progress)}\n")
        elif self._running is None or now - self._drawn_at >= _SECONDS_BETWEEN_DRAWS:
            self._running = progress
            self._drawn_at = now
            self.stream.write(f"\r\x1b[K{self._line(progress)}")

    @staticmethod
    def _line(progress: Progress) -> str:
        done, total = progress.done, progress.total
        if progress.state == "failed":
            status = f"stopped after {progress.seconds:.1f} s"
        elif progress.state == "finished":
            what = "done" if total is None else count_of(total, progress.unit)
            status = f"{what} in {progress.seconds:.1f} s"
        elif not total:
            status = "..."
        else:
            filled = _BAR_WIDTH * done // total
            bar = "#" * filled + "-" * (_BAR_WIDTH - filled)
            status = f"[{bar}] {done}/{total}  {progress.seconds:.1f} s"
        # a line that wraps could not be updated in place
        width = shutil.get_terminal_size().columns - 1
        return f"{progress.title:<{_TITLE_WIDTH}}{status}"[:width]
