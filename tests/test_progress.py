"""Tests of the status messages: what each kind of log handler shows."""

import io
import logging
from contextlib import contextmanager

import pytest

from warpkit._progress import PROGRESS, Stage, TerminalHandler, count_of
from warpkit.utilities import setup_logging


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def terminal(monkeypatch, clean_logging):
    """Return a context manager that makes stdout a terminal and sets up logging."""

    @contextmanager
    def enter():
        with clean_logging(), monkeypatch.context() as patch:
            stream = _Terminal()
            patch.setattr("sys.stdout", stream)
            patch.setenv("TERM", "xterm")
            patch.setattr("warpkit._progress._SECONDS_BETWEEN_DRAWS", 0.0)
            setup_logging()
            yield stream.getvalue

    return enter


def _run(title: str, n_steps: int) -> None:
    with Stage(title, n_steps) as stage:
        for _ in range(n_steps):
            stage.step()


def _messages(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


def test_long_stage_logs_each_quarter_and_the_end(caplog):
    with caplog.at_level(logging.DEBUG, logger="warpkit"):
        _run("Unwrapping", 205)
    *quarters, end = _messages(caplog, logging.INFO)
    assert quarters == [f"Unwrapping: {n}/205 frames" for n in (52, 103, 154)]
    assert end.startswith("Unwrapping: 205 frames in ")
    # the start, every step and the end
    assert len(caplog.records) == 207


def test_short_stage_only_logs_the_end(caplog):
    with caplog.at_level(logging.DEBUG, logger="warpkit"):
        _run("Unwrapping", 5)
        with Stage("Filtering"):
            pass
    first, second = _messages(caplog, logging.INFO)
    assert first.startswith("Unwrapping: 5 frames in ")
    assert second.startswith("Filtering: done in ")


def test_nothing_is_printed_without_logging_set_up(capfd, clean_logging):
    with clean_logging():
        _run("Unwrapping", 205)
        assert capfd.readouterr() == ("", "")


def test_terminal_updates_one_line_per_stage(terminal):
    with terminal() as output:
        assert isinstance(logging.getLogger().handlers[0], TerminalHandler)
        _run("Unwrapping", 4)
        with Stage("Filtering"):
            pass
        shown = output()
        assert "[##########----------] 2/4" in shown
        # a line only ends when its stage does
        lines = shown.split("\n")
        assert len(lines) == 3 and lines[-1] == ""
        assert "4 frames in" in lines[0].split("\x1b[K")[-1]
        assert "Filtering" in lines[1] and "done in" in lines[1]


def test_terminal_writes_messages_above_the_running_stage(terminal):
    with terminal() as output:
        log = logging.getLogger("warpkit.test")
        with Stage("Unwrapping", 2) as stage:
            stage.step()
            log.warning("something odd")
            log.debug("about a frame")
            stage.step()
        log.info("saved")
        first, second, third, end = output().split("\n")
        assert first.endswith("\x1b[KWARNING: something odd")
        # the bar is drawn again below the message
        assert "] 1/2" in second.split("\x1b[K")[0]
        assert third.endswith("\x1b[Ksaved") and end == ""
        assert "about a frame" not in output()


def test_failed_stage_ends_its_line(terminal):
    with terminal() as output:
        with pytest.raises(RuntimeError), Stage("Unwrapping", 2):
            raise RuntimeError
        assert "stopped after" in output()
        assert output().endswith("\n")


def test_failed_stage_is_in_the_log_file(tmp_path, clean_logging):
    log_file = tmp_path / "warpkit.log"
    with clean_logging():
        setup_logging(str(log_file))
        with pytest.raises(RuntimeError), Stage("Unwrapping", 2):
            raise RuntimeError
    assert "INFO: Unwrapping: stopped after" in log_file.read_text()


def test_terminal_lines_fit_the_window(terminal, monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    with terminal() as output:
        _run("Unwrapping", 4)
        drawn = output().replace("\n", "").replace("\r", "").split("\x1b[K")
        assert max(map(len, drawn)) == 39


@pytest.mark.parametrize("dumb", [False, True])
def test_no_control_characters_outside_a_terminal(monkeypatch, clean_logging, dumb):
    with clean_logging():
        stream = _Terminal() if dumb else io.StringIO()
        monkeypatch.setattr("sys.stdout", stream)
        monkeypatch.setenv("TERM", "dumb" if dumb else "xterm")
        setup_logging()
        _run("Unwrapping", 40)
        text = stream.getvalue()
        assert "\r" not in text and "\x1b" not in text
        assert len(text.splitlines()) == 4


def test_steps_have_a_named_level():
    assert logging.getLevelName(PROGRESS) == "PROGRESS"


def test_count_of():
    assert count_of(1, "frames") == "1 frame"
    assert count_of(3, "frames") == "3 frames"
