"""The in-tree build backend that stamps a git-derived version for maturin
(build_backend/maturin_git_version.py)."""

import datetime
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO / "build_backend"))

import maturin_git_version as mgv  # noqa: E402

TODAY = datetime.date(2026, 12, 15)


# ---------------------------------------------------------------------------
# Version scheme
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "bumped"),
    [("1.7.0", "1.7.1"), ("2", "3"), ("2.0rc1", "2.0rc2"), ("1.9", "1.10")],
)
def test_bump_last_number(version, bumped):
    assert mgv.bump_last_number(version) == bumped


def test_bump_last_number_needs_a_number():
    with pytest.raises(ValueError, match="no number"):
        mgv.bump_last_number("abc")


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        # exactly on a tag, clean: the tag
        (mgv.GitState("1.7.0", 0, "abc1234", False), "1.7.0"),
        # past a tag
        (mgv.GitState("1.7.0", 3, "abc1234", False), "1.7.1.dev3+gabc1234"),
        # on a tag with local changes
        (mgv.GitState("1.7.0", 0, "abc1234", True), "1.7.1.dev0+gabc1234.d20261215"),
        # past a tag with local changes
        (mgv.GitState("1.7.0", 2, "abc1234", True), "1.7.1.dev2+gabc1234.d20261215"),
        # pre-release tag
        (mgv.GitState("2.0.0rc1", 1, "abc1234", False), "2.0.0rc2.dev1+gabc1234"),
        # development tag: it already names the next release, so no bump and
        # no second .dev (as setuptools-scm's guess-next-dev)
        (mgv.GitState("1.7.1.dev0", 0, "abc1234", False), "1.7.1.dev0"),
        (mgv.GitState("1.7.1.dev0", 3, "abc1234", False), "1.7.1.dev3+gabc1234"),
        (
            mgv.GitState("1.7.1.dev0", 0, "abc1234", True),
            "1.7.1.dev0+gabc1234.d20261215",
        ),
        (
            mgv.GitState("1.7.1.dev2", 3, "abc1234", True),
            "1.7.1.dev3+gabc1234.d20261215",
        ),
        (mgv.GitState("2.0rc1.dev0", 1, "abc1234", False), "2.0rc1.dev1+gabc1234"),
        # no tag: fallback bumped, distance counts every commit
        (mgv.GitState(None, 5, "abc1234", False), "0.0.1.dev5+gabc1234"),
        # not a repository: the fallback as is
        (mgv.GitState(None, 0, None, False), "0.0.0"),
    ],
)
def test_render_version(state, expected):
    assert mgv.render_version(state, "0.0.0", today=TODAY) == expected


# ---------------------------------------------------------------------------
# Stamping pyproject.toml
# ---------------------------------------------------------------------------


def test_stamp_version_on_this_pyproject():
    text = (REPO / "pyproject.toml").read_text()
    stamped = mgv.stamp_version(text, "1.2.3.dev4+gabc")
    before, after = tomllib.loads(text), tomllib.loads(stamped)
    assert after["project"]["version"] == "1.2.3.dev4+gabc"
    assert "version" not in after["project"]["dynamic"]
    # nothing else changes
    after["project"].pop("version")
    before["project"]["dynamic"].remove("version")
    assert after == before


def test_stamp_version_keeps_other_dynamic_fields():
    text = '[project]\nname = "x"\ndynamic = ["readme", "version"]\n\n[tool.x]\na = 1\n'
    stamped = tomllib.loads(mgv.stamp_version(text, "1.0"))
    assert stamped["project"] == {
        "name": "x",
        "version": "1.0",
        "dynamic": ["readme"],
    }
    assert stamped["tool"] == {"x": {"a": 1}}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[tool.x]\na = 1\n", r"no \[project\]"),
        ('[project]\nname = "x"\nversion = "1"\n', "does not list"),
    ],
)
def test_stamp_version_rejects(text, message):
    with pytest.raises(ValueError, match=message):
        mgv.stamp_version(text, "1.0")


# ---------------------------------------------------------------------------
# Reading git
# ---------------------------------------------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(root, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndynamic = ["version"]\n'
    )
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "one")
    return tmp_path


@needs_git
def test_read_git_state_outside_a_repository(tmp_path):
    state = mgv.read_git_state(tmp_path, "v")
    assert state.node is None
    assert mgv.render_version(state, "0.0.0") == "0.0.0"


@needs_git
def test_read_git_state_in_the_repository_of_another_project(repo):
    git(repo, "tag", "v9.9.9")
    inside = repo / "vendor" / "warpkit"
    inside.mkdir(parents=True)
    assert mgv.read_git_state(inside, "v").node is None
    assert mgv.read_git_state(repo, "v").tag == "9.9.9"


@needs_git
def test_read_git_state_without_tags(repo):
    state = mgv.read_git_state(repo, "v")
    assert (state.tag, state.distance, state.dirty) == (None, 1, False)


@needs_git
def test_read_git_state_tags_distance_and_dirty(repo):
    git(repo, "tag", "v1.4.0")
    assert mgv.compute_version(repo) == "1.4.0"

    (repo / "a.txt").write_text("a")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "two")
    state = mgv.read_git_state(repo, "v")
    assert (state.tag, state.distance, state.dirty) == ("1.4.0", 1, False)

    (repo / "a.txt").write_text("b")
    assert mgv.read_git_state(repo, "v").dirty
    # untracked files do not make the tree dirty
    git(repo, "checkout", "a.txt")
    (repo / "new.txt").write_text("c")
    assert not mgv.read_git_state(repo, "v").dirty


@needs_git
def test_read_git_state_ignores_non_version_tags(repo):
    git(repo, "tag", "vnext")
    assert mgv.read_git_state(repo, "v").tag is None


@needs_git
def test_read_git_state_looks_past_a_nearer_non_version_tag(repo):
    git(repo, "tag", "v1.4.0")
    (repo / "a.txt").write_text("a")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "two")
    git(repo, "tag", "vnext")
    (repo / "a.txt").write_text("b")
    git(repo, "commit", "-q", "-am", "three")
    state = mgv.read_git_state(repo, "v")
    assert (state.tag, state.distance) == ("1.4.0", 2)
    assert mgv.render_version(state, "0.0.0").startswith("1.4.1.dev2+g")


@needs_git
@pytest.mark.parametrize("annotated", ["v2.2.0rc1", "v2.2.0", None])
def test_the_highest_version_of_a_commit_is_taken(repo, annotated):
    """git describe names an annotated tag rather than a lightweight one."""
    for tag in ("v2.2.0", "v2.2.0rc1", "vnext"):
        git(repo, "tag", *(["-a", "-m", tag] if tag == annotated else []), tag)
    assert mgv.compute_version(repo) == "2.2.0"
    (repo / "a.txt").write_text("a")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "two")
    state = mgv.read_git_state(repo, "v")
    assert (state.tag, state.distance) == ("2.2.0", 1)


def test_versions_are_in_the_order_of_pep_440():
    versions = [
        "2.1.dev1",
        "2.1a1.dev2",
        "2.1a1",
        "2.1a2",
        "2.1b1",
        "2.1rc1",
        "2.1rc10",
        "2.1.0",
        "2.1.post1.dev1",
        "2.1.post1",
        "2.1.1.dev3",
        "2.1.1",
        "2.10",
    ]
    assert sorted(reversed(versions), key=mgv._version_key) == versions


@needs_git
def test_compute_version_override(repo, monkeypatch):
    monkeypatch.setenv(mgv.OVERRIDE_ENV, "9.9.9")
    assert mgv.compute_version(repo) == "9.9.9"


@needs_git
def test_stamped_pyproject_restores_the_file(repo):
    git(repo, "tag", "v2.0.0")
    path = repo / "pyproject.toml"
    original = path.read_bytes()
    # An mtime well in the past, so a rewrite could not land on the same tick.
    os.utime(path, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
    with pytest.raises(RuntimeError), mgv.stamped_pyproject(repo) as version:
        assert version == "2.0.0"
        assert tomllib.loads(path.read_text())["project"]["version"] == "2.0.0"
        raise RuntimeError("build failed")
    assert path.read_bytes() == original
    # uv decides whether to rebuild from this mtime; a bumped one would make
    # every build trigger the next.
    assert path.stat().st_mtime_ns == 1_000_000_000_000_000_000


def test_static_version_passes_through(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "3.1"\n')
    assert mgv.compute_version(tmp_path) is None
    with mgv.stamped_pyproject(tmp_path) as version:
        assert version is None
