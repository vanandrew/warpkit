"""A PEP 517 build backend: maturin, with the version taken from git tags.

maturin reads the package version from ``[project] version`` in
pyproject.toml, or from Cargo.toml when ``version`` is listed in
``[project] dynamic``. It has no hook for computing one. This backend wraps
maturin's own: before each build it computes a version from ``git describe``,
writes it into pyproject.toml as a static ``version`` (dropping ``"version"``
from ``dynamic``), runs maturin, and restores the file. The stamped file is
what goes into an sdist, so a build from the sdist (where there is no git
repository) finds a static version and passes straight through to maturin.

Usage, in pyproject.toml::

    [build-system]
    requires = ["maturin >= 1.16, < 2"]
    build-backend = "maturin_git_version"
    backend-path = ["build_backend"]

    [project]
    dynamic = ["version"]

    [tool.maturin]
    # ship this module in the sdist so the sdist can build itself
    include = [{ path = "build_backend/*.py", format = "sdist" }]

    [tool.maturin-git-version]
    tag-prefix = "v"            # default; tags look like v1.2.3
    fallback-version = "0.0.0"  # no git, no tags reachable: this

The version scheme is setuptools-scm's default (``guess-next-dev`` with
``node-and-date``), so tagged releases get the same versions as they did
under setuptools-scm (dev builds may abbreviate the commit hash differently):

- on a tag, clean tree: the tag (``v1.7.0`` -> ``1.7.0``)
- N commits past a tag: the tag with its last number bumped, ``.devN``, and
  the commit: ``1.7.1.dev3+gabc1234``
- uncommitted changes to tracked files: ``.dYYYYMMDD`` appended to the local
  part, and the dev form even on the tag: ``1.7.1.dev0+gabc1234.d20261215``
- no tag reachable: the fallback version, bumped, with ``.devN`` counting all
  commits

``MATURIN_GIT_VERSION_OVERRIDE`` in the environment replaces the computed
version outright (e.g. to build from a tarball of the source tree).

Stdlib only, so it adds nothing to the build requirements beyond maturin.
"""

from __future__ import annotations

import datetime
import math
import os
import re
import subprocess
import tomllib
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OVERRIDE_ENV = "MATURIN_GIT_VERSION_OVERRIDE"
PYPROJECT = Path("pyproject.toml")

# PEP 440 public version, as tags carry it (after the prefix).
_PUBLIC_VERSION = re.compile(
    r"^(?P<release>\d+(\.\d+)*)((?P<pre>a|b|rc)(?P<pre_number>\d+))?"
    r"(\.post(?P<post>\d+))?(\.dev(?P<dev>\d+))?$",
    re.IGNORECASE,
)
# How many non-version tags read_git_state looks past before giving up on
# finding a version tag.
_MAX_SKIPPED_TAGS = 50
# Output of `git describe --tags --long --dirty --abbrev=...`.
_DESCRIBE = re.compile(
    r"^(?P<tag>.+)-(?P<distance>\d+)-g(?P<node>[0-9a-f]+)(?P<dirty>-dirty)?$"
)


# ---------------------------------------------------------------------------
# Version computation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitState:
    """What the version is computed from."""

    tag: str | None  # the tag's version, prefix stripped; None if no tag
    distance: int  # commits since the tag (or since the root, without a tag)
    node: str | None  # abbreviated commit hash; None outside a repository
    dirty: bool  # tracked files modified


def bump_last_number(version: str) -> str:
    """Increment the last number in a version: 1.7.0 -> 1.7.1, 2.0rc1 -> 2.0rc2."""
    match = re.search(r"(\d+)(?!.*\d)", version)
    if match is None:
        raise ValueError(f"version {version!r} has no number to bump")
    start, end = match.span(1)
    return f"{version[:start]}{int(match.group(1)) + 1}{version[end:]}"


def guess_next_version(version: str) -> str:
    """The release the commits after tag `version` lead up to, as
    setuptools-scm's guess-next-dev scheme guesses it: a development tag
    (1.7.1.dev0) already names it (1.7.1); any other tag has its last number
    bumped (1.7.0 -> 1.7.1, 2.0rc1 -> 2.0rc2).
    """
    release, n = re.subn(r"\.dev\d+$", "", version, flags=re.IGNORECASE)
    return release if n else bump_last_number(version)


def render_version(
    state: GitState, fallback: str, today: datetime.date | None = None
) -> str:
    """The PEP 440 version for a repository state (see the module docstring)."""
    if state.node is None:
        return fallback
    if state.tag is not None and state.distance == 0 and not state.dirty:
        return state.tag
    base = guess_next_version(state.tag if state.tag is not None else fallback)
    local = f"g{state.node}"
    if state.dirty:
        date = today or datetime.datetime.now(datetime.UTC).date()
        local += f".d{date:%Y%m%d}"
    return f"{base}.dev{state.distance}+{local}"


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # git not installed
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _version_key(version: str) -> tuple[tuple[int, ...], str, int, int, float]:
    """Sort key that puts versions matching `_PUBLIC_VERSION` in PEP 440's order."""
    match = _PUBLIC_VERSION.match(version)
    assert match is not None
    release = [int(n) for n in match["release"].split(".")]
    while release and release[-1] == 0:  # 2.1 is 2.1.0
        release.pop()
    post = int(match["post"]) if match["post"] else -1
    dev = int(match["dev"]) if match["dev"] else math.inf
    if match["pre"]:
        pre, number = match["pre"].lower(), int(match["pre_number"])
    else:
        # 2.1.dev1 comes before 2.1a1, and 2.1 after 2.1rc1
        pre, number = ("" if match["dev"] and post < 0 else "z"), 0
    return tuple(release), pre, number, post, dev


def _highest_version_at(root: Path, tag: str, tag_prefix: str) -> str:
    """The highest version among the tags of the commit that `tag` is on.

    `git describe` names an annotated tag rather than a lightweight one, so it can
    give the release candidate for a commit that is also the release.
    """
    tags = _git(root, "tag", "--points-at", f"refs/tags/{tag}^{{commit}}") or tag
    names = [t for t in tags.splitlines() if t.startswith(tag_prefix)]
    versions = [name.removeprefix(tag_prefix) for name in names]
    return max(filter(_PUBLIC_VERSION.match, versions), key=_version_key)


def read_git_state(root: Path, tag_prefix: str) -> GitState:
    """Describe the repository whose top folder is `root`."""
    # the project may lie inside the repository of another one
    top = _git(root, "rev-parse", "--show-toplevel")
    if not top or not os.path.samefile(top, root):
        return GitState(tag=None, distance=0, node=None, dirty=False)
    node = _git(root, "rev-parse", "--short", "HEAD")
    if node is None:  # a repository with no commits yet
        return GitState(tag=None, distance=0, node=None, dirty=False)
    # `git status` refreshes the index first, so files that were only touched
    # do not count as changed.
    dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no"))
    # The nearest prefixed tag may not be a version (vnext, v-latest); exclude
    # each such tag and ask again, so a release tag further back still counts.
    excluded: list[str] = []
    for _ in range(_MAX_SKIPPED_TAGS):
        described = _git(
            root,
            "describe",
            "--tags",
            "--long",
            "--dirty",
            "--match",
            f"{tag_prefix}*",
            # ref names cannot contain glob characters, so a tag name is a
            # pattern that matches only itself
            *(f"--exclude={t}" for t in excluded),
        )
        match = _DESCRIBE.match(described) if described is not None else None
        if match is None:
            break
        if _PUBLIC_VERSION.match(match["tag"].removeprefix(tag_prefix)):
            return GitState(
                tag=_highest_version_at(root, match["tag"], tag_prefix),
                distance=int(match["distance"]),
                node=match["node"],
                dirty=dirty,
            )
        excluded.append(match["tag"])
    count = _git(root, "rev-list", "--count", "HEAD")
    return GitState(tag=None, distance=int(count or 0), node=node, dirty=dirty)


# ---------------------------------------------------------------------------
# Stamping pyproject.toml
# ---------------------------------------------------------------------------


def stamp_version(text: str, version: str) -> str:
    """Return pyproject.toml text with a static ``version`` in ``[project]``
    and ``"version"`` removed from ``dynamic``.

    Edits the text in place rather than re-serializing, so comments and
    formatting survive into the sdist.
    """
    header = re.search(r"^\[project\][ \t]*$", text, re.MULTILINE)
    if header is None:
        raise ValueError("pyproject.toml has no [project] table")
    next_table = re.search(r"^\[", text[header.end() :], re.MULTILINE)
    end = header.end() + next_table.start() if next_table else len(text)
    table = text[header.end() : end]

    dynamic = re.search(
        r"^dynamic[ \t]*=[ \t]*\[(?P<items>[^\]]*)\]", table, re.MULTILINE
    )
    if dynamic is None or not re.search(r"[\"']version[\"']", dynamic["items"]):
        raise ValueError('[project] dynamic does not list "version"')
    items = [
        item.strip()
        for item in dynamic["items"].split(",")
        if item.strip() and item.strip().strip("\"'") != "version"
    ]
    new_dynamic = f"dynamic = [{', '.join(items)}]"
    table = f"{table[: dynamic.start()]}{new_dynamic}{table[dynamic.end() :]}"
    table = f'\nversion = "{version}"{table}'
    return f"{text[: header.end()]}{table}{text[end:]}"


def _config(pyproject: Mapping[str, Any]) -> tuple[str, str]:
    config = pyproject.get("tool", {}).get("maturin-git-version", {})
    return config.get("tag-prefix", "v"), config.get("fallback-version", "0.0.0")


def compute_version(root: Path = Path()) -> str | None:
    """The version to stamp, or None if pyproject.toml already has a static
    one (as in an sdist)."""
    pyproject = tomllib.loads((root / PYPROJECT).read_text(encoding="utf-8"))
    if "version" not in pyproject.get("project", {}).get("dynamic", []):
        return None
    override = os.environ.get(OVERRIDE_ENV)
    if override:
        return override
    tag_prefix, fallback = _config(pyproject)
    return render_version(read_git_state(root, tag_prefix), fallback)


@contextmanager
def stamped_pyproject(root: Path = Path()) -> Generator[str | None]:
    """Stamp the version into pyproject.toml for the duration of a build.

    The file gets back its original bytes *and* timestamps: installers decide
    whether to rebuild from pyproject.toml's modification time (uv's
    cache-keys do), so a restore that bumped it would make every build
    trigger the next one.
    """
    version = compute_version(root)
    if version is None:
        yield None
        return
    path = root / PYPROJECT
    original = path.read_bytes()
    stat = path.stat()
    path.write_text(stamp_version(original.decode("utf-8"), version), encoding="utf-8")
    try:
        yield version
    finally:
        path.write_bytes(original)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


# ---------------------------------------------------------------------------
# PEP 517 hooks: maturin's, each run with the version stamped
# ---------------------------------------------------------------------------


def _maturin_hook(name: str, stamp: bool) -> Callable[..., Any]:
    """maturin's hook `name`, imported on first call (so this module imports
    without maturin, e.g. for its tests), with the version stamped while it
    runs if `stamp`."""

    def hook(*args: Any, **kwargs: Any) -> Any:
        # Present in the build environment only, not in the dev venv.
        import maturin  # pyright: ignore[reportMissingImports]

        if not stamp:
            return getattr(maturin, name)(*args, **kwargs)
        with stamped_pyproject():
            return getattr(maturin, name)(*args, **kwargs)

    hook.__name__ = name
    return hook


build_wheel = _maturin_hook("build_wheel", stamp=True)
build_sdist = _maturin_hook("build_sdist", stamp=True)
build_editable = _maturin_hook("build_editable", stamp=True)
prepare_metadata_for_build_wheel = _maturin_hook(
    "prepare_metadata_for_build_wheel", stamp=True
)
prepare_metadata_for_build_editable = _maturin_hook(
    "prepare_metadata_for_build_editable", stamp=True
)
get_requires_for_build_wheel = _maturin_hook(
    "get_requires_for_build_wheel", stamp=False
)
get_requires_for_build_sdist = _maturin_hook(
    "get_requires_for_build_sdist", stamp=False
)
get_requires_for_build_editable = _maturin_hook(
    "get_requires_for_build_editable", stamp=False
)
