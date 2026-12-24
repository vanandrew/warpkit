"""Write the license notices of the Rust crates that are linked into warpkit._core.

Run it when a crate is added or removed::

    python scripts/collect-crate-licenses.py

It needs cargo, and makes ``THIRD_PARTY_LICENSES.txt`` from the files that the crates
are published with. Crates are listed without their versions, so that an update needs
no new file. Where a crate can be had under the MIT license, that is the one used.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "THIRD_PARTY_LICENSES.txt"
INTRODUCTION = """\
warpkit's compiled module contains the Rust standard library and the crates named
below. These are their copyright notices and license terms.
"""
STANDARD_LIBRARY = "the Rust standard library"
# its own text has no such line, as the project's COPYRIGHT file explains
STANDARD_LIBRARY_NOTE = (
    "Copyrights in the Rust project are retained by their contributors.\n\n"
)


def _cargo(*arguments: str) -> str:
    return subprocess.run(
        ["cargo", *arguments], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout


def linked_crates() -> list[tuple[str, str]]:
    """Return the name and version of every crate that is linked in."""
    tree = _cargo(
        *("tree", "--locked", "--target", "all", "--prefix", "none"),
        *("--edges", "normal,no-proc-macro", "--format", "{p}"),
    )
    crates = {(line.split()[0], line.split()[1][1:]) for line in tree.splitlines()}
    return sorted(crate for crate in crates if crate[0] != "warpkit")


def license_text(folder: Path) -> str:
    """Return the text of a crate's license, the MIT one if there are several."""
    for name in ("LICENSE-MIT", "LICENSE"):
        if (folder / name).is_file():
            text = (folder / name).read_text(encoding="utf-8")
            return "\n".join(line.rstrip() for line in text.strip().splitlines())
    raise RuntimeError(f"no license file in {folder}")


def main() -> None:
    """Write the file."""
    metadata = json.loads(_cargo("metadata", "--locked", "--format-version", "1"))
    folders = {
        (package["name"], package["version"]): Path(package["manifest_path"]).parent
        for package in metadata["packages"]
    }
    # crates with the same text share one entry
    names: dict[str, list[str]] = {}
    for crate in linked_crates():
        text = license_text(folders[crate])
        names.setdefault(text, []).append(crate[0])
        if crate[0] == "rustc-hash":
            # from the Rust project too, under the text that it uses for itself
            names[STANDARD_LIBRARY_NOTE + text] = [STANDARD_LIBRARY]
    entries = [f"{', '.join(crates)}\n\n{text}\n" for text, crates in names.items()]
    line = "\n" + "=" * 78 + "\n\n"
    OUTPUT.write_text(line.join([INTRODUCTION, *entries]), encoding="utf-8")


if __name__ == "__main__":
    main()
