"""The license notices of the Rust crates that are linked into the module."""

import tomllib
from pathlib import Path

REPO = Path(__file__).parents[1]
# only used to build the others, so no part of them is in the module
BUILD_ONLY = {
    *("autocfg", "heck", "proc-macro2", "pyo3-build-config", "pyo3-macros"),
    *("pyo3-macros-backend", "quote", "syn", "target-lexicon", "unicode-ident"),
}


def test_every_linked_crate_has_a_license_notice():
    lock = tomllib.loads((REPO / "Cargo.lock").read_text(encoding="utf-8"))
    linked = {package["name"] for package in lock["package"]} - BUILD_ONLY
    notices = (REPO / "THIRD_PARTY_LICENSES.txt").read_text(encoding="utf-8")
    sections = notices.split("=" * 78 + "\n\n")[1:]
    listed = {name for s in sections for name in s.splitlines()[0].split(", ")}
    assert listed == linked - {"warpkit"} | {"the Rust standard library"}, (
        "run scripts/collect-crate-licenses.py"
    )
