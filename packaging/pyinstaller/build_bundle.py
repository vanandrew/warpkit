"""Drive PyInstaller to produce a versioned --onedir bundle + zip for one target.

Usage (from repo root, inside an env with warpkit + pyinstaller installed):

    python packaging/pyinstaller/build_bundle.py --target linux-x86_64

Produces:
    packaging/pyinstaller/dist/warpkit-${VERSION}/      (the bundle)
    packaging/pyinstaller/dist/warpkit-${VERSION}-${TARGET}.zip
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

SCRIPTS = [
    "wk-medic",
    "wk-unwrap-phase",
    "wk-compute-fieldmap",
    "wk-apply-warp",
    "wk-convert-warp",
    "wk-convert-affine",
    "wk-convert-fieldmap",
    "wk-compute-jacobian",
]


def detect_target() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "linux":
        if machine in ("x86_64", "amd64"):
            return "linux-x86_64"
        if machine in ("aarch64", "arm64"):
            return "linux-aarch64"
    if system == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macos-arm64"
        if machine in ("x86_64", "amd64"):
            return "macos-x86_64"
    raise RuntimeError(f"unsupported target: {system}/{machine}")


def get_version() -> str:
    from warpkit import __version__

    return __version__


def run_pyinstaller(spec: Path, dist: Path, work: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(dist),
        "--workpath",
        str(work),
        str(spec),
    ]
    subprocess.run(cmd, check=True)


def adhoc_sign_macos(bundle: Path) -> None:
    if platform.system().lower() != "darwin":
        return
    # Ad-hoc sign every Mach-O in the bundle. `codesign -s -` is sufficient to
    # let users override Gatekeeper after recursively clearing the
    # com.apple.quarantine xattr (see bundle_README.md).
    targets = [bundle / name for name in SCRIPTS]
    targets.extend(p for p in bundle.rglob("*.dylib") if p.is_file())
    targets.extend(p for p in (bundle / "_internal").rglob("*.so") if p.is_file())
    failures: list[str] = []
    for t in targets:
        result = subprocess.run(
            ["codesign", "--force", "--sign", "-", "--timestamp=none", str(t)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            failures.append(f"{t} (exit {result.returncode}): {result.stderr.rstrip()}")
    if failures:
        raise RuntimeError(
            "ad-hoc codesign failed for one or more targets:\n  "
            + "\n  ".join(failures)
        )


def write_readme(bundle: Path, version: str, target: str) -> None:
    template = Path(__file__).parent / "bundle_README.md"
    body = (
        template.read_text(encoding="utf-8")
        .replace("@VERSION@", version)
        .replace("@TARGET@", target)
    )
    (bundle / "README.md").write_text(body, encoding="utf-8")


def write_licenses(bundle: Path) -> None:
    # Bundle warpkit's own LICENSE plus the upstream ROMEO MIT notice. The
    # ROMEO notice is required: the wk-* binaries link in compiled code derived
    # from src/romeo/, which the MIT terms require we ship the notice with.
    repo_root = Path(__file__).resolve().parents[2]
    licenses_dir = bundle / "LICENSES"
    licenses_dir.mkdir(exist_ok=True)
    shutil.copy2(repo_root / "LICENSE", licenses_dir / "warpkit.LICENSE")
    shutil.copy2(
        repo_root / "src" / "romeo" / "LICENSE",
        licenses_dir / "ROMEO.LICENSE",
    )
    shutil.copy2(repo_root / "THIRD_PARTY_LICENSES.txt", licenses_dir)
    python_license = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
    if python_license.is_file():
        shutil.copy2(python_license, licenses_dir / "Python.LICENSE")
    for name in runtime_packages():
        write_package_licenses(name, licenses_dir)


def runtime_packages() -> list[str]:
    """Return the names of all packages that warpkit needs, directly or not."""
    found: list[str] = []
    waiting = ["warpkit"]
    while waiting:
        for line in metadata.requires(waiting.pop()) or []:
            requirement = Requirement(line)
            name = canonicalize_name(requirement.name)
            needed = requirement.marker is None or requirement.marker.evaluate(
                {"extra": ""}
            )
            if needed and name not in found:
                found.append(name)
                waiting.append(name)
    return sorted(found)


def write_package_licenses(name: str, licenses_dir: Path) -> None:
    """Copy the license files that a package was installed with."""
    package = metadata.distribution(name)
    files = [
        file
        for file in package.files or []
        if file.parts[0].endswith(".dist-info")
        and re.match(r"(licen[cs]e|copying|notice|authors)", file.name, re.IGNORECASE)
    ]
    if not files:
        raise RuntimeError(f"{name} was installed without a license file")
    for file in files:
        # some have several of the same name, in folders
        inside = Path(*file.parts[1:])
        parts = inside.parts[1:] if inside.parts[0] == "licenses" else inside.parts
        target = licenses_dir / name / Path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(file.locate()), target)


def make_zip(bundle: Path, out_zip: Path) -> None:
    # shutil.make_archive's base_dir keeps a tidy top-level folder inside the zip.
    base_name = str(out_zip.with_suffix(""))
    shutil.make_archive(
        base_name=base_name,
        format="zip",
        root_dir=str(bundle.parent),
        base_dir=bundle.name,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        default=None,
        help="target triple (e.g. linux-x86_64); auto-detected by default",
    )
    args = parser.parse_args()

    here = Path(__file__).parent
    spec = here / "warpkit.spec"
    dist = here / "dist"
    work = here / "build"
    target = args.target or detect_target()
    version = get_version()

    if dist.exists():
        shutil.rmtree(dist)
    if work.exists():
        shutil.rmtree(work)

    run_pyinstaller(spec, dist, work)

    raw_bundle = dist / "warpkit"
    if not raw_bundle.is_dir():
        raise RuntimeError(f"PyInstaller did not produce {raw_bundle}")
    versioned = dist / f"warpkit-{version}"
    raw_bundle.rename(versioned)

    adhoc_sign_macos(versioned)
    write_readme(versioned, version, target)
    write_licenses(versioned)

    out_zip = dist / f"warpkit-{version}-{target}.zip"
    make_zip(versioned, out_zip)
    print(f"wrote {out_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
