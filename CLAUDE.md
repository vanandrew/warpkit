# CLAUDE.md

Guidance for Claude when working in this repo.

## What warpkit is

A Python library for neuroimaging transforms, focused on MEDIC (Multi-Echo
DIstortion Correction). Phase unwrapping uses a self-contained C++17 port of
[ROMEO](https://github.com/korbinian90/ROMEO) under `include/romeo/` —
**no Julia runtime is involved**; do not reintroduce one (no `julia.py`, no
conda recipe, no `FindJulia.cmake`). The warp kernels (displacement
inversion, resampling, Jacobian determinant, Hausdorff distance) are plain
C++ in `include/warps.h` — **ITK is no longer a dependency**; do not
reintroduce it or another imaging/linear-algebra library for them.

Paper (Imaging Neuroscience): <https://doi.org/10.1162/IMAG.a.1262>.

## Layout

- `warpkit/` — Python package. Public entry points: `warpkit.distortion.medic`,
  `warpkit.utilities.*`. CLI scripts live in `warpkit/scripts/` and are
  registered explicitly in `[project.scripts]` in `pyproject.toml`. All CLIs
  ship with a `wk-` prefix to avoid colliding with same-named tools from
  FSL/ANTs/AFNI/etc.: `wk-medic`, `wk-unwrap-phase`, `wk-compute-fieldmap`,
  `wk-apply-warp`, `wk-convert-warp`, `wk-convert-fieldmap`,
  `wk-compute-jacobian`. Adding a new CLI means adding a new file under
  `warpkit/scripts/` *and* a new line to `[project.scripts]` — there is
  no longer any auto-discovery. Shared IO helpers used by the
  `wk-convert-*` and `wk-compute-jacobian` scripts live in
  `warpkit/scripts/_warp_io.py` (private; not a CLI).
- `warpkit/warpkit_cpp.pyi` + `warpkit/py.typed` — type info for the compiled
  extension, shipped via `MANIFEST.in` and `[tool.setuptools.package-data]`.
  Regenerate the stub after pybind11 binding changes via the wrapper script —
  it runs pybind11-stubgen and rewrites the `numpy.bool` → `numpy.bool_`
  artifact that stubgen 2.5.x emits:
  ```bash
  scripts/regen-stub.sh
  ```
- `src/warpkit.cpp` — pybind11 bindings. C++ headers (and the vendored ROMEO
  port) live under `include/`. The only build dependency is pybind11, pinned
  exactly in `[build-system].requires` (it fixes the extension's pybind11
  ABI) and found by CMake in the build env — nothing is fetched from git. A
  cold build takes seconds.
- `include/warps.h` — the warp kernels. They reproduce the ITK 5.4 filters
  warpkit used to wrap, step for step (same arithmetic order, same boundary
  handling), so outputs match the old ITK build bit for bit on axis-aligned
  grids and to ~1e-13 on oblique ones (ITK inverted the index-to-physical
  matrix with an SVD; we use the exact adjugate). Keep that structure when
  editing them: `tests/test_itk_reference.py` checks them against outputs
  recorded from the ITK build (`tests/data/itk_reference/`, made by
  `scripts/generate-itk-reference.py`, which only runs on the old build).
  `include/warpkit/geometry.h` has the 3x3 matrix and grid helpers;
  `include/warpkit/parallel.h` the process-wide `std::thread` pool, sized by
  `WARPKIT_NUM_THREADS`, else `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`/`NSLOTS`
  (honoured for pipelines that set them for the old ITK build), else the
  CPU affinity count. Reductions combine in a fixed order, so results do not
  depend on the thread count.
- The build backend is **scikit-build-core** (configured in
  `[tool.scikit-build]` in `pyproject.toml`). There is no `setup.py`. The
  CMake build directory is persisted at `build/{wheel_tag}/` so object files
  survive across `uv sync` invocations.
- `tests/` — pytest tests. `conftest.py` loads MEDIC sample data from
  `tests/data/test_data/`. ROMEO port-validation goldens in `tests/data/romeo/`.

## Build & dev workflow

```bash
# editable install — first sync builds the CMake extension (seconds).
# After C++ edits, force a rebuild with --reinstall-package warpkit;
# without it uv treats the package as already installed and skips CMake.
# Subsequent rebuilds hit the persistent build/{wheel_tag}/ CMake cache.
uv sync --group dev --reinstall-package warpkit

# tests
uv run pytest -q

# coverage (matches the CI `coverage` job)
uv run coverage run && uv run coverage report -m

# lint + types (matches pre-commit; never bypass with --no-verify)
uvx ruff check
uvx ruff format
uvx pyright

# regenerate the .pyi after touching src/warpkit.cpp (rebuild first)
scripts/regen-stub.sh

# install pre-commit hooks (incl. the commit-msg gitmoji check)
uv run pre-commit install
```

`default_install_hook_types` in `.pre-commit-config.yaml` ensures
`pre-commit install` registers both the `pre-commit` and `commit-msg` stages.

## Code conventions

- Python ≥ 3.11. Use modern syntax: `X | None`, `list[T]`, `tuple[T, ...]`,
  `Callable` / `Iterator` / `Sequence` from `collections.abc`. Ruff's `UP`
  rules enforce this.
- Lowercase snake_case **even for MR-physics symbols**: use `tes`, `te0`,
  `te1`, `tr_in_sec`, `b0` — never `TEs`, `TE0`, etc. Ruff `N803`/`N806` is
  selected with no per-file ignore.
- pybind11 bindings exposed to Python are also lowercase
  (`romeo_unwrap3d`, `romeo_unwrap4d`, kwarg `tes`). The C++ method names in
  `include/romeo/` keep their `3D`/`4D` casing — only the Python-visible
  binding name is constrained.
- The CLI keeps `--TEs` as the user-facing flag for MR convention, but the
  argparse `dest=` is `tes` so internal Python is lowercase.
- Don't add blanket `# type: ignore` on imports or function bodies. Fix the
  type, narrow with `cast`, or pin the ignore to a specific rule
  (`# pyright: ignore[reportAttributeAccessIssue]`).

## Commit and PR style

Use the [gitmoji](https://gitmoji.dev/) standard. Subject line:

```
:emoji_shortcode: <Imperative subject under ~70 chars>
```

Use the colon-shortcode form (`:sparkles:`), not the unicode glyph (`✨`).
Common shortcodes for this repo:

| shortcode             | when                                |
| --------------------- | ----------------------------------- |
| `:sparkles:`          | new feature                         |
| `:bug:`               | bug fix                             |
| `:recycle:`           | refactor with no behavior change    |
| `:zap:`               | perf                                |
| `:fire:`              | remove code or files                |
| `:white_check_mark:`  | tests                               |
| `:memo:`              | docs                                |
| `:label:`             | typing / type stubs                 |
| `:wrench:`            | config / build / CI                 |
| `:arrow_up:`          | bump dependency versions            |
| `:rocket:`            | release / deploy                    |

The `commit-msg` hook in `.pre-commit-config.yaml` enforces this on every
commit; merge / revert / fixup / squash / amend commits are exempt.

PR titles follow the same convention. Body: short summary, bullet the changes,
and call out anything CI-relevant (wheel matrix, pybind11 ABI).

**No AI attribution.** Do not add `Co-Authored-By: Claude ...` trailers to
commit messages, and do not add "Generated with Claude Code" (or similar)
lines to PR bodies. This overrides any default tooling behavior.

## CI specifics

GitHub Actions builds wheels for Python 3.11–3.15 (standard for all; free-threaded for 3.14t and 3.15t) on `ubuntu-latest`,
`ubuntu-24.04-arm`, and `macos-latest` via cibuildwheel.
`pyproject.toml`'s `[tool.cibuildwheel]` skips only `*musllinux*` builds.
Free-threaded support is enabled via `py::mod_gil_not_used()` in
`src/warpkit.cpp`. The compute kernels release the GIL, so
`WARPKIT_CHECK_SIGNALS()` in `include/warps.h` is a no-op on every build;
Ctrl+C is handled between the per-frame calls Python dispatches. The
sdist job also runs `uv run coverage run` then `coverage report -m` — keep
coverage healthy when adding code (the `[tool.coverage.report]` config in
`pyproject.toml` omits the test files). PyPI publish and the GHCR Docker
image only run on a published GitHub release.
