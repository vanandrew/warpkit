# CLAUDE.md

Guidance for Claude when working in this repo.

## What warpkit is

A Python library for neuroimaging transforms, focused on MEDIC (Multi-Echo
DIstortion Correction), with its compute kernels in Rust (PyO3). Phase
unwrapping uses a self-contained Rust port of
[ROMEO](https://github.com/korbinian90/ROMEO) under `src/romeo/` —
**no Julia runtime is involved**; do not reintroduce one (no `julia.py`, no
conda recipe). The warp kernels (displacement inversion, resampling, Jacobian
determinant, Hausdorff distance) are plain Rust in `src/warps.rs` — **ITK is
no longer a dependency**; do not reintroduce it or another
imaging/linear-algebra crate for them. The Rust crate's only dependencies are
`pyo3`, `numpy` and `libc`.

The ROMEO and warp modules are step-for-step ports of the earlier C++
implementation (`include/` before the Rust switch). Built without FMA contraction
(`-ffp-contract=off`), that C++ build and the Rust build give bit-identical
outputs for the warp kernels, apart from Lanczos resampling and the inversion of
displacement maps, which agree with it to rounding after the same number of
steps. ROMEO differs from it, and from ROMEO.jl, only in
the ways `src/romeo/README.md` lists; add to that list if you change its
results. Rust never fuses multiply-adds by itself, so keep arithmetic in the
order it is written: do not reach for `mul_add` or reassociate sums in the
kernels.

Paper (Imaging Neuroscience): <https://doi.org/10.1162/IMAG.a.1262>.

## Layout

A mixed Python/Rust project built by maturin: `Cargo.toml` and
`pyproject.toml` at the root, Rust in `src/`, Python in `python/`.

- `python/warpkit/` — Python package. Public entry points:
  `warpkit.distortion.medic`, `warpkit.utilities.*`. CLI scripts live in
  `python/warpkit/scripts/` and are registered explicitly in
  `[project.scripts]` in `pyproject.toml`. All CLIs ship with a `wk-` prefix
  to avoid colliding with same-named tools from FSL/ANTs/AFNI/etc.:
  `wk-medic`, `wk-unwrap-phase`, `wk-compute-fieldmap`, `wk-apply-warp`,
  `wk-convert-warp`, `wk-convert-affine`, `wk-convert-fieldmap`,
  `wk-compute-jacobian`. Adding a
  new CLI means adding a new file under `python/warpkit/scripts/` *and* a new
  line to `[project.scripts]` — there is no auto-discovery. Shared IO helpers
  and argument checks used by the `wk-convert-*`, `wk-compute-jacobian` and
  `wk-apply-warp` scripts live in
  `python/warpkit/scripts/_warp_io.py` (private; not a CLI). There, a
  `FrameSeries` reads or computes a frame each time it is asked for: go through
  it once, keep no frame, and let `write_output` write them as they come. Only a
  series of fields (the NIfTI layout cannot be appended to) and `--invert` hold
  whole series, in float32. Call `get_fdata(caching="unchanged")` everywhere, or
  a float64 copy stays on the image. `wk-apply-warp` resamples
  several frames at a time and writes them in order through `_frame_writer.py`
  (`run_executor(in_order=True)`, at most two frames per CPU in memory). A call
  handles frame `i` of every input, with one displacement field for
  all whose grid and header are exactly the same (`_grid_key`), and also
  encodes it (`FrameWriter.encode`): compressing a `.nii.gz` takes about as long as
  resampling, so it must not be left to the thread that writes. It is compressed
  with `isal`, which takes a third of the time of `zlib`; reading with it is
  slower than with `gzip` on macOS. Read
  frames through `_dataobj.FrameReader`: threads share it, and it decompresses a
  `.nii.gz` once from start to end with `gzip`, which takes less than half the
  time of the `indexed_gzip` that nibabel uses. Slice the frame out of `dataobj`
  before reorienting or calling `get_fdata`, both of which read (and may cache)
  the whole series. Keep the work per frame in
  numpy and the kernels. Building nibabel images or working out orientations for
  every frame is many small Python steps, which threads can only take in turn:
  use `_ras_grid` (remembered per grid), `_map_to_vectors` and `_resample_frame`.
- `python/warpkit/utilities.py` is only the public door to the helpers, which
  live by subject in private modules: `_masks.py` (brain masks, morphology),
  `_warp_formats.py` (maps, fields and the ITK/FSL/ANTs/AFNI conventions;
  an image that takes its header from another needs `_as_new_data`, or it keeps that
  image's data type, description and AFNI extension. Kernels take grids without
  shear: `_ras_grid` and `_split_grid` warn about others),
  `_warp_kernels.py` (inversion, composition, resampling, Jacobian) and
  `_fieldmaps.py` (Hz to mm and back). A new public helper needs a line in
  its `__all__`. Inside the package, import private names from the module that
  defines them.
- `python/warpkit/unwrap.py` — the MEDIC steps up to the native field maps.
  Its parts are `_phase_offset.py` (MCPC-3D-S and branch selection),
  `_svd_filter.py` and `_inputs.py` (affine checks, frame selection,
  decompression). Frames run on threads (`concurrency.run_executor`), which also
  read them: with `decompress=False`, `FrameReader` shares the work of
  decompressing among them. `_binary_dilation` with `iterations=0` floods the
  volume, so a dilation of 0 must skip it. A frame that ROMEO cannot unwrap
  (`_can_unwrap`) becomes 0 with an empty mask, which no later stage lets affect
  other frames: the SVD filter leaves such frames out and does not count them.
  Memory: a run of 10,000 frames must fit, so MEDIC may hold about one float32
  series per echo and no more. `_correct_and_fit` therefore corrects and fits
  a frame in one go and puts its field map where its last echo was; brain masks
  wait for the temporal check in one bit per voxel; the SVD
  filter collects only voxels in the masks; Hz and mm are converted a frame
  at a time (`_fieldmaps.py`). No `get_fdata()` on a series there: it caches
  a float64 copy. Freed arrays count too: macOS keeps them with the process.
  `tests/test_memory.py` measures the peak per frame.
- `scipy.ndimage` and `scipy.io` are slow to import. `_masks.py` and `transforms.py`
  import them inside functions, so that `wk-apply-warp` starts without them.
- `python/warpkit/_frame_groups.py` — which frames the temporal check averages.
  Every frame is compared with every other, so this decides the time of a long
  run. Frames go in batches that share each read of the first echo. Rounding
  depends on the batch, so the batches for the comparison are fixed; those for the
  averages, which do not depend on it, follow the number of CPUs.
- `python/warpkit/scripts/_outputs.py` — `save_series` writes the images of
  `wk-medic`, `wk-unwrap-phase` and `wk-compute-fieldmap` through `FrameWriter`,
  and replaces older ones when all are complete. With `--compress`, a file must
  decompress to the same bytes as the `.nii`. No command writes an output image
  under its final name: use `FrameWriter`, or `save_image` for an image in memory.
- Damaged gzipped inputs must be an error, but nibabel stops reading before the
  checksum. `FrameReader` compares it; before reading in any other way, a command
  calls `_dataobj._check_gzip`.
- `THIRD_PARTY_LICENSES.txt` — notices of the Rust crates linked into `_core`, made
  by `scripts/collect-crate-licenses.py`. Run it when a crate is added or removed
  (`tests/test_licenses.py` finds missing ones).
- `python/warpkit/debug.py` — `DebugOptions` (which intermediate images to
  save, where, and which stages to skip), passed down as an argument; there is
  no global debug state. `debug=True` and `--debug` are shorthands. Saving
  must never change the results; only skipping a stage may.
- `python/warpkit/concurrency.py` — the number of CPUs, decided in one place.
  `cpu_limit` caps the frame threads, the Rust pool and BLAS (`threadpoolctl`)
  together, and nested limits only lower it. A function with an `n_cpus`
  argument is decorated with `@limits_cpus(default=...)` and passes
  `thread_count()` to `run_executor`, which spreads frames first and gives the
  kernels the CPUs left over. Results come as they finish, or in order with
  `in_order=True`. No environment variable sets the number.
- `python/warpkit/_progress.py` — status messages. Wrap a processing stage in
  `Stage(title, total)` and call `step()` from the thread that collects the
  results (`post_fn`). `TerminalHandler` draws stages in place; log files get
  plain lines. Everything goes through `logging.getLogger(__name__)`: no
  `print` and no root logger. Messages about single frames are DEBUG.
  `utilities.setup_logging` is only called by the CLIs, through
  `scripts/_cli.py:start_logging`.
- `python/warpkit/transforms.py` — `read_affines` and `write_affines`, for affine
  files of AFNI, FSL and ANTs/ITK, and `field_to_itk` / `field_from_itk`, for fields
  between two grids. The tools are the reference for these conventions:
  `tests/data/affines/` holds files they wrote and a record of where they
  sample, remade by `python tests/test_transforms.py` with the tools installed.
  AFNI's nearest axes come from `utilities.afni_orientation`, not nibabel's
  `io_orientation`, which differs on grids tilted by nearly 45 degrees.
- `python/warpkit/scripts/_transform_chain.py` — `--step` chains for
  `wk-apply-warp`. Steps are listed input to output; the kernel and
  `utilities.compose_transforms` take them output side first. FSL and AFNI
  affines *and fields* depend on the grid they lead from as well as their own
  (`transforms.field_to_itk`), so the chain tracks it from step to step.
  `tests/test_transform_chains.py` compares whole chains with the three tools.
  `tests/test_random_chains.py` does so for random ones, and also with a small
  numpy tracer that shares no code with the kernel; run it to record the tools
  again. With the tools installed it compares interpolation and real SyN, 3dQwarp
  and FNIRT warps too.
- The compiled extension is `warpkit._core` (crate `[lib] name = "_core"`,
  maturin `module-name = "warpkit._core"`). `python/warpkit/_core.pyi` +
  `py.typed` carry its types. **The stub is maintained by hand**: when a
  binding's signature or docstring changes in `src/bindings/`, update
  `_core.pyi` to match (argument names, defaults, `| None` for arguments that
  accept `None`).
- `src/lib.rs` — the `#[pymodule(gil_used = false)] fn _core`. Module init
  calls `bindings::warm_up` first: it initialises every lazily created
  binding state (the cached `numpy` module, rust-numpy's dtype and API
  tables), so a `fork()` on a free-threaded build never leaves a child waiting
  on a one-time initialisation another thread was inside.
- `src/bindings/` — the PyO3 functions (`romeo.rs`, `warps.rs`) and shared
  array conversion in `mod.rs` (inputs go through `numpy.asarray(...,
  order="F")`; outputs are Fortran-ordered). Every kernel runs inside
  `py.detach(...)` with the GIL released. Error messages and docstrings are
  kept identical to the C++ bindings they replaced; tests match on them.
- `src/warps.rs` — the warp kernels. They reproduce the ITK 5.4 filters
  warpkit used to wrap, step for step (same arithmetic order, same boundary
  handling), so outputs match the old ITK build bit for bit on axis-aligned
  grids and to ~1e-13 on oblique ones (ITK inverted the index-to-physical
  matrix with an SVD; we use the exact adjugate). Keep that structure when
  editing them. Two are arranged for speed instead and match to rounding
  (~1e-14 of the image's largest value, ~1e-13 mm): `interpolate_lanczos` sums
  one axis at a time with weights from three sines and cosines, and skips the axes
  along which the point is on a voxel (`ON_VOXEL`; two of three for a MEDIC map), and
  `invert_along_axis` inverts a map line by line when it moves points along one
  voxel axis, as MEDIC's always do. Any other map goes through `invert_field`,
  and tests hold the two inversions together. Where rounding could decide if a
  point is inside the grid or if the iteration goes on (`CLOSE_CALL`),
  `invert_along_axis` gives up and the map is inverted as a field. A field that
  folds over itself has no inverse: there the iteration magnifies rounding
  errors, so compare inversions on smooth fields. An inversion stops once the
  largest residual is 0.01 voxel (`Convergence`), which is stricter than ITK; its
  steps are ITK's. The mean residual must not stop it: it is tiny in a volume that
  is mostly background. `resample` returns undisplaced voxels as they
  are when input and output share a grid.
  `tests/test_itk_reference.py` checks them against outputs
  recorded from the ITK build (`tests/data/itk_reference/`, made by
  `scripts/generate-itk-reference.py`, which only runs on the old build).
  `src/geometry.rs` has the 3x3 matrix and grid helpers; `src/parallel.rs`
  the process-wide thread pool, sized by the CPU affinity count. A call uses no
  more threads than the limit of the calling thread (see `concurrency.py`).
  Reductions combine in a fixed order, so results do not depend on the thread
  count. The pool is fork-safe (atfork handlers plus a pid check), and a
  panic in a chunk is re-raised on the calling thread once every chunk is
  done.
- `src/morphology.rs` — binary erosion/dilation, hole filling and the
  largest connected component for 3D masks, replacing the scipy.ndimage /
  scikit-image calls behind every frame's brain mask. Results are sets of
  voxels, so they equal scipy's and skimage's exactly; the one choice, the
  winner among equally large components, follows skimage's C-order
  labelling. `python/warpkit/_masks.py` dispatches to them for 3D masks with a
  `generate_binary_structure(3, c)` structure and falls back to scipy
  otherwise. scikit-image is only a test dependency: `_masks._otsu_threshold`
  repeats its `threshold_otsu` to the last bit, so keep its float32 counts and
  the order of its sums. The same goes for transforms3d and
  `_warp_formats._split_affine`.
- `src/fieldmap.rs` — the per-frame field-map fit and temporal-consistency
  correction. They repeat numpy's arithmetic for the code they replaced
  (echo sums in numpy's order: pairwise from 8 terms over a contiguous axis,
  one at a time over an outer one, both from +0.0; float32 products where
  numpy's promotion makes them; round half to even), so the fit is unchanged
  bit for bit at any echo count; `average_frame_groups` adds in frame order,
  and leaves out the frames whose mask does not hold the voxel (a phase of 0
  inside the mask counts). Keep that order when editing. The inter-frame correlation (`correlated_frames`) is
  float64, in 8 running sums that vectorize, and only compared with a float32
  threshold. `echo_turns` finds the whole turns between echoes with the same fit.
- `src/phase.rs` — `wrap_phase`, which MCPC-3D-S and branch selection use
  in place of `np.angle(np.exp(1j * x))`. numpy takes complex `exp` and
  `arctan2` from the platform's maths library, so their last bits differ
  between macOS and Linux; `wrap_phase` uses only correctly rounded
  arithmetic, which makes MEDIC bit-identical across platforms up to the
  SVD filtering (whose BLAS/LAPACK still differ, by ~1e-5 Hz). Keep libm
  calls (`sin`, `exp`, `atan2`, ...) out of it and out of the Python
  around it.
- `src/romeo/` — the ROMEO port (`LICENSE` and `README.md` there carry the
  upstream attribution). The weight loop is the hot path of voxel quality.
  It scores a row of edges at a time, one term after the other, so that the
  compiler can vectorize it; its helpers (`gamma_fold`, `max0`) compile to
  selects rather than branches, because real phase data makes those branches
  mispredict. Keep them branch-free. `gamma_fold` undoes one wrap only: give
  ROMEO phases in [-pi, pi] (`wrap_phase`).
- `build_backend/maturin_git_version.py` — the PEP 517 build backend
  (`build-backend = "maturin_git_version"`, `backend-path = ["build_backend"]`).
  It wraps maturin and gives the package a git-derived version in the same
  format setuptools-scm used (`guess-next-dev` + `node-and-date`): for each
  build it writes a static `version` into `pyproject.toml`, calls maturin,
  then restores the file. An sdist carries the stamped version, so building
  from it needs no git. Configured in `[tool.maturin-git-version]`;
  `MATURIN_GIT_VERSION_OVERRIDE` forces a version. Tested in
  `tests/test_build_backend.py`.
- `Cargo.toml` `[profile.release]`: `strip = "none"` is deliberate — Rust's
  default `strip = "debuginfo"` combined with Xcode 27's linker produces a
  dylib that dyld refuses to load ("mis-aligned LINKEDIT string pool").
  `.cargo/config.toml` sets the target-CPU baselines (x86-64-v2, ARMv8.2-A).
- `tests/` — pytest tests. `conftest.py` loads MEDIC sample data from
  `tests/data/test_data/`. ROMEO port-validation goldens in `tests/data/romeo/`.
  Rust unit tests live next to the code (`cargo test`).

## Build & dev workflow

```bash
# editable install — builds the extension with maturin (release, seconds).
# uv's cache-keys in pyproject.toml cover src/**/*.rs, Cargo.*, and the
# backend, so a plain `uv sync` rebuilds after Rust edits; no
# --reinstall-package needed. Cargo's incremental cache lives in target/.
# pyproject.toml is not a cache key (the backend rewrites it during builds,
# see the comment there): after editing [tool.maturin], add
# --reinstall-package warpkit; after editing requires-python, run
# `uv lock --refresh-package warpkit`.
uv sync --group dev

# tests
uv run pytest -q
cargo test

# coverage (matches the CI `coverage` job)
uv run coverage run && uv run coverage report -m

# lint + types (matches pre-commit; never bypass with --no-verify)
uv run pre-commit run --all-files ruff-check
uv run pre-commit run --all-files ruff-format
uv run pre-commit run --all-files pyright
cargo fmt
cargo clippy --all-targets -- -D warnings

# install pre-commit hooks (incl. the commit-msg gitmoji check)
uv run pre-commit install
```

`default_install_hook_types` in `.pre-commit-config.yaml` ensures
`pre-commit install` registers both the `pre-commit` and `commit-msg` stages.

## Code conventions

- Python ≥ 3.12. Use modern syntax: `X | None`, `list[T]`, `tuple[T, ...]`,
  `Callable` / `Iterator` / `Sequence` from `collections.abc`. Ruff's `UP`
  rules enforce this.
- Lowercase snake_case **even for MR-physics symbols**: use `tes`, `te0`,
  `te1`, `tr_in_sec`, `b0` — never `TEs`, `TE0`, etc. Ruff `N803`/`N806` is
  selected with no per-file ignore.
- PyO3 bindings exposed to Python are also lowercase
  (`romeo_unwrap3d`, `romeo_unwrap4d`, kwarg `tes`).
- Rust: edition 2024, `rust-version = "1.85"` (PyO3 0.30's floor; CI checks
  it with `cargo +1.85 check`), so no let-chains (1.88). `cargo fmt` and
  `clippy -D warnings` must be clean. `needless_range_loop` is allowed
  crate-wide because the kernels mirror the reference implementations' index
  loops. Unchecked indexing goes through a small `unsafe` helper with a
  `debug_assert` and a `SAFETY` comment, after the lengths are checked once.
- The CLI keeps `--TEs` as the user-facing flag for MR convention, but the
  argparse `dest=` is `tes` so internal Python is lowercase.
- Annotate every function, including `-> None` and nested ones (ruff's `ANN`
  rules). pyright runs in strict mode on the package, `build_backend/`,
  `scripts/` and `packaging/`; `tests/` need no annotations. Give arrays a
  dtype (`npt.NDArray[np.float32]`, or `npt.NDArray[Any]` if any will do).
- Don't use `typing.cast`: nothing checks it, and it has hidden wrong types
  here. Correct the annotation, narrow with `isinstance` or `is None`, or
  `assert` what an earlier check guarantees. nibabel leaves much untyped: read
  image data with `_dataobj._read_slice`, and describe other untyped parts with
  a small `Protocol`, as `_dataobj.py` does.
- `# type: ignore` is switched off. Where a library's types are wrong, pin the
  ignore to its rule and say why (`# pyright: ignore[reportArgumentType]`).
  Ignores that are no longer needed are errors. `scipy-stubs` (dev only) gives
  scipy its types.

## Documentation

- Docstrings, comments, help texts and the README describe the code as it is: no
  history ("used to", "replaces the older ...") and no mention of removed code.
- Help text is for users: what an option does and when to give it, not how or why
  it is built that way.
- Do not discuss quirks of other imaging tools. Give a hint only if it is needed to
  run a `wk-*` command, such as which kinds of FSL warp are accepted.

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
and call out anything CI-relevant (wheel matrix, PyO3 / Rust toolchain).

**No AI attribution.** Do not add `Co-Authored-By: Claude ...` trailers to
commit messages, and do not add "Generated with Claude Code" (or similar)
lines to PR bodies. This overrides any default tooling behavior.

## CI specifics

GitHub Actions builds wheels for Python 3.12–3.15 (standard for all; free-threaded for 3.14t and 3.15t) on `ubuntu-latest`,
`ubuntu-24.04-arm`, and `macos-latest` via cibuildwheel.
One job, `macos-build`, does everything for macOS on a single runner, for pull
requests, main and releases alike: the wheels, their tests and the PyInstaller
bundle. GitHub is short of macOS runners and drops jobs that wait too long, so
do not split it or make it wait for other jobs. Its Python versions must match
the `wheels-build` matrix.
While the repository variable `MACOS_RUNNER` is set, that job runs on the
self-hosted runner with that label instead, for releases too but not for pull
requests from forks. If it stays queued, start the runner or delete the variable.
`pyproject.toml`'s `[tool.cibuildwheel]` skips only `*musllinux*` builds.
cibuildwheel installs Rust with rustup in each manylinux container
(`before-all`); macOS runners already have it. Free-threaded support is
enabled via `#[pymodule(gil_used = false)]` in `src/lib.rs`. The compute
kernels release the GIL and never check for signals; Ctrl+C is handled
between the per-frame calls Python dispatches. The lint job also runs
`cargo fmt --check`, clippy, `cargo test` and the 1.85 MSRV check. The
sdist job also runs `uv run coverage run` then `coverage report -m` — keep
coverage healthy when adding code (the `[tool.coverage.report]` config in
`pyproject.toml` omits the test files). PyPI publish, the GHCR Docker
image and the release's standalone binaries only run on a published GitHub
release, and also wait for the lint and `min-deps` jobs. The lint job runs ruff
and pyright through pre-commit, so `.pre-commit-config.yaml` alone sets their
versions.
