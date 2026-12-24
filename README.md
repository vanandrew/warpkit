# warpkit

[![Build](https://github.com/vanandrew/warpkit/actions/workflows/build.yml/badge.svg)](https://github.com/vanandrew/warpkit/actions)
[![PyPI](https://img.shields.io/pypi/v/warpkit)](https://pypi.org/project/warpkit/)
[![codecov](https://codecov.io/gh/vanandrew/warpkit/graph/badge.svg?token=S6ZZKOAF8V)](https://codecov.io/gh/vanandrew/warpkit)

A Python library for neuroimaging transforms, focused on the Multi-Echo DIstortion Correction (MEDIC) algorithm. The paper is published in *Imaging Neuroscience* at <https://doi.org/10.1162/IMAG.a.1262>.

The phase-unwrapping core is a self-contained Rust port of [ROMEO](https://github.com/korbinian90/ROMEO).

## 📣 MEDIC is now part of fMRIPrep and SDCFlows

MEDIC is available in [fMRIPrep](https://github.com/nipreps/fmriprep) **26.0.0** and later.

It is also available as of [SDCFlows](https://github.com/nipreps/sdcflows) **2.18.0** as a field map estimation method in the NiPreps ecosystem, powered by warpkit. If your pipeline already uses SDCFlows, you can get MEDIC distortion correction without calling warpkit directly:

```bash
pip install "sdcflows>=2.18.0"
```

Use warpkit directly if you want the standalone `wk-*` CLIs or the lower-level Python API described below.

## Installation

### From PyPI (recommended)

```bash
pip install warpkit
```

Pre-built wheels are published for Linux (x86_64 + aarch64) and macOS (universal2). If `pip` falls back to a source build and fails, please open an issue with the output of `pip install warpkit -v`.

### Standalone binaries (no Python required)

Each [GitHub release](https://github.com/vanandrew/warpkit/releases) attaches a zip per arch (`linux-x86_64`, `linux-aarch64`, and `macos-arm64` for macOS 14 or later) containing all the `wk-*` CLIs as standalone binaries — no Python install needed. Extract, add to `PATH`, and run. See the bundled `README.md` inside the zip for install/PATH instructions and the macOS Gatekeeper note.

### Docker

```bash
docker run -it --rm ghcr.io/vanandrew/warpkit:latest --help
```

The image's entrypoint is the `wk-medic` CLI. It runs as an unprivileged user with `/data` as the working directory. When writing outputs to a bind mount, pass your own user ID so the files are owned by you:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  ghcr.io/vanandrew/warpkit:latest \
  --magnitude mag_e1.nii.gz mag_e2.nii.gz mag_e3.nii.gz \
  --phase phase_e1.nii.gz phase_e2.nii.gz phase_e3.nii.gz \
  --metadata mag_e1.json mag_e2.json mag_e3.json \
  --out-prefix sub-01_run-01
```

Other CLIs are available via `--entrypoint`, e.g. `--entrypoint wk-apply-warp`.

### From source

You need a [Rust toolchain](https://rustup.rs/) (1.85 or newer) and `git`. Everything else (Python, [maturin](https://www.maturin.rs/)) is fetched by [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/vanandrew/warpkit.git
cd warpkit
uv sync --group dev
```

The extension builds in seconds, and Cargo keeps its build tree in `target/` so later builds are faster still. `uv sync` rebuilds the extension by itself after you edit the Rust sources.

Append `-v` to `uv sync` if a build fails and include the full log when reporting the issue.

## What is MEDIC?

MEDIC takes ME-EPI phase data:

![phase](notes/phase.png)

and turns it into a per-frame field map:

![field map](notes/fmap.png)

You can then use these field maps to distortion-correct your data.

## Using MEDIC

`warpkit` is meant to be integrated into a larger neuroimaging pipeline. The Python entry point:

```python
import nibabel as nib
from warpkit.distortion import medic
from warpkit.utilities import displacement_map_to_field

# each list entry is a different echo
phases = [nib.load(p) for p in phases_paths]
magnitudes = [nib.load(p) for p in magnitude_paths]
TEs = [TE1, TE2, ...]  # milliseconds
total_readout_time = ...  # seconds
phase_encoding_direction = ...  # one of i, j, k, i-, j-, k-, x, y, z, x-, y-, z-

field_maps_native, displacement_maps, field_maps = medic(
    phases, magnitudes, TEs, total_readout_time, phase_encoding_direction
)
```

Returns are `nibabel.Nifti1Image` objects:

- `field_maps_native` — field maps in distorted space (Hz). Mostly useful for debugging.
- `displacement_maps` — displacement in undistorted space (mm). Convert with `displacement_map_to_field` before applying.
- `field_maps` — field maps in undistorted space (Hz). Equivalent to topup/fugue output, but framewise.

Phase can be in any units: its lowest and highest values are rescaled to -π and π. If yours is in radians already, pass `phase_in_radians=True` (`--phase-in-radians` for `wk-medic` and `wk-unwrap-phase`) to use it as it is. This matters when the values do not reach ±π, because rescaling would then stretch them.

The field maps are denoised by keeping only their strongest temporal components (SVD). `svd_filt` (`--svd-filt`, default 10) is the number kept in the whole mask: fewer give smoother field maps, more keep faster changes. `border_filt` (`--border-filt`, default 1 and 5) sets it for two earlier passes over only the voxels around the edge of the brain. Before the first of them, the field maps are smoothed with a Gaussian of `border_fwhm` mm (`--border-fwhm`, default 4). A filter is skipped when the run has fewer frames than components. `wk-medic` and `wk-compute-fieldmap` have all three options.

Other settings of `medic`, `wk-medic` and `wk-unwrap-phase`:

| Python               | Command line           | Default | Effect                                                                                                 |
| -------------------- | ---------------------- | ------- | ------------------------------------------------------------------------------------------------------ |
| `mask`               | `--mask`               | none    | Process the voxels of this mask (3D, or 4D with one per frame) instead of a mask made from each frame. |
| `automask_dilation`  | `--automask-dilation`  | 3       | Voxels by which the mask made for each frame is grown.                                                 |
| `temporal_threshold` | `--temporal-threshold` | 0.98    | How alike two frames must be, as a correlation, to be used to correct each other's unwrapping errors.  |

A mask of your own has no border region, so the border filter does nothing. It should be in one piece: pieces more than 6 voxels apart, or with no signal between them, are unwrapped each on its own, and one with a strong field can come out wrong by whole turns.

A frame without signal inside its mask, such as a dropped volume, gets a field map of 0, and a warning names it.

To look at the intermediate images (phase offset, echo difference, unwrapped phase, masks), pass `debug=True`, or a `DebugOptions` to choose what is saved and where. `True` also skips the temporal correction across frames; `DebugOptions` skips nothing unless told to:

```python
from warpkit.debug import DebugOptions

medic(..., debug=DebugOptions(directory="debug", save=("masks",), skip=()))
```

`wk-medic` and `wk-unwrap-phase` have the matching `--debug`, `--debug-dir`, `--debug-save` and `--debug-skip`; `wk-medic --debug` skips the SVD filtering too.

To convert a displacement map to a per-frame warp field for your tool of choice:

```python
displacement_maps.to_filename("/path/to/save.nii.gz")

displacement_field = displacement_map_to_field(
    displacement_maps, axis="y", format="itk", frame=0
)
```

`format` selects the output convention. Apply with the matching tool:

| `format` | Apply with                                          |
| -------- | --------------------------------------------------- |
| `itk`    | `warpkit.utilities.resample_image`, `wk-apply-warp` |
| `ants`   | `antsApplyTransforms`                               |
| `afni`   | `3dNwarpApply`                                      |
| `fsl`    | `applywarp`                                         |

### CLI

All warpkit CLIs are installed on `PATH` with a `wk-` prefix to avoid colliding
with same-named tools from FSL/ANTs/AFNI/etc.:

| Command                | Purpose                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------- |
| `wk-medic`             | End-to-end MEDIC pipeline: phase + magnitude → field maps + displacement maps.        |
| `wk-unwrap-phase`      | Stage 1: ROMEO multi-echo phase unwrapping → unwrapped phase + per-frame masks.       |
| `wk-compute-fieldmap`  | Stage 2: take stage-1 outputs → native + displacement + undistorted-space field maps. |
| `wk-apply-warp`        | Resample an image through a displacement map / field (single or per-frame series).   |
| `wk-convert-warp`      | Convert between maps ↔ fields and between ITK / FSL / ANTs / AFNI; `--invert` warps. |
| `wk-convert-affine`    | Convert affines between AFNI, FSL and ANTs files; `--invert` them.                    |
| `wk-convert-fieldmap`  | Convert between mm displacement maps/fields and Hz B0 field maps.                    |
| `wk-compute-jacobian`  | Per-voxel Jacobian determinant (1 = no change, <1 = compression, >1 = expansion).     |

`wk-medic` runs the full pipeline; `wk-unwrap-phase` + `wk-compute-fieldmap`
run the same thing in two stages so you can inspect/reuse the unwrapped
phase. Acquisition parameters can come either from BIDS sidecars or from the
command line — pick one.

From BIDS sidecars:

```bash
wk-medic \
  --magnitude mag_e1.nii.gz mag_e2.nii.gz mag_e3.nii.gz \
  --phase phase_e1.nii.gz phase_e2.nii.gz phase_e3.nii.gz \
  --metadata mag_e1.json mag_e2.json mag_e3.json \
  --out-prefix sub-01_run-01
```

`EchoTime` is read per file (seconds → converted to ms internally); `TotalReadoutTime` and `PhaseEncodingDirection` are taken from the first sidecar.

Or by passing acquisition parameters directly:

```bash
wk-medic \
  --magnitude mag_e1.nii.gz mag_e2.nii.gz mag_e3.nii.gz \
  --phase phase_e1.nii.gz phase_e2.nii.gz phase_e3.nii.gz \
  --TEs 14.2 38.93 63.66 \
  --total-readout-time 0.0501 \
  --phase-encoding-direction j- \
  --out-prefix sub-01_run-01
```

`--TEs` is in **milliseconds**, `--total-readout-time` in **seconds**, and `--phase-encoding-direction` is one of `i, j, k, i-, j-, k-, x, y, z, x-, y-, z-`.

Run any `wk-*` CLI with `--help` for the full option list.

`-n/--n-cpus` (`n_cpus` in Python) is the most CPUs a command uses, for everything it does. The default is 4 for `wk-medic`, `wk-unwrap-phase` and `wk-compute-fieldmap`, and all available CPUs for the others. `wk-convert-affine` does not have the option. To limit functions without that argument, use `with warpkit.concurrency.cpu_limit(4): ...`.

`wk-medic` first decompresses `.nii.gz` inputs to temporary files (set `TMPDIR` to choose where). `--no-decompress` (`decompress=False` in Python) reads them as they are instead: it takes no disk space but is slower. The results are the same. `wk-unwrap-phase` and `wk-compute-fieldmap` always read them as they are.

`wk-medic`, `wk-unwrap-phase` and `wk-compute-fieldmap` write `.nii` files. With `-z/--compress` they write `.nii.gz`.

Each command shows one line per processing stage. `--verbose` adds a message for each frame. From Python, the messages go to the `warpkit` logger of the `logging` module, and only warnings are printed unless you set up logging, for example with `warpkit.utilities.setup_logging()`.

#### Common follow-on workflows

Apply a MEDIC displacement-map series to the BOLD it was derived from
(per-frame distortion correction):

```bash
wk-apply-warp \
  --input bold.nii.gz \
  --transform sub-01_run-01_displacementmaps.nii \
  --transform-type map \
  --phase-encoding-axis j \
  --output bold_corrected.nii.gz
```

Give all echoes to `--input`, and as many `--output` paths, to resample them
through the same maps in one command. That is faster than one command per echo.

The default interpolation is `lanczos`. `--interpolation linear` or `cubic` is
faster and keeps less detail; use `--interpolation nearest` for label images and
masks.

Combine MEDIC with motion correction, coregistration and a template warp, so the
BOLD is interpolated only once:

```bash
wk-apply-warp \
  --input bold.nii.gz \
  --step map sub-01_run-01_displacementmaps.nii axis=j \
  --step affine motion.aff12.1D format=afni \
  --step affine epi2anat.mat format=fsl ref=T1w.nii.gz \
  --step field T1w_to_MNI_warp.nii.gz format=ants \
  --reference MNI_2mm.nii.gz \
  --output bold_mni.nii.gz
```

- **Order**: list the steps in the order the data goes through them, from input to
  output. The command prints the order it uses.
- **Where MEDIC goes**: MEDIC's maps fit the data they were computed from. For maps
  computed from the raw echoes, MEDIC comes first, and motion should be estimated
  from the corrected BOLD. If the echoes were motion corrected or gradient unwarped
  before MEDIC, list that step before it.
- **Affines**: AFNI `.aff12.1D`, FSL (a FLIRT `.mat` or an `mcflirt -mats` folder)
  and ANTs `.mat` or `.txt` files can be mixed. `ref=` is the image an affine leads
  to; motion correction, with one affine per frame, does not need it. Add
  `invert=true` to apply an affine backwards.
- **Frames**: each step has one transform, or one for every input frame.
- **FSL warps**: a field must hold relative displacements in mm. Absolute warps and
  FNIRT coefficient files are not supported, and warpkit does not detect them.

Convert MEDIC's per-frame displacement maps into per-frame ANTs-format
displacement fields:

```bash
wk-convert-warp \
  --input sub-01_run-01_displacementmaps.nii \
  --from map --to field --axis j --to-format ants \
  --output field_{0..14}.nii.gz
```

Convert a warp between two grids, such as T1w to MNI, for another tool. `--source`
is the image the warp is applied to. It is needed whenever that image is on another
grid than the warp and either format is `fsl` or `afni`:

```bash
wk-convert-warp \
  --input T1w_to_MNI_ants.nii.gz --from field \
  --from-format ants --to-format fsl \
  --source T1w.nii.gz \
  --output T1w_to_MNI_fsl.nii.gz
```

Convert affines between AFNI, FSL and ANTs. `--source` is the image that was
registered and `--reference` the one it was registered to:

```bash
# one affine, for antsApplyTransforms
wk-convert-affine \
  --input epi2anat.mat --from-format fsl \
  --output epi2anat.txt --to-format ants \
  --source epi.nii.gz --reference T1w.nii.gz

# motion correction, one affine per frame: AFNI to a folder of FSL matrices
wk-convert-affine \
  --input motion.aff12.1D --from-format afni \
  --output motion.mat --to-format fsl \
  --source bold.nii.gz
```

Add `--invert` to save the inverse. From Python, use `warpkit.api.convert_affine`, or
`read_affines` and `write_affines` in `warpkit.transforms` for the matrices.

Compute the per-frame Jacobian determinant (volume-change map) of those
displacement maps:

```bash
wk-compute-jacobian \
  --input sub-01_run-01_displacementmaps.nii \
  --from map --axis j \
  --output sub-01_run-01_jacobian.nii
```

Convert MEDIC's mm displacement maps to a Hz B0 field map (or back —
this CLI handles either direction, with maps or fields on the mm side).
`--flip-sign` is for the `_displacementmaps` and `_fieldmaps` of `wk-medic`, whose
displacement maps are inverted. Leave it out for `_fieldmaps_native`, or for maps that
have the sign of the distortion itself:

```bash
wk-convert-fieldmap \
  --input sub-01_run-01_displacementmaps.nii \
  --from map --to fieldmap \
  --total-readout-time 0.0501 \
  --phase-encoding-direction j- \
  --flip-sign \
  --output sub-01_run-01_fieldmap.nii
```

## Citation

If you use warpkit, please cite:

> Van AN, Montez DF, Laumann TO, Cho PN, Suljic V, Madison T, et al.
> Frame-wise multi-echo distortion correction for superior functional MRI.
> *Imaging Neuroscience* 2026; 4 IMAG.a.1262.
> doi: <https://doi.org/10.1162/IMAG.a.1262>

## Authors

Vahdeta Suljic &lt;suljic@wustl.edu&gt;, Andrew Van &lt;vanandrew77@gmail.com&gt;
