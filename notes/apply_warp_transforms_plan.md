# Combining MEDIC warps with other transforms in `wk-apply-warp`

Goal: resample once through MEDIC's per-frame displacement, per-frame motion
affines, a coregistration affine and an optional template warp, with affines
read from AFNI, FSL or ANTs files.

Motivation: [AFNI thread 9444](https://discuss.afni.nimh.nih.gov/t/workaround-feature-request-for-applying-per-tr-nonlinear-warp-series-with-3dnwarpapply/9444).
`3dNwarpApply` takes time-varying affines but only static nonlinear warps, and
`wk-apply-warp` takes per-frame warps but no affines. The poster also found the
applier slow (it was about 10x slower in 1.5.0 than in 2.0.0) and has runs of
more than 10,000 frames.

## Interface

```bash
wk-apply-warp \
  --input bold.nii.gz \
  --transform medic_displacementmaps.nii --transform-type map --phase-encoding-axis j \
  --then affine motion.aff12.1D format=afni \
  --then affine epi2anat.mat format=fsl ref=T1w.nii.gz \
  --then field T1_to_MNI_warp.nii.gz format=ants \
  --reference MNI_2mm.nii.gz --output bold_mni.nii.gz
```

- `--then` steps are in processing order, input to output. AFNI (`-nwarp`) and
  ANTs (`-t`) list transforms the other way round, so print the resolved chain.
- A step has one transform or one per input frame; anything else is an error.
- `invert=true` works for affines (like `cat_matvec -I`), not for fields.
- Python: a new optional `then=` keyword on `apply_warp`. Calls without it keep
  the same voxel values (sdcflows and nipype mirror this signature).

For output point `x`, a chain "MEDIC, motion, template" samples the input at
`y + d_t(y)` with `y = A_t(T(x))`. MEDIC's map is defined on the undistorted
frame, before motion correction, so motion should be estimated on
MEDIC-corrected data.

## Affine conventions

Checked against AFNI 26.1.02, FLIRT and antsApplyTransforms on RAS, LAS, LPS
and 20-degree oblique grids, by resampling images of voxel coordinates.
Internal form: 4x4, output point to input point, LPS mm.

| Tool | Files | Maps | Extra input |
| --- | --- | --- | --- |
| AFNI | `.aff12.1D` (rows), 3x4 `.1D` | base to source, DICOM (LPS) mm, **ignoring obliquity** | `ref=` if a grid is oblique |
| FSL | FLIRT `.mat`, folder of `MAT_####` | input to reference, FSL scaled-voxel mm (x flipped if det > 0) | `ref=` always |
| ANTs/ITK | `.mat`, `.txt`, multi-transform `.txt` | fixed to moving, LPS mm, about a stored centre | none |

- AFNI matrices are in the "plumb" frame: nearest cardinal axes, same origin.
  Reading one as scanner coordinates was up to 40 voxels off at 20 degrees.
  "Nearest" follows the NIfTI library's rule; nibabel's differs near 45 degrees.
- `antsRegistration` writes `Euler3DTransform` and `Similarity3DTransform` when it
  keeps its stages apart, so those are read as well as plain affines.
- A text file with several ITK transforms is read as one per frame, as fMRI
  pipelines write them. `antsApplyTransforms` would chain them, so `--then` must
  compare the count with the number of frames.
- Refused: `.h5` composites, ITK `CompositeTransform`, `antsMotionCorr`'s
  `MOCOparams.csv` (it does not record the rotation centre), and FSL matrices for
  an image whose sform and qform disagree about left and right.
- `mcflirt -mats` output is FLIRT matrices, checked against a real run.
- `read_affines` always needs both images for AFNI and FSL. `--then` knows the
  moving grid only while each step says what grid it leads to, so an ANTs affine
  followed by an AFNI or FSL one needs `ref=` as well.

## PRs

Stacked: each branch is based on the one before it, and each PR targets that
branch.

1. **Field conventions.** Make map-to-field and format conversions right on every
   grid, checked against the tools. ITK/ANTs fields were wrong on oblique grids;
   FSL fields were wrong for any storage other than RAS or LAS (backwards for
   LPS and LPI); fields from integer scanner data were saved as scaled integers,
   which ANTs misreads. Also fix the README examples, which omit required
   options.
2. **Interpolation modes.** `--interpolation` / `interpolation=` with `nearest`
   (labels and masks), `linear`, `cubic` (B-spline) and `lanczos` (still the
   default, bit for bit). `resample` picks the interpolator once per call, not
   per voxel. Applies to the image only; displacement fields stay linearly
   interpolated.
3. **Streaming.** Write frames as they finish and stop caching every converted
   field. Before this, 10,000 frames at 110x110x72 needed about 70 GB, and each
   frame of a compressed or scaled map series read the whole series again.
   Interpolated images must then be saved as float32: a scale factor needs the
   whole series, and today the output takes the reference's data type, so an
   8-bit mask as `--reference` leaves BOLD with 256 levels.
4. **Affine readers.** `read_affines` in `python/warpkit/transforms.py`; SciPy
   reads ANTs `.mat`, so no new dependency.
5. **Combining.** A Rust `compose_transforms` kernel builds one displacement
   field per frame on the output grid and hands it to the existing `resample`,
   which does not change. Then `--then`, the stub and docs.

## Testing

- Compare sampled coordinates, not images: the tools interpolate differently.
- Record the tools' results so CI does not need them; run live where installed.
- Full chains against per-volume `3dNwarpApply`, `antsApplyTransforms` and
  `applywarp`, away from the grid edges, where the tools extrapolate differently.
- Exact checks: identity steps, a matrix with its inverse, whole-voxel shifts,
  independence from thread count.
- A distinct transform per frame, so an off-by-one in frame matching fails.
- Bad input: wrong row counts, missing `ref=`, unsupported ITK types, malformed
  files.
- Flat memory as frames increase, and one real multi-echo run with real motion
  estimates.

## Not included

Changes to AFNI, inverting nonlinear `--then` fields, Jacobian intensity
correction.
