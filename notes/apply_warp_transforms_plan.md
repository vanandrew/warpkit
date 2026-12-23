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
  --step map medic_displacementmaps.nii axis=j \
  --step affine motion.aff12.1D format=afni \
  --step affine epi2anat.mat format=fsl ref=T1w.nii.gz \
  --step field T1_to_MNI_warp.nii.gz format=ants \
  --reference MNI_2mm.nii.gz --output bold_mni.nii.gz
```

- One ordered list, with MEDIC's map a step like any other. An earlier version of
  this plan had `--then`, which could only add transforms after `--transform`.
- Steps are in processing order, input to output. AFNI (`-nwarp`) and ANTs (`-t`)
  list transforms the other way round, so the resolved chain is printed.
- A step has one transform or one per input frame; anything else is an error.
- `invert=true` works for affines (like `cat_matvec -I`), not for fields.
- `--transform` still gives a single map or field. Using it with `--step` is an
  error.
- Python: a new optional `steps=` keyword on `apply_warp`, taking `TransformStep`s.
  sdcflows and nipype mirror this signature, and calls without it are unchanged.

For output point `x`, a chain "MEDIC, motion, template" samples the input at
`y + d_t(y)` with `y = A_t(T(x))`.

A transform belongs before MEDIC only if the maps were computed from data that had
already been through it. Maps from the raw echoes are defined on the undistorted
frame before motion correction, so MEDIC comes first and motion should be estimated
on MEDIC-corrected data. The files do not say which applies.

### Grids

- FSL and AFNI transforms are only defined relative to two grids, so the chain keeps
  track of the grid each step starts from: the input's, then a field's own or an
  affine's `ref=`.
- One affine per frame is taken as motion correction, which leaves the grid as it
  is. A single AFNI or FSL affine needs `ref=`. A single ANTs affine needs it only
  if an AFNI or FSL step follows.
- A **field** in FSL or AFNI format is a difference of two positions, each in its own
  image's coordinates. For a T1w-to-template warp, treating it as a plain
  displacement was about 25 voxels off in FSL, and in AFNI if a grid is oblique.
- The output grid defaults to the input's only if the steps end there.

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
  pipelines write them. `antsApplyTransforms` would chain them, so `--step`
  compares the count with the number of frames.
- Refused: `.h5` composites, ITK `CompositeTransform`, `antsMotionCorr`'s
  `MOCOparams.csv` (it does not record the rotation centre), and FSL matrices for
  an image whose sform and qform disagree about left and right.
- `mcflirt -mats` output is FLIRT matrices, checked against a real run.
- `read_affines` always needs both images for AFNI and FSL.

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
   which does not change. Steps on the output side that are the same for every
   frame are combined once. Then `--step`, the stub and docs.

## Testing

- Compare sampled coordinates, not images: the tools interpolate differently.
- Record the tools' results so CI does not need them; run live where installed.
- Full chains against per-volume `3dNwarpApply`, `antsApplyTransforms` and
  `applywarp`, away from the grid edges, where the tools extrapolate differently.
- `convertwarp` cannot be the FSL reference: over part of the test grids it leaves
  out the shift of `--warp1`, where two `applywarp` calls, AFNI and ANTs agree.
- `3dNwarpApply` first resamples the chain onto the warp's own grid. With real MEDIC
  maps that moves a few points by up to 0.4 voxel (median 0.001); doing the same in
  warpkit brings the difference to 0.0005.
- Exact checks: identity steps, a matrix with its inverse, whole-voxel shifts,
  independence from thread count.
- A distinct transform per frame, so an off-by-one in frame matching fails.
- Bad input: wrong row counts, missing `ref=`, unsupported ITK types, malformed
  files.
- Flat memory as frames increase, and one real multi-echo run with real motion
  estimates.

## Not included

Changes to AFNI, inverting nonlinear fields, Jacobian intensity
correction.
