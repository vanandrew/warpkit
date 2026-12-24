//! Warp kernels: displacement-field inversion, resampling through a
//! displacement field, Jacobian determinant and Hausdorff distance.
//!
//! These implement the algorithms of the ITK 5.4 filters
//! (ModifiedInvertDisplacementFieldImageFilter / ComposeDisplacementFieldsImageFilter,
//! WarpImageFilter with a Lanczos WindowedSincInterpolateImageFunction,
//! DisplacementFieldJacobianDeterminantFilter, HausdorffDistanceImageFilter).
//! Each follows the corresponding ITK algorithm step for step, including its
//! boundary handling, with three exceptions. Two change the rounding: the Lanczos
//! interpolation sums the same terms in another order, and a displacement map
//! along one voxel axis is inverted line by line. The third is when an inversion
//! stops (see [`Convergence`]). All are checked against outputs recorded from the
//! ITK build (tests/test_itk_reference.py).
//!
//! Conventions: every image is a Fortran-ordered buffer whose first three
//! axes are voxel indices (i, j, k); a vector field has a trailing axis of 3
//! components, so component c of voxel v is at `v + c * num_voxels`. Grid
//! geometry (origin, direction, spacing) maps indices to LPS physical space
//! (see geometry.rs), and displacement vectors are in that physical space, in
//! mm.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Error, Result};
use crate::geometry::{Grid, Index3, Mat3, Vec3, det3_rows, floor_index, inverse, mul};
use crate::parallel::{SharedMut, parallel_for};

/// A read-only 3-component vector field stored component-major.
#[derive(Clone, Copy)]
pub struct VectorField<'a> {
    pub data: &'a [f64],
    pub grid: &'a Grid,
}

impl VectorField<'_> {
    #[inline]
    fn at(&self, offset: usize) -> Vec3 {
        let n = self.grid.num_voxels();
        [
            self.data[offset],
            self.data[offset + n],
            self.data[offset + 2 * n],
        ]
    }

    /// Whether the voxels of `grid` are voxels of this field with the same index:
    /// the two share a geometry (within ITK's default 1e-6 tolerances) and the
    /// field is at least as large.
    fn covers(&self, grid: &Grid) -> bool {
        grid.same_geometry(self.grid, 1e-6 * grid.spacing[0].abs(), 1e-6)
            && (0..3).all(|d| grid.size[d] <= self.grid.size[d])
    }
}

/// Trilinear interpolation of a vector field at a continuous index
/// (itk::VectorLinearInterpolateImageFunction). Neighbours outside the grid
/// are clamped to its edge. The caller checks the index is inside the grid.
fn interpolate_linear(field: &VectorField, cindex: &Vec3) -> Vec3 {
    let g = field.grid;
    let mut base: Index3 = [0; 3];
    let mut distance = [0.0; 3];
    for dim in 0..3 {
        base[dim] = floor_index(cindex[dim]);
        distance[dim] = cindex[dim] - base[dim] as f64;
    }

    let mut output = [0.0; 3];
    let mut total_overlap = 0.0;
    for counter in 0..8u32 {
        let mut overlap = 1.0;
        let mut upper = counter;
        let mut neighbor: Index3 = [0; 3];
        for dim in 0..3 {
            if upper & 1 != 0 {
                neighbor[dim] = (base[dim] + 1).min(g.size[dim] - 1);
                overlap *= distance[dim];
            } else {
                neighbor[dim] = base[dim].max(0);
                overlap *= 1.0 - distance[dim];
            }
            upper >>= 1;
        }
        if overlap != 0.0 {
            let value = field.at(g.offset_of(&neighbor));
            for k in 0..3 {
                output[k] += overlap * value[k];
            }
            total_overlap += overlap;
        }
        if total_overlap == 1.0 {
            break;
        }
    }
    output
}

/// Trilinear interpolation of a displacement field at a physical point, as
/// itk::WarpImageFilter samples a field that is not on the output grid.
/// Points beyond the field take the value at its nearest edge.
fn displacement_at_point(field: &VectorField, point: &Vec3) -> Vec3 {
    let g = field.grid;
    let cindex = g.point_to_continuous_index(point);
    let mut base: Index3 = [0; 3];
    let mut distance = [0.0; 3];
    for dim in 0..3 {
        base[dim] = floor_index(cindex[dim]);
        let end = g.size[dim] - 1;
        if base[dim] >= 0 {
            if base[dim] < end {
                distance[dim] = cindex[dim] - base[dim] as f64;
            } else {
                base[dim] = end;
                distance[dim] = 0.0;
            }
        } else {
            base[dim] = 0;
            distance[dim] = 0.0;
        }
    }

    let mut output = [0.0; 3];
    let mut total_overlap = 0.0;
    for counter in 0..8u32 {
        let mut overlap = 1.0;
        let mut upper = counter;
        let mut neighbor: Index3 = [0; 3];
        for dim in 0..3 {
            if upper & 1 != 0 {
                neighbor[dim] = base[dim] + 1;
                overlap *= distance[dim];
            } else {
                neighbor[dim] = base[dim];
                overlap *= 1.0 - distance[dim];
            }
            upper >>= 1;
        }
        // A neighbour past the edge only arises with zero overlap.
        if overlap != 0.0 {
            let value = field.at(g.offset_of(&neighbor));
            for k in 0..3 {
                output[k] += overlap * value[k];
            }
            total_overlap += overlap;
        }
        if total_overlap == 1.0 {
            break;
        }
    }
    output
}

/// Compose two displacement fields on the same grid
/// (itk::ComposeDisplacementFieldsImageFilter): out(x) = w(x) + d(x + w(x)),
/// with d taken as zero where x + w(x) leaves the grid.
///
/// `displacement` is d, the field sampled at the warped point; `warping` is
/// w, the field applied first; `out` receives the composed field.
fn compose_fields(displacement: &VectorField, warping: &VectorField, out: &mut [f64]) {
    let g = warping.grid;
    let n = g.num_voxels();
    let out = SharedMut::new(out);
    parallel_for(n, |begin, end| {
        for v in begin..end {
            let point1 = g.index_to_point(&g.index_of(v));
            let warp = warping.at(v);
            let mut point2 = [0.0; 3];
            for d in 0..3 {
                point2[d] = point1[d] + warp[d];
            }
            let mut disp = [0.0; 3];
            let cindex = displacement.grid.point_to_continuous_index(&point2);
            if displacement.grid.is_inside(&cindex) {
                disp = interpolate_linear(displacement, &cindex);
            }
            let mut point3 = [0.0; 3];
            for d in 0..3 {
                point3[d] = point2[d] + disp[d];
            }
            for d in 0..3 {
                // SAFETY: voxel v belongs to this chunk only.
                unsafe { out.set(v + d * n, point3[d] - point1[d]) };
            }
        }
    });
}

/// Format a double like C's `%g`, with 6 significant digits.
fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    const PRECISION: i32 = 6;
    let sci = format!("{:.*e}", (PRECISION - 1) as usize, x);
    let (mantissa, exponent) = sci.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent value");
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if !(-4..PRECISION).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", trim(mantissa), sign, exponent.abs())
    } else {
        let decimals = (PRECISION - 1 - exponent).max(0) as usize;
        trim(&format!("{:.*}", decimals, x))
    }
}

/// Takes the messages of a kernel, one line at a time. None for no messages.
pub type Log<'a> = Option<&'a (dyn Fn(&str) + Sync)>;

/// How near a limit, in voxels, a value may be before rounding could put it on
/// either side. Far above the rounding errors of an inversion that converges.
const CLOSE_CALL: f64 = 1e-9;

/// When an inversion stops: after `iterations` steps, or once the largest
/// voxel-scaled residual is <= 0.01.
///
/// The mean residual does not count: most of a volume is background without any,
/// so the mean can be tiny while voxels in the head are far off.
struct Convergence<'a> {
    iterations: usize,
    log: Log<'a>,
    /// steps begun so far
    iteration: usize,
    max_error: f64,
    mean_error: f64,
}

impl<'a> Convergence<'a> {
    const MAX_ERROR_TOLERANCE: f64 = 0.01;

    fn new(iterations: usize, log: Log<'a>) -> Self {
        if let Some(log) = log {
            log(&format!("Maximum number of iterations: {iterations}"));
            log(&format!(
                "Max error tolerance threshold: {}",
                fmt_g(Self::MAX_ERROR_TOLERANCE)
            ));
        }
        Convergence {
            iterations,
            log,
            iteration: 0,
            max_error: f64::MAX,
            mean_error: f64::MAX,
        }
    }

    /// Whether to take another step. A NaN mean ends the inversion.
    fn begin_step(&mut self) -> bool {
        let continuing = self.iteration < self.iterations
            && self.max_error > Self::MAX_ERROR_TOLERANCE
            && !self.mean_error.is_nan();
        if continuing {
            if let Some(log) = self.log {
                log(&format!(
                    "Iteration {}: mean error norm = {}, max error norm = {}",
                    self.iteration,
                    fmt_g(self.mean_error),
                    fmt_g(self.max_error)
                ));
            }
            self.iteration += 1;
        }
        continuing
    }

    /// Whether the error is so close to its tolerance that rounding decides if the
    /// inversion goes on.
    fn is_close_call(&self) -> bool {
        (self.max_error - Self::MAX_ERROR_TOLERANCE).abs() < CLOSE_CALL
    }

    /// Record the residual of the current estimate, given as the sum and the
    /// largest value in each slab, and return the step's damping factor.
    fn measured(&mut self, slabs: &[(f64, f64)], num_voxels: usize) -> f64 {
        self.mean_error = 0.0;
        self.max_error = 0.0;
        // in slab order, so the sum does not depend on thread scheduling
        for &(sum, max) in slabs {
            self.mean_error += sum;
            if self.max_error < max {
                self.max_error = max;
            }
        }
        self.mean_error /= num_voxels as f64;
        if self.iteration == 1 { 0.75 } else { 0.5 }
    }
}

/// What scales a residual along each physical axis to voxels: one over the voxel
/// size along the voxel axis nearest to it.
fn voxels_per_mm(grid: &Grid) -> Vec3 {
    grid.direction.map(|cosines| {
        let mut nearest = 0;
        for d in 1..3 {
            if cosines[d].abs() > cosines[nearest].abs() {
                nearest = d;
            }
        }
        1.0 / grid.spacing[nearest]
    })
}

/// Iteratively invert a displacement field (the fixed-point scheme of
/// itk::InvertDisplacementFieldImageFilter, as modified for warpkit).
///
/// Each iteration composes the field with the current inverse estimate and
/// steps the estimate against the residual, damped by epsilon and capped at
/// epsilon times the largest residual, until [`Convergence`] stops it. The
/// inverse is pinned to zero on the outer face of the grid.
///
/// `field` is the forward field and `inverse` the output, both
/// component-major with `3 * grid.num_voxels()` values.
pub fn invert_field(field: &[f64], grid: &Grid, iterations: usize, log: Log, inverse: &mut [f64]) {
    let n = grid.num_voxels();
    inverse.fill(0.0);
    if n == 0 {
        return;
    }
    let mut composed = vec![0.0; 3 * n];
    let mut scaled_norm = vec![0.0; n];

    // ITK takes the voxel sizes in the order of the physical axes, and its steps
    // depend on that. On a grid whose axes are swapped these are not voxels, which
    // the error that ends the inversion is in.
    let inverse_spacing = grid.spacing.map(|size| 1.0 / size);
    let to_voxels = Some(voxels_per_mm(grid)).filter(|scale| *scale != inverse_spacing);

    let forward = VectorField { data: field, grid };

    let num_slabs = grid.size[2] as usize;
    let slab_size = n / num_slabs;
    // sum and largest value of the residual norm in each slab
    let mut slabs = vec![(0.0, 0.0); num_slabs];
    // largest residual in voxels in each slab, if that is not the same
    let mut slab_errors = vec![0.0; num_slabs];

    let mut convergence = Convergence::new(iterations, log);
    while convergence.begin_step() {
        // residual of the current estimate: composed = estimate o forward
        let estimate = VectorField {
            data: inverse,
            grid,
        };
        compose_fields(&forward, &estimate, &mut composed);

        // voxel-scaled residual norm; negate the residual into the update
        {
            let composed = SharedMut::new(&mut composed);
            let scaled_norm = SharedMut::new(&mut scaled_norm);
            let slabs = SharedMut::new(&mut slabs);
            let slab_errors = SharedMut::new(&mut slab_errors);
            parallel_for(num_slabs, |begin, end| {
                for s in begin..end {
                    let mut local_sum = 0.0;
                    let mut local_max = 0.0;
                    let mut local_error = 0.0;
                    for v in s * slab_size..(s + 1) * slab_size {
                        let mut norm = 0.0;
                        for d in 0..3 {
                            // SAFETY: voxel v and slab s belong to this chunk only.
                            let scaled = unsafe { composed.get(v + d * n) } * inverse_spacing[d];
                            let squared = scaled * scaled;
                            norm += squared;
                        }
                        let norm = f64::sqrt(norm);
                        local_sum += norm;
                        if local_max < norm {
                            local_max = norm;
                        }
                        if let Some(scale) = &to_voxels {
                            let mut squares = 0.0;
                            for d in 0..3 {
                                // SAFETY: as above.
                                let scaled = unsafe { composed.get(v + d * n) } * scale[d];
                                squares += scaled * scaled;
                            }
                            local_error = f64::max(local_error, squares.sqrt());
                        }
                        unsafe { scaled_norm.set(v, norm) };
                        for d in 0..3 {
                            unsafe { composed.set(v + d * n, -composed.get(v + d * n)) };
                        }
                    }
                    unsafe { slabs.set(s, (local_sum, local_max)) };
                    unsafe { slab_errors.set(s, local_error) };
                }
            });
        }
        let epsilon = convergence.measured(&slabs, n);
        let max_error = convergence.max_error;
        if to_voxels.is_some() {
            convergence.max_error = slab_errors.iter().copied().fold(0.0, f64::max);
        }

        // step the estimate
        let composed = &composed;
        let scaled_norm = &scaled_norm;
        let inverse = SharedMut::new(inverse);
        parallel_for(n, |begin, end| {
            for v in begin..end {
                let mut update = [composed[v], composed[v + n], composed[v + 2 * n]];
                let norm = scaled_norm[v];
                if norm > epsilon * max_error {
                    let scale = epsilon * max_error / norm;
                    for u in &mut update {
                        *u *= scale;
                    }
                }
                let index = grid.index_of(v);
                let on_boundary = (0..3).any(|d| index[d] == 0 || index[d] == grid.size[d] - 1);
                for d in 0..3 {
                    let step = update[d] * epsilon;
                    // SAFETY: voxel v belongs to this chunk only.
                    unsafe {
                        let next = inverse.get(v + d * n) + step;
                        inverse.set(v + d * n, if on_boundary { 0.0 } else { next });
                    }
                }
            }
        });
    }
}

/// The voxel axis that a displacement along physical axis `axis` moves points
/// along, and the voxels it moves them by per mm. None if it moves them along
/// more than one.
fn voxel_axis_of(grid: &Grid, axis: usize) -> Option<(usize, f64)> {
    let mut moved = (0..3)
        .map(|d| (d, grid.physical_to_index[d][axis]))
        .filter(|&(_, voxels_per_mm)| voxels_per_mm != 0.0);
    match (moved.next(), moved.next()) {
        (Some(only), None) => Some(only),
        _ => None,
    }
}

/// [`invert_field`] for a field with one nonzero component, `map`, which moves
/// points along voxel axis `along` by `voxels_per_mm`. Returns that component of
/// the inverse.
///
/// The other components stay zero throughout, so each line of voxels is
/// interpolated on its own, between two neighbours. `inverse_spacing` scales the
/// residual, as it does in `invert_field`.
///
/// This rounds differently from `invert_field`, which matters where a tiny
/// difference has a large effect: whether a point is still inside the grid, and
/// whether to take another step. Returns None if one of these was a close call.
fn invert_along_axis(
    map: &[f64],
    grid: &Grid,
    (along, voxels_per_mm): (usize, f64),
    inverse_spacing: f64,
    iterations: usize,
    log: Log,
) -> Option<Vec<f64>> {
    let n = grid.num_voxels();
    let mut inverse = vec![0.0; n];
    if n == 0 {
        return Some(inverse);
    }
    let [nx, ny, nz] = grid.size.map(|s| s as usize);
    let slab_size = nx * ny;
    let stride = [1, nx, slab_size][along];
    let last = grid.size[along] - 1;
    let end = last as f64 + 0.5;
    let center = last as f64 / 2.0;
    let half_length = center + 0.5;
    // position along the axis of the first voxel in row (j, k), and its change
    // from one voxel of the row to the next
    let row_position = |j: usize, k: usize| match along {
        0 => (0, 1),
        1 => (j, 0),
        _ => (k, 0),
    };

    let mut residual = vec![0.0; n];
    let mut slabs = vec![(0.0, 0.0); nz];
    let close_call = AtomicBool::new(false);
    let mut convergence = Convergence::new(iterations, log);
    while convergence.begin_step() {
        // residual(x) = w(x) + map(x + w(x)), for the current estimate w, with
        // map taken as zero where x + w(x) leaves the grid
        {
            let inverse = &inverse;
            let residual = SharedMut::new(&mut residual);
            let slabs = SharedMut::new(&mut slabs);
            parallel_for(nz, |begin, stop| {
                for k in begin..stop {
                    // SAFETY: slab k belongs to this chunk only.
                    let residual = unsafe { residual.slice_mut(k * slab_size, slab_size) };
                    let mut sum = 0.0;
                    let mut max = 0.0;
                    let mut close = false;
                    for j in 0..ny {
                        let (start, change) = row_position(j, k);
                        let row = nx * (j + ny * k);
                        let warps = &inverse[row..row + nx];
                        let residuals = &mut residual[nx * j..nx * (j + 1)];
                        for (i, (&warp, residual)) in warps.iter().zip(residuals).enumerate() {
                            let position = start + change * i;
                            let target = position as f64 + warp * voxels_per_mm;
                            close |= ((target - center).abs() - half_length).abs() < CLOSE_CALL;
                            let mut moved = warp;
                            if target >= -0.5 && target < end {
                                let base = target.floor();
                                let distance = target - base;
                                let base = base as isize;
                                let line = row + i - position * stride;
                                let lower = map[line + base.max(0) as usize * stride];
                                let upper = map[line + (base + 1).min(last) as usize * stride];
                                moved += (1.0 - distance) * lower + distance * upper;
                            }
                            let norm = (moved * inverse_spacing).abs();
                            sum += norm;
                            if max < norm {
                                max = norm;
                            }
                            *residual = moved;
                        }
                    }
                    // SAFETY: as above.
                    unsafe { slabs.set(k, (sum, max)) };
                    if close {
                        close_call.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
        let epsilon = convergence.measured(&slabs, n);
        if close_call.load(Ordering::Relaxed) || convergence.is_close_call() {
            return None;
        }
        let largest = epsilon * convergence.max_error;

        // step the estimate, which stays zero on the outer face of the grid
        let residual = &residual;
        let inverse = SharedMut::new(&mut inverse);
        parallel_for(nz, |begin, stop| {
            for k in begin.max(1)..stop.min(nz - 1) {
                let slab = k * slab_size;
                // SAFETY: slab k belongs to this chunk only.
                let inverse = unsafe { inverse.slice_mut(slab, slab_size) };
                let residual = &residual[slab..slab + slab_size];
                for j in 1..ny - 1 {
                    let row = nx * j + 1..(nx * (j + 1) - 1).max(nx * j + 1);
                    for (warp, r) in inverse[row.clone()].iter_mut().zip(&residual[row]) {
                        let mut update = -r;
                        let norm = (update * inverse_spacing).abs();
                        if norm > largest {
                            update *= largest / norm;
                        }
                        *warp += update * epsilon;
                    }
                }
            }
        });
    }
    Some(inverse)
}

/// How [`resample`] interpolates the image. Displacement fields are always
/// interpolated linearly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    /// Value of the nearest voxel; for label images and masks.
    Nearest,
    /// Trilinear.
    Linear,
    /// Interpolating cubic B-spline.
    Cubic,
    /// Lanczos-windowed sinc, radius 5.
    Lanczos,
}

impl Interpolation {
    pub fn from_name(name: &str) -> Result<Interpolation> {
        match name {
            "nearest" => Ok(Interpolation::Nearest),
            "linear" => Ok(Interpolation::Linear),
            "cubic" => Ok(Interpolation::Cubic),
            "lanczos" => Ok(Interpolation::Lanczos),
            _ => Err(Error::Value(format!(
                "interpolation must be one of nearest, linear, cubic, lanczos; got '{name}'"
            ))),
        }
    }
}

/// Value of the voxel nearest a continuous index inside the grid. Halfway
/// points go to the higher index.
fn interpolate_nearest(image: &[f64], g: &Grid, cindex: &Vec3) -> f64 {
    let mut index: Index3 = [0; 3];
    for dim in 0..3 {
        // the clamp only matters when adding 0.5 rounds up to the grid's end
        index[dim] = floor_index(cindex[dim] + 0.5).clamp(0, g.size[dim] - 1);
    }
    image[g.offset_of(&index)]
}

/// Trilinear interpolation of a scalar image at a continuous index inside the
/// grid. In the half voxel beyond the outermost centers, the edge value holds.
fn interpolate_trilinear(image: &[f64], g: &Grid, cindex: &Vec3) -> f64 {
    let mut index = [[0isize; 2]; 3];
    let mut weight = [[0.0; 2]; 3];
    for dim in 0..3 {
        let base = floor_index(cindex[dim]);
        let distance = cindex[dim] - base as f64;
        let last = g.size[dim] - 1;
        index[dim] = [base.clamp(0, last), (base + 1).clamp(0, last)];
        weight[dim] = [1.0 - distance, distance];
    }
    let mut value = 0.0;
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..2 {
                let w = weight[0][i] * weight[1][j] * weight[2][k];
                // keeps a NaN or inf out of points it has no weight at
                if w != 0.0 {
                    value += w * image[g.offset(index[0][i], index[1][j], index[2][k])];
                }
            }
        }
    }
    value
}

/// Index reflected about the centers of the outermost voxels into `[0, n)`.
/// `i` is at most a few voxels outside.
#[inline]
fn mirror(i: isize, n: isize) -> isize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let i = i.rem_euclid(period);
    if i < n { i } else { period - i }
}

/// Cubic B-spline interpolation at a continuous index, from the coefficients
/// [`spline_coefficients`] returns, with the image mirrored at its edges.
fn interpolate_cubic(coefficients: &[f64], g: &Grid, cindex: &Vec3) -> f64 {
    let mut index = [[0isize; 4]; 3];
    let mut weight = [[0.0; 4]; 3];
    for dim in 0..3 {
        let base = floor_index(cindex[dim]);
        let t = cindex[dim] - base as f64;
        let s = 1.0 - t;
        for (i, slot) in index[dim].iter_mut().enumerate() {
            *slot = mirror(base - 1 + i as isize, g.size[dim]);
        }
        weight[dim] = [
            s * s * s / 6.0,
            (4.0 - 3.0 * t * t * (2.0 - t)) / 6.0,
            (4.0 - 3.0 * s * s * (2.0 - s)) / 6.0,
            t * t * t / 6.0,
        ];
    }
    let mut value = 0.0;
    for k in 0..4 {
        let mut plane = 0.0;
        for j in 0..4 {
            let mut row = 0.0;
            for i in 0..4 {
                row += weight[0][i] * coefficients[g.offset(index[0][i], index[1][j], index[2][k])];
            }
            plane += weight[1][j] * row;
        }
        value += weight[2][k] * plane;
    }
    value
}

/// Turn `n` samples per lane into cubic B-spline coefficients, in place, with
/// mirror boundaries. Sample i of lane l is at `i * lanes + l`.
fn spline_prefilter(data: &mut [f64], n: usize, lanes: usize) {
    if n < 2 {
        return;
    }
    let pole = f64::sqrt(3.0) - 2.0;
    let gain = 6.0;
    for x in data.iter_mut() {
        *x *= gain;
    }

    // causal pass, started from the exact sum over the mirrored signal
    let mut pole_last = 1.0; // pole^(n-1)
    for _ in 1..n {
        pole_last *= pole;
    }
    let mut first: Vec<f64> = (0..lanes)
        .map(|l| data[l] + pole_last * data[(n - 1) * lanes + l])
        .collect();
    let mut power = pole;
    for i in 1..n - 1 {
        for (l, f) in first.iter_mut().enumerate() {
            *f += power * (data[i * lanes + l] + pole_last * data[(n - 1 - i) * lanes + l]);
        }
        power *= pole;
    }
    for (l, f) in first.iter().enumerate() {
        data[l] = f / (1.0 - pole_last * pole_last);
    }
    for i in 1..n {
        let (done, rest) = data.split_at_mut(i * lanes);
        let previous = &done[(i - 1) * lanes..];
        for (x, p) in rest[..lanes].iter_mut().zip(previous) {
            *x += pole * p;
        }
    }

    // anticausal pass
    for l in 0..lanes {
        let last = data[(n - 1) * lanes + l];
        let before = data[(n - 2) * lanes + l];
        data[(n - 1) * lanes + l] = pole / (pole * pole - 1.0) * (pole * before + last);
    }
    for i in (0..n - 1).rev() {
        let (head, next) = data.split_at_mut((i + 1) * lanes);
        for (x, p) in head[i * lanes..].iter_mut().zip(&next[..lanes]) {
            *x = pole * (p - *x);
        }
    }
}

/// Cubic B-spline coefficients of a scalar image: the spline they define goes
/// through every voxel's value.
fn spline_coefficients(image: &[f64], g: &Grid) -> Vec<f64> {
    let mut coefficients = image.to_vec();
    let [nx, ny, nz] = g.size.map(|s| s as usize);
    // Each axis is filtered in blocks of `lanes` neighbouring lines, so the
    // passes along y and z work on whole rows of x.
    // (length, step along the axis, lanes per block, blocks, block spacing)
    let passes = [
        (nx, 1, 1, ny * nz, nx),
        (ny, nx, nx, nz, nx * ny),
        (nz, nx * ny, nx, ny, nx),
    ];
    for (n, step, lanes, blocks, spacing) in passes {
        let shared = SharedMut::new(&mut coefficients);
        parallel_for(blocks, |begin, end| {
            let mut buffer = vec![0.0; n * lanes];
            for block in begin..end {
                let start = block * spacing;
                for i in 0..n {
                    for l in 0..lanes {
                        // SAFETY: the lines of a block belong to this chunk only.
                        buffer[i * lanes + l] = unsafe { shared.get(start + i * step + l) };
                    }
                }
                spline_prefilter(&mut buffer, n, lanes);
                for i in 0..n {
                    for l in 0..lanes {
                        // SAFETY: as above.
                        unsafe { shared.set(start + i * step + l, buffer[i * lanes + l]) };
                    }
                }
            }
        });
    }
    coefficients
}

const LANCZOS_RADIUS: isize = 5;
/// Voxels along each axis that a Lanczos-interpolated value depends on.
const LANCZOS_WINDOW: usize = 2 * LANCZOS_RADIUS as usize;

/// sin and cos of pi/5 * m for m in -5..=5, which [`lanczos_weights`] needs.
type WindowAngles = [(f64, f64); 11];

fn window_angles() -> WindowAngles {
    std::array::from_fn(|i| (PI / 5.0 * (i as f64 - 5.0)).sin_cos())
}

/// Weights sinc(x) * sinc(x / 5) of the neighbours at offsets -4..=5 from the
/// voxel below a point, for a point `distance` (in [0, 1]) above that voxel. It is
/// 1 for a point so close below the next voxel that the subtraction rounds up.
///
/// With e the distance from the nearest voxel, every x is e plus a whole number
/// m. Then sin(pi x) is sin(pi e) up to its sign, and sin(pi x / 5) follows from
/// the angle sum, so three sines and cosines give all ten weights. Measuring
/// from the nearest voxel keeps sin(pi e) accurate close to either one.
#[inline]
fn lanczos_weights(distance: f64, angles: &WindowAngles) -> [f64; LANCZOS_WINDOW] {
    let mut weight = [0.0; LANCZOS_WINDOW];
    let (e, nearest) = if distance > 0.5 {
        (distance - 1.0, 1)
    } else {
        (distance, 0)
    };
    // on the nearest voxel, or so close that x * x below would underflow
    if e.abs() < 1e-150 {
        weight[(LANCZOS_RADIUS - 1 + nearest) as usize] = 1.0;
        return weight;
    }
    let sin_e = (PI * e).sin();
    let (window_sin, window_cos) = (PI / 5.0 * e).sin_cos();
    const SCALE: f64 = 5.0 / (PI * PI);
    for (i, w) in weight.iter_mut().enumerate() {
        let m = LANCZOS_RADIUS - 1 - i as isize + nearest;
        let x = e + m as f64;
        let (sin_m, cos_m) = angles[(m + 5) as usize];
        let sine = if m & 1 == 0 { sin_e } else { -sin_e };
        *w = SCALE * sine * (window_sin * cos_m + window_cos * sin_m) / (x * x);
    }
    weight
}

/// How close, in voxels, a point must be to a voxel centre along an axis to count
/// as on it. Converting a voxel's index to a position in mm and back is off by
/// up to about 1e-13, so this is only above rounding.
const ON_VOXEL: f64 = 1e-12;

/// The voxels along one axis that a Lanczos-interpolated value depends on.
struct LanczosWindow {
    /// Index of the first voxel, inside the grid.
    start: isize,
    /// Weights of the voxels from `start`; the first `len` are used.
    weight: [f64; LANCZOS_WINDOW],
    len: usize,
}

impl LanczosWindow {
    /// The window around `position`, cut off at the ends of an axis of `size`
    /// voxels. On a voxel it is that voxel alone, as the others have no weight.
    /// `position` is inside the grid.
    #[inline]
    fn new(position: f64, size: isize, angles: &WindowAngles) -> Self {
        let nearest = floor_index(position + 0.5).clamp(0, size - 1);
        if (position - nearest as f64).abs() < ON_VOXEL {
            let mut weight = [0.0; LANCZOS_WINDOW];
            weight[0] = 1.0;
            return LanczosWindow {
                start: nearest,
                weight,
                len: 1,
            };
        }
        let base = floor_index(position);
        let first = base - (LANCZOS_RADIUS - 1);
        let mut weight = lanczos_weights(position - base as f64, angles);
        let start = first.max(0);
        let end = (first + LANCZOS_WINDOW as isize).min(size);
        if start > first {
            weight.copy_within((start - first) as usize.., 0);
        }
        LanczosWindow {
            start,
            weight,
            len: (end - start) as usize,
        }
    }

    fn weights(&self) -> &[f64] {
        &self.weight[..self.len]
    }

    /// Whether the value is that of one voxel, unchanged.
    fn is_on_voxel(&self) -> bool {
        self.len == 1 && self.weight[0] == 1.0
    }
}

/// Lanczos-windowed sinc interpolation, radius 5, of a scalar image at a
/// continuous index inside the grid. Voxels outside the image count as 0.
///
/// The weights are products of one weight per axis, so the 10 x 10 x 10
/// neighbourhood is summed over z and y first, for all ten x at once, and over
/// x last. Along an axis where the point is on a voxel there is nothing to sum: a
/// point displaced along one voxel axis takes ten voxels, not a thousand.
fn interpolate_lanczos(image: &[f64], g: &Grid, cindex: &Vec3, angles: &WindowAngles) -> f64 {
    let [x, y, z] = std::array::from_fn(|d| LanczosWindow::new(cindex[d], g.size[d], angles));
    let start = g.offset(x.start, y.start, z.start);

    // The only axis to sum along, if the point is on a voxel along the other two.
    // One voxel is not enough to tell: beside an axis of one voxel, its weight is
    // less than 1.
    let line = match [&x, &y, &z].map(LanczosWindow::is_on_voxel) {
        [_, true, true] => Some((&x, 1)),
        [true, _, true] => Some((&y, g.size[0])),
        [true, true, _] => Some((&z, g.size[0] * g.size[1])),
        _ => None,
    };
    if let Some((window, stride)) = line {
        let voxels = image[start..].iter().step_by(stride as usize);
        return window
            .weights()
            .iter()
            .zip(voxels)
            .map(|(w, v)| w * v)
            .sum();
    }

    let mut columns = [0.0; LANCZOS_WINDOW];
    for (k, weight_z) in (z.start..).zip(z.weights()) {
        let mut plane = [0.0; LANCZOS_WINDOW];
        for (j, weight_y) in (y.start..).zip(y.weights()) {
            let start = g.offset(x.start, j, k);
            let row = &image[start..start + x.len];
            // a row of known length is summed with vector instructions
            if let Ok(row) = <&[f64; LANCZOS_WINDOW]>::try_from(row) {
                for (sum, value) in plane.iter_mut().zip(row) {
                    *sum += weight_y * value;
                }
            } else {
                for (sum, value) in plane.iter_mut().zip(row) {
                    *sum += weight_y * value;
                }
            }
        }
        for (sum, value) in columns.iter_mut().zip(&plane) {
            *sum += weight_z * value;
        }
    }
    let mut value = 0.0;
    for (sum, weight_x) in columns.iter().zip(x.weights()) {
        value += weight_x * sum;
    }
    value
}

/// Squared Euclidean distance transform along one line (Felzenszwalb &
/// Huttenlocher), sample positions q * spacing; infinite f marks no site.
fn distance_transform_1d(f: &[f64], spacing: f64, out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let inf = f64::INFINITY;
    let mut k: isize = -1;
    for q in 0..n {
        if f[q] == inf {
            continue;
        }
        let xq = q as f64 * spacing;
        let mut s = -inf;
        while k >= 0 {
            let vk = v[k as usize];
            let xp = vk as f64 * spacing;
            s = ((f[q] + xq * xq) - (f[vk] + xp * xp)) / (2.0 * (xq - xp));
            if s <= z[k as usize] {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k as usize] = q;
        z[k as usize] = if k == 0 { -inf } else { s };
    }
    if k < 0 {
        out.fill(inf);
        return;
    }
    let last = k as usize;
    let mut k = 0usize;
    for q in 0..n {
        let xq = q as f64 * spacing;
        while k < last && z[k + 1] < xq {
            k += 1;
        }
        let d = xq - v[k] as f64 * spacing;
        out[q] = d * d + f[v[k]];
    }
}

/// Exact Euclidean distance (mm) from every voxel to the nearest nonzero voxel.
fn distance_map(image: &[f64], g: &Grid) -> Vec<f64> {
    let n = g.num_voxels();
    let mut d2: Vec<f64> = image
        .iter()
        .map(|&x| if x != 0.0 { 0.0 } else { f64::INFINITY })
        .collect();
    let size = [g.size[0] as usize, g.size[1] as usize, g.size[2] as usize];
    let stride = [1, size[0], size[0] * size[1]];
    for axis in 0..3 {
        let len = size[axis];
        if len == 0 {
            break;
        }
        let num_lines = n / len;
        let a1 = (axis + 1) % 3;
        let a2 = (axis + 2) % 3;
        let d2s = SharedMut::new(&mut d2);
        parallel_for(num_lines, |begin, end| {
            let mut line = vec![0.0; len];
            let mut result = vec![0.0; len];
            let mut v = vec![0usize; len];
            let mut z = vec![0.0; len];
            for l in begin..end {
                let start = (l % size[a1]) * stride[a1] + (l / size[a1]) * stride[a2];
                for q in 0..len {
                    // SAFETY: line l belongs to this chunk only, and lines
                    // along one axis are disjoint.
                    line[q] = unsafe { d2s.get(start + q * stride[axis]) };
                }
                distance_transform_1d(&line, g.spacing[axis], &mut result, &mut v, &mut z);
                for q in 0..len {
                    unsafe { d2s.set(start + q * stride[axis], result[q]) };
                }
            }
        });
    }
    for value in &mut d2 {
        *value = value.sqrt();
    }
    d2
}

/// Mean, over the nonzero voxels of `image`, of the distance to the nearest
/// nonzero voxel of the other image (`distances`).
fn directed_average_distance(image: &[f64], distances: &[f64]) -> Result<f64> {
    // Kahan-compensated, as ITK's CompensatedSummation
    let mut sum = 0.0;
    let mut compensation = 0.0;
    let mut count: usize = 0;
    for (&pixel, &distance) in image.iter().zip(distances) {
        if pixel != 0.0 {
            // std::max(distance, 0.0)
            let clamped = if distance < 0.0 { 0.0 } else { distance };
            let y = clamped - compensation;
            let t = sum + y;
            compensation = (t - sum) - y;
            sum = t;
            count += 1;
        }
    }
    if count == 0 {
        return Err(Error::Runtime(
            "pixelcount is equal to 0: an image has no nonzero voxels".into(),
        ));
    }
    Ok(sum / count as f64)
}

// ---------------------------------------------------------------------------
// Entry points. Arguments are validated by the bindings; these take buffers
// in the conventions above.
// ---------------------------------------------------------------------------

/// Invert a displacement map (a displacement along one physical axis).
pub fn invert_displacement_map(
    map: &[f64],
    grid: &Grid,
    axis: usize,
    iterations: usize,
    log: Log,
) -> Vec<f64> {
    // How far a NaN or inf spreads depends on which neighbours rounding gives a tiny
    // weight, so only the field inversion says.
    let moved = voxel_axis_of(grid, axis).filter(|_| map.iter().all(|v| v.is_finite()));
    if let Some(moved) = moved {
        let inverse_spacing = voxels_per_mm(grid)[axis];
        let inverse = invert_along_axis(map, grid, moved, inverse_spacing, iterations, log);
        if let Some(inverse) = inverse {
            return inverse;
        }
        if let Some(log) = log {
            log("A value is too close to a limit; starting again as a 3D field");
        }
    }
    let n = grid.num_voxels();
    let mut field = vec![0.0; 3 * n];
    field[axis * n..(axis + 1) * n].copy_from_slice(map);
    let mut inverse = vec![0.0; 3 * n];
    invert_field(&field, grid, iterations, log, &mut inverse);
    // A fresh vector, not truncate/drain: those keep the full 3n capacity,
    // and the returned buffer becomes the NumPy array's storage as it is.
    inverse[axis * n..(axis + 1) * n].to_vec()
}

/// Invert a displacement field.
pub fn invert_displacement_field(
    field: &[f64],
    grid: &Grid,
    iterations: usize,
    log: Log,
) -> Vec<f64> {
    let mut inverse = vec![0.0; 3 * grid.num_voxels()];
    invert_field(field, grid, iterations, log, &mut inverse);
    inverse
}

/// Jacobian determinant of a displacement field.
///
/// Central differences in physical units (one-sided, and halved, at the grid
/// edge, as ITK's zero-flux Neumann boundary gives), det(I + du/dx).
pub fn compute_jacobian_determinant(field: &[f64], grid: &Grid) -> Result<Vec<f64>> {
    let n = grid.num_voxels();
    for d in 0..3 {
        if grid.spacing[d] == 0.0 {
            return Err(Error::Value(format!(
                "Image spacing in dimension {d} is zero."
            )));
        }
    }

    // Differentiating along voxel axes gives du/di = A D S for the physical
    // gradient A = du/dx; expressing each vector in the voxel-axis frame
    // (v = D^-1 u) and dividing by spacing gives D^-1 A D, whose determinant
    // with the identity added equals det(I + A).
    let inverse_direction = inverse(&grid.direction)?;
    let mut local = vec![0.0; 3 * n];
    {
        let local = SharedMut::new(&mut local);
        parallel_for(n, |begin, end| {
            for v in begin..end {
                let (u0, u1, u2) = (field[v], field[v + n], field[v + 2 * n]);
                for r in 0..3 {
                    let value = inverse_direction[r][0] * u0
                        + inverse_direction[r][1] * u1
                        + inverse_direction[r][2] * u2;
                    // SAFETY: voxel v belongs to this chunk only.
                    unsafe { local.set(v + r * n, value) };
                }
            }
        });
    }

    let mut half_weight = [0.0; 3];
    for i in 0..3 {
        let weight = 1.0 / grid.spacing[i];
        half_weight[i] = 0.5 * weight;
    }

    let mut out = vec![0.0; n];
    {
        let local = &local;
        let out = SharedMut::new(&mut out);
        parallel_for(n, |begin, end| {
            for v in begin..end {
                let index = grid.index_of(v);
                let mut jac = [[0.0; 3]; 3];
                for i in 0..3 {
                    let mut next = index;
                    let mut prev = index;
                    next[i] = (index[i] + 1).min(grid.size[i] - 1);
                    prev[i] = (index[i] - 1).max(0);
                    let o_next = grid.offset_of(&next);
                    let o_prev = grid.offset_of(&prev);
                    for j in 0..3 {
                        jac[i][j] =
                            half_weight[i] * (local[o_next + j * n] - local[o_prev + j * n]);
                    }
                    jac[i][i] += 1.0;
                }
                // SAFETY: voxel v belongs to this chunk only.
                unsafe { out.set(v, det3_rows(&jac[0], &jac[1], &jac[2])) };
            }
        });
    }
    Ok(out)
}

/// One transform of a chain, taking a point to the point it samples.
pub enum Transform<'a> {
    /// y = matrix * x + offset
    Affine { matrix: Mat3, offset: Vec3 },
    /// y = x + u(x), with u interpolated linearly and held at its nearest edge
    /// value outside the field
    Field(VectorField<'a>),
}

/// Combine a chain of transforms into one displacement field on `output_grid`.
///
/// The transforms are applied to each output point in order, so the first is the
/// one nearest the output. The result is the total displacement u(x) = y - x, for
/// `resample`. Only displacement fields are interpolated, never the image.
pub fn compose_transforms(output_grid: &Grid, transforms: &[Transform]) -> Vec<f64> {
    let n = output_grid.num_voxels();
    // As in `resample`, a field on the output grid is read by index. That only
    // holds for the first transform: later ones are not sampled at voxel centres.
    let first_by_index = match transforms.first() {
        Some(Transform::Field(field)) => field.covers(output_grid),
        _ => false,
    };

    let mut out = vec![0.0; 3 * n];
    {
        let out = SharedMut::new(&mut out);
        parallel_for(n, |begin, end| {
            for v in begin..end {
                let index = output_grid.index_of(v);
                let start = output_grid.index_to_point(&index);
                let mut point = start;
                for (t, transform) in transforms.iter().enumerate() {
                    match transform {
                        Transform::Affine { matrix, offset } => {
                            point = mul(matrix, &point);
                            for d in 0..3 {
                                point[d] += offset[d];
                            }
                        }
                        Transform::Field(field) => {
                            let displacement = if t == 0 && first_by_index {
                                field.at(field.grid.offset_of(&index))
                            } else {
                                displacement_at_point(field, &point)
                            };
                            for d in 0..3 {
                                point[d] += displacement[d];
                            }
                        }
                    }
                }
                for d in 0..3 {
                    // SAFETY: voxel v belongs to this chunk only.
                    unsafe { out.set(v + d * n, point[d] - start[d]) };
                }
            }
        });
    }
    out
}

/// Resample an image with a displacement field.
///
/// For each output voxel at x, samples the input at x + u(x), where u is the
/// displacement field (interpolated linearly when it is not on the output
/// grid); points more than half a voxel off the input are 0. Where the input and
/// output share a grid and u(x) is zero, the input's value is returned as it is.
pub fn resample(
    image: &[f64],
    input_grid: &Grid,
    output_grid: &Grid,
    field: &VectorField,
    interpolation: Interpolation,
) -> Vec<f64> {
    // chosen here, once, so each voxel loop is compiled for its interpolator
    let g = input_grid;
    match interpolation {
        Interpolation::Nearest => resample_with(image, g, output_grid, field, |cindex| {
            interpolate_nearest(image, g, cindex)
        }),
        Interpolation::Linear => resample_with(image, g, output_grid, field, |cindex| {
            interpolate_trilinear(image, g, cindex)
        }),
        Interpolation::Cubic => {
            let coefficients = spline_coefficients(image, g);
            resample_with(image, g, output_grid, field, |cindex| {
                interpolate_cubic(&coefficients, g, cindex)
            })
        }
        Interpolation::Lanczos => {
            let angles = window_angles();
            resample_with(image, g, output_grid, field, |cindex| {
                interpolate_lanczos(image, g, cindex, &angles)
            })
        }
    }
}

/// The loop behind [`resample`]. `interpolate` gives the input's value at a
/// continuous index, and is called only for points inside the input grid.
fn resample_with<F>(
    image: &[f64],
    input_grid: &Grid,
    output_grid: &Grid,
    field: &VectorField,
    interpolate: F,
) -> Vec<f64>
where
    F: Fn(&Vec3) -> f64 + Sync,
{
    let field_grid = field.grid;
    // read by index instead of interpolating where possible
    let same_grid = field.covers(output_grid);
    // an undisplaced voxel then samples exactly itself
    let onto_itself = input_grid.is_identical(output_grid);

    let mut out = vec![0.0; output_grid.num_voxels()];
    {
        let out = SharedMut::new(&mut out);
        parallel_for(output_grid.num_voxels(), |begin, end| {
            for v in begin..end {
                let index = output_grid.index_of(v);
                let mut point = output_grid.index_to_point(&index);
                let displacement = if same_grid {
                    field.at(field_grid.offset_of(&index))
                } else {
                    displacement_at_point(field, &point)
                };
                if onto_itself && displacement == [0.0; 3] {
                    // SAFETY: voxel v belongs to this chunk only.
                    unsafe { out.set(v, image[v]) };
                    continue;
                }
                for j in 0..3 {
                    point[j] += displacement[j];
                }
                let cindex = input_grid.point_to_continuous_index(&point);
                let value = if input_grid.is_inside(&cindex) {
                    interpolate(&cindex)
                } else {
                    0.0
                };
                // SAFETY: voxel v belongs to this chunk only.
                unsafe { out.set(v, value) };
            }
        });
    }
    out
}

/// Average Hausdorff distance between the nonzero voxels of two images on the
/// same grid: the mean of the two directed average distances, in mm.
pub fn compute_hausdorff_distance(a: &[f64], grid1: &Grid, b: &[f64], grid2: &Grid) -> Result<f64> {
    if grid1.size != grid2.size || !grid1.same_geometry(grid2, 1e-6 * grid1.spacing[0], 1e-6) {
        return Err(Error::Runtime(
            "Inputs do not occupy the same physical space!".into(),
        ));
    }
    let distance_to_b = distance_map(b, grid2);
    let distance_to_a = distance_map(a, grid1);
    let ab = directed_average_distance(a, &distance_to_b)?;
    let ba = directed_average_distance(b, &distance_to_a)?;
    Ok((ab + ba) * 0.5)
}

#[cfg(test)]
mod tests {
    use super::{Grid, fmt_g};

    #[test]
    fn lanczos_weights_follow_their_definition() {
        use std::f64::consts::PI;
        let sinc = |x: f64| {
            if x == 0.0 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            }
        };
        let angles = super::window_angles();
        let below_one = 1.0 - f64::EPSILON / 2.0;
        let mut distances: Vec<f64> = (0..1000).map(|i| i as f64 / 1000.0).collect();
        distances.extend([5e-324, 1e-200, 1e-150, 1e-14, 1.0 - 1e-14, below_one, 1.0]);
        for distance in distances {
            let weights = super::lanczos_weights(distance, &angles);
            for (i, w) in weights.iter().enumerate() {
                let x = distance + 4.0 - i as f64;
                let expected = sinc(x) * sinc(x / 5.0);
                assert!(
                    (w - expected).abs() < 1e-15,
                    "{distance} {i}: {w} {expected}"
                );
            }
        }
    }

    /// A grid of 1 mm voxels and an image on it.
    fn image_on_grid(size: [isize; 3]) -> (Grid, Vec<f64>) {
        let direction = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let g = Grid::new(size, [0.0; 3], direction, [1.0; 3]).unwrap();
        let image = (0..g.num_voxels())
            .map(|v| ((v * 7919) % 1009) as f64)
            .collect();
        (g, image)
    }

    /// Lanczos interpolation as the sum over all three axes, with none skipped.
    fn lanczos_in_full(image: &[f64], g: &Grid, cindex: &[f64; 3]) -> f64 {
        let angles = super::window_angles();
        let base = cindex.map(super::floor_index);
        let weight: [_; 3] = std::array::from_fn(|d| {
            super::lanczos_weights((cindex[d] - base[d] as f64).clamp(0.0, 1.0), &angles)
        });
        let mut value = 0.0;
        for v in 0..g.num_voxels() {
            let index = g.index_of(v);
            let offset: [isize; 3] = std::array::from_fn(|d| index[d] - base[d] + 4);
            if offset.iter().all(|o| (0..10).contains(o)) {
                value += image[v]
                    * (0..3)
                        .map(|d| weight[d][offset[d] as usize])
                        .product::<f64>();
            }
        }
        value
    }

    #[test]
    fn lanczos_skips_axes_where_the_point_is_on_a_voxel() {
        use super::interpolate_lanczos;
        let angles = super::window_angles();
        let (g, mut image) = image_on_grid([13, 12, 11]);
        for axis in 0..3 {
            let last = (g.size[axis] - 1) as f64;
            for step in 0..200 {
                let along = -0.5 + (last + 0.999) * step as f64 / 199.0;
                for (other, off) in [(0.0, 0.0), (5.0, 1e-13), (5.0, -1e-13), (10.0, 3e-14)] {
                    let mut cindex = [other + off; 3];
                    cindex[axis] = along;
                    let value = interpolate_lanczos(&image, &g, &cindex, &angles);
                    let expected = lanczos_in_full(&image, &g, &cindex);
                    assert!(
                        (value - expected).abs() < 2e-9,
                        "{cindex:?}: {value} {expected}"
                    );
                }
            }
        }
        // a voxel beside the line has no weight, whatever it holds
        image[g.offset(6, 6, 5)] = f64::NAN;
        assert!(interpolate_lanczos(&image, &g, &[5.0, 6.4, 5.0], &angles).is_finite());
        assert!(interpolate_lanczos(&image, &g, &[6.0, 6.4, 5.0], &angles).is_nan());
    }

    #[test]
    fn lanczos_off_the_voxels_of_thin_images() {
        let angles = super::window_angles();
        for size in [
            [13, 12, 11],
            [13, 12, 1],
            [13, 1, 11],
            [1, 12, 11],
            [13, 1, 1],
            [1, 12, 1],
            [1, 1, 11],
            [1, 1, 1],
            [2, 12, 1],
        ] {
            let (g, image) = image_on_grid(size);
            for step in 0..500 {
                // fractions of each axis, on a voxel every now and then
                let cindex: [f64; 3] = std::array::from_fn(|d| {
                    let part = (step * [37, 61, 83][d] % 101) as f64 / 101.0;
                    let position = -0.5 + part * size[d] as f64;
                    if (step + d) % 4 == 0 {
                        position.round().max(0.0)
                    } else {
                        position
                    }
                });
                let value = super::interpolate_lanczos(&image, &g, &cindex, &angles);
                let expected = lanczos_in_full(&image, &g, &cindex);
                assert!(
                    (value - expected).abs() < 1e-10,
                    "{size:?} {cindex:?}: {value} {expected}"
                );
            }
        }
    }

    #[test]
    fn lanczos_beside_one_voxel_does_not_overflow() {
        // The two voxels alone add up to more than the largest number, so the weights
        // along the other axes must come first. Along y they do not: it is summed
        // before x and z.
        let angles = super::window_angles();
        for axis in [0, 2] {
            let mut size = [1; 3];
            size[axis] = 2;
            let (g, _) = image_on_grid(size);
            let mut cindex = [0.49; 3];
            cindex[axis] = 0.5;
            let value = super::interpolate_lanczos(&[f64::MAX; 2], &g, &cindex, &angles);
            let expected = f64::MAX * lanczos_in_full(&[1.0; 2], &g, &cindex);
            assert!((value / expected - 1.0).abs() < 1e-12, "{value} {expected}");
        }
    }

    #[test]
    fn inverted_map_holds_one_volume() {
        // The returned vector becomes the NumPy array's storage as it is, so
        // its capacity must be one component, not the 3-component scratch.
        let grid = crate::geometry::Grid::new(
            [4, 5, 6],
            [0.0; 3],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [1.0; 3],
        )
        .unwrap();
        let map = vec![0.1; 4 * 5 * 6];
        for axis in 0..3 {
            let out = super::invert_displacement_map(&map, &grid, axis, 5, None);
            assert_eq!(out.len(), map.len());
            assert_eq!(out.capacity(), map.len());
        }
    }

    #[test]
    fn transforms_are_composed_in_order() {
        use super::{Transform, VectorField, compose_transforms};
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let grid = crate::geometry::Grid::new([3, 2, 2], [0.0; 3], identity, [1.0; 3]).unwrap();
        // u_x = x, so x -> 2x inside the field and x -> x + 2 beyond it
        let mut data = vec![0.0; 3 * 12];
        for (v, u) in data[..12].iter_mut().enumerate() {
            *u = (v % 3) as f64;
        }
        let field = || {
            Transform::Field(VectorField {
                data: &data,
                grid: &grid,
            })
        };
        let shift = || Transform::Affine {
            matrix: identity,
            offset: [0.5, 0.0, -1.0],
        };
        let along_x = |chain: &[Transform]| compose_transforms(&grid, chain)[..3].to_vec();
        assert_eq!(along_x(&[]), [0.0; 3]);
        assert_eq!(along_x(&[field(), shift()]), [0.5, 1.5, 2.5]);
        assert_eq!(along_x(&[shift(), field()]), [1.0, 2.0, 2.5]);
        let all = compose_transforms(&grid, &[shift()]);
        assert!(all[12..24].iter().all(|&u| u == 0.0) && all[24..].iter().all(|&u| u == -1.0));
    }

    #[test]
    fn mirror_reflects_about_edge_centers() {
        let reflected: Vec<isize> = (-3..7).map(|i| super::mirror(i, 4)).collect();
        assert_eq!(reflected, [3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        assert!((-2..3).all(|i| super::mirror(i, 1) == 0));
    }

    #[test]
    fn spline_goes_through_the_samples() {
        for n in 2..9usize {
            let samples: Vec<f64> = (0..2 * n).map(|i| ((i * i * 7) % 11) as f64).collect();
            let mut c = samples.clone();
            super::spline_prefilter(&mut c, n, 2);
            for i in 0..n as isize {
                for l in 0..2 {
                    let at = |i: isize| c[super::mirror(i, n as isize) as usize * 2 + l];
                    let value = (at(i - 1) + 4.0 * at(i) + at(i + 1)) / 6.0;
                    assert!((value - samples[i as usize * 2 + l]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn fmt_g_matches_iostream() {
        assert_eq!(fmt_g(0.1), "0.1");
        assert_eq!(fmt_g(0.001), "0.001");
        assert_eq!(fmt_g(f64::MAX), "1.79769e+308");
        assert_eq!(fmt_g(123456.0), "123456");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(0.0001234), "0.0001234");
        assert_eq!(fmt_g(0.00001234), "1.234e-05");
        assert_eq!(fmt_g(2.5), "2.5");
        assert_eq!(fmt_g(0.0), "0");
    }
}
