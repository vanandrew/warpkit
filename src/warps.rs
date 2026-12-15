//! Warp kernels: displacement-field inversion, resampling through a
//! displacement field, Jacobian determinant and Hausdorff distance.
//!
//! These replace the ITK 5.4 filters warpkit used to wrap
//! (ModifiedInvertDisplacementFieldImageFilter / ComposeDisplacementFieldsImageFilter,
//! WarpImageFilter with a Lanczos WindowedSincInterpolateImageFunction,
//! DisplacementFieldJacobianDeterminantFilter, HausdorffDistanceImageFilter).
//! Each follows the corresponding ITK algorithm step for step, including its
//! boundary handling, and is checked against outputs recorded from the ITK
//! build (tests/test_itk_reference.py).
//!
//! Conventions: every image is a Fortran-ordered buffer whose first three
//! axes are voxel indices (i, j, k); a vector field has a trailing axis of 3
//! components, so component c of voxel v is at `v + c * num_voxels`. Grid
//! geometry (origin, direction, spacing) maps indices to LPS physical space
//! (see geometry.rs), and displacement vectors are in that physical space, in
//! mm.

use std::f64::consts::PI;

use crate::error::{Error, Result};
use crate::geometry::{Grid, Index3, Vec3, det3_rows, floor_index, inverse};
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

/// Format a double as C++ iostreams do by default (`%g`, 6 significant
/// digits), so verbose output reads as it did from the C++ build.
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

/// Iteratively invert a displacement field (the fixed-point scheme of
/// itk::InvertDisplacementFieldImageFilter, as modified for warpkit).
///
/// Each iteration composes the field with the current inverse estimate and
/// steps the estimate against the residual, damped by epsilon and capped at
/// epsilon times the largest residual. Stops after `iterations` steps or once
/// the largest voxel-scaled residual is <= 0.1 or the mean is <= 0.001. The
/// inverse is pinned to zero on the outer face of the grid.
///
/// `field` is the forward field and `inverse` the output, both
/// component-major with `3 * grid.num_voxels()` values.
pub fn invert_field(
    field: &[f64],
    grid: &Grid,
    iterations: i64,
    verbose: bool,
    inverse: &mut [f64],
) {
    const MAX_ERROR_TOLERANCE: f64 = 0.1;
    const MEAN_ERROR_TOLERANCE: f64 = 0.001;

    let n = grid.num_voxels();
    inverse.fill(0.0);
    if n == 0 {
        return;
    }
    let mut composed = vec![0.0; 3 * n];
    let mut scaled_norm = vec![0.0; n];

    let mut inverse_spacing = [0.0; 3];
    for d in 0..3 {
        inverse_spacing[d] = 1.0 / grid.spacing[d];
    }

    let forward = VectorField { data: field, grid };

    let mut max_error = f64::MAX;
    let mut mean_error = f64::MAX;
    let mut iteration: i64 = 0;

    if verbose {
        println!("Maximum number of iterations: {iterations}");
        println!(
            "Max error tolerance threshold: {}",
            fmt_g(MAX_ERROR_TOLERANCE)
        );
        println!(
            "Mean error tolerance threshold: {}",
            fmt_g(MEAN_ERROR_TOLERANCE)
        );
    }

    // Per-slab partial sums, combined in slab order so the result does not
    // depend on thread scheduling.
    let num_slabs = (grid.size[2] as usize).max(1);
    let mut slab_sum = vec![0.0; num_slabs];
    let mut slab_max = vec![0.0; num_slabs];
    let slab_size = n / num_slabs;

    loop {
        let continuing = iteration < iterations
            && max_error > MAX_ERROR_TOLERANCE
            && mean_error > MEAN_ERROR_TOLERANCE;
        iteration += 1;
        if !continuing {
            break;
        }
        if verbose {
            println!(
                "Iteration {}: mean error norm = {}, max error norm = {}",
                iteration - 1,
                fmt_g(mean_error),
                fmt_g(max_error)
            );
        }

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
            let slab_sum = SharedMut::new(&mut slab_sum);
            let slab_max = SharedMut::new(&mut slab_max);
            parallel_for(num_slabs, |begin, end| {
                for s in begin..end {
                    let mut local_sum = 0.0;
                    let mut local_max = 0.0;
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
                        unsafe { scaled_norm.set(v, norm) };
                        for d in 0..3 {
                            unsafe { composed.set(v + d * n, -composed.get(v + d * n)) };
                        }
                    }
                    unsafe {
                        slab_sum.set(s, local_sum);
                        slab_max.set(s, local_max);
                    }
                }
            });
        }
        mean_error = 0.0;
        max_error = 0.0;
        for s in 0..num_slabs {
            mean_error += slab_sum[s];
            if max_error < slab_max[s] {
                max_error = slab_max[s];
            }
        }
        mean_error /= n as f64;

        let epsilon = if iteration == 1 { 0.75 } else { 0.5 };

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

/// Lanczos window of radius 5 (itk::Function::LanczosWindowFunction<5>).
#[inline]
fn lanczos5(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    const FACTOR: f64 = PI / 5.0;
    let z = FACTOR * x;
    z.sin() / z
}

/// Normalised sinc, sin(pi x) / (pi x).
#[inline]
fn sinc(x: f64) -> f64 {
    let px = PI * x;
    if x == 0.0 { 1.0 } else { px.sin() / px }
}

/// Lanczos-windowed sinc interpolation, radius 5, of a scalar image at a
/// continuous index (itk::WindowedSincInterpolateImageFunction with a
/// constant zero boundary). Sums the 10 x 10 x 10 neighbourhood in ITK's
/// order.
fn interpolate_sinc(image: &[f64], g: &Grid, cindex: &Vec3) -> f64 {
    const RADIUS: isize = 5;
    const WINDOW: usize = 2 * RADIUS as usize;

    let mut base: Index3 = [0; 3];
    let mut distance = [0.0; 3];
    for dim in 0..3 {
        base[dim] = floor_index(cindex[dim]);
        distance[dim] = cindex[dim] - base[dim] as f64;
    }

    // weight[dim][i] is for the neighbour at offset i - (RADIUS - 1)
    let mut weight = [[0.0; WINDOW]; 3];
    for dim in 0..3 {
        let mut x = distance[dim] + RADIUS as f64;
        if distance[dim] == 0.0 {
            for (i, w) in weight[dim].iter_mut().enumerate() {
                *w = if i as isize == RADIUS - 1 { 1.0 } else { 0.0 };
            }
        } else {
            for w in &mut weight[dim] {
                x -= 1.0;
                *w = lanczos5(x) * sinc(x);
            }
        }
    }

    let interior = base[0] - (RADIUS - 1) >= 0
        && base[0] + RADIUS < g.size[0]
        && base[1] - (RADIUS - 1) >= 0
        && base[1] + RADIUS < g.size[1]
        && base[2] - (RADIUS - 1) >= 0
        && base[2] + RADIUS < g.size[2];

    let mut value = 0.0;
    for i2 in 0..WINDOW {
        let k = base[2] + i2 as isize - (RADIUS - 1);
        for i1 in 0..WINDOW {
            let j = base[1] + i1 as isize - (RADIUS - 1);
            for i0 in 0..WINDOW {
                let i = base[0] + i0 as isize - (RADIUS - 1);
                let mut sample = if interior
                    || (i >= 0
                        && i < g.size[0]
                        && j >= 0
                        && j < g.size[1]
                        && k >= 0
                        && k < g.size[2])
                {
                    image[g.offset(i, j, k)]
                } else {
                    0.0
                };
                sample *= weight[0][i0];
                sample *= weight[1][i1];
                sample *= weight[2][i2];
                value += sample;
            }
        }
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
    iterations: i64,
    verbose: bool,
) -> Vec<f64> {
    let n = grid.num_voxels();
    let mut field = vec![0.0; 3 * n];
    field[axis * n..(axis + 1) * n].copy_from_slice(map);
    let mut inverse = vec![0.0; 3 * n];
    invert_field(&field, grid, iterations, verbose, &mut inverse);
    // A fresh vector, not truncate/drain: those keep the full 3n capacity,
    // and the returned buffer becomes the NumPy array's storage as it is.
    inverse[axis * n..(axis + 1) * n].to_vec()
}

/// Invert a displacement field.
pub fn invert_displacement_field(
    field: &[f64],
    grid: &Grid,
    iterations: i64,
    verbose: bool,
) -> Vec<f64> {
    let mut inverse = vec![0.0; 3 * grid.num_voxels()];
    invert_field(field, grid, iterations, verbose, &mut inverse);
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

/// Resample an image with a displacement field.
///
/// For each output voxel at x, samples the input at x + u(x), where u is the
/// displacement field (interpolated linearly when it is not on the output
/// grid), with Lanczos-windowed sinc interpolation; points off the input are 0.
pub fn resample(
    image: &[f64],
    input_grid: &Grid,
    output_grid: &Grid,
    field: &VectorField,
) -> Vec<f64> {
    let field_grid = field.grid;
    // When the field shares the output grid (within ITK's default 1e-6
    // tolerances) and covers it, read it by index instead of interpolating.
    let same_grid = output_grid.same_geometry(field_grid, 1e-6 * output_grid.spacing[0], 1e-6)
        && (0..3).all(|d| output_grid.size[d] <= field_grid.size[d]);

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
                for j in 0..3 {
                    point[j] += displacement[j];
                }
                let cindex = input_grid.point_to_continuous_index(&point);
                let value = if input_grid.is_inside(&cindex) {
                    interpolate_sinc(image, input_grid, &cindex)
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
    use super::fmt_g;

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
            let out = super::invert_displacement_map(&map, &grid, axis, 5, false);
            assert_eq!(out.len(), map.len());
            assert_eq!(out.capacity(), map.len());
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
