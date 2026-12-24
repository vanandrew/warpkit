//! Bindings for the warp kernels.

use numpy::{PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::{Printer, as_farray, data, grid_from, mat3_from, to_farray, vec3_from};
use crate::geometry::{Grid, Mat3, Vec3};
use crate::warps::{self, Interpolation, Log, Transform, VectorField};

fn require_vector_field(shape: &[usize], name: &str) -> PyResult<()> {
    if shape.len() != 4 || shape[3] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (x, y, z, 3)"
        )));
    }
    Ok(())
}

/// The most steps an inversion may take.
fn step_count(iterations: i64) -> PyResult<usize> {
    usize::try_from(iterations)
        .map_err(|_| PyValueError::new_err("iterations must not be negative"))
}

/// A displacement field that is sampled between its voxels must have some.
fn require_not_empty(shape: &[usize], name: &str) -> PyResult<()> {
    if shape[..3].contains(&0) {
        // clamping to the field's edge would index outside it
        return Err(PyValueError::new_err(format!("{name} must not be empty")));
    }
    Ok(())
}

/// The output grid of a kernel, whose shape is given as an array. The output has
/// `components` values per voxel.
fn output_grid_from(
    components: usize,
    shape: &Bound<'_, PyAny>,
    origin: &Bound<'_, PyAny>,
    direction: &Bound<'_, PyAny>,
    spacing: &Bound<'_, PyAny>,
) -> PyResult<Grid> {
    let shape = as_farray::<f64>(shape)?;
    if shape.len() != 3 {
        return Err(PyValueError::new_err("output_shape must have 3 elements"));
    }
    let mut size = [0isize; 3];
    for (n, &value) in size.iter_mut().zip(data(&shape)?) {
        // also true of NaN and infinity
        if value.fract() != 0.0 {
            return Err(PyValueError::new_err(
                "output_shape must hold whole numbers",
            ));
        }
        *n = value as isize;
    }
    // ask for the memory first: a kernel that does not get it ends the process
    let values = size.iter().try_fold(components, |product, &n| {
        product.checked_mul(usize::try_from(n).unwrap_or(0))
    });
    let fits = |n| Vec::<f64>::new().try_reserve_exact(n).is_ok();
    if !values.is_some_and(fits) {
        return Err(PyMemoryError::new_err(format!(
            "an output of shape {size:?} does not fit in memory"
        )));
    }
    Ok(Grid::new(
        size,
        vec3_from(origin, "output_origin")?,
        mat3_from(direction, "output_direction")?,
        vec3_from(spacing, "output_spacing")?,
    )?)
}

/// Invert a displacement map that moves voxels along a single axis.
///
/// The map is treated as one component of a displacement field (the other two
/// components are zero) and inverted iteratively, so that composing the
/// map with its inverse is approximately the identity.
///
/// Parameters
/// ----------
/// displacement_map : array_like of float64, shape (nx, ny, nz)
///     Displacement along `axis`, in the physical units of the image geometry
///     (normally mm).
/// origin : array_like of float64, shape (3,)
///     Physical coordinates of voxel ``(0, 0, 0)``.
/// direction : array_like of float64, shape (3, 3)
///     Direction cosines; column ``j`` is the physical direction of voxel axis
///     ``j``.
/// spacing : array_like of float64, shape (3,)
///     Voxel size along each voxel axis.
/// axis : int, default 1
///     Physical axis the displacements point along: 0, 1 or 2. This is an axis
///     of the physical frame defined by `direction`, so for an oblique image it
///     is not the same as a voxel axis.
/// iterations : int, default 50
///     Maximum number of inversion iterations. Iteration stops earlier once the
///     largest residual is 0.01 voxel or less.
/// verbose : bool, default False
///     Print the residual error at each iteration.
///
/// Returns
/// -------
/// numpy.ndarray of float64, shape (nx, ny, nz)
///     Inverse displacement map, in the same units as `displacement_map`.
///     Displacements on the outermost voxels are fixed to 0, so pad the input
///     if the edges matter.
///
/// Raises
/// ------
/// ValueError
///     If `axis` is not 0, 1 or 2, or `iterations` is negative.
///
/// See Also
/// --------
/// invert_displacement_field : Invert a full 3-component field.
/// warpkit.utilities.invert_displacement_maps : NIfTI-aware wrapper.
#[pyfunction]
#[pyo3(signature = (displacement_map, origin, direction, spacing, axis=1, iterations=50, verbose=false))]
#[allow(clippy::too_many_arguments)]
pub fn invert_displacement_map<'py>(
    py: Python<'py>,
    displacement_map: &Bound<'py, PyAny>,
    origin: &Bound<'py, PyAny>,
    direction: &Bound<'py, PyAny>,
    spacing: &Bound<'py, PyAny>,
    axis: i64,
    iterations: i64,
    verbose: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if !(0..=2).contains(&axis) {
        return Err(PyValueError::new_err("axis must be 0, 1, or 2"));
    }
    let iterations = step_count(iterations)?;
    let map = as_farray::<f64>(displacement_map)?;
    if map.ndim() != 3 {
        return Err(PyValueError::new_err("displacement_map must be 3D"));
    }
    let shape = map.shape().to_vec();
    let grid = grid_from(&shape, origin, direction, spacing)?;
    let map_data = data(&map)?;
    // touches no Python object: let other Python threads run, e.g. to invert
    // several frames at once
    let printer = Printer::default();
    let print = |line: &str| printer.print(line);
    let inverted = py.detach(|| {
        let log: Log = if verbose { Some(&print) } else { None };
        warps::invert_displacement_map(map_data, &grid, axis as usize, iterations, log)
    });
    printer.finish()?;
    to_farray(py, inverted, &shape)
}

/// Invert a 3D displacement field.
///
/// The field is inverted iteratively, so that composing it with its
/// inverse is approximately the identity.
///
/// Parameters
/// ----------
/// displacement_field : array_like of float64, shape (nx, ny, nz, 3)
///     Displacement vectors in physical coordinates (normally mm). The last axis
///     holds the components along the physical axes defined by `direction`.
/// origin : array_like of float64, shape (3,)
///     Physical coordinates of voxel ``(0, 0, 0)``.
/// direction : array_like of float64, shape (3, 3)
///     Direction cosines; column ``j`` is the physical direction of voxel axis
///     ``j``.
/// spacing : array_like of float64, shape (3,)
///     Voxel size along each voxel axis.
/// iterations : int, default 50
///     Maximum number of inversion iterations. Iteration stops earlier once the
///     largest residual is 0.01 voxel or less.
/// verbose : bool, default False
///     Print the residual error at each iteration.
///
/// Returns
/// -------
/// numpy.ndarray of float64, shape (nx, ny, nz, 3)
///     Inverse displacement field, in the same units as `displacement_field`.
///     Displacements on the outermost voxels are fixed to 0, so pad the input
///     if the edges matter.
///
/// Raises
/// ------
/// ValueError
///     If `iterations` is negative.
///
/// See Also
/// --------
/// invert_displacement_map : Invert a single-axis displacement map.
/// warpkit.utilities.invert_displacement_field : NIfTI-aware wrapper.
#[pyfunction]
#[pyo3(signature = (displacement_field, origin, direction, spacing, iterations=50, verbose=false))]
pub fn invert_displacement_field<'py>(
    py: Python<'py>,
    displacement_field: &Bound<'py, PyAny>,
    origin: &Bound<'py, PyAny>,
    direction: &Bound<'py, PyAny>,
    spacing: &Bound<'py, PyAny>,
    iterations: i64,
    verbose: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let iterations = step_count(iterations)?;
    let field = as_farray::<f64>(displacement_field)?;
    let shape = field.shape().to_vec();
    require_vector_field(&shape, "displacement_field")?;
    let grid = grid_from(&shape, origin, direction, spacing)?;
    let field_data = data(&field)?;
    let printer = Printer::default();
    let print = |line: &str| printer.print(line);
    let inverted = py.detach(|| {
        let log: Log = if verbose { Some(&print) } else { None };
        warps::invert_displacement_field(field_data, &grid, iterations, log)
    });
    printer.finish()?;
    to_farray(py, inverted, &shape)
}

/// Compute the Jacobian determinant of a displacement field.
///
/// The determinant measures local volume change: 1 means no change, values below
/// 1 mean compression and values above 1 mean expansion.
///
/// Parameters
/// ----------
/// displacement_field : array_like of float64, shape (nx, ny, nz, 3)
///     Displacement vectors in physical coordinates (normally mm). The last axis
///     holds the components along the physical axes defined by `direction`.
/// origin : array_like of float64, shape (3,)
///     Physical coordinates of voxel ``(0, 0, 0)``. Does not affect the result.
/// direction : array_like of float64, shape (3, 3)
///     Direction cosines; column ``j`` is the physical direction of voxel axis
///     ``j``.
/// spacing : array_like of float64, shape (3,)
///     Voxel size along each voxel axis, in the same units as the displacements.
///
/// Returns
/// -------
/// numpy.ndarray of float64, shape (nx, ny, nz)
///     Jacobian determinant at each voxel.
///
/// See Also
/// --------
/// warpkit.utilities.compute_jacobian_determinant : NIfTI-aware wrapper.
///
/// Notes
/// -----
/// The result is ``det(I + du/dx)``, where ``u`` is the displacement and ``x`` the
/// physical position, i.e. the volume change of the mapping ``x -> x + u(x)``
/// used by :func:`resample`. Derivatives are central differences between
/// neighboring voxels; at the edge of the volume the outermost value is
/// repeated.
#[pyfunction]
#[pyo3(signature = (displacement_field, origin, direction, spacing))]
pub fn compute_jacobian_determinant<'py>(
    py: Python<'py>,
    displacement_field: &Bound<'py, PyAny>,
    origin: &Bound<'py, PyAny>,
    direction: &Bound<'py, PyAny>,
    spacing: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let field = as_farray::<f64>(displacement_field)?;
    let shape = field.shape().to_vec();
    require_vector_field(&shape, "displacement_field")?;
    let grid = grid_from(&shape, origin, direction, spacing)?;
    let field_data = data(&field)?;
    let jacobian = py.detach(|| warps::compute_jacobian_determinant(field_data, &grid))?;
    to_farray(py, jacobian, &shape[..3])
}

/// Combine a chain of transforms into one displacement field.
///
/// Each transform takes a point of its output space to the point of its input space
/// it samples. They are applied to every output voxel in the order given, so the
/// first is the one nearest the output. All points and displacements are in the one
/// physical space.
///
/// Parameters
/// ----------
/// output_shape : array_like of float64, shape (3,)
///     Number of voxels along each axis of the output grid (integer values).
/// output_origin : array_like of float64, shape (3,)
///     Physical coordinates of the output's voxel ``(0, 0, 0)``.
/// output_direction : array_like of float64, shape (3, 3)
///     Output direction cosines; column ``j`` is the physical direction of voxel
///     axis ``j``.
/// output_spacing : array_like of float64, shape (3,)
///     Output voxel size.
/// transforms : sequence of tuple
///     Each is either an affine ``(matrix, offset)``, of shapes (3, 3) and (3,), or
///     a displacement field ``(field, origin, direction, spacing)``, with ``field``
///     of shape (tx, ty, tz, 3). A field is linearly interpolated between its
///     voxels; points outside it take the value at its nearest edge.
///
/// Returns
/// -------
/// numpy.ndarray of float64, shape (nx, ny, nz, 3)
///     Displacement from each output voxel to the point the whole chain samples,
///     ready to be the ``transform`` of :func:`resample`.
///
/// Raises
/// ------
/// ValueError
///     If a transform is not one of the two kinds of tuple, or an array has the
///     wrong shape.
/// MemoryError
///     If the output does not fit in memory.
///
/// See Also
/// --------
/// warpkit.utilities.compose_transforms : NIfTI-aware wrapper.
#[pyfunction]
#[pyo3(signature = (
    output_shape, output_origin, output_direction, output_spacing, transforms
))]
pub fn compose_transforms<'py>(
    py: Python<'py>,
    output_shape: &Bound<'py, PyAny>,
    output_origin: &Bound<'py, PyAny>,
    output_direction: &Bound<'py, PyAny>,
    output_spacing: &Bound<'py, PyAny>,
    transforms: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    // owns what the kernel's transforms borrow
    enum Input<'py> {
        Affine(Mat3, Vec3),
        Field(PyReadonlyArrayDyn<'py, f64>, Grid),
    }

    let output_grid = output_grid_from(
        3,
        output_shape,
        output_origin,
        output_direction,
        output_spacing,
    )?;
    let mut inputs = Vec::new();
    for item in transforms.try_iter()? {
        let item = item?;
        let length = item.cast::<PyTuple>().map_or(0, |tuple| tuple.len());
        inputs.push(match length {
            2 => Input::Affine(
                mat3_from(&item.get_item(0)?, "matrix")?,
                vec3_from(&item.get_item(1)?, "offset")?,
            ),
            4 => {
                let field = as_farray::<f64>(&item.get_item(0)?)?;
                let shape = field.shape().to_vec();
                require_vector_field(&shape, "field")?;
                require_not_empty(&shape, "field")?;
                let grid = grid_from(
                    &shape,
                    &item.get_item(1)?,
                    &item.get_item(2)?,
                    &item.get_item(3)?,
                )?;
                Input::Field(field, grid)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "each transform must be a tuple (matrix, offset) or \
                     (field, origin, direction, spacing)",
                ));
            }
        });
    }
    let chain = inputs
        .iter()
        .map(|input| {
            Ok(match input {
                Input::Affine(matrix, offset) => Transform::Affine {
                    matrix: *matrix,
                    offset: *offset,
                },
                Input::Field(field, grid) => Transform::Field(VectorField {
                    data: data(field)?,
                    grid,
                }),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;

    let composed = py.detach(|| warps::compose_transforms(&output_grid, &chain));
    let [nx, ny, nz] = output_grid.size.map(|n| n as usize);
    to_farray(py, composed, &[nx, ny, nz, 3])
}

/// Resample an image through a displacement field.
///
/// Each output voxel at physical point ``p`` takes the value of the input image at
/// ``p + T(p)``, where ``T`` is the displacement field. Points more than half a
/// voxel outside the input image are set to 0.
///
/// Parameters
/// ----------
/// input_image : array_like of float64, shape (nx, ny, nz)
///     Image to resample.
/// input_origin : array_like of float64, shape (3,)
///     Physical coordinates of the input's voxel ``(0, 0, 0)``.
/// input_direction : array_like of float64, shape (3, 3)
///     Input direction cosines; column ``j`` is the physical direction of voxel
///     axis ``j``.
/// input_spacing : array_like of float64, shape (3,)
///     Input voxel size.
/// output_shape : array_like of float64, shape (3,)
///     Number of voxels along each axis of the output grid (integer values).
/// output_origin : array_like of float64, shape (3,)
///     Physical coordinates of the output's voxel ``(0, 0, 0)``.
/// output_direction : array_like of float64, shape (3, 3)
///     Output direction cosines.
/// output_spacing : array_like of float64, shape (3,)
///     Output voxel size.
/// transform : array_like of float64, shape (tx, ty, tz, 3)
///     Displacement field ``T``: vectors in physical coordinates (normally mm),
///     defined on its own grid. If that grid differs from the output grid,
///     the field is linearly interpolated at the output points; points outside
///     the field take the value at its nearest edge.
/// transform_origin : array_like of float64, shape (3,)
///     Physical coordinates of the field's voxel ``(0, 0, 0)``.
/// transform_direction : array_like of float64, shape (3, 3)
///     Field direction cosines.
/// transform_spacing : array_like of float64, shape (3,)
///     Field voxel size.
/// interpolation : str, default "lanczos"
///     How the image is interpolated: ``"nearest"``, ``"linear"``, ``"cubic"``
///     (interpolating B-spline) or ``"lanczos"`` (windowed sinc, radius 5). The
///     displacement field is always interpolated linearly.
///
/// Returns
/// -------
/// numpy.ndarray of float64, shape `output_shape`
///     Resampled image on the output grid.
///
/// Raises
/// ------
/// ValueError
///     If `interpolation` is not one of the names above, or an array has the
///     wrong shape.
/// MemoryError
///     If the output does not fit in memory.
///
/// See Also
/// --------
/// warpkit.utilities.resample_image : NIfTI-aware wrapper.
#[pyfunction]
#[pyo3(signature = (
    input_image, input_origin, input_direction, input_spacing,
    output_shape, output_origin, output_direction, output_spacing,
    transform, transform_origin, transform_direction, transform_spacing,
    interpolation="lanczos"
))]
#[allow(clippy::too_many_arguments)]
pub fn resample<'py>(
    py: Python<'py>,
    input_image: &Bound<'py, PyAny>,
    input_origin: &Bound<'py, PyAny>,
    input_direction: &Bound<'py, PyAny>,
    input_spacing: &Bound<'py, PyAny>,
    output_shape: &Bound<'py, PyAny>,
    output_origin: &Bound<'py, PyAny>,
    output_direction: &Bound<'py, PyAny>,
    output_spacing: &Bound<'py, PyAny>,
    transform: &Bound<'py, PyAny>,
    transform_origin: &Bound<'py, PyAny>,
    transform_direction: &Bound<'py, PyAny>,
    transform_spacing: &Bound<'py, PyAny>,
    interpolation: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let interpolation = Interpolation::from_name(interpolation)?;
    let image = as_farray::<f64>(input_image)?;
    if image.ndim() != 3 {
        return Err(PyValueError::new_err("input_image must be 3D"));
    }
    let field = as_farray::<f64>(transform)?;
    let field_shape = field.shape().to_vec();
    require_vector_field(&field_shape, "transform")?;
    require_not_empty(&field_shape, "transform")?;
    let input_grid = grid_from(image.shape(), input_origin, input_direction, input_spacing)?;
    let field_grid = grid_from(
        &field_shape,
        transform_origin,
        transform_direction,
        transform_spacing,
    )?;
    let output_grid = output_grid_from(
        1,
        output_shape,
        output_origin,
        output_direction,
        output_spacing,
    )?;

    let image_data = data(&image)?;
    let field_view = VectorField {
        data: data(&field)?,
        grid: &field_grid,
    };
    let resampled = py.detach(|| {
        warps::resample(
            image_data,
            &input_grid,
            &output_grid,
            &field_view,
            interpolation,
        )
    });
    let out_shape = output_grid.size.map(|s| s as usize);
    to_farray(py, resampled, &out_shape)
}

/// Compute the average Hausdorff distance between two images.
///
/// Each image is treated as a binary mask of its nonzero voxels. For every
/// nonzero voxel of one image, the distance to the nearest nonzero voxel of the
/// other image is measured; these distances are averaged in each direction, and
/// the two averages are averaged. This is less sensitive to outliers than the
/// classic (maximum) Hausdorff distance.
///
/// Parameters
/// ----------
/// image1 : array_like of float64, shape (nx, ny, nz)
///     First image; nonzero voxels are foreground.
/// image1_origin : array_like of float64, shape (3,)
///     Physical coordinates of `image1`'s voxel ``(0, 0, 0)``.
/// image1_direction : array_like of float64, shape (3, 3)
///     Direction cosines of `image1`.
/// image1_spacing : array_like of float64, shape (3,)
///     Voxel size of `image1`.
/// image2 : array_like of float64, shape (nx, ny, nz)
///     Second image; nonzero voxels are foreground. Must have the same shape as
///     `image1`; reconcile differing image extents before calling this function.
/// image2_origin : array_like of float64, shape (3,)
///     Physical coordinates of `image2`'s voxel ``(0, 0, 0)``.
/// image2_direction : array_like of float64, shape (3, 3)
///     Direction cosines of `image2`.
/// image2_spacing : array_like of float64, shape (3,)
///     Voxel size of `image2`.
///
/// Returns
/// -------
/// float
///     Average Hausdorff distance, in the physical units of the geometry
///     (normally mm).
///
/// Raises
/// ------
/// RuntimeError
///     If the two images are not on the same grid, or either has no nonzero
///     voxels.
///
/// See Also
/// --------
/// warpkit.utilities.compute_hausdorff_distance : NIfTI-aware wrapper.
#[pyfunction]
#[pyo3(signature = (
    image1, image1_origin, image1_direction, image1_spacing,
    image2, image2_origin, image2_direction, image2_spacing
))]
#[allow(clippy::too_many_arguments)]
pub fn compute_hausdorff_distance<'py>(
    py: Python<'py>,
    image1: &Bound<'py, PyAny>,
    image1_origin: &Bound<'py, PyAny>,
    image1_direction: &Bound<'py, PyAny>,
    image1_spacing: &Bound<'py, PyAny>,
    image2: &Bound<'py, PyAny>,
    image2_origin: &Bound<'py, PyAny>,
    image2_direction: &Bound<'py, PyAny>,
    image2_spacing: &Bound<'py, PyAny>,
) -> PyResult<f64> {
    let a = as_farray::<f64>(image1)?;
    let b = as_farray::<f64>(image2)?;
    if a.ndim() != 3 || b.ndim() != 3 {
        return Err(PyValueError::new_err("images must be 3D"));
    }
    let grid1 = grid_from(a.shape(), image1_origin, image1_direction, image1_spacing)?;
    let grid2 = grid_from(b.shape(), image2_origin, image2_direction, image2_spacing)?;
    let (a_data, b_data) = (data(&a)?, data(&b)?);
    Ok(py.detach(|| warps::compute_hausdorff_distance(a_data, &grid1, b_data, &grid2))?)
}
