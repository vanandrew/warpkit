#include <pybind11/pybind11.h>

#include "romeo/romeo.h"
#include "warps.h"

#if defined(Py_GIL_DISABLED) && !defined(_WIN32)
#include <pthread.h>

#include <type_traits>

namespace {
// Workaround for free-threaded builds, needed as of pybind11 3.1.0: every call
// to a bound function takes pybind11's internals mutex as a critical section
// (cpp_function::dispatcher -> get_function_record_PyTypeObject). CPython can
// hand that mutex to a waiting thread while fork() has the world stopped; the
// child then inherits it locked by a thread it does not have and hangs on its
// first call. Only a waiter that has not yet run can hold it at fork() (a
// running holder releases it when the world stops), so the data it guards is
// intact and the child can start with it unlocked. Drop this once pybind11
// stops locking on the call path or reinitializes the mutex after fork.
static_assert(std::is_same_v<decltype(pybind11::detail::internals::mutex), pybind11::detail::pymutex>);
static_assert(sizeof(pybind11::detail::pymutex) == sizeof(PyMutex));
PyMutex* internals_mutex = nullptr;
void unlock_internals_in_child() {
    if (internals_mutex != nullptr) {
        *internals_mutex = PyMutex{};
    }
}
}  // namespace
#endif

namespace py = pybind11;

PYBIND11_MODULE(warpkit_cpp, m, py::mod_gil_not_used()) {
#if defined(Py_GIL_DISABLED) && !defined(_WIN32)
    internals_mutex = reinterpret_cast<PyMutex*>(&py::detail::get_internals().mutex);
    pthread_atfork(nullptr, nullptr, unlock_internals_in_child);
#endif
    m.doc() = R"pbdoc(Compiled core of warpkit: ROMEO phase unwrapping and warp operations
(displacement inversion, resampling, Jacobian determinant, Hausdorff distance).

These are low-level functions that operate on plain NumPy arrays. Most users
should call the NIfTI-aware wrappers in :mod:`warpkit.unwrap` and
:mod:`warpkit.utilities` instead, which handle image orientation and the sign
conventions of the different warp formats.

Array arguments are converted to Fortran-ordered arrays of the annotated dtype,
copying when necessary.
)pbdoc";

    m.def("calculate_weights", &romeo::calculate_weights<float>, R"pbdoc(
Compute ROMEO edge weights for a 3D phase image.

Each weight scores how reliable it is to unwrap across the edge between a
voxel and its next neighbor along one axis. These are the weights that drive
the region-growing order in :func:`romeo_unwrap3d`; this function is mainly
useful for inspecting or debugging unwrapping.

Parameters
----------
phase : array_like of float32, shape (nx, ny, nz)
    Wrapped phase in radians.
mag : array_like of float32, shape (nx, ny, nz), optional
    Magnitude image. Enables the magnitude-coherence term.
phase2 : array_like of float32, shape (nx, ny, nz), optional
    Wrapped phase of a second echo. Enables the phase-gradient-coherence
    term. Requires `tes`.
tes : array_like of float32, shape (2,), optional
    Echo times of `phase` and `phase2`, in any consistent unit (only their
    ratio is used). Required when `phase2` is given.
mask : array_like of bool, shape (nx, ny, nz), optional
    Voxels to include. Edges touching a voxel outside the mask get weight 0.

Returns
-------
numpy.ndarray of uint8, shape (3, nx, ny, nz)
    ``weights[d, i, j, k]`` is the weight of the edge from voxel
    ``(i, j, k)`` to its next neighbor along axis ``d``. Valid edges are
    binned to 1-255, where **lower is more reliable**; 0 marks an edge that
    is invalid, masked out, or falls off the end of the volume.

Raises
------
ValueError
    If `phase` is not 3D, if an optional array's shape does not match
    `phase`, or if `phase2` is given without two echo times.

See Also
--------
romeo_unwrap3d, romeo_voxelquality

References
----------
.. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
   spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
   doi:10.1002/mrm.28563
)pbdoc",
          py::arg("phase"),
          py::arg("mag") = py::array_t<float, py::array::f_style>(),
          py::arg("phase2") = py::array_t<float, py::array::f_style>(),
          py::arg("tes") = py::array_t<float, py::array::f_style>(),
          py::arg("mask") = py::array_t<bool, py::array::f_style>(),
          py::return_value_policy::move);

    m.def("romeo_voxelquality", &romeo::romeo_voxelquality<float>, R"pbdoc(
Compute a per-voxel ROMEO quality map from multi-echo phase.

The quality of a voxel is the mean of the ROMEO weights of its six edges
(see :func:`calculate_weights`), computed from the first echo with the second
echo used for the phase-gradient-coherence term. High values mark voxels
whose phase is smooth and consistent across echoes; low values typically mark
noise, signal dropout, or areas outside the head. It is often thresholded to
build a brain mask for unwrapping.

Parameters
----------
phase : array_like of float32, shape (nx, ny, nz, ne)
    Wrapped phase in radians for ``ne >= 2`` echoes.
tes : array_like of float32, shape (ne,)
    Echo times, in any consistent unit (only ratios are used).
mag : array_like of float32, shape (nx, ny, nz, ne)
    Magnitude images. Pass an empty array to compute the map from phase only.

Returns
-------
numpy.ndarray of float32, shape (nx, ny, nz)
    Quality map with values in [0, 1]; higher is better.

Raises
------
ValueError
    If `phase` is not 4D or has fewer than 2 echoes, if `tes` does not have
    one entry per echo, or if a non-empty `mag` does not match `phase`.

See Also
--------
calculate_weights, romeo_unwrap4d
)pbdoc",
          py::arg("phase"), py::arg("tes"), py::arg("mag"), py::return_value_policy::move);

    m.def("romeo_unwrap3d", &romeo::romeo_unwrap3D<float>, R"pbdoc(
Unwrap a single 3D phase image with ROMEO.

ROMEO grows the unwrapped region outward from a seed voxel, always crossing
the most reliable remaining edge first (see :func:`calculate_weights`).

Parameters
----------
phase : array_like of float32, shape (nx, ny, nz)
    Wrapped phase in radians.
weights : str
    Edge-weight preset. Only ``"romeo"`` is supported.
mag : array_like of float32, shape (nx, ny, nz)
    Magnitude image, used to weight edges. Pass an empty array to unwrap
    from phase alone.
mask : array_like of bool, shape (nx, ny, nz)
    Voxels to unwrap. Voxels outside the mask are not unwrapped. Pass an empty
    array to unwrap every voxel.
correct_global : bool, default True
    Remove the global 2π offset after unwrapping, by subtracting the median
    multiple of 2π over the (masked) volume so the result is centered near 0.
maxseeds : int, default 1
    Maximum number of seed voxels (capped at 255). Extra seeds are placed
    when the region growth reaches low-quality edges, which helps with
    regions that are poorly connected to the rest of the volume.
merge_regions : bool, default False
    Not supported; must be False.
correct_regions : bool, default False
    Not supported; must be False.

Returns
-------
numpy.ndarray of float32, shape (nx, ny, nz)
    Unwrapped phase in radians.

Raises
------
ValueError
    If `weights` is not ``"romeo"``, if `merge_regions` or `correct_regions`
    is True, if `phase` is not 3D, or if a non-empty `mag` or `mask` does not
    match `phase`.

See Also
--------
romeo_unwrap4d : Multi-echo unwrapping.

Notes
-----
The GIL is released while unwrapping, so several volumes can be unwrapped
concurrently from a thread pool.

References
----------
.. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
   spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
   doi:10.1002/mrm.28563
)pbdoc",
          py::arg("phase"), py::arg("weights"), py::arg("mag"), py::arg("mask"), py::arg("correct_global") = true,
          py::arg("maxseeds") = 1, py::arg("merge_regions") = false, py::arg("correct_regions") = false,
          py::return_value_policy::move);

    m.def("romeo_unwrap4d", &romeo::romeo_unwrap4D<float>, R"pbdoc(
Unwrap multi-echo phase with ROMEO.

The first echo is unwrapped spatially, using the second echo to improve the
edge weights. Each later echo is then unwrapped voxel by voxel against the
previous echo's unwrapped phase, scaled by the ratio of their echo times.

Parameters
----------
phase : array_like of float32, shape (nx, ny, nz, ne)
    Wrapped phase in radians for ``ne >= 2`` echoes.
tes : array_like of float32, shape (ne,)
    Echo times, in any consistent unit (only ratios are used).
weights : str
    Edge-weight preset. Only ``"romeo"`` is supported.
mag : array_like of float32, shape (nx, ny, nz, ne)
    Magnitude images. Only the first echo's magnitude is used. Pass an empty
    array to unwrap from phase alone.
mask : array_like of bool, shape (nx, ny, nz)
    Voxels to unwrap spatially in the first echo. Pass an empty array to
    unwrap every voxel. The echo-to-echo step is applied to every voxel.
correct_global : bool, default True
    Remove the global 2π offset from the first echo after unwrapping (see
    :func:`romeo_unwrap3d`).
maxseeds : int, default 1
    Maximum number of seed voxels for the first echo (see
    :func:`romeo_unwrap3d`).
merge_regions : bool, default False
    Not supported; must be False.
correct_regions : bool, default False
    Not supported; must be False.

Returns
-------
numpy.ndarray of float32, shape (nx, ny, nz, ne)
    Unwrapped phase in radians.

Raises
------
ValueError
    If `weights` is not ``"romeo"``, if `merge_regions` or `correct_regions`
    is True, if `phase` is not 4D or has fewer than 2 echoes, if `tes` does
    not have one entry per echo, or if a non-empty `mag` or `mask` has the
    wrong shape.

See Also
--------
romeo_unwrap3d : Single-volume unwrapping.
romeo_voxelquality : Quality map, often used to build `mask`.

Notes
-----
The GIL is released while unwrapping, so several volumes can be unwrapped
concurrently from a thread pool.

References
----------
.. [1] Dymerska B, et al. "Phase unwrapping with a rapid opensource minimum
   spanning tree algorithm (ROMEO)." Magn Reson Med. 2021;85(4):2294-2308.
   doi:10.1002/mrm.28563
)pbdoc",
          py::arg("phase"), py::arg("tes"), py::arg("weights"), py::arg("mag"), py::arg("mask"),
          py::arg("correct_global") = true, py::arg("maxseeds") = 1, py::arg("merge_regions") = false,
          py::arg("correct_regions") = false, py::return_value_policy::move);

    m.def("invert_displacement_map", &invert_displacement_map, R"pbdoc(
Invert a displacement map that moves voxels along a single axis.

The map is treated as one component of a displacement field (the other two
components are zero) and inverted iteratively, so that composing the
map with its inverse is approximately the identity.

Parameters
----------
displacement_map : array_like of float64, shape (nx, ny, nz)
    Displacement along `axis`, in the physical units of the image geometry
    (normally mm).
origin : array_like of float64, shape (3,)
    Physical coordinates of voxel ``(0, 0, 0)``.
direction : array_like of float64, shape (3, 3)
    Direction cosines; column ``j`` is the physical direction of voxel axis
    ``j``.
spacing : array_like of float64, shape (3,)
    Voxel size along each voxel axis.
axis : int, default 1
    Physical axis the displacements point along: 0, 1 or 2. This is an axis
    of the physical frame defined by `direction`, so for an oblique image it
    is not the same as a voxel axis.
iterations : int, default 50
    Maximum number of inversion iterations. Iteration stops earlier as soon
    as the mean residual drops below 0.001 or the maximum residual below 0.1.
verbose : bool, default False
    Print the residual error at each iteration.

Returns
-------
numpy.ndarray of float64, shape (nx, ny, nz)
    Inverse displacement map, in the same units as `displacement_map`.
    Displacements on the outermost voxels are fixed to 0, so pad the input
    if the edges matter.

Raises
------
ValueError
    If `axis` is not 0, 1 or 2.

See Also
--------
invert_displacement_field : Invert a full 3-component field.
warpkit.utilities.invert_displacement_maps : NIfTI-aware wrapper.
)pbdoc",
          py::arg("displacement_map"), py::arg("origin"), py::arg("direction"), py::arg("spacing"), py::arg("axis") = 1,
          py::arg("iterations") = 50, py::arg("verbose") = false, py::return_value_policy::move);

    m.def("invert_displacement_field", &invert_displacement_field, R"pbdoc(
Invert a 3D displacement field.

The field is inverted iteratively, so that composing it with its
inverse is approximately the identity.

Parameters
----------
displacement_field : array_like of float64, shape (nx, ny, nz, 3)
    Displacement vectors in physical coordinates (normally mm). The last axis
    holds the components along the physical axes defined by `direction`.
origin : array_like of float64, shape (3,)
    Physical coordinates of voxel ``(0, 0, 0)``.
direction : array_like of float64, shape (3, 3)
    Direction cosines; column ``j`` is the physical direction of voxel axis
    ``j``.
spacing : array_like of float64, shape (3,)
    Voxel size along each voxel axis.
iterations : int, default 50
    Maximum number of inversion iterations. Iteration stops earlier as soon
    as the mean residual drops below 0.001 or the maximum residual below 0.1.
verbose : bool, default False
    Print the residual error at each iteration.

Returns
-------
numpy.ndarray of float64, shape (nx, ny, nz, 3)
    Inverse displacement field, in the same units as `displacement_field`.
    Displacements on the outermost voxels are fixed to 0, so pad the input
    if the edges matter.

See Also
--------
invert_displacement_map : Invert a single-axis displacement map.
warpkit.utilities.invert_displacement_field : NIfTI-aware wrapper.
)pbdoc",
          py::arg("displacement_field"), py::arg("origin"), py::arg("direction"), py::arg("spacing"),
          py::arg("iterations") = 50, py::arg("verbose") = false, py::return_value_policy::move);

    m.def("compute_jacobian_determinant", &compute_jacobian_determinant, R"pbdoc(
Compute the Jacobian determinant of a displacement field.

The determinant measures local volume change: 1 means no change, values below
1 mean compression and values above 1 mean expansion.

Parameters
----------
displacement_field : array_like of float64, shape (nx, ny, nz, 3)
    Displacement vectors in physical coordinates (normally mm). The last axis
    holds the components along the physical axes defined by `direction`.
origin : array_like of float64, shape (3,)
    Physical coordinates of voxel ``(0, 0, 0)``. Does not affect the result.
direction : array_like of float64, shape (3, 3)
    Direction cosines; column ``j`` is the physical direction of voxel axis
    ``j``.
spacing : array_like of float64, shape (3,)
    Voxel size along each voxel axis, in the same units as the displacements.

Returns
-------
numpy.ndarray of float64, shape (nx, ny, nz)
    Jacobian determinant at each voxel.

See Also
--------
warpkit.utilities.compute_jacobian_determinant : NIfTI-aware wrapper.

Notes
-----
The result is ``det(I + du/dx)``, where ``u`` is the displacement and ``x`` the
physical position, i.e. the volume change of the mapping ``x -> x + u(x)``
used by :func:`resample`. Derivatives are central differences between
neighboring voxels; at the edge of the volume the outermost value is
repeated.
)pbdoc",
          py::arg("displacement_field"), py::arg("origin"), py::arg("direction"), py::arg("spacing"),
          py::return_value_policy::move);

    m.def("resample", &resample, R"pbdoc(
Resample an image through a displacement field.

Each output voxel at physical point ``p`` takes the value of the input image at
``p + T(p)``, where ``T`` is the displacement field, interpolated with a
Lanczos windowed-sinc kernel (radius 5). Points that fall outside the input
image are set to 0.

Parameters
----------
input_image : array_like of float64, shape (nx, ny, nz)
    Image to resample.
input_origin : array_like of float64, shape (3,)
    Physical coordinates of the input's voxel ``(0, 0, 0)``.
input_direction : array_like of float64, shape (3, 3)
    Input direction cosines; column ``j`` is the physical direction of voxel
    axis ``j``.
input_spacing : array_like of float64, shape (3,)
    Input voxel size.
output_shape : array_like of float64, shape (3,)
    Number of voxels along each axis of the output grid (integer values).
output_origin : array_like of float64, shape (3,)
    Physical coordinates of the output's voxel ``(0, 0, 0)``.
output_direction : array_like of float64, shape (3, 3)
    Output direction cosines.
output_spacing : array_like of float64, shape (3,)
    Output voxel size.
transform : array_like of float64, shape (tx, ty, tz, 3)
    Displacement field ``T``: vectors in physical coordinates (normally mm),
    defined on its own grid. If that grid differs from the output grid,
    the field is linearly interpolated at the output points; points outside
    the field take the value at its nearest edge.
transform_origin : array_like of float64, shape (3,)
    Physical coordinates of the field's voxel ``(0, 0, 0)``.
transform_direction : array_like of float64, shape (3, 3)
    Field direction cosines.
transform_spacing : array_like of float64, shape (3,)
    Field voxel size.

Returns
-------
numpy.ndarray of float64, shape `output_shape`
    Resampled image on the output grid.

See Also
--------
warpkit.utilities.resample_image : NIfTI-aware wrapper.
)pbdoc",
          py::arg("input_image"), py::arg("input_origin"), py::arg("input_direction"), py::arg("input_spacing"),
          py::arg("output_shape"), py::arg("output_origin"), py::arg("output_direction"), py::arg("output_spacing"),
          py::arg("transform"), py::arg("transform_origin"), py::arg("transform_direction"),
          py::arg("transform_spacing"), py::return_value_policy::move);

    m.def("compute_hausdorff_distance", &compute_hausdorff_distance, R"pbdoc(
Compute the average Hausdorff distance between two images.

Each image is treated as a binary mask of its nonzero voxels. For every
nonzero voxel of one image, the distance to the nearest nonzero voxel of the
other image is measured; these distances are averaged in each direction, and
the two averages are averaged. This is less sensitive to outliers than the
classic (maximum) Hausdorff distance.

Parameters
----------
image1 : array_like of float64, shape (nx, ny, nz)
    First image; nonzero voxels are foreground.
image1_origin : array_like of float64, shape (3,)
    Physical coordinates of `image1`'s voxel ``(0, 0, 0)``.
image1_direction : array_like of float64, shape (3, 3)
    Direction cosines of `image1`.
image1_spacing : array_like of float64, shape (3,)
    Voxel size of `image1`.
image2 : array_like of float64, shape (nx, ny, nz)
    Second image; nonzero voxels are foreground. Must have the same shape as
    `image1`; reconcile differing image extents before calling this function.
image2_origin : array_like of float64, shape (3,)
    Physical coordinates of `image2`'s voxel ``(0, 0, 0)``.
image2_direction : array_like of float64, shape (3, 3)
    Direction cosines of `image2`.
image2_spacing : array_like of float64, shape (3,)
    Voxel size of `image2`.

Returns
-------
float
    Average Hausdorff distance, in the physical units of the geometry
    (normally mm).

Raises
------
RuntimeError
    If the two images are not on the same grid, or either has no nonzero
    voxels.

See Also
--------
warpkit.utilities.compute_hausdorff_distance : NIfTI-aware wrapper.
)pbdoc",
          py::arg("image1"), py::arg("image1_origin"), py::arg("image1_direction"), py::arg("image1_spacing"),
          py::arg("image2"), py::arg("image2_origin"), py::arg("image2_direction"), py::arg("image2_spacing"),
          py::return_value_policy::move);
}
