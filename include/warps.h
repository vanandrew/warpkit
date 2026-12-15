#ifndef WARPS_H
#define WARPS_H

// Warp kernels: displacement-field inversion, resampling through a
// displacement field, Jacobian determinant and Hausdorff distance.
//
// These replace the ITK 5.4 filters warpkit used to wrap
// (ModifiedInvertDisplacementFieldImageFilter / ComposeDisplacementFieldsImageFilter,
// WarpImageFilter with a Lanczos WindowedSincInterpolateImageFunction,
// DisplacementFieldJacobianDeterminantFilter, HausdorffDistanceImageFilter).
// Each follows the corresponding ITK algorithm step for step, including its
// boundary handling, and is checked against outputs recorded from the ITK
// build (tests/test_itk_reference.py).
//
// Conventions: every image is a Fortran-ordered NumPy array whose first three
// axes are voxel indices (i, j, k); a vector field has a trailing axis of 3
// components. Grid geometry (origin, direction, spacing) maps indices to LPS
// physical space (see warpkit/geometry.h), and displacement vectors are in
// that physical space, in mm.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "warpkit/geometry.h"
#include "warpkit/parallel.h"

namespace py = pybind11;

namespace warpkit {

using FArray = py::array_t<double, py::array::f_style | py::array::forcecast>;

constexpr double kPi = 3.14159265358979323846;

/**
 * @brief A read-only 3-component vector field stored component-major
 * (component c of voxel v at data[v + c * num_voxels]), the layout of a
 * Fortran-ordered (x, y, z, 3) array.
 */
struct VectorFieldView {
    const double* data;
    const Grid* grid;

    Vec3 at(std::ptrdiff_t offset) const {
        const std::ptrdiff_t n = grid->num_voxels();
        return {data[offset], data[offset + n], data[offset + 2 * n]};
    }
};

/**
 * @brief Trilinear interpolation of a vector field at a continuous index
 * (itk::VectorLinearInterpolateImageFunction). Neighbours outside the grid
 * are clamped to its edge. The caller checks the index is inside the grid.
 */
inline Vec3 interpolate_linear(const VectorFieldView& field, const Vec3& cindex) {
    const Grid& g = *field.grid;
    Index3 base;
    double distance[3];
    for (std::size_t dim = 0; dim < 3; ++dim) {
        base[dim] = floor_index(cindex[dim]);
        distance[dim] = cindex[dim] - static_cast<double>(base[dim]);
    }

    Vec3 output{0.0, 0.0, 0.0};
    double total_overlap{};
    for (unsigned int counter = 0; counter < 8; ++counter) {
        double overlap = 1.0;
        unsigned int upper = counter;
        Index3 neighbor;
        for (std::size_t dim = 0; dim < 3; ++dim) {
            if (upper & 1) {
                neighbor[dim] = std::min(base[dim] + 1, g.size[dim] - 1);
                overlap *= distance[dim];
            } else {
                neighbor[dim] = std::max(base[dim], std::ptrdiff_t{0});
                overlap *= 1.0 - distance[dim];
            }
            upper >>= 1;
        }
        if (overlap != 0.0) {
            const Vec3 value = field.at(g.offset(neighbor[0], neighbor[1], neighbor[2]));
            for (std::size_t k = 0; k < 3; ++k) {
                output[k] += overlap * value[k];
            }
            total_overlap += overlap;
        }
        if (total_overlap == 1.0) {
            break;
        }
    }
    return output;
}

/**
 * @brief Trilinear interpolation of a displacement field at a physical point,
 * as itk::WarpImageFilter samples a field that is not on the output grid.
 * Points beyond the field take the value at its nearest edge.
 */
inline Vec3 displacement_at_point(const VectorFieldView& field, const Vec3& point) {
    const Grid& g = *field.grid;
    const Vec3 cindex = g.point_to_continuous_index(point);
    Index3 base;
    double distance[3];
    for (std::size_t dim = 0; dim < 3; ++dim) {
        base[dim] = floor_index(cindex[dim]);
        const std::ptrdiff_t end = g.size[dim] - 1;
        if (base[dim] >= 0) {
            if (base[dim] < end) {
                distance[dim] = cindex[dim] - static_cast<double>(base[dim]);
            } else {
                base[dim] = end;
                distance[dim] = 0.0;
            }
        } else {
            base[dim] = 0;
            distance[dim] = 0.0;
        }
    }

    Vec3 output{0.0, 0.0, 0.0};
    double total_overlap = 0.0;
    for (unsigned int counter = 0; counter < 8; ++counter) {
        double overlap = 1.0;
        unsigned int upper = counter;
        Index3 neighbor;
        for (std::size_t dim = 0; dim < 3; ++dim) {
            if (upper & 1) {
                neighbor[dim] = base[dim] + 1;
                overlap *= distance[dim];
            } else {
                neighbor[dim] = base[dim];
                overlap *= 1.0 - distance[dim];
            }
            upper >>= 1;
        }
        // A neighbour past the edge only arises with zero overlap.
        if (overlap != 0.0) {
            const Vec3 value = field.at(g.offset(neighbor[0], neighbor[1], neighbor[2]));
            for (std::size_t k = 0; k < 3; ++k) {
                output[k] += overlap * value[k];
            }
            total_overlap += overlap;
        }
        if (total_overlap == 1.0) {
            break;
        }
    }
    return output;
}

/**
 * @brief Compose two displacement fields on the same grid
 * (itk::ComposeDisplacementFieldsImageFilter): out(x) = w(x) + d(x + w(x)),
 * with d taken as zero where x + w(x) leaves the grid.
 *
 * @param displacement d, the field sampled at the warped point
 * @param warping w, the field applied first
 * @param out composed field, same layout
 */
inline void compose_fields(const VectorFieldView& displacement, const VectorFieldView& warping, double* out) {
    const Grid& g = *warping.grid;
    const std::ptrdiff_t n = g.num_voxels();
    parallel_for(n, [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
        for (std::ptrdiff_t v = begin; v < end; ++v) {
            const Vec3 point1 = g.index_to_point(g.index_of(v));
            const Vec3 warp = warping.at(v);
            Vec3 point2;
            for (std::size_t d = 0; d < 3; ++d) {
                point2[d] = point1[d] + warp[d];
            }
            Vec3 disp{0.0, 0.0, 0.0};
            const Vec3 cindex = displacement.grid->point_to_continuous_index(point2);
            if (displacement.grid->is_inside(cindex)) {
                disp = interpolate_linear(displacement, cindex);
            }
            Vec3 point3;
            for (std::size_t d = 0; d < 3; ++d) {
                point3[d] = point2[d] + disp[d];
            }
            for (std::size_t d = 0; d < 3; ++d) {
                out[v + d * n] = point3[d] - point1[d];
            }
        }
    });
}

/**
 * @brief Iteratively invert a displacement field (the fixed-point scheme of
 * itk::InvertDisplacementFieldImageFilter, as modified for warpkit).
 *
 * Each iteration composes the field with the current inverse estimate and
 * steps the estimate against the residual, damped by epsilon and capped at
 * epsilon times the largest residual. Stops after `iterations` steps or once
 * the largest voxel-scaled residual is <= 0.1 or the mean is <= 0.001. The
 * inverse is pinned to zero on the outer face of the grid.
 *
 * @param field forward field, component-major
 * @param grid its grid
 * @param iterations maximum number of iterations
 * @param verbose print the residual each iteration
 * @param inverse output, component-major, 3 * grid.num_voxels() values
 */
inline void invert_field(const double* field, const Grid& grid, std::ptrdiff_t iterations, bool verbose,
                         double* inverse) {
    constexpr double max_error_tolerance = 0.1;
    constexpr double mean_error_tolerance = 0.001;

    const std::ptrdiff_t n = grid.num_voxels();
    std::fill(inverse, inverse + 3 * n, 0.0);
    if (n == 0) {
        return;
    }
    std::vector<double> composed(static_cast<std::size_t>(3 * n));
    std::vector<double> scaled_norm(static_cast<std::size_t>(n));

    Vec3 inverse_spacing;
    for (std::size_t d = 0; d < 3; ++d) {
        inverse_spacing[d] = 1.0 / grid.spacing[d];
    }

    const VectorFieldView forward{field, &grid};
    const VectorFieldView estimate{inverse, &grid};

    double max_error = std::numeric_limits<double>::max();
    double mean_error = std::numeric_limits<double>::max();
    std::ptrdiff_t iteration = 0;

    if (verbose) {
        std::cout << "Maximum number of iterations: " << iterations << std::endl;
        std::cout << "Max error tolerance threshold: " << max_error_tolerance << std::endl;
        std::cout << "Mean error tolerance threshold: " << mean_error_tolerance << std::endl;
    }

    // Per-chunk partial sums, combined in chunk order so the result does not
    // depend on thread scheduling.
    const std::ptrdiff_t num_slabs = std::max<std::ptrdiff_t>(grid.size[2], 1);
    std::vector<double> slab_sum(static_cast<std::size_t>(num_slabs));
    std::vector<double> slab_max(static_cast<std::size_t>(num_slabs));
    const std::ptrdiff_t slab_size = n / num_slabs;

    while (iteration++ < iterations && max_error > max_error_tolerance && mean_error > mean_error_tolerance) {
        if (verbose) {
            std::cout << "Iteration " << iteration - 1 << ": mean error norm = " << mean_error
                      << ", max error norm = " << max_error << std::endl;
        }

        // residual of the current estimate: composed = estimate o forward
        compose_fields(forward, estimate, composed.data());

        // voxel-scaled residual norm; negate the residual into the update
        parallel_for(num_slabs, [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
            for (std::ptrdiff_t s = begin; s < end; ++s) {
                double local_sum = 0.0;
                double local_max = 0.0;
                for (std::ptrdiff_t v = s * slab_size; v < (s + 1) * slab_size; ++v) {
                    double norm = 0.0;
                    for (std::size_t d = 0; d < 3; ++d) {
                        const double scaled = composed[v + d * n] * inverse_spacing[d];
                        const double squared = scaled * scaled;
                        norm += squared;
                    }
                    norm = std::sqrt(norm);
                    local_sum += norm;
                    if (local_max < norm) {
                        local_max = norm;
                    }
                    scaled_norm[v] = norm;
                    for (std::size_t d = 0; d < 3; ++d) {
                        composed[v + d * n] = -composed[v + d * n];
                    }
                }
                slab_sum[s] = local_sum;
                slab_max[s] = local_max;
            }
        });
        mean_error = 0.0;
        max_error = 0.0;
        for (std::ptrdiff_t s = 0; s < num_slabs; ++s) {
            mean_error += slab_sum[s];
            if (max_error < slab_max[s]) {
                max_error = slab_max[s];
            }
        }
        mean_error /= static_cast<double>(n);

        const double epsilon = (iteration == 1) ? 0.75 : 0.5;

        // step the estimate
        parallel_for(n, [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
            for (std::ptrdiff_t v = begin; v < end; ++v) {
                Vec3 update{composed[v], composed[v + n], composed[v + 2 * n]};
                const double norm = scaled_norm[v];
                if (norm > epsilon * max_error) {
                    const double scale = epsilon * max_error / norm;
                    for (std::size_t d = 0; d < 3; ++d) {
                        update[d] *= scale;
                    }
                }
                const Index3 index = grid.index_of(v);
                bool on_boundary = false;
                for (std::size_t d = 0; d < 3; ++d) {
                    if (index[d] == 0 || index[d] == grid.size[d] - 1) {
                        on_boundary = true;
                        break;
                    }
                }
                for (std::size_t d = 0; d < 3; ++d) {
                    const double step = update[d] * epsilon;
                    const double next = inverse[v + d * n] + step;
                    inverse[v + d * n] = on_boundary ? 0.0 : next;
                }
            }
        });
    }
}

/** Lanczos window of radius 5 (itk::Function::LanczosWindowFunction<5>). */
inline double lanczos5(double x) {
    if (x == 0.0) {
        return 1.0;
    }
    constexpr double factor = kPi / 5;
    const double z = factor * x;
    return std::sin(z) / z;
}

/** Normalised sinc, sin(pi x) / (pi x). */
inline double sinc(double x) {
    const double px = kPi * x;
    return (x == 0.0) ? 1.0 : std::sin(px) / px;
}

/**
 * @brief Lanczos-windowed sinc interpolation, radius 5, of a scalar image at a
 * continuous index (itk::WindowedSincInterpolateImageFunction with a constant
 * zero boundary). Sums the 10 x 10 x 10 neighbourhood in ITK's order.
 */
inline double interpolate_sinc(const double* image, const Grid& g, const Vec3& cindex) {
    constexpr std::ptrdiff_t radius = 5;
    constexpr std::ptrdiff_t window = 2 * radius;

    Index3 base;
    double distance[3];
    for (std::size_t dim = 0; dim < 3; ++dim) {
        base[dim] = floor_index(cindex[dim]);
        distance[dim] = cindex[dim] - static_cast<double>(base[dim]);
    }

    // weight[dim][i] is for the neighbour at offset i - (radius - 1)
    double weight[3][window];
    for (std::size_t dim = 0; dim < 3; ++dim) {
        double x = distance[dim] + static_cast<double>(radius);
        if (distance[dim] == 0.0) {
            for (std::ptrdiff_t i = 0; i < window; ++i) {
                weight[dim][i] = (i == radius - 1) ? 1.0 : 0.0;
            }
        } else {
            for (std::ptrdiff_t i = 0; i < window; ++i) {
                x -= 1.0;
                weight[dim][i] = lanczos5(x) * sinc(x);
            }
        }
    }

    const bool interior = base[0] - (radius - 1) >= 0 && base[0] + radius < g.size[0] &&
                          base[1] - (radius - 1) >= 0 && base[1] + radius < g.size[1] &&
                          base[2] - (radius - 1) >= 0 && base[2] + radius < g.size[2];

    double value{};
    for (std::ptrdiff_t i2 = 0; i2 < window; ++i2) {
        const std::ptrdiff_t k = base[2] + i2 - (radius - 1);
        for (std::ptrdiff_t i1 = 0; i1 < window; ++i1) {
            const std::ptrdiff_t j = base[1] + i1 - (radius - 1);
            for (std::ptrdiff_t i0 = 0; i0 < window; ++i0) {
                const std::ptrdiff_t i = base[0] + i0 - (radius - 1);
                double sample;
                if (interior || (i >= 0 && i < g.size[0] && j >= 0 && j < g.size[1] && k >= 0 && k < g.size[2])) {
                    sample = image[g.offset(i, j, k)];
                } else {
                    sample = 0.0;
                }
                sample *= weight[0][i0];
                sample *= weight[1][i1];
                sample *= weight[2][i2];
                value += sample;
            }
        }
    }
    return value;
}

/** Squared Euclidean distance transform along one line (Felzenszwalb &
 * Huttenlocher), sample positions q * spacing; infinite f marks no site. */
inline void distance_transform_1d(const double* f, std::ptrdiff_t n, double spacing, double* out,
                                  std::vector<std::ptrdiff_t>& v, std::vector<double>& z) {
    const double inf = std::numeric_limits<double>::infinity();
    std::ptrdiff_t k = -1;
    for (std::ptrdiff_t q = 0; q < n; ++q) {
        if (f[q] == inf) {
            continue;
        }
        const double xq = static_cast<double>(q) * spacing;
        double s = -inf;
        while (k >= 0) {
            const double xp = static_cast<double>(v[k]) * spacing;
            s = ((f[q] + xq * xq) - (f[v[k]] + xp * xp)) / (2.0 * (xq - xp));
            if (s <= z[k]) {
                --k;
            } else {
                break;
            }
        }
        ++k;
        v[k] = q;
        z[k] = (k == 0) ? -inf : s;
    }
    if (k < 0) {
        std::fill(out, out + n, inf);
        return;
    }
    const std::ptrdiff_t last = k;
    k = 0;
    for (std::ptrdiff_t q = 0; q < n; ++q) {
        const double xq = static_cast<double>(q) * spacing;
        while (k < last && z[k + 1] < xq) {
            ++k;
        }
        const double d = xq - static_cast<double>(v[k]) * spacing;
        out[q] = d * d + f[v[k]];
    }
}

/** Exact Euclidean distance (mm) from every voxel to the nearest nonzero voxel. */
inline std::vector<double> distance_map(const double* image, const Grid& g) {
    const std::ptrdiff_t n = g.num_voxels();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> d2(static_cast<std::size_t>(n));
    for (std::ptrdiff_t v = 0; v < n; ++v) {
        d2[v] = (image[v] != 0.0) ? 0.0 : inf;
    }
    const std::ptrdiff_t stride[3] = {1, g.size[0], g.size[0] * g.size[1]};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const std::ptrdiff_t len = g.size[axis];
        if (len == 0) {
            break;
        }
        const std::ptrdiff_t num_lines = n / len;
        const std::size_t a1 = (axis + 1) % 3;
        const std::size_t a2 = (axis + 2) % 3;
        parallel_for(num_lines, [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
            std::vector<double> line(static_cast<std::size_t>(len)), result(static_cast<std::size_t>(len));
            std::vector<std::ptrdiff_t> v(static_cast<std::size_t>(len));
            std::vector<double> z(static_cast<std::size_t>(len));
            for (std::ptrdiff_t l = begin; l < end; ++l) {
                const std::ptrdiff_t start = (l % g.size[a1]) * stride[a1] + (l / g.size[a1]) * stride[a2];
                for (std::ptrdiff_t q = 0; q < len; ++q) {
                    line[q] = d2[start + q * stride[axis]];
                }
                distance_transform_1d(line.data(), len, g.spacing[axis], result.data(), v, z);
                for (std::ptrdiff_t q = 0; q < len; ++q) {
                    d2[start + q * stride[axis]] = result[q];
                }
            }
        });
    }
    for (auto& value : d2) {
        value = std::sqrt(value);
    }
    return d2;
}

/** Mean, over the nonzero voxels of `image`, of the distance to the nearest
 * nonzero voxel of the other image (`distances`). */
inline double directed_average_distance(const double* image, const std::vector<double>& distances) {
    // Kahan-compensated, as ITK's CompensatedSummation
    double sum = 0.0;
    double compensation = 0.0;
    std::ptrdiff_t count = 0;
    for (std::size_t v = 0; v < distances.size(); ++v) {
        if (image[v] != 0.0) {
            const double y = std::max(distances[v], 0.0) - compensation;
            const double t = sum + y;
            compensation = (t - sum) - y;
            sum = t;
            ++count;
        }
    }
    if (count == 0) {
        throw std::runtime_error("pixelcount is equal to 0: an image has no nonzero voxels");
    }
    return sum / static_cast<double>(count);
}

}  // namespace warpkit

// Signal checking is intentionally a no-op on all builds. PyErr_CheckSignals()
// requires holding the GIL, which would block releasing it around the compute
// kernels. We trade in-call Ctrl+C interruptibility for GIL-free execution;
// SIGINT is still handled between the per-frame C++ calls dispatched from
// Python.
#define WARPKIT_CHECK_SIGNALS() ((void)0)

/**
 * @brief Invert a displacement map (a displacement along one physical axis)
 *
 * @param displacement_map 3D map, mm
 * @param origin grid origin
 * @param direction grid direction cosines (3x3)
 * @param spacing voxel size
 * @param axis physical axis (0, 1 or 2) the displacement is along
 * @param iterations maximum number of inversion iterations
 * @param verbose print the residual each iteration
 * @return the inverse map
 */
inline py::array_t<double, py::array::f_style> invert_displacement_map(
    warpkit::FArray displacement_map, warpkit::FArray origin, warpkit::FArray direction, warpkit::FArray spacing,
    ssize_t axis, ssize_t iterations, bool verbose) {
    if (axis < 0 || axis > 2) {
        throw std::invalid_argument("axis must be 0, 1, or 2");
    }
    if (displacement_map.ndim() != 3) {
        throw std::invalid_argument("displacement_map must be 3D");
    }
    const warpkit::Grid grid = warpkit::grid_from(displacement_map, origin, direction, spacing);
    const std::ptrdiff_t n = grid.num_voxels();

    py::array_t<double, py::array::f_style> inverted({grid.size[0], grid.size[1], grid.size[2]});
    double* out = inverted.mutable_data();
    const double* in = displacement_map.data();
    {
        // touches no Python object: let other Python threads run, e.g. to
        // invert several frames at once
        py::gil_scoped_release release;
        std::vector<double> field(static_cast<std::size_t>(3 * n), 0.0);
        std::copy(in, in + n, field.begin() + axis * n);
        std::vector<double> inverse(static_cast<std::size_t>(3 * n));
        warpkit::invert_field(field.data(), grid, iterations, verbose, inverse.data());
        std::copy(inverse.begin() + axis * n, inverse.begin() + (axis + 1) * n, out);
    }
    return inverted;
}

/**
 * @brief Compute the inverse of a displacement field
 *
 * @param displacement_field (x, y, z, 3) field, mm
 * @param origin grid origin
 * @param direction grid direction cosines (3x3)
 * @param spacing voxel size
 * @param iterations maximum number of inversion iterations
 * @param verbose print the residual each iteration
 * @return the inverse field
 */
inline py::array_t<double, py::array::f_style> invert_displacement_field(warpkit::FArray displacement_field,
                                                                         warpkit::FArray origin,
                                                                         warpkit::FArray direction,
                                                                         warpkit::FArray spacing, ssize_t iterations,
                                                                         bool verbose) {
    if (displacement_field.ndim() != 4 || displacement_field.shape(3) != 3) {
        throw std::invalid_argument("displacement_field must have shape (x, y, z, 3)");
    }
    const warpkit::Grid grid = warpkit::grid_from(displacement_field, origin, direction, spacing);

    py::array_t<double, py::array::f_style> inverted({grid.size[0], grid.size[1], grid.size[2], ssize_t{3}});
    double* out = inverted.mutable_data();
    const double* in = displacement_field.data();
    {
        py::gil_scoped_release release;
        warpkit::invert_field(in, grid, iterations, verbose, out);
    }
    return inverted;
}

/**
 * @brief Compute the Jacobian determinant of a displacement field
 *
 * Central differences in physical units (one-sided, and halved, at the grid
 * edge, as ITK's zero-flux Neumann boundary gives), det(I + du/dx).
 *
 * @param displacement_field (x, y, z, 3) field, mm
 * @param origin grid origin
 * @param direction grid direction cosines (3x3)
 * @param spacing voxel size
 * @return Jacobian determinant at each voxel
 */
inline py::array_t<double, py::array::f_style> compute_jacobian_determinant(warpkit::FArray displacement_field,
                                                                            warpkit::FArray origin,
                                                                            warpkit::FArray direction,
                                                                            warpkit::FArray spacing) {
    if (displacement_field.ndim() != 4 || displacement_field.shape(3) != 3) {
        throw std::invalid_argument("displacement_field must have shape (x, y, z, 3)");
    }
    const warpkit::Grid grid = warpkit::grid_from(displacement_field, origin, direction, spacing);
    const std::ptrdiff_t n = grid.num_voxels();
    for (std::size_t d = 0; d < 3; ++d) {
        if (grid.spacing[d] == 0.0) {
            throw std::invalid_argument("Image spacing in dimension " + std::to_string(d) + " is zero.");
        }
    }

    py::array_t<double, py::array::f_style> jacobian({grid.size[0], grid.size[1], grid.size[2]});
    double* out = jacobian.mutable_data();
    const double* in = displacement_field.data();
    {
        py::gil_scoped_release release;

        // Differentiating along voxel axes gives du/di = A D S for the physical
        // gradient A = du/dx; expressing each vector in the voxel-axis frame
        // (v = D^-1 u) and dividing by spacing gives D^-1 A D, whose
        // determinant with the identity added equals det(I + A).
        const warpkit::Mat3 inverse_direction = warpkit::inverse(grid.direction);
        std::vector<double> local(static_cast<std::size_t>(3 * n));
        warpkit::parallel_for(n, [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
            for (std::ptrdiff_t v = begin; v < end; ++v) {
                const double u0 = in[v], u1 = in[v + n], u2 = in[v + 2 * n];
                for (std::size_t r = 0; r < 3; ++r) {
                    local[v + r * n] =
                        inverse_direction[r][0] * u0 + inverse_direction[r][1] * u1 + inverse_direction[r][2] * u2;
                }
            }
        });

        double half_weight[3];
        for (std::size_t i = 0; i < 3; ++i) {
            const double weight = 1.0 / grid.spacing[i];
            half_weight[i] = 0.5 * weight;
        }

        warpkit::parallel_for(n, [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
            for (std::ptrdiff_t v = begin; v < end; ++v) {
                const warpkit::Index3 index = grid.index_of(v);
                double J[3][3];
                for (std::size_t i = 0; i < 3; ++i) {
                    warpkit::Index3 next = index, prev = index;
                    next[i] = std::min(index[i] + 1, grid.size[i] - 1);
                    prev[i] = std::max(index[i] - 1, std::ptrdiff_t{0});
                    const std::ptrdiff_t o_next = grid.offset(next[0], next[1], next[2]);
                    const std::ptrdiff_t o_prev = grid.offset(prev[0], prev[1], prev[2]);
                    for (std::size_t j = 0; j < 3; ++j) {
                        J[i][j] = half_weight[i] * (local[o_next + j * n] - local[o_prev + j * n]);
                    }
                    J[i][i] += 1.0;
                }
                out[v] = warpkit::det3(J[0], J[1], J[2]);
            }
        });
    }
    return jacobian;
}

/**
 * @brief Resample an image with a given transformation (displacement field)
 *
 * For each output voxel at x, samples the input at x + u(x), where u is the
 * displacement field (interpolated linearly when it is not on the output grid)
 * with Lanczos-windowed sinc interpolation; points off the input are 0.
 *
 * @return the resampled image on the output grid
 */
inline py::array_t<double, py::array::f_style> resample(
    warpkit::FArray input_image, warpkit::FArray input_origin, warpkit::FArray input_direction,
    warpkit::FArray input_spacing, warpkit::FArray output_shape, warpkit::FArray output_origin,
    warpkit::FArray output_direction, warpkit::FArray output_spacing, warpkit::FArray transform,
    warpkit::FArray transform_origin, warpkit::FArray transform_direction, warpkit::FArray transform_spacing) {
    if (input_image.ndim() != 3) {
        throw std::invalid_argument("input_image must be 3D");
    }
    if (transform.ndim() != 4 || transform.shape(3) != 3) {
        throw std::invalid_argument("transform must have shape (x, y, z, 3)");
    }
    if (transform.shape(0) == 0 || transform.shape(1) == 0 || transform.shape(2) == 0) {
        // There would be no displacement to sample: clamping to the field's
        // edge would index outside it.
        throw std::invalid_argument("transform must not be empty");
    }
    if (output_shape.size() != 3) {
        throw std::invalid_argument("output_shape must have 3 elements");
    }
    const warpkit::Grid input_grid = warpkit::grid_from(input_image, input_origin, input_direction, input_spacing);
    const warpkit::Grid field_grid =
        warpkit::grid_from(transform, transform_origin, transform_direction, transform_spacing);
    const double* shape = output_shape.data();
    const warpkit::Grid output_grid(
        {static_cast<std::ptrdiff_t>(shape[0]), static_cast<std::ptrdiff_t>(shape[1]),
         static_cast<std::ptrdiff_t>(shape[2])},
        warpkit::vec3_from(output_origin, "output_origin"), warpkit::mat3_from(output_direction, "output_direction"),
        warpkit::vec3_from(output_spacing, "output_spacing"));

    py::array_t<double, py::array::f_style> output_array({output_grid.size[0], output_grid.size[1], output_grid.size[2]});
    double* out = output_array.mutable_data();
    const double* image = input_image.data();
    const warpkit::VectorFieldView field{transform.data(), &field_grid};
    {
        py::gil_scoped_release release;

        // When the field shares the output grid (within ITK's default 1e-6
        // tolerances) and covers it, read it by index instead of interpolating.
        bool same_grid = output_grid.same_geometry(field_grid, 1e-6 * output_grid.spacing[0], 1e-6);
        for (std::size_t d = 0; d < 3; ++d) {
            same_grid = same_grid && output_grid.size[d] <= field_grid.size[d];
        }

        warpkit::parallel_for(output_grid.num_voxels(), [&](std::ptrdiff_t begin, std::ptrdiff_t end) {
            for (std::ptrdiff_t v = begin; v < end; ++v) {
                const warpkit::Index3 index = output_grid.index_of(v);
                warpkit::Vec3 point = output_grid.index_to_point(index);
                const warpkit::Vec3 displacement =
                    same_grid ? field.at(field_grid.offset(index[0], index[1], index[2]))
                              : warpkit::displacement_at_point(field, point);
                for (std::size_t j = 0; j < 3; ++j) {
                    point[j] += displacement[j];
                }
                const warpkit::Vec3 cindex = input_grid.point_to_continuous_index(point);
                out[v] = input_grid.is_inside(cindex) ? warpkit::interpolate_sinc(image, input_grid, cindex) : 0.0;
            }
        });
    }
    return output_array;
}

/**
 * @brief Average Hausdorff distance between the nonzero voxels of two images
 * on the same grid: the mean of the two directed average distances, in mm.
 */
inline double compute_hausdorff_distance(warpkit::FArray image1, warpkit::FArray image1_origin,
                                         warpkit::FArray image1_direction, warpkit::FArray image1_spacing,
                                         warpkit::FArray image2, warpkit::FArray image2_origin,
                                         warpkit::FArray image2_direction, warpkit::FArray image2_spacing) {
    if (image1.ndim() != 3 || image2.ndim() != 3) {
        throw std::invalid_argument("images must be 3D");
    }
    const warpkit::Grid grid1 = warpkit::grid_from(image1, image1_origin, image1_direction, image1_spacing);
    const warpkit::Grid grid2 = warpkit::grid_from(image2, image2_origin, image2_direction, image2_spacing);
    if (grid1.size != grid2.size || !grid1.same_geometry(grid2, 1e-6 * grid1.spacing[0], 1e-6)) {
        throw std::runtime_error("Inputs do not occupy the same physical space!");
    }
    const double* a = image1.data();
    const double* b = image2.data();
    py::gil_scoped_release release;
    const std::vector<double> distance_to_b = warpkit::distance_map(b, grid2);
    const std::vector<double> distance_to_a = warpkit::distance_map(a, grid1);
    const double ab = warpkit::directed_average_distance(a, distance_to_b);
    const double ba = warpkit::directed_average_distance(b, distance_to_a);
    return (ab + ba) * 0.5;
}

#endif
