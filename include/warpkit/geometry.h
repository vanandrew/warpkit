#ifndef WARPKIT_GEOMETRY_H
#define WARPKIT_GEOMETRY_H

// Image-grid geometry for the warp kernels: 3x3 matrix helpers and the
// index <-> physical-point mapping of a voxel grid.
//
// The arithmetic deliberately follows the expression structure of the ITK 5.4
// code these kernels replaced (itk::ImageBase, itk::Matrix, vnl_det), statement
// by statement, so that a compiler that contracts multiply-adds does so in the
// same places and results stay comparable to the ITK reference outputs.

#include <pybind11/numpy.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace warpkit {

namespace py = pybind11;

using Vec3 = std::array<double, 3>;
using Index3 = std::array<std::ptrdiff_t, 3>;

/** Row-major 3x3 matrix. */
struct Mat3 {
    double m[3][3]{};

    const double* operator[](std::size_t r) const { return m[r]; }
    double* operator[](std::size_t r) { return m[r]; }
};

/** Determinant of a 3x3 matrix, in vnl_det's term order. */
inline double det3(const double* row0, const double* row1, const double* row2) {
    return +row0[0] * row1[1] * row2[2] - row0[0] * row2[1] * row1[2] - row1[0] * row0[1] * row2[2] +
           row1[0] * row2[1] * row0[2] + row2[0] * row0[1] * row1[2] - row2[0] * row1[1] * row0[2];
}

inline double det3(const Mat3& a) { return det3(a[0], a[1], a[2]); }

/** Inverse of a 3x3 matrix by the adjugate. Throws on a singular matrix. */
inline Mat3 inverse(const Mat3& a) {
    const double det = det3(a);
    if (det == 0.0) {
        throw std::invalid_argument("Singular matrix. Determinant is 0.");
    }
    Mat3 inv;
    inv[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det;
    inv[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det;
    inv[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det;
    inv[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det;
    inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det;
    inv[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det;
    inv[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det;
    inv[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det;
    inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det;
    return inv;
}

/** Matrix-vector product, accumulated as itk::Matrix::operator*(Vector) does. */
inline Vec3 mul(const Mat3& a, const Vec3& v) {
    Vec3 result;
    for (std::size_t r = 0; r < 3; ++r) {
        double sum{};
        for (std::size_t c = 0; c < 3; ++c) {
            sum += a[r][c] * v[c];
        }
        result[r] = sum;
    }
    return result;
}

/** floor() to an integer index, as itk::Math::Floor computes it. */
inline std::ptrdiff_t floor_index(double x) {
    const auto r = static_cast<std::ptrdiff_t>(x);
    return (x >= 0.0) ? r : (x == static_cast<double>(r) ? r : r - 1);
}

/**
 * @brief A 3D voxel grid: size plus the origin, spacing and direction cosines
 * that place voxel indices in physical (LPS, mm) space.
 */
struct Grid {
    Index3 size{};
    Vec3 origin{};
    Vec3 spacing{};
    Mat3 direction;
    Mat3 index_to_physical;  // direction * diag(spacing)
    Mat3 physical_to_index;  // its inverse

    Grid() = default;

    Grid(const Index3& size_, const Vec3& origin_, const Mat3& direction_, const Vec3& spacing_)
        : size(size_), origin(origin_), spacing(spacing_), direction(direction_) {
        for (std::size_t d = 0; d < 3; ++d) {
            if (size[d] < 0) {
                throw std::invalid_argument("grid size must be non-negative");
            }
        }
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                index_to_physical[i][j] = direction[i][j] * spacing[j];
            }
        }
        physical_to_index = inverse(index_to_physical);
    }

    std::ptrdiff_t num_voxels() const { return size[0] * size[1] * size[2]; }

    /** Linear (Fortran-order) offset of a voxel. */
    std::ptrdiff_t offset(std::ptrdiff_t i, std::ptrdiff_t j, std::ptrdiff_t k) const {
        return i + size[0] * (j + size[1] * k);
    }

    Index3 index_of(std::ptrdiff_t offset) const {
        const std::ptrdiff_t i = offset % size[0];
        const std::ptrdiff_t jk = offset / size[0];
        return {i, jk % size[1], jk / size[1]};
    }

    /** Physical position of a voxel center (itk::ImageBase::TransformIndexToPhysicalPoint). */
    Vec3 index_to_point(const Index3& index) const {
        Vec3 point;
        for (std::size_t i = 0; i < 3; ++i) {
            point[i] = origin[i];
            for (std::size_t j = 0; j < 3; ++j) {
                point[i] += index_to_physical[i][j] * static_cast<double>(index[j]);
            }
        }
        return point;
    }

    /** Continuous voxel index of a physical point
     * (itk::ImageBase::TransformPhysicalPointToContinuousIndex). */
    Vec3 point_to_continuous_index(const Vec3& point) const {
        Vec3 cvector;
        for (std::size_t k = 0; k < 3; ++k) {
            cvector[k] = point[k] - origin[k];
        }
        return mul(physical_to_index, cvector);
    }

    /** Whether a continuous index lies within half a voxel of the grid
     * (itk::ImageFunction::IsInsideBuffer). NaN is outside. */
    bool is_inside(const Vec3& cindex) const {
        for (std::size_t d = 0; d < 3; ++d) {
            const double start = -0.5;
            const double end = static_cast<double>(size[d] - 1) + 0.5;
            if (!(cindex[d] >= start && cindex[d] < end)) {
                return false;
            }
        }
        return true;
    }

    bool same_geometry(const Grid& other, double coordinate_tolerance, double direction_tolerance) const {
        for (std::size_t d = 0; d < 3; ++d) {
            if (std::abs(origin[d] - other.origin[d]) > coordinate_tolerance ||
                std::abs(spacing[d] - other.spacing[d]) > coordinate_tolerance) {
                return false;
            }
            for (std::size_t e = 0; e < 3; ++e) {
                if (std::abs(direction[d][e] - other.direction[d][e]) > direction_tolerance) {
                    return false;
                }
            }
        }
        return true;
    }
};

/** Read a length-3 vector argument. */
inline Vec3 vec3_from(const py::array_t<double, py::array::f_style>& a, const char* name) {
    if (a.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must have 3 elements");
    }
    const double* p = a.data();
    return {p[0], p[1], p[2]};
}

/** Read a 3x3 matrix argument (Fortran-ordered: element (i, j) at i + 3 j). */
inline Mat3 mat3_from(const py::array_t<double, py::array::f_style>& a, const char* name) {
    if (a.ndim() != 2 || a.shape(0) != 3 || a.shape(1) != 3) {
        throw std::invalid_argument(std::string(name) + " must be a 3x3 matrix");
    }
    const double* p = a.data();
    Mat3 m;
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            m[i][j] = p[i + 3 * j];
        }
    }
    return m;
}

/** Build a grid from an array's leading three dimensions and its geometry arguments. */
inline Grid grid_from(const py::array& image, const py::array_t<double, py::array::f_style>& origin,
                      const py::array_t<double, py::array::f_style>& direction,
                      const py::array_t<double, py::array::f_style>& spacing) {
    if (image.ndim() < 3) {
        throw std::invalid_argument("image must have at least 3 dimensions");
    }
    return Grid({image.shape(0), image.shape(1), image.shape(2)}, vec3_from(origin, "origin"),
                mat3_from(direction, "direction"), vec3_from(spacing, "spacing"));
}

}  // namespace warpkit

#endif
