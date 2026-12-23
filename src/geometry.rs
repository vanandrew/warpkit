//! Image-grid geometry for the warp kernels: 3x3 matrix helpers and the
//! index <-> physical-point mapping of a voxel grid.
//!
//! The arithmetic deliberately follows the expression structure of the ITK 5.4
//! code for the same operations (itk::ImageBase, itk::Matrix, vnl_det),
//! statement by statement and in the same evaluation order, so results stay
//! comparable to the ITK reference outputs. Rust never fuses a multiply and
//! an add on its own, so every platform rounds the same way.

use crate::error::{Error, Result};

pub type Vec3 = [f64; 3];
pub type Index3 = [isize; 3];
/// Row-major 3x3 matrix.
pub type Mat3 = [[f64; 3]; 3];

/// Determinant of a 3x3 matrix given by rows, in vnl_det's term order.
#[inline]
pub fn det3_rows(row0: &[f64; 3], row1: &[f64; 3], row2: &[f64; 3]) -> f64 {
    row0[0] * row1[1] * row2[2] - row0[0] * row2[1] * row1[2] - row1[0] * row0[1] * row2[2]
        + row1[0] * row2[1] * row0[2]
        + row2[0] * row0[1] * row1[2]
        - row2[0] * row1[1] * row0[2]
}

#[inline]
pub fn det3(a: &Mat3) -> f64 {
    det3_rows(&a[0], &a[1], &a[2])
}

/// Inverse of a 3x3 matrix by the adjugate. Fails on a singular matrix.
pub fn inverse(a: &Mat3) -> Result<Mat3> {
    let det = det3(a);
    if det == 0.0 {
        return Err(Error::Value("Singular matrix. Determinant is 0.".into()));
    }
    let mut inv = [[0.0; 3]; 3];
    inv[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det;
    inv[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det;
    inv[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det;
    inv[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det;
    inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det;
    inv[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det;
    inv[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det;
    inv[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det;
    inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det;
    Ok(inv)
}

/// Matrix-vector product, accumulated as itk::Matrix::operator*(Vector) does.
#[inline]
pub fn mul(a: &Mat3, v: &Vec3) -> Vec3 {
    let mut result = [0.0; 3];
    for r in 0..3 {
        let mut sum = 0.0;
        for c in 0..3 {
            sum += a[r][c] * v[c];
        }
        result[r] = sum;
    }
    result
}

/// floor() to an integer index, as itk::Math::Floor computes it.
#[inline]
pub fn floor_index(x: f64) -> isize {
    let r = x as isize;
    if x >= 0.0 || x == r as f64 { r } else { r - 1 }
}

/// A 3D voxel grid: size plus the origin, spacing and direction cosines that
/// place voxel indices in physical (LPS, mm) space.
#[derive(Clone, Debug)]
pub struct Grid {
    pub size: Index3,
    pub origin: Vec3,
    pub spacing: Vec3,
    pub direction: Mat3,
    /// direction * diag(spacing)
    pub index_to_physical: Mat3,
    /// its inverse
    pub physical_to_index: Mat3,
}

impl Grid {
    pub fn new(size: Index3, origin: Vec3, direction: Mat3, spacing: Vec3) -> Result<Grid> {
        if size.iter().any(|&s| s < 0) {
            return Err(Error::Value("grid size must be non-negative".into()));
        }
        let mut index_to_physical = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                index_to_physical[i][j] = direction[i][j] * spacing[j];
            }
        }
        let physical_to_index = inverse(&index_to_physical)?;
        Ok(Grid {
            size,
            origin,
            spacing,
            direction,
            index_to_physical,
            physical_to_index,
        })
    }

    #[inline]
    pub fn num_voxels(&self) -> usize {
        (self.size[0] * self.size[1] * self.size[2]) as usize
    }

    /// Linear (Fortran-order) offset of a voxel.
    #[inline]
    pub fn offset(&self, i: isize, j: isize, k: isize) -> usize {
        (i + self.size[0] * (j + self.size[1] * k)) as usize
    }

    #[inline]
    pub fn offset_of(&self, index: &Index3) -> usize {
        self.offset(index[0], index[1], index[2])
    }

    #[inline]
    pub fn index_of(&self, offset: usize) -> Index3 {
        let offset = offset as isize;
        let i = offset % self.size[0];
        let jk = offset / self.size[0];
        [i, jk % self.size[1], jk / self.size[1]]
    }

    /// Physical position of a voxel center
    /// (itk::ImageBase::TransformIndexToPhysicalPoint).
    #[inline]
    pub fn index_to_point(&self, index: &Index3) -> Vec3 {
        let mut point = [0.0; 3];
        for i in 0..3 {
            point[i] = self.origin[i];
            for j in 0..3 {
                point[i] += self.index_to_physical[i][j] * index[j] as f64;
            }
        }
        point
    }

    /// Continuous voxel index of a physical point
    /// (itk::ImageBase::TransformPhysicalPointToContinuousIndex).
    #[inline]
    pub fn point_to_continuous_index(&self, point: &Vec3) -> Vec3 {
        let mut cvector = [0.0; 3];
        for k in 0..3 {
            cvector[k] = point[k] - self.origin[k];
        }
        mul(&self.physical_to_index, &cvector)
    }

    /// Whether a continuous index lies within half a voxel of the grid
    /// (itk::ImageFunction::IsInsideBuffer). NaN is outside.
    #[inline]
    pub fn is_inside(&self, cindex: &Vec3) -> bool {
        for d in 0..3 {
            let start = -0.5;
            let end = (self.size[d] - 1) as f64 + 0.5;
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(cindex[d] >= start && cindex[d] < end) {
                return false;
            }
        }
        true
    }

    /// Whether the two grids have the same voxels, to the last bit.
    pub fn is_identical(&self, other: &Grid) -> bool {
        self.size == other.size
            && self.origin == other.origin
            && self.spacing == other.spacing
            && self.direction == other.direction
    }

    pub fn same_geometry(
        &self,
        other: &Grid,
        coordinate_tolerance: f64,
        direction_tolerance: f64,
    ) -> bool {
        for d in 0..3 {
            if (self.origin[d] - other.origin[d]).abs() > coordinate_tolerance
                || (self.spacing[d] - other.spacing[d]).abs() > coordinate_tolerance
            {
                return false;
            }
            for e in 0..3 {
                if (self.direction[d][e] - other.direction[d][e]).abs() > direction_tolerance {
                    return false;
                }
            }
        }
        true
    }
}
