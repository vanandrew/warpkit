//! ROMEO phase unwrapping: a port of the algorithms behind ROMEO.jl's
//! `unwrap` and `voxelquality` (see README.md in this directory for
//! provenance and the parts deliberately left out).
//!
//! Volumes are column-major (Fortran-order) `f32` buffers, the layout Julia
//! and the bindings use. Edge weights are stored as a (3, nx, ny, nz)
//! column-major array: the weight of the edge from voxel `v` to its next
//! neighbour along axis `d` is at `d + 3 * v`.

mod algorithm;
mod priority_queue;
mod seed;
mod unwrap;
mod utility;
mod voxel_quality;
mod weights;

pub use unwrap::{Unwrap3dOptions, correct_global, unwrap_3d, unwrap_4d, unwrap_later_echoes};
pub use voxel_quality::voxel_quality;
pub use weights::{WeightInputs, calculate_weights_romeo};

/// Shape of a 3D volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
}

impl Dims {
    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }
}
