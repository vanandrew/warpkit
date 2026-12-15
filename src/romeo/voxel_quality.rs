use super::Dims;
use super::weights::{WeightInputs, calculate_weights_romeo_raw};
use crate::error::{Error, Result};

/// Per-voxel quality map from multi-echo phase: a port of `voxelquality()`
/// and the 4D `calculateweights` dispatch in ROMEO.jl src/voxelquality.jl.
///
/// `phase4d` (and `mag4d`, if given) is (nx, ny, nz, ne) column-major with
/// ne >= 2; `tes` has ne entries. The first echo is the template and the
/// second feeds the phase-gradient-coherence term (the Julia defaults). Each
/// voxel's value is the mean of the raw weights of its three forward and
/// three backward edges, in [0, 1].
pub fn voxel_quality(
    phase4d: &[f32],
    dims: Dims,
    ne: usize,
    tes: &[f32],
    mag4d: Option<&[f32]>,
) -> Result<Vec<f32>> {
    if ne < 2 {
        return Err(Error::Value("voxel_quality: need at least 2 echoes".into()));
    }
    let Dims { nx, ny, .. } = dims;
    let vol = dims.len();
    let phase_t = &phase4d[..vol];
    let phase2 = &phase4d[vol..2 * vol];
    let inputs = WeightInputs {
        mag: mag4d.map(|m| &m[..vol]),
        phase2: Some((phase2, [tes[0], tes[1]])),
        mask: None,
    };
    let w = calculate_weights_romeo_raw(phase_t, dims, inputs);

    // Each voxel sums its three forward edges, then the forward edge of its
    // previous neighbour along x, y and z (its backward edges), in that order.
    let mut qmap = vec![0.0f32; vol];
    for k in 0..dims.nz {
        for j in 0..ny {
            for i in 0..nx {
                let idx = i + nx * (j + ny * k);
                let mut q = w[3 * idx] + w[1 + 3 * idx] + w[2 + 3 * idx];
                if i > 0 {
                    q += w[3 * (idx - 1)];
                }
                if j > 0 {
                    q += w[1 + 3 * (idx - nx)];
                }
                if k > 0 {
                    q += w[2 + 3 * (idx - nx * ny)];
                }
                qmap[idx] = q / 6.0;
            }
        }
    }
    Ok(qmap)
}
