//! Binary morphology on 3D masks: erosion, dilation, hole filling and the
//! largest connected component.
//!
//! These replace the scipy.ndimage / scikit-image calls MEDIC makes for every
//! frame's brain mask. Each result is a set of voxels defined by the
//! operation, so it is identical to scipy's and scikit-image's whatever order
//! the voxels are visited in; the one choice left, which of several equally
//! large components is "largest", follows scikit-image's labelling (the
//! component that comes first in C order).
//!
//! Masks are Fortran-ordered: voxel `(x, y, z)` is at `x + nx * (y + ny * z)`.
//! Neighbourhoods are those of `scipy.ndimage.generate_binary_structure(3,
//! connectivity)`: every offset whose coordinates are each -1, 0 or 1 and
//! whose number of nonzero coordinates is at most `connectivity` (1: 6
//! neighbours, 2: 18, 3: 26).

use crate::error::Error;

/// Voxel counts along x, y and z.
pub type Dims = [usize; 3];

/// The nonzero offsets of `generate_binary_structure(3, connectivity)`.
fn neighbour_offsets(connectivity: u32) -> Vec<[isize; 3]> {
    let mut offsets = Vec::with_capacity(26);
    for dz in -1..=1isize {
        for dy in -1..=1isize {
            for dx in -1..=1isize {
                let order = dx.unsigned_abs() + dy.unsigned_abs() + dz.unsigned_abs();
                if order != 0 && order <= connectivity as usize {
                    offsets.push([dx, dy, dz]);
                }
            }
        }
    }
    offsets
}

fn check(len: usize, dims: Dims, connectivity: u32) -> Result<(), Error> {
    if !(1..=3).contains(&connectivity) {
        return Err(Error::Value("connectivity must be 1, 2, or 3".into()));
    }
    if dims[0] * dims[1] * dims[2] != len {
        return Err(Error::Value("mask size does not match its shape".into()));
    }
    Ok(())
}

/// A mask's grid with a one-voxel margin on every side, so that every
/// neighbour of a voxel of the mask is in the padded array and the kernels
/// step between neighbours by flat offsets without bounds checks.
struct Padded {
    dims: Dims,
    /// Strides of the padded array along y and z (x is 1).
    sy: usize,
    sz: usize,
    /// Flat offsets of the neighbours in the padded array.
    deltas: Vec<isize>,
}

impl Padded {
    fn new(dims: Dims, connectivity: u32) -> Self {
        let sy = dims[0] + 2;
        let sz = sy * (dims[1] + 2);
        let deltas = neighbour_offsets(connectivity)
            .iter()
            .map(|o| o[0] + o[1] * sy as isize + o[2] * sz as isize)
            .collect();
        Padded {
            dims,
            sy,
            sz,
            deltas,
        }
    }

    fn len(&self) -> usize {
        self.sz * (self.dims[2] + 2)
    }

    /// Padded index of mask voxel `(x, y, z)`.
    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (x + 1) + (y + 1) * self.sy + (z + 1) * self.sz
    }

    /// Padded index of the first voxel of each row (fixed y, z) of the mask.
    fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        let [_, ny, nz] = self.dims;
        (0..nz).flat_map(move |z| (0..ny).map(move |y| self.index(0, y, z)))
    }

    /// The mask as 0/1 bytes, with the margin set to `margin`.
    fn pad(&self, mask: &[bool], margin: bool) -> Vec<u8> {
        let mut padded = vec![u8::from(margin); self.len()];
        let nx = self.dims[0];
        for (row, start) in mask.chunks_exact(nx).zip(self.rows()) {
            for (dst, &src) in padded[start..start + nx].iter_mut().zip(row) {
                *dst = u8::from(src);
            }
        }
        padded
    }

    /// The mask voxels of a padded array, through `keep`.
    fn unpad<T: Copy>(&self, padded: &[T], keep: impl Fn(T) -> bool) -> Vec<bool> {
        let nx = self.dims[0];
        let mut mask = Vec::with_capacity(nx * self.dims[1] * self.dims[2]);
        for start in self.rows() {
            mask.extend(padded[start..start + nx].iter().map(|&v| keep(v)));
        }
        mask
    }
}

/// One erosion (`ERODE`) or dilation pass over the mask voxels: each becomes
/// the AND (erosion) or OR (dilation) of itself and its neighbours. The
/// margin is left as it is, so it stands for the voxels outside the array.
fn sweep<const ERODE: bool>(grid: &Padded, src: &[u8], dst: &mut [u8]) {
    let nx = grid.dims[0];
    for start in grid.rows() {
        let out = &mut dst[start..start + nx];
        out.copy_from_slice(&src[start..start + nx]);
        for &delta in &grid.deltas {
            let from = start.wrapping_add_signed(delta);
            let neighbours = &src[from..from + nx];
            if ERODE {
                out.iter_mut().zip(neighbours).for_each(|(o, &n)| *o &= n);
            } else {
                out.iter_mut().zip(neighbours).for_each(|(o, &n)| *o |= n);
            }
        }
    }
}

fn repeat_sweep<const ERODE: bool>(
    mask: &[bool],
    dims: Dims,
    connectivity: u32,
    iterations: usize,
    margin: bool,
) -> Vec<bool> {
    let grid = Padded::new(dims, connectivity);
    let mut current = grid.pad(mask, margin);
    // the margin of both buffers holds `margin` throughout
    let mut next = current.clone();
    for _ in 0..iterations {
        sweep::<ERODE>(&grid, &current, &mut next);
        std::mem::swap(&mut current, &mut next);
    }
    grid.unpad(&current, |v| v != 0)
}

/// `scipy.ndimage.binary_erosion(mask, generate_binary_structure(3,
/// connectivity), iterations, border_value=border_value)`.
pub fn binary_erosion(
    mask: &[bool],
    dims: Dims,
    connectivity: u32,
    iterations: usize,
    border_value: bool,
) -> Result<Vec<bool>, Error> {
    check(mask.len(), dims, connectivity)?;
    if mask.is_empty() {
        // a zero-size axis: nothing to do (and no rows to pad)
        return Ok(Vec::new());
    }
    Ok(repeat_sweep::<true>(
        mask,
        dims,
        connectivity,
        iterations,
        border_value,
    ))
}

/// `scipy.ndimage.binary_dilation(mask, generate_binary_structure(3,
/// connectivity), iterations)` (border value 0).
pub fn binary_dilation(
    mask: &[bool],
    dims: Dims,
    connectivity: u32,
    iterations: usize,
) -> Result<Vec<bool>, Error> {
    check(mask.len(), dims, connectivity)?;
    if mask.is_empty() {
        // a zero-size axis: nothing to do (and no rows to pad)
        return Ok(Vec::new());
    }
    Ok(repeat_sweep::<false>(
        mask,
        dims,
        connectivity,
        iterations,
        false,
    ))
}

/// Mark `seed` and every voxel connected to it through voxels whose state
/// is `from` with the state `to`, in a padded state array whose margin is
/// never `from`. Returns how many were marked.
fn flood(
    grid: &Padded,
    stack: &mut Vec<usize>,
    state: &mut [u8],
    from: u8,
    to: u8,
    seed: usize,
) -> usize {
    state[seed] = to;
    stack.push(seed);
    let mut count = 0;
    while let Some(p) = stack.pop() {
        count += 1;
        for &delta in &grid.deltas {
            // p is a mask voxel, so its neighbour q is in the padded array
            let q = p.wrapping_add_signed(delta);
            if state[q] == from {
                state[q] = to;
                stack.push(q);
            }
        }
    }
    count
}

/// `scipy.ndimage.binary_fill_holes(mask, generate_binary_structure(3,
/// connectivity))`: background voxels not connected to the outside of the
/// array through background become foreground.
pub fn fill_holes(mask: &[bool], dims: Dims, connectivity: u32) -> Result<Vec<bool>, Error> {
    check(mask.len(), dims, connectivity)?;
    if mask.is_empty() {
        // a zero-size axis: nothing to do (and no rows to pad)
        return Ok(Vec::new());
    }
    let [nx, ny, nz] = dims;
    let grid = Padded::new(dims, connectivity);
    // states: 0 background, 1 foreground (and the margin, which keeps the
    // flood inside the array), 2 background reached from outside. Every
    // structure has the face offsets, so the outside touches every voxel on
    // a face: flood the background from those.
    const REACHED: u8 = 2;
    let mut state = grid.pad(mask, true);
    let mut stack = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            let inner_row = y > 0 && z > 0 && y + 1 < ny && z + 1 < nz;
            for x in 0..nx {
                if inner_row && x > 0 && x + 1 < nx {
                    continue;
                }
                let p = grid.index(x, y, z);
                if state[p] == 0 {
                    flood(&grid, &mut stack, &mut state, 0, REACHED, p);
                }
            }
        }
    }
    Ok(grid.unpad(&state, |v| v != REACHED))
}

/// The largest connected component of `mask`, as
/// `skimage.measure.label(mask, connectivity=connectivity)` labels it: among
/// equally large components, the one whose first voxel in C order (z
/// fastest) comes first. All false when `mask` is.
pub fn largest_component(mask: &[bool], dims: Dims, connectivity: u32) -> Result<Vec<bool>, Error> {
    check(mask.len(), dims, connectivity)?;
    if mask.is_empty() {
        // a zero-size axis: nothing to do (and no rows to pad)
        return Ok(Vec::new());
    }
    let [nx, ny, nz] = dims;
    let grid = Padded::new(dims, connectivity);
    // states: 0 background and margin, 1 foreground not yet visited,
    // 2 visited, 3 visited again while breaking a tie, 4 the chosen component
    const VISITED: u8 = 2;
    const SEEN: u8 = 3;
    const CHOSEN: u8 = 4;
    let mut state = grid.pad(mask, false);
    let mut stack = Vec::new();
    // (size, seed) of each component, in the order found
    let mut components: Vec<(usize, usize)> = Vec::new();
    for start in grid.rows() {
        for p in start..start + nx {
            if state[p] == 1 {
                let size = flood(&grid, &mut stack, &mut state, 1, VISITED, p);
                components.push((size, p));
            }
        }
    }
    let Some(&(largest, mut seed)) = components.iter().max_by_key(|c| c.0) else {
        return Ok(vec![false; mask.len()]);
    };
    let mut chosen_state = VISITED;
    if components.iter().filter(|c| c.0 == largest).count() > 1 {
        // a tie: skimage numbers components in the C order of their first
        // voxels, so take the first largest one met scanning in C order
        'scan: for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let p = grid.index(x, y, z);
                    if state[p] == VISITED
                        && flood(&grid, &mut stack, &mut state, VISITED, SEEN, p) == largest
                    {
                        (seed, chosen_state) = (p, SEEN);
                        break 'scan;
                    }
                }
            }
        }
    }
    flood(&grid, &mut stack, &mut state, chosen_state, CHOSEN, seed);
    Ok(grid.unpad(&state, |v| v == CHOSEN))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_match_generate_binary_structure() {
        assert_eq!(neighbour_offsets(1).len(), 6);
        assert_eq!(neighbour_offsets(2).len(), 18);
        assert_eq!(neighbour_offsets(3).len(), 26);
    }

    #[test]
    fn erosion_and_dilation_of_a_single_voxel() {
        let dims = [5, 5, 5];
        let mut mask = vec![false; 125];
        mask[2 + 5 * (2 + 5 * 2)] = true;
        let grown = binary_dilation(&mask, dims, 1, 1).unwrap();
        assert_eq!(grown.iter().filter(|&&v| v).count(), 7);
        let back = binary_erosion(&grown, dims, 1, 1, false).unwrap();
        assert_eq!(back, mask);
    }

    #[test]
    fn erosion_border_value_keeps_edges() {
        let dims = [4, 4, 4];
        let mask = vec![true; 64];
        assert!(
            binary_erosion(&mask, dims, 3, 1, true)
                .unwrap()
                .iter()
                .all(|&v| v)
        );
        assert_eq!(
            binary_erosion(&mask, dims, 3, 1, false)
                .unwrap()
                .iter()
                .filter(|&&v| v)
                .count(),
            8
        );
    }

    #[test]
    fn fill_holes_fills_an_enclosed_cavity() {
        let dims = [5, 5, 5];
        let mut mask = vec![false; 125];
        for z in 1..4 {
            for y in 1..4 {
                for x in 1..4 {
                    mask[x + 5 * (y + 5 * z)] = (x, y, z) != (2, 2, 2);
                }
            }
        }
        let filled = fill_holes(&mask, dims, 1).unwrap();
        assert!(filled[2 + 5 * (2 + 5 * 2)]);
        assert_eq!(filled.iter().filter(|&&v| v).count(), 27);
    }

    #[test]
    fn largest_component_breaks_ties_in_c_order() {
        // two single voxels: (1, 0, 0) is at C index 9, (0, 0, 2) at C index 2
        let dims = [3, 3, 3];
        let mut mask = vec![false; 27];
        mask[1] = true;
        mask[9 * 2] = true;
        let kept = largest_component(&mask, dims, 3).unwrap();
        assert!(kept[9 * 2] && !kept[1]);
        assert!(
            largest_component(&[false; 27], dims, 3)
                .unwrap()
                .iter()
                .all(|&v| !v)
        );
    }
}
