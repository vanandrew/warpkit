//! Region growing over quality-weighted edges: a port of ROMEO.jl
//! src/algorithm.jl, minus the merge_regions / correct_regions tail warpkit
//! never enables.

use super::priority_queue::BucketQueue;
use super::seed::{seed_correction_multiecho, seed_correction_single};
use super::utility::{NBINS, unwrap_voxel};

#[inline]
fn edge_index(vox: usize, dim: usize) -> usize {
    dim + 3 * vox
}

/// State for one region-growing unwrap of a 3D volume.
pub struct GrowRegion<'a> {
    pub wrapped: &'a mut [f32],
    /// Linear steps to the next voxel along x, y and z: {1, nx, nx*ny}.
    pub strides: [usize; 3],
    pub weights: &'a [u8],
    /// 0 = unvisited, otherwise the 1-based index of the seed that reached it.
    pub visited: &'a mut [u8],
    pub wrap_addition: f32,
    /// Second echo and the echo times (of `wrapped`, then `phase2`). When set,
    /// seeds are corrected with the multi-echo rule, otherwise with rem2pi.
    pub phase2: Option<(&'a [f32], f32, f32)>,
}

impl GrowRegion<'_> {
    /// `getvoxelsfromedge`: (old, new), where old is the visited endpoint.
    #[inline]
    fn voxels_from_edge(&self, edge: usize) -> (usize, usize) {
        let dim = edge % 3;
        let vox = edge / 3;
        let neighbor = vox + self.strides[dim];
        if self.visited[neighbor] == 0 {
            (vox, neighbor)
        } else {
            (neighbor, vox)
        }
    }

    /// `unwrapedge!`: unwrap `new` against `old`. If the voxel on the far
    /// side of `old` is visited, the old-to-far phase step, clipped to
    /// ±wrap_addition, biases the prediction.
    ///
    /// Branch-free, like `enqueue_edges`: whether the far voxel is visited is
    /// close to random. A missing far voxel reads `old` instead and its step
    /// is discarded.
    #[inline]
    fn unwrap_edge(&mut self, old: usize, new: usize) {
        let far = (2 * old).wrapping_sub(new);
        let in_range = far < self.wrapped.len();
        let far = if in_range { far } else { old };
        let use_far = in_range & (self.visited[far] != 0);
        let v = self.wrapped[old] - self.wrapped[far];
        let wa = self.wrap_addition;
        // Two selects rather than an if/else-if chain (same values, NaN kept
        // and zeros' signs included); the sign of v is close to random too.
        let low = if v < -wa { -wa } else { v };
        let clipped = if v > wa { wa } else { low };
        let d = if use_far { clipped } else { 0.0 };
        self.wrapped[new] = unwrap_voxel(self.wrapped[new], self.wrapped[old] + d);
    }

    /// Enqueue the edges from `vox` to its unvisited neighbours that are in
    /// the buffer and have a nonzero weight: `getnewedge` for each direction,
    /// in its order (-x, +x, -y, +y, -z, +z), which ties within a queue bin
    /// depend on. Steps across a row's end land on edges whose weight is 0,
    /// so they are dropped like any zero-weight edge.
    ///
    /// Branch-free: which neighbours qualify is close to random, so testing
    /// each with a branch mispredicted constantly. A neighbour outside the
    /// buffer reads a clamped (valid) slot and is masked out.
    #[inline]
    fn enqueue_edges(&self, vox: usize, pqueue: &mut BucketQueue) {
        let n = self.visited.len();
        for dim in 0..3 {
            let step = self.strides[dim];

            let has_prev = vox >= step;
            let prev = if has_prev { vox - step } else { 0 };
            let e = edge_index(prev, dim);
            let w = self.weights[e];
            let cond = has_prev & (self.visited[prev] == 0) & (w > 0);
            pqueue.enqueue_if(cond, e, usize::from(w));

            let has_next = vox + step < n;
            let next = if has_next { vox + step } else { vox };
            let e = edge_index(vox, dim);
            let w = self.weights[e];
            let cond = has_next & (self.visited[next] == 0) & (w > 0);
            pqueue.enqueue_if(cond, e, usize::from(w));
        }
    }

    /// Grow the unwrapped region from up to `maxseeds` seeds (capped at 255).
    pub fn run(&mut self, maxseeds: i64) {
        let maxseeds = maxseeds.min(255);
        let n = self.wrapped.len();

        // Seeds are voxels keyed by the sum of their three outgoing edge
        // weights, an invalid (0) edge counting as 255.
        let mut seed_queue = BucketQueue::new(3 * NBINS);
        for i in 0..n {
            let s: usize = (0..3)
                .map(|d| match self.weights[edge_index(i, d)] {
                    0 => 255,
                    w => usize::from(w),
                })
                .sum();
            seed_queue.enqueue(i, s);
        }

        let mut pqueue = BucketQueue::new(NBINS);
        let mut num_seeds: i64 = 0;

        // `findseed!` and the seed bookkeeping; returns the new-seed threshold.
        let mut add_seed =
            |this: &mut Self, pqueue: &mut BucketQueue, num_seeds: &mut i64| -> usize {
                let mut seed = None;
                while !seed_queue.is_empty() {
                    let cand = seed_queue.dequeue();
                    if this.visited[cand] == 0 {
                        seed = Some(cand);
                        break;
                    }
                }
                let Some(seed) = seed else {
                    return 255; // Julia's sentinel: no seeds left
                };

                this.enqueue_edges(seed, pqueue);

                match this.phase2 {
                    Some((phase2, te1, te2)) => {
                        seed_correction_multiecho(this.wrapped, seed, phase2, te1, te2)
                    }
                    None => seed_correction_single(this.wrapped, seed),
                }

                *num_seeds += 1;
                this.visited[seed] = *num_seeds as u8;

                // Julia: NBINS - div(NBINS - sum(seed_weights) / 3, 2), with the
                // raw weights (no 0 -> 255), a Float64 mean, and div truncating.
                let seed_sum: u32 = (0..3)
                    .map(|d| u32::from(this.weights[edge_index(seed, d)]))
                    .sum();
                let avg = f64::from(seed_sum) / 3.0;
                let thresh = NBINS as f64 - ((NBINS as f64 - avg) / 2.0).trunc();
                thresh as usize
            };

        let mut new_seed_thresh = add_seed(self, &mut pqueue, &mut num_seeds);

        while !pqueue.is_empty() {
            if num_seeds < maxseeds && pqueue.min_bin() > new_seed_thresh {
                new_seed_thresh = add_seed(self, &mut pqueue, &mut num_seeds);
            }
            let edge = pqueue.dequeue();
            let (old, new) = self.voxels_from_edge(edge);
            if self.visited[new] != 0 {
                continue;
            }
            self.unwrap_edge(old, new);
            self.visited[new] = self.visited[old];
            self.enqueue_edges(new, &mut pqueue);
        }
    }
}
