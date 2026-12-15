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
    #[inline]
    fn not_visited(&self, vox: Option<usize>) -> bool {
        vox.is_some_and(|v| v < self.visited.len() && self.visited[v] == 0)
    }

    /// `getnewedge`: the edge to the neighbour in direction i (0 = -x,
    /// 1 = +x, 2 = -y, 3 = +y, 4 = -z, 5 = +z), if that neighbour is in the
    /// buffer and unvisited. Steps across a row's end land on edges whose
    /// weight is 0, which the caller drops.
    #[inline]
    fn new_edge(&self, vox: usize, i: usize) -> Option<usize> {
        let dim = i / 2;
        let step = self.strides[dim];
        if i & 1 == 1 {
            self.not_visited(vox.checked_add(step))
                .then(|| edge_index(vox, dim))
        } else {
            let prev = vox.checked_sub(step);
            self.not_visited(prev)
                .then(|| edge_index(prev.unwrap(), dim))
        }
    }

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
    fn unwrap_edge(&mut self, old: usize, new: usize) {
        let mut d = 0.0f32;
        let far = (2 * old)
            .checked_sub(new)
            .filter(|&oo| oo < self.wrapped.len() && self.visited[oo] != 0);
        if let Some(oo) = far {
            let v = self.wrapped[old] - self.wrapped[oo];
            let wa = self.wrap_addition;
            d = if v < -wa {
                -wa
            } else if v > wa {
                wa
            } else {
                v
            };
        }
        self.wrapped[new] = unwrap_voxel(self.wrapped[new], self.wrapped[old] + d);
    }

    fn enqueue_edges(&self, vox: usize, pqueue: &mut BucketQueue) {
        for i in 0..6 {
            if let Some(e) = self.new_edge(vox, i) {
                let w = self.weights[e];
                if w > 0 {
                    pqueue.enqueue(e, usize::from(w));
                }
            }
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
