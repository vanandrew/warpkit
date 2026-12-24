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
            pqueue.enqueue_if(cond, e as u32, usize::from(w));

            let has_next = vox + step < n;
            let next = if has_next { vox + step } else { vox };
            let e = edge_index(vox, dim);
            let w = self.weights[e];
            let cond = has_next & (self.visited[next] == 0) & (w > 0);
            pqueue.enqueue_if(cond, e as u32, usize::from(w));
        }
    }

    /// A seed candidate's rank: the sum of its three outgoing edge weights, an
    /// invalid (0) edge counting as 255. Lower is better.
    #[inline]
    fn seed_rank(&self, vox: usize) -> usize {
        (0..3)
            .map(|d| match self.weights[edge_index(vox, d)] {
                0 => 255,
                w => usize::from(w),
            })
            .sum()
    }

    /// The first seed: of the voxels with an edge, the last with the best rank, as it
    /// would leave [`Self::seed_queue`] first.
    fn best_seed(&self) -> Option<usize> {
        // `rev` because `min_by_key` returns the first of equal elements
        (0..self.visited.len())
            .rev()
            .filter(|&vox| self.has_edge(vox))
            .min_by_key(|&vox| self.seed_rank(vox))
    }

    /// Whether an edge starts at a voxel. None does outside the mask.
    fn has_edge(&self, vox: usize) -> bool {
        self.weights[3 * vox..3 * vox + 3] != [0; 3]
    }

    /// Every voxel as a seed candidate, best first.
    fn seed_queue(&self) -> BucketQueue {
        let mut queue = BucketQueue::new(3 * NBINS);
        for vox in 0..self.visited.len() {
            queue.enqueue(vox as u32, self.seed_rank(vox));
        }
        queue
    }

    /// Start a region at `seed`: correct its phase, mark it visited as region
    /// `number` and enqueue its edges. Returns the queue bin past which growth
    /// is poor enough to start another region.
    fn add_seed(&mut self, seed: usize, number: u8, pqueue: &mut BucketQueue) -> usize {
        self.enqueue_edges(seed, pqueue);
        match self.phase2 {
            Some((phase2, te1, te2)) => {
                seed_correction_multiecho(self.wrapped, seed, phase2, te1, te2)
            }
            None => seed_correction_single(self.wrapped, seed),
        }
        self.visited[seed] = number;

        // Julia: NBINS - div(NBINS - sum(seed_weights) / 3, 2), with the
        // raw weights (no 0 -> 255), a Float64 mean, and div truncating.
        let seed_sum: u32 = (0..3)
            .map(|d| u32::from(self.weights[edge_index(seed, d)]))
            .sum();
        let avg = f64::from(seed_sum) / 3.0;
        let thresh = NBINS as f64 - ((NBINS as f64 - avg) / 2.0).trunc();
        thresh as usize
    }

    /// Unwrap every voxel that has an edge, and return the voxels of each region but
    /// the first.
    ///
    /// The first grows from up to `maxseeds` seeds (at least one, capped at 255).
    /// Where the edges do not connect the volume, as with a mask of several pieces,
    /// each piece that the first does not reach is a region of its own, grown from
    /// its best seed. Regions may be any number of turns apart.
    ///
    /// The volume must have passed
    /// [`check_item_count`](super::priority_queue::check_item_count) for its
    /// three edges per voxel.
    pub fn run(&mut self, maxseeds: i64) -> Vec<Vec<u32>> {
        let mut others = Vec::new();
        let Some(seed) = self.best_seed() else {
            return others;
        };
        self.grow(seed, maxseeds, |_| ());
        // Growth enqueues every edge between a visited and an unvisited voxel, so
        // both ends of an edge that is left are unvisited.
        let edges = self.weights.chunks_exact(3);
        if self
            .visited
            .iter()
            .zip(edges)
            .any(|(&v, e)| v == 0 && e != [0; 3])
        {
            let mut candidates = self.seed_queue();
            while !candidates.is_empty() {
                let vox = candidates.dequeue() as usize;
                if self.visited[vox] == 0 && self.has_edge(vox) {
                    let mut region = vec![vox as u32];
                    self.grow(vox, 1, |new| region.push(new));
                    others.push(region);
                }
            }
        }
        others
    }

    /// Grow a region from `seed`, and from up to `maxseeds` seeds in all, until no
    /// edge leads on. Calls `reached` with every voxel but the seeds.
    fn grow(&mut self, seed: usize, maxseeds: i64, mut reached: impl FnMut(u32)) {
        let mut pqueue = BucketQueue::new(NBINS);
        let mut num_seeds = 1u8;
        let mut new_seed_thresh = self.add_seed(seed, num_seeds, &mut pqueue);
        // only filled if a second seed is needed
        let mut candidates: Option<BucketQueue> = None;

        while !pqueue.is_empty() {
            if i64::from(num_seeds) < maxseeds.min(255) && pqueue.min_bin() > new_seed_thresh {
                let candidates = candidates.get_or_insert_with(|| self.seed_queue());
                let mut next = None;
                while next.is_none() && !candidates.is_empty() {
                    let vox = candidates.dequeue() as usize;
                    next = (self.visited[vox] == 0 && self.has_edge(vox)).then_some(vox);
                }
                new_seed_thresh = match next {
                    Some(seed) => {
                        num_seeds += 1;
                        self.add_seed(seed, num_seeds, &mut pqueue)
                    }
                    None => 255, // Julia's sentinel: no seeds left
                };
            }
            let edge = pqueue.dequeue() as usize;
            let (old, new) = self.voxels_from_edge(edge);
            if self.visited[new] != 0 {
                continue;
            }
            self.wrapped[new] = unwrap_voxel(self.wrapped[new], self.wrapped[old]);
            self.visited[new] = self.visited[old];
            reached(new as u32);
            self.enqueue_edges(new, &mut pqueue);
        }
    }
}
