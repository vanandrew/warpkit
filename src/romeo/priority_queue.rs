/// Bucket priority queue: a port of ROMEO.jl src/priorityqueue.jl.
///
/// Weights are integers in [1, nbins]. `enqueue` is O(1); `dequeue` is
/// amortized O(1). Dequeues pop from the back of each bin (Julia's `pop!`),
/// so ties within a bin come out last-in-first-out. That keeps the unwrap
/// order, and so the result, identical to ROMEO.jl's when edges share a
/// weight.
///
/// Bins are 1-indexed (slot 0 is unused) to mirror Julia's `content[weight]`.
pub struct BucketQueue {
    nbins: usize,
    min: usize,
    content: Vec<Vec<usize>>,
}

impl BucketQueue {
    pub fn new(nbins: usize) -> Self {
        BucketQueue {
            nbins,
            min: nbins + 1,
            content: vec![Vec::new(); nbins + 1],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.min > self.nbins
    }

    /// Lowest non-empty bin, or nbins + 1 if the queue is empty.
    pub fn min_bin(&self) -> usize {
        self.min
    }

    pub fn enqueue(&mut self, item: usize, weight: usize) {
        self.content[weight].push(item);
        if weight < self.min {
            self.min = weight;
        }
    }

    /// Panics if the queue is empty.
    pub fn dequeue(&mut self) -> usize {
        let item = self.content[self.min]
            .pop()
            .expect("dequeue from an empty BucketQueue");
        while self.min <= self.nbins && self.content[self.min].is_empty() {
            self.min += 1;
        }
        item
    }
}
