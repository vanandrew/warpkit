use crate::error::{Error, Result};

/// Bucket priority queue: a port of ROMEO.jl src/priorityqueue.jl.
///
/// Weights are integers in [1, nbins]. `enqueue` is O(1); `dequeue` is
/// amortized O(1). Dequeues pop from the back of each bin (Julia's `pop!`),
/// so ties within a bin come out last-in-first-out. That keeps the unwrap
/// order, and so the result, identical to ROMEO.jl's when edges share a
/// weight.
///
/// Items are `u32` indices, which keeps the bins half as large as `usize` ones
/// would; [`check_item_count`] says whether a volume's indices fit.
///
/// Bins are 1-indexed (slot 0 is unused) to mirror Julia's `content[weight]`.
pub struct BucketQueue {
    nbins: usize,
    min: usize,
    content: Vec<Vec<u32>>,
}

/// An error if indices up to `count` do not fit a [`BucketQueue`] item.
pub fn check_item_count(count: usize) -> Result<()> {
    match u32::try_from(count) {
        Ok(_) => Ok(()),
        Err(_) => Err(Error::Value(
            "the volume has too many voxels to unwrap".into(),
        )),
    }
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

    pub fn enqueue(&mut self, item: u32, weight: usize) {
        self.content[weight].push(item);
        if weight < self.min {
            self.min = weight;
        }
    }

    /// `enqueue(item, weight)` if `cond`, without branching on `cond`: the
    /// item is written past the bin's end either way and the length only
    /// moves when `cond` holds. For callers whose condition is
    /// unpredictable (region growing's neighbour checks).
    #[inline]
    pub fn enqueue_if(&mut self, cond: bool, item: u32, weight: usize) {
        let bin = &mut self.content[weight];
        bin.reserve(1);
        let len = bin.len();
        // SAFETY: reserve(1) guarantees capacity for one more element, so the
        // write is in bounds; set_len only covers it when it was written as
        // a real element.
        unsafe {
            bin.as_mut_ptr().add(len).write(item);
            bin.set_len(len + usize::from(cond));
        }
        let w = if cond { weight } else { usize::MAX };
        self.min = self.min.min(w);
    }

    /// Panics if the queue is empty.
    pub fn dequeue(&mut self) -> u32 {
        let item = self.content[self.min]
            .pop()
            .expect("dequeue from an empty BucketQueue");
        while self.min <= self.nbins && self.content[self.min].is_empty() {
            self.min += 1;
        }
        item
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enqueue_if_matches_enqueue() {
        let mut a = BucketQueue::new(8);
        let mut b = BucketQueue::new(8);
        let items = [(10, 5), (11, 3), (12, 5), (13, 8), (14, 3), (15, 1)];
        for (k, &(item, weight)) in items.iter().enumerate() {
            let cond = k % 3 != 1;
            a.enqueue_if(cond, item, weight);
            if cond {
                b.enqueue(item, weight);
            }
        }
        assert_eq!(a.min_bin(), b.min_bin());
        while !b.is_empty() {
            assert_eq!(a.dequeue(), b.dequeue());
        }
        assert!(a.is_empty());
    }

    #[test]
    fn enqueue_if_false_leaves_the_queue_empty() {
        let mut q = BucketQueue::new(4);
        q.enqueue_if(false, 7, 2);
        assert!(q.is_empty());
        assert_eq!(q.min_bin(), 5);
    }

    #[test]
    fn item_counts_past_u32_are_an_error() {
        assert!(check_item_count(u32::MAX as usize).is_ok());
        assert!(check_item_count(u32::MAX as usize + 1).is_err());
    }
}
