use std::cmp::Reverse;
use std::collections::BinaryHeap;

// By deadline; keep a min-heap of the chosen values and drop the smallest whenever more jobs
// are chosen than the current deadline allows.
pub fn solve(jobs: Vec<(i64, i64)>) -> i64 {
    let mut sorted = jobs;
    sorted.sort_unstable();
    let mut heap = BinaryHeap::new();
    for (deadline, value) in sorted {
        heap.push(Reverse(value));
        if heap.len() as i64 > deadline {
            heap.pop();
        }
    }
    heap.into_iter().map(|Reverse(v)| v).sum()
}
