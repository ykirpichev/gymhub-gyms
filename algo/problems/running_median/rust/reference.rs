use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Two heaps: low (a max-heap) holds the smaller half, high (a min-heap) the larger half,
// with low never smaller than high and never more than one bigger.
pub fn solve(nums: Vec<i64>) -> Vec<f64> {
    let mut low: BinaryHeap<i64> = BinaryHeap::new();
    let mut high: BinaryHeap<Reverse<i64>> = BinaryHeap::new();
    let mut out = Vec::with_capacity(nums.len());
    for x in nums {
        low.push(x);
        high.push(Reverse(low.pop().unwrap()));
        if high.len() > low.len() {
            low.push(high.pop().unwrap().0);
        }
        let top = *low.peek().unwrap();
        out.push(if low.len() > high.len() {
            top as f64
        } else {
            (top + high.peek().unwrap().0) as f64 / 2.0
        });
    }
    out
}
