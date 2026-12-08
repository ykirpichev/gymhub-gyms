use std::cmp::Reverse;
use std::collections::BinaryHeap;

// low (max-heap) keeps exactly r = ceil(p * n / 100) smallest values; its top is the percentile.
pub fn solve(stream: Vec<i64>, p: usize) -> Vec<i64> {
    let mut low: BinaryHeap<i64> = BinaryHeap::new();
    let mut high: BinaryHeap<Reverse<i64>> = BinaryHeap::new();
    let mut out = Vec::with_capacity(stream.len());
    for (i, &x) in stream.iter().enumerate() {
        let n = i + 1;
        if low.peek().map_or(false, |&top| x <= top) {
            low.push(x);
        } else {
            high.push(Reverse(x));
        }
        let r = (p * n + 99) / 100;
        while low.len() > r {
            high.push(Reverse(low.pop().unwrap()));
        }
        while low.len() < r {
            low.push(high.pop().unwrap().0);
        }
        out.push(*low.peek().unwrap());
    }
    out
}
