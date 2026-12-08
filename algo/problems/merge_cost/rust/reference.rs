use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Huffman's greedy: always merge the two smallest files.
pub fn solve(sizes: Vec<i64>) -> i64 {
    let mut heap: BinaryHeap<Reverse<i64>> = sizes.into_iter().map(Reverse).collect();
    let mut cost = 0i64;
    while heap.len() > 1 {
        let Reverse(a) = heap.pop().unwrap();
        let Reverse(b) = heap.pop().unwrap();
        cost += a + b;
        heap.push(Reverse(a + b));
    }
    cost
}
