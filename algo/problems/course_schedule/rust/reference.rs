use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Kahn's algorithm with a min-heap of ready courses, so ties go to the smallest number.
pub fn solve(n: usize, prerequisites: Vec<(usize, usize)>) -> Vec<usize> {
    let mut after = vec![Vec::new(); n];
    let mut waiting = vec![0usize; n];
    for &(a, b) in &prerequisites {
        after[b].push(a);
        waiting[a] += 1;
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..n).filter(|&c| waiting[c] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(c)) = ready.pop() {
        order.push(c);
        for &d in &after[c] {
            waiting[d] -= 1;
            if waiting[d] == 0 {
                ready.push(Reverse(d));
            }
        }
    }
    if order.len() != n {
        order.clear();
    }
    order
}
