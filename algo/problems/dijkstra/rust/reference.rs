use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Dijkstra with a binary heap and lazy deletion: a popped entry that is worse than the
// node's best distance is stale and skipped.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, src: usize) -> Vec<i64> {
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &edges {
        adj[u].push((v, w));
    }
    let mut dist = vec![i64::MAX; n];
    let mut heap = BinaryHeap::new();
    dist[src] = 0;
    heap.push(Reverse((0i64, src)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(Reverse((nd, v)));
            }
        }
    }
    dist.into_iter().map(|d| if d == i64::MAX { -1 } else { d }).collect()
}
