use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

// Johnson: potentials from Bellman-Ford with a virtual source, then Dijkstra per distinct query source.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, queries: Vec<(usize, usize)>) -> Vec<Option<i64>> {
    let mut h = vec![0i64; n];
    let mut settled = false;
    for _ in 0..=n {
        settled = true;
        for &(u, v, w) in &edges {
            if h[u] + w < h[v] {
                h[v] = h[u] + w;
                settled = false;
            }
        }
        if settled {
            break;
        }
    }
    if !settled {
        return Vec::new();
    }
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &edges {
        adj[u].push((v, w + h[u] - h[v]));
    }
    let mut cache: HashMap<usize, Vec<Option<i64>>> = HashMap::new();
    let mut out = Vec::with_capacity(queries.len());
    for &(s, t) in &queries {
        let dist = cache.entry(s).or_insert_with(|| {
            let mut dist: Vec<Option<i64>> = vec![None; n];
            let mut heap = BinaryHeap::new();
            heap.push(Reverse((0i64, s)));
            while let Some(Reverse((d, u))) = heap.pop() {
                if dist[u].is_some() {
                    continue;
                }
                dist[u] = Some(d);
                for &(v, w) in &adj[u] {
                    if dist[v].is_none() {
                        heap.push(Reverse((d + w, v)));
                    }
                }
            }
            dist
        });
        out.push(dist[t].map(|d| d - h[s] + h[t]));
    }
    out
}
