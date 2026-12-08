// Bellman-Ford with an early stop; a change in round n means a negative cycle is reachable.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, source: usize) -> Vec<Option<i64>> {
    let mut dist: Vec<Option<i64>> = vec![None; n];
    dist[source] = Some(0);
    for _ in 0..n {
        let mut changed = false;
        for &(u, v, w) in &edges {
            if let Some(du) = dist[u] {
                if dist[v].map_or(true, |dv| du + w < dv) {
                    dist[v] = Some(du + w);
                    changed = true;
                }
            }
        }
        if !changed {
            return dist;
        }
    }
    Vec::new()
}
