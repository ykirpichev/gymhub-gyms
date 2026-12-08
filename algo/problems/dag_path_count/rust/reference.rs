// Count paths in topological order (Kahn): ways[v] += ways[u] for every edge u -> v, mod 1e9+7.
pub fn solve(n: usize, edges: Vec<(usize, usize)>, src: usize, dst: usize) -> i64 {
    const MOD: i64 = 1_000_000_007;
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in &edges {
        adj[u].push(v);
        indeg[v] += 1;
    }
    let mut ways = vec![0i64; n];
    ways[src] = 1;
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut h = 0;
    while h < queue.len() {
        let u = queue[h];
        h += 1;
        for &v in &adj[u] {
            ways[v] = (ways[v] + ways[u]) % MOD;
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    ways[dst]
}
