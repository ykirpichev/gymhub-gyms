// Array Prim over all pairs, keeping the weight of every tree edge it adds; the spacing for k
// clusters is the (k - 1)-th largest of them.
pub fn solve(points: Vec<(i64, i64)>, k: usize) -> i64 {
    let n = points.len();
    let dist = |a: usize, b: usize| {
        let (dx, dy) = (points[a].0 - points[b].0, points[a].1 - points[b].1);
        dx * dx + dy * dy
    };
    let mut best = vec![i64::MAX; n];
    let mut in_tree = vec![false; n];
    let mut tree = Vec::with_capacity(n);
    best[0] = 0;
    for round in 0..n {
        let u = (0..n).filter(|&v| !in_tree[v]).min_by_key(|&v| best[v]).unwrap();
        in_tree[u] = true;
        if round > 0 {
            tree.push(best[u]);
        }
        for v in 0..n {
            if !in_tree[v] {
                best[v] = best[v].min(dist(u, v));
            }
        }
    }
    tree.sort_unstable_by(|a, b| b.cmp(a));
    tree[k - 2]
}
