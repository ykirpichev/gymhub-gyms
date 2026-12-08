// Array Prim for a complete graph: best[v] is the cheapest cable from v into the tree. Each round
// takes the cheapest outside rack and lowers best[] through it. O(n^2) time, O(n) memory.
pub fn solve(points: Vec<(i64, i64)>) -> i64 {
    let n = points.len();
    let mut best = vec![i64::MAX; n];
    let mut in_tree = vec![false; n];
    best[0] = 0;
    let mut total = 0;
    for _ in 0..n {
        let u = (0..n).filter(|&v| !in_tree[v]).min_by_key(|&v| best[v]).unwrap();
        in_tree[u] = true;
        total += best[u];
        let (ux, uy) = points[u];
        for v in 0..n {
            if !in_tree[v] {
                let d = (points[v].0 - ux).abs() + (points[v].1 - uy).abs();
                if d < best[v] {
                    best[v] = d;
                }
            }
        }
    }
    total
}
