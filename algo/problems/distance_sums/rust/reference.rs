// Rerooting: one pass bottom-up gives subtree sizes and the distance sum from the root; moving the
// root from p to its child v changes every distance by +w for the n - size[v] nodes outside v's
// subtree and by -w for the size[v] inside.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> Vec<i64> {
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    let mut parent = vec![0usize; n];
    let mut up_w = vec![0i64; n];
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut order = vec![0usize];
    let mut h = 0;
    while h < order.len() {
        let u = order[h];
        h += 1;
        for &(v, w) in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                parent[v] = u;
                up_w[v] = w;
                order.push(v);
            }
        }
    }
    let mut size = vec![1i64; n];
    let mut down = vec![0i64; n];
    for &v in order[1..].iter().rev() {
        let p = parent[v];
        size[p] += size[v];
        down[p] += down[v] + up_w[v] * size[v];
    }
    let mut answer = vec![0i64; n];
    answer[0] = down[0];
    for &v in &order[1..] {
        answer[v] = answer[parent[v]] + up_w[v] * (n as i64 - 2 * size[v]);
    }
    answer
}
