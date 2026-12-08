// Binary lifting: up[k][v] is the 2^k-th ancestor of v. Lift the deeper node to the same depth,
// then lift both while their ancestors differ; the parent of where they stop is the LCA.
pub fn solve(parent: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<usize> {
    let n = parent.len();
    let root = parent.iter().position(|&p| p == -1).unwrap();
    let mut children = vec![Vec::new(); n];
    for v in 0..n {
        if parent[v] >= 0 {
            children[parent[v] as usize].push(v);
        }
    }
    let mut depth = vec![0usize; n];
    let mut order = vec![root];
    let mut h = 0;
    while h < order.len() {
        let u = order[h];
        h += 1;
        for &c in &children[u] {
            depth[c] = depth[u] + 1;
            order.push(c);
        }
    }
    let mut levels = 1;
    while (1 << levels) < n {
        levels += 1;
    }
    let mut up = vec![(0..n).map(|v| if parent[v] < 0 { root } else { parent[v] as usize }).collect::<Vec<_>>()];
    for k in 1..levels {
        let next: Vec<usize> = (0..n).map(|v| up[k - 1][up[k - 1][v]]).collect();
        up.push(next);
    }
    queries
        .iter()
        .map(|&(a, b)| {
            let (mut a, mut b) = if depth[a] < depth[b] { (b, a) } else { (a, b) };
            let (mut diff, mut k) = (depth[a] - depth[b], 0);
            while diff > 0 {
                if diff & 1 == 1 {
                    a = up[k][a];
                }
                diff >>= 1;
                k += 1;
            }
            if a != b {
                for k in (0..levels).rev() {
                    if up[k][a] != up[k][b] {
                        a = up[k][a];
                        b = up[k][b];
                    }
                }
                a = up[0][a];
            }
            a
        })
        .collect()
}
