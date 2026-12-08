fn find(uf: &mut Vec<usize>, mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

// The widest route between two hosts runs along the maximum spanning forest (cycle property).
// Build it with Kruskal from the widest link down, then answer each query with binary lifting
// that carries the narrowest link on every 2^k jump.
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, queries: Vec<(usize, usize)>) -> Vec<i64> {
    let mut sorted = links;
    sorted.sort_by(|a, b| b.2.cmp(&a.2));
    let mut uf: Vec<usize> = (0..n).collect();
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, b) in &sorted {
        let (ru, rv) = (find(&mut uf, u), find(&mut uf, v));
        if ru != rv {
            uf[ru] = rv;
            adj[u].push((v, b));
            adj[v].push((u, b));
        }
    }
    const NONE: usize = usize::MAX;
    let mut comp = vec![NONE; n];
    let mut depth = vec![0usize; n];
    let mut up0: Vec<usize> = (0..n).collect();
    let mut low0 = vec![i64::MAX; n];
    for root in 0..n {
        if comp[root] != NONE {
            continue;
        }
        comp[root] = root;
        let mut queue = vec![root];
        let mut h = 0;
        while h < queue.len() {
            let u = queue[h];
            h += 1;
            for &(v, b) in &adj[u] {
                if comp[v] == NONE {
                    comp[v] = root;
                    depth[v] = depth[u] + 1;
                    up0[v] = u;
                    low0[v] = b;
                    queue.push(v);
                }
            }
        }
    }
    let mut levels = 1;
    while (1 << levels) < n {
        levels += 1;
    }
    let mut up = vec![up0.clone()];
    let mut low = vec![low0.clone()];
    for k in 1..levels {
        let nu: Vec<usize> = (0..n).map(|v| up[k - 1][up[k - 1][v]]).collect();
        let nl: Vec<i64> = (0..n).map(|v| low[k - 1][v].min(low[k - 1][up[k - 1][v]])).collect();
        up.push(nu);
        low.push(nl);
    }
    queries
        .iter()
        .map(|&(a, b)| {
            if comp[a] != comp[b] {
                return -1;
            }
            let mut best = i64::MAX;
            let (mut a, mut b) = if depth[a] < depth[b] { (b, a) } else { (a, b) };
            let (mut diff, mut k) = (depth[a] - depth[b], 0);
            while diff > 0 {
                if diff & 1 == 1 {
                    best = best.min(low[k][a]);
                    a = up[k][a];
                }
                diff >>= 1;
                k += 1;
            }
            if a != b {
                for k in (0..levels).rev() {
                    if up[k][a] != up[k][b] {
                        best = best.min(low[k][a]).min(low[k][b]);
                        a = up[k][a];
                        b = up[k][b];
                    }
                }
                best = best.min(low0[a]).min(low0[b]);
            }
            best
        })
        .collect()
}
