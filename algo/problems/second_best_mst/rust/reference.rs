const NEG: i64 = i64::MIN;

// Merge two (max, strictly smaller second max) pairs.
fn top2(a1: i64, a2: i64, b1: i64, b2: i64) -> (i64, i64) {
    let m1 = a1.max(b1);
    let mut m2 = a2.max(b2);
    if a1 != m1 && a1 > m2 {
        m2 = a1;
    }
    if b1 != m1 && b1 > m2 {
        m2 = b1;
    }
    (m1, m2)
}

fn find(uf: &mut Vec<usize>, mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

// Kruskal's tree, then for every non-tree edge (u, v, w): swapping it for the heaviest tree edge on
// the u-v path that is strictly lighter than w gives the cheapest strictly worse tree through it.
// Binary lifting keeps the top two distinct weights on every 2^k jump.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> i64 {
    let m = edges.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| edges[i].2);
    let mut uf: Vec<usize> = (0..n).collect();
    let mut in_tree = vec![false; m];
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    let (mut cost, mut taken) = (0i64, 0usize);
    for &i in &order {
        let (u, v, w) = edges[i];
        let (ru, rv) = (find(&mut uf, u), find(&mut uf, v));
        if ru == rv {
            continue;
        }
        uf[ru] = rv;
        in_tree[i] = true;
        adj[u].push((v, w));
        adj[v].push((u, w));
        cost += w;
        taken += 1;
    }
    if taken != n - 1 {
        return -1;
    }
    let mut levels = 1;
    while (1 << levels) < n {
        levels += 1;
    }
    let mut depth = vec![0usize; n];
    let mut up = vec![vec![0usize; n]; levels];
    let mut hi = vec![vec![NEG; n]; levels];
    let mut lo = vec![vec![NEG; n]; levels];
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut queue = vec![0usize];
    let mut h = 0;
    while h < queue.len() {
        let u = queue[h];
        h += 1;
        for &(v, w) in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                depth[v] = depth[u] + 1;
                up[0][v] = u;
                hi[0][v] = w;
                queue.push(v);
            }
        }
    }
    for k in 1..levels {
        for v in 0..n {
            let mid = up[k - 1][v];
            up[k][v] = up[k - 1][mid];
            let (a, b) = top2(hi[k - 1][v], lo[k - 1][v], hi[k - 1][mid], lo[k - 1][mid]);
            hi[k][v] = a;
            lo[k][v] = b;
        }
    }
    let path_top2 = |a: usize, b: usize| -> (i64, i64) {
        let (mut m1, mut m2) = (NEG, NEG);
        let (mut a, mut b) = if depth[a] < depth[b] { (b, a) } else { (a, b) };
        let (mut diff, mut k) = (depth[a] - depth[b], 0);
        while diff > 0 {
            if diff & 1 == 1 {
                let t = top2(m1, m2, hi[k][a], lo[k][a]);
                m1 = t.0;
                m2 = t.1;
                a = up[k][a];
            }
            diff >>= 1;
            k += 1;
        }
        if a != b {
            for k in (0..levels).rev() {
                if up[k][a] != up[k][b] {
                    let t = top2(m1, m2, hi[k][a], lo[k][a]);
                    let t = top2(t.0, t.1, hi[k][b], lo[k][b]);
                    m1 = t.0;
                    m2 = t.1;
                    a = up[k][a];
                    b = up[k][b];
                }
            }
            let t = top2(m1, m2, hi[0][a], lo[0][a]);
            let t = top2(t.0, t.1, hi[0][b], lo[0][b]);
            m1 = t.0;
            m2 = t.1;
        }
        (m1, m2)
    };
    let mut best: Option<i64> = None;
    for i in 0..m {
        let (u, v, w) = edges[i];
        if in_tree[i] || u == v {
            continue;
        }
        let (m1, m2) = path_top2(u, v);
        let drop = if m1 < w { m1 } else { m2 };
        if drop != NEG && best.map_or(true, |b| w - drop < b) {
            best = Some(w - drop);
        }
    }
    best.map_or(-1, |b| cost + b)
}
