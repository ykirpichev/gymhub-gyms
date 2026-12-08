// Heavy-light decomposition with an iterative max segment tree over chain positions.
pub fn solve(n: usize, edges: Vec<(usize, usize)>, values: Vec<i64>, queries: Vec<Vec<i64>>) -> Vec<i64> {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    const NONE: usize = usize::MAX;
    let mut parent = vec![NONE; n];
    let mut depth = vec![0usize; n];
    let mut order = vec![0usize];
    let mut i = 0;
    while i < order.len() {
        let u = order[i];
        for &v in &adj[u] {
            if v != parent[u] {
                parent[v] = u;
                depth[v] = depth[u] + 1;
                order.push(v);
            }
        }
        i += 1;
    }
    let mut size = vec![1usize; n];
    let mut heavy = vec![NONE; n];
    for &u in order.iter().skip(1).rev() {
        let p = parent[u];
        size[p] += size[u];
        if heavy[p] == NONE || size[u] > size[heavy[p]] {
            heavy[p] = u;
        }
    }
    let mut head = vec![0usize; n];
    let mut pos = vec![0usize; n];
    let mut next = 0;
    let mut stack = vec![0usize];
    while let Some(top) = stack.pop() {
        let mut v = top;
        while v != NONE {
            head[v] = top;
            pos[v] = next;
            next += 1;
            for &w in &adj[v] {
                if w != parent[v] && w != heavy[v] {
                    stack.push(w);
                }
            }
            v = heavy[v];
        }
    }
    let mut seg = vec![i64::MIN; 2 * n];
    for v in 0..n {
        seg[n + pos[v]] = values[v];
    }
    for i in (1..n).rev() {
        seg[i] = seg[2 * i].max(seg[2 * i + 1]);
    }
    let range_max = |seg: &Vec<i64>, lo: usize, hi: usize| {
        let (mut lo, mut hi, mut best) = (lo + n, hi + n + 1, i64::MIN);
        while lo < hi {
            if lo & 1 == 1 {
                best = best.max(seg[lo]);
                lo += 1;
            }
            if hi & 1 == 1 {
                hi -= 1;
                best = best.max(seg[hi]);
            }
            lo >>= 1;
            hi >>= 1;
        }
        best
    };
    let mut out = Vec::new();
    for q in &queries {
        let mut a = q[1] as usize;
        if q[0] == 0 {
            let mut i = pos[a] + n;
            seg[i] = q[2];
            i >>= 1;
            while i > 0 {
                seg[i] = seg[2 * i].max(seg[2 * i + 1]);
                i >>= 1;
            }
            continue;
        }
        let mut b = q[2] as usize;
        let mut best = i64::MIN;
        while head[a] != head[b] {
            if depth[head[a]] < depth[head[b]] {
                std::mem::swap(&mut a, &mut b);
            }
            best = best.max(range_max(&seg, pos[head[a]], pos[a]));
            a = parent[head[a]];
        }
        if depth[a] > depth[b] {
            std::mem::swap(&mut a, &mut b);
        }
        out.push(best.max(range_max(&seg, pos[a], pos[b])));
    }
    out
}
