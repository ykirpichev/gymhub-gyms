// Centroid decomposition: count pairs through each centroid, minus pairs inside one branch.
fn pairs_within(d: &mut Vec<usize>, k: usize) -> u64 {
    d.sort_unstable();
    let mut count = 0u64;
    if d.len() < 2 {
        return 0;
    }
    let (mut i, mut j) = (0usize, d.len() - 1);
    while i < j {
        if d[i] + d[j] <= k {
            count += (j - i) as u64;
            i += 1;
        } else {
            j -= 1;
        }
    }
    count
}

pub fn solve(n: usize, edges: Vec<(usize, usize)>, k: usize) -> u64 {
    const NONE: usize = usize::MAX;
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut removed = vec![false; n];
    let mut size = vec![0usize; n];
    let mut parent = vec![NONE; n];
    let mut mark = vec![0usize; n];
    let mut stamp = 0usize;
    let mut total: i64 = 0;
    let mut pieces = vec![0usize];
    while let Some(root) = pieces.pop() {
        let mut order = vec![root];
        parent[root] = NONE;
        let mut i = 0;
        while i < order.len() {
            let u = order[i];
            for &v in &adj[u] {
                if !removed[v] && v != parent[u] {
                    parent[v] = u;
                    order.push(v);
                }
            }
            i += 1;
        }
        for &u in order.iter().rev() {
            size[u] = 1;
            for &v in &adj[u] {
                if !removed[v] && v != parent[u] {
                    size[u] += size[v];
                }
            }
        }
        let half = order.len() / 2;
        let mut c = root;
        loop {
            let next = adj[c].iter().cloned().find(|&v| !removed[v] && v != parent[c] && size[v] > half);
            match next {
                Some(v) => c = v,
                None => break,
            }
        }
        let mut everything = vec![0usize];
        for idx in 0..adj[c].len() {
            let v = adj[c][idx];
            if removed[v] {
                continue;
            }
            stamp += 1;
            mark[c] = stamp;
            mark[v] = stamp;
            let mut branch = Vec::new();
            let mut frontier = vec![v];
            let mut d = 1;
            while !frontier.is_empty() && d <= k {
                let mut next = Vec::new();
                for &u in &frontier {
                    branch.push(d);
                    for &w in &adj[u] {
                        if !removed[w] && mark[w] != stamp {
                            mark[w] = stamp;
                            next.push(w);
                        }
                    }
                }
                frontier = next;
                d += 1;
            }
            everything.extend_from_slice(&branch);
            total -= pairs_within(&mut branch, k) as i64;
        }
        total += pairs_within(&mut everything, k) as i64;
        removed[c] = true;
        for &v in &adj[c] {
            if !removed[v] {
                pieces.push(v);
            }
        }
    }
    total as u64
}
