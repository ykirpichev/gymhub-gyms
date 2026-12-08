// Hopcroft-Karp: BFS layers from every free left node, then augment along layered paths with an
// iterative DFS (no recursion). O(E sqrt(V)).
fn hopcroft_karp(right: usize, adj: &[Vec<usize>]) -> usize {
    const NONE: usize = usize::MAX;
    let left = adj.len();
    let mut match_left = vec![NONE; left];
    let mut match_right = vec![NONE; right];
    for u in 0..left {
        // greedy start
        if let Some(&v) = adj[u].iter().find(|&&v| match_right[v] == NONE) {
            match_left[u] = v;
            match_right[v] = u;
        }
    }
    let mut dist = vec![0usize; left];
    let mut it = vec![0usize; left];
    loop {
        let mut queue = Vec::new();
        for u in 0..left {
            dist[u] = if match_left[u] == NONE { 0 } else { NONE };
            if dist[u] == 0 {
                queue.push(u);
            }
        }
        let mut found = false;
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &v in &adj[u] {
                let w = match_right[v];
                if w == NONE {
                    found = true;
                } else if dist[w] == NONE {
                    dist[w] = dist[u] + 1;
                    queue.push(w);
                }
            }
        }
        if !found {
            break;
        }
        it.iter_mut().for_each(|x| *x = 0);
        for start in 0..left {
            if match_left[start] != NONE {
                continue;
            }
            let mut stack = vec![start];
            while let Some(&u) = stack.last() {
                if it[u] == adj[u].len() {
                    dist[u] = NONE;
                    stack.pop();
                    continue;
                }
                let v = adj[u][it[u]];
                it[u] += 1;
                let w = match_right[v];
                if w == NONE {
                    // flip the whole path on the stack
                    for &x in &stack {
                        let y = adj[x][it[x] - 1];
                        match_left[x] = y;
                        match_right[y] = x;
                    }
                    break;
                }
                if dist[w] != NONE && dist[w] == dist[u] + 1 {
                    stack.push(w);
                }
            }
        }
    }
    match_left.iter().filter(|&&v| v != NONE).count()
}

// Minimum path cover of a DAG: split every task into an "out" copy and an "in" copy; each matched
// edge joins two tasks into one chain, so chains = n - maximum matching.
pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> usize {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
    }
    n - hopcroft_karp(n, &adj)
}
