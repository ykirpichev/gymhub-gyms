// Stoer-Wagner: n-1 phases of maximum-adjacency ordering; the last rack of a phase alone is a cut candidate,
// then it is merged into the second to last.
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>) -> i64 {
    let mut cap = vec![vec![0i64; n]; n];
    for &(u, v, w) in &links {
        if u != v {
            cap[u][v] += w;
            cap[v][u] += w;
        }
    }
    let mut alive: Vec<usize> = (0..n).collect();
    let mut best = i64::MAX;
    while alive.len() > 1 {
        let m = alive.len();
        let mut tight = vec![0i64; m];
        let mut added = vec![false; m];
        let (mut prev, mut last, mut weight) = (0, 0, 0);
        for _ in 0..m {
            let mut pick = usize::MAX;
            for i in 0..m {
                if !added[i] && (pick == usize::MAX || tight[i] > tight[pick]) {
                    pick = i;
                }
            }
            added[pick] = true;
            weight = tight[pick];
            prev = last;
            last = pick;
            let row = &cap[alive[pick]];
            for i in 0..m {
                if !added[i] {
                    tight[i] += row[alive[i]];
                }
            }
        }
        best = best.min(weight);
        let (s, t) = (alive[prev], alive[last]);
        for &u in &alive {
            let merged = cap[s][u] + cap[t][u];
            cap[s][u] = merged;
            cap[u][s] = merged;
        }
        cap[s][s] = 0;
        alive.remove(last);
    }
    best
}
