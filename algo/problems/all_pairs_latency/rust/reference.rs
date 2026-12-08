// Floyd-Warshall, k outermost; stop as soon as the diagonal goes negative.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> Vec<Vec<Option<i64>>> {
    const INF: i64 = i64::MAX;
    let mut dist = vec![vec![INF; n]; n];
    for i in 0..n {
        dist[i][i] = 0;
    }
    for &(u, v, w) in &edges {
        dist[u][v] = dist[u][v].min(w);
    }
    for k in 0..n {
        let row_k = dist[k].clone();
        for i in 0..n {
            let via = dist[i][k];
            if via == INF {
                continue;
            }
            for j in 0..n {
                if row_k[j] != INF && via + row_k[j] < dist[i][j] {
                    dist[i][j] = via + row_k[j];
                }
            }
        }
        if (0..n).any(|i| dist[i][i] < 0) {
            return Vec::new();
        }
    }
    dist.into_iter()
        .map(|row| row.into_iter().map(|d| if d == INF { None } else { Some(d) }).collect())
        .collect()
}
