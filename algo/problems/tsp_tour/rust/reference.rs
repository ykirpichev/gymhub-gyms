// Held-Karp: best[mask][j] = shortest path from 0 through exactly the centres in mask, ending at j.
pub fn solve(dist: Vec<Vec<i64>>) -> i64 {
    let n = dist.len();
    if n == 1 {
        return 0;
    }
    let m = n - 1;
    let inf = i64::MAX / 4;
    let mut best = vec![vec![inf; m]; 1 << m];
    for j in 0..m {
        best[1 << j][j] = dist[0][j + 1];
    }
    for mask in 1..(1usize << m) {
        for j in 0..m {
            let here = best[mask][j];
            if here >= inf {
                continue;
            }
            for k in 0..m {
                if mask >> k & 1 == 0 {
                    let cost = here + dist[j + 1][k + 1];
                    let slot = &mut best[mask | 1 << k][k];
                    if cost < *slot {
                        *slot = cost;
                    }
                }
            }
        }
    }
    (0..m).map(|j| best[(1 << m) - 1][j] + dist[j + 1][0]).min().unwrap()
}
