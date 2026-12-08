// cost[i][j]: best total for keys i..j-1. Fill by interval length; try every root.
pub fn solve(freq: Vec<i64>) -> i64 {
    let n = freq.len();
    let mut prefix = vec![0i64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + freq[i];
    }
    let mut cost = vec![vec![0i64; n + 1]; n + 1];
    for length in 1..=n {
        for i in 0..=n - length {
            let j = i + length;
            let best = (i..j).map(|r| cost[i][r] + cost[r + 1][j]).min().unwrap();
            cost[i][j] = best + prefix[j] - prefix[i];
        }
    }
    cost[0][n]
}
