// 0/1 knapsack over capacities, iterating capacity downward so each item is used at most once.
pub fn solve(weights: Vec<usize>, values: Vec<i64>, capacity: usize) -> i64 {
    let mut best = vec![0i64; capacity + 1];
    for (&w, &v) in weights.iter().zip(values.iter()) {
        for c in (w..=capacity).rev() {
            best[c] = best[c].max(best[c - w] + v);
        }
    }
    best[capacity]
}
