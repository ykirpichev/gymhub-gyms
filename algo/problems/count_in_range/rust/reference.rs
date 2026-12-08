// Two binary searches per query: the first index >= lo and the first index > hi.
// partition_point returns the first index where the predicate turns false.
pub fn solve(timestamps: Vec<i64>, queries: Vec<(i64, i64)>) -> Vec<usize> {
    queries
        .iter()
        .map(|&(lo, hi)| {
            let first = timestamps.partition_point(|&t| t < lo);
            let last = timestamps.partition_point(|&t| t <= hi);
            last.saturating_sub(first)
        })
        .collect()
}
