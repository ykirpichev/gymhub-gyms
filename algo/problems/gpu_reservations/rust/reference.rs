// Difference array: +gpus at start, -gpus at end; a running sum gives each day's usage.
pub fn solve(days: usize, reservations: Vec<(usize, usize, i64)>) -> Vec<i64> {
    let mut diff = vec![0i64; days + 1];
    for &(start, end, gpus) in &reservations {
        diff[start] += gpus;
        diff[end] -= gpus;
    }
    let mut running = 0i64;
    diff[..days]
        .iter()
        .map(|d| {
            running += d;
            running
        })
        .collect()
}
