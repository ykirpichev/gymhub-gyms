// Earliest finish first: take every job that starts after the last taken job ends.
pub fn solve(jobs: Vec<(i64, i64)>) -> usize {
    let mut by_end: Vec<(i64, i64)> = jobs.iter().map(|&(s, e)| (e, s)).collect();
    by_end.sort_unstable();
    let (mut count, mut free_at) = (0usize, i64::MIN);
    for (end, start) in by_end {
        if start >= free_at {
            count += 1;
            free_at = end;
        }
    }
    count
}
