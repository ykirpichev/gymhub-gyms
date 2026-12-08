// Sort by start; each interval either stretches the last merged one or starts a new one.
pub fn solve(intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    let mut sorted = intervals;
    sorted.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (start, end) in sorted {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}
