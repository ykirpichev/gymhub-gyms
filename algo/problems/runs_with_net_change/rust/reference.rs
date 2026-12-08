use std::collections::HashMap;

// A run (l, r) sums to k when prefix[r+1] - prefix[l] == k: count earlier prefixes equal to prefix - k.
pub fn solve(deltas: Vec<i64>, k: i64) -> i64 {
    let mut seen: HashMap<i64, i64> = HashMap::with_capacity(2 * deltas.len() + 1);
    seen.insert(0, 1);
    let (mut prefix, mut runs) = (0i64, 0i64);
    for d in deltas {
        prefix += d;
        runs += seen.get(&(prefix - k)).copied().unwrap_or(0);
        *seen.entry(prefix).or_insert(0) += 1;
    }
    runs
}
