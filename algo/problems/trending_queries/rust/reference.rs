use std::collections::HashMap;

// Count each query inside (now - window, now] and remember its latest time; rank by
// (count desc, latest desc, query asc) and keep the first k.
pub fn solve(log: Vec<(i64, String)>, now: i64, window: i64, k: usize) -> Vec<String> {
    let mut stats: HashMap<String, (i64, i64)> = HashMap::new(); // query -> (count, latest)
    for (t, query) in log {
        if now - window < t && t <= now {
            let s = stats.entry(query).or_insert((0, t));
            s.0 += 1;
            s.1 = s.1.max(t);
        }
    }
    let mut ranked: Vec<(i64, i64, String)> = stats.into_iter().map(|(q, (c, last))| (-c, -last, q)).collect();
    let keep = k.min(ranked.len());
    if keep > 0 && keep < ranked.len() {
        ranked.select_nth_unstable(keep - 1);
        ranked.truncate(keep);
    }
    ranked.sort_unstable();
    ranked.into_iter().take(keep).map(|(_, _, q)| q).collect()
}
