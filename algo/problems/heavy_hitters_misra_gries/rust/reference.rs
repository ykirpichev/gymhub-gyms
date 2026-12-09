use std::collections::HashMap;

pub fn solve(tokens: Vec<i64>, k: usize) -> Vec<Vec<i64>> {
    let mut counters: HashMap<i64, i64> = HashMap::new();
    for t in tokens {
        if let Some(c) = counters.get_mut(&t) {
            *c += 1;
        } else if counters.len() < k {
            counters.insert(t, 1);
        } else {
            counters.retain(|_, c| {
                *c -= 1;
                *c > 0
            });
        }
    }
    let mut out: Vec<Vec<i64>> = counters.into_iter().map(|(t, c)| vec![t, c]).collect();
    out.sort();
    out
}
