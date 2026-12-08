use std::collections::HashMap;

// Count with a hash map, then sort by (count descending, word ascending) and keep k.
pub fn solve(words: Vec<String>, k: usize) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for word in words {
        *counts.entry(word).or_insert(0) += 1;
    }
    let mut ranked: Vec<(usize, String)> = counts.into_iter().map(|(w, c)| (c, w)).collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().take(k).map(|(_, w)| w).collect()
}
