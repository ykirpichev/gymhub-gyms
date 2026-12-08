use std::collections::HashMap;

struct Node {
    child: HashMap<u8, usize>,
    top: Vec<usize>, // indices into ranked
}

// Insert words best-first into a trie; every node keeps the first k words that pass through it,
// so a query is a walk down the prefix.
pub fn solve(vocab: Vec<(String, i64)>, prefixes: Vec<String>, k: usize) -> Vec<Vec<String>> {
    let mut totals: HashMap<String, i64> = HashMap::new();
    for (word, count) in vocab {
        *totals.entry(word).or_insert(0) += count;
    }
    let mut ranked: Vec<(i64, String)> = totals.into_iter().map(|(w, c)| (-c, w)).collect();
    ranked.sort_unstable();

    let mut trie = vec![Node { child: HashMap::new(), top: Vec::new() }];
    for (w, (_, word)) in ranked.iter().enumerate() {
        let mut node = 0;
        if trie[0].top.len() < k {
            trie[0].top.push(w);
        }
        for &ch in word.as_bytes() {
            node = match trie[node].child.get(&ch) {
                Some(&next) => next,
                None => {
                    let next = trie.len();
                    trie[node].child.insert(ch, next);
                    trie.push(Node { child: HashMap::new(), top: Vec::new() });
                    next
                }
            };
            if trie[node].top.len() < k {
                trie[node].top.push(w);
            }
        }
    }
    prefixes
        .iter()
        .map(|prefix| {
            let mut node = Some(0);
            for ch in prefix.bytes() {
                node = node.and_then(|n| trie[n].child.get(&ch).copied());
            }
            match node {
                Some(n) => trie[n].top.iter().map(|&w| ranked[w].1.clone()).collect(),
                None => Vec::new(),
            }
        })
        .collect()
}
