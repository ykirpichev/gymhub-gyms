use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

type Pair = (String, String);

// Incremental BPE: pair counts weighted by word frequency, an index pair -> words containing it,
// and a heap of (count, pair) with lazy deletion. A merge only rescans the words it touches.
pub fn solve(text: String, num_merges: usize) -> Vec<(String, String)> {
    let mut word_freq: BTreeMap<&str, i64> = BTreeMap::new();
    for word in text.split_whitespace() {
        *word_freq.entry(word).or_insert(0) += 1;
    }
    let mut words: Vec<Vec<String>> = Vec::new();
    let mut freqs: Vec<i64> = Vec::new();
    for (word, freq) in &word_freq {
        words.push(word.chars().map(|c| c.to_string()).collect());
        freqs.push(*freq);
    }
    let mut counts: HashMap<Pair, i64> = HashMap::new();
    let mut where_: HashMap<Pair, BTreeSet<usize>> = HashMap::new();
    for (w, symbols) in words.iter().enumerate() {
        for pair in symbols.windows(2) {
            let p = (pair[0].clone(), pair[1].clone());
            *counts.entry(p.clone()).or_insert(0) += freqs[w];
            where_.entry(p).or_default().insert(w);
        }
    }
    // Highest count first; ties go to the smallest pair: a max-heap of (count, Reverse(pair)).
    let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = counts.iter().map(|(p, &c)| (c, Reverse(p.clone()))).collect();
    let mut merges = Vec::new();
    while merges.len() < num_merges {
        let (count, Reverse(p)) = match heap.pop() {
            Some(top) => top,
            None => break,
        };
        if count == 0 || counts.get(&p).copied() != Some(count) {
            continue; // stale heap entry
        }
        let joined = format!("{}{}", p.0, p.1);
        let mut touched: HashMap<Pair, i64> = HashMap::new();
        let ids: Vec<usize> = where_.get(&p).map(|s| s.iter().copied().collect()).unwrap_or_default();
        for w in ids {
            let freq = freqs[w];
            let symbols = std::mem::take(&mut words[w]);
            for pair in symbols.windows(2) {
                let old = (pair[0].clone(), pair[1].clone());
                let c = counts.entry(old.clone()).or_insert(0);
                *c -= freq;
                touched.insert(old.clone(), *c);
                if let Some(set) = where_.get_mut(&old) {
                    set.remove(&w);
                }
            }
            let mut out: Vec<String> = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == p.0 && symbols[i + 1] == p.1 {
                    out.push(joined.clone());
                    i += 2;
                } else {
                    out.push(symbols[i].clone());
                    i += 1;
                }
            }
            for pair in out.windows(2) {
                let new = (pair[0].clone(), pair[1].clone());
                let c = counts.entry(new.clone()).or_insert(0);
                *c += freq;
                touched.insert(new.clone(), *c);
                where_.entry(new).or_default().insert(w);
            }
            words[w] = out;
        }
        for (q, c) in touched {
            if c > 0 {
                heap.push((c, Reverse(q)));
            } else {
                counts.remove(&q);
            }
        }
        merges.push(p);
    }
    merges
}
