#### The idea
The simple loop recounts every pair after every merge, but a merge of `(a, b)` only changes the words that contain
`a b`. So keep, across merges:

- `counts[pair]`: the weighted count of every pair;
- `where[pair]`: the ids of words that contain it;
- a heap of `(-count, pair)` to find the best pair quickly.

A merge then touches only the words in `where[(a, b)]`: subtract their old pairs, rewrite them, add their new pairs, and
push the changed counts onto the heap. Old heap entries are not removed; when one is popped and its count no longer
matches `counts`, skip it (lazy deletion).

```mermaid
flowchart TD
    A["pop (−c, pair) from heap"] --> B{"c == counts[pair]?"}
    B -- "no: stale" --> A
    B -- yes --> C["record merge"]
    C --> D["for each word in where[pair]: remove old pairs, merge, add new pairs"]
    D --> E["push updated counts"]
    E --> A
```

#### A solution
```python
import heapq
from collections import Counter, defaultdict


def solve(text, num_merges):
    word_freq = Counter(text.split())
    words = [list(w) for w in word_freq]
    freqs = list(word_freq.values())
    counts = defaultdict(int)
    where = defaultdict(set)
    for wid, symbols in enumerate(words):
        for pair in zip(symbols, symbols[1:]):
            counts[pair] += freqs[wid]
            where[pair].add(wid)
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        if neg == 0 or counts.get(pair, 0) != -neg:
            continue                                    # stale entry
        merges.append(pair)
        a, b = pair
        changed = set()
        for wid in list(where[pair]):
            symbols, freq = words[wid], freqs[wid]
            for old in zip(symbols, symbols[1:]):       # remove this word's old pairs
                counts[old] -= freq
                changed.add(old)
            out, i = [], 0
            while i < len(symbols):                     # merge left to right, no overlap
                if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            words[wid] = out
            for old in set(zip(symbols, symbols[1:])):
                where[old].discard(wid)
            for new in zip(out, out[1:]):               # add the new pairs
                counts[new] += freq
                where[new].add(wid)
                changed.add(new)
        for p in changed:
            if counts[p] > 0:
                heapq.heappush(heap, (-counts[p], p))
    return merges
```

<details><summary>The same in C++</summary>

```cpp
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

using Pair = pair<string, string>;

// Incremental BPE: pair counts weighted by word frequency, an index pair -> words containing it,
// and a heap of (count, pair) with lazy deletion. A merge only rescans the words it touches.
vector<Pair> solve(string& text, int num_merges) {
    map<string, long long> word_freq;
    {
        istringstream in(text);
        string word;
        while (in >> word) ++word_freq[word];
    }
    vector<vector<string>> words;
    vector<long long> freqs;
    for (auto& [word, freq] : word_freq) {
        // One symbol per character: a UTF-8 lead byte and its continuation bytes (10xxxxxx).
        vector<string> symbols;
        for (size_t i = 0; i < word.size();) {
            size_t j = i + 1;
            while (j < word.size() && (static_cast<unsigned char>(word[j]) & 0xC0) == 0x80) ++j;
            symbols.push_back(word.substr(i, j - i));
            i = j;
        }
        words.push_back(move(symbols));
        freqs.push_back(freq);
    }
    map<Pair, long long> counts;
    map<Pair, set<int>> where;
    for (int w = 0; w < (int)words.size(); ++w)
        for (size_t i = 0; i + 1 < words[w].size(); ++i) {
            Pair p{words[w][i], words[w][i + 1]};
            counts[p] += freqs[w];
            where[p].insert(w);
        }
    // Highest count first; ties go to the smallest pair: order by (-count, pair) ascending.
    priority_queue<pair<long long, Pair>, vector<pair<long long, Pair>>, greater<>> heap;
    for (auto& [p, c] : counts) heap.push({-c, p});
    vector<Pair> merges;
    while ((int)merges.size() < num_merges && !heap.empty()) {
        auto [neg, p] = heap.top();
        heap.pop();
        auto found = counts.find(p);
        if (found == counts.end() || found->second != -neg || neg == 0) continue;  // stale
        merges.push_back(p);
        string joined = p.first + p.second;
        map<Pair, long long> touched;
        vector<int> ids(where[p].begin(), where[p].end());
        for (int w : ids) {
            auto& symbols = words[w];
            long long freq = freqs[w];
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                Pair old{symbols[i], symbols[i + 1]};
                touched[old] = counts[old] -= freq;
                where[old].erase(w);
            }
            vector<string> out;
            for (size_t i = 0; i < symbols.size();) {
                if (i + 1 < symbols.size() && symbols[i] == p.first && symbols[i + 1] == p.second) {
                    out.push_back(joined);
                    i += 2;
                } else {
                    out.push_back(symbols[i++]);
                }
            }
            for (size_t i = 0; i + 1 < out.size(); ++i) {
                Pair now{out[i], out[i + 1]};
                touched[now] = counts[now] += freq;
                where[now].insert(w);
            }
            symbols = move(out);
        }
        for (auto& [q, c] : touched) {
            if (c > 0) heap.push({-c, q});
            else counts.erase(q);
        }
    }
    return merges;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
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
```

</details>

#### What it costs
Each merge costs time proportional to the words that contain the pair, plus `O(log H)` per heap push. Early merges
(`e s`, `t h`) touch many words; most of the 2,000 merges touch a handful, so the whole run is about half a second
against tens of seconds for the recount loop. The heap grows by one entry per changed count; stale entries are cheap
to skip. Fast tokenizer trainers (Hugging Face `tokenizers`, written in Rust) use the same incremental idea.

#### Pitfalls
- Recomputing all pair counts each merge: correct, and about 100 times too slow for the benchmark.
- Trusting the heap's top without checking it against `counts` (stale entries win otherwise).
- Removing a word from `where[old]` but not decrementing its count, or doing both twice for a pair that occurs twice
  in one word (the code subtracts per occurrence and discards per distinct pair).
- Tie-breaking by anything other than `(-count, pair)`; the heap's tuple order does it for free.
