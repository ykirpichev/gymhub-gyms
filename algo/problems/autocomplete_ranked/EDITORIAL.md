#### The idea
Precompute every possible answer. The only prefixes that can match anything are the trie's nodes, and each node's answer is the top `k` of the words below it. Inserting words in final ranking order makes each node's list fill up with exactly the right words, so no sorting happens per node and no work happens per query beyond the walk.

#### A solution
```python
def solve(vocab, prefixes, k):
    totals = {}
    for word, count in vocab:
        totals[word] = totals.get(word, 0) + count
    root = {"": []}                      # key "" holds the node's top-k; other keys are letters
    for word in sorted(totals, key=lambda w: (-totals[w], w)):
        node = root
        if len(node[""]) < k:
            node[""].append(word)
        for ch in word:
            node = node.setdefault(ch, {"": []})
            if len(node[""]) < k:
                node[""].append(word)
    out = []
    for prefix in prefixes:
        node = root
        for ch in prefix:
            node = node.get(ch)
            if node is None:
                break
        out.append(list(node[""]) if node is not None else [])
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// Insert words best-first into a trie; every node keeps the first k words that pass through it,
// so a query is a walk down the prefix.
vector<vector<string>> solve(vector<pair<string, int>>& vocab, vector<string>& prefixes, int k) {
    unordered_map<string, long long> totals;
    for (auto& [word, count] : vocab) totals[word] += count;
    vector<pair<long long, string>> ranked;
    for (auto& [word, total] : totals) ranked.emplace_back(-total, word);
    sort(ranked.begin(), ranked.end());

    struct Node {
        unordered_map<char, int> child;
        vector<int> top;  // indices into ranked
    };
    vector<Node> trie(1);
    for (int w = 0; w < (int)ranked.size(); ++w) {
        int node = 0;
        if ((int)trie[0].top.size() < k) trie[0].top.push_back(w);
        for (char ch : ranked[w].second) {
            auto it = trie[node].child.find(ch);
            int next;
            if (it == trie[node].child.end()) {
                next = trie.size();
                trie[node].child[ch] = next;
                trie.emplace_back();
            } else {
                next = it->second;
            }
            node = next;
            if ((int)trie[node].top.size() < k) trie[node].top.push_back(w);
        }
    }
    vector<vector<string>> out;
    for (auto& prefix : prefixes) {
        int node = 0;
        for (char ch : prefix) {
            auto it = trie[node].child.find(ch);
            if (it == trie[node].child.end()) {
                node = -1;
                break;
            }
            node = it->second;
        }
        vector<string> words;
        if (node >= 0)
            for (int w : trie[node].top) words.push_back(ranked[w].second);
        out.push_back(move(words));
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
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
```

</details>

#### What it costs
Building costs `O(V log V)` for the sort plus `O(L)` for the inserts, where `L` is the total length of the words. Memory is `O(L * k)` in the worst case. A query costs `O(len(prefix) + k)`. Real autocomplete systems add a lot on top (personalization, recency decay, fuzzy matching), but the serving shape is the same: precompute a small candidate list per prefix offline and make the query path a lookup.

#### Pitfalls
- Forgetting the root: the empty prefix must return the global top `k`.
- Not adding up repeated words, so the same word appears twice in one list.
- Sorting each node's full word list at query time: correct, but `O(V)` per query in the worst case.
