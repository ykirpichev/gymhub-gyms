#### The idea
**Every substring is a prefix of some suffix.** A trie of all suffixes (the **suffix trie**) therefore contains every
substring of the text as a path from the root, and every distinct substring exactly once. Annotating each node with
the number of suffixes that pass through it turns "count occurrences of `q`" into "walk `q`, read the counter".

```mermaid
flowchart TB
  r((root)) -- b --> b1["b ·1"]
  b1 -- a --> b2["ba ·1"]
  b2 -- "n…" --> b3["ban… ·1"]
  r -- a --> a1["a ·3"]
  a1 -- n --> a2["an ·2"]
  a2 -- a --> a3["ana ·2"]
  a3 -- n --> a4["anan ·1"]
  r -- n --> n1["n ·2"]
  n1 -- a --> n2["na ·2"]
  n2 -- n --> n3["nan ·1"]
```

Part of the suffix trie of `banana` with counters: `ana` occurs twice, `nan` once, `a` three times.

The catch is size. A text of length `n` has up to `n(n+1)/2` distinct substrings, so the suffix trie has `Θ(n²)` nodes
in the worst case (any text with few repeats). That is why this exercise caps the text at 600 letters, and why the
next exercises build **compressed** versions: the suffix array (sorted suffixes, `O(n)` space) and the suffix
automaton (`≤ 2n` states). A suffix tree is the suffix trie with chains of single-child nodes collapsed into edges
labelled by text ranges: `O(n)` nodes, built in `O(n)` by Ukkonen's algorithm.

#### A solution
```python
def solve(text, queries):
    children = [{}]
    count = [0]
    n = len(text)
    for i in range(n):                          # insert every suffix
        node = 0
        for j in range(i, n):
            ch = text[j]
            nxt = children[node].get(ch)
            if nxt is None:
                nxt = len(children)
                children[node][ch] = nxt
                children.append({})
                count.append(0)
            node = nxt
            count[node] += 1                    # one more suffix starts with this node's string

    counts = []
    for q in queries:
        node = 0
        for ch in q:
            node = children[node].get(ch, -1)
            if node == -1:
                break
        counts.append(0 if node == -1 else count[node])
    return {"distinct": len(children) - 1, "counts": counts}
```

<details><summary>The same in C++</summary>

```cpp
#include <array>
#include <string>
#include <vector>
using namespace std;

struct Answer {
    long long distinct;
    vector<long long> counts;
};

// Insert every suffix into a trie: each node is one distinct substring, and the number of
// suffixes passing through it is how often that substring occurs.
Answer solve(string& text, vector<string>& queries) {
    vector<array<int, 26>> child(1);
    child[0].fill(0);
    vector<long long> count(1, 0);
    int n = text.size();
    for (int i = 0; i < n; ++i) {
        int node = 0;
        for (int j = i; j < n; ++j) {
            int c = text[j] - 'a';
            if (!child[node][c]) {
                child[node][c] = child.size();
                child.emplace_back();
                child.back().fill(0);
                count.push_back(0);
            }
            node = child[node][c];
            ++count[node];
        }
    }
    Answer answer{(long long)child.size() - 1, {}};
    for (auto& q : queries) {
        int node = 0;
        for (char ch : q)
            if (node >= 0) node = child[node][ch - 'a'] ? child[node][ch - 'a'] : -1;
        answer.counts.push_back(node < 0 ? 0 : count[node]);
    }
    return answer;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
pub struct Answer {
    pub distinct: i64,
    pub counts: Vec<i64>,
}

// Insert every suffix into a trie: each node is one distinct substring, and the number of
// suffixes passing through it is how often that substring occurs.
pub fn solve(text: String, queries: Vec<String>) -> Answer {
    let bytes = text.as_bytes();
    let mut child: Vec<[usize; 26]> = vec![[0; 26]];
    let mut count = vec![0i64];
    for i in 0..bytes.len() {
        let mut node = 0;
        for &b in &bytes[i..] {
            let c = (b - b'a') as usize;
            if child[node][c] == 0 {
                child[node][c] = child.len();
                child.push([0; 26]);
                count.push(0);
            }
            node = child[node][c];
            count[node] += 1;
        }
    }
    let counts = queries
        .iter()
        .map(|q| {
            let mut node = 0;
            for b in q.bytes() {
                node = child[node][(b - b'a') as usize];
                if node == 0 {
                    return 0;
                }
            }
            count[node]
        })
        .collect();
    Answer { distinct: child.len() as i64 - 1, counts }
}
```

</details>

#### What it costs
`O(n²)` time and nodes to build, `O(|q|)` per query, independent of the text length. For a short text that is queried
millions of times (a system prompt, a dictionary of codes) that trade is fine. For anything long it is not: a
100,000-character text would need up to 5 billion nodes.

#### Pitfalls
- Counting only at the **end** of each suffix: that counts suffixes equal to `q`, not suffixes starting with `q`.
- Answering with a scan of the text per query: correct, but it ignores the index; for long texts and many queries
  it is the slow path the trie exists to avoid.
- Counting the root as a substring (the empty string).
- Assuming `str.count` counts overlapping occurrences: `"aaa".count("aa")` is 1, the answer here is 2.
